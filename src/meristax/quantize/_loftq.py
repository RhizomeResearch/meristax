"""Host-to-device layer-streamed LoftQ alternating quantization and LoRA initialization."""

from __future__ import annotations

import itertools
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lignax
from jax.typing import DTypeLike
from jaxtyping import PRNGKeyArray

from meristax.core._quantize import require_no_compute_layers
from meristax.core.tags import Tagger

from ._paths import detach_act_quant, reattach_act_quant, with_leaves
from ._placement import Placement, align_to_matrix, place_tree
from ._plan import dequantize, round_to_nearest
from ._qlora_stream import (
    SVDMethod,
    attach_adapters,
    select_qlora_layers,
    split_singular_values,
    truncated_svd,
)

if TYPE_CHECKING:
    from meristax.finetune.peft.lora import LoRAConfig


@eqx.filter_jit
def _fit_adapter(
    weight: jax.Array,
    base_weight: jax.Array,
    *,
    rank: int,
    scaling: float,
    fan_in_fan_out: bool,
    projection_segments: tuple[Any, ...],
    svd: SVDMethod,
    key: PRNGKeyArray | None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Fit ``A`` and ``B`` to the error of *base_weight*, the quantized *weight*.

    Also returns *weight* without the adapter, which is what the next round quantizes.
    """
    from meristax.finetune.peft.lora import _mask_projection_segments

    error = weight - base_weight
    error = error.T if fan_in_fan_out else error
    error = _mask_projection_segments(error, projection_segments)
    u, singular_values, vh = truncated_svd(error, rank, svd=svd, key=key)
    lora_A, lora_B = split_singular_values(u, singular_values, vh, scaling)
    lora_B = _mask_projection_segments(lora_B, projection_segments)
    delta = (lora_B @ lora_A) * scaling
    return lora_A, lora_B, weight - (delta.T if fan_in_fan_out else delta)


def apply_loftq[M: eqx.Module](
    model: M,
    plan: lignax.QuantPlan,
    lora_config: LoRAConfig,
    *,
    num_iters: int = 1,
    svd: SVDMethod = "lowrank",
    compute_dtype: DTypeLike | None = None,
    device: Placement | None = None,
    key: PRNGKeyArray | None = None,
    tagger: Tagger | None = None,
) -> M:
    """Alternately quantize and initialize LoRA factors (LoftQ) one layer at a time.

    Streams weights from host memory onto *device* across four partitions:
    1. ``target ∩ plan``: *num_iters* float32 alternating quantization + SVD steps;
    2. ``plan \\ target``: rounding to nearest onto *device*;
    3. ``target \\ plan``: standard float ``LoRALinear`` wrapping onto *device*;
    4. remaining array leaves: placed onto *device* when provided.

    *plan* may have been built before or after ``prepare_activations``.

    Raises:
        ValueError: On invalid arguments, unsupported LoRA configs, non-dynamic or
            stochastic quantization specs, already-quantized or PEFT-wrapped models,
            empty ``target ∩ plan``, rank exceeding matrix dimensions, or missing *key*
            when ``svd == "lowrank"`` or ``target \\ plan`` is non-empty.
        TypeError: On non-linear modules matched by ``lora_config.target``.
    """
    require_no_compute_layers(model, "apply_loftq")
    if type(num_iters) is not int or num_iters < 1:
        raise ValueError(f"num_iters must be an int >= 1, got {num_iters!r}.")
    layers = select_qlora_layers(
        model,
        plan,
        lora_config,
        svd=svd,
        compute_dtype=compute_dtype,
        device=device,
        key=key,
        tagger=tagger,
        caller="apply_loftq",
    )
    for path, spec in layers.specs.items():
        if isinstance(spec.range, (lignax.Fixed, lignax.Learned)):
            raise ValueError(
                f"apply_loftq requires dynamic quantization ranges, but {path!r} "
                f"uses {type(spec.range).__name__}."
            )
        if spec.rounding != "nearest":
            raise ValueError(
                f"apply_loftq requires rounding='nearest', but {path!r} "
                f"uses rounding={spec.rounding!r}."
            )

    # Waiting for each layer bounds the transfers and SVD workspaces in flight to one.
    weights: dict[str, lignax.QArray] = {}
    adapters: dict[str, tuple[jax.Array, jax.Array]] = {}
    for target in layers.targets:
        path = target.weight_path
        weight, dtype = layers.load(path, device)
        weight = weight.astype(jnp.float32)
        keys: Iterable[PRNGKeyArray | None] = itertools.repeat(None, num_iters)
        if target.key is not None:
            keys = jr.split(align_to_matrix(target.key, weight), num_iters)
        unadapted = weight
        for iter_key in keys:
            # Codes are written and read outside of the program with the SVD: XLA cannot
            # compile the two together on CUDA for some shapes of 2-bit codes.
            quantized = round_to_nearest(
                unadapted, layers.specs[path], compute_dtype=dtype
            )
            lora_A, lora_B, unadapted = _fit_adapter(
                weight,
                dequantize(quantized, jnp.float32),
                rank=lora_config.rank,
                scaling=layers.scaling,
                fan_in_fan_out=lora_config.fan_in_fan_out,
                projection_segments=target.projection_segments,
                svd=svd,
                key=iter_key,
            )
        weights[path], *factors = jax.block_until_ready(
            layers.place(
                (quantized, lora_A.astype(dtype), lora_B.astype(dtype)), path, device
            )
        )
        adapters[path] = tuple(factors)
    for path, spec in layers.specs.items():
        if path not in weights:
            weight, dtype = layers.load(path, device)
            quantized = round_to_nearest(weight, spec, compute_dtype=dtype)
            weights[path] = jax.block_until_ready(layers.place(quantized, path, device))

    adapted = attach_adapters(
        with_leaves(layers.model, weights),
        layers,
        adapters,
        metadata=(
            ("method", "loftq"),
            ("num_iters", str(num_iters)),
            ("svd", svd),
        ),
        device=device,
    )
    _, stashed = detach_act_quant(model)
    return place_tree(reattach_act_quant(adapted, stashed), device)


__all__ = ["apply_loftq"]
