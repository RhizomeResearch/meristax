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

from meristax.core.tags import Tagger

from ._paths import detach_act_quant, reattach_act_quant, with_leaves
from ._placement import Placement, align_to_matrix, place_tree, solver_mesh
from ._plan import require_finite_rounding, round_to_nearest, weight_error
from ._qlora_stream import (
    SVDMethod,
    attach_adapters,
    check_adapter_range,
    select_qlora_layers,
    split_singular_values,
    truncated_svd,
)

if TYPE_CHECKING:
    from meristax.finetune.peft.lora import LoRAConfig


@eqx.filter_jit
def _fit_adapter(
    error: jax.Array,
    *,
    rank: int,
    scaling: float,
    fan_in_fan_out: bool,
    projection_segments: tuple[Any, ...],
    svd: SVDMethod,
    key: PRNGKeyArray | None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Fit ``A`` and ``B`` to the error of the deployed base, and report their peak."""
    from meristax.finetune.peft.lora import _mask_projection_segments

    error = error.T if fan_in_fan_out else error
    error = _mask_projection_segments(error, projection_segments)
    u, singular_values, vh = truncated_svd(error, rank, svd=svd, key=key)
    lora_A, lora_B = split_singular_values(u, singular_values, vh, scaling)
    lora_B = _mask_projection_segments(lora_B, projection_segments)
    peak = jnp.maximum(jnp.max(jnp.abs(lora_A)), jnp.max(jnp.abs(lora_B)))
    return lora_A, lora_B, peak


@eqx.filter_jit
def _without_adapter(
    weight: jax.Array,
    lora_A: jax.Array,
    lora_B: jax.Array,
    scaling: float,
    fan_in_fan_out: bool,
) -> jax.Array:
    """Form the dense residual only when there is another quantization step."""
    delta = jnp.matmul(lora_B, lora_A, precision="highest") * scaling
    return weight - (delta.T if fan_in_fan_out else delta)


@solver_mesh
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
        for step, iter_key in enumerate(keys, 1):
            # Codes are written and read outside of the program with the SVD: XLA cannot
            # compile the two together on CUDA for some shapes of 2-bit codes.
            quantized = round_to_nearest(
                unadapted, layers.specs[path], compute_dtype=dtype
            )
            lora_A, lora_B, peak = _fit_adapter(
                weight_error(weight, quantized),
                rank=lora_config.rank,
                scaling=layers.scaling,
                fan_in_fan_out=lora_config.fan_in_fan_out,
                projection_segments=target.projection_segments,
                svd=svd,
                key=iter_key,
            )
            if step < num_iters:
                unadapted = _without_adapter(
                    weight, lora_A, lora_B, layers.scaling, lora_config.fan_in_fan_out
                )
        check_adapter_range(path, float(peak), dtype)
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
            require_finite_rounding(path, weight, quantized)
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
