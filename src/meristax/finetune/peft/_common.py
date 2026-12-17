"""Shared private helpers for PEFT method implementations."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

from meristax.core.paths import replace_at_paths

from ...core._prng import site_key, split_optional_key
from ...core._quantize import (
    is_inside_activation_quantizer,
    is_quantized_weight,
    logical_owner_slot,
    preserve_narrow_cast,
)
from ...core.layers._apply import (
    _apply_linear,
    _apply_module_last_dim,
    _call_vector_module,
    _needs_key,
    wants_batched_dispatch,
)
from .._typing import Path, PyTree
from ..config import ParamInfo, ProjectionSegment, TargetSpec
from ..paths import path_to_str
from ..selectors import _select_target
from ..tags import Tagger, iter_param_infos
from ._compat import is_linear_like, require_dense_linear_weight
from .base import get_path


def needs_key(*modules: Any) -> bool:
    """Return whether any of *modules* needs the forward pass's key and mode.

    Modules that contain layers set ``_needs_key`` from this, so the model
    layer calling them (:mod:`meristax.core.layers._apply`) hands them the key
    and mode to pass on.
    """
    return any(_needs_key(module) for module in modules)


class _BatchedPEFTMixin:
    """Field-free batched-dispatch opt-in for PEFT wrappers around batched bases."""

    @property
    def _is_batched_dispatch(self) -> bool:
        return wants_batched_dispatch(cast(Any, self).base)

    def _call_batched(
        self,
        x: jax.Array,
        *,
        key: Any = None,
        inference: bool | None = None,
        site: int | None = 0,
        flatten_leading: bool = False,
    ) -> jax.Array:
        del flatten_leading
        call_key = site_key(key, site, inference=inference)
        return cast(Any, self)(x, key=call_key, inference=inference)


def call_base(
    base: Any,
    x: jax.Array,
    *,
    key: Any = None,
    inference: bool | None = None,
):
    """Call a wrapper's *base*, routing ND inputs through batched dispatch when supported.

    Any non-batched or 1D base is called exactly as before, so pure-float PEFT
    wrapping adds no key requirement and changes no traced program.
    """
    if x.ndim > 1 and wants_batched_dispatch(base):
        return _apply_linear(base, x, key=key, inference=inference, site=None)
    return _call_vector_module(base, x, key=key, inference=inference)


def wrapper_keys(
    key: Any, *, dropout: bool, base: Any, inference: bool | None
) -> tuple[Any, Any]:
    """Return the keys of a wrapper's own *dropout* and of its *base*.

    The key is split only when both use one, so each part keeps the key it
    would get alone.
    """
    if not _needs_key(base):
        return key, None
    if not dropout:
        return None, key
    return split_optional_key(key, 2, inference=inference)


def require_linear_base(base: Any, method_name: str) -> None:
    """Raise ``ValueError`` unless *base* has a dense linear weight to fold into.

    It lacks one when it is another method's wrapper, a stack that only
    :func:`meristax.finetune.merge_peft` folds, innermost first, or when its
    weight is quantized.
    """
    if not is_linear_like(base):
        raise ValueError(
            f"Cannot merge {method_name} into a {type(base).__name__}, which "
            "has no linear weight; merge_peft folds stacked wrappers of "
            "different methods innermost first."
        )
    weight = getattr(base, "weight", None)
    if is_quantized_weight(weight):
        require_dense_linear_weight(
            weight,
            context=(
                f"Cannot merge or unmerge {method_name} into quantized "
                f"{type(base).__name__}; keep adapters separate or strip wrappers "
                "(e.g. strip_lora) before save_model + save_delta"
            ),
        )


def replace_fields(module: eqx.Module, **fields: Any) -> eqx.Module:
    """Return a copy of *module* with *fields* replaced, static ones included.

    ``eqx.tree_at`` cannot replace static fields, and re-running a wrapper's
    ``__init__`` would re-validate a base that may itself be wrapped, so the
    instance is rebuilt as Equinox's unflattening does.
    """
    replaced = object.__new__(type(module))
    replaced.__dict__.update(module.__dict__)
    for name, value in fields.items():
        object.__setattr__(replaced, name, value)
    return replaced


def dropout(
    x: jax.Array, rate: float, key: jax.Array | None, *, name: str
) -> jax.Array:
    """Apply active dropout; *name* says whose dropout lacked a key."""
    if key is None:
        raise ValueError(f"A PRNG key is required when {name} dropout is active.")
    keep_prob = 1.0 - rate
    mask = jr.bernoulli(key, keep_prob, shape=x.shape)
    return jnp.where(mask, x / keep_prob, 0)


def wrapper_dropout(x: jax.Array, rate: float, key: jax.Array | None) -> jax.Array:
    """Apply a PEFT wrapper's active input dropout outside static inference."""
    if key is None:
        raise ValueError(
            "A PEFT wrapper with active dropout was called without a PRNG key "
            "outside inference: the layer or wrapper calling it did not forward "
            "key and inference. Pass inference=True to evaluate, or remove the "
            "dropout with meristax.finetune.disable_dropout."
        )
    return dropout(x, rate, key, name="PEFT wrapper")


def call_with_mode(fn, *args, key, inference, keep_none=False, **kwargs):
    """Call *fn*, passing ``key`` and ``inference`` only where it accepts them.

    Wrappers sit around layers of any signature: ``eqx.nn.Linear`` takes a
    key but no mode, user layers may take neither. Reading the signature
    rather than retrying on a ``TypeError`` keeps a layer that fails on its
    own from running twice.

    ``key`` is passed even when it is ``None``, because many layers declare it
    without a default. ``inference=None`` is not passed, so a layer keeps its
    own default mode, unless *keep_none* asks for it (heads read ``None`` as
    training). Neither is passed when *args* already fill it.
    """
    call_kwargs = dict(kwargs)
    if accepts_keyword(fn, "key", args):
        call_kwargs["key"] = key
    if (inference is not None or keep_none) and accepts_keyword(fn, "inference", args):
        call_kwargs["inference"] = inference
    return fn(*args, **call_kwargs)


def accepts_keyword(fn, name: str, args: tuple = ()) -> bool:
    """Return whether *fn* takes keyword *name* that *args* do not already fill.

    Unreadable signatures count as taking it.
    """
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return True
    parameter = signature.parameters.get(name)
    if parameter is None or parameter.kind is inspect.Parameter.POSITIONAL_ONLY:
        return any(
            item.kind is inspect.Parameter.VAR_KEYWORD
            for item in signature.parameters.values()
        )
    # Callers may hand a layer its key by position (``mlp(x, None)``);
    # naming it again would pass it twice.
    try:
        return name not in signature.bind_partial(*args).arguments
    except TypeError:
        return True


def scale_adapter_factor(factor: jax.Array, scale: jax.Array) -> jax.Array:
    """Keep scaled FP16 factors wide until the other factor is applied."""
    if factor.dtype == scale.dtype == jnp.float16:
        scale = scale.astype(jnp.float32)
    return factor * scale


def as_activation(y: jax.Array, x: jax.Array) -> jax.Array:
    """Return a wrapper output *y* in the dtype of its floating input *x*.

    Parameters may be stored wider than the activations (float32 master
    weights under float16 activations); the wrapped layer must still hand the
    next layer the activation dtype.
    """
    if x.dtype != y.dtype and jnp.issubdtype(x.dtype, jnp.floating):
        return preserve_narrow_cast(y.astype(x.dtype))
    return y


def apply_last_axis(
    module: Any,
    x: jax.Array,
    *,
    key: Any = None,
    inference: bool | None = None,
    site: int | None = 0,
) -> jax.Array:
    """Apply a vector module over the last axis of ``x``, as model layers do.

    A module that needs the key and mode gets them as in
    :func:`meristax.core.layers._apply._apply_module_last_dim`, with *site*
    numbering the call within the calling method; any other module is called
    directly on a vector.
    """
    if x.ndim == 1 and not _needs_key(module):
        return module(x)
    return _apply_module_last_dim(module, x, key=key, inference=inference, site=site)


def activation(name: str) -> Callable[[jax.Array], jax.Array]:
    if name == "gelu":
        return jax.nn.gelu
    if name == "relu":
        return jax.nn.relu
    if name == "silu":
        return jax.nn.silu
    if name == "tanh":
        return jnp.tanh
    if name == "identity":
        return lambda x: x
    raise ValueError(f"Unsupported activation {name!r}.")


def unwrap_merged(wrapper):
    """Return the base of a reversible wrapper with its update folded in."""
    return (wrapper if wrapper.merged else wrapper.merge()).base


def merge_or_unwrap(unwrap: bool):
    """Return the per-wrapper function of a reversible ``merge_*(model, unwrap=...)``."""
    return unwrap_merged if unwrap else (lambda wrapper: wrapper.merge())


def _path_nodes(model: PyTree, path: Path) -> Iterator[Any]:
    yield model
    for part in path:
        model = get_path(model, (part,))
        yield model


def inside_wrapper(model: PyTree, path: Path, wrapper: type) -> bool:
    """Return whether ``path`` names a ``wrapper`` module or lies inside one.

    Targets resolve from array leaves, which sit under the wrapper once a module
    is wrapped, so a resolved path never names the wrapper itself.
    """
    return any(isinstance(node, wrapper) for node in _path_nodes(model, path))


def wrap_targets(
    model: PyTree,
    paths: tuple[Path, ...],
    wrapper: type,
    key: jax.Array,
    build: Callable[[Path, Any, jax.Array], eqx.Module | None],
) -> PyTree:
    """Install wrappers in one pass over the model using sorted module paths."""
    replacements = {}
    # Existing wrappers retain their place in the key stream.
    for path, subkey in zip(paths, jr.split(key, len(paths)), strict=True):
        if inside_wrapper(model, path, wrapper):
            continue
        replacement = build(path, get_path(model, path), subkey)
        if replacement is None:
            continue
        # A parent sorts before its children. Matching it would hide any
        # same-method child from traversal and delta extraction.
        for depth in range(len(path)):
            parent = path[:depth]
            if parent in replacements:
                raise ValueError(
                    f"Overlapping {wrapper.__name__} targets {path_to_str(parent)!r} "
                    f"and {path_to_str(path)!r}. Select only the parent or its children."
                )
        replacements[path] = replacement
    return replace_at_paths(model, replacements)


FUSED_QKV_TARGET = TargetSpec(
    tags_any=("attention.qkv", "block.attention.qkv"), allow_empty=True
)


@dataclass(frozen=True)
class ModuleTargets:
    """Modules a PEFT method may wrap, sorted by path."""

    paths: tuple[Path, ...]
    fused_qkv: tuple[Path, ...]
    """Wrappable fused QKV modules within the target depth and exclusions."""

    @cached_property
    def _fused_paths(self) -> frozenset[Path]:
        return frozenset(self.fused_qkv)

    def is_fused_qkv(self, path: Path) -> bool:
        """Return whether the module at *path* projects queries, keys and values at once.

        Its tags say so, or, for models described only by their paths, a
        ``qkv`` path part does.
        """
        return "qkv" in path or path in self._fused_paths


def resolve_module_targets(
    model: PyTree,
    target: TargetSpec,
    *,
    tagger: Tagger | None,
    rewrites: tuple[str, ...],
    owners: tuple[str, ...] = ("weight", "bias"),
    allow_empty: bool = False,
    own: type | None = None,
    check_base_free: bool = True,
) -> ModuleTargets:
    """Resolve *target* to the modules owning its selected *owners* leaves.

    A module with a buffer among its *rewrites* leaves, those the method's
    merge changes, is skipped: merging would change a leaf that must never
    change. Raises ``ValueError`` when no module is left, because *target*
    matched no *owners* leaf or only such modules, unless empty targets are
    allowed.

    Raises ``ValueError`` as well when a selected module is the base of a
    wrapper that reads its base's weight (``_reads_base_weight``), unless that
    wrapper is the method's *own* type, which then skips the module.
    """

    infos = iter_param_infos(model, tagger=tagger)
    buffers = {info.path for info in infos if "buffer" in info.tags}

    def owning_modules(selected: Iterable[ParamInfo]) -> set[Path]:
        modules: set[Path] = set()
        for info in selected:
            if is_inside_activation_quantizer(model, info.path):
                continue
            slot = logical_owner_slot(model, info.path, fields=owners)
            if slot is not None:
                modules.add(slot[0])
            elif info.path and info.path[-1] in owners:
                modules.add(info.path[:-1])
        return modules

    def writable(path: Path) -> bool:
        module = get_path(model, path)
        for name in rewrites:
            if is_quantized_weight(getattr(module, name, None)):
                continue
            if (*path, name) in buffers:
                return False
        return True

    selected = owning_modules(
        _select_target(model, infos, target, allow_empty=allow_empty)
    )
    if check_base_free:
        for path in sorted(selected, key=path_to_str):
            _check_base_is_free(model, path, own)
    paths = {path for path in selected if writable(path)}
    if not paths and not (allow_empty or target.allow_empty):
        if selected:
            raise ValueError(
                "TargetSpec selected only modules whose "
                f"{'/'.join(rewrites)} leaves are buffers: "
                f"{sorted(path_to_str(path) for path in selected)}."
            )
        raise ValueError(
            "TargetSpec selected no module to wrap: none of its matched leaves "
            f"is a module's {'/'.join(owners)}."
        )
    fused_target = replace(
        FUSED_QKV_TARGET,
        exclude=target.exclude,
        min_depth=target.min_depth,
        max_depth=target.max_depth,
    )
    fused_qkv = {
        path
        for path in owning_modules(
            _select_target(model, infos, fused_target, allow_empty=True)
        )
        if writable(path)
        and (not check_base_free or _wrapper_reading_base(model, path, own) is None)
    }
    return ModuleTargets(
        paths=tuple(sorted(paths, key=path_to_str)),
        fused_qkv=tuple(sorted(fused_qkv, key=path_to_str)),
    )


def _wrapper_reading_base(
    model: PyTree, path: Path, own: type | None
) -> tuple[Path, eqx.Module] | None:
    for depth, node in enumerate(_path_nodes(model, path)):
        if depth == len(path):
            break
        if getattr(node, "_reads_base_weight", False) and not (
            own is not None and isinstance(node, own)
        ):
            return path[:depth], node
    return None


def _check_base_is_free(model: PyTree, path: Path, own: type | None) -> None:
    # Such a wrapper computes with its base's weight array directly, so a
    # wrapper placed around that base would be skipped or fail in its forward.
    found = _wrapper_reading_base(model, path, own)
    if found is None:
        return
    wrapper_path, wrapper = found
    name = type(wrapper).__name__
    raise ValueError(
        f"Cannot wrap {path_to_str(path)!r}: it is the base of the {name} at "
        f"{path_to_str(wrapper_path)!r}, which reads its base's weight. "
        f"Apply {name} after the other methods."
    )


def metadata_strings(
    metadata: Mapping[Any, Any] | Iterable[tuple[Any, Any]],
) -> dict[str, str]:
    """Return a wrapper's metadata, a mapping or ``(key, value)`` pairs, as strings."""

    items = metadata.items() if isinstance(metadata, Mapping) else metadata
    return {str(key): str(value) for key, value in items}


def target_spec_to_dict(target: TargetSpec) -> dict[str, Any]:
    """Return *target* as plain data, with callables recorded by name."""

    return {
        "tags_all": target.tags_all,
        "tags_any": target.tags_any,
        "include": target.include,
        "exclude": target.exclude,
        "min_depth": target.min_depth,
        "max_depth": target.max_depth,
        "target_kind": target.target_kind,
        "allow_empty": target.allow_empty,
        "expected_logical_ids": target.expected_logical_ids,
        "predicate": None
        if target.predicate is None
        else getattr(target.predicate, "__name__", "<callable>"),
        "info_predicate": None
        if target.info_predicate is None
        else getattr(target.info_predicate, "__name__", "<callable>"),
    }


def target_mentions_qkv_segment(target: TargetSpec) -> bool:
    tags = set(target.tags_all) | set(target.tags_any)
    suffixes = (".q", ".k", ".v")
    return any(
        tag in {"attention.q", "attention.k", "attention.v"} or tag.endswith(suffixes)
        for tag in tags
    )


def selected_qkv_segment_names(target: TargetSpec) -> frozenset[str]:
    names: set[str] = set()
    for tag in (*target.tags_all, *target.tags_any):
        last = tag.rsplit(".", maxsplit=1)[-1]
        if last in {"q", "k", "v"}:
            names.add(last)
    return frozenset(names)


def qkv_projection_segments(
    out_features: int, target: TargetSpec
) -> tuple[ProjectionSegment, ...]:
    """Return the output rows of a fused q/k/v projection that *target* names."""
    selected = selected_qkv_segment_names(target)
    if not selected:
        return ()
    if out_features % 3 != 0:
        raise ValueError(
            "QKV projection segments require an output dimension divisible by 3."
        )
    width = out_features // 3
    starts = {"q": 0, "k": width, "v": 2 * width}
    return tuple(
        ProjectionSegment(
            name=name, axis=0, start=starts[name], stop=starts[name] + width
        )
        for name in ("q", "k", "v")
        if name in selected
    )


def segments_to_entries(
    segments: Iterable[ProjectionSegment],
) -> tuple[dict[str, Any], ...]:
    """Return *segments* as the plain mappings a delta bundle stores."""
    return tuple(
        {
            "name": segment.name,
            "axis": segment.axis,
            "start": segment.start,
            "stop": segment.stop,
        }
        for segment in segments
    )


def segments_from_entries(
    entries: Iterable[Mapping[str, Any]],
) -> tuple[ProjectionSegment, ...]:
    """Rebuild the segments :func:`segments_to_entries` stored."""
    return tuple(
        ProjectionSegment(
            name=item["name"],
            axis=int(item["axis"]),
            start=int(item["start"]),
            stop=int(item["stop"]),
        )
        for item in entries
    )
