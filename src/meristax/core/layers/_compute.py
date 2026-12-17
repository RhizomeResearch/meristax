"""Flat standalone low-precision hardware compute linear layer."""

from __future__ import annotations

import dataclasses
import math
from typing import Any, ClassVar, Literal

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import PRNGKeyArray

from .._quantize import (
    is_fake_quantized,
    is_fixed_code_weight,
    is_qarray,
    logical_weight_dtype,
    logical_weight_shape,
    require_unpacked_qarray,
)
from ..parameters import buffer

ComputeBackend = Literal["native", "emulated"]
VmapAxesMode = Literal["coalesce", "independent"]
OutFeatureAxis = str | tuple[str, ...] | None

ALLOWED_COMPUTE_DTYPES: frozenset[jnp.dtype] = frozenset(
    {
        jnp.dtype(jnp.bfloat16),
        jnp.dtype(jnp.float16),
        jnp.dtype(jnp.float32),
    }
)
_VALID_BACKENDS: frozenset[str] = frozenset({"native", "emulated"})
_VALID_VMAP_AXES: frozenset[str] = frozenset({"coalesce", "independent"})


def _linear_conversion_error(layer: eqx.nn.Linear) -> str | None:
    """Only vector projections that round-trip through plain Linear can be replaced."""
    if "scalar" in (layer.in_features, layer.out_features):
        return "ComputeLinear does not support scalar inputs or outputs."
    if type(layer) is not eqx.nn.Linear and (
        type(layer).__call__ is not eqx.nn.Linear.__call__
        or dataclasses.fields(layer) != dataclasses.fields(eqx.nn.Linear)
    ):
        return "ComputeLinear cannot preserve a custom Linear call or fields."
    return None


def _validate_out_feature_axis(out_feature_axis: Any) -> OutFeatureAxis:
    if out_feature_axis is None:
        return None
    if isinstance(out_feature_axis, str):
        if not out_feature_axis:
            raise ValueError("out_feature_axis string must be non-empty.")
        return out_feature_axis
    if isinstance(out_feature_axis, tuple):
        if len(out_feature_axis) == 0:
            return ()
        for axis in out_feature_axis:
            if type(axis) is not str or not axis:
                raise ValueError(
                    "out_feature_axis tuple elements must be non-empty strings, "
                    f"got {out_feature_axis!r}."
                )
        if len(set(out_feature_axis)) != len(out_feature_axis):
            raise ValueError(
                f"out_feature_axis contains duplicate axis names: {out_feature_axis!r}."
            )
        return out_feature_axis
    raise ValueError(
        "out_feature_axis must be None, (), a non-empty str, or a tuple of "
        f"non-empty str axis names; got {out_feature_axis!r}."
    )


def _validate_runtime_options(
    *,
    backend: Any,
    require_hardware: Any,
    shard_axes: Any,
    out_feature_axis: Any,
    vmap_axes: Any,
) -> tuple[ComputeBackend, bool, Any, OutFeatureAxis, VmapAxesMode]:
    if type(backend) is not str or backend not in _VALID_BACKENDS:
        raise ValueError(
            f"backend must be one of {sorted(_VALID_BACKENDS)}, got {backend!r}."
        )
    if type(require_hardware) is not bool:
        raise TypeError(
            f"require_hardware must be a bool, got {type(require_hardware).__name__}."
        )
    if type(vmap_axes) is not str or vmap_axes not in _VALID_VMAP_AXES:
        raise ValueError(
            f"vmap_axes must be one of {sorted(_VALID_VMAP_AXES)}, got {vmap_axes!r}."
        )
    if backend == "emulated" and require_hardware:
        raise ValueError(
            "require_hardware=True is incompatible with backend='emulated'."
        )
    if shard_axes is not None:
        from lignax.compute import ShardAxes

        if not isinstance(shard_axes, ShardAxes):
            raise TypeError(
                "shard_axes must be a lignax.compute.ShardAxes or None, "
                f"got {type(shard_axes).__name__}."
            )
    normalized_out_axis = _validate_out_feature_axis(out_feature_axis)
    if shard_axes is not None and normalized_out_axis is not None:
        raise ValueError(
            "shard_axes and out_feature_axis are mutually exclusive; pass "
            "shard_axes inside manual shard_map or out_feature_axis under "
            "AxisType.Explicit meshes, not both."
        )
    return (
        backend,  # type: ignore[return-value]
        require_hardware,
        shard_axes,
        normalized_out_axis,
        vmap_axes,  # type: ignore[return-value]
    )


def _resolve_device_kind(*operands: Any) -> str:
    for op in operands:
        arr = op.values if is_qarray(op) else op
        if arr is None:
            continue
        sharding = None
        if isinstance(arr, (jax.Array, jax.core.Tracer)):
            try:
                sharding = jax.typeof(arr).sharding
            except Exception:  # noqa: BLE001
                sharding = getattr(arr, "sharding", None)
        else:
            sharding = getattr(arr, "sharding", None)
        if isinstance(sharding, jax.sharding.NamedSharding):
            mesh = sharding.mesh
            if isinstance(mesh, jax.sharding.Mesh) and mesh.devices.size > 0:
                return str(mesh.devices.flat[0].device_kind)
        if isinstance(arr, jax.Array) and not isinstance(arr, jax.core.Tracer):
            try:
                devs = arr.devices()
            except Exception:  # noqa: BLE001
                devs = set()
            if devs:
                return str(next(iter(devs)).device_kind)

    default_dev = jax.config.jax_default_device
    if default_dev is not None and hasattr(default_dev, "device_kind"):
        return str(default_dev.device_kind)
    try:
        devices = jax.devices()
    except Exception:  # noqa: BLE001
        devices = []
    if devices:
        return str(devices[0].device_kind)
    return "unknown"


class ComputeLinear(eqx.Module):
    """Flat standalone linear layer executing through ``lignax.compute.linear``.

    Preserves exact ``.weight`` and ``.bias`` PyTree paths, shapes, and checkpoint
    signatures with ``eqx.nn.Linear`` while remaining structurally distinct so
    un-updated ``isinstance(..., eqx.nn.Linear)`` callers fail closed.
    """

    _is_compute_layer: ClassVar[bool] = True
    _is_compute_linear: ClassVar[bool] = True
    _auxinax_layer_kind: ClassVar[str] = "linear"
    _is_batched_dispatch: ClassVar[bool] = True
    _needs_key: ClassVar[bool] = False

    weight: Any
    bias: Any
    in_features: int = eqx.field(static=True)
    out_features: int = eqx.field(static=True)
    use_bias: bool = eqx.field(static=True)
    policy: Any = eqx.field(static=True)
    backend: ComputeBackend = eqx.field(static=True)
    require_hardware: bool = eqx.field(static=True)
    shard_axes: Any = eqx.field(static=True)
    out_feature_axis: OutFeatureAxis = eqx.field(static=True)
    vmap_axes: VmapAxesMode = eqx.field(static=True)
    quant_key: PRNGKeyArray | None = buffer(default=None)

    def __init__(
        self,
        weight: Any,
        bias: Any = None,
        *,
        policy: Any,
        backend: ComputeBackend = "native",
        require_hardware: bool = False,
        shard_axes: Any = None,
        out_feature_axis: OutFeatureAxis = None,
        vmap_axes: VmapAxesMode = "coalesce",
    ) -> None:
        if is_fake_quantized(weight) or is_fixed_code_weight(weight):
            raise TypeError(
                f"ComputeLinear does not accept {type(weight).__name__} weights; "
                "pass a floating array or an unpacked frozen QArray."
            )
        if not (
            isinstance(weight, (jax.Array, jax.ShapeDtypeStruct)) or is_qarray(weight)
        ):
            raise TypeError(
                "ComputeLinear weight must be a jax.Array, jax.ShapeDtypeStruct, or "
                f"unpacked QArray; got {type(weight).__name__}."
            )
        if is_qarray(weight):
            require_unpacked_qarray(weight)

        weight_shape = logical_weight_shape(weight)
        if len(weight_shape) != 2:
            raise ValueError(
                "ComputeLinear requires a 2D weight with shape "
                f"(out_features, in_features), got shape {weight_shape}."
            )
        out_features, in_features = weight_shape

        w_dtype = logical_weight_dtype(weight)
        if w_dtype not in ALLOWED_COMPUTE_DTYPES:
            raise ValueError(
                "ComputeLinear requires weight compute dtype in "
                "{bfloat16, float16, float32}; "
                f"got {w_dtype}."
            )

        if bias is not None:
            if not isinstance(bias, (jax.Array, jax.ShapeDtypeStruct)):
                raise TypeError(
                    "ComputeLinear bias must be a jax.Array, jax.ShapeDtypeStruct, "
                    f"or None; got {type(bias).__name__}."
                )
            bias_shape = tuple(int(dim) for dim in bias.shape)
            if bias_shape != (out_features,):
                raise ValueError(
                    f"ComputeLinear bias shape {bias_shape} does not match "
                    f"expected ({out_features},)."
                )
            b_dtype = jnp.dtype(bias.dtype)
            if b_dtype not in ALLOWED_COMPUTE_DTYPES:
                raise ValueError(
                    "ComputeLinear requires bias dtype in "
                    "{bfloat16, float16, float32}; "
                    f"got {b_dtype}."
                )

        from lignax.compute import Policy

        if not isinstance(policy, Policy):
            hint = (
                " Use a lignax.compute.Policy (for example from lignax.compute.presets)."
                if type(policy).__name__ == "QSpec"
                else ""
            )
            raise TypeError(
                "ComputeLinear requires a lignax.compute.Policy, "
                f"got {type(policy).__name__}.{hint}"
            )

        (
            valid_backend,
            valid_req_hw,
            valid_shard_axes,
            valid_out_axis,
            valid_vmap_axes,
        ) = _validate_runtime_options(
            backend=backend,
            require_hardware=require_hardware,
            shard_axes=shard_axes,
            out_feature_axis=out_feature_axis,
            vmap_axes=vmap_axes,
        )

        self.weight = weight
        self.bias = bias
        self.in_features = in_features
        self.out_features = out_features
        self.use_bias = bias is not None
        self.policy = policy
        self.backend = valid_backend
        self.require_hardware = valid_req_hw
        self.shard_axes = valid_shard_axes
        self.out_feature_axis = valid_out_axis
        self.vmap_axes = valid_vmap_axes
        self.quant_key = None

    @classmethod
    def from_linear(
        cls,
        layer: eqx.nn.Linear,
        policy: Any,
        *,
        backend: ComputeBackend = "native",
        require_hardware: bool = False,
        shard_axes: Any = None,
        out_feature_axis: OutFeatureAxis = None,
        vmap_axes: VmapAxesMode = "coalesce",
    ) -> ComputeLinear:
        """Convert a standard vector-to-vector ``eqx.nn.Linear`` into a ``ComputeLinear`` zero-copy."""
        if not isinstance(layer, eqx.nn.Linear):
            raise TypeError(
                f"ComputeLinear.from_linear requires an eqx.nn.Linear, got {type(layer).__name__}."
            )
        if error := _linear_conversion_error(layer):
            raise ValueError(error)
        return cls(
            layer.weight,
            layer.bias,
            policy=policy,
            backend=backend,
            require_hardware=require_hardware,
            shard_axes=shard_axes,
            out_feature_axis=out_feature_axis,
            vmap_axes=vmap_axes,
        )

    def to_linear(self) -> eqx.nn.Linear:
        """Restore a plain ``eqx.nn.Linear`` reusing ``weight`` and ``bias`` zero-copy."""
        template = eqx.filter_eval_shape(
            eqx.nn.Linear,
            self.in_features,
            self.out_features,
            use_bias=self.use_bias,
            key=jr.PRNGKey(0),
        )
        if self.use_bias:
            return eqx.tree_at(
                lambda m: (m.weight, m.bias),
                template,
                (self.weight, self.bias),
                is_leaf=lambda x: x is None or is_qarray(x),
            )
        return eqx.tree_at(
            lambda m: m.weight,
            template,
            self.weight,
            is_leaf=is_qarray,
        )

    def _clone_with(self, **updates: Any) -> ComputeLinear:
        clone = object.__new__(type(self))
        for field in dataclasses.fields(self):
            value = updates.get(field.name, getattr(self, field.name))
            object.__setattr__(clone, field.name, value)
        return clone

    def without_bias(self) -> ComputeLinear:
        """Return a zero-copy clone with ``bias=None`` and ``use_bias=False``."""
        if self.bias is None and not self.use_bias:
            return self
        return self._clone_with(bias=None, use_bias=False)

    def _call_batched(
        self,
        x: jax.Array,
        *,
        key: Any = None,
        inference: bool | None = None,
        site: int | None = 0,
        flatten_leading: bool = False,
    ) -> jax.Array:
        del key, inference, site, flatten_leading
        out_sharding = None
        if (
            self.out_feature_axis is not None
            and jax.sharding.get_abstract_mesh().explicit_axes
        ):
            raw_spec = jax.typeof(x).sharding.spec
            padded = (*raw_spec, *((None,) * max(0, x.ndim - len(raw_spec))))
            leading = padded[:-1]
            trailing = None if self.out_feature_axis == () else self.out_feature_axis
            out_sharding = jax.sharding.PartitionSpec(*leading, trailing)

        import lignax.compute
        from lignax.errors import ComputeCompatibilityError

        try:
            return lignax.compute.linear(
                x,
                self.weight,
                self.bias,
                policy=self.policy,
                backend=self.backend,
                key=self.quant_key,
                shard_axes=self.shard_axes,
                out_sharding=out_sharding,
                require_hardware=self.require_hardware,
                vmap_axes=self.vmap_axes,
            )
        except ComputeCompatibilityError as exc:
            m_dim: Any = math.prod(x.shape[:-1]) if x.ndim > 1 else 1
            device_kind = _resolve_device_kind(x, self.weight)
            detail = (
                f"{exc.reason} "
                f"(ComputeLinear M={m_dim}, K={self.in_features}, N={self.out_features}, "
                f"backend={self.backend!r}, policy={self.policy!r}, "
                f"device_kind={device_kind!r})"
            )
            raise ComputeCompatibilityError(exc.backend, exc.gemm, detail) from exc

    def __call__(
        self,
        x: jax.Array,
        *,
        key: Any = None,
        inference: bool | None = None,
    ) -> jax.Array:
        return self._call_batched(x, key=key, inference=inference)


__all__ = [
    "ALLOWED_COMPUTE_DTYPES",
    "ComputeBackend",
    "ComputeLinear",
    "OutFeatureAxis",
    "VmapAxesMode",
    "_validate_runtime_options",
]
