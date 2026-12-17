"""Dual-pass ONNX Runtime verification with profiler-based Q/DQ fusion telemetry."""

from __future__ import annotations

import json
import os
import tempfile
import warnings
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import equinox as eqx
import jax.numpy as jnp
import numpy as np

from meristax.core._quantize import (
    has_compute_layers,
    has_quantized_nodes,
    resolve_unwrapped,
)

from ._rounding import shift_rounding_boundaries

type _Provider = str | tuple[str, dict[Any, Any]]
type _ProviderOptions = dict[str, dict[Any, Any]]

_QDQ_OPS = frozenset({"QuantizeLinear", "DequantizeLinear"})
_SUBGRAPH_OPS = frozenset({"Loop", "Scan", "If"})
_FUSED_QUANT_OPS = frozenset(
    {
        "MatMulIntegerToFloat",
        "QLinearMatMul",
        "MatMulInteger",
        "QLinearConv",
        "ConvInteger",
        "MatMulNBits",
        "QAttention",
        "QGemm",
    }
)
# A batch outside the tolerances passes while it stays within this many rounding envelopes.
_ENVELOPE_FACTOR = 2.0
_FLOAT_KERNEL_OPS = frozenset(
    {
        "Conv",
        "FusedConv",
        "ConvTranspose",
        "MatMul",
        "FusedMatMul",
        "Gemm",
        "FusedGemm",
        "Einsum",
    }
)


@dataclass(frozen=True)
class OutputDiffStats:
    """Numerical difference statistics for a single ONNX graph output."""

    output_name: str
    max_abs_diff: float
    max_rel_diff: float
    mean_abs_diff: float
    rmse: float
    cosine_similarity: float


@dataclass(frozen=True)
class OnnxVerificationReport:
    """Dual-pass ONNX verification and Q/DQ fusion telemetry summary."""

    profile: str
    opset: int
    batches_tested: int
    raw_qdq_ops: dict[str, int]
    fused_quant_ops: dict[str, int]
    float_kernel_ops: dict[str, int]
    remaining_qdq_ops: dict[str, int]
    opt_off_vs_jax: tuple[OutputDiffStats, ...]
    opt_on_vs_opt_off: tuple[OutputDiffStats, ...]
    rounding_margin: float = 0.0
    opt_off_vs_jax_rounding_batches: int = 0
    opt_on_vs_opt_off_rounding_batches: int = 0
    matmulnbits_accuracy_level: str | None = "0"
    intra_op_num_threads: int = 0
    session_providers: tuple[str, ...] = ()
    provider_ops: dict[str, dict[str, int]] = field(default_factory=dict)


def _import_verify_deps() -> tuple[Any, Any]:
    try:
        import onnx
    except ImportError as exc:
        raise ImportError(
            "meristax.onnx.verify_onnx requires 'onnx'. "
            "Install Meristax with the 'onnx' extra "
            '(for example, pip install "meristax[onnx]").'
        ) from exc
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ImportError(
            "meristax.onnx.verify_onnx requires ONNX Runtime. "
            "For CPU verification, run `pip install 'onnxruntime>=1.28'`. "
            "Install 'onnxruntime-gpu' in a separate environment."
        ) from exc
    return onnx, ort


def _iter_proto_scopes(model_proto: Any) -> Iterator[Any]:
    def walk(scope: Any) -> Iterator[Any]:
        yield scope
        for node in scope.node:
            for attr in node.attribute:
                if attr.HasField("g"):
                    yield from walk(attr.g)
                for sub in attr.graphs:
                    yield from walk(sub)

    yield from walk(model_proto.graph)
    for func in model_proto.functions:
        yield from walk(func)


def _iter_proto_nodes(model_proto: Any) -> Iterator[Any]:
    for scope in _iter_proto_scopes(model_proto):
        yield from scope.node


def _check_legacy_w4_cpu(model_proto: Any, version: str) -> None:
    # Older CPU kernels rejected large MatMulNBits blocks or silently
    # returned zeros (microsoft/onnxruntime#28551). Names are local to
    # each body. DQ on axis zero feeds K only for an untransposed RHS.
    for scope in _iter_proto_scopes(model_proto):
        large: dict[str, int] = {}
        for node in scope.node:
            if node.domain not in ("", "ai.onnx"):
                continue
            if node.op_type == "DequantizeLinear":
                attrs = {a.name: a.i for a in node.attribute}
                block = attrs.get("block_size", 0)
                if (
                    attrs.get("axis") in (0, -2)
                    and block > 256
                    and block.bit_count() == 1
                ):
                    large[node.output[0]] = block
            elif node.op_type in {"MatMul", "Gemm"}:
                block = large.get(node.input[1])
                if block and not any(
                    a.name == "transB" and a.i for a in node.attribute
                ):
                    raise ValueError(
                        f"ONNX Runtime {version} CPU cannot run MatMulNBits with block_size={block}. "
                        "Use a K block of 16, 32, 64, 128 or 256, export with optimize_w4=False, "
                        "or verify on ONNX Runtime CPU 1.32 or newer."
                    )


def _graph_inputs(model_proto: Any) -> list[Any]:
    init_names = {init.name for init in model_proto.graph.initializer}
    return [inp for inp in model_proto.graph.input if inp.name not in init_names]


def _has_symbolic_batch_dim(model_proto: Any) -> bool:
    for inp in _graph_inputs(model_proto):
        tensor_type = inp.type.tensor_type
        if tensor_type.HasField("shape") and len(tensor_type.shape.dim) > 0:
            dim0 = tensor_type.shape.dim[0]
            if dim0.dim_param:
                return True
    return False


def _normalize_outputs(raw: Any, expected_count: int) -> tuple[np.ndarray, ...]:
    if expected_count == 1 and not isinstance(raw, (tuple, list)):
        return (np.asarray(raw),)
    if isinstance(raw, (tuple, list)):
        out = tuple(np.asarray(item) for item in raw)
        if len(out) != expected_count:
            raise ValueError(
                f"Reference fn returned {len(out)} output(s), but ONNX graph produces {expected_count}."
            )
        return out
    raise ValueError(
        f"Reference fn returned a single {type(raw).__name__}, but ONNX graph produces {expected_count} outputs."
    )


def _float64_chunks(a: np.ndarray, b: np.ndarray) -> np.nditer:
    """Bound the float64 temporaries even for dense per-pixel outputs."""
    return np.nditer(
        (a, b),
        flags=("external_loop", "buffered", "zerosize_ok"),
        op_dtypes=(np.float64, np.float64),
        buffersize=65536,
    )


@dataclass
class _OutputStats:
    """Running, element-weighted errors and the lowest per-batch cosine."""

    name: str
    max_abs: float = 0.0
    max_rel: float = 0.0
    abs_sum: float = 0.0
    sq_sum: float = 0.0
    size: int = 0
    min_cos: float = 1.0

    def compare(
        self,
        actual: np.ndarray,
        reference: np.ndarray,
        *,
        context: str,
        rtol: float,
        atol: float,
        min_cos: float | None,
    ) -> float | None:
        """Return the L2 error only if this batch needs a rounding check."""
        if actual.shape != reference.shape:
            raise ValueError(
                f"{context} output {self.name!r} shape mismatch: "
                f"ONNX {actual.shape} vs reference {reference.shape}."
            )
        self.size += actual.size
        if actual.dtype.kind in "biu" or reference.dtype.kind in "biu":
            # Mixing signed and unsigned 64-bit values can silently promote
            # the comparison to FP64, where adjacent class IDs may coincide.
            if actual.dtype.kind == reference.dtype.kind and np.array_equal(
                actual, reference
            ):
                return None
            raise ValueError(
                f"{context} integer or boolean output {self.name!r} must match exactly."
            )
        if not (np.isfinite(actual).all() and np.isfinite(reference).all()):
            raise ValueError(f"{context} output {self.name!r} has nonfinite values.")
        if np.array_equal(actual, reference):
            return None

        squared = dot = a2 = r2 = 0.0
        close = True
        for a, r in _float64_chunks(actual, reference):
            diff = a - r
            np.abs(diff, out=diff)
            magnitude = np.abs(r)
            close = close and bool(np.all(diff <= atol + rtol * magnitude))
            dot += float(np.dot(a, r))
            a2 += float(np.dot(a, a))
            r2 += float(np.dot(r, r))
            squared += float(np.dot(diff, diff))
            self.max_abs = max(self.max_abs, float(np.max(diff)))
            np.maximum(magnitude, 1e-12, out=magnitude)
            np.divide(diff, magnitude, out=magnitude)
            self.max_rel = max(self.max_rel, float(np.max(magnitude)))
            self.abs_sum += float(np.sum(diff))

        norm = np.sqrt(a2) * np.sqrt(r2)
        cosine = max(-1.0, float(dot / norm)) if norm else float(a2 == r2)
        self.sq_sum += squared
        self.min_cos = min(self.min_cos, cosine)
        if close and (min_cos is None or cosine >= min_cos):
            return None
        return float(np.sqrt(squared))

    def result(self) -> OutputDiffStats:
        return OutputDiffStats(
            output_name=self.name,
            max_abs_diff=self.max_abs,
            max_rel_diff=self.max_rel,
            mean_abs_diff=self.abs_sum / self.size if self.size else 0.0,
            rmse=float(np.sqrt(self.sq_sum / self.size)) if self.size else 0.0,
            cosine_similarity=self.min_cos,
        )


def _provider_options(ort: Any, providers: Sequence[_Provider]) -> _ProviderOptions:
    if (
        not isinstance(providers, Sequence)
        or isinstance(providers, str)
        or not providers
    ):
        raise ValueError(
            "providers must be a nonempty sequence of execution providers."
        )
    available = ort.get_available_providers()
    result: _ProviderOptions = {}
    for entry in providers:
        if isinstance(entry, str):
            name, options = entry, {}
        elif (
            isinstance(entry, tuple)
            and len(entry) == 2
            and isinstance(entry[0], str)
            and isinstance(entry[1], dict)
        ):
            name, options = entry
        else:
            raise ValueError(
                "providers must contain names or (name, options_dict) pairs."
            )
        if name in result:
            raise ValueError(f"Duplicate execution provider {name!r} in providers.")
        if name not in available:
            raise ValueError(
                f"ONNX Runtime cannot use {name!r}. Available providers: {available}."
            )
        result[name] = options
    return result


def _session(
    ort: Any, source: str | bytes, options: Any, providers: _ProviderOptions
) -> Any:
    # Keep graph partitioning across EPs, but never retry a failed session
    # on a different provider or silently accept a missing runtime library.
    session = ort.InferenceSession(
        source,
        sess_options=options,
        providers=list(providers.items()),
        enable_fallback=False,
    )
    if missing := providers.keys() - session.get_providers():
        raise ValueError(
            f"ONNX Runtime failed to register providers {sorted(missing)}."
        )
    return session


def _session_options(ort: Any, threads: int) -> Any:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    # Up to four sessions take turns with JAX. Idle pools otherwise spin
    # on cores needed by the currently active session.
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return options


class _RoundingEnvelope:
    """How far the outputs move when every quantizer rounds a little off.

    Tiny changes in operation order can move values across rounding boundaries.
    Run the unoptimized graph with eligible ``QuantizeLinear`` boundaries shifted
    in each direction and measure the L2 change per output. The resulting
    bound estimates sensitivity and cannot rule out a defect of the same size.
    """

    def __init__(
        self,
        *,
        ort: Any,
        model_proto: Any,
        external_data_dir: Path | None,
        providers: _ProviderOptions,
        margin: float,
        intra_op_num_threads: int,
        output_names: Sequence[str],
    ) -> None:
        self.margin = margin
        self._ort = ort
        self._threads = intra_op_num_threads
        self._model_proto = model_proto
        self._external_data_dir = external_data_dir
        self._providers = providers
        self._output_names = list(output_names)
        self._sessions: list[Any] | None = None
        self._last_batch: int | None = None
        self._radii: tuple[float, ...] = ()

    def _shifted_sessions(self) -> list[Any]:
        if self._sessions is None:
            options = _session_options(self._ort, self._threads)
            options.graph_optimization_level = (
                self._ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            )
            if self._external_data_dir is not None:
                options.add_session_config_entry(
                    "session.model_external_initializers_file_folder_path",
                    str(self._external_data_dir),
                )
            self._sessions = []
            for steps in (self.margin, -self.margin):
                shifted, count = shift_rounding_boundaries(self._model_proto, steps)
                if count == 0:
                    break
                self._sessions.append(
                    _session(
                        self._ort, shifted.SerializeToString(), options, self._providers
                    )
                )
                del shifted
        return self._sessions

    def radius(
        self,
        batch_idx: int,
        feeds: dict[str, np.ndarray],
        unshifted: Sequence[np.ndarray],
    ) -> tuple[float, ...]:
        """Both passes can need the envelope for the same batch."""
        if self._last_batch != batch_idx:
            squared = [0.0] * len(self._output_names)
            for session in self._shifted_sessions():
                moved = session.run(self._output_names, feeds)
                for idx, (arr, original) in enumerate(
                    zip(moved, unshifted, strict=True)
                ):
                    if arr.shape != original.shape:
                        raise ValueError(
                            f"Rounding shift changed the shape of {self._output_names[idx]!r} "
                            f"on batch {batch_idx} from {original.shape} to {arr.shape}."
                        )
                    for a, b in _float64_chunks(arr, original):
                        delta = a - b
                        squared[idx] += float(np.dot(delta, delta))
            if not np.isfinite(squared).all():
                raise ValueError(f"Nonfinite rounding envelope for batch {batch_idx}.")
            self._radii = tuple(float(np.sqrt(s)) for s in squared)
            self._last_batch = batch_idx
        return self._radii


@dataclass
class _ParityPass:
    stage: str
    outputs: list[_OutputStats]
    rtol: float
    atol: float
    min_cos: float | None
    rounding_batches: int = 0

    def check(
        self,
        batch_idx: int,
        actual: Sequence[np.ndarray],
        reference: Sequence[np.ndarray],
        *,
        feeds: dict[str, np.ndarray],
        unshifted: Sequence[np.ndarray],
        envelope: _RoundingEnvelope | None,
    ) -> None:
        context = f"ONNX verification {self.stage} parity failed on batch {batch_idx}"
        used_envelope = False
        for idx, (stats, a, r) in enumerate(
            zip(self.outputs, actual, reference, strict=True)
        ):
            distance = stats.compare(
                a,
                r,
                context=context,
                rtol=self.rtol,
                atol=self.atol,
                min_cos=self.min_cos,
            )
            if distance is None:
                continue
            detail = ""
            if envelope is not None:
                radius = envelope.radius(batch_idx, feeds, unshifted)[idx]
                if distance <= _ENVELOPE_FACTOR * radius:
                    used_envelope = True
                    continue
                detail = (
                    f" L2 error {distance:.3e} exceeds {_ENVELOPE_FACTOR:g} times "
                    f"the envelope {radius:.3e} at rounding_margin={envelope.margin:g}. "
                    "Check bias alignment with meristax.quantize.align_biases."
                )
            raise ValueError(
                f"{context} for {stats.name!r} (max_abs={stats.max_abs:.3e}, "
                f"max_rel={stats.max_rel:.3e}, cosine={stats.min_cos:.6f}, "
                f"rtol={self.rtol:.1e}, atol={self.atol:.1e}, min_cosine_similarity={self.min_cos})."
                + detail
            )
        self.rounding_batches += used_envelope


def _parse_ort_profile(
    profile_path: str,
    *,
    provider_ops: dict[str, dict[str, int]] | None = None,
) -> tuple[dict[str, int], dict[str, int], dict[str, int]]:
    with Path(profile_path).open("r", encoding="utf-8") as handle:
        events = json.load(handle)

    fused: Counter[str] = Counter()
    float_kernels: Counter[str] = Counter()
    remaining_qdq: Counter[str] = Counter()

    # Count only the first executed run (bounded by Session/model_run) so unnamed
    # or duplicate-named nodes are counted accurately without multiplying across batches.
    # Within it a node counts once. A Loop, Scan or If reports the nodes of its body on
    # every pass, before its own event, and two bodies can hold nodes with the same name
    # and index, so a node is identified together with the chain of nodes that ran it.
    type NodeKey = tuple[str, object, object, str]
    type NodeEvent = tuple[int, NodeKey, list[NodeEvent]]
    seen: set[tuple[NodeKey, ...]] = set()
    open_nodes: list[NodeEvent] = []
    for event in events:
        if not isinstance(event, dict):
            continue
        if event.get("cat") == "Session" and event.get("name") == "model_run":
            break
        if event.get("cat") != "Node":
            continue
        args = event.get("args")
        if not isinstance(args, dict):
            continue
        op_name = args.get("op_name")
        if not isinstance(op_name, str):
            continue
        start = event.get("ts")
        start = start if isinstance(start, int) else 0
        body: list[NodeEvent] = []
        if op_name in _SUBGRAPH_OPS:
            while open_nodes and open_nodes[-1][0] >= start:
                body.append(open_nodes.pop())
        provider = args.get("provider")
        if not isinstance(provider, str) or not provider:
            provider = "unknown"
        identity = (op_name, event.get("name"), args.get("node_index"), provider)
        open_nodes.append((start, identity, body))

    stack: list[tuple[tuple[NodeKey, ...], NodeEvent]] = [
        ((), node) for node in open_nodes
    ]
    while stack:
        parents, (_, identity, body) = stack.pop()
        path = (*parents, identity)
        # Repeated If events can select different branches inside a loop.
        stack.extend((path, node) for node in body)
        if path in seen:
            continue
        seen.add(path)
        op_name = identity[0]
        if op_name in _FUSED_QUANT_OPS:
            fused[op_name] += 1
        elif op_name in _FLOAT_KERNEL_OPS:
            float_kernels[op_name] += 1
        elif op_name in _QDQ_OPS:
            remaining_qdq[op_name] += 1
        else:
            continue
        if provider_ops is not None:
            counts = provider_ops.setdefault(identity[3], {})
            counts[op_name] = counts.get(op_name, 0) + 1

    return (
        dict(sorted(fused.items())),
        dict(sorted(float_kernels.items())),
        dict(sorted(remaining_qdq.items())),
    )


def verify_onnx(
    onnx_model_or_path: str | os.PathLike[str] | Any,
    model: eqx.Module,
    fn: Callable[..., Any],
    sample_batches: Sequence[tuple[np.ndarray, ...]],
    *,
    providers: Sequence[_Provider] = ("CPUExecutionProvider",),
    rtol: float | None = None,
    atol: float | None = None,
    min_cosine_similarity: float | None = None,
    require_qdq_fusion: bool = False,
    rounding_margin: float = 1e-4,
    matmulnbits_accuracy_level: str | None = "0",
    intra_op_num_threads: int = 0,
) -> OnnxVerificationReport:
    """Validate structure, graph hygiene, dual-pass ORT parity, and Q/DQ fusion.

    Pass A compares the unoptimized graph with ``fn(model, *batch)`` and Pass B
    the optimized graph with the unoptimized one, each within *rtol*, *atol* and
    *min_cosine_similarity*. On a graph with ``QuantizeLinear`` nodes, a batch
    outside those tolerances still passes when its outputs differ by no more
    than twice the L2 change measured by shifting eligible rounding boundaries
    by *rounding_margin* quantization steps in both directions. The report
    counts those batches per pass. ``rounding_margin=0`` disables this check.
    Floating-point outputs must be finite. Integer and boolean outputs must
    match exactly. Both passes run on one batch at a time.
    Pass B pins the MatMulNBits accuracy level to "0" by default. Pass None
    to test the provider default, or "1" or "4" to check a deployment setting.
    CPU verification on ORT before 1.32 rejects optimized W4 layouts with
    power-of-two K blocks larger than 256. Match the deployment's
    ``intra_op_num_threads`` to reproduce CPU reduction order. Zero lets
    ORT choose. Idle session workers sleep between verification passes.
    Supply provider names or (name, options) pairs in priority order. All
    requested providers must register. ORT can also place nodes on CPU.
    The report lists the optimized session's registered providers and counts
    profiled kernels by provider on the first batch. Required fusion must
    occur on an explicitly requested provider.

    Raises:
        ValueError: If a batch fails both checks, the graph leaks PRNG,
            rematerialization or custom JAX operators, or *require_qdq_fusion*
            is set and no operator was fused on a requested provider.
    """
    if matmulnbits_accuracy_level not in (None, "0", "1", "4"):
        raise ValueError("matmulnbits_accuracy_level must be None, '0', '1' or '4'.")
    if type(intra_op_num_threads) is not int or intra_op_num_threads < 0:
        raise ValueError("intra_op_num_threads must be a nonnegative integer.")
    if not sample_batches:
        raise ValueError("verify_onnx requires at least one sample batch.")
    if not (np.isfinite(rounding_margin) and rounding_margin >= 0):
        raise ValueError(
            f"rounding_margin must be a finite number >= 0, got {rounding_margin!r}."
        )
    for name, value in (("rtol", rtol), ("atol", atol)):
        if value is not None and not (np.isfinite(value) and value >= 0):
            raise ValueError(f"{name} must be finite and nonnegative.")
    if min_cosine_similarity is not None and not -1 <= min_cosine_similarity <= 1:
        raise ValueError("min_cosine_similarity must be in [-1, 1].")
    if has_compute_layers(model):
        raise ValueError(
            "meristax.onnx.verify_onnx does not support models containing "
            "low-precision compute layers; call meristax.quantize.strip_compute(model) "
            "before verifying."
        )

    onnx, ort = _import_verify_deps()
    requested = _provider_options(ort, providers)

    if isinstance(onnx_model_or_path, (str, os.PathLike)):
        path = Path(onnx_model_or_path)
        onnx.checker.check_model(str(path))
        model_proto = onnx.load(str(path), load_external_data=False)
        session_source: str | bytes = str(path)
        external_data_dir: Path | None = path.parent
    else:
        external_data_dir = None
        model_proto = onnx_model_or_path
        onnx.checker.check_model(model_proto)
        session_source = model_proto.SerializeToString()

    meta = {prop.key: prop.value for prop in model_proto.metadata_props}
    profile = meta.get("meristax.onnx.profile", "unknown")
    opset = max(
        (
            int(imp.version)
            for imp in model_proto.opset_import
            if imp.domain in ("", "ai.onnx")
        ),
        default=0,
    )

    if _has_symbolic_batch_dim(model_proto) and len(sample_batches) < 2:
        warnings.warn(
            "ONNX graph has a symbolic batch dimension; supply at least 2 sample "
            "batches with distinct batch sizes to verify dynamic batching.",
            UserWarning,
            stacklevel=2,
        )

    if (
        profile == "ort_cpu"
        and meta.get("meristax.onnx.optimize_w4") == "true"
        and tuple(requested) == ("CPUExecutionProvider",)
        and tuple(map(int, ort.__version__.split(".")[:2])) < (1, 32)
    ):
        _check_legacy_w4_cpu(model_proto, ort.__version__)

    raw_qdq_counter: Counter[str] = Counter()
    leaked_ops: list[str] = []
    for node in _iter_proto_nodes(model_proto):
        op_type = str(node.op_type)
        domain = str(node.domain)
        if op_type in _QDQ_OPS:
            raw_qdq_counter[op_type] += 1
        if (
            op_type.startswith(("RandomUniform", "RandomNormal"))
            or op_type in {"Bernoulli", "Multinomial"}
            or "remat" in op_type.lower()
            or domain == "jax"
            or domain.startswith("jax.")
        ):
            leaked_ops.append(f"{domain}:{op_type}" if domain else op_type)

    if leaked_ops:
        raise ValueError(
            "ONNX graph contains leaked PRNG, rematerialization, or custom JAX ops: "
            + ", ".join(sorted(set(leaked_ops)))
        )

    raw_qdq_ops = dict(sorted(raw_qdq_counter.items()))
    is_quantized_graph = (
        bool(raw_qdq_ops)
        or "meristax.quantization.fingerprint" in meta
        or has_quantized_nodes(model)
    )

    input_names = [inp.name for inp in _graph_inputs(model_proto)]
    output_names = [out.name for out in model_proto.graph.output]

    # Retain one batch at a time. Only the unoptimized outputs are shared
    # across passes and supply the center of the optional rounding envelope.
    ref_model = resolve_unwrapped(model)
    jax_fn = eqx.filter_jit(fn)
    pass_a = _ParityPass(
        "Pass A (ORT_DISABLE_ALL vs JAX)",
        [_OutputStats(name) for name in output_names],
        rtol=1e-4 if rtol is None else rtol,
        atol=1e-4 if atol is None else atol,
        min_cos=min_cosine_similarity,
    )
    tolerance = 1e-2 if is_quantized_graph else 1e-4
    pass_b = _ParityPass(
        "Pass B (ORT_ENABLE_ALL vs ORT_DISABLE_ALL)",
        [_OutputStats(name) for name in output_names],
        rtol=tolerance if rtol is None else rtol,
        atol=tolerance if atol is None else atol,
        min_cos=0.999
        if is_quantized_graph and min_cosine_similarity is None
        else min_cosine_similarity,
    )
    envelope = (
        _RoundingEnvelope(
            ort=ort,
            model_proto=model_proto,
            external_data_dir=external_data_dir,
            providers=requested,
            margin=float(rounding_margin),
            intra_op_num_threads=intra_op_num_threads,
            output_names=output_names,
        )
        if rounding_margin > 0 and raw_qdq_counter["QuantizeLinear"]
        else None
    )
    sess_a_opts = _session_options(ort, intra_op_num_threads)
    sess_a_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess_b_opts = _session_options(ort, intra_op_num_threads)
    sess_b_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if matmulnbits_accuracy_level is not None:
        sess_b_opts.add_session_config_entry(
            "session.qdq_matmulnbits_accuracy_level", matmulnbits_accuracy_level
        )

    run_profiler = bool(raw_qdq_ops) or require_qdq_fusion
    fused_quant_ops: dict[str, int] = {}
    float_kernel_ops: dict[str, int] = {}
    remaining_qdq_ops: dict[str, int] = {}
    provider_ops: dict[str, dict[str, int]] = {}

    with tempfile.TemporaryDirectory(prefix="meristax-ort-profile-") as prof_dir:
        if run_profiler:
            sess_b_opts.enable_profiling = True
            sess_b_opts.profile_file_prefix = str(Path(prof_dir) / "ort_profile")
        sess_a = _session(ort, session_source, sess_a_opts, requested)
        sess_b = _session(ort, session_source, sess_b_opts, requested)
        for idx, batch in enumerate(sample_batches):
            if not isinstance(batch, (tuple, list)):
                raise TypeError(
                    "Each item in sample_batches must be a tuple or list of input arrays "
                    f"(for example [(x,)]), got {type(batch).__name__}."
                )
            if len(batch) != len(input_names):
                raise ValueError(
                    f"Sample batch has {len(batch)} input(s), but ONNX graph "
                    f"expects {len(input_names)} ({input_names})."
                )
            feeds = dict(zip(input_names, map(np.asarray, batch), strict=True))
            reference = _normalize_outputs(
                jax_fn(ref_model, *map(jnp.asarray, batch)), len(output_names)
            )
            off = sess_a.run(output_names, feeds)
            pass_a.check(
                idx, off, reference, feeds=feeds, unshifted=off, envelope=envelope
            )
            del reference
            try:
                on = sess_b.run(output_names, feeds)
            finally:
                # The telemetry contract describes the first executed run.
                # Ending the trace here also bounds ORT's in-memory event list.
                if run_profiler and idx == 0:
                    profile_file = sess_b.end_profiling()
                    if profile_file and Path(profile_file).is_file():
                        fused_quant_ops, float_kernel_ops, remaining_qdq_ops = (
                            _parse_ort_profile(profile_file, provider_ops=provider_ops)
                        )
            pass_b.check(idx, on, off, feeds=feeds, unshifted=off, envelope=envelope)
            del on, off

    if not any(stats.size for stats in pass_a.outputs):
        raise ValueError(
            "No output elements were compared. Include a nonempty sample batch."
        )
    if require_qdq_fusion and not any(
        _FUSED_QUANT_OPS.intersection(provider_ops.get(name, {})) for name in requested
    ):
        raise ValueError(
            f"ONNX Runtime fused 0 quantized operators on requested providers {list(requested)} "
            f"(require_qdq_fusion=True; raw_qdq_ops={raw_qdq_ops}, "
            f"float_kernel_ops={float_kernel_ops}, provider_ops={provider_ops}, "
            f"remaining_qdq_ops={remaining_qdq_ops})."
        )

    return OnnxVerificationReport(
        profile=profile,
        opset=opset,
        batches_tested=len(sample_batches),
        raw_qdq_ops=raw_qdq_ops,
        fused_quant_ops=fused_quant_ops,
        float_kernel_ops=float_kernel_ops,
        remaining_qdq_ops=remaining_qdq_ops,
        opt_off_vs_jax=tuple(stats.result() for stats in pass_a.outputs),
        opt_on_vs_opt_off=tuple(stats.result() for stats in pass_b.outputs),
        rounding_margin=float(rounding_margin),
        opt_off_vs_jax_rounding_batches=pass_a.rounding_batches,
        opt_on_vs_opt_off_rounding_batches=pass_b.rounding_batches,
        matmulnbits_accuracy_level=matmulnbits_accuracy_level,
        intra_op_num_threads=intra_op_num_threads,
        session_providers=tuple(sess_b.get_providers()),
        provider_ops=provider_ops,
    )


__all__ = [
    "OnnxVerificationReport",
    "OutputDiffStats",
    "verify_onnx",
]
