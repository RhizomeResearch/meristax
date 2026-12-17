"""Dual-pass ONNX Runtime verification with profiler-based Q/DQ fusion telemetry."""

from __future__ import annotations

import json
import os
import tempfile
import warnings
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from meristax.core._quantize import (
    has_compute_layers,
    has_quantized_nodes,
    resolve_unwrapped,
)

from ._rounding import shift_rounding_boundaries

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
            "meristax.onnx.verify_onnx requires 'onnxruntime' (or 'onnxruntime-gpu'); "
            "install with `pip install onnxruntime` or `pip install onnxruntime-gpu`."
        ) from exc
    return onnx, ort


def _iter_proto_nodes(model_proto: Any) -> list[Any]:
    nodes: list[Any] = []

    def _walk_graph(graph: Any) -> None:
        for node in graph.node:
            nodes.append(node)
            for attr in node.attribute:
                if attr.HasField("g"):
                    _walk_graph(attr.g)
                for sub in attr.graphs:
                    _walk_graph(sub)

    _walk_graph(model_proto.graph)
    for func in model_proto.functions:
        for node in func.node:
            nodes.append(node)
            for attr in node.attribute:
                if attr.HasField("g"):
                    _walk_graph(attr.g)
                for sub in attr.graphs:
                    _walk_graph(sub)
    return nodes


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


def _cosine_similarity(actual: np.ndarray, reference: np.ndarray) -> float:
    a_flat = np.asarray(actual, dtype=np.float64).reshape(-1)
    r_flat = np.asarray(reference, dtype=np.float64).reshape(-1)
    a_norm = float(np.linalg.norm(a_flat))
    r_norm = float(np.linalg.norm(r_flat))
    if a_norm == 0.0 and r_norm == 0.0:
        return 1.0
    if a_norm == 0.0 or r_norm == 0.0:
        return 0.0
    return float(np.dot(a_flat, r_flat) / (a_norm * r_norm))


def _compute_output_stats(
    output_name: str,
    actual_batches: Sequence[np.ndarray],
    reference_batches: Sequence[np.ndarray],
) -> OutputDiffStats:
    max_abs = 0.0
    max_rel = 0.0
    abs_sum = 0.0
    sq_sum = 0.0
    total_elems = 0
    min_cos = 1.0

    for actual, ref in zip(actual_batches, reference_batches, strict=True):
        a = np.asarray(actual, dtype=np.float64)
        r = np.asarray(ref, dtype=np.float64)
        if a.shape != r.shape:
            raise ValueError(
                f"Output {output_name!r} shape mismatch: ONNX {a.shape} vs reference {r.shape}."
            )
        diff = np.abs(a - r)
        if diff.size > 0:
            max_abs = max(max_abs, float(np.max(diff)))
            denom = np.maximum(np.abs(r), 1e-12)
            max_rel = max(max_rel, float(np.max(diff / denom)))
            abs_sum += float(np.sum(diff))
            sq_sum += float(np.sum(diff * diff))
            total_elems += int(diff.size)
            min_cos = min(min_cos, _cosine_similarity(a, r))

    mean_abs = abs_sum / total_elems if total_elems else 0.0
    rmse = float(np.sqrt(sq_sum / total_elems)) if total_elems else 0.0
    return OutputDiffStats(
        output_name=output_name,
        max_abs_diff=max_abs,
        max_rel_diff=max_rel,
        mean_abs_diff=mean_abs,
        rmse=rmse,
        cosine_similarity=min_cos,
    )


class _RoundingEnvelope:
    """How far the outputs move when every quantizer rounds a little off.

    Two correct evaluations of a Q/DQ graph (JAX, float kernels, integer
    kernels) order their floating-point operations differently, so a value that
    lands on a rounding boundary can take either neighbouring code, and the
    layers that follow amplify that one step. No tolerance on the outputs
    separates this from a defect. The envelope does: it runs the unoptimized
    graph with every ``QuantizeLinear`` boundary moved by ``margin`` steps in
    each direction and measures how far each output moves. A difference of that
    size is one the graph produces for values the evaluations cannot tell apart.
    """

    def __init__(
        self,
        *,
        ort: Any,
        model_proto: Any,
        external_data_dir: Path | None,
        providers: Sequence[str],
        margin: float,
        input_names: Sequence[str],
        output_names: Sequence[str],
        batches: Sequence[tuple[np.ndarray, ...]],
        unshifted_by_out: Sequence[Sequence[np.ndarray]],
    ) -> None:
        self.margin = margin
        self._ort = ort
        self._model_proto = model_proto
        self._external_data_dir = external_data_dir
        self._providers = list(providers)
        self._input_names = input_names
        self._output_names = list(output_names)
        self._batches = batches
        self._unshifted_by_out = unshifted_by_out
        self._sessions: list[Any] | None = None
        self._radii: dict[int, tuple[float, ...]] = {}

    def _shifted_sessions(self) -> list[Any]:
        if self._sessions is None:
            options = self._ort.SessionOptions()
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
                    self._ort.InferenceSession(
                        shifted.SerializeToString(),
                        sess_options=options,
                        providers=self._providers,
                    )
                )
        return self._sessions

    def radius(self, batch_idx: int) -> tuple[float, ...]:
        """Return the envelope of each output for one sample batch."""
        if batch_idx not in self._radii:
            feeds = dict(zip(self._input_names, self._batches[batch_idx], strict=True))
            squared = [0.0] * len(self._output_names)
            for session in self._shifted_sessions():
                moved = session.run(self._output_names, feeds)
                for idx, arr in enumerate(moved):
                    unshifted = self._unshifted_by_out[idx][batch_idx]
                    delta = np.asarray(arr, dtype=np.float64) - np.asarray(
                        unshifted, dtype=np.float64
                    )
                    squared[idx] += float(np.sum(delta * delta))
            self._radii[batch_idx] = tuple(float(np.sqrt(s)) for s in squared)
        return self._radii[batch_idx]


def _check_batch_tolerances(
    *,
    stage: str,
    output_names: Sequence[str],
    actual_by_out: Sequence[list[np.ndarray]],
    ref_by_out: Sequence[list[np.ndarray]],
    stats: Sequence[OutputDiffStats],
    rtol: float,
    atol: float,
    min_cosine_similarity: float | None,
    envelope: _RoundingEnvelope | None,
) -> int:
    """Raise unless every batch matches; count the batches that only the envelope accepts."""
    failures: list[str] = []
    beyond_envelope: list[str] = []
    within_envelope: set[int] = set()
    for out_idx, (name, actuals, refs, stat) in enumerate(
        zip(output_names, actual_by_out, ref_by_out, stats, strict=True)
    ):
        allclose_ok = True
        cosine_ok = True
        for batch_idx, (a, r) in enumerate(zip(actuals, refs, strict=True)):
            batch_allclose = bool(np.allclose(a, r, rtol=rtol, atol=atol))
            batch_cosine = (
                min_cosine_similarity is None
                or _cosine_similarity(a, r) >= min_cosine_similarity
            )
            if batch_allclose and batch_cosine:
                continue
            if envelope is not None:
                distance = float(
                    np.linalg.norm(
                        np.asarray(a, dtype=np.float64)
                        - np.asarray(r, dtype=np.float64)
                    )
                )
                radius = envelope.radius(batch_idx)[out_idx]
                if distance <= _ENVELOPE_FACTOR * radius:
                    within_envelope.add(batch_idx)
                    continue
                beyond_envelope.append(
                    f"{name} batch {batch_idx} (l2={distance:.3e}, envelope={radius:.3e})"
                )
            allclose_ok = allclose_ok and batch_allclose
            cosine_ok = cosine_ok and batch_cosine
        if not allclose_ok:
            failures.append(
                f"{name} (max_abs={stat.max_abs_diff:.3e}, max_rel={stat.max_rel_diff:.3e}, "
                f"rtol={rtol:.1e}, atol={atol:.1e})"
            )
        if not cosine_ok:
            failures.append(
                f"{name} (cosine={stat.cosine_similarity:.6f} < {min_cosine_similarity:.6f})"
            )
    if failures:
        message = f"ONNX verification {stage} parity failed: " + "; ".join(failures)
        if envelope is not None:
            message += (
                f". The differences exceed {_ENVELOPE_FACTOR:g} times what moving every "
                f"QuantizeLinear rounding boundary by rounding_margin={envelope.margin:g} "
                "steps changes: " + "; ".join(beyond_envelope) + ". Biases off the "
                "integer accumulator grid cause such differences between float and "
                "integer kernels; see meristax.quantize.align_biases."
            )
        raise ValueError(message)
    return len(within_envelope)


def _parse_ort_profile(
    profile_path: str,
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
    seen: set[tuple[tuple[object, object], ...]] = set()
    open_nodes: list[tuple[int, tuple[object, object], str, list[Any]]] = []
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
        body: list[Any] = []
        if op_name in _SUBGRAPH_OPS:
            while open_nodes and open_nodes[-1][0] >= start:
                body.append(open_nodes.pop())
        identity = (event.get("name"), args.get("node_index"))
        open_nodes.append((start, identity, op_name, body))

    stack: list[tuple[tuple[tuple[object, object], ...], Any]] = [
        ((), node) for node in open_nodes
    ]
    while stack:
        parents, (_, identity, op_name, body) = stack.pop()
        path = (*parents, identity)
        if path in seen:
            continue
        seen.add(path)
        stack.extend((path, node) for node in body)
        if op_name in _FUSED_QUANT_OPS:
            fused[op_name] += 1
        elif op_name in _FLOAT_KERNEL_OPS:
            float_kernels[op_name] += 1
        elif op_name in _QDQ_OPS:
            remaining_qdq[op_name] += 1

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
    providers: Sequence[str] = ("CPUExecutionProvider",),
    rtol: float | None = None,
    atol: float | None = None,
    min_cosine_similarity: float | None = None,
    require_qdq_fusion: bool = False,
    rounding_margin: float = 1e-4,
) -> OnnxVerificationReport:
    """Validate structure, graph hygiene, dual-pass ORT parity, and Q/DQ fusion.

    Pass A compares the unoptimized graph with ``fn(model, *batch)`` and Pass B
    the optimized graph with the unoptimized one, each within *rtol*, *atol* and
    *min_cosine_similarity*. On a graph with ``QuantizeLinear`` nodes, a batch
    outside those tolerances still passes when its outputs differ by no more
    than twice what moving every rounding boundary by *rounding_margin*
    quantization steps changes: evaluations that order their floating-point
    operations differently round a value on a boundary to either neighbour, and
    the following layers amplify that single step. The report counts those
    batches per pass. ``rounding_margin=0`` keeps only the tolerances.

    Raises:
        ValueError: If a batch fails both checks, the graph leaks PRNG,
            rematerialization or custom JAX operators, or *require_qdq_fusion*
            is set and no operator was fused.
    """
    if not sample_batches:
        raise ValueError("verify_onnx requires at least one sample batch.")
    if not (np.isfinite(rounding_margin) and rounding_margin >= 0):
        raise ValueError(
            f"rounding_margin must be a finite number >= 0, got {rounding_margin!r}."
        )
    if has_compute_layers(model):
        raise ValueError(
            "meristax.onnx.verify_onnx does not support models containing "
            "low-precision compute layers; call meristax.quantize.strip_compute(model) "
            "before verifying."
        )

    onnx, ort = _import_verify_deps()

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

    raw_qdq_counter: Counter[str] = Counter()
    leaked_ops: list[str] = []
    for node in _iter_proto_nodes(model_proto):
        op_type = str(node.op_type)
        domain = str(node.domain)
        if op_type in _QDQ_OPS:
            raw_qdq_counter[op_type] += 1
        if (
            op_type.startswith(("RandomUniform", "RandomNormal"))
            or op_type == "Bernoulli"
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

    # Reference evaluation without importing meristax.quantize or lignax on float models.
    ref_model = resolve_unwrapped(model)
    jax_fn = eqx.filter_jit(fn)
    jax_by_out: list[list[np.ndarray]] = [[] for _ in output_names]
    normalized_batches: list[tuple[np.ndarray, ...]] = []

    for batch in sample_batches:
        if isinstance(batch, (np.ndarray, jax.Array)) or not isinstance(
            batch, (tuple, list)
        ):
            raise TypeError(
                "Each item in sample_batches must be a tuple or list of input arrays "
                f"(for example [(x,)]), got {type(batch).__name__}."
            )
        batch_tuple = tuple(np.asarray(arr) for arr in batch)
        if len(batch_tuple) != len(input_names):
            raise ValueError(
                f"Sample batch has {len(batch_tuple)} input(s), but ONNX graph "
                f"expects {len(input_names)} ({input_names})."
            )
        normalized_batches.append(batch_tuple)
        jax_raw = jax_fn(ref_model, *tuple(jnp.asarray(arr) for arr in batch_tuple))
        jax_outs = _normalize_outputs(jax_raw, len(output_names))
        for idx, arr in enumerate(jax_outs):
            jax_by_out[idx].append(arr)

    # Pass A: ORT_DISABLE_ALL vs JAX reference
    sess_a_opts = ort.SessionOptions()
    sess_a_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess_a = ort.InferenceSession(
        session_source, sess_options=sess_a_opts, providers=list(providers)
    )
    pass_a_by_out: list[list[np.ndarray]] = [[] for _ in output_names]
    for batch_tuple in normalized_batches:
        feeds = {name: arr for name, arr in zip(input_names, batch_tuple, strict=True)}
        ort_outs = sess_a.run(output_names, feeds)
        for idx, arr in enumerate(ort_outs):
            pass_a_by_out[idx].append(np.asarray(arr))

    opt_off_vs_jax = tuple(
        _compute_output_stats(name, pass_a_by_out[idx], jax_by_out[idx])
        for idx, name in enumerate(output_names)
    )
    envelope = (
        _RoundingEnvelope(
            ort=ort,
            model_proto=model_proto,
            external_data_dir=external_data_dir,
            providers=providers,
            margin=float(rounding_margin),
            input_names=input_names,
            output_names=output_names,
            batches=normalized_batches,
            unshifted_by_out=pass_a_by_out,
        )
        if rounding_margin > 0 and raw_qdq_counter["QuantizeLinear"]
        else None
    )
    pass_a_rounding_batches = _check_batch_tolerances(
        stage="Pass A (ORT_DISABLE_ALL vs JAX)",
        output_names=output_names,
        actual_by_out=pass_a_by_out,
        ref_by_out=jax_by_out,
        stats=opt_off_vs_jax,
        rtol=1e-4 if rtol is None else rtol,
        atol=1e-4 if atol is None else atol,
        min_cosine_similarity=min_cosine_similarity,
        envelope=envelope,
    )

    # Pass B: ORT_ENABLE_ALL vs Pass A, with profiler telemetry on Q/DQ graphs
    sess_b_opts = ort.SessionOptions()
    sess_b_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_b_opts.add_session_config_entry("session.qdq_matmulnbits_accuracy_level", "0")

    run_profiler = bool(raw_qdq_ops) or require_qdq_fusion
    fused_quant_ops: dict[str, int] = {}
    float_kernel_ops: dict[str, int] = {}
    remaining_qdq_ops: dict[str, int] = {}
    pass_b_by_out: list[list[np.ndarray]] = [[] for _ in output_names]

    with tempfile.TemporaryDirectory(prefix="meristax-ort-profile-") as prof_dir:
        if run_profiler:
            sess_b_opts.enable_profiling = True
            sess_b_opts.profile_file_prefix = str(Path(prof_dir) / "ort_profile")
        sess_b = ort.InferenceSession(
            session_source, sess_options=sess_b_opts, providers=list(providers)
        )
        profile_file: str | None = None
        try:
            for batch_tuple in normalized_batches:
                feeds = {
                    name: arr
                    for name, arr in zip(input_names, batch_tuple, strict=True)
                }
                ort_outs = sess_b.run(output_names, feeds)
                for idx, arr in enumerate(ort_outs):
                    pass_b_by_out[idx].append(np.asarray(arr))
        finally:
            if run_profiler:
                profile_file = sess_b.end_profiling()
                try:
                    if profile_file and Path(profile_file).is_file():
                        fused_quant_ops, float_kernel_ops, remaining_qdq_ops = (
                            _parse_ort_profile(profile_file)
                        )
                finally:
                    if profile_file:
                        Path(profile_file).unlink(missing_ok=True)

    if require_qdq_fusion and sum(fused_quant_ops.values()) == 0:
        raise ValueError(
            "ONNX Runtime fused 0 quantized operators under ORT_ENABLE_ALL "
            f"(require_qdq_fusion=True; raw_qdq_ops={raw_qdq_ops}, "
            f"float_kernel_ops={float_kernel_ops}, "
            f"remaining_qdq_ops={remaining_qdq_ops})."
        )

    opt_on_vs_opt_off = tuple(
        _compute_output_stats(name, pass_b_by_out[idx], pass_a_by_out[idx])
        for idx, name in enumerate(output_names)
    )
    pass_b_rtol = (1e-2 if is_quantized_graph else 1e-4) if rtol is None else rtol
    pass_b_atol = (1e-2 if is_quantized_graph else 1e-4) if atol is None else atol
    pass_b_cos = (
        (0.999 if is_quantized_graph else None)
        if min_cosine_similarity is None
        else min_cosine_similarity
    )
    pass_b_rounding_batches = _check_batch_tolerances(
        stage="Pass B (ORT_ENABLE_ALL vs ORT_DISABLE_ALL)",
        output_names=output_names,
        actual_by_out=pass_b_by_out,
        ref_by_out=pass_a_by_out,
        stats=opt_on_vs_opt_off,
        rtol=pass_b_rtol,
        atol=pass_b_atol,
        min_cosine_similarity=pass_b_cos,
        envelope=envelope,
    )

    return OnnxVerificationReport(
        profile=profile,
        opset=opset,
        batches_tested=len(normalized_batches),
        raw_qdq_ops=raw_qdq_ops,
        fused_quant_ops=fused_quant_ops,
        float_kernel_ops=float_kernel_ops,
        remaining_qdq_ops=remaining_qdq_ops,
        opt_off_vs_jax=opt_off_vs_jax,
        opt_on_vs_opt_off=opt_on_vs_opt_off,
        rounding_margin=float(rounding_margin),
        opt_off_vs_jax_rounding_batches=pass_a_rounding_batches,
        opt_on_vs_opt_off_rounding_batches=pass_b_rounding_batches,
    )


__all__ = [
    "OnnxVerificationReport",
    "OutputDiffStats",
    "verify_onnx",
]
