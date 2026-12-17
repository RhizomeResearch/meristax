"""Qualify CPU projections, mobile convolutions or a reloaded DINOv2 encoder.

Run on an idle host with JAX_PLATFORMS=cpu. Each JSON line describes one
session. Calibration and verification use distinct inputs.
"""

import argparse
import hashlib
import json
from dataclasses import replace
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import equinox as eqx
import jax
import jax.numpy as jnp
import jax2onnx
import lignax
import numpy as np
import onnx
import onnxruntime as ort

import meristax.onnx as mxonnx
import meristax.quantize as mxq
from meristax._io import read_verified, sha256_file
from meristax.onnx._verify import _iter_proto_nodes, _parse_ort_profile


def _session(path, level, *, profile=False):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.log_severity_level = 3
    if level == "off":
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    elif level is not None:
        options.add_session_config_entry(
            "session.qdq_matmulnbits_accuracy_level", level
        )
    if profile:
        options.enable_profiling = True
        options.profile_file_prefix = str(path.parent / "trace")
        options.optimized_model_filepath = str(path.parent / "optimized.onnx")
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def _memory_kib(field):
    status = Path("/proc/self/status")
    if status.exists():
        for line in status.read_text().splitlines():
            if line.startswith(field + ":"):
                return int(line.split()[1])
    return None


def _measure(path, batches, level, repeats):
    # Time a clean session. Serializing an optimized graph changes the load cost.
    start = perf_counter()
    session = _session(path, level)
    load_ms = 1e3 * (perf_counter() - start)
    peak = _memory_kib("VmHWM")
    session.run(None, {"x": batches[0]})
    times = []
    outputs = []
    for batch in batches:
        feeds = {"x": batch}
        for _ in range(repeats):
            start = perf_counter()
            (out,) = session.run(None, feeds)
            times.append(1e6 * (perf_counter() - start))
        outputs.append(out)
    rss = _memory_kib("VmRSS")
    del session
    probe = _session(path, level, profile=True)
    (reopened,) = probe.run(None, {"x": batches[0]})
    fused, floating, remaining = _parse_ort_profile(probe.end_profiling())
    np.testing.assert_array_equal(outputs[0], reopened)
    graph = onnx.load(path.parent / "optimized.onnx", load_external_data=False)
    levels = [
        next((a.i for a in n.attribute if a.name == "accuracy_level"), None)
        for n in _iter_proto_nodes(graph)
        if n.op_type == "MatMulNBits"
    ]
    return np.concatenate(outputs), {
        "requested_level": level,
        "matmulnbits_attributes": levels,
        "fused": fused,
        "floating": floating,
        "remaining_qdq": remaining,
        "load_ms": load_ms,
        "process_peak_after_load_kib": peak,
        "process_warm_rss_kib": rss,
        "latency_us_p50": float(np.median(times)),
        "latency_us_p95": float(np.percentile(times, 95)),
        "examples_per_second": len(batches[0]) * 1e6 / np.mean(times),
    }


def _batched(model, x):
    return jax.vmap(model)(x) if x.ndim == 2 else jax.vmap(jax.vmap(model))(x)


def _scan(model, x):
    return jax.lax.map(jax.vmap(model), x)


def _w4_spec(width=None):
    spec = lignax.presets.w4_per_channel
    if width is None:
        return spec
    scale = replace(spec.encoding.scales[0], granularity=lignax.Block(-1, width))
    return replace(spec, encoding=replace(spec.encoding, scales=(scale,)))


def _projections(model, x, forward):
    yield "float", model
    for width in (None,) if forward is _scan else (None, 128, 64):
        net, _ = mxq.quantize_ptq(
            model, weights=mxq.WeightPTQConfig(_w4_spec(width), method="rtn")
        )
        yield f"w4_g{width}" if width else "w4", net
    if forward is _scan:
        net, _ = mxq.quantize_ptq(
            model,
            weights=mxq.WeightPTQConfig(lignax.presets.w8_per_channel, method="rtn"),
        )
        yield "w8", net
        plan = mxq.activation_plan(net, lignax.presets.a8_static_per_tensor)
        calibration = np.random.default_rng(7).standard_normal(
            x.shape, dtype=np.float32
        )
        net, _ = mxq.calibrate_activations(
            net, plan, _batched, [(calibration,)], mode="static"
        )
        yield "w8a8", net


def _qualify(path, kind, net, forward, batches, repeats=1):
    four_bit = kind.startswith("w4")
    original = {}
    shape = batches[0].shape
    for optimize in (False, True) if four_bit else (False,):
        start = perf_counter()
        mxonnx.export_onnx(
            net,
            forward,
            inputs=[jax.ShapeDtypeStruct(shape, jnp.float32)],
            input_names=["x"],
            profile="ort_cpu",
            opset=21,
            optimize_w4=optimize,
            output_path=path,
        )
        export_ms = 1e3 * (perf_counter() - start)
        onnx.checker.check_model(str(path), full_check=True)
        report = mxonnx.verify_onnx(
            path, net, forward, [(x,) for x in batches], intra_op_num_threads=1
        )
        external = path.with_suffix(".onnx.data")
        graph_hash = sha256_file(path)
        data_hash = sha256_file(external) if external.exists() else None
        # ORT can also select MatMulNBits for weight-only W8.
        nbits = four_bit or kind in ("w8", "w8_rtn")
        levels = ("off", "0", "1", None, "4") if nbits else ("off", None)
        for level in levels:
            out, results = _measure(path, batches, level, repeats)
            if level == "off":
                reference = out
            if not optimize:
                original[level] = out
            if optimize and level in ("0", "1", "off"):
                np.testing.assert_allclose(out, original[level], rtol=1e-4, atol=1e-4)
            if nbits and level in ("0", "1"):
                np.testing.assert_allclose(out, reference, rtol=1e-4, atol=1e-4)
            results.update(
                kind=kind,
                optimize_w4=optimize,
                shape=shape,
                output_shape=out.shape,
                model_bytes=path.stat().st_size,
                onnx_sha256=graph_hash,
                external_sha256=data_hash,
                external_bytes=external.stat().st_size if external.exists() else 0,
                export_ms=export_ms,
                raw_qdq=report.raw_qdq_ops,
                verified_batches=report.batches_tested,
                verified_level=report.matmulnbits_accuracy_level,
                verified_threads=report.intra_op_num_threads,
                off_vs_jax=report.opt_off_vs_jax[0].max_abs_diff,
                on_vs_off=report.opt_on_vs_opt_off[0].max_abs_diff,
                min_cosine_off_vs_jax=report.opt_off_vs_jax[0].cosine_similarity,
                min_cosine_on_vs_off=report.opt_on_vs_opt_off[0].cosine_similarity,
                rounding_batches=[
                    report.opt_off_vs_jax_rounding_batches,
                    report.opt_on_vs_opt_off_rounding_batches,
                ],
                vs_original=float(np.max(np.abs(out - original[level]))),
                vs_off=float(np.max(np.abs(out - reference))),
            )
            yield out, results


def _run(path, model, forward, shape, repeats):
    x = np.random.default_rng(42).standard_normal(shape, dtype=np.float32)
    float_out = np.asarray(forward(model, jnp.asarray(x)))
    macs = int(x.size * float_out.shape[-1])
    for kind, net in _projections(model, x, forward):
        for out, results in _qualify(path, kind, net, forward, [x], repeats):
            if results["requested_level"] != "off" and (
                results["optimize_w4"] or kind == "w8a8"
            ):
                expected = "MatMulNBits" if results["optimize_w4"] else "QGemm"
                if results["fused"] != {expected: 1} or results["floating"]:
                    raise RuntimeError(
                        f"Expected a single {expected} for {kind}, got {results}"
                    )
            _emit(
                scan=forward is _scan,
                projection_macs=macs,
                fused_macs=macs if results["fused"] else 0,
                vs_float=float(np.max(np.abs(out - float_out))),
                **results,
            )


def _saved_index(checkpoints, provenance):
    path = checkpoints / "index.npz"
    expected = provenance.get("index_file_sha256")
    if not expected or not path.is_file():
        raise ValueError(
            "Exact index replay requires index.npz and its digest in report.json. "
            "Rerun ptq_comparison or omit --use-saved-index for the CPU control."
        )
    # 512 × 384 FP32 features use 768 KiB, plus labels and archive headers.
    data = read_verified(
        path, expected, max_bytes=1 << 20, label="PTQ index and labels"
    )
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        return archive["embeddings"], archive["labels"]


def _encoder(path, hub, checkpoints, *, use_saved_index):
    from benchmarks.ptq_comparison import embed, load_inputs, normalize, vote

    from meristax.quantize._compare import _inventory
    from meristax.serialization import load_weights, save_model

    source, data, digest = load_inputs(hub)
    report = mxq.PTQComparison.from_dict(
        json.loads((checkpoints / "report.json").read_text())
    )
    provenance = report.protocol["source"]
    if provenance["corpus_encoder_sha256"] != digest:
        raise ValueError(
            "PTQ checkpoints and retrieval index use different source encoders."
        )
    trials = {trial.recipe: trial for trial in report.trials}
    train, labels = data("train", 576)
    test, targets = data("test", 512)
    batches = np.split(test, 32)
    if use_saved_index:
        index, index_labels = _saved_index(checkpoints, provenance)
        if not np.array_equal(index_labels, labels[64:]):
            raise ValueError(
                "Saved index labels differ from the local CIFAR-10 corpus."
            )
    else:
        index, index_labels = embed(source, train[64:]), labels[64:]
    index_hash = hashlib.sha256(index.tobytes()).hexdigest()
    if use_saved_index and index_hash != provenance["index_sha256"]:
        raise ValueError("Saved embeddings differ from the PTQ index digest.")

    def features(m, x):
        return jax.vmap(lambda i: m.norm(m.features(i, inference=True)[0]))(x)

    for kind in ("float", "w8_rtn", "w8a8", "w4_gptq", "w4_gptq_g128", "w4_gptq_g64"):
        checkpoint_hash = None
        net = source
        if kind != "float":
            recipe = "w8_rtn" if kind == "w8a8" else kind
            trial = trials[recipe]
            checkpoint_hash = trial.artifact_sha256
            net = trial.load_weights(source, directory=checkpoints)
        if kind == "w8a8":
            plan = mxq.activation_plan(net, lignax.presets.a8_static_per_tensor)
            net, _ = mxq.calibrate_activations(
                net,
                plan,
                features,
                [(x,) for x in np.split(train[:64], 8)],
                mode="static",
            )
            saved = save_model(path.parent / kind, net, {})
            _, checkpoint_hash = _inventory(saved)
            net = load_weights(source, path=saved)
        ref = embed(net, test)
        baseline, _ = vote(ref, index, index_labels)
        for out, results in _qualify(path, kind, net, features, batches):
            z = normalize(out)
            pred, tied = vote(z, index, index_labels)
            _emit(
                source_sha256=digest,
                index_source="saved" if use_saved_index else "recomputed",
                index_sha256=index_hash,
                checkpoint_sha256=checkpoint_hash,
                examples=len(test),
                jax_correct=int((baseline == targets).sum()),
                ort_correct=int((pred == targets).sum()),
                predictions_changed=int((pred != baseline).sum()),
                ties=int(tied.sum()),
                mean_cosine=float(np.mean(np.sum(z * ref, axis=1))),
                **results,
            )


def _group_norms(model):
    return [
        layer
        for layer in jax.tree.leaves(
            model, is_leaf=lambda obj: isinstance(obj, eqx.nn.GroupNorm)
        )
        if isinstance(layer, eqx.nn.GroupNorm)
    ]


def _mobile(path, source, shape, repeats):
    from meristax.serialization import load_weights, save_model
    from meristax.vision.models.mobilenet import InvertedResidual

    block = isinstance(source, InvertedResidual)
    source = eqx.nn.inference_mode(source)
    name = "residual" if block else "mobilenetv3_small"
    norms = _group_norms(source)
    x = np.random.default_rng(42).standard_normal(shape, dtype=np.float32)
    calibration = np.random.default_rng(7).standard_normal(shape, dtype=np.float32)

    def forward(net, batch):
        if block:
            return jax.vmap(net)(batch)
        return jax.vmap(lambda image: net(image, inference=True))(batch)

    weights = mxq.WeightPTQConfig(
        _w4_spec(),
        method="rtn",
        bias_correction=False,
        allow_conv=True,
        min_in_features=1,
        include_head=True,
        include_embeddings=True,
    )
    dimensions = mxq.explain_ptq(source, weights=weights).filter_dimensions
    # A purely convolutional model has no eligible grouped W4 matrix.
    selections = {
        "channels": replace(weights, min_in_features=64),
        "fan_in": replace(weights, min_in_features=64, min_filter_fan_in=64),
    }
    if not block:
        for width in (64, 128):
            selections[f"g{width}"] = replace(weights, spec=_w4_spec(width))
    for policy, config in selections.items():
        report = mxq.explain_ptq(source, weights=config)
        if policy.startswith("g") and any(
            report.unselected_weights.get(key) != "conv_spatial_block"
            for key in dimensions
        ):
            raise RuntimeError(f"Unexpected grouped convolution selection for {policy}")
        _emit(
            model=name,
            policy=policy,
            selected=report.weight_site_count,
            unselected=report.unselected_weights,
            filter_dimensions=dimensions,
        )

    for kind in ("float", "w4", "w8a8"):
        net = source
        if kind != "float":
            spec = _w4_spec() if kind == "w4" else lignax.presets.w8_per_channel
            net, _ = mxq.quantize_ptq(source, weights=replace(weights, spec=spec))
        if kind == "w8a8":
            plan = mxq.activation_plan(
                net,
                lignax.presets.a8_static_per_tensor,
                include_conv_outputs=True,
                include_head=True,
                include_embeddings=True,
            )
            net, _ = mxq.calibrate_activations(
                net, plan, eqx.filter_jit(forward), [(calibration,)], mode="static"
            )
        saved = save_model(path.parent / name / kind, net, {})
        net = load_weights(source, path=saved)
        if not norms or not eqx.tree_equal(norms, _group_norms(net)):
            raise RuntimeError(f"GroupNorm changed in {name} with {kind}")
        size = sum(f.stat().st_size for f in saved.rglob("*") if f.is_file())
        if kind == "w4":
            profile = mxonnx.validate_onnx_profile(net, profile="ort_cpu")
            rejected = {issue.path: issue.code for issue in profile.issues}
            if rejected != dict.fromkeys(dimensions, "ort_cpu_int4_non_linear"):
                raise RuntimeError(f"Unexpected W4 convolution diagnostics: {rejected}")
            _emit(model=name, kind=kind, checkpoint_bytes=size, rejected=rejected)
            continue
        for _, result in _qualify(path, kind, net, forward, [x], repeats):
            if kind == "w8a8" and result["requested_level"] != "off":
                expected = {"QLinearConv": len(dimensions)}
                if not block:
                    expected["QGemm"] = 2
                if result["fused"] != expected or result["floating"]:
                    raise RuntimeError(f"Partial W8A8 dispatch on {name}: {result}")
            _emit(model=name, group_norms=len(norms), checkpoint_bytes=size, **result)


def _emit(**row):
    print(json.dumps(row, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=50)
    workload = parser.add_mutually_exclusive_group()
    workload.add_argument(
        "--mobile",
        action="store_true",
        help="Run the offline MobileNetV3 convolution checks",
    )
    workload.add_argument(
        "--encoder-results",
        type=Path,
        help="Reload PTQ outputs and run the fixed 32-batch DINOv2 workload",
    )
    parser.add_argument(
        "--use-saved-index",
        action="store_true",
        help="Replay the exact embeddings and labels from --encoder-results/index.npz "
        "instead of recomputing the CPU index",
    )
    parser.add_argument(
        "--hub", type=Path, default=Path.home() / ".cache/huggingface/hub"
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.use_saved_index and args.encoder_results is None:
        parser.error("--use-saved-index requires --encoder-results")
    packages = ("jax", "jax2onnx", "onnx", "onnxruntime", "lignax", "meristax")
    _emit(
        versions={p: version(p) for p in packages},
        exporter=jax2onnx.__file__,
        provider="CPUExecutionProvider",
        threads=1,
        opset=21,
        repeats=32 if args.encoder_results else args.repeats,
    )
    with TemporaryDirectory(dir=args.encoder_results) as directory:
        if args.mobile:
            from meristax.vision.models.mobilenet import (
                InvertedResidual,
                mobilenetv3_small,
            )

            path = Path(directory) / "mobile.onnx"
            key = jax.random.key(42)
            block = InvertedResidual(64, 3, 64, 64, False, "relu", 1, key=key)
            _mobile(path, block, (2, 64, 8, 8), args.repeats)
            small = eqx.filter_jit(mobilenetv3_small)(num_classes=10, key=key)
            _mobile(path, small, (2, 3, 32, 32), args.repeats)
            return
        if args.encoder_results:
            _encoder(
                Path(directory) / "encoder.onnx",
                args.hub,
                args.encoder_results,
                use_saved_index=args.use_saved_index,
            )
            return
        path = Path(directory) / "projection.onnx"
        key = jax.random.key(42)
        for width, bias in ((384, False), (1152, True)):
            model = eqx.nn.Linear(384, width, use_bias=bias, key=key, dtype=jnp.float32)
            for shape in ((16, 384), (2, 8, 384)):
                _run(path, model, _batched, shape, args.repeats)
        model = eqx.nn.MLP(
            128, 128, 128, 0, use_final_bias=False, key=key, dtype=jnp.float32
        )
        _run(path, model, _scan, (3, 8, 128), args.repeats)


if __name__ == "__main__":
    main()
