"""Independent paired score checks and reload of a complete precision menu."""

import json
from statistics import NormalDist

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import meristax.quantize as mxq
from meristax.quantize._paired import paired_score, tango_limits


def test_tango_bounds_match_analytic_boundaries_and_encoder_counts():
    z = NormalDist().inv_cdf(0.95)
    assert tango_limits(26, 33, 512, z=z) == pytest.approx(
        (-0.01121529692, 0.03894396065)
    )
    for n in range(1, 17):
        limit = z * z / (n + z * z)
        assert tango_limits(0, 0, n, z=z) == pytest.approx((-limit, limit))
        assert tango_limits(0, n, n, z=z) == pytest.approx((1 - 2 * limit, 1))
        for b in range(n + 1):
            for c in range(n - b + 1):
                lo, hi = tango_limits(b, c, n, z=z)
                assert -1 <= lo <= (c - b) / n <= hi <= 1
                assert (lo, hi) == pytest.approx(
                    tuple(-x for x in reversed(tango_limits(c, b, n, z=z)))
                )
    with pytest.raises(ValueError, match="counts"):
        tango_limits(1, 2, 2, z=z)
    x = np.ones(512, dtype=np.int32)
    y = np.ones(512, dtype=jnp.bfloat16)
    for binary in (False, True):
        s = paired_score(
            x, y, binary=binary, higher_is_better=True, alpha=0.05, seed=10
        )
        assert s.decision(0.005) == "inconclusive"
        assert s.decision(0.006) == ("pass" if binary else "inconclusive")


def test_paired_bootstrap_resamples_independent_units_together():
    x = np.arange(50.0) * 10
    y = x + np.tile([0, 2], 25)
    score = paired_score(
        x, y, binary=False, higher_is_better=False, alpha=0.05, seed=42
    )
    assert score.drop == 1 and score.losses == 25
    assert (score.lower, score.upper) == pytest.approx((0.76, 1.24), abs=0.04)
    with pytest.raises(ValueError, match="overflow"):
        paired_score(
            np.array([1e308]),
            np.array([-1e308]),
            binary=False,
            higher_is_better=False,
            alpha=0.05,
            seed=42,
        )


def _batch(split, n=16):
    x = jax.random.normal(jax.random.key(n), (n, 128))
    return mxq.PTQBatch(tuple(f"{split}-{i}" for i in range(n)), x, jnp.zeros(n))


def _compare(tmp_path, **options):
    net = eqx.nn.Linear(128, 8, key=jax.random.key(42))
    return mxq.compare_ptq(
        net,
        options.pop("forward", lambda m, x: jax.vmap(m)(x)),
        calibration=[_batch("fit", 32)],
        evaluation=options.pop("evaluation", [_batch("dev")]),
        metric=options.pop("metric", lambda y, t: jnp.isfinite(y).all(axis=1)),
        directory=tmp_path / "trials",
        **options,
    )


@pytest.mark.parametrize(
    ("values", "reason"),
    [
        (np.ma.array([1.0, 0.0], mask=[True, False]), "unmasked"),
        (np.array([complex(1, np.nan), 0]), "real numbers"),
        (np.array([2**53 + 1, 0], np.int64), "exactly representable"),
        (np.array([2**64 - 1, 0], np.uint64), "exactly representable"),
    ],
)
def test_metric_cannot_discard_invalid_units_before_pairing(values, reason):
    with pytest.raises(ValueError, match=reason):
        paired_score(
            np.ones(2), values, binary=False, higher_is_better=True, alpha=0.05, seed=0
        )


def test_reused_metric_buffer_preserves_each_batch(tmp_path):
    buffer = np.empty(2)

    def metric(_, labels):
        buffer[:] = labels
        return buffer

    result = mxq.compare_ptq(
        eqx.nn.Linear(128, 8, key=jax.random.key(42)),
        lambda m, x: jax.vmap(m)(x),
        calibration=[],
        evaluation=[
            mxq.PTQBatch(("a", "b"), jnp.ones((2, 128)), [1, 1]),
            mxq.PTQBatch(("c", "d"), jnp.zeros((2, 128)), [0, 0]),
        ],
        metric=metric,
        directory=tmp_path / "trials",
    )
    score = result.trials[0].score
    assert score is not None and score.reference == score.candidate == 0.5


def test_incompatible_groups_report_the_projection_and_do_not_stop_the_menu(tmp_path):
    model = eqx.nn.Sequential([eqx.nn.Linear(96, 8, key=jax.random.key(42))])
    data = jax.random.normal(jax.random.key(1), (64, 96))
    report = mxq.compare_ptq(
        model,
        lambda m, x: jax.vmap(m)(x),
        calibration=[mxq.PTQBatch(tuple(map(str, range(48))), data[:48])],
        evaluation=[mxq.PTQBatch(tuple(map(str, range(48, 64))), data[48:])],
        metric=lambda y, _: y[:, 0] > 0,
        directory=tmp_path / "trials",
    )
    for trial in report.trials[:2]:
        assert trial.score is not None
    for trial, width in zip(report.trials[2:], (128, 64), strict=True):
        assert trial.status == "failed"
        assert trial.reason and "layers.0.weight" in trial.reason
        assert "(8, 96)" in trial.reason and str(width) in trial.reason


def test_process_local_ids_cannot_qualify_a_distributed_split(tmp_path, monkeypatch):
    monkeypatch.setattr(jax, "process_count", lambda: 2)
    with pytest.raises(ValueError, match="single JAX process"):
        _compare(tmp_path)
    assert not (tmp_path / "trials").exists()


def test_inconclusive_confirmation_stops_after_one_holdout(tmp_path):
    opened = []

    def final():
        opened.append(True)
        return [_batch("holdout", 512)]

    monitored = [f"{split}-{i}" for split in ("dev", "holdout") for i in range(10)]
    result = _compare(
        tmp_path,
        mode="two_stage",
        max_quality_drop=0.005,
        holdout=final,
        monitoring_groups={"seen": monitored, "missing": []},
    )
    assert len(result.trials) == 4 and all(
        t.status == "screened" for t in result.trials
    )
    assert result.confirmation.status == "inconclusive"
    assert result.selected is None and opened == [True]
    for trial, candidates in ((result.trials[0], 4), (result.confirmation, 1)):
        z = NormalDist().inv_cdf(1 - 0.05 / (candidates * 2))
        assert trial.groups["seen"].lower == pytest.approx(-(z**2) / (10 + z**2))
    assert result.confirmation.serialized_artifact_bytes == min(
        t.serialized_artifact_bytes for t in result.trials
    )
    assert all(t.resident_bytes >= t.logical_packed_bytes for t in result.trials)
    context = result.trials[-1].provenance["context"]
    assert context["solver"]["percdamp"] == 0.01
    assert context["protocol"]["versions"]["jax"] == jax.__version__
    data = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    result = mxq.PTQComparison.from_dict(data)
    assert result.to_dict() == data
    assert result.confirmation is not None and result.confirmation.reason is not None
    data["selected"] = result.confirmation.recipe
    with pytest.raises(ValueError, match="selection"):
        mxq.PTQComparison.from_dict(data)
    data["confirmation"]["artifact_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="screened checkpoint"):
        mxq.PTQComparison.from_dict(data)

    summary = result.summary()
    assert result.confirmation.reason in summary and "selected: none" in summary
    directory = tmp_path / "trials"
    template = eqx.nn.Linear(128, 8, key=jax.random.key(42))
    with pytest.raises(ValueError, match="selected no checkpoint"):
        result.load_selected(template, directory=directory)
    # A same-size edit must be caught before a valid checkpoint is deserialized.
    trial = result.trials[0]
    weights = directory / trial.recipe / "model.safetensors"
    data = bytearray(weights.read_bytes())
    data[-1] ^= 1
    weights.write_bytes(data)
    with pytest.raises(ValueError, match="Artifact changed"):
        trial.load_weights(template, directory=directory)


def test_no_holdout_for_impossible_budget_and_no_split_reuse(tmp_path):
    def forbidden():
        pytest.fail("No candidate should reach holdout")

    result = _compare(
        tmp_path,
        mode="two_stage",
        max_quality_drop=0.1,
        holdout=forbidden,
        max_file_bytes=1,
    )
    assert all(t.status == "over_budget" for t in result.trials)
    with pytest.raises(ValueError, match="overlapping"):
        _compare(
            tmp_path / "reuse",
            mode="two_stage",
            max_quality_drop=0.1,
            holdout=lambda: [_batch("fit")],
        )

    def change_checkpoint(_):
        for path in (tmp_path / "changed" / "trials").glob("*/config.json"):
            path.write_bytes(path.read_bytes() + b" ")
        return {}

    with pytest.raises(ValueError, match="Artifact changed"):
        _compare(
            tmp_path / "changed",
            mode="two_stage",
            max_quality_drop=0.1,
            holdout=forbidden,
            measure=change_checkpoint,
        )


@pytest.mark.parametrize("rare_count", [0, 8])
def test_fixed_menu_requires_group_support_and_selects_by_file_size(
    tmp_path, rare_count
):
    result = _compare(
        tmp_path,
        mode="fixed_menu",
        max_quality_drop=0.5,
        primary_groups={"rare": [f"dev-{i}" for i in range(rare_count)]},
    )
    assert mxq.PTQComparison.from_dict(result.to_dict()).to_dict() == result.to_dict()
    # All paired outcomes agree. The simultaneous level counts all four recipes.
    z = NormalDist().inv_cdf(1 - 0.05 / 4)
    for trial in result.trials:
        assert trial.score.upper == pytest.approx(z**2 / (16 + z**2))
        if rare_count:
            assert trial.groups["rare"].upper == pytest.approx(
                z**2 / (rare_count + z**2)
            )
            assert trial.status == "pass"
        else:
            assert trial.groups["rare"] is None and "rare" in trial.reason
    if not rare_count:
        assert result.selected is None
        return

    directory = tmp_path / "trials"
    sizes = {
        t.recipe: sum(
            p.stat().st_size for p in (directory / t.recipe).iterdir() if p.is_file()
        )
        for t in result.trials
    }
    assert result.selected == min(sizes, key=sizes.__getitem__)
    template = eqx.nn.Linear(128, 8, key=jax.random.key(42))
    restored = result.load_selected(template, directory=directory)
    assert restored.weight.logical_shape == (8, 128)


def test_holdout_replays_the_validated_batches_and_ids(tmp_path):
    development = [_batch("dev", 32)]
    ids = [f"final-{i}" for i in range(32)]
    labels = jnp.ones(32)
    holdout = [mxq.PTQBatch(ids, jnp.ones((32, 128)), labels)]

    def metric(_, targets):
        if targets is labels:
            # Reusing caller-owned lists must not substitute development rows.
            ids.clear()
            holdout[:] = development
        return targets

    result = mxq.compare_ptq(
        eqx.nn.Linear(128, 8, key=jax.random.key(42)),
        lambda m, x: jax.vmap(m)(x),
        calibration=[],
        evaluation=development,
        metric=metric,
        mode="two_stage",
        holdout=lambda: holdout,
        max_quality_drop=0.1,
        directory=tmp_path / "trials",
    )
    assert not ids
    assert result.confirmation is not None and result.confirmation.status == "pass"
    score = result.confirmation.score
    assert score is not None and score.reference == score.candidate == 1


def test_monitoring_can_veto_an_aggregate_pass_in_inference_mode(tmp_path):
    linear = eqx.nn.Linear(128, 1, use_bias=False, key=jax.random.key(42))
    weight = jnp.zeros_like(linear.weight).at[0, :2].set(jnp.array([1.0, 0.003]))
    net = eqx.nn.Sequential(
        [eqx.tree_at(lambda m: m.weight, linear, weight), eqx.nn.Dropout(0.5)]
    )
    # Only the rare examples use the second coefficient, which rounds to zero.
    inputs = jax.nn.one_hot((jnp.arange(512) < 20).astype(jnp.int32), 128)
    ids = tuple(map(str, range(len(inputs))))
    result = mxq.compare_ptq(
        net,
        lambda m, x: jax.vmap(m)(x),
        calibration=[],
        evaluation=[mxq.PTQBatch(ids, inputs)],
        metric=lambda y, _: y[:, 0] > 0,
        mode="fixed_menu",
        max_quality_drop=0.1,
        directory=tmp_path / "veto",
        monitoring_groups={"rare": ids[:20], "missing": []},
    )
    trial = result.trials[0]
    assert net.layers[1].inference is False
    assert trial.score is not None
    assert trial.score.losses == 20 and trial.score.decision(0.1) == "pass"
    z = NormalDist().inv_cdf(1 - 0.05 / (4 * 2))
    assert trial.groups is not None and trial.groups["rare"] is not None
    assert trial.groups["rare"].lower == pytest.approx((20 - z**2) / (20 + z**2))
    assert trial.groups["missing"] is None
    assert result.selected is None and trial.status == "fail"
    assert trial.reason and "rare" in trial.reason


@pytest.mark.parametrize(
    "options",
    [
        {"primary_groups": {"rare": "unit"}},
        {"monitoring_groups": {"rare": iter(["unit"])}},
        pytest.param(
            {"evaluation": [mxq.PTQBatch({"a", "b"}, np.zeros((2, 128)))]},  # ty: ignore[invalid-argument-type]
            id="unordered-ids",
        ),
        {"seed": -1},
        {"kappa": True},
        {"forward": None},
        {"metric": None},
        {"mode": "two_stage", "max_quality_drop": 0.5, "holdout": []},
        {"measure": True},
        {"limits": {"p95_ms": 3}},
        {"measure": lambda _: {}, "limits": [("p95_ms", 3)]},
        {"measure": lambda _: {}, "limits": {"p95_ms": -1}},
    ],
)
def test_rejects_ambiguous_protocols_before_writing_artifacts(tmp_path, options):
    with pytest.raises(ValueError):
        _compare(tmp_path, **options)
    assert not (tmp_path / "trials").exists()


@pytest.mark.parametrize("separate", [True, False])
@pytest.mark.parametrize("method", ["gptq", "mse"])
def test_fitted_damage_matches_explicit_replay(separate, method):
    import lignax

    x = jax.random.normal(jax.random.key(42), (32, 64))
    model = eqx.nn.Linear(64, 8, key=jax.random.key(4))
    spec = lignax.presets.w4_per_channel

    def forward(net, x):
        return jax.vmap(net)(x)

    batches = [
        mxq.PTQBatch([str(i) for i in range(k, k + 16)], x[k : k + 16]) for k in (0, 16)
    ]
    fit = batches[:1] if separate else batches
    scoring = batches[1:] if separate else None
    table = mxq.score_fitted(
        model,
        {"w4": spec, "float": None},
        forward,
        fit,
        score_batches=scoring,
        method=method,
    )
    assert table.metadata["fit_count"]["weight"] == (16 if separate else 32)
    assert table.metadata["scoring"] == ("independent" if separate else "in_sample")
    assert model.bias is not None
    assert table.metadata["fixed_storage_bits"] == 8 * model.bias.nbytes
    net, _ = mxq.quantize_ptq(
        model,
        forward,
        [b.inputs for b in fit],
        weights=mxq.WeightPTQConfig(spec, method=method, bias_correction=False),
    )
    assert isinstance(net.weight, lignax.QArray)
    test = x[16:] if separate else x
    # The quadratic score uses highest-precision products. Default TF32
    # rounding of two near-equal outputs can dominate their difference.
    with jax.default_matmul_precision("highest"):
        diff = forward(model, test) - mxq.call_resolved(net, lambda f: forward(f, test))
    delta = np.asarray(model.weight, np.float64) - np.asarray(
        net.weight.dequantize(), np.float64
    )
    expected = np.asarray(test) @ delta.T
    np.testing.assert_allclose(diff, expected, rtol=1e-4, atol=1e-6)
    assert table.groups[0].candidates[0].damage == pytest.approx(
        np.sum(expected**2) / len(test), rel=1e-4, abs=1e-6
    )
    with pytest.raises(ValueError, match="overlapping"):
        mxq.score_fitted(model, {"w4": spec}, forward, fit, score_batches=fit)


def test_sparse_or_unresolved_bootstrap_tails_cannot_qualify():
    for n, alpha in ((2, 0.05), (40, 0.0001)):
        score = paired_score(
            np.arange(n),
            np.zeros(n),
            binary=False,
            higher_is_better=True,
            alpha=alpha,
            seed=1,
        )
        assert score.uncertainty_reason and score.decision(100) == "inconclusive"


@pytest.mark.parametrize(
    "values",
    [
        pytest.param(None, id="no-mapping"),
        pytest.param({}, id="missing-resource"),
        pytest.param({"p95_ms": 1, 3: 0}, id="invalid-extra-key"),
        pytest.param({"p95_ms": True}, id="boolean"),
        pytest.param({"p95_ms": np.complex128(complex(1, np.nan))}, id="complex"),
        pytest.param({"p95_ms": np.ma.masked}, id="masked"),
        pytest.param({"p95_ms": np.nan}, id="nonfinite"),
    ],
)
def test_invalid_measurements_cannot_qualify_a_checkpoint(tmp_path, values):
    with pytest.raises(ValueError, match="measure"):
        _compare(
            tmp_path,
            mode="fixed_menu",
            max_quality_drop=0.5,
            measure=lambda _: values,
            limits={"p95_ms": 3},
        )


def test_runtime_limits_precede_quality_and_preserve_provenance(tmp_path):
    settings = {"input_shape": [128]}

    def measure(_):
        settings["input_shape"][0] = 256
        return {"p95_ms": np.float32(3.2), "bytes": np.int64(2**53 + 1)}

    result = _compare(
        tmp_path,
        measure=measure,
        limits={"p95_ms": 3, "bytes": 2**53},
        model_config=settings,
        provenance=settings,
    )
    assert result.protocol["source"] == {"input_shape": [128]}
    for trial in result.trials:
        assert trial.status == "over_budget" and trial.score is None
        assert trial.reason == "p95_ms, bytes"
        path = tmp_path / "trials" / trial.recipe / "config.json"
        assert json.loads(path.read_text())["model_config"] == {"input_shape": [128]}
    assert "p95_ms=3.2" in result.summary()


@pytest.mark.parametrize(
    "extra",
    [None, float("nan"), np.array([np.nan], dtype=jnp.bfloat16)],
    ids=["logits", "scalar", "host-bfloat16"],
)
def test_metric_cannot_hide_nonfinite_predictions(tmp_path, extra):
    def forward(net, x):
        logits = jax.vmap(net)(x)
        return (logits * jnp.nan if extra is None else logits, extra)

    with pytest.raises(ValueError, match="Nonfinite predictions"):
        mxq.compare_ptq(
            eqx.nn.Linear(128, 8, key=jax.random.key(42)),
            forward,
            calibration=[],
            evaluation=[_batch("dev")],
            metric=lambda y, t: jnp.argmax(y[0], axis=1) == t,
            directory=tmp_path / "invalid",
        )
