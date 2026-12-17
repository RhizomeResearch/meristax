"""Tests for the statistics runtime shared by calibration and post-training quantization."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import lignax
import numpy as np
import pytest

import meristax.quantize as mxq
import meristax.quantize._calibrate as calibrate
import meristax.quantize._collector_rt as rt
from meristax.core.implicit import DEQBlock
from meristax.core.layers import with_attention_implementation
from meristax.core.layers.attention import Attention
from meristax.finetune.config import TargetSpec
from meristax.finetune.peft.lora import LoRAConfig
from meristax.vision.layers.convolution import GenericGhostModule
from support.deq import DEQStep, affine_deq, deq_block
from support.jaxpr import primitive_names
from support.random_models import normal, random_module
from support.subprocesses import assert_succeeds, start_hosts, start_python


def test_package_uses_no_private_jax_api():
    for path in Path(mxq.__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [f"{node.module}.{alias.name}" for alias in node.names]
            elif isinstance(node, ast.Attribute):
                names = [node.attr]
            else:
                continue
            for name in names:
                assert "_src" not in name.split("."), f"{path.name}:{node.lineno}"


# --- Counters --------------------------------------------------------------------


def _u64(value: int, xp=np):
    return xp.asarray([value & 0xFFFFFFFF, value >> 32], dtype=xp.uint32)


@pytest.mark.parametrize("xp", [np, jnp], ids=["host", "device"])
@pytest.mark.parametrize(
    ("a", "b"),
    [
        (3, 4),
        (2**32 - 1, 1),
        (3_000_000_000, 3_000_000_000),
        (2**40 + 2**32 - 1, 2**33 + 2**32 - 1),
    ],
)
def test_split_counters_add_exactly_beyond_32_bits(xp, a, b):
    total = rt.add_u64(_u64(a, xp), _u64(b, xp))
    assert total.dtype == np.uint32
    assert rt.u64_to_int(total) == a + b


def test_flags_are_counted_in_chunks_that_cannot_overflow(monkeypatch):
    flags = np.random.default_rng(0).random((7, 3, 2)) < 0.5
    # Even one example can exceed the partial sum limit.
    monkeypatch.setattr(rt, "_MAX_FLAGS_PER_SUM", 3)
    assert rt.u64_to_int(rt.count_true(jnp.asarray(flags))) == flags.sum()
    np.testing.assert_array_equal(
        rt.u64_to_int(rt.count_true(jnp.asarray(flags), (0, 2), keepdims=True)),
        flags.sum((0, 2), keepdims=True),
    )


# --- Emission and harvesting -------------------------------------------------------


@dataclass(frozen=True)
class _WeightedSum:
    """Reducer returning the sum of ``x * w`` over all examples, and their number."""

    def observe(self, x, w):
        assert x.shape == w.shape
        return {
            "sum": jnp.sum(x * w, axis=0),
            "examples": rt.count_true(jnp.ones(x.shape[0], dtype=bool)),
        }

    def merge(self, a, b):
        return {
            "sum": a["sum"] + b["sum"],
            "examples": rt.add_u64(a["examples"], b["examples"]),
        }


def _probed(x, w, sink=None, tag="site"):
    rt.emit(x, w, reducer=_WeightedSum(), tag=tag, sink=sink)
    return 2 * x


_X = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
_W = np.asarray([1, -1, 2, 0.5], dtype=np.float32)

# Each forward maps the example function over the six rows of ``_X``; ``w`` is unmapped.
_FORWARDS = {
    "nested_vmap": lambda f: jax.vmap(jax.vmap(f, (0, None)), (0, None)),
    "inner_axis": lambda f: (
        lambda x, w: jax.vmap(jax.vmap(f, (1, None)), (0, None))(
            jnp.swapaxes(x, 1, 2), w
        )
    ),
    "jit": lambda f: jax.jit(jax.vmap(jax.vmap(f, (0, None)), (0, None))),
    "vmap_of_jit": lambda f: jax.vmap(jax.vmap(jax.jit(f), (0, None)), (0, None)),
    "remat": lambda f: jax.jit(
        jax.vmap(jax.vmap(jax.checkpoint(f), (0, None)), (0, None))
    ),
}


@pytest.mark.parametrize("transform", _FORWARDS.values(), ids=_FORWARDS)
def test_whole_batch_is_reduced_once(transform):
    calls = []
    out = transform(lambda x, w: _probed(x, w, calls.append))(_X, _W)
    jax.effects_barrier()
    np.testing.assert_array_equal(out, 2 * _X)
    (stats,) = calls
    np.testing.assert_array_equal(stats["sum"], (_X * _W).sum((0, 1)))
    assert rt.u64_to_int(stats["examples"]) == 6


def test_single_example_is_reported_eagerly():
    calls = []
    _probed(_X[0, 1], _W, calls.append)
    jax.effects_barrier()
    (stats,) = calls
    np.testing.assert_array_equal(stats["sum"], _X[0, 1] * _W)
    assert rt.u64_to_int(stats["examples"]) == 1


@jax.custom_jvp
def _identity_with_rule(x):
    return x


_identity_with_rule.defjvp(lambda primals, tangents: (primals[0], tangents[0]))


@pytest.mark.parametrize("outer", [lambda f: f, eqx.filter_jit], ids=["eager", "jit"])
def test_harvest_returns_the_statistics_the_callbacks_receive(outer):
    def forward(x, w, sinks):
        def example(x):
            x = _identity_with_rule(_probed(x, w, sinks.get("a"), "a"))
            x = jax.checkpoint(lambda y: _probed(y, w, sinks.get("b"), "b"))(x)
            # A second emission at a site is merged with the first.
            return jax.jit(lambda y: _probed(y, w, sinks.get("a"), "a"))(x)

        return {"y": jax.vmap(jax.vmap(example))(x), "name": "static"}

    accumulators = {tag: rt.Accumulator(tag, _WeightedSum()) for tag in "ab"}
    expected = forward(_X, _W, {tag: acc.update for tag, acc in accumulators.items()})
    jax.effects_barrier()

    out, stats = outer(rt.harvest(forward))(_X, _W, {})
    np.testing.assert_array_equal(out["y"], expected["y"])
    assert out["name"] == "static"
    total = (_X * _W).sum((0, 1))
    # Site "a" sees x and 4x, site "b" sees 2x.
    for tag, factor, examples in (("a", 5, 12), ("b", 2, 6)):
        for result in (stats[tag], accumulators[tag].value):
            np.testing.assert_allclose(result["sum"], factor * total, rtol=1e-6)
            assert rt.u64_to_int(result["examples"]) == examples


def test_harvested_program_has_no_callback():
    forward = jax.vmap(jax.vmap(jax.jit(_probed), (0, None)), (0, None))
    names = primitive_names(jax.make_jaxpr(rt.harvest(forward))(_X, _W))
    assert "meristax_emit" not in names
    assert not any("callback" in name for name in names)


@pytest.mark.parametrize(
    "forward",
    [
        lambda x, w: jax.lax.map(lambda row: _probed(row, w), x),
        lambda x, w: jax.lax.cond(x[0, 0] > 1, _probed, lambda x, w: x, x[0], w),
        lambda x, w: jax.jit(
            lambda: jax.lax.while_loop(
                lambda y: y[0] < 9, lambda y: _probed(y + 1, w), x[0]
            )
        )(),
    ],
    ids=["scan", "cond", "while"],
)
def test_harvest_rejects_probes_inside_control_flow(forward):
    with pytest.raises(rt.HarvestError, match=r"scan|cond|while"):
        rt.harvest(forward)(_X[0], _W)


# --- Batches ----------------------------------------------------------------------


class _Scale(eqx.Module):
    factor: jax.Array

    def __call__(self, x):
        return self.factor * x


def test_only_plain_tuples_are_unpacked_into_arguments():
    seen = []
    batches = [(1, 2), [1, 2], {"x": 1}]
    count = rt.run_batches(
        lambda model, *args: seen.append(args), _Scale(jnp.ones(())), batches
    )
    assert count == 3
    assert seen == [(1, 2), ([1, 2],), ({"x": 1},)]


class _SequenceLoader:
    """A loader that is indexed, and has no iterator."""

    def __len__(self):
        return 2

    def __getitem__(self, index):
        return [_X, _X][index]


@pytest.mark.parametrize(
    "batches",
    [lambda: iter([_X, _X]), _SequenceLoader()],
    ids=["function", "sequence"],
)
def test_batches_may_come_from_a_function_or_a_sequence(batches):
    model = _Scale(jnp.ones(()))
    assert rt.run_batches(lambda model, x: model(x), model, batches) == 2


def test_replayable_batches_exclude_single_use_iterators():
    rt.require_replayable([_X])
    rt.require_replayable(lambda: iter([_X]))
    with pytest.raises(ValueError, match="single-use iterator"):
        rt.require_replayable(iter([_X]))


def test_statistics_must_keep_their_shape_across_batches():
    accumulator = rt.Accumulator("blocks.0", _WeightedSum())
    accumulator.update({"sum": np.zeros(4), "examples": _u64(1)})
    with pytest.raises(ValueError, match=r"'blocks\.0' changed shape across batches"):
        accumulator.update({"sum": np.zeros(3), "examples": _u64(1)})


# --- Several hosts ------------------------------------------------------------------


@pytest.fixture
def other_host(monkeypatch):
    """Simulate host 1, which sends the queued objects to this process, host 0."""
    queue: list[object] = []
    monkeypatch.setattr(jax, "process_count", lambda: 2)
    monkeypatch.setattr(rt, "_gather_objects", lambda value: [value, queue.pop(0)])
    return queue


@pytest.mark.parametrize(
    ("progress", "message"),
    [
        ((3, None), "host 1 ran 3, host 0 ran 2"),
        ((1, "RuntimeError('out of memory')"), "failed on host 1.*out of memory"),
    ],
    ids=["batch_count", "failure"],
)
def test_hosts_must_agree_on_the_batches_they_ran(other_host, progress, message):
    other_host.append(progress)
    with pytest.raises(ValueError, match=message):
        rt.run_batches(lambda model, x: model(x), _Scale(jnp.ones(())), [_X, _X])


def test_failing_host_reports_before_raising_its_own_error(other_host):
    other_host.append((1, None))

    def fail(model, x):
        raise RuntimeError("out of memory")

    with pytest.raises(RuntimeError, match="out of memory"):
        rt.run_batches(fail, _Scale(jnp.ones(())), [_X])
    assert other_host == []


def test_host_summaries_merge_exactly_and_may_be_missing(other_host):
    both, remote_only, unobserved = (
        rt.Accumulator(path, _WeightedSum()) for path in ("both", "remote", "none")
    )
    both.update({"sum": np.asarray([1.0, 2.0]), "examples": _u64(3_000_000_000)})
    remote = {"sum": np.asarray([0.5, 4.0]), "examples": _u64(2_500_000_000)}
    other_host.extend([remote, remote, None])
    rt.sync_accumulators([both, remote_only, unobserved])

    np.testing.assert_array_equal(both.value["sum"], [1.5, 6.0])
    assert rt.u64_to_int(both.value["examples"]) == 5_500_000_000
    assert rt.u64_to_int(remote_only.value["examples"]) == 2_500_000_000
    assert unobserved.value is None


def test_hosts_must_agree_on_the_shape_of_a_site(other_host):
    accumulator = rt.Accumulator("blocks.0", _WeightedSum())
    accumulator.update({"sum": np.zeros(4), "examples": _u64(1)})
    other_host.append({"sum": np.zeros(3), "examples": _u64(1)})
    with pytest.raises(ValueError, match=r"'blocks\.0' changed shape across hosts"):
        rt.sync_accumulators([accumulator])


_TWO_HOSTS = """
import sys
import jax
port, host = sys.argv[1], int(sys.argv[2])
jax.distributed.initialize(f"127.0.0.1:{port}", num_processes=2, process_id=host)
import jax.numpy as jnp
import numpy as np
import meristax.quantize._collector_rt as rt

base = np.arange(6, dtype=np.float32).reshape(2, 3)
x = jnp.asarray(base * (host + 1))
arrays, examples = rt.sync_input_stats(
    "site",
    {"gram": x.T @ x, "max": x.max(0), "min": -x.max(0)},
    {"gram": "sum", "max": "max", "min": "min"},
    np.asarray([0xFFFFFFFF, host], dtype=np.uint32),
)
np.testing.assert_array_equal(arrays["gram"], 5 * base.T @ base)
np.testing.assert_array_equal(arrays["max"], 2 * base.max(0))
np.testing.assert_array_equal(arrays["min"], -2 * base.max(0))
assert rt.u64_to_int(examples) == 2 * 0xFFFFFFFF + 2**32
assert rt._gather_objects("x" * (host + 1)) == ["x", "xx"]
"""


def test_input_statistics_reduce_over_two_processes():
    for process in start_hosts(_TWO_HOSTS):
        assert_succeeds(process)


_FOUR_DEVICES = """
import functools
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import AxisType, NamedSharding, PartitionSpec as P
import meristax.quantize._collector_rt as rt
from meristax.quantize._calibrate import _RangeReducer

mesh = jax.make_mesh((4,), ("data",), axis_types=(AxisType.Auto,))
x = np.random.default_rng(0).normal(size=(8, 5, 3)).astype(np.float32)
sharded = jax.device_put(x, NamedSharding(mesh, P("data")))

grams = jnp.einsum("nti,ntj->nij", sharded, sharded).reshape(4, 2, 3, 3).sum(1)
reduce = functools.partial(rt._reduce_over_mesh, mesh=mesh)
rows = x.reshape(-1, 3)
total = reduce(grams, reduction="sum")
assert total.sharding.is_fully_replicated
np.testing.assert_allclose(total, rows.T @ rows, rtol=1e-5)
per_device = sharded.reshape(4, 10, 3)
np.testing.assert_array_equal(
    reduce(per_device.max(1), reduction="max"), rows.max(0)
)
np.testing.assert_array_equal(
    reduce(per_device.min(1), reduction="min"), rows.min(0)
)

reducer = _RangeReducer(reduce_axes=None, feature_axis=-1, max_histogram_channels=None)
def forward(accumulator, x):
    def example(x):
        rt.emit(x, reducer=reducer, tag="site", sink=accumulator.update)
        return x
    return jax.vmap(example)(x)

# Explicit shards call back once per device, and automatic ones once in total.
for wrap in (
    lambda f: jax.shard_map(f, mesh=mesh, in_specs=P("data"), out_specs=P("data")),
    lambda f: f,
):
    accumulator = rt.Accumulator("site", reducer)
    for _ in range(3):
        jax.jit(wrap(functools.partial(forward, accumulator)))(sharded)
    jax.effects_barrier()
    assert rt.u64_to_int(accumulator.value.sample_count) == 3 * x.size
    assert accumulator.value.min_val == x.min()
    assert accumulator.value.max_val == x.max()
"""


def test_statistics_reduce_over_four_devices():
    assert_succeeds(start_python(_FOUR_DEVICES, devices=4))


# --- Deep equilibrium blocks ----------------------------------------------------------


def _calibrate_deq(block: DEQBlock, **kwargs):
    plan = mxq.activation_plan(block, lignax.presets.a8_static_per_tensor)
    forward = eqx.filter_jit(
        lambda model, xs: jax.vmap(lambda x: model(x, inference=True)[0])(xs)
    )
    return mxq.calibrate_activations(block, plan, forward, [_X[0], _X[1]], **kwargs)


def test_deq_block_is_observed_at_its_fixed_point_only():
    calibrated, report = _calibrate_deq(affine_deq(gain=0.5, max_steps=50))
    # With gain 0.5 the solution is z = x, so the projection input z + x is 2x.
    (site,) = report.sites
    assert site.sample_count == _X.size
    np.testing.assert_allclose(site.min_val, 2 * _X.min(), atol=1e-4)
    np.testing.assert_allclose(site.max_val, 2 * _X.max(), rtol=1e-5)

    (stats,) = report.deq_stats.values()
    assert stats.total_examples == 6
    assert stats.non_converged_count == 0
    assert stats.max_residual_error <= 1e-6
    # The error halves at each step, so a relative 1e-6 takes about 20 steps.
    assert 15 <= stats.mean_depth <= stats.max_depth <= 25
    assert report.to_dict()["deq_stats"][""]["max_depth"] == stats.max_depth
    assert "DEQBlock <model>: 0 of 6 solves not converged" in report.summary()

    assert isinstance(calibrated, DEQBlock)
    z_star, _ = calibrated(jnp.asarray(_X[0, 0]), inference=True)
    np.testing.assert_allclose(z_star, _X[0, 0], atol=2 * site.scale)


def test_wrapped_deq_block_returns_the_unprobed_solution():
    block = affine_deq(gain=0.5, max_steps=50)
    plan = mxq.activation_plan(block, lignax.presets.a8_static_per_tensor)
    probe = calibrate._RangeProbe(
        "site", calibrate._RangeReducer(None, -1, None), lambda stats: None
    )
    probed = mxq._act_plan.install_activation_quantizers(
        block, ((plan.sites[0], probe),)
    )
    wrapped, _ = rt.wrap_probed_deq_blocks(block, probed)
    x = jnp.asarray(_X[0, 1])
    expected = block(x, inference=False, key=jax.random.key(1))
    actual = wrapped(x, inference=False, key=jax.random.key(1))
    assert eqx.tree_equal(actual, expected)


def test_deq_block_without_probes_is_left_alone():
    block = affine_deq(gain=0.5, max_steps=50)
    unchanged, accumulators = rt.wrap_probed_deq_blocks(block, block)
    assert isinstance(unchanged, DEQBlock)
    assert accumulators == ()


def test_unconverged_deq_solves_are_rejected_unless_allowed(log_messages):
    block = affine_deq(gain=0.5, max_steps=3)
    with pytest.raises(ValueError, match=r"did not converge for 6 of 6.*allow_nonconv"):
        _calibrate_deq(block)
    _, report = _calibrate_deq(block, allow_nonconverged_deq=True)
    (stats,) = report.deq_stats.values()
    assert stats.non_converged_fraction == 1.0
    assert stats.max_depth == 3
    assert any("did not converge for 6 of 6" in message for message in log_messages)


def test_deq_block_without_tolerance_is_judged_by_its_residual():
    """A solve of ``z = 0.5 (z + x)`` from 0 reaches ``(1 - 2**-n) x`` after n steps."""
    block = affine_deq(gain=0.5, max_steps=3, tol=0.0)
    with pytest.raises(ValueError, match="did not converge for 6 of 6"):
        _calibrate_deq(block)
    _, report = _calibrate_deq(block, allow_nonconverged_deq=True)
    (stats,) = report.deq_stats.values()
    # The next iterate differs by x / 16 from 7 / 8 x, and is 15 / 16 x.
    assert stats.max_residual_error == pytest.approx(1 / 15, rel=1e-5)


_W4 = lignax.presets.w4_per_channel
_PROJ = "cell.blocks.0.proj.weight"
_PLAN = lignax.QuantPlan(rules=(lignax.Rule(_PROJ, spec=_W4),))


@pytest.fixture(scope="module")
def unconverged_deq():
    """A block with a norm in front of a projection, its forward pass, and a batch."""
    step = DEQStep(eqx.nn.LayerNorm(8), random_module(partial(eqx.nn.Linear, 8, 8)))
    forward = eqx.filter_jit(
        lambda model, xs: jax.vmap(lambda x: model(x, inference=True)[0])(xs)
    )
    return deq_block(step, max_steps=2), forward, [normal(96, 8)]


@pytest.mark.parametrize(
    ("run", "outcome"),
    [
        (
            lambda model, *data, **options: mxq.calibrate_activations(
                model,
                mxq.activation_plan(model, lignax.presets.a8_static_per_tensor),
                *data,
                **options,
            )[1].summary(),
            "96 of 96 solves not converged",
        ),
        (
            lambda *args, **options: mxq.collect_input_stats(
                *args, **options
            ).report.summary(),
            "96 of 96 solves not converged",
        ),
        (
            lambda model, fn, batches, **options: mxq.quantize_weights(
                model, _PLAN, fn=fn, batches=batches, **options
            )[1].summary(),
            "96 of 96 solves not converged",
        ),
        (
            lambda model, fn, batches, **options: mxq.apply_cloq(
                model,
                _PLAN,
                LoRAConfig(rank=3, target=TargetSpec(include=(_PROJ,))),
                fn=fn,
                batches=batches,
                svd="full",
                **options,
            )[1].summary(),
            "96 of 96 solves not converged",
        ),
        (
            lambda *args, **options: mxq.migrate_scales(*args, **options)[2].summary(),
            "migrated 1 of 1 bridges",
        ),
        (
            lambda model, fn, batches, **options: mxq.score_sensitivity(
                model,
                {"w4": _W4},
                fn=fn,
                batches=batches,
                min_in_features=1,
                **options,
            ).to_json(),
            _PROJ,
        ),
        (
            lambda *args, **options: mxq.quantize_ptq(
                *args,
                weights=_PLAN,
                activations=lignax.presets.a8_static_per_tensor,
                **options,
            )[1].summary(),
            "96 of 96 solves not converged",
        ),
    ],
    ids=[
        "calibrate_activations",
        "collect_input_stats",
        "quantize_weights",
        "apply_cloq",
        "migrate_scales",
        "score_sensitivity",
        "quantize_ptq",
    ],
)
def test_every_stage_needs_permission_to_use_unconverged_deq_solves(
    run, outcome, unconverged_deq
):
    with pytest.raises(ValueError, match=r"96 of 96 .*allow_nonconverged_deq=True"):
        run(*unconverged_deq)
    assert outcome in run(*unconverged_deq, allow_nonconverged_deq=True)


def _solves(errors: list[float]) -> rt.Accumulator:
    accumulator = rt.Accumulator("deq", rt._SolveReducer(tol=0.1))
    for error in errors:
        accumulator.update(
            accumulator.reducer.observe(jnp.asarray([4]), jnp.asarray([error]))
        )
    return accumulator


def test_isolated_deq_failures_only_warn(log_messages):
    stats = rt.deq_convergence([_solves([0.05] * 9 + [0.2])], allow_nonconverged=False)
    assert stats["deq"].non_converged_fraction == pytest.approx(0.1)
    assert stats["deq"].mean_depth == 4
    assert len(log_messages) == 1


@pytest.mark.parametrize("error", [np.nan, np.inf])
def test_one_diverged_deq_solve_is_rejected(error):
    solves = _solves([0.05] * 99 + [error])
    with pytest.raises(ValueError, match="did not converge for 1 of 100"):
        rt.deq_convergence([solves], allow_nonconverged=False)
    stats = rt.deq_convergence([solves], allow_nonconverged=True)
    assert stats["deq"].max_residual_error is None


# --- Checks before the first forward pass ------------------------------------------------


def test_packed_weights_are_rejected():
    linear = random_module(partial(eqx.nn.Linear, 8, 4))
    plan = mxq.weight_plan(linear, lignax.presets.w4_per_channel, min_in_features=1)
    model = lignax.convert(lignax.prepare(linear, plan))
    rt.validate_probe_preconditions(model)
    with pytest.raises(ValueError, match="unpack"):
        rt.validate_probe_preconditions(lignax.pack_tree(model))


def test_fused_attention_is_rejected_only_where_it_hides_probes():
    attention = with_attention_implementation(
        random_module(partial(Attention, 8, 2)), "cudnn"
    )
    rt.validate_probe_preconditions(attention)
    probe = calibrate._RangeProbe(
        "site", calibrate._RangeReducer(None, -1, None), lambda stats: None
    )
    probed = eqx.tree_at(
        lambda m: m.act_quant, attention, probe, is_leaf=lambda x: x is None
    )
    with pytest.raises(ValueError, match="with_attention_implementation"):
        rt.validate_probe_preconditions([probed])


def _finalized_ghost(module: GenericGhostModule) -> GenericGhostModule:
    return eqx.tree_at(lambda m: m.primary_rpr_conv, module, ())


@pytest.mark.parametrize(
    ("build", "repair", "message"),
    [
        (lambda: eqx.nn.Dropout(0.1), eqx.nn.inference_mode, "inference_mode"),
        (
            lambda: random_module(partial(GenericGhostModule, 4, 4)),
            _finalized_ghost,
            "finalize_ghostnet",
        ),
    ],
    ids=["dropout", "unfused_branches"],
)
def test_training_form_warns_or_fails_where_passes_must_agree(
    log_messages, build, repair, message
):
    model = [build()]
    rt.validate_probe_preconditions(model)
    assert len(log_messages) == 1 and message in log_messages[0]
    with pytest.raises(ValueError, match=message):
        rt.validate_probe_preconditions(model, require_deterministic=True)
    rt.validate_probe_preconditions([repair(model[0])], require_deterministic=True)
    rt.validate_probe_preconditions([eqx.nn.Dropout(0.0)], require_deterministic=True)
