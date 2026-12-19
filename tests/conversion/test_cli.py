import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[2]
SCRIPTS = ("tips.py", "tips_text.py", "eupe.py", "sam31.py")
HELP_SCRIPTS = (
    "audio_preprocessing.py",
    "ast.py",
    "convnext.py",
    "dinov2.py",
    "dinov3.py",
    "embeddinggemma2.py",
    "eupe.py",
    "export_embeddinggemma2_onnx.py",
    "prefetch_reference_checkpoints.py",
    "sam31.py",
    "siglip2.py",
    "t0.py",
    "tabpfn3.py",
    "tips.py",
    "tips_text.py",
    "torch_models.py",
    "validate_references.py",
    "vit5.py",
)


def run_script(script: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, ROOT / "models" / script, *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def load_script(script: str):
    # A private module name keeps ``ast.py`` from shadowing the standard library.
    spec = importlib.util.spec_from_file_location(
        f"{Path(script).stem}_conversion", ROOT / "models" / script
    )
    assert spec is not None and spec.loader is not None
    converter = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = converter
    spec.loader.exec_module(converter)
    return converter


@pytest.fixture
def run_main(monkeypatch, capsys):
    """Run a script's ``main`` in-process with ``args`` as its command line.

    Every script also runs as ``__main__`` in a subprocess in
    ``test_conversion_help_is_offline``; argument handling and dry runs are
    checked in-process, which skips a JAX import per case.
    """

    def run(script: str, *args: str) -> subprocess.CompletedProcess[str]:
        converter = load_script(script)
        monkeypatch.setattr(sys, "argv", [str(ROOT / "models" / script), *args])
        try:
            status = converter.main()
        except SystemExit as error:
            status = error.code
        captured = capsys.readouterr()
        return subprocess.CompletedProcess(
            [script, *args], status or 0, captured.out, captured.err
        )

    return run


@pytest.mark.parametrize("script", HELP_SCRIPTS)
def test_conversion_help_is_offline(script):
    result = run_script(script, "--help")

    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout


def test_convnext_disk_space_abort_exits_unsuccessfully(run_main, tmp_path):
    result = run_main(
        "convnext.py",
        "convnext_atto",
        "--output-dir",
        str(tmp_path),
        "--min-free-gb",
        "1e99",
    )

    assert result.returncode == 1, result.stdout + result.stderr
    assert "aborted-disk-space" in result.stdout
    assert not list(tmp_path.iterdir())


def test_convnext_dry_run_writes_nothing(run_main, tmp_path):
    result = run_main(
        "convnext.py", "convnext_atto", "--output-dir", str(tmp_path), "--dry-run"
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "output=" in result.stdout
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("skip_existing", [False, True])
@pytest.mark.parametrize(
    ("script", "variant", "args"),
    [
        ("convnext.py", "convnext_atto", ("convnext_atto",)),
        (
            "dinov2.py",
            "dinov2_vits14",
            ("dinov2_vits14", "--upstream-revision", "main"),
        ),
        ("ast.py", "ast_base_patch16_audioset_10_10_0_4593", ()),
    ],
)
def test_an_existing_conversion_fails_before_any_work_unless_skipped(
    run_main, tmp_path, script, variant, args, skip_existing
):
    (tmp_path / variant).mkdir()

    result = run_main(
        script,
        *args,
        "--output-dir",
        str(tmp_path),
        *(["--skip-existing"] if skip_existing else []),
        "--dry-run",
    )

    if skip_existing:
        assert result.returncode == 0, result.stdout + result.stderr
        assert f"{variant}: skipped" in result.stdout
        assert f"output={tmp_path / variant}" not in result.stdout
    else:
        assert result.returncode == 2
        assert str(tmp_path / variant) in result.stderr
        assert "--skip-existing" in result.stderr


@pytest.mark.parametrize("fail_first", [False, True])
def test_convnext_batch_exit_status_includes_conversion_failures(
    tmp_path, monkeypatch, fail_first
):
    script = ROOT / "models" / "convnext.py"
    converter = load_script("convnext.py")
    converted = []

    def convert_one(identifier, entry, output_dir, seed):
        converted.append(identifier)
        if fail_first and identifier == "convnext_atto":
            raise ValueError("Conversion error")
        return 0.0

    monkeypatch.setattr(converter, "convert_one", convert_one)
    monkeypatch.setattr(converter, "cleanup_timm_cache", lambda tag: 0)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script),
            "convnext_atto",
            "convnext_femto",
            "--output-dir",
            str(tmp_path),
            "--min-free-gb",
            "0",
        ],
    )

    assert converter.main() == int(fail_first)
    assert converted == ["convnext_atto", "convnext_femto"]


@pytest.mark.parametrize(
    ("actual", "expected"),
    [
        ([float("nan")], [0.0]),
        ([0.0], [float("inf")]),
        ([[0.0]], [0.0]),
        ([0.01] + [0.0] * 999, [0.0] * 1000),
        ([1.001] * 10, [1.0] * 10),
    ],
)
def test_convnext_validation_rejects_invalid_or_inaccurate_outputs(actual, expected):
    converter = load_script("convnext.py")

    with pytest.raises(ValueError, match="classifier"):
        converter.TOLERANCE.check(actual, expected, "classifier")


def test_convnext_validation_accepts_float32_roundoff():
    converter = load_script("convnext.py")
    expected = np.array([-2.0, 0.0, 2.0], dtype=np.float32)
    actual = expected + np.float32(1e-6)

    metrics = converter.TOLERANCE.check(actual, expected, "features")

    assert 0 < metrics["mean_absolute_error"] <= metrics["max_absolute_error"] < 2e-6


def test_torch_reference_script_does_not_shadow_standard_library_ast():
    script = ROOT / "models" / "torch_models.py"
    probe = """
import runpy
import sys
from pathlib import Path

script = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(script.parent))
sys.argv = [str(script), "--help"]
try:
    runpy.run_path(str(script), run_name="__main__")
except SystemExit as error:
    if error.code not in (None, 0):
        raise

import ast

assert Path(ast.__file__).resolve() != script.parent / "ast.py"
"""
    result = subprocess.run(
        [sys.executable, "-c", probe, script],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("script", SCRIPTS)
def test_conversion_requires_explicit_inputs(run_main, script):
    result = run_main(script)

    assert result.returncode == 2
    assert "required" in result.stderr


@pytest.mark.parametrize("script", SCRIPTS)
def test_conversion_rejects_unknown_variant(run_main, script, tmp_path):
    source_dir = tmp_path / "source"
    checkpoint = tmp_path / "checkpoint"
    source_dir.mkdir()
    checkpoint.touch()
    result = run_main(
        script,
        "unknown",
        "--source-dir",
        str(source_dir),
        "--checkpoint",
        str(checkpoint),
        "--dry-run",
    )

    assert result.returncode == 2
    assert "invalid choice" in result.stderr


def test_tips_image_dry_run_resolves_checkpoint_root(run_main, tmp_path):
    source_dir = tmp_path / "tips-source"
    checkpoint_root = tmp_path / "checkpoints"
    output_dir = tmp_path / "output"
    source_dir.mkdir()
    checkpoint_root.mkdir()
    checkpoint = checkpoint_root / "tips_oss_s14_highres_distilled_vision.npz"
    checkpoint.touch()

    result = run_main(
        "tips.py",
        "tips_vits14_hr",
        "--source-dir",
        str(source_dir),
        "--checkpoint-root",
        str(checkpoint_root),
        "--output-dir",
        str(output_dir),
        "--dry-run",
    )

    assert result.returncode == 0, result.stderr
    assert f"checkpoint={checkpoint.resolve()}" in result.stdout
    assert f"output={(output_dir / 'tips_vits14_hr').resolve()}" in result.stdout


def test_tips_dry_run_defaults_to_all_variants(run_main, tmp_path):
    source_dir = tmp_path / "tips-source"
    checkpoint_root = tmp_path / "checkpoints"
    source_dir.mkdir()
    checkpoint_root.mkdir()
    for filename in (
        "tips_oss_s14_highres_distilled_vision.npz",
        "tips_oss_b14_highres_distilled_vision.npz",
        "tips_oss_l14_highres_distilled_vision.npz",
        "tips_oss_so400m14_highres_largetext_distilled_vision.npz",
        "tips_oss_g14_lowres_vision.npz",
        "tips_oss_g14_highres_vision.npz",
    ):
        (checkpoint_root / filename).touch()

    result = run_main(
        "tips.py",
        "--source-dir",
        str(source_dir),
        "--checkpoint-root",
        str(checkpoint_root),
        "--dry-run",
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.count("checkpoint=") == 6


def test_tips_converter_validates_staged_json_with_the_runtime(monkeypatch):
    from support.optional import require_extra

    require_extra("tokenizers", ("tokenizers", "multimodal"))
    script = load_script("tips_text.py")
    path = ROOT / "tests" / "data" / "tiny_sentencepiece.json"
    monkeypatch.setattr(script, "_TOKENIZER_PARITY_CORPUS", ("hello",))
    expected = [17, 11, 15, 14, 14, 16]

    def reference(model_bytes, corpus, *, max_length, lowercase):
        length = min(len(expected), max_length)
        padding = max_length - length
        ids = np.asarray([expected[:length] + [0] * padding])
        mask = np.asarray([[0] * length + [1] * padding])
        return ids, mask

    monkeypatch.setattr(script, "_encode_tf_reference", reference)
    script._verify_tokenizer(b"model", path, Path(sys.executable))
    expected[0] = 0
    with pytest.raises(subprocess.CalledProcessError):
        script._verify_tokenizer(b"model", path, Path(sys.executable))


@pytest.mark.parametrize("pinned", [True, False])
def test_tips_text_dry_run_checks_the_tokenizer_digest(
    run_main, monkeypatch, tmp_path, pinned
):
    source_dir = tmp_path / "tips-source"
    checkpoint = tmp_path / "text.npz"
    tokenizer = tmp_path / "sentencepiece.model"
    output_dir = tmp_path / "output"
    source_dir.mkdir()
    checkpoint.touch()
    tokenizer.touch()
    digest = load_script("tips_text.py").TOKENIZER_SHA256 if pinned else "0" * 64
    monkeypatch.setattr("models._conversion.sha256_file", lambda path: digest)

    result = run_main(
        "tips_text.py",
        "tips_vitb14_hr_text",
        "--source-dir",
        str(source_dir),
        "--checkpoint",
        str(checkpoint),
        "--tokenizer",
        str(tokenizer),
        "--output-dir",
        str(output_dir),
        "--dry-run",
    )

    if not pinned:
        assert result.returncode == 2
        assert f"got {digest}" in result.stderr
        return
    assert result.returncode == 0, result.stderr
    assert f"checkpoint={checkpoint.resolve()}" in result.stdout
    assert f"output={(output_dir / 'tips_vitb14_hr_text').resolve()}" in result.stdout


def test_tips_single_checkpoint_requires_one_variant(run_main, tmp_path):
    source_dir = tmp_path / "tips-source"
    checkpoint = tmp_path / "vision.npz"
    source_dir.mkdir()
    checkpoint.touch()

    result = run_main(
        "tips.py",
        "tips_vits14_hr",
        "tips_vitb14_hr",
        "--source-dir",
        str(source_dir),
        "--checkpoint",
        str(checkpoint),
        "--dry-run",
    )

    assert result.returncode == 2
    assert "exactly one variant" in result.stderr


def test_eupe_dry_run_resolves_explicit_paths(run_main, tmp_path):
    source_dir = tmp_path / "eupe-source"
    checkpoint = tmp_path / "EUPE-ViT-T.pt"
    output_dir = tmp_path / "output"
    source_dir.mkdir()
    checkpoint.touch()

    result = run_main(
        "eupe.py",
        "eupe_vitt16",
        "--source-dir",
        str(source_dir),
        "--checkpoint",
        str(checkpoint),
        "--output-dir",
        str(output_dir),
        "--dry-run",
    )

    assert result.returncode == 0, result.stderr
    assert f"source={source_dir.resolve()}" in result.stdout
    assert f"checkpoint={checkpoint.resolve()}" in result.stdout
    assert f"output={(output_dir / 'eupe_vitt16').resolve()}" in result.stdout


@pytest.fixture(scope="module")
def sam31():
    return load_script("sam31.py")


def test_sam31_dry_run_prints_resolved_paths(run_main, tmp_path):
    checkpoint = tmp_path / "weights.pt"
    checkpoint.touch()
    output_dir = tmp_path / "output"

    result = run_main(
        "sam31.py",
        "multiplex",
        "--checkpoint",
        str(checkpoint),
        "--output-dir",
        str(output_dir),
        "--dry-run",
    )

    assert result.returncode == 0, result.stderr
    assert f"checkpoint={checkpoint.resolve()}" in result.stdout
    assert f"output={(output_dir / 'sam31_multiplex').resolve()}" in result.stdout


def test_sam31_source_dir_locates_the_checkpoint_by_name(run_main, tmp_path):
    (tmp_path / "sam3.1_multiplex.pt").touch()

    result = run_main(
        "sam31.py",
        "text",
        "--source-dir",
        str(tmp_path),
        "--output-dir",
        str(tmp_path / "output"),
        "--dry-run",
    )

    assert result.returncode == 0, result.stderr
    assert f"checkpoint={(tmp_path / 'sam3.1_multiplex.pt').resolve()}" in result.stdout
    assert f"output={(tmp_path / 'output' / 'sam31_text').resolve()}" in result.stdout


def test_sam31_rejects_a_checkpoint_with_the_wrong_digest(run_main, tmp_path):
    checkpoint = tmp_path / "weights.pt"
    checkpoint.write_bytes(b"not the checkpoint")

    with pytest.raises(ValueError, match="checksum mismatch"):
        run_main("sam31.py", "text", "--checkpoint", str(checkpoint))


@pytest.mark.parametrize(
    ("key", "field"),
    [
        ("detector.backbone.vision_backbone.trunk.ln_pre.weight", "converted"),
        (
            "detector.backbone.vision_backbone.trunk.blocks.7.attn.freqs_cis",
            "computed",
        ),
        ("detector.backbone.language_backbone.encoder.text_projection", "unused"),
        ("detector.transformer.decoder.norm.weight", "converted"),
        ("tracker.model.no_obj_embed_spatial", "converted"),
        (
            "tracker.model.transformer.encoder.layers.3.image_cross_attn_q_proj.bias",
            "converted",
        ),
    ],
)
def test_sam31_sorts_a_checkpoint_key_by_outcome(sam31, key, field):
    classification = sam31.classify_keys([key])

    assert list(getattr(classification, field)) == [key]
    assert sum(map(len, classification)) == 1


def test_sam31_fails_on_a_key_no_list_accounts_for(sam31):
    with pytest.raises(ValueError, match="detector.unexpected.weight"):
        sam31.classify_keys(
            [
                "detector.backbone.vision_backbone.trunk.ln_pre.weight",
                "detector.unexpected.weight",
            ]
        )


def test_sam31_splits_packed_projections_with_the_module_index(sam31):
    key = "detector.backbone.vision_backbone.trunk.blocks.31.attn.qkv.weight"

    conversion = sam31.classify_keys([key]).converted[key]

    assert conversion.component == "multiplex"
    assert conversion.layout == "split_qkv"
    assert conversion.destinations == (
        "trunk.blocks.31.attn.q.weight",
        "trunk.blocks.31.attn.k.weight",
        "trunk.blocks.31.attn.v.weight",
    )


def test_sam31_conversion_rules_name_parameters_of_the_models(sam31):
    templates = {name: sam31.template_shapes(name) for name in sam31.COMPONENTS}
    keys = [rule.source.replace("{i}", "0").replace("{j}", "0") for rule in sam31.RULES]

    classification = sam31.classify_keys(keys)

    for key, conversion in classification.converted.items():
        for destination in conversion.destinations:
            assert destination in templates[conversion.component], key


@pytest.mark.parametrize(
    ("source_shape", "template_shape", "message"),
    [
        ((256, 256), (128, 256), "converts to shape"),
        ((256, 256), None, "missing parameter"),
    ],
)
def test_sam31_destination_check_rejects_a_mismatch(
    sam31, source_shape, template_shape, message
):
    key = "detector.dot_prod_scoring.hs_proj.weight"
    classification = sam31.classify_keys([key])
    template = (
        {}
        if template_shape is None
        else {"detector.head.scoring.query_proj.weight": template_shape}
    )

    with pytest.raises(ValueError, match=message):
        sam31.check_destinations(
            classification, {key: source_shape}, template, "multiplex"
        )


def test_sam31_destination_check_returns_parameters_without_a_source(sam31):
    key = "detector.dot_prod_scoring.hs_proj.weight"
    classification = sam31.classify_keys([key])
    template = {
        "detector.head.scoring.query_proj.weight": (256, 256),
        "detector.head.scoring.query_proj.bias": (256,),
    }

    missing = sam31.check_destinations(
        classification, {key: (256, 256)}, template, "multiplex"
    )

    assert missing == ["detector.head.scoring.query_proj.bias"]


@pytest.mark.parametrize(
    ("without_source", "status"),
    [([], 0), (["tracker.parameter"], 1)],
)
def test_sam31_report_fails_while_a_parameter_has_no_source(
    sam31, capsys, without_source, status
):
    classification = sam31.classify_keys(["detector.dot_prod_scoring.hs_proj.weight"])

    assert sam31.report_classification(classification, without_source) == status
    output = capsys.readouterr().out
    assert "converted=" in output
    for key in without_source:
        assert f"no source: {key}" in output


def test_conversion_scripts_have_no_machine_specific_paths():
    contents = "\n".join((ROOT / "models" / script).read_text() for script in SCRIPTS)

    assert "/mnt/hdd" not in contents
    assert "/home/" not in contents


def test_torch_reference_dry_run_uses_pinned_revision(run_main, tmp_path):
    result = run_main(
        "torch_models.py",
        "dinov3_vits16",
        "--output-dir",
        str(tmp_path),
        "--dry-run",
    )

    assert result.returncode == 0, result.stderr
    assert "revision=114c1379950215c8b35dfcd4e90a5c251dde0d32" in result.stdout
    assert "seed=42" in result.stdout
    assert str(tmp_path / "dinov3_vits16_reference.npz") in result.stdout


def test_torch_reference_dry_run_for_dinov3_convnext_tiny(run_main, tmp_path):
    result = run_main(
        "torch_models.py",
        "dinov3_convnext_tiny",
        "--output-dir",
        str(tmp_path),
        "--dry-run",
    )

    assert result.returncode == 0, result.stderr
    assert "model=facebook/dinov3-convnext-tiny-pretrain-lvd1689m" in result.stdout
    assert "revision=10d30274b4d445111e2d5bf75ac93bbd94db274b" in result.stdout
    assert str(tmp_path / "dinov3_convnext_tiny_reference.npz") in result.stdout


def test_dinov3_convnext_dry_run_uses_pinned_huggingface_source(run_main, tmp_path):
    result = run_main(
        "dinov3.py",
        "dinov3_convnext_tiny_pretrain_lvd1689m",
        "--output-dir",
        str(tmp_path),
        "--dry-run",
    )

    assert result.returncode == 0, result.stderr
    assert "source=huggingface" in result.stdout
    assert "repository=facebook/dinov3-convnext-tiny-pretrain-lvd1689m" in result.stdout
    assert "upstream_revision=10d30274b4d445111e2d5bf75ac93bbd94db274b" in result.stdout
    assert (
        f"output={(tmp_path / 'dinov3_convnext_tiny_pretrain_lvd1689m').resolve()}"
        in result.stdout
    )


def test_dinov3_convnext_dry_run_accepts_local_checkpoint(run_main, tmp_path):
    source_dir = tmp_path / "dinov3-source"
    checkpoint = tmp_path / "dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth"
    source_dir.mkdir()
    checkpoint.touch()

    result = run_main(
        "dinov3.py",
        "dinov3_convnext_tiny_pretrain_lvd1689m",
        "--source-dir",
        str(source_dir),
        "--checkpoint",
        str(checkpoint),
        "--upstream-revision",
        "73f4306",
        "--output-dir",
        str(tmp_path / "out"),
        "--dry-run",
    )

    assert result.returncode == 0, result.stderr
    assert f"source={source_dir.resolve()}" in result.stdout
    assert f"checkpoint={checkpoint.resolve()}" in result.stdout
    assert "upstream_revision=73f4306" in result.stdout


def test_ast_dry_run_uses_reference_dir_and_revision(run_main, tmp_path):
    result = run_main(
        "ast.py",
        "ast_base_patch16_speechcommands_v2_10_10_0_9812",
        "--references-only",
        "--reference-dir",
        str(tmp_path),
        "--dry-run",
    )

    assert result.returncode == 0, result.stderr
    assert "revision=315b0b847a3ca207e68b718503ad72066612eacd" in result.stdout
    assert (
        str(tmp_path / "ast_base_patch16_speechcommands_v2_10_10_0_9812_reference.npz")
        in result.stdout
    )


def test_t0_dry_run_uses_both_directories_and_pinned_revision(run_main, tmp_path):
    result = run_main(
        "t0.py",
        "--references-only",
        "--reference-dir",
        str(tmp_path),
        "--output-dir",
        str(tmp_path / "converted"),
        "--dry-run",
    )

    assert result.returncode == 0, result.stderr
    assert "revision=f8727c2357e0d81f1d9f56fe3aaac43068b5fc72" in result.stdout
    assert (
        "checkpoint_sha256="
        "16c030d3fd70f06dc4238e9a8356e9b5a631d07f80f1bc76ba539991aed5897f"
        in result.stdout
    )
    assert str(tmp_path / "t0_alpha_reference.npz") in result.stdout
    assert f"output={tmp_path / 'converted' / 't0_alpha'}" in result.stdout


def test_tabpfn_dry_run_resolves_checkpoint(run_main, tmp_path):
    checkpoint = tmp_path / "tabpfn-v3-classifier-v3_default.ckpt"
    checkpoint.touch()
    result = run_main(
        "tabpfn3.py",
        "tabpfn_v3_classifier_default",
        "--checkpoint",
        str(checkpoint),
        "--output-dir",
        str(tmp_path),
        "--dry-run",
    )

    assert result.returncode == 0, result.stderr
    assert f"checkpoint={checkpoint.resolve()}" in result.stdout
    assert "upstream_revision=e923ba9be85784206c9e2f43b0035c84d5fd5747" in result.stdout
    assert f"output={tmp_path / 'tabpfn_v3_classifier_default'}" in result.stdout


@pytest.mark.parametrize(
    ("task_type", "fixture"),
    [
        ("classification", "tabpfn_v3_classifier_default_reference.npz"),
        ("regression", "tabpfn_v3_regressor_default_reference.npz"),
    ],
)
def test_tabpfn_reference_fixtures_hold_the_generator_inputs(task_type, fixture):
    script = load_script("tabpfn3.py")
    x, y, n_train = script.make_fixture(task_type)

    with np.load(ROOT / "tests" / "data" / fixture) as reference:
        np.testing.assert_array_equal(reference["x"], x)
        np.testing.assert_array_equal(reference["y"], y)
        assert int(reference["n_train"]) == n_train
        logits = reference["logits"]
    if task_type == "classification":
        # A class missing from the training rows only gets the decoder's floor.
        assert set(y[:n_train].tolist()) == {0, 1, 2, 3}
        # The converter compares only the class logits; the rest are one floor.
        assert script.FIXTURE_CLASSES == 4
        assert np.unique(logits[:, 4:]).size == 1
        assert np.unique(logits[:, :4]).size == logits[:, :4].size


def test_embeddinggemma2_verify_parity_and_onnx_export_helpers(tmp_path, monkeypatch):
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import jax.random as jr

    from meristax.core.layers import with_attention_implementation
    from meristax.multimodal.models.embeddinggemma2.model import EmbeddingGemma2
    from meristax.multimodal.preprocessing import EmbeddingGemma2Input

    eg2_script = load_script("embeddinggemma2.py")
    onnx_script = load_script("export_embeddinggemma2_onnx.py")

    tiny_model = EmbeddingGemma2(
        text_config={
            "vocab_size": 64,
            "dim": 16,
            "embedding_dim": 16,
            "intermediate_size": 32,
            "depth": 2,
            "num_heads": 2,
            "sliding_num_kv_heads": 1,
            "sliding_head_dim": 8,
            "full_num_kv_heads": 1,
            "full_head_dim": 8,
            "sliding_window": 4,
            "ple_dim": 8,
            "mrl_dims": (4, 8, 16),
            "sliding_window_block_size": 4,
            "full_attention_chunk_size": 4,
        },
        vision_config={
            "dim": 16,
            "out_dim": 16,
            "depth": 1,
            "intermediate_size": 32,
            "num_heads": 2,
            "head_dim": 8,
            "patch_size": 2,
            "pooling_kernel_size": 3,
            "position_embedding_size": 16,
            "attention_chunk_size": 630,
        },
        audio_config={
            "num_mel_bins": 16,
            "subsampling_conv_channels": (4, 4),
            "dim": 16,
            "output_proj_dims": 16,
            "out_dim": 16,
            "depth": 1,
            "num_heads": 2,
            "ffn_mult": 2,
            "conv_kernel_size": 3,
            "attention_chunk_size": 4,
            "attention_context_left": 5,
            "attention_context_right": 0,
        },
        image_token_id=60,
        audio_token_id=61,
        video_token_id=62,
        key=jr.PRNGKey(0),
    )

    # Verify parse_args and jitted _verify_parity on a small model (mrl_dims matching 768-wide or text_document).
    parsed = eg2_script.parse_args(["--references-only"])
    assert parsed.references_only is True

    text_only_bf16 = jax.tree.map(
        lambda x: x.astype(jnp.bfloat16) if eqx.is_inexact_array(x) else x,
        eqx.tree_at(
            lambda m: (m.vision_tower, m.audio_tower),
            tiny_model,
            (None, None),
        ),
    )
    full_bf16 = jax.tree.map(
        lambda x: x.astype(jnp.bfloat16) if eqx.is_inexact_array(x) else x,
        tiny_model,
    )
    doc_inp = EmbeddingGemma2Input(
        input_ids=np.array([2, 4, 5, 6, 1], dtype=np.int32),
        attention_mask=np.ones((5,), dtype=bool),
    )
    j_doc = eg2_script._to_jax_input(doc_inp)
    f32_ref = np.asarray(tiny_model(j_doc, inference=True), dtype=np.float32)
    bf16_ref = np.asarray(
        full_bf16(j_doc, inference=True).astype(jnp.float32), dtype=np.float32
    )
    metrics = eg2_script._verify_parity(
        tiny_model,
        full_bf16,
        text_only_bf16,
        {"text_document": doc_inp},
        {"text_document": f32_ref},
        {"text_document": bf16_ref},
    )
    assert metrics["bfloat16"]["text_document"]["cosine"] >= 0.9999

    # Verify ONNX exporter guards and real multimodal placeholder splicing with ORT CPU parity.
    for bad_batch in (True, False, 0, -2, "static", "1", 1.5):
        with pytest.raises(ValueError, match="batch_size"):
            onnx_script.export_embeddinggemma2_onnx(
                tiny_model,
                output_dir=tmp_path / "bad",
                modalities=("text",),
                batch_size=bad_batch,
            )
    with pytest.raises(ValueError, match="text_len"):
        onnx_script.export_embeddinggemma2_onnx(
            tiny_model,
            output_dir=tmp_path / "bad",
            modalities=("text",),
            text_len=0,
        )
    with pytest.raises(ValueError, match="audio_frames"):
        onnx_script.export_embeddinggemma2_onnx(
            tiny_model,
            output_dir=tmp_path / "bad",
            modalities=("text", "audio"),
            audio_frames=0,
        )
    with pytest.raises(ValueError, match="implementation='xla'"):
        onnx_script.validate_exportable_model(
            with_attention_implementation(tiny_model, "cudnn")
        )
    with pytest.raises(ValueError, match="float32"):
        onnx_script.validate_exportable_model(full_bf16)
    with pytest.raises(ValueError, match="float32"):
        onnx_script.export_embeddinggemma2_onnx(
            full_bf16,
            output_dir=tmp_path / "bad_bf16",
            modalities=("text",),
        )
    with pytest.raises(SystemExit):
        onnx_script.parse_args(["--output-dir", str(tmp_path), "--text-len", "0"])
    with pytest.raises(SystemExit):
        onnx_script.parse_args(["--output-dir", str(tmp_path), "--audio-frames", "-4"])

    # Verify _load_model_for_export reassembles Hub-subfolder, staged-conversion,
    # and custom remote-repo layouts cleanly, rejecting mismatched component types.
    from meristax.serialization import save_model

    text_only_f32 = eqx.tree_at(
        lambda m: (m.vision_tower, m.audio_tower),
        tiny_model,
        (None, None),
    )
    comp_root = tmp_path / "components"
    save_model(comp_root / "text", text_only_f32, text_only_f32.model_config)
    save_model(
        comp_root / "vision",
        tiny_model.vision_tower,
        tiny_model.vision_tower.model_config,
    )
    save_model(
        comp_root / "audio",
        tiny_model.audio_tower,
        tiny_model.audio_tower.model_config,
    )
    reassembled = onnx_script._load_model_for_export(
        str(comp_root), revision=None, modalities=("text", "vision", "audio")
    )
    assert reassembled.modalities == ("text", "vision", "audio")

    staged_root = tmp_path / "staged"
    save_model(
        staged_root / "embeddinggemma2_text", text_only_f32, text_only_f32.model_config
    )
    save_model(
        staged_root / "embeddinggemma2_vision_tower",
        tiny_model.vision_tower,
        tiny_model.vision_tower.model_config,
    )
    save_model(
        staged_root / "embeddinggemma2_audio_tower",
        tiny_model.audio_tower,
        tiny_model.audio_tower.model_config,
    )
    staged_loaded = onnx_script._load_model_for_export(
        str(staged_root), revision=None, modalities=("text", "vision", "audio")
    )
    assert staged_loaded.modalities == ("text", "vision", "audio")

    remote_calls: list[tuple[str, str | None, str | None]] = []
    remote_map = {
        "text": text_only_f32,
        "vision": tiny_model.vision_tower,
        "audio": tiny_model.audio_tower,
    }

    def fake_from_pretrained(source, *, subfolder=None, revision=None, **kwargs):
        assert kwargs == {"dtype": jnp.float32, "inference_mode": True}
        remote_calls.append((source, subfolder, revision))
        return remote_map[subfolder]

    with monkeypatch.context() as mp:
        mp.setattr(onnx_script, "from_pretrained", fake_from_pretrained)
        remote_loaded = onnx_script._load_model_for_export(
            "example-org/custom-embeddinggemma2",
            revision="abc123",
            modalities=("text", "vision", "audio"),
        )
    assert remote_loaded.modalities == ("text", "vision", "audio")
    assert remote_calls == [
        ("example-org/custom-embeddinggemma2", "text", "abc123"),
        ("example-org/custom-embeddinggemma2", "vision", "abc123"),
        ("example-org/custom-embeddinggemma2", "audio", "abc123"),
    ]

    with pytest.raises(TypeError, match="EmbeddingGemma2VisionTower"):
        onnx_script._assemble_component_model(
            lambda mod: text_only_f32, modalities=("text", "vision")
        )

    captured_samples: dict[str, tuple[np.ndarray, ...]] = {}
    orig_export_graph = onnx_script._export_graph
    has_exporter = importlib.util.find_spec("jax2onnx") is not None

    def recording_export_graph(*args, **kwargs):
        captured_samples[kwargs["model_name"]] = kwargs["sample_inputs"]
        if has_exporter:
            return orig_export_graph(*args, **kwargs)
        # The minimum install still exercises sample generation and the CLI guards.
        with pytest.raises(ImportError, match=r"requires jax2onnx.*meristax\[onnx\]"):
            orig_export_graph(*args, **kwargs)
        assert not kwargs["output_path"].exists()

    monkeypatch.setattr(onnx_script, "_export_graph", recording_export_graph)
    written = onnx_script.export_embeddinggemma2_onnx(
        reassembled,
        output_dir=tmp_path / "onnx_full",
        modalities=("text", "vision", "audio"),
        batch_size=1,
        text_len=16,
        vision_budget=70,
        audio_frames=16,
        verify_ort=True,
    )
    assert [p.name for p in written] == [
        "vision_encoder.onnx",
        "audio_encoder.onnx",
        "text_fusion.onnx",
    ]
    _, vision_pos = captured_samples["embeddinggemma2_vision_encoder"]
    assert int(vision_pos.max()) < reassembled.vision_tower.position_embedding_size
    assert np.any(vision_pos == -1)

    # Small vocab with low media token IDs (including 0, 1, 2) never samples placeholder IDs as plain text.
    for placeholder_ids in ((6, 7, 8), (0, 1, 2)):
        img_id, aud_id, vid_id = placeholder_ids
        small_vocab_text = EmbeddingGemma2(
            text_config={
                "vocab_size": 16,
                "dim": 16,
                "embedding_dim": 16,
                "intermediate_size": 32,
                "depth": 1,
                "num_heads": 2,
                "sliding_num_kv_heads": 1,
                "sliding_head_dim": 8,
                "full_num_kv_heads": 1,
                "full_head_dim": 8,
                "sliding_window": 4,
                "ple_dim": 8,
                "mrl_dims": (16,),
                "sliding_window_block_size": 4,
                "full_attention_chunk_size": 4,
            },
            image_token_id=img_id,
            audio_token_id=aud_id,
            video_token_id=vid_id,
            key=jr.PRNGKey(1),
        )
        onnx_script.export_embeddinggemma2_onnx(
            small_vocab_text,
            output_dir=tmp_path / f"onnx_text_small_{img_id}",
            modalities=("text",),
            batch_size=1,
            text_len=16,
            verify_ort=False,
        )
        text_ids, _ = captured_samples["embeddinggemma2_text_model"]
        assert not np.isin(text_ids, list(placeholder_ids)).any()

    # Guard against position_embedding_size < pooling_kernel_size.
    too_small_pos = EmbeddingGemma2(
        text_config=tiny_model.text_model.model_config,
        vision_config={
            **tiny_model.vision_tower.model_config,
            "position_embedding_size": 2,
        },
        audio_config=None,
        key=jr.PRNGKey(2),
    )
    with pytest.raises(ValueError, match="position_embedding_size"):
        onnx_script.export_embeddinggemma2_onnx(
            too_small_pos,
            output_dir=tmp_path / "bad_pos",
            modalities=("text", "vision"),
            batch_size=1,
            text_len=8,
            vision_budget=70,
        )

    # CLI --profile and --opset parsing + quantized checkpoint loading (dtype=None) and export
    parsed_onnx = onnx_script.parse_args(
        ["--output-dir", str(tmp_path), "--profile", "plain_onnx", "--opset", "21"]
    )
    assert parsed_onnx.profile == "plain_onnx"
    assert parsed_onnx.opset == 21

    import lignax

    import meristax.quantize as mxq

    w8_spec = lignax.QSpec(
        encoding=lignax.Encoding(
            format=lignax.IntFormat(bits=8, signed=True),
            scales=(lignax.ScaleLevel(lignax.Channel((-1,)), "float32", True),),
        ),
        range=lignax.absmax,
    )
    q_text_only = lignax.convert(
        lignax.prepare(
            text_only_f32, mxq.weight_plan(text_only_f32, w8_spec, min_in_features=8)
        )
    )
    q_ckpt = tmp_path / "quant_eg2_text"
    save_model(q_ckpt, q_text_only, q_text_only.model_config)
    loaded_q = onnx_script._load_model_for_export(
        str(q_ckpt), revision=None, modalities=("text",)
    )
    onnx_script.validate_exportable_model(loaded_q, profile="plain_onnx", opset=18)
    q_written = onnx_script.export_embeddinggemma2_onnx(
        loaded_q,
        output_dir=tmp_path / "onnx_quant_text",
        modalities=("text",),
        batch_size=1,
        text_len=8,
        profile="auto",
        opset=18,
        verify_ort=True,
    )
    assert [p.name for p in q_written] == ["text_model.onnx"]
