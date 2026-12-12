"""Integrity checks for every named model registry without large construction."""

from importlib import import_module

from models import hub_publish

from cases.model_variant_cases import MODEL_VARIANT_REGISTRIES
from meristax import _hub


def _resolve_composite_factory(spec: str):
    module_name, attr = spec.split(":", 1)
    return getattr(import_module(module_name), attr, None)


def _composite_factory_variants(catalog: hub_publish.Catalog) -> set[str]:
    variants: set[str] = set()
    for repo in catalog.repositories.values():
        if repo.composite_factory is None:
            continue
        factory = _resolve_composite_factory(repo.composite_factory)
        assert callable(factory), (
            f"repository {repo.name!r} composite_factory "
            f"{repo.composite_factory!r} is not callable"
        )
        variants.update(repo.components.values())
    return variants


def test_every_named_variant_has_a_factory_and_two_part_configuration():
    for case in MODEL_VARIANT_REGISTRIES:
        assert case.registry
        for variant, configuration in case.registry.items():
            assert variant == variant.lower()
            assert callable(getattr(case.module, variant, None)), (
                f"{case.family}:{variant} has no same-named factory"
            )
            assert isinstance(configuration, tuple) and len(configuration) == 2
            assert all(isinstance(part, dict) for part in configuration)
            merged = configuration[0] | configuration[1]
            assert merged, f"{case.family}:{variant} has an empty configuration"


def test_every_published_checkpoint_maps_to_a_named_factory():
    named_variants = {
        variant for case in MODEL_VARIANT_REGISTRIES for variant in case.registry
    }
    catalog = hub_publish.load_catalog()
    composite_variants = _composite_factory_variants(catalog)
    missing = set(_hub.load_manifest()["models"]) - named_variants - composite_variants

    assert missing == set()


def test_composite_factory_resolution_accepts_embeddinggemma2():
    factory = _resolve_composite_factory("meristax.multimodal.models:embeddinggemma2")
    assert callable(factory)
