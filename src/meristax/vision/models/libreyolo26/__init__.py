"""LibreYOLO26 task and size presets."""

from meristax.core.factory import build_model_variant
from meristax.vision import get_image_preprocessing_spec
from meristax.vision._libreyolo26 import VARIANTS as VARIANTS

from .model import LibreYOLO26

__all__ = [
    "LibreYOLO26",
    "libreyolo26_l",
    "libreyolo26_l_cls",
    "libreyolo26_l_obb",
    "libreyolo26_l_obj365",
    "libreyolo26_l_pose",
    "libreyolo26_l_seg",
    "libreyolo26_m",
    "libreyolo26_m_cls",
    "libreyolo26_m_obb",
    "libreyolo26_m_obj365",
    "libreyolo26_m_pose",
    "libreyolo26_m_seg",
    "libreyolo26_n",
    "libreyolo26_n_cls",
    "libreyolo26_n_obb",
    "libreyolo26_n_obj365",
    "libreyolo26_n_pose",
    "libreyolo26_n_seg",
    "libreyolo26_s",
    "libreyolo26_s_cls",
    "libreyolo26_s_obb",
    "libreyolo26_s_obj365",
    "libreyolo26_s_pose",
    "libreyolo26_s_seg",
    "libreyolo26_xl",
    "libreyolo26_xl_cls",
    "libreyolo26_xl_obb",
    "libreyolo26_xl_obj365",
    "libreyolo26_xl_pose",
    "libreyolo26_xl_seg",
]


def libreyolo26_n(**kwargs) -> LibreYOLO26:
    return build_model_variant(LibreYOLO26, VARIANTS, "libreyolo26_n", **kwargs)


def libreyolo26_n_seg(**kwargs) -> LibreYOLO26:
    return build_model_variant(LibreYOLO26, VARIANTS, "libreyolo26_n_seg", **kwargs)


def libreyolo26_n_pose(**kwargs) -> LibreYOLO26:
    return build_model_variant(LibreYOLO26, VARIANTS, "libreyolo26_n_pose", **kwargs)


def libreyolo26_n_obb(**kwargs) -> LibreYOLO26:
    return build_model_variant(LibreYOLO26, VARIANTS, "libreyolo26_n_obb", **kwargs)


def libreyolo26_n_cls(**kwargs) -> LibreYOLO26:
    return build_model_variant(LibreYOLO26, VARIANTS, "libreyolo26_n_cls", **kwargs)


def libreyolo26_n_obj365(**kwargs) -> LibreYOLO26:
    return build_model_variant(LibreYOLO26, VARIANTS, "libreyolo26_n_obj365", **kwargs)


def libreyolo26_s(**kwargs) -> LibreYOLO26:
    return build_model_variant(LibreYOLO26, VARIANTS, "libreyolo26_s", **kwargs)


def libreyolo26_s_seg(**kwargs) -> LibreYOLO26:
    return build_model_variant(LibreYOLO26, VARIANTS, "libreyolo26_s_seg", **kwargs)


def libreyolo26_s_pose(**kwargs) -> LibreYOLO26:
    return build_model_variant(LibreYOLO26, VARIANTS, "libreyolo26_s_pose", **kwargs)


def libreyolo26_s_obb(**kwargs) -> LibreYOLO26:
    return build_model_variant(LibreYOLO26, VARIANTS, "libreyolo26_s_obb", **kwargs)


def libreyolo26_s_cls(**kwargs) -> LibreYOLO26:
    return build_model_variant(LibreYOLO26, VARIANTS, "libreyolo26_s_cls", **kwargs)


def libreyolo26_s_obj365(**kwargs) -> LibreYOLO26:
    return build_model_variant(LibreYOLO26, VARIANTS, "libreyolo26_s_obj365", **kwargs)


def libreyolo26_m(**kwargs) -> LibreYOLO26:
    return build_model_variant(LibreYOLO26, VARIANTS, "libreyolo26_m", **kwargs)


def libreyolo26_m_seg(**kwargs) -> LibreYOLO26:
    return build_model_variant(LibreYOLO26, VARIANTS, "libreyolo26_m_seg", **kwargs)


def libreyolo26_m_pose(**kwargs) -> LibreYOLO26:
    return build_model_variant(LibreYOLO26, VARIANTS, "libreyolo26_m_pose", **kwargs)


def libreyolo26_m_obb(**kwargs) -> LibreYOLO26:
    return build_model_variant(LibreYOLO26, VARIANTS, "libreyolo26_m_obb", **kwargs)


def libreyolo26_m_cls(**kwargs) -> LibreYOLO26:
    return build_model_variant(LibreYOLO26, VARIANTS, "libreyolo26_m_cls", **kwargs)


def libreyolo26_m_obj365(**kwargs) -> LibreYOLO26:
    return build_model_variant(LibreYOLO26, VARIANTS, "libreyolo26_m_obj365", **kwargs)


def libreyolo26_l(**kwargs) -> LibreYOLO26:
    return build_model_variant(LibreYOLO26, VARIANTS, "libreyolo26_l", **kwargs)


def libreyolo26_l_seg(**kwargs) -> LibreYOLO26:
    return build_model_variant(LibreYOLO26, VARIANTS, "libreyolo26_l_seg", **kwargs)


def libreyolo26_l_pose(**kwargs) -> LibreYOLO26:
    return build_model_variant(LibreYOLO26, VARIANTS, "libreyolo26_l_pose", **kwargs)


def libreyolo26_l_obb(**kwargs) -> LibreYOLO26:
    return build_model_variant(LibreYOLO26, VARIANTS, "libreyolo26_l_obb", **kwargs)


def libreyolo26_l_cls(**kwargs) -> LibreYOLO26:
    return build_model_variant(LibreYOLO26, VARIANTS, "libreyolo26_l_cls", **kwargs)


def libreyolo26_l_obj365(**kwargs) -> LibreYOLO26:
    return build_model_variant(LibreYOLO26, VARIANTS, "libreyolo26_l_obj365", **kwargs)


def libreyolo26_xl(**kwargs) -> LibreYOLO26:
    return build_model_variant(LibreYOLO26, VARIANTS, "libreyolo26_xl", **kwargs)


def libreyolo26_xl_seg(**kwargs) -> LibreYOLO26:
    return build_model_variant(LibreYOLO26, VARIANTS, "libreyolo26_xl_seg", **kwargs)


def libreyolo26_xl_pose(**kwargs) -> LibreYOLO26:
    return build_model_variant(LibreYOLO26, VARIANTS, "libreyolo26_xl_pose", **kwargs)


def libreyolo26_xl_obb(**kwargs) -> LibreYOLO26:
    return build_model_variant(LibreYOLO26, VARIANTS, "libreyolo26_xl_obb", **kwargs)


def libreyolo26_xl_cls(**kwargs) -> LibreYOLO26:
    return build_model_variant(LibreYOLO26, VARIANTS, "libreyolo26_xl_cls", **kwargs)


def libreyolo26_xl_obj365(**kwargs) -> LibreYOLO26:
    return build_model_variant(LibreYOLO26, VARIANTS, "libreyolo26_xl_obj365", **kwargs)


def _catalog_model_variants():
    from meristax.catalog import (
        ModelInput,
        ModelProvenance,
        ModelVariant,
        PretrainedWeights,
    )

    for name, (_, config) in VARIANTS.items():
        spec = get_image_preprocessing_spec(name)
        yield ModelVariant(
            key=f"vision/{name}",
            modality="vision",
            family="libreyolo26",
            variant=name,
            model_registry_key="libreyolo26",
            constructor=f"{__name__}.{name}",
            inputs=(
                ModelInput(
                    "x",
                    (3, spec.size, spec.size),
                    ("channels", "height", "width"),
                    "float32",
                    "RGB, "
                    + (
                        "ImageNet normalized"
                        if spec.task == "classification"
                        else "letterboxed in [0, 1]"
                    ),
                ),
            ),
            pretrained=PretrainedWeights.from_manifest(name),
            provenance=ModelProvenance(
                "models/libreyolo26.py", "https://github.com/LibreYOLO/libreyolo26"
            ),
            notes=(f"Task: {config['task']}",),
            field_status=(
                ("inputs", "complete"),
                ("pretrained", "complete"),
                ("provenance", "complete"),
                ("notes", "complete"),
            ),
        )
