"""Checkpoint inventory shared by host preprocessing and model factories."""

from .image_preprocessing import ImagePreprocessingSpec

INPUTS = {
    "det": ImagePreprocessingSpec(640, "detection", 80),
    "seg": ImagePreprocessingSpec(640, "segmentation", 80),
    "pose": ImagePreprocessingSpec(640, "pose", 1),
    "obb": ImagePreprocessingSpec(1024, "oriented_detection", 15),
    "cls": ImagePreprocessingSpec(224, "classification", 1000),
    "obj365": ImagePreprocessingSpec(640, "detection", 365),
}
VARIANTS = {
    "libreyolo26_" + size + ("_" + task if task != "det" else ""): (
        {},
        {"size": size, "task": task},
    )
    for size in ("n", "s", "m", "l", "xl")
    for task in INPUTS
}
