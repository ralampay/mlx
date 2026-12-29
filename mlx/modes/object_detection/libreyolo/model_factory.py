"""Construction and checkpoint loading for LibreYOLO detectors."""

from typing import Any

from mlx.core.exceptions import MLXUserError
from mlx.modes.object_detection.libreyolo.utils import (
    LibreYOLOModelSpec,
    dependency_error,
)


def load_detector_checkpoint(path, *, device: str) -> Any:
    try:
        from libreyolo import LibreYOLO
    except ImportError as exc:
        raise dependency_error("loading a detector checkpoint") from exc

    model = LibreYOLO(str(path), device=device, task="detect")
    family = getattr(model, "FAMILY", "")
    if isinstance(family, str) and family.lower().partition("_")[0] == "yolo9":
        raise MLXUserError("YOLO9 detectors are no longer supported. Supply a YOLOX checkpoint.")
    return model


def build_scratch_model(spec: LibreYOLOModelSpec, *, device: str) -> Any:
    try:
        import libreyolo
    except ImportError as exc:
        raise dependency_error("constructing an object-detection model") from exc

    try:
        constructor = getattr(libreyolo, spec.constructor_name)
    except (AttributeError, ImportError) as exc:
        raise MLXUserError(
            f"The installed LibreYOLO does not expose {spec.constructor_name}. "
            "Install a LibreYOLO build that provides this model, or point "
            "PYTHONPATH at its local checkout, and try again."
        ) from exc

    return constructor(model_path=None, size=spec.size, device=device, task="detect")
