from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module
from types import MappingProxyType
from typing import Any, Mapping


class UnknownModeError(ValueError):
    """Raised when the selected mode is not registered."""


ModeRunner = Callable[[dict[str, Any]], Any]


@dataclass(frozen=True)
class ModeDescriptor:
    name: str
    aliases: tuple[str, ...]
    runner: str
    default_action: str
    actions: tuple[str, ...]
    purpose: str
    options: str | None = None
    option_validator: str | None = None
    validation_options: tuple[str, ...] = ()


MODE_DESCRIPTORS: tuple[ModeDescriptor, ...] = (
    ModeDescriptor(
        name="time_series", aliases=("time-series",),
        runner="mlx.modes.time_series.runner:run_time_series",
        default_action="ls-models", actions=("ls-models", "train", "synthesize", "benchmark"),
        purpose="Numeric temporal VAE training, synthetic generation, and quality evaluation",
        options="mlx.modes.time_series.cli_options:OPTIONS",
    ),
    ModeDescriptor(
        name="sar", aliases=(), runner="mlx.modes.sar.runner:run_sar",
        default_action="search", actions=("search", "download", "prepare"),
        purpose="Sentinel-1 SAR discovery, verified downloads, and radar-grid preparation",
        options="mlx.modes.sar.cli_options:OPTIONS",
    ),
    ModeDescriptor(
        name="autoencoder",
        options="mlx.modes.autoencoder.cli_options:OPTIONS",
        aliases=(),
        runner="mlx.modes.autoencoder.runner:run_autoencoder",
        default_action="ls-models",
        actions=("train", "embed", "ls-models", "ls-loss-functions", "ls-losses"),
        purpose="Generic one-dimensional vector autoencoder training and embedding",
    ),
    ModeDescriptor(
        name="object_detection",
        option_validator="mlx.modes.object_detection.cli_options:validate_detection_options",
        validation_options=("distiller", "distill_loss", "distill_weight", "distill_temperature", "distill_mask_ratio", "frame_skip"),
        options="mlx.modes.object_detection.cli_options:OPTIONS",
        aliases=("object-detection",),
        runner="mlx.modes.object_detection.runner:run_object_detection",
        default_action="train",
        actions=("train", "fine-tune", "benchmark", "best-model", "resume", "status", "stop", "compare-models", "comparison-status", "comparison-test", "convert", "infer-camera", "infer-video", "ls-models", "adapter-verify", "adapter-prepare", "adapter-prepare-neu-det", "adapter-calibrate", "adapter-experiment", "adapter-report", "adapter-slice-predict", "adapter-slice-report", "adapter-zero-shot", "adapter-zero-shot-report"),
        purpose="Provider-backed detection training, evaluation, and inference",
    ),
    ModeDescriptor(
        name="track",
        options="mlx.modes.object_detection.tracking.cli_options:OPTIONS",
        aliases=("tracking",),
        runner="mlx.modes.object_detection.tracking.runner:run_tracking",
        default_action="run",
        actions=("run", "benchmark", "build-dataset", "evaluate", "export-mot", "export-replay", "ls-trackers"),
        purpose="Provider-neutral video tracking and MOT benchmarking",
    ),
    ModeDescriptor(
        name="image_classification",
        options="mlx.modes.image_classification.cli_options:OPTIONS",
        aliases=("image-classification",),
        runner="mlx.modes.image_classification.runner:run_image_classification",
        default_action="test",
        actions=("train", "test", "benchmark", "resume", "status", "stop", "infer-image", "cam", "build-dataset", "ls-models", "ls-losses", "ls-cam-methods"),
        purpose="One-shot and standard image-classification workflows",
    ),
    ModeDescriptor(
        name="image_recognition_oc",
        aliases=("image-recognition-oc",),
        runner="mlx.modes.image_recognition_oc.runner:run_image_recognition_oc",
        default_action="ls-models",
        actions=("train", "train-all", "infer-image", "benchmark", "resume", "status", "stop", "ls-models"),
        purpose="Normal-only still-image one-class recognition",
    ),
    ModeDescriptor(
        name="segmentation",
        aliases=(),
        runner="mlx.modes.segmentation.runner:run_segmentation",
        default_action="test",
        actions=("train", "test", "benchmark", "infer-image", "infer-camera", "infer-video", "build-dataset", "ls-models", "ls-losses"),
        purpose="Semantic segmentation workflows for U-Net style models",
    ),
    ModeDescriptor(
        name="saliency_mapping",
        options="mlx.modes.saliency_mapping.cli_options:OPTIONS",
        aliases=("saliency-mapping",),
        runner="mlx.modes.saliency_mapping.runner:run_saliency_mapping",
        default_action="test",
        actions=("train", "test", "benchmark", "infer-image", "build-dataset", "ls-models"),
        purpose="Still-image single-channel salient-object detection",
    ),
    ModeDescriptor(
        name="video_anomaly_detection",
        options="mlx.modes.video_anomaly_detection.cli_options:OPTIONS",
        aliases=("video-anomaly-detection",),
        runner="mlx.modes.video_anomaly_detection.runner:run_video_anomaly_detection",
        default_action="ls-models",
        actions=("train", "train-all", "benchmark", "resume", "status", "infer-video", "ls-models"),
        purpose="Normal-only clip-level video anomaly detection",
    ),
    ModeDescriptor(
        name="text_embedding",
        options="mlx.modes.text_embedding.cli_options:OPTIONS",
        aliases=("text-embedding", "nlp"),
        runner="mlx.modes.text_embedding.runner:run_text_embedding",
        default_action="embed",
        actions=("embed", "benchmark", "ls-metrics", "ls-vector-stores", "ls-embedding-backends", "prepare-datasets", "benchmark-autoencoders", "select-autoencoder-settings"),
        purpose="GGUF text embedding and retrieval benchmarking workflows",
    ),
)

MODE_DESCRIPTOR_REGISTRY: Mapping[str, ModeDescriptor] = MappingProxyType({
    alias: descriptor
    for descriptor in MODE_DESCRIPTORS
    for alias in (descriptor.name, *descriptor.aliases)
})

# Compatibility mapping retained for callers that inspect the historic registry.
MODE_REGISTRY: Mapping[str, str] = MappingProxyType({
    alias: descriptor.runner for alias, descriptor in MODE_DESCRIPTOR_REGISTRY.items()
})


def resolve_mode_descriptor(mode: str) -> ModeDescriptor:
    descriptor = MODE_DESCRIPTOR_REGISTRY.get(mode)
    if descriptor is None:
        raise UnknownModeError(f"Unknown mode '{mode}'.")
    return descriptor


def resolve_mode_runner(mode: str) -> ModeRunner:
    dotted_path = resolve_mode_descriptor(mode).runner
    module_path, function_name = dotted_path.split(":")
    return getattr(import_module(module_path), function_name)


__all__ = [
    "MODE_DESCRIPTORS",
    "MODE_DESCRIPTOR_REGISTRY",
    "MODE_REGISTRY",
    "ModeDescriptor",
    "ModeRunner",
    "UnknownModeError",
    "resolve_mode_descriptor",
    "resolve_mode_runner",
    "validate_mode_options",
]


def validate_mode_options(config: Mapping[str, Any]) -> None:
    """Validate opt-in feature flags, including use from an unsupported mode."""
    from mlx.core.extensions import load_reference

    for descriptor in MODE_DESCRIPTORS:
        if descriptor.option_validator and any(config.get(key) is not None for key in descriptor.validation_options):
            load_reference(descriptor.option_validator, kind="CLI validation")(config)
