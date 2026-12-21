from __future__ import annotations

from pathlib import Path
from typing import Any

from mlx.core.datasets import (
    TrainWithDatasetSource,
    validate_dataset_source_options,
)
from mlx.core.commands import NullWorkflowReporter
from mlx.core.streaming import NullFrameSink
from mlx.core.exceptions import MLXUserError
from mlx.core.configuration import with_explicit_options, normalize_image_dimensions
from mlx.core.extensions import deferred_callable
from mlx.core.ui import print_model_parameter_table
from mlx.modes.segmentation.models import DEFAULT_MODEL, MODEL_GROUP_NAMES
from mlx.modes.segmentation.requests import (
    BuildSegmentationDatasetRequest,
    BenchmarkSegmentationRequest,
    InferSegmentationRequest,
    SegmentationRequest,
    SmokeTestSegmentationRequest,
    TrainSegmentationRequest,
)


BuildSegmentationDataset = deferred_callable(
    "mlx.modes.segmentation.data:BuildSegmentationDataset"
)
normalize_segmentation_transform = deferred_callable(
    "mlx.modes.segmentation.data:normalize_segmentation_transform"
)
segmentation_dataset_root = deferred_callable(
    "mlx.modes.segmentation.data:segmentation_dataset_root"
)
BenchmarkSegmentation = deferred_callable(
    "mlx.modes.segmentation.evaluation:BenchmarkSegmentation"
)
InferSegmentationImage = deferred_callable(
    "mlx.modes.segmentation.inference:InferSegmentationImage"
)
RunSegmentationStreamInference = deferred_callable(
    "mlx.modes.segmentation.inference:RunSegmentationStreamInference"
)
ListSegmentationModels = deferred_callable(
    "mlx.modes.segmentation.list_models:ListSegmentationModels"
)
display_segmentation_result = deferred_callable(
    "mlx.modes.segmentation.presentation:display_segmentation_result"
)
print_segmentation_config_summary = deferred_callable(
    "mlx.modes.segmentation.presentation:print_segmentation_config_summary"
)
RichSegmentationReporter = deferred_callable(
    "mlx.modes.segmentation.presentation:RichSegmentationReporter"
)
resolve_segmentation_dataset_build_request = deferred_callable(
    "mlx.modes.segmentation.presentation:resolve_segmentation_dataset_build_request"
)
SmokeTestSegmentationModel = deferred_callable(
    "mlx.modes.segmentation.train:SmokeTestSegmentationModel"
)
TrainSegmentationModel = deferred_callable(
    "mlx.modes.segmentation.train:TrainSegmentationModel"
)
TrainAllSegmentationModels = deferred_callable(
    "mlx.modes.segmentation.train_all:TrainAllSegmentationModels"
)
validate_all_models_request = deferred_callable(
    "mlx.modes.segmentation.train_all:validate_all_models_request"
)
resolve_model_name = deferred_callable(
    "mlx.modes.segmentation.utils:resolve_model_name"
)
resolve_train_output_paths = deferred_callable(
    "mlx.modes.segmentation.utils:resolve_train_output_paths"
)
OpenCVSegmentationFrameSink = deferred_callable(
    "mlx.modes.segmentation.streaming:OpenCVSegmentationFrameSink"
)
OpenCVSegmentationFrameSource = deferred_callable(
    "mlx.modes.segmentation.streaming:OpenCVSegmentationFrameSource"
)

DEFAULT_CONFIG = {
    "action": "test",
    "batch_size": 4,
    "colored": True,
    "dataset_path": "",
    "device": "cpu",
    "epochs": 50,
    "input_size": (256, 256),
    "transform": "resize",
    "lr": None,
    "mask_threshold": 0.5,
    "num_classes": 2,
    "overlay_alpha": 0.45,
    "split": "test",
}


def _reporter(config: dict[str, Any]):
    return NullWorkflowReporter() if config.get("output_format") == "json" else RichSegmentationReporter()


def _list_models(config: dict[str, Any], **options):
    if config.get("names_only"):
        from mlx.modes.segmentation.models import supported_model_names
        from mlx.core.model_listing import ListComponentNames
        from mlx.core.presentation import display_component_inventory
        result = ListComponentNames(supported_model_names(options.get("model_registry"))).execute()
        if config.get("output_format") != "json":
            display_component_inventory(result, title="Available Models")
        return result

    summaries = ListSegmentationModels(config, **options).execute()
    if config.get("output_format") != "json":
        print_model_parameter_table(summaries, title="Segmentation Models")
    return summaries


def _infer_image(config: dict[str, Any], **options):
    result = InferSegmentationImage(
        InferSegmentationRequest.from_config(config), **options
    ).execute()
    if config.get("output_format") != "json" and config.get("display", True):
        display_segmentation_result(result)
    return result


def _run_stream(config: dict[str, Any], *, source: str, **options):
    request = InferSegmentationRequest.from_config(config)
    frame_source = OpenCVSegmentationFrameSource(
        source=source,
        camera_index=request.camera_index,
        file_path=request.file_path,
    )
    frame_sink = (
        NullFrameSink()
        if config.get("output_format") == "json"
        else OpenCVSegmentationFrameSink(
            title=(
                "MLX Segmentation (Camera)"
                if source == "camera"
                else "MLX Segmentation (Video)"
            ),
            delay_ms=1 if source == "camera" else 10,
        )
    )
    return RunSegmentationStreamInference(
        request,
        source=source,
        frame_source=frame_source,
        frame_sink=frame_sink,
        reporter=_reporter(config),
        **options,
    ).execute()


def _train(config: dict[str, Any], **options):
    from mlx.core.configuration import load_component_options
    config = {**config, "loss_config": load_component_options(config.get("loss_config"), purpose="loss")}
    request_config = dict(config)
    explicit = set(config.get("_explicit_options") or ())
    if request_config.get("dataset_s3_uri") and "dataset_path" not in explicit:
        request_config["dataset_path"] = ""
    request = TrainSegmentationRequest.from_config(request_config)
    reporter = _reporter(config)
    train_all = request.model in MODEL_GROUP_NAMES
    if train_all:
        validate_all_models_request(request)

    def trainer_factory(resolved: TrainSegmentationRequest):
        if train_all:
            return TrainAllSegmentationModels(
                resolved,
                reporter=reporter,
                allow_dataset_source_manifest=bool(resolved.dataset_s3_uri), **options,
            )
        return TrainSegmentationModel(resolved, reporter=reporter, **options)

    def artifact_dir_resolver(resolved: TrainSegmentationRequest) -> Path:
        if train_all:
            return Path(str(resolved.output_path)).expanduser()
        return resolve_train_output_paths(
            resolved.to_config(), model_name=resolve_model_name(resolved.to_config())
        )["output_dir"]

    return TrainWithDatasetSource(
        request,
        trainer_factory=trainer_factory,
        root_resolver=segmentation_dataset_root,
        artifact_dir_resolver=artifact_dir_resolver,
        profile=config.get("profile"),
        reporter=reporter,
    ).execute()


def _list_losses(config):
    from mlx.core.model_listing import ListComponentNames
    from mlx.core.presentation import display_component_inventory
    from mlx.modes.segmentation.losses import LOSS_DEFINITIONS
    result = ListComponentNames(LOSS_DEFINITIONS).execute()
    if config.get("output_format") != "json":
        display_component_inventory(result, title="Available Losses")
    return result


ACTION_HANDLERS = {
    "ls-losses": _list_losses,
    "benchmark": lambda config, **options: BenchmarkSegmentation(
        BenchmarkSegmentationRequest.from_config(config),
        reporter=_reporter(config), **options,
    ).execute(),
    "build-dataset": lambda config: BuildSegmentationDataset(
        BuildSegmentationDatasetRequest.from_config(config),
        reporter=_reporter(config),
        input_resolver=resolve_segmentation_dataset_build_request,
    ).execute(),
    "infer-camera": lambda config, **options: _run_stream(config, source="camera", **options),
    "infer-image": _infer_image,
    "infer-video": lambda config, **options: _run_stream(config, source="video", **options),
    "ls-models": _list_models,
    "test": lambda config, **options: SmokeTestSegmentationModel(
        SmokeTestSegmentationRequest.from_config(config),
        reporter=_reporter(config), **options,
    ).execute(),
    "train": _train,
}


def run_segmentation(mode_config: dict[str, Any], *, model_registry=None) -> Any:
    mode_config = with_explicit_options(mode_config)
    config = {**DEFAULT_CONFIG, **mode_config}
    if "workers" not in mode_config["_explicit_options"]:
        config["workers"] = 2
    config["action"] = config.get("action") or DEFAULT_CONFIG["action"]
    validate_dataset_source_options(config, action=config["action"])
    options = {}
    if model_registry is not None and config["action"] not in {"ls-losses", "build-dataset"}:
        options["model_registry"] = model_registry
    if config["action"] in {"ls-models", "ls-losses"}:
        return ACTION_HANDLERS[config["action"]](config, **options)

    config["model"] = mode_config.get("model") or DEFAULT_MODEL
    if config["model"] in MODEL_GROUP_NAMES and config["action"] != "train":
        raise MLXUserError(
            f"Segmentation --model {config['model']} is supported only with --action train."
        )
    config = normalize_image_dimensions(config, default=(256, 256))
    config["transform"] = normalize_segmentation_transform(config.get("transform"))

    if config.get("output_format") != "json":
        print_segmentation_config_summary(config["model"], config)

    handler = ACTION_HANDLERS.get(config["action"])
    if handler is None:
        available = ", ".join(sorted(ACTION_HANDLERS))
        raise MLXUserError(
            f"Unsupported action '{config['action']}' for segmentation. Available actions: {available}."
        )
    return handler(config, **options)
