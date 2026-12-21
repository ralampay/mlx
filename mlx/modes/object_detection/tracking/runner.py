from __future__ import annotations

from pathlib import Path
from typing import Any

from mlx.core.exceptions import MLXUserError
from mlx.core.commands import NullWorkflowReporter, emit
from mlx.modes.object_detection.presentation import RichWorkflowReporter
from mlx.modes.object_detection.streaming import OpenCVFrameSink
from mlx.modes.object_detection.tracking.evaluate import EvaluateTracking
from mlx.modes.object_detection.tracking.benchmark import BenchmarkTrackingDataset
from mlx.modes.object_detection.tracking.class_aware import (
    ExportMOTFromClassAwareTracking,
)
from mlx.modes.object_detection.tracking.presentation import (
    TrackingTrajectoryRenderer,
    annotate_tracks,
    print_trackers,
    print_tracking_benchmark,
    print_tracking_dataset_benchmark,
)
from mlx.modes.object_detection.tracking.preparation import PrepareTrackingBenchmarks
from mlx.modes.object_detection.tracking.registry import TrackerRegistry, list_trackers
from mlx.modes.object_detection.tracking.requests import (
    TrackingBenchmarkRequest,
    TrackingRequest,
)
from mlx.modes.object_detection.tracking.session import RunTrackingVideo
from mlx.modes.object_detection.providers import ProviderRegistry
from mlx.modes.object_detection.tracking.replay import ExportTrackingReplay


def run_tracking(config: dict[str, Any], *, tracker_registry: TrackerRegistry | None = None,
                 provider_registry: ProviderRegistry | None = None):
    action = config.get("action") or "run"
    is_json = config.get("output_format") == "json"
    reporter = NullWorkflowReporter() if is_json else RichWorkflowReporter()
    if action == "evaluate":
        if not config.get("tracking_jsonl") or not config.get("ground_truth") or not config.get("output_path"):
            raise MLXUserError("Tracking evaluation requires --tracking-jsonl, --ground-truth, and --output.")
        if config.get("track_class_ids"):
            raise MLXUserError("Offline evaluation uses all saved predictions; --track-class-id applies to run or export-mot.")
        result = EvaluateTracking(
            predictions_path=Path(config["tracking_jsonl"]).expanduser(),
            ground_truth_path=Path(config["ground_truth"]).expanduser(),
            output_path=Path(config["output_path"]).expanduser() / "metrics.json",
            frame_count=config.get("frame_count"),
            evaluation_mode=config.get("evaluation_mode", "class-agnostic"),
            ground_truth_format=config.get("ground_truth_format") or "mot",
            class_map_path=Path(config["class_map"]).expanduser() if config.get("class_map") else None,
            iou_threshold=config.get("benchmark_iou", 0.5), overwrite=bool(config.get("overwrite", False)),
        ).execute()
        if not is_json:
            print_tracking_benchmark(result)
        return result.to_dict() if is_json else result
    if action == "build-dataset":
        if not config.get("dataset_path") or not config.get("output_path"):
            raise MLXUserError("Tracking dataset preparation requires --dataset SOURCE and --output DESTINATION.")
        return PrepareTrackingBenchmarks(Path(config["dataset_path"]), Path(config["output_path"]), reporter=reporter).execute()
    if action == "benchmark":
        if not config.get("dataset_path"):
            raise MLXUserError("Tracking benchmarking requires --dataset pointing to prepared sequences.")
        split = config.get("split")
        if "_explicit_options" in config and "split" not in config["_explicit_options"]:
            split = None
        request = TrackingBenchmarkRequest(
            dataset_path=config["dataset_path"],
            tracking=TrackingRequest.from_config({**config, "display": False} if is_json else config),
            split=split,
            real_time_results=config.get("real_time_results", True),
        )
        result = BenchmarkTrackingDataset(
            request, reporter=reporter, tracker_registry=tracker_registry, provider_registry=provider_registry,
            display_factory=lambda: OpenCVFrameSink(title="MLX Tracking Benchmark", delay_ms=1),
            renderer_factory=TrackingTrajectoryRenderer,
        ).execute()
        if not is_json:
            print_tracking_dataset_benchmark(result.sequences)
        return result
    if action == "ls-trackers":
        trackers = list_trackers(registry=tracker_registry)
        if not is_json:
            print_trackers(trackers)
        return trackers
    if action == "export-replay":
        if not config.get("file_path") or not config.get("output_path"):
            raise MLXUserError("Replay export requires --file-path tracks.txt and --output DIRECTORY.")
        if config.get("class_map") and not config.get("ground_truth"):
            raise MLXUserError("Replay --class-map requires --ground-truth.")
        result = ExportTrackingReplay(
            predictions_path=Path(config["file_path"]).expanduser(),
            output_dir=Path(config["output_path"]).expanduser(),
            class_aware_path=Path(config["tracking_jsonl"]).expanduser() if config.get("tracking_jsonl") else None,
            ground_truth_path=Path(config["ground_truth"]).expanduser() if config.get("ground_truth") else None,
            ground_truth_format=config.get("ground_truth_format") or "mot",
            class_map_path=Path(config["class_map"]).expanduser() if config.get("class_map") else None,
            frame_count=config.get("frame_count"), fps=config.get("replay_fps", 30.0),
            frame_width=config.get("replay_width"), frame_height=config.get("replay_height"),
            overwrite=bool(config.get("overwrite", False)),
        ).execute()
        emit(reporter, "success", f"Saved replay to {result.html_path} and {result.data_path}.")
        return result
    if action == "export-mot":
        source_path = config.get("tracking_jsonl")
        output_path = config.get("output_path")
        if not source_path:
            raise MLXUserError(
                "Tracking MOT export requires --tracking-jsonl pointing to "
                "tracks.jsonl."
            )
        if not output_path:
            raise MLXUserError(
                "Tracking MOT export requires --output pointing to a result directory."
            )
        return ExportMOTFromClassAwareTracking(
            source_path=Path(source_path).expanduser(),
            output_dir=Path(output_path).expanduser(),
            class_ids=tuple(config.get("track_class_ids") or ()),
            overwrite=bool(config.get("overwrite", False)),
            reporter=reporter,
        ).execute()
    if action == "run":
        request = TrackingRequest.from_config(
            {**config, "display": False} if is_json else config
        )
        sink = (
            OpenCVFrameSink(title="MLX Tracking", delay_ms=10)
            if request.display
            else None
        )
        result = RunTrackingVideo(
            request,
            tracker_registry=tracker_registry, provider_registry=provider_registry,
            frame_sink=sink,
            renderer=annotate_tracks if sink is not None else None,
            reporter=reporter,
        ).execute()
        if result.benchmark is not None and not is_json:
            print_tracking_benchmark(result.benchmark)
        return result
    raise MLXUserError(
        f"Unsupported action '{action}' for track. Available actions: "
        "benchmark, build-dataset, evaluate, export-mot, export-replay, ls-trackers, run."
    )
