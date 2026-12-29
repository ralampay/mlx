"""Evaluate saved observations without constructing detectors or trackers."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from mlx.core.artifacts import write_json_atomic
from mlx.core.exceptions import MLXUserError
from mlx.modes.object_detection.tracking.class_aware import read_class_aware_tracking_file
from mlx.modes.object_detection.tracking.evaluation import (
    TRACKING_METRICS, TrackingBenchmarkResult, build_tracking_accumulator,
    require_motmetrics, tracking_metrics_result,
)
from mlx.modes.object_detection.tracking.ground_truth import (
    PreparedTrackingGroundTruth, prepare_tracking_ground_truth, validate_evaluation_options,
    validate_frame_count, validate_frame_range,
)
from mlx.modes.object_detection.tracking.mot import read_mot_file


@dataclass(frozen=True, slots=True)
class ClassTrackingMetrics:
    class_id: int
    metrics: TrackingBenchmarkResult


@dataclass(frozen=True, slots=True)
class ClassAwareTrackingEvaluationResult:
    pooled: TrackingBenchmarkResult
    per_class: tuple[ClassTrackingMetrics, ...]
    iou_threshold: float
    class_map: tuple[tuple[int, int], ...]

    def to_dict(self) -> dict:
        return {
            "schema_version": "mlx.tracking.evaluation/v1",
            "evaluation_mode": "class-aware",
            "iou_threshold": self.iou_threshold,
            "class_map": {str(k): v for k, v in self.class_map},
            "pooled": self.pooled.to_dict(),
            "per_class": [{"class_id": row.class_id, **row.metrics.to_dict()} for row in self.per_class],
        }


def pooled_tracking_metrics(result):
    return result.pooled if isinstance(result, ClassAwareTrackingEvaluationResult) else result


class EvaluateTracking:
    def __init__(self, *, predictions_path: Path, ground_truth_path: Path, output_path: Path,
                 frame_count: int, evaluation_mode: str = "class-agnostic",
                 ground_truth_format: str = "mot", class_map_path: Path | None = None,
                 prediction_format: str = "mlx-jsonl", iou_threshold: float = 0.5,
                 overwrite: bool = False, prediction_reader: Callable | None = None,
                 ground_truth_loader: Callable = prepare_tracking_ground_truth,
                 result_writer: Callable = write_json_atomic,
                 prepared_ground_truth: PreparedTrackingGroundTruth | None = None):
        self.prepared_ground_truth = prepared_ground_truth
        self.predictions_path, self.ground_truth_path = predictions_path, ground_truth_path
        self.output_path, self.frame_count = output_path, frame_count
        self.evaluation_mode, self.ground_truth_format = evaluation_mode, ground_truth_format
        self.class_map_path, self.prediction_format = class_map_path, prediction_format
        self.iou_threshold, self.overwrite = iou_threshold, overwrite
        self.prediction_reader, self.ground_truth_loader = prediction_reader, ground_truth_loader
        self.result_writer = result_writer

    def execute(self) -> TrackingBenchmarkResult | ClassAwareTrackingEvaluationResult:
        validate_frame_count(self.frame_count)
        if not 0 < self.iou_threshold <= 1:
            raise MLXUserError("--benchmark-iou must be greater than 0 and at most 1.")
        if self.prediction_format not in {"mot", "mlx-jsonl"}:
            raise MLXUserError("Prediction format must be mot or mlx-jsonl.")
        if self.evaluation_mode == "class-aware" and self.prediction_format != "mlx-jsonl":
            raise MLXUserError("Class-aware evaluation requires tracks.jsonl predictions.")
        inputs = [self.predictions_path, self.ground_truth_path]
        if self.class_map_path is not None:
            inputs.append(self.class_map_path)
        if self.output_path.resolve() in {p.resolve() for p in inputs}:
            raise MLXUserError("Evaluation output must not replace an input file.")
        if self.output_path.exists() and not self.overwrite:
            raise MLXUserError(f"Tracking metrics already exist: {self.output_path}. Pass --overwrite to replace them.")
        if self.prepared_ground_truth is None:
            ground_truth, mapping = self.ground_truth_loader(
                self.ground_truth_path, format=self.ground_truth_format, mode=self.evaluation_mode,
                class_map_path=self.class_map_path, frame_count=self.frame_count,
            )
        else:
            validate_evaluation_options(self.evaluation_mode, self.ground_truth_format, self.class_map_path)
            ground_truth, mapping = self.prepared_ground_truth
            if self.evaluation_mode == "class-aware" and any(r.class_id is None for r in ground_truth):
                raise MLXUserError("Class-aware evaluation requires labeled prepared annotations.")
            validate_frame_range(ground_truth, self.frame_count, "Ground truth")
        reader = self.prediction_reader or (
            read_class_aware_tracking_file if self.prediction_format == "mlx-jsonl" else read_mot_file
        )
        predictions = reader(self.predictions_path)
        validate_frame_range(predictions, self.frame_count, "Predictions")
        if self.evaluation_mode == "class-aware":
            result = self._evaluate_classes(ground_truth, predictions, mapping)
        else:
            expected = tuple(r.to_mot_record() for r in ground_truth)
            actual = tuple(r.to_mot_record() for r in predictions) if self.prediction_format == "mlx-jsonl" else predictions
            accumulator = build_tracking_accumulator(expected, actual, self.frame_count, self.iou_threshold)
            summary = require_motmetrics().metrics.create().compute(
                accumulator, metrics=list(TRACKING_METRICS), name="tracking",
            ).loc["tracking"]
            result = tracking_metrics_result(summary, len(actual), self.frame_count)
        try:
            self.result_writer(self.output_path, result.to_dict())
        except OSError as exc:
            raise MLXUserError(f"Unable to write tracking metrics '{self.output_path}': {exc}") from exc
        return result

    def _evaluate_classes(self, ground_truth, predictions, mapping):
        classes = sorted({r.class_id for r in ground_truth} | {r.class_id for r in predictions})
        accumulators, counts = [], []
        for category in classes:
            expected = tuple(r.to_mot_record() for r in ground_truth if r.class_id == category)
            actual = tuple(r.to_mot_record() for r in predictions if r.class_id == category)
            accumulators.append(build_tracking_accumulator(expected, actual, self.frame_count, self.iou_threshold))
            counts.append(len(actual))
        # An empty sequence still has a known duration and defined zero counts.
        if not accumulators:
            accumulators.append(build_tracking_accumulator((), (), self.frame_count, self.iou_threshold))
        names = [str(c) for c in classes] or ["empty"]
        summary = require_motmetrics().metrics.create().compute_many(
            accumulators, metrics=list(TRACKING_METRICS), names=names, generate_overall=True,
        )
        per_class = tuple(ClassTrackingMetrics(c, tracking_metrics_result(summary.loc[str(c)], n, self.frame_count))
                          for c, n in zip(classes, counts))
        pooled = tracking_metrics_result(summary.loc["OVERALL"], len(predictions), self.frame_count)
        return ClassAwareTrackingEvaluationResult(pooled, per_class, self.iou_threshold, tuple(sorted(mapping.items())))
