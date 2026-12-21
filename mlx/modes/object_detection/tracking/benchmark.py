"""Dataset benchmark orchestration using existing tracking and MOT evaluation."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import sys

from mlx.core.artifacts import sha256_file, write_csv, write_json_atomic
from mlx.core.commands import NullWorkflowReporter, emit
from mlx.core.exceptions import MLXUserError
from mlx.core.streaming import OpenCVFrameSource
from mlx.modes.object_detection.providers import ProviderRegistry
from .registry import TrackerRegistry
from .artifacts import protect_inputs, session_outputs, tracking_inputs
from .detection import create_tracking_detector
from mlx.modes.object_detection.tracking.data import SequenceFrameSource, discover_tracking_sequences
from mlx.modes.object_detection.tracking.evaluate import ClassAwareTrackingEvaluationResult, pooled_tracking_metrics
from mlx.modes.object_detection.tracking.ground_truth import prepare_tracking_ground_truth
from mlx.modes.object_detection.tracking.evaluation import require_motmetrics
from mlx.modes.object_detection.tracking.requests import TrackingBenchmarkRequest
from mlx.modes.object_detection.tracking.session import RunTrackingVideo
from mlx.modes.object_detection.tracking.video import CompileTrackingVideo, TrackingVideoSink, TrackingVideoWriter


@dataclass(frozen=True)
class TrackingDatasetBenchmarkResult:
    output_path: Path
    sequences: tuple[dict, ...]
    complete: bool


class BenchmarkTrackingDataset:
    def __init__(self, request: TrackingBenchmarkRequest, *, detector=None,
                 source_factory=SequenceFrameSource, compiler_factory=CompileTrackingVideo,
                 writer_factory=TrackingVideoWriter, session_factory=RunTrackingVideo,
                 display_factory=None, renderer_factory=None, reporter=None,
                 tracker_registry: TrackerRegistry | None = None,
                 provider_registry: ProviderRegistry | None = None):
        self.request = request
        self.tracker_registry = tracker_registry
        self.provider_registry = provider_registry
        self.detector = detector
        self.source_factory = source_factory
        self.compiler_factory = compiler_factory
        self.writer_factory = writer_factory
        self.session_factory = session_factory
        self.display_factory = display_factory
        self.renderer_factory = renderer_factory
        self.reporter = reporter or NullWorkflowReporter()

    def execute(self) -> TrackingDatasetBenchmarkResult:
        request = self.request
        tracking = request.tracking
        if not tracking.output_path:
            raise MLXUserError("Tracking benchmark requires --output pointing to a result directory.")
        if not 0.0 < tracking.benchmark_iou <= 1.0:
            raise MLXUserError("--benchmark-iou must be greater than 0 and at most 1.")
        if any(class_id < 0 for class_id in tracking.track_class_ids):
            raise MLXUserError("--track-class-id values must be zero or greater.")
        if request.real_time_results and self.renderer_factory is None:
            raise MLXUserError("Visual tracking benchmarks require an injected trajectory renderer factory.")
        sequences = discover_tracking_sequences(Path(request.dataset_path).expanduser(), request.split)
        output = Path(tracking.output_path).expanduser().resolve()
        prepared = self._preflight(sequences, output)
        require_motmetrics()
        if tracking.overwrite:
            (output / "per_class.csv").unlink(missing_ok=True)
        detector = self.detector if self.detector is not None else create_tracking_detector(tracking, self.provider_registry)
        metadata = {
            "version": 1, "evaluation": "MLX tracking metrics (not official dataset protocols)",
            "evaluation_mode": tracking.evaluation_mode,
            "settings": request, "complete": False,
            "model_sha256": sha256_file(tracking.model_path) if tracking.model_path and Path(tracking.model_path).is_file() else None,
            "inputs": [{"sequence": s.key, "manifest_sha256": sha256_file(s.root / "sequence.json")} for s in sequences],
        }
        write_json_atomic(output / "run_metadata.json", metadata)
        rows = []
        try:
            for sequence in sequences:
                emit(self.reporter, "info", f"Benchmarking {sequence.key} ({sequence.frame_count} frames).")
                row = self._run_sequence(sequence, output / sequence.key, detector, prepared.pop(sequence.key, None))
                rows.append(row)
                self._write_summary(output, rows, False)
                if row["status"] != "complete":
                    break
        except Exception as exc:
            rows.append({"sequence": sequence.key, "status": "failed", "error": str(exc)})
            self._write_summary(output, rows, False)
            if isinstance(exc, MLXUserError):
                raise
            raise MLXUserError(f"Tracking benchmark failed for '{sequence.key}': {exc}") from exc
        complete = len(rows) == len(sequences) and all(r["status"] == "complete" for r in rows)
        self._write_summary(output, rows, complete)
        write_json_atomic(output / "run_metadata.json", {**metadata, "complete": complete})
        return TrackingDatasetBenchmarkResult(output, tuple(rows), complete)

    def _preflight(self, sequences, output):
        tracking = self.request.tracking
        prepared = {}
        inputs = tracking_inputs(tracking)
        summary_paths = [output / name for name in ("summary.json", "summary.csv", "per_class.csv", "run_metadata.json")]
        protect_inputs(summary_paths, inputs)
        for sequence in sequences:
            destination = output / sequence.key
            if destination.resolve() != destination:
                raise MLXUserError(f"Benchmark sequence output cannot follow symlinks: {destination}")
            outputs = session_outputs(destination, replay=True, metrics=True)
            outputs.extend((destination / "compiled.avi", destination / "annotated.mp4"))
            protect_inputs(outputs, inputs)
            if tracking.ground_truth_format is not None and tracking.ground_truth_format != sequence.ground_truth_format:
                raise MLXUserError(f"Ground-truth format conflicts with manifest for '{sequence.key}'.")
            mapping = Path(tracking.class_map).expanduser() if tracking.class_map else sequence.class_map
            if mapping is not None and mapping.resolve().is_relative_to(output):
                raise MLXUserError("Benchmark class maps must be outside the output directory.")
            annotations = prepare_tracking_ground_truth(
                sequence.ground_truth, format=sequence.ground_truth_format, mode=tracking.evaluation_mode,
                class_map_path=mapping, frame_count=sequence.frame_count,
            )
            if self.session_factory is RunTrackingVideo:
                prepared[sequence.key] = annotations
            if output.is_relative_to(sequence.root.resolve()) or sequence.root.resolve().is_relative_to(output):
                raise MLXUserError("Benchmark output must be separate from prepared sequence inputs.")
        if not tracking.overwrite:
            collisions = list(summary_paths)
            collisions.extend(output / s.key for s in sequences)
            if any(p.exists() for p in collisions):
                raise MLXUserError(f"Benchmark artifacts already exist under '{output}'. Pass --overwrite to replace them.")
        return prepared

    def _run_sequence(self, sequence, output, detector, prepared):
        request = self.request
        writer = source = None
        compiled = annotated = None
        sink = renderer = None
        handed_off = False
        try:
            # Only remove artifacts owned by this command; unrelated files survive.
            # In particular, a cancelled overwrite must not retain old metrics.
            if request.tracking.overwrite:
                stale = ["metrics.json"]
                if not request.real_time_results:
                    stale.extend(("compiled.avi", "annotated.mp4"))
                for name in stale:
                    (output / name).unlink(missing_ok=True)
            if request.real_time_results:
                emit(self.reporter, "info", f"Compiling and verifying lossless video for {sequence.key}.")
                compiled = self.compiler_factory(
                    source_factory=lambda: self.source_factory(sequence), metadata=sequence.metadata(),
                    output_path=output / "compiled.avi",
                ).execute()
                source = OpenCVFrameSource(source="video", file_path=str(compiled))
                annotated = output / "annotated.mp4"
                writer = self.writer_factory(annotated, fps=sequence.fps, width=sequence.width, height=sequence.height)
                display = self.display_factory() if request.tracking.display and self.display_factory else None
                sink = TrackingVideoSink(writer, display)
                renderer = self.renderer_factory()
            else:
                source = self.source_factory(sequence)
            # Existing custom session factories may only accept the original keywords.
            options = {"prepared_ground_truth": prepared} if prepared is not None else {}
            if self.tracker_registry is not None:
                options["tracker_registry"] = self.tracker_registry
            session = self.session_factory(
                replace(request.tracking, file_path=None, output_path=str(output), ground_truth=str(sequence.ground_truth),
                        ground_truth_format=sequence.ground_truth_format,
                        class_map=request.tracking.class_map or (str(sequence.class_map) if sequence.class_map else None)),
                detector=detector, frame_source=source, frame_sink=sink, renderer=renderer, reporter=self.reporter, **options,
            )
            handed_off = True
            result = session.execute()
            if not result.stopped_by_user and result.frames_processed != sequence.frame_count:
                raise MLXUserError(f"Sequence '{sequence.key}' ended before all expected frames were evaluated.")
            if writer is not None:
                writer.finalize()
            return {
                "sequence": sequence.key, "status": "cancelled" if result.stopped_by_user else "complete",
                "frames_processed": result.frames_processed,
                "compiled_video": str(compiled) if compiled else None,
                "annotated_video": str(annotated) if annotated else None,
                "result": result,
                "evaluation_mode": request.tracking.evaluation_mode,
                **(pooled_tracking_metrics(result.benchmark).to_dict() if result.benchmark else {}),
                **({"per_class": result.benchmark.to_dict()["per_class"]}
                   if isinstance(result.benchmark, ClassAwareTrackingEvaluationResult) else {}),
            }
        except BaseException:
            if writer is not None:
                try:
                    writer.abort()
                except OSError as exc:
                    emit(self.reporter, "warning", f"Unable to remove incomplete video: {exc}")
            raise
        finally:
            active_error = sys.exc_info()[1]
            cleanup_errors = []
            for resource in (() if handed_off else (source, sink)):
                if resource is None:
                    continue
                try:
                    resource.release() if resource is source else resource.close()
                except Exception as exc:
                    cleanup_errors.append(exc)
            if cleanup_errors:
                message = f"Benchmark resource cleanup failed: {cleanup_errors}"
                if active_error is None:
                    raise MLXUserError(message) from cleanup_errors[0]
                emit(self.reporter, "warning", message)

    @staticmethod
    def _write_summary(output, rows, complete):
        write_json_atomic(output / "summary.json", {"complete": complete, "sequences": rows})
        columns = ["sequence", "status", "evaluation_mode", "frames_processed", "mota", "motp", "idf1", "precision", "recall",
                   "ground_truth_objects", "predictions", "matches", "false_positives", "misses", "id_switches",
                   "compiled_video", "annotated_video", "error"]
        write_csv(output / "summary.csv", rows, fieldnames=columns)
        class_rows = [{"sequence": row["sequence"], **metrics}
                      for row in rows for metrics in row.get("per_class", [])]
        if any(row.get("evaluation_mode") == "class-aware" for row in rows):
            metric_columns = ["frames", "ground_truth_objects", "predictions", "matches", "false_positives",
                              "misses", "id_switches", "mota", "motp", "idf1", "precision", "recall"]
            write_csv(output / "per_class.csv", class_rows, fieldnames=["sequence", "class_id", *metric_columns])
