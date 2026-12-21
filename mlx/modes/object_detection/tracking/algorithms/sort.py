from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .association import AssociationStrategy, resolve_association
from .lifecycle import TrackLifecycle
from .motion import BoundingBoxKalmanFilter, MotionFactory, validate_common_settings
from mlx.modes.object_detection.tracking.models import (
    TrackingDetection,
    TrackingFrameResult,
)


class SortTrackingAlgorithm:
    """Compact class-aware SORT implementation using Kalman motion and IoU."""

    def __init__(
        self,
        *,
        iou_threshold: float = 0.3,
        max_age: int = 30,
        min_hits: int = 3,
        association: str | AssociationStrategy = "iou",
        motion_factory: MotionFactory = BoundingBoxKalmanFilter,
    ) -> None:
        validate_common_settings(
            iou_threshold=iou_threshold,
            max_age=max_age,
            min_hits=min_hits,
        )
        self.iou_threshold = float(iou_threshold)
        self.max_age = int(max_age)
        self.min_hits = int(min_hits)
        self._associate = resolve_association(association)
        self._lifecycle = TrackLifecycle(motion_factory)

    def update(
        self,
        *,
        frame_index: int,
        detections: Sequence[TrackingDetection],
        frame: np.ndarray | None = None,
    ) -> TrackingFrameResult:
        del frame
        if frame_index < 0:
            raise ValueError("Tracking frame index must be zero or greater.")
        self._lifecycle.predict()
        matches, _, unmatched_detection_indices = self._associate(
            self._lifecycle.tracks,
            detections,
            iou_threshold=self.iou_threshold,
        )
        for track_index, detection_index in matches:
            self._lifecycle.tracks[track_index].update(
                detections[detection_index],
                frame_index=frame_index,
                min_hits=self.min_hits,
            )
        for detection_index in unmatched_detection_indices:
            self._lifecycle.create(detections[detection_index], frame_index=frame_index, min_hits=self.min_hits)

        return self._lifecycle.finish(frame_index, max_age=self.max_age)

    def reset(self) -> None:
        self._lifecycle.reset()
