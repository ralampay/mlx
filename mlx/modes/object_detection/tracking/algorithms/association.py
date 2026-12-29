"""Matching policies shared by the built-in online trackers."""
from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from typing import TYPE_CHECKING, Protocol

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..models import BoundingBox, TrackingDetection

if TYPE_CHECKING:
    from .motion import MotionTrack


class AssociationStrategy(Protocol):
    def __call__(
        self, tracks: Sequence[MotionTrack], detections: Sequence[TrackingDetection],
        *, iou_threshold: float,
    ) -> tuple[tuple[tuple[int, int], ...], tuple[int, ...], tuple[int, ...]]: ...


def resolve_association(strategy: str | AssociationStrategy) -> AssociationStrategy:
    if callable(strategy):
        return strategy
    if strategy == "iou":
        return associate_detections
    if strategy == "threshold-aware":
        return partial(associate_detections, threshold_aware=True)
    raise ValueError("association must be 'iou', 'threshold-aware', or a callable.")


def associate_detections(
    tracks: Sequence[MotionTrack],
    detections: Sequence[TrackingDetection],
    *,
    iou_threshold: float,
    threshold_aware: bool = False,
) -> tuple[tuple[tuple[int, int], ...], tuple[int, ...], tuple[int, ...]]:
    """Associate tracks and detections by class-aware IoU."""

    if not tracks or not detections:
        return (), tuple(range(len(tracks))), tuple(range(len(detections)))

    scores = np.zeros((len(tracks), len(detections)), dtype=np.float64)
    for track_index, track in enumerate(tracks):
        for detection_index, detection in enumerate(detections):
            if track.class_id == detection.class_id:
                scores[track_index, detection_index] = box_iou(
                    track.bounding_box,
                    detection.bounding_box,
                )

    if threshold_aware:
        # A valid pair outweighs the entire assignment's possible IoU gain.
        bonus = min(scores.shape) + 1
        weights = np.where(scores >= iou_threshold, scores + bonus, 0.0)
        row_indices, column_indices = linear_sum_assignment(weights, maximize=True)
    else:
        row_indices, column_indices = linear_sum_assignment(1.0 - scores)
    matches = []
    matched_tracks: set[int] = set()
    matched_detections: set[int] = set()
    for track_index, detection_index in zip(row_indices, column_indices):
        if tracks[track_index].class_id != detections[detection_index].class_id:
            continue
        if scores[track_index, detection_index] < iou_threshold:
            continue
        matches.append((int(track_index), int(detection_index)))
        matched_tracks.add(int(track_index))
        matched_detections.add(int(detection_index))

    return (
        tuple(matches),
        tuple(index for index in range(len(tracks)) if index not in matched_tracks),
        tuple(
            index for index in range(len(detections)) if index not in matched_detections
        ),
    )


def box_iou(first: BoundingBox, second: BoundingBox) -> float:
    intersection_x1 = max(first.x1, second.x1)
    intersection_y1 = max(first.y1, second.y1)
    intersection_x2 = min(first.x2, second.x2)
    intersection_y2 = min(first.y2, second.y2)
    intersection_width = max(0.0, intersection_x2 - intersection_x1)
    intersection_height = max(0.0, intersection_y2 - intersection_y1)
    intersection = intersection_width * intersection_height
    union = first.area + second.area - intersection
    return intersection / union if union > 0.0 else 0.0
