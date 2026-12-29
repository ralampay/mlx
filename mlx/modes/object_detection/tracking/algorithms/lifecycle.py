"""Per-session identity allocation and motion track lifecycle."""
from __future__ import annotations

from ..models import TrackingDetection, TrackingFrameResult
from .motion import MotionFactory, MotionTrack


class TrackLifecycle:
    def __init__(self, motion_factory: MotionFactory):
        if not callable(motion_factory):
            raise ValueError("motion_factory must be callable.")
        self.motion_factory = motion_factory
        self.tracks: list[MotionTrack] = []
        self._next_id = 1

    def reset(self) -> None:
        self.tracks.clear()
        self._next_id = 1

    def predict(self) -> None:
        for track in self.tracks:
            track.predict()

    def create(self, detection: TrackingDetection, *, frame_index: int, min_hits: int) -> None:
        self.tracks.append(MotionTrack.create(
            track_id=self._next_id, detection=detection, frame_index=frame_index,
            min_hits=min_hits, motion_factory=self.motion_factory,
        ))
        self._next_id += 1

    def finish(self, frame_index: int, *, max_age: int) -> TrackingFrameResult:
        self.tracks = [track for track in self.tracks if track.missing_frames <= max_age]
        return TrackingFrameResult(frame_index, tuple(track.snapshot() for track in self.tracks))
