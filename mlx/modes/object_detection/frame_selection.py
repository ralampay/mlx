"""Frame selection for object-detection streams."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from math import isfinite
from threading import Condition, Thread

from mlx.core.exceptions import MLXUserError
from mlx.core.streaming import FrameSource, MetadataFrameSource


def resolve_frame_skip(value: str | int | None, *, headless: bool) -> int | str:
    if value is None:
        return 0 if headless else "auto"
    if value == "auto":
        return value
    if isinstance(value, str) and value.isdecimal():
        try:
            return int(value)
        except ValueError as exc:
            raise MLXUserError("--frame-skip is too large.") from exc
    if type(value) is int and value >= 0:
        return value
    raise MLXUserError("--frame-skip must be 'auto' or a nonnegative integer (0 disables skipping).")


class SampledFrames:
    """Read the first frame, then sample at a fixed interval or follow the file timeline."""

    def __init__(self, source: FrameSource, *, skip: int | str,
                 clock: Callable[[], float], sleep: Callable[[float], None]):
        self.source = source
        self.skip = skip
        self.clock = clock
        self.sleep = sleep
        self.frames_skipped = 0
        self._index = 0
        self._fps = None
        self._start = 0.0

    def read(self):
        if self._index == 0:
            if self.skip == "auto" and isinstance(self.source, MetadataFrameSource):
                fps = self.source.metadata().fps
                if fps and isfinite(fps) and fps > 0:
                    self._fps = fps
                    self._start = self.clock()
        else:
            grab = getattr(self.source, "grab", None)
            for _ in range(self._discard_count()):
                ok = grab() if grab else self.source.read()[0]
                if not ok:
                    return False, None
                self.frames_skipped += 1
                self._index += 1

        ok, frame = self.source.read()
        if ok:
            if self._fps:
                remaining = self._start + self._index / self._fps - self.clock()
                if remaining > 0:
                    self.sleep(remaining)
            self._index += 1
        return ok, frame

    def _discard_count(self) -> int:
        if isinstance(self.skip, int):
            return self.skip
        if not self._fps:
            return 0
        due = int((self.clock() - self._start) * self._fps)
        return max(0, due - self._index)

    def release(self):
        self.source.release()


class LatestCameraFrames:
    """Keep one pending frame while the consumer runs inference."""

    def __init__(self, source: FrameSource):
        self.source = source
        self.frames_skipped = 0
        self._ready = Condition()
        self._pending = None
        self._done = False
        self._failure: Exception | None = None
        self._worker: Thread | None = None

    def read(self):
        if self._worker is None:
            ok, first = self.source.read()
            if ok:
                worker = Thread(target=self._capture, name="mlx-camera", daemon=True)
                worker.start()
                self._worker = worker
            return ok, first

        with self._ready:
            self._ready.wait_for(lambda: self._pending is not None or self._done)
            self._check_failure()
            frame, self._pending = self._pending, None
            return frame is not None, frame

    def _capture(self) -> None:
        try:
            # Only the reader may release the capture, never concurrently with read().
            with ExitStack() as cleanup:
                cleanup.callback(self.source.release)
                while True:
                    ok, frame = self.source.read()
                    with self._ready:
                        if self._done or not ok:
                            break
                        if self._pending is not None:
                            self.frames_skipped += 1
                        self._pending = frame
                        self._ready.notify()
        except Exception as exc:
            # Deliver errors on the caller thread, including during shutdown.
            with self._ready:
                self._failure = exc
        finally:
            with self._ready:
                self._done = True
                self._ready.notify_all()

    def _check_failure(self) -> None:
        if self._failure is not None:
            failure, self._failure = self._failure, None
            raise MLXUserError(f"Camera capture failed: {failure}") from failure

    def release(self) -> None:
        if self._worker is None:
            self.source.release()
            return
        with self._ready:
            self._done = True
        self._worker.join(timeout=2)
        if self._worker.is_alive():
            raise MLXUserError("Camera read did not stop within two seconds. Check the camera connection.")
        self._check_failure()
