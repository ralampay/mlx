from threading import Event
from types import SimpleNamespace

import pytest

from mlx.cli import build_parser
from mlx.core.commands import CallbackWorkflowReporter
from mlx.core.exceptions import MLXUserError
from mlx.core.streaming import FrameSourceMetadata, NullFrameSink
from mlx.modes.object_detection import runner
from mlx.modes.object_detection.commands import RunObjectDetectionStream


class Frames:
    def __init__(self, count=10, fps=30):
        self.frames = iter(range(count))
        self.fps = fps
        self.releases = 0
        self.finished = Event()

    def metadata(self):
        return FrameSourceMetadata(fps=self.fps)

    def read(self):
        frame = next(self.frames, None)
        if frame is None:
            self.finished.set()
        return frame is not None, frame

    def release(self):
        self.releases += 1


class Clock:
    def __init__(self):
        self.now = 0.0

    def advance(self, seconds):
        self.now += seconds


def run(source, skip, *, predict=None, kind="video", sink=None, events=None):
    clock = Clock()
    seen = []

    def detect(frame):
        seen.append((frame, clock.now))
        if predict:
            predict(clock)

    result = RunObjectDetectionStream(
        detector=SimpleNamespace(predict=detect),
        frame_source=source, frame_sink=sink or NullFrameSink(),
        renderer=lambda frame, result: frame,
        reporter=CallbackWorkflowReporter(events.append) if events is not None else None,
        clock=lambda: clock.now, sleeper=clock.advance,
        frame_skip=skip, source_kind=kind,
    ).execute()
    assert source.releases == 1
    assert result.frames_processed == len(seen)
    return result, seen


def test_video_catches_up_to_source_time_and_counts_trailing_discards():
    events = []
    result, seen = run(Frames(32), "auto", predict=lambda clock: clock.advance(0.2), events=events)
    assert [frame for frame, _ in seen] == [0, 6, 12, 18, 24, 30]
    assert result.frames_skipped == 26
    assert result.average_fps == pytest.approx(5)
    assert events[0].payload["frames_skipped"] == 20
    assert events[-1].payload["frames_skipped"] == 26


def test_fast_detector_waits_for_frame_deadlines():
    result, seen = run(Frames(4), "auto", predict=lambda clock: clock.advance(0.01))
    assert [time for _, time in seen] == pytest.approx([0, 1/30, 2/30, 3/30])
    assert result.frames_skipped == 0


@pytest.mark.parametrize("fps", [None, 0, -1, float("nan"), float("inf")])
def test_unusable_fps_keeps_all_frames(fps):
    result, seen = run(Frames(3, fps), "auto", predict=lambda clock: clock.advance(1))
    assert seen == [(0, 0), (1, 1), (2, 2)]
    assert result.frames_skipped == 0


@pytest.mark.parametrize("kind", ["video", "camera"])
@pytest.mark.parametrize("skip, expected", [(0, list(range(5))), ("2", [0, 3]), (10, [0])])
def test_fixed_skip_uses_grab_when_available(kind, skip, expected):
    source = Frames(5)
    discarded = []

    def grab():
        ok, frame = source.read()
        if ok:
            discarded.append(frame)
        return ok

    source.grab = grab
    result, seen = run(source, skip, kind=kind)
    assert [frame for frame, _ in seen] == expected
    assert result.frames_skipped == len(discarded) == 5 - len(expected)


def test_camera_replaces_pending_frame_while_detector_is_busy():
    source = Frames(6)

    def busy(clock):
        assert source.finished.wait(timeout=2)

    result, seen = run(source, "auto", predict=busy, kind="camera")
    assert [frame for frame, _ in seen] == [0, 5]
    assert result.frames_skipped == 4


def test_camera_worker_failure_reaches_caller_and_closes_ports():
    class Broken(Frames):
        def read(self):
            ok, frame = super().read()
            if not ok:
                raise OSError("disconnected")
            return ok, frame

    source = Broken(1)
    closed = []
    sink = SimpleNamespace(show=lambda frame: True, close=lambda: closed.append(True))
    with pytest.raises(MLXUserError, match="disconnected") as error:
        run(source, "auto", kind="camera", sink=sink)
    assert isinstance(error.value.__cause__, OSError)
    assert source.releases == 1 and closed == [True]


@pytest.mark.parametrize("failure", [False, True])
def test_camera_worker_stops_on_cancel_or_prediction_failure(failure):
    source = Frames(100)
    closed = []
    sink = SimpleNamespace(show=lambda frame: False, close=lambda: closed.append(True))

    def detect(clock):
        if failure:
            raise RuntimeError("prediction failed")

    if failure:
        with pytest.raises(RuntimeError, match="prediction failed"):
            run(source, "auto", kind="camera", predict=detect, sink=sink)
    else:
        result, seen = run(source, "auto", kind="camera", predict=detect, sink=sink)
        assert result.stopped_by_user and len(seen) == 1
    assert source.releases == 1 and closed == [True]


@pytest.mark.parametrize("value", ["-1", "1.5", "sometimes", True, -2, 1.5])
def test_invalid_skip_is_rejected_before_loading_detector(value):
    with pytest.raises(MLXUserError, match="--frame-skip"):
        runner.run_object_detection({"action": "infer-video", "frame_skip": value})


@pytest.mark.parametrize("output, args, expected", [
    ("table", [], "auto"), ("json", [], 0), ("table", ["--frame-skip", "0"], 0),
    ("json", ["--frame-skip", "auto"], "auto"), ("json", ["--frame-skip", "2"], 2),
])
def test_runner_resolves_cli_policy(monkeypatch, output, args, expected):
    config = vars(build_parser().parse_args([
        "--mode", "object_detection", "--action", "infer-video", "--format", output, *args,
    ]))
    monkeypatch.setattr(runner.CreateObjectDetector, "execute", lambda self: None)
    monkeypatch.setattr(runner, "OpenCVFrameSource", lambda **kwargs: Frames())
    monkeypatch.setattr(runner, "OpenCVFrameSink", lambda **kwargs: NullFrameSink())
    monkeypatch.setattr(runner, "RunObjectDetectionStream", lambda **kwargs: SimpleNamespace(
        execute=lambda: (kwargs["frame_skip"], kwargs["source_kind"]),
    ))
    assert runner.run_object_detection(config) == (expected, "video")


@pytest.mark.parametrize("mode, action", [
    ("track", "run"), ("segmentation", "infer-video"), ("object_detection", "train"),
])
def test_skip_requires_detection_stream(mode, action):
    from mlx.cli_routing import validate_mode_options

    with pytest.raises(MLXUserError, match="--frame-skip"):
        validate_mode_options({"mode": mode, "action": action, "frame_skip": "auto"})


def test_empty_auto_stream_and_missing_metadata():
    source = Frames(0)
    result, seen = run(source, "auto")
    assert not seen and result.frames_skipped == 0 and result.average_fps == 0
    source = Frames(3)
    port = SimpleNamespace(read=source.read, release=source.release)
    command = RunObjectDetectionStream(
        detector=SimpleNamespace(predict=lambda frame: None), frame_source=port,
        frame_sink=NullFrameSink(), renderer=lambda frame, result: frame, frame_skip="auto",
    )
    assert command.execute().frames_processed == 3
    assert source.releases == 1
