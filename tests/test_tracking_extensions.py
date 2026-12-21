
import pytest

from mlx.core.exceptions import MLXUserError
from mlx.modes.object_detection.tracking import (
    BoundingBox, CreateTrackingAlgorithm, RunTrackByDetectionCommand,
    RunTrackingVideo, TrackingDetection, TrackingFrameResult, TrackingRequest,
    TrackingResultWriter,
)
from mlx.modes.object_detection.tracking.algorithms import ByteTrackAlgorithm, SortTrackingAlgorithm
from mlx.modes.object_detection.tracking.algorithms.association import associate_detections


def detection(x=0):
    return TrackingDetection(BoundingBox(x, 0, x + 10, 10), .95, 0)


@pytest.mark.parametrize("tracker", [
    "sort", "bytetrack",
    "mlx.modes.object_detection.tracking.algorithms.placeholder:DetectionAsTrackAlgorithm",
])
def test_algorithm_contract(tracker):
    algorithm = CreateTrackingAlgorithm(tracker=tracker).execute()
    command = RunTrackByDetectionCommand(algorithm=algorithm)
    first = command.execute(detections=[detection()])
    assert first.frame_index == first.tracks[0].track_id == 1
    assert command.execute(detections=[]).frame_index == 2
    command.reset()
    assert command.execute(detections=[detection()]) == first


@pytest.mark.parametrize("result", [None, TrackingFrameResult(2, ())])
def test_plugin_output_checked_before_serialization(result):
    class Invalid:
        def update(self, **kwargs):
            return result

    with pytest.raises(MLXUserError, match="Invalid"):
        RunTrackByDetectionCommand(algorithm=Invalid()).execute(detections=[])


@pytest.mark.parametrize("name", ["metrics.json", "tracks.jsonl", "replay.json"])
def test_overwrite_protects_tracker_configuration(tmp_path, name):
    config = tmp_path / name
    config.write_text("{}")
    video = tmp_path / "video"
    video.touch()
    request = TrackingRequest(file_path=str(video), tracker_config=str(config),
                              output_path=str(tmp_path), overwrite=True)
    with pytest.raises(MLXUserError, match="input files"):
        RunTrackingVideo(request).execute()
    assert config.read_text() == "{}"


@pytest.mark.parametrize("overwrite", [True, False])
def test_pair_rollback(tmp_path, monkeypatch, overwrite):
    if overwrite:
        for name in ("tracks.txt", "tracks.jsonl"):
            (tmp_path / name).write_text("previous")
    writer = TrackingResultWriter(output_dir=tmp_path, overwrite=overwrite)
    writer.start()

    def fail():
        raise MLXUserError("publish failed")

    monkeypatch.setattr(writer.mot_writer, "finalize", fail)
    with pytest.raises(MLXUserError, match="publish failed"):
        writer.finalize()
    writer.abort()
    assert {f.name: f.read_text() for f in tmp_path.iterdir()} == (
        {"tracks.txt": "previous", "tracks.jsonl": "previous"} if overwrite else {}
    )


@pytest.mark.parametrize("tracker", [SortTrackingAlgorithm, ByteTrackAlgorithm])
@pytest.mark.parametrize("policy,count", [("iou", 3), ("threshold-aware", 2)])
def test_matching_policy(tracker, policy, count):
    algorithm = tracker(association=policy)
    algorithm.update(frame_index=1, detections=[detection(5), detection(10)])
    result = algorithm.update(frame_index=2, detections=[detection(5), detection(0)])
    assert len(result.tracks) == count


@pytest.mark.parametrize("tracker", [SortTrackingAlgorithm, ByteTrackAlgorithm])
def test_replace_motion_and_association(tracker):
    calls = []

    class Stationary:
        def __init__(self, box):
            self.box = box

        def predict(self):
            calls.append("predict")
            return self.box

        def update(self, box):
            calls.append("update")
            return box

    def match(*args, **kwargs):
        calls.append("match")
        return associate_detections(*args, **kwargs)

    algorithm = tracker(association=match, motion_factory=Stationary)
    for frame in (1, 2):
        algorithm.update(frame_index=frame, detections=[detection()])
    assert "match" in calls
    assert calls.count("predict") == calls.count("update") == 1


def test_reject_incompatible_tracker_signature(monkeypatch):
    import sys
    from types import SimpleNamespace

    class BadSignature:
        def update(self, observations):
            return observations

        def reset(self):
            pass

    monkeypatch.setitem(sys.modules, "fake_algorithm", SimpleNamespace(Bad=BadSignature))
    with pytest.raises(MLXUserError, match="must accept update"):
        CreateTrackingAlgorithm(tracker="fake_algorithm:Bad").execute()


def test_reject_nonpositive_track_id():
    from dataclasses import replace

    class InvalidIdentity:
        def update(self, **kwargs):
            frame = ByteTrackAlgorithm().update(**kwargs)
            return replace(frame, tracks=(replace(frame.tracks[0], track_id=0),))

    with pytest.raises(MLXUserError, match="positive integer"):
        RunTrackByDetectionCommand(algorithm=InvalidIdentity()).execute(detections=[detection()])


def test_replay_pair_rollback(tmp_path, monkeypatch):
    from pathlib import Path
    from mlx.modes.object_detection.tracking import ExportTrackingReplay

    predictions = tmp_path / "tracks.txt"
    predictions.write_text("1,1,5,5,10,10,1,-1,-1,-1\n")
    data, html = tmp_path / "replay.json", tmp_path / "replay.html"
    data.write_text("old data")
    html.write_text("old html")
    replace = Path.replace

    def fail_html(self, destination):
        if destination == html:
            raise OSError("publication failed")
        return replace(self, destination)

    monkeypatch.setattr(Path, "replace", fail_html)
    with pytest.raises(MLXUserError, match="publication failed"):
        ExportTrackingReplay(predictions_path=predictions, output_dir=tmp_path, overwrite=True).execute()
    assert data.read_text() == "old data"
    assert html.read_text() == "old html"
    assert not list(tmp_path.glob("*.tmp"))
