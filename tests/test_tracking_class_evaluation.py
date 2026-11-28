"""Class evaluation contracts use synthetic annotations and injected video resources."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from mlx.cli import build_parser
from mlx.core.exceptions import MLXUserError
from mlx.modes.object_detection.models import Detection, DetectionResult
from mlx.modes.object_detection.tracking.algorithms.bytetrack import ByteTrackAlgorithm
from mlx.modes.object_detection.tracking.benchmark import BenchmarkTrackingDataset
from mlx.modes.object_detection.tracking.class_aware import ClassAwareTrackingRecord
from mlx.modes.object_detection.tracking.data import load_tracking_sequence
from mlx.modes.object_detection.tracking.evaluate import EvaluateTracking
from mlx.modes.object_detection.tracking.ground_truth import (
    GROUND_TRUTH_SCHEMA_VERSION, prepare_tracking_ground_truth, read_class_map, read_tracking_ground_truth,
)
from mlx.modes.object_detection.tracking.models import BoundingBox
from mlx.modes.object_detection.tracking.requests import TrackingRequest, TrackingBenchmarkRequest
from mlx.modes.object_detection.tracking.runner import run_tracking
from mlx.modes.object_detection.tracking.session import RunTrackingVideo


def annotation(frame=1, identity=1, category=0):
    return dict(schema_version=GROUND_TRUTH_SCHEMA_VERSION, frame_id=frame, track_id=identity,
                class_id=category, label=f"class {category}",
                bounding_box=dict(x1=1, y1=2, x2=11, y2=22))


def write_annotations(path, rows):
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    return path


def write_predictions(path, rows):
    records = [ClassAwareTrackingRecord(r['frame_id'], r['track_id'], r['class_id'], r.get('label'),
                                       BoundingBox(**r['bounding_box']), .9) for r in rows]
    path.write_text(''.join(r.to_json_line() + '\n' for r in records))
    return path


def evaluate(tmp_path, gt, pred, frames=3, **kwargs):
    return EvaluateTracking(
        ground_truth_path=write_annotations(tmp_path / 'gt.jsonl', gt),
        predictions_path=write_predictions(tmp_path / 'tracks.jsonl', pred),
        output_path=tmp_path / 'metrics.json', frame_count=frames,
        ground_truth_format='mlx-jsonl', evaluation_mode='class-aware', **kwargs,
    ).execute()


def test_perfect_multiclass_and_trailing_empty_frames(tmp_path):
    gt = [annotation(1, 1, 0), annotation(1, 2, 1)]
    pred = [annotation(1, 10, 0), annotation(1, 20, 1)]
    result = evaluate(tmp_path, gt, pred)
    assert result.pooled.frames == 3  # not class count times duration
    assert result.pooled.idf1 == result.pooled.mota == 1
    assert result.pooled.matches == 2
    assert [r.class_id for r in result.per_class] == [0, 1]
    assert all(r.metrics.frames == 3 for r in result.per_class)
    assert json.loads((tmp_path / 'metrics.json').read_text()) == result.to_dict()


def test_wrong_class_is_false_positive_and_miss(tmp_path):
    result = evaluate(tmp_path, [annotation(category=0)], [annotation(category=1)])
    assert result.pooled.matches == 0
    assert result.pooled.false_positives == result.pooled.misses == 1
    rows = {r.class_id: r.metrics for r in result.per_class}
    assert rows[0].misses == rows[1].false_positives == 1
    assert rows[1].to_dict()['mota'] is None
    # The legacy mode intentionally accepts the same geometric match.
    legacy = EvaluateTracking(predictions_path=tmp_path / 'tracks.jsonl', ground_truth_path=tmp_path / 'gt.jsonl',
                              output_path=tmp_path / 'agnostic.json', ground_truth_format='mlx-jsonl', frame_count=3).execute()
    assert legacy.matches == 1


def test_pooled_metrics_are_not_macro_averages(tmp_path):
    gt = [annotation(i, 1, 0) for i in range(1, 10)] + [annotation(1, 2, 1)]
    result = evaluate(tmp_path, gt, gt[:-1], frames=9)
    assert result.pooled.mota == pytest.approx(.9)
    assert result.pooled.recall == pytest.approx(.9)
    assert [r.metrics.mota for r in result.per_class] == [1., 0.]
    assert result.pooled.idf1 == pytest.approx(18 / 19)


@pytest.mark.parametrize('gt,pred,fp,misses', [([], [], 0, 0), ([], [annotation()], 1, 0), ([annotation()], [], 0, 1)])
def test_empty_inputs_have_finite_json_and_known_duration(tmp_path, gt, pred, fp, misses):
    result = evaluate(tmp_path, gt, pred, frames=4)
    assert result.pooled.frames == 4
    assert result.pooled.false_positives == fp and result.pooled.misses == misses
    assert 'NaN' not in (tmp_path / 'metrics.json').read_text()


def test_identity_switches_and_predicted_class_changes(tmp_path):
    gt = [annotation(i) for i in range(1, 4)]
    result = evaluate(tmp_path, gt, [annotation(1, 10), annotation(2, 20), annotation(3, 20, 1)])
    assert result.pooled.id_switches == 1
    assert result.pooled.false_positives == result.pooled.misses == 1


def test_class_map_and_labels_do_not_determine_matches(tmp_path):
    mapping = tmp_path / 'map.json'
    mapping.write_text('{"4":2}')
    gt, pred = [annotation(category=4)], [annotation(category=2)]
    pred[0]['label'] = 'a different display name'
    result = evaluate(tmp_path, gt, pred, class_map_path=mapping)
    assert result.pooled.matches == 1
    assert result.to_dict()['class_map'] == {'4': 2}


@pytest.mark.parametrize('content', ['[]', '{"1":true}', '{"-1":2}', '{"01":2}', '{"1":2,"2":2}', '{"1":2,"1":3}'])
def test_invalid_class_maps(tmp_path, content):
    path = tmp_path / 'map.json'
    path.write_text(content)
    with pytest.raises(MLXUserError, match='class map'):
        read_class_map(path)


def test_missing_mapping_and_mapping_in_agnostic_mode(tmp_path):
    path = write_annotations(tmp_path / 'gt.jsonl', [annotation(category=3)])
    mapping = tmp_path / 'map.json'
    mapping.write_text('{"1":2}')
    with pytest.raises(MLXUserError, match='missing.*3'):
        prepare_tracking_ground_truth(path, format='mlx-jsonl', mode='class-aware', class_map_path=mapping)
    with pytest.raises(MLXUserError, match='requires class-aware'):
        prepare_tracking_ground_truth(path, format='mlx-jsonl', class_map_path=mapping)


@pytest.mark.parametrize('change', [dict(schema_version='invalid'), dict(frame_id=0), dict(track_id=True),
    dict(class_id=-1), dict(label=12), dict(confidence=.5),
    dict(bounding_box=dict(x1=1, y1=2, x2=1, y2=3)),
    dict(bounding_box=dict(x1=True, y1=2, x2=10, y2=3)),
    dict(bounding_box=dict(x1=1, y1=2, x2=float('inf'), y2=3))])
def test_bad_annotations_report_line(tmp_path, change):
    row = {**annotation(), **change}
    path = write_annotations(tmp_path / 'gt.jsonl', [row])
    with pytest.raises(MLXUserError, match='line 1'):
        read_tracking_ground_truth(path, 'mlx-jsonl')


@pytest.mark.parametrize('rows,match', [([annotation(), annotation()], 'Duplicate'),
    ([annotation(), annotation(2, 1, 2)], 'changes class')])
def test_annotation_identity_validation(tmp_path, rows, match):
    with pytest.raises(MLXUserError, match=match):
        read_tracking_ground_truth(write_annotations(tmp_path / 'gt.jsonl', rows), 'mlx-jsonl')


def test_frame_validation_and_overwrite(tmp_path):
    with pytest.raises(MLXUserError, match='frame 4'):
        evaluate(tmp_path, [annotation(4)], [], frames=3)
    with pytest.raises(MLXUserError, match='Predictions.*frame 4'):
        evaluate(tmp_path, [], [annotation(4)], frames=3)
    with pytest.raises(MLXUserError, match='positive integer'):
        evaluate(tmp_path, [], [], frames=0)
    evaluate(tmp_path, [], [])
    with pytest.raises(MLXUserError, match='already exist'):
        evaluate(tmp_path, [], [])
    evaluate(tmp_path, [], [], overwrite=True)


class Detector:
    def __init__(self):
        self.calls = 0

    def predict(self, frame):
        self.calls += 1
        return DetectionResult((Detection((1, 2, 11, 22), .9, 2, 'person'),), {2: 'person'})


class Source:
    def __init__(self, count=2):
        self.remaining = count
        self.released = False

    def read(self):
        self.remaining -= 1
        return (True, np.zeros((30, 40, 3), dtype=np.uint8)) if self.remaining >= 0 else (False, None)

    def release(self):
        self.released = True


class Sink:
    def __init__(self, stop=False):
        self.shown = 0
        self.closed = False
        self.stop = stop

    def show(self, frame):
        self.shown += 1
        return not self.stop

    def close(self):
        self.closed = True


def run_video(tmp_path, stop=False, overwrite=False):
    gt = write_annotations(tmp_path / 'gt.jsonl', [annotation(i, category=4) for i in (1, 2)])
    mapping = tmp_path / 'map.json'
    mapping.write_text('{"4":2}')
    request = TrackingRequest(output_path=str(tmp_path / 'out'), ground_truth=str(gt),
                              evaluation_mode='class-aware', ground_truth_format='mlx-jsonl',
                              class_map=str(mapping), overwrite=overwrite)
    source, sink = Source(), Sink(stop)
    result = RunTrackingVideo(request, detector=Detector(), algorithm=ByteTrackAlgorithm(min_hits=1),
                              frame_source=source, frame_sink=sink, renderer=lambda frame, result: frame).execute()
    assert source.released and sink.closed
    assert sink.shown == result.frames_processed
    return result


def test_live_evaluation_offline_parity_and_replay(tmp_path):
    live = run_video(tmp_path)
    args = build_parser().parse_args(['--mode', 'track', '--action', 'evaluate',
        '--tracking-jsonl', str(live.class_aware_output_path), '--ground-truth', str(tmp_path / 'gt.jsonl'),
        '--ground-truth-format', 'mlx-jsonl', '--evaluation-mode', 'class-aware',
        '--class-map', str(tmp_path / 'map.json'), '--frame-count', '2', '--output', str(tmp_path / 'offline')])
    result = run_tracking({**vars(args), 'output_format': 'json'})
    assert result == live.benchmark.to_dict()
    replay = json.loads(live.replay_data_path.read_text())
    assert replay['ground_truth']['records'][0]['class_id'] == 2
    assert replay['ground_truth']['records'][0]['label'] == 'class 4'
    assert replay['metrics'] == result
    assert 'per-class' in live.replay_html_path.read_text()


def test_cancellation_preserves_partial_replay_without_metrics(tmp_path):
    result = run_video(tmp_path, stop=True)
    assert result.stopped_by_user and result.benchmark is None
    assert not (tmp_path / 'out/metrics.json').exists()
    replay = json.loads(result.replay_data_path.read_text())
    assert len(replay['ground_truth']['records']) == 1
    assert replay['ground_truth']['records'][0]['class_id'] == 2


def test_invalid_ground_truth_fails_before_inference(tmp_path):
    detector = Detector()
    gt = write_annotations(tmp_path / 'gt.jsonl', [{**annotation(), 'class_id': -1}])
    with pytest.raises(MLXUserError, match='class_id'):
        RunTrackingVideo(TrackingRequest(output_path=str(tmp_path / 'out'), ground_truth=str(gt),
            evaluation_mode='class-aware', ground_truth_format='mlx-jsonl'), detector=detector,
            frame_source=Source()).execute()
    assert detector.calls == 0


def manifest(root, name='one', format='mlx-jsonl', mapping=None):
    sequence = root / name
    sequence.mkdir(parents=True)
    (sequence / 'video.bin').write_bytes(b'synthetic source supplied by test')
    if format == 'mlx-jsonl':
        write_annotations(sequence / 'gt.jsonl', [annotation(1, category=4), annotation(2, category=4)])
    else:
        (sequence / 'gt.txt').write_text('1,1,1,2,10,20,1,-1,-1,-1\n')
    data = dict(version=1, dataset='synthetic', split='val', name=name, kind='video', media='video.bin',
                ground_truth='gt.jsonl' if format == 'mlx-jsonl' else 'gt.txt', fps=5, width=40, height=30,
                frame_indices=[0, 1], ground_truth_format=format)
    if mapping is not None:
        (sequence / 'map.json').write_text(json.dumps(mapping))
        data['class_map'] = 'map.json'
    (sequence / 'sequence.json').write_text(json.dumps(data))
    return sequence


def test_dataset_maps_and_summaries(tmp_path):
    root = tmp_path / 'dataset'
    manifest(root, mapping={'4': 2})
    manifest(root, 'two', mapping={'4': 2})
    request = TrackingBenchmarkRequest(str(root), TrackingRequest(output_path=str(tmp_path / 'out'),
        evaluation_mode='class-aware'), real_time_results=False)
    result = BenchmarkTrackingDataset(request, detector=Detector(), source_factory=lambda seq: Source()).execute()
    assert result.complete and len(result.sequences) == 2
    assert all(row['evaluation_mode'] == 'class-aware' for row in result.sequences)
    assert (tmp_path / 'out/per_class.csv').read_text().count('synthetic/val/') == 2
    # A CLI map overrides both sequence maps, even if this deliberately makes all matches wrong.
    override = tmp_path / 'override.json'
    override.write_text('{"4":3}')
    request = replace(request, tracking=replace(request.tracking, class_map=str(override), overwrite=True))
    result = BenchmarkTrackingDataset(request, detector=Detector(), source_factory=lambda seq: Source()).execute()
    assert all(row['matches'] == 0 for row in result.sequences)


def test_dataset_format_conflicts_and_mixed_formats(tmp_path):
    root = tmp_path / 'dataset'
    manifest(root)
    manifest(root, 'legacy', format='mot')
    detector = Detector()
    request = TrackingBenchmarkRequest(str(root), TrackingRequest(output_path=str(tmp_path / 'out'),
        evaluation_mode='class-aware'), real_time_results=False)
    with pytest.raises(MLXUserError, match='requires.*mlx-jsonl'):
        BenchmarkTrackingDataset(request, detector=detector).execute()
    assert detector.calls == 0
    request = replace(request, tracking=replace(request.tracking, evaluation_mode='class-agnostic', ground_truth_format='mot'))
    with pytest.raises(MLXUserError, match='conflicts'):
        BenchmarkTrackingDataset(request, detector=detector).execute()
    request = replace(request, tracking=replace(request.tracking, ground_truth_format=None))
    assert BenchmarkTrackingDataset(request, detector=detector, source_factory=lambda seq: Source()).execute().complete


def test_manifest_defaults_and_safe_mapping_paths(tmp_path):
    seq = manifest(tmp_path, format='mot')
    path = seq / 'sequence.json'
    data = json.loads(path.read_text())
    del data['ground_truth_format']
    path.write_text(json.dumps(data))
    assert load_tracking_sequence(path).ground_truth_format == 'mot'
    data['class_map'] = '../outside.json'
    path.write_text(json.dumps(data))
    with pytest.raises(MLXUserError, match='inside'):
        load_tracking_sequence(path)


def test_cancelled_overwrite_removes_stale_metrics(tmp_path):
    result = run_video(tmp_path)
    assert result.metrics_path.is_file()
    result = run_video(tmp_path, stop=True, overwrite=True)
    assert result.stopped_by_user
    assert not (tmp_path / 'out/metrics.json').exists()


def test_output_cannot_replace_annotations(tmp_path):
    out = tmp_path / 'out'
    out.mkdir()
    gt = write_annotations(out / 'metrics.json', [annotation()])
    original = gt.read_text()
    request = TrackingRequest(output_path=str(out), ground_truth=str(gt), overwrite=True,
                              evaluation_mode='class-aware', ground_truth_format='mlx-jsonl')
    with pytest.raises(MLXUserError, match='must not replace'):
        RunTrackingVideo(request, frame_source=Source()).execute()
    assert gt.read_text() == original
    with pytest.raises(MLXUserError, match='must not replace'):
        EvaluateTracking(predictions_path=tmp_path / 'tracks.jsonl', ground_truth_path=gt,
                         output_path=gt, frame_count=2, overwrite=True).execute()
    assert gt.read_text() == original


def test_iou_threshold_and_writer_failure_are_explicit(tmp_path):
    gt, pred = [annotation()], [annotation()]
    pred[0]['bounding_box'] = dict(x1=6, y1=2, x2=16, y2=22)  # IoU 1/3
    result = evaluate(tmp_path, gt, pred, iou_threshold=.5)
    assert result.pooled.matches == 0
    result = evaluate(tmp_path, gt, pred, iou_threshold=.3, overwrite=True)
    assert result.pooled.matches == 1

    def failing_writer(path, data):
        raise OSError('synthetic disk error')

    with pytest.raises(MLXUserError, match='synthetic disk error'):
        evaluate(tmp_path, gt, pred, result_writer=failing_writer, overwrite=True)


def test_offline_cli_subprocess(tmp_path):
    import subprocess
    import sys

    gt = write_annotations(tmp_path / 'gt.jsonl', [annotation()])
    predictions = write_predictions(tmp_path / 'tracks.jsonl', [annotation()])
    completed = subprocess.run([
        sys.executable, '-m', 'mlx', '--mode', 'track', '--action', 'evaluate',
        '--tracking-jsonl', str(predictions), '--ground-truth', str(gt),
        '--ground-truth-format', 'mlx-jsonl', '--evaluation-mode', 'class-aware',
        '--frame-count', '2', '--output', str(tmp_path / 'offline'), '--format', 'json',
    ], text=True, capture_output=True, timeout=30)
    assert completed.returncode == 0, completed.stderr + completed.stdout
    assert json.loads((tmp_path / 'offline/metrics.json').read_text())['pooled']['matches'] == 1
    assert json.loads(completed.stdout) == json.loads((tmp_path / 'offline/metrics.json').read_text())
