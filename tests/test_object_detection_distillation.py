import sys
from types import SimpleNamespace

import pytest

from mlx.cli import build_parser
from mlx.cli_config import build_runtime_config
from mlx.core.exceptions import MLXUserError
from mlx.modes.object_detection.distillation import validate_distillation_options
from mlx.modes.object_detection.libreyolo.distillation import PrepareDistillationRun
from mlx.modes.object_detection.libreyolo.training import TrainLibreYOLOObjectDetection
from mlx.modes.object_detection.requests import TrainObjectDetectionRequest


@pytest.fixture
def teacher(tmp_path):
    path = tmp_path / 'teacher.pt'
    path.write_bytes(b'teacher weights')
    return path


def test_cli_request_roundtrip(teacher):
    config = build_runtime_config(build_parser().parse_args([
        '--mode', 'object-detection', '--provider', 'libreyolo', '--action', 'train',
        '--distiller', str(teacher), '--distill-loss', 'cwd', '--distill-weight', '0.5',
    ]))
    request = TrainObjectDetectionRequest.from_config(config)
    assert request.distiller == str(teacher)
    assert request.to_config()['distill_weight'] == 0.5


@pytest.mark.parametrize('change', [
    {'provider': 'ultralytics'}, {'platform': 'aws'}, {'action': 'benchmark'},
    {'mode': 'segmentation'}, {'distill_weight': float('nan')},
    {'distill_temperature': 0}, {'distill_mask_ratio': 1, 'distill_loss': 'mgd'},
    {'distill_loss': 'bad'}, {'distill_mask_ratio': 0.2},
    {'distill_loss': 'mgd', 'distill_temperature': 1},
])
def test_invalid_options(teacher, change):
    with pytest.raises(MLXUserError):
        validate_distillation_options({'provider': 'libreyolo', 'distiller': str(teacher), **change})


def test_missing_teacher():
    with pytest.raises(MLXUserError, match='require --distiller'):
        validate_distillation_options({'provider': 'libreyolo', 'distill_loss': 'cwd'})


def test_resume_identity_and_disabled_distillation(teacher, tmp_path):
    run = tmp_path / 'run'
    config = {'distiller': str(teacher)}
    result = PrepareDistillationRun(config, run, None).execute()
    assert result['distill_loss_type'] == 'cwd'
    checkpoint = run / 'weights' / 'last.pt'
    assert PrepareDistillationRun(config, run, checkpoint).execute() == result
    with pytest.raises(MLXUserError, match='used distillation'):
        PrepareDistillationRun({}, run, checkpoint).execute()
    with pytest.raises(MLXUserError, match='differ'):
        PrepareDistillationRun({**config, 'distill_weight': 2}, run, checkpoint).execute()
    teacher.write_bytes(b'changed weights')
    with pytest.raises(MLXUserError, match='differ'):
        PrepareDistillationRun(config, run, checkpoint).execute()
    (run / 'distillation.json').unlink()
    with pytest.raises(MLXUserError, match='missing'):
        PrepareDistillationRun(config, run, checkpoint).execute()


@pytest.mark.parametrize('loss', ['cwd', 'mgd'])
@pytest.mark.parametrize('warm_start', [False, True])
def test_training_forwarding(monkeypatch, teacher, tmp_path, loss, warm_start):
    calls = []
    class Model:
        def train(self, **kwargs):
            calls.append(kwargs)
            return {}
    monkeypatch.setitem(sys.modules, 'libreyolo', SimpleNamespace(LibreYOLO=lambda *a, **k: Model()))
    monkeypatch.setattr('mlx.modes.object_detection.libreyolo.training.build_scratch_model', lambda *a, **k: Model())
    data = tmp_path / 'dataset'
    data.mkdir()
    (data / 'data.yaml').write_text('names: [person]\n')
    config = {'provider': 'libreyolo', 'model': 'yolox-l',
              'dataset_path': str(data), 'output_path': str(tmp_path / 'runs'),
              'distiller': str(teacher), 'distill_loss': loss, 'pretrained': False}
    if warm_start:
        config['model_path'] = str(teacher)
    TrainLibreYOLOObjectDetection(config).execute()
    assert calls[0]['distill_model'] == str(teacher)
    assert calls[0]['distill_loss_type'] == loss
    assert calls[0]['dis'] == (1 if loss == 'cwd' else 2e-5)
    assert calls[0]['resume'] is False
    assert ('pretrained' in calls[0]) is not warm_start


def test_cli_default_action_and_user_error(monkeypatch, teacher):
    from mlx.cli import main
    seen = []
    monkeypatch.setattr('mlx.cli._resolve_mode_runner', lambda _: lambda config: seen.append(config))
    assert main(['--mode', 'object_detection', '--provider', 'libreyolo', '--distiller', str(teacher)]) == 0
    assert seen[0]['action'] == 'train'
    assert main(['--mode', 'object_detection', '--provider', 'libreyolo', '--distiller', '/missing/teacher.pt', '--no-verbose']) == 1


def test_aws_yaml_rejects_distillation(tmp_path, teacher):
    from mlx.modes.object_detection.aws.config import load_aws_training_config
    config = tmp_path / 'aws.yaml'
    config.write_text(f'training:\n  provider: libreyolo\n  distiller: {teacher}\n')
    with pytest.raises(MLXUserError, match='only local'):
        load_aws_training_config(str(config), {})
