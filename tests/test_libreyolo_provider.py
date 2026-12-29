from __future__ import annotations

import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from torch import nn

from mlx.core.exceptions import MLXUserError
from mlx.core.model_listing import ModelParameterSummary
from mlx.modes.object_detection.commands import CreateObjectDetector
from mlx.modes.object_detection.libreyolo.adapters import result_to_detection_result
from mlx.modes.object_detection.libreyolo.conversion import (
    ConvertLibreYOLOObjectDetectionModel,
)
from mlx.modes.object_detection.libreyolo.list_models import ListLibreYOLOModels
from mlx.modes.object_detection.libreyolo.training import TrainLibreYOLOObjectDetection
from mlx.modes.object_detection.providers import PROVIDER_REGISTRY
from mlx.modes.object_detection.requests import ObjectDetectionRequest


def _install_fake_libreyolo(monkeypatch, *, LibreYOLO, LibreYOLOX=None) -> None:
    module = SimpleNamespace(LibreYOLO=LibreYOLO)
    if LibreYOLOX is not None:
        module.LibreYOLOX = LibreYOLOX
    monkeypatch.setitem(sys.modules, "libreyolo", module)


def test_libreyolo_provider_is_registered_lazily() -> None:
    assert PROVIDER_REGISTRY["libreyolo"] == (
        "mlx.modes.object_detection.libreyolo.provider:get_provider"
    )


def test_dependency_metadata_uses_current_ralampay_fork() -> None:
    root = Path(__file__).resolve().parents[1]
    metadata = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    project = metadata["project"]
    extras = project["optional-dependencies"]
    fork_reference = (
        "libreyolo[onnx] @ git+https://github.com/ralampay/libreyolo.git@release"
    )

    assert project["requires-python"] == ">=3.10"
    assert fork_reference in extras["object-detection-libreyolo"]
    assert fork_reference in extras["object-detection"]
    assert all("libreyolo" not in dependency.lower() for dependency in project["dependencies"])

    all_metadata = (root / "pyproject.toml").read_text(encoding="utf-8")
    requirements = (root / "requirements.txt").read_text(encoding="utf-8")
    assert "github.com/LibreYOLO/libreyolo" not in all_metadata
    assert fork_reference in requirements
    for relative in ("mlx/modes/object_detection/aws/Dockerfile", "notebooks/train_object_detection.ipynb"):
        assert fork_reference in (root / relative).read_text(encoding="utf-8")


def test_libreyolo_result_decodes_normalized_detections() -> None:
    result = SimpleNamespace(
        names=["person", "bike"],
        boxes=SimpleNamespace(
            xyxy=np.array([[1.2, 2.9, 30.8, 40.1]], dtype=np.float32),
            conf=np.array([0.75], dtype=np.float32),
            cls=np.array([1], dtype=np.float32),
        ),
    )

    decoded = result_to_detection_result(result)

    assert decoded.names == {0: "person", 1: "bike"}
    assert len(decoded.detections) == 1
    assert decoded.detections[0].xyxy == pytest.approx((1.2, 2.9, 30.8, 40.1))
    assert decoded.detections[0].confidence == pytest.approx(0.75)
    assert decoded.detections[0].class_id == 1
    assert decoded.detections[0].label == "bike"


@pytest.mark.parametrize(
    "boxes",
    [
        None,
        SimpleNamespace(
            xyxy=np.empty((0, 4)),
            conf=np.empty((0,)),
            cls=np.empty((0,)),
        ),
    ],
)
def test_libreyolo_result_supports_empty_detections(boxes) -> None:
    decoded = result_to_detection_result(SimpleNamespace(names={0: "thing"}, boxes=boxes))

    assert decoded.detections == ()
    assert decoded.names == {0: "thing"}


def test_libreyolo_detector_loads_checkpoint_and_predicts(monkeypatch, tmp_path: Path) -> None:
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    calls = []

    class FakeModel:
        def predict(self, frame, **kwargs):
            calls.append((frame, kwargs))
            return [
                SimpleNamespace(
                    names={0: "object"},
                    boxes=SimpleNamespace(
                        xyxy=np.array([[0, 1, 2, 3]]),
                        conf=np.array([0.9]),
                        cls=np.array([0]),
                    ),
                )
            ]

    def fake_factory(model_path, **kwargs):
        assert model_path == str(checkpoint.resolve())
        assert kwargs == {"device": "cpu", "task": "detect"}
        return FakeModel()

    _install_fake_libreyolo(monkeypatch, LibreYOLO=fake_factory)
    detector = CreateObjectDetector(
        ObjectDetectionRequest(provider="libreyolo", model_path=str(checkpoint))
    ).execute()
    frame = np.zeros((4, 5, 3), dtype=np.uint8)

    result = detector.predict(frame)

    assert result.detections[0].label == "object"
    assert calls[0][0] is frame
    assert calls[0][1]["color_format"] == "bgr"
    assert calls[0][1]["stream"] is False


def test_libreyolo_training_maps_options_and_selects_best(monkeypatch, tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "data.yaml").write_text("names: {0: thing}\n", encoding="utf-8")
    project = tmp_path / "runs"
    constructor_calls = []
    train_calls = []

    class FakeYOLOX:
        def __init__(self, **kwargs):
            constructor_calls.append(kwargs)

        def train(self, **kwargs):
            train_calls.append(kwargs)
            save_dir = Path(kwargs["project"]) / kwargs["name"]
            weights = save_dir / "weights"
            weights.mkdir(parents=True)
            best = weights / "best.pt"
            last = weights / "last.pt"
            best.touch()
            last.touch()
            return {
                "save_dir": str(save_dir),
                "best_checkpoint": str(best),
                "last_checkpoint": str(last),
                "best_mAP50_95": 0.4,
            }

    _install_fake_libreyolo(
        monkeypatch,
        LibreYOLO=lambda *args, **kwargs: pytest.fail("checkpoint loader was not expected"),
        LibreYOLOX=FakeYOLOX,
    )
    results = TrainLibreYOLOObjectDetection(
        {
            "model": "yolox-t",
            "dataset_path": str(dataset),
            "output_path": str(project),
            "run_name": "trial",
            "epochs": 2,
            "batch_size": 3,
            "height": 320,
            "width": 512,
            "device": "cpu",
            "optimizer": "auto",
            "nbs": 32,
            "warmup_epochs": 2,
            "amp": False,
            "plots": True,
            "pretrained": True,
            "random_seed": 7,
            "use_best": True,
        }
    ).execute()

    assert constructor_calls == [
        {"model_path": None, "size": "t", "device": "cpu", "task": "detect"}
    ]
    assert train_calls[0]["data"] == str((dataset / "data.yaml").resolve())
    assert train_calls[0]["imgsz"] == (320, 512)
    assert train_calls[0]["pretrained"] is True
    assert train_calls[0]["nbs"] == 32
    assert train_calls[0]["save_plots"] is True
    assert train_calls[0]["seed"] == 7
    assert "optimizer" not in train_calls[0]
    assert results["model_path"].endswith("trial/weights/best.pt")
    assert results["checkpoint_path"] == results["model_path"]


def test_libreyolo_training_rejects_loss_clip() -> None:
    with pytest.raises(MLXUserError, match="loss-clip is not supported"):
        TrainLibreYOLOObjectDetection({"loss_clip": 1.0}).execute()


@pytest.mark.parametrize("option", ["incremental_adapter", "incremental_adapter_train_only", "incremental_adapter_type"])
def test_retired_adapter_options_cannot_silently_start_full_training(option):
    with pytest.raises(MLXUserError, match="no longer supported"):
        TrainLibreYOLOObjectDetection({"model": "yolox-s", option: True}).execute()


def test_libreyolo_training_auto_resumes_existing_last_checkpoint(
    monkeypatch, tmp_path: Path
) -> None:
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "data.yaml").write_text("names: {0: thing}\n", encoding="utf-8")
    project = tmp_path / "runs"
    weights = project / "trial" / "weights"
    weights.mkdir(parents=True)
    last = weights / "last.pt"
    last.touch()
    load_calls = []
    train_calls = []

    class FakeLoadedModel:
        def train(self, **kwargs):
            train_calls.append(kwargs)
            return {"save_dir": str(project / "trial"), "last_checkpoint": str(last)}

    def fake_factory(model_path, **kwargs):
        load_calls.append((model_path, kwargs))
        return FakeLoadedModel()

    _install_fake_libreyolo(
        monkeypatch,
        LibreYOLO=fake_factory,
        LibreYOLOX=lambda **kwargs: pytest.fail("scratch model was not expected"),
    )
    results = TrainLibreYOLOObjectDetection(
        {
            "model": "yolox-t",
            "dataset_path": str(dataset),
            "output_path": str(project),
            "run_name": "trial",
            "device": "cpu",
            "use_best": False,
        }
    ).execute()

    assert load_calls == [(str(last.resolve()), {"device": "cpu", "task": "detect"})]
    assert train_calls[0]["resume"] is True
    assert "pretrained" not in train_calls[0]
    assert results["checkpoint_path"] == str(last.resolve())


def test_libreyolo_training_rejects_non_pt_warm_start(
    monkeypatch, tmp_path: Path
) -> None:
    checkpoint = tmp_path / "model.onnx"
    checkpoint.touch()
    _install_fake_libreyolo(
        monkeypatch,
        LibreYOLO=lambda *args, **kwargs: None,
        LibreYOLOX=lambda *args, **kwargs: None,
    )

    with pytest.raises(MLXUserError, match="PyTorch checkpoint"):
        TrainLibreYOLOObjectDetection(
            {"model": "yolox-t", "model_path": str(checkpoint)}
        ).execute()


@pytest.mark.parametrize("cross_device", [False, True])
def test_libreyolo_conversion_moves_export_to_requested_target(
    monkeypatch, cross_device, tmp_path: Path
) -> None:
    checkpoint = tmp_path / "best.pt"
    checkpoint.touch()
    generated = tmp_path / "generated.onnx"
    destination = tmp_path / "exports" / "detector.onnx"
    export_calls = []
    if cross_device:
        import errno

        def fail_rename(*args, **kwargs):
            raise OSError(errno.EXDEV, "Invalid cross-device link")

        monkeypatch.setattr("shutil.os.rename", fail_rename)

    class FakeModel:
        def export(self, **kwargs):
            export_calls.append(kwargs)
            generated.touch()
            return str(generated)

    _install_fake_libreyolo(
        monkeypatch,
        LibreYOLO=lambda *args, **kwargs: FakeModel(),
    )
    result = ConvertLibreYOLOObjectDetectionModel(
        {
            "model_path": str(checkpoint),
            "output_path": str(destination),
            "height": 640,
            "width": 640,
            "device": "cpu",
        }
    ).execute()

    assert result == destination.resolve()
    assert destination.exists()
    assert not generated.exists()
    assert export_calls == [{"format": "onnx", "imgsz": 640, "device": "cpu"}]


def test_libreyolo_listing_builds_canonical_configurations(monkeypatch) -> None:
    calls = []

    class FakeYOLOX:
        def __init__(self, **kwargs):
            calls.append(kwargs)
            self.model = nn.Linear(3, 2)

    _install_fake_libreyolo(
        monkeypatch,
        LibreYOLO=lambda *args, **kwargs: None,
        LibreYOLOX=FakeYOLOX,
    )

    sys.modules["libreyolo"].LibreYOLO26 = FakeYOLOX
    summaries = ListLibreYOLOModels().execute()
    assert summaries == [ModelParameterSummary(alias, 8) for alias, _, _ in _MODEL_CASES]
    assert [call["size"] for call in calls] == [size for _, _, size in _MODEL_CASES]
    assert all(call["device"] == "cpu" and call["model_path"] is None for call in calls)


_MODEL_CASES = [(f"yolox-{size}", "LibreYOLOX", size) for size in "ntsmlx"] + [
    ("libreyolo26-n", "LibreYOLO26", "n"),
]


@pytest.mark.parametrize("alias,constructor,size", _MODEL_CASES)
@pytest.mark.parametrize("pretrained", [False, True])
def test_model_alias_selects_public_constructor(
    monkeypatch, tmp_path, alias, constructor, size, pretrained
):
    calls = []
    training = []

    class FakeModel:
        def __init__(self, **kwargs):
            calls.append(kwargs)
            self.model = nn.Linear(3, 2)

        def train(self, **kwargs):
            training.append(kwargs)
            return {}

    _install_fake_libreyolo(monkeypatch, LibreYOLO=lambda **kw: pytest.fail("unexpected load"))
    setattr(sys.modules["libreyolo"], constructor, FakeModel)
    TrainLibreYOLOObjectDetection({
        "model": alias.upper(), "dataset_path": "coco8", "device": "cpu",
        "output_path": str(tmp_path), "pretrained": pretrained,
    }).execute()
    assert calls[0]["size"] == size
    assert calls[0]["model_path"] is None
    assert calls[0]["task"] == "detect"
    assert calls[0]["device"] == "cpu"
    assert training[0]["pretrained"] is pretrained
    assert training[0]["resume"] is False


@pytest.mark.parametrize("alias", [
    None, "yolox-z", "yolo9-t", "yolo9-s", "yolo9-m", "yolo9-c", "yolo9-s-drax-b5", "yolo9-drax-mobilenet-v3-large-s",
    "yolox-drax-mobilenet-v3-large-m", "yolox-drax-csp-m", "yolox-drax-csp-fusion-m",
    "yolox-drax-mobilenet-v3-large-m-pyramid-drax",
])
def test_invalid_libreyolo_alias_is_actionable(alias):
    from mlx.modes.object_detection.libreyolo.utils import resolve_model_spec

    with pytest.raises(MLXUserError, match="Available models:"):
        resolve_model_spec(alias)


@pytest.mark.parametrize("alias,constructor", [
    ("yolox-s", "LibreYOLOX"), ("libreyolo26-n", "LibreYOLO26"),
])
def test_missing_constructor_requests_provider_build(monkeypatch, tmp_path, alias, constructor):
    _install_fake_libreyolo(monkeypatch, LibreYOLO=lambda **kw: None)
    with pytest.raises(MLXUserError, match=f"{constructor}.*LibreYOLO build"):
        TrainLibreYOLOObjectDetection({
            "model": alias, "dataset_path": "coco8",
            "output_path": str(tmp_path),
        }).execute()


@pytest.mark.parametrize("alias,constructor,size", _MODEL_CASES)
def test_installed_libreyolo_constructs_supported_alias(alias, constructor, size):
    libreyolo = pytest.importorskip("libreyolo")
    from mlx.modes.object_detection.libreyolo.model_factory import build_scratch_model
    from mlx.modes.object_detection.libreyolo.utils import resolve_model_spec

    model = build_scratch_model(resolve_model_spec(alias), device="cpu")
    assert isinstance(model, getattr(libreyolo, constructor))
    assert model.size == size
    assert sum(parameter.numel() for parameter in model.model.parameters()) > 0


@pytest.mark.parametrize("alias,constructor,size", _MODEL_CASES)
@pytest.mark.parametrize("resume", [False, True])
def test_supported_models_load_checkpoints_without_scratch_constructor(
    monkeypatch, tmp_path, alias, constructor, size, resume
):
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.touch()
    loads, training = [], []

    class FakeLoadedModel:
        def train(self, **kwargs):
            training.append(kwargs)
            return {}

    def load(path, **kwargs):
        loads.append(path)
        return FakeLoadedModel()

    _install_fake_libreyolo(monkeypatch, LibreYOLO=load)
    monkeypatch.setattr(
        "mlx.modes.object_detection.libreyolo.training.detect_existing_training_artifacts",
        lambda **kw: (checkpoint, None) if resume else (None, None),
    )
    TrainLibreYOLOObjectDetection({
        "model": alias, "dataset_path": "coco8", "output_path": str(tmp_path),
        "model_path": str(checkpoint), "pretrained": True,
    }).execute()
    assert loads == [str(checkpoint)]
    assert training[0]["resume"] is resume
    assert "pretrained" not in training[0]


def test_listing_constructor_failure_identifies_model(monkeypatch):
    def fail(**kwargs):
        raise RuntimeError("construction failed")

    _install_fake_libreyolo(monkeypatch, LibreYOLO=lambda **kw: None, LibreYOLOX=fail)
    with pytest.raises(MLXUserError, match="yolox-n.*construction failed") as error:
        ListLibreYOLOModels().execute()
    assert isinstance(error.value.__cause__, RuntimeError)


def test_optional_training_controls():
    from mlx.modes.object_detection.requests import TrainObjectDetectionRequest

    request = TrainObjectDetectionRequest(
        workers=2, eval_interval=1, no_aug_epochs=15, patience=0, pretrained=False
    )
    command = TrainLibreYOLOObjectDetection(request)
    kwargs = command._build_train_kwargs(
        data="data.yaml",
        project_dir="out",
        run_name="test",
        resume=False,
        allow_pretrained=True,
    )
    assert {
        k: kwargs[k] for k in ("workers", "eval_interval", "no_aug_epochs", "patience")
    } == dict(workers=2, eval_interval=1, no_aug_epochs=15, patience=0)
    assert kwargs["pretrained"] is False
    with pytest.raises(MLXUserError):
        TrainLibreYOLOObjectDetection({"workers": -1})._build_train_kwargs(
            data="data.yaml",
            project_dir="out",
            run_name="test",
            resume=False,
            allow_pretrained=True,
        )


@pytest.mark.parametrize("family", ["yolo9", "yolo9_p2", "yolo9_e2e"])
def test_retired_detector_checkpoint_rejected_by_provider_identity(monkeypatch, tmp_path, family):
    from mlx.modes.object_detection.libreyolo.detector_loading import LoadLibreYOLODetector

    checkpoint = tmp_path / "renamed.pt"
    checkpoint.touch()
    _install_fake_libreyolo(monkeypatch, LibreYOLO=lambda *args, **kwargs: SimpleNamespace(FAMILY=family))
    with pytest.raises(MLXUserError, match="YOLO9.*YOLOX"):
        LoadLibreYOLODetector(checkpoint).execute()
    with pytest.raises(MLXUserError, match="YOLO9.*YOLOX"):
        TrainLibreYOLOObjectDetection({
            "model": "yolox-s", "model_path": str(checkpoint),
            "dataset_path": "coco8", "output_path": str(tmp_path / "run"),
        }).execute()
