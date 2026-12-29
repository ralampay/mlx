"""Detector placement and foundation contracts with synthetic checkpoints."""

import pytest
import torch

from mlx.core.exceptions import MLXUserError
from mlx.modes.object_detection.adapter_composition import run_adapter_action
from mlx.modes.object_detection.libreyolo.adapter_backend import VerifyFoundationCheckpoint
from mlx.modes.object_detection.libreyolo.adapter_families import resolve_adapter_family
from mlx.modes.object_detection.libreyolo.adapter_verification import PrepareAdapterModel


@pytest.fixture
def foundation(tmp_path):
    nn26 = pytest.importorskip("libreyolo.models.libreyolo26.nn")
    from libreyolo.utils.serialization import wrap_libreyolo_checkpoint

    model = nn26.LibreYOLO26Model(size="n", num_classes=2)
    payload = wrap_libreyolo_checkpoint(
        model.state_dict(), model_family="libreyolo26", size="n",
        nc=2, task="detect", imgsz=128,
    )
    path = tmp_path / "foundation.pt"
    torch.save(payload, path)
    return path


def test_prepare_neck_preserves_outputs_and_freezes_foundation(foundation):
    model, info = PrepareAdapterModel(
        "libreyolo26-n", foundation, "drax-residual-fusion", reduction=16,
    ).execute()
    assert info["identity_error"] == 0
    assert info["family"] == "libreyolo26"
    assert not any(module.training for module in model.modules())
    assert len(info["injected_modules"]) == 11
    assert "neck.lat3.conv" in info["injected_modules"]
    assert "neck.pan_p5.out_proj.conv" in info["injected_modules"]
    assert model.neck.lat3.conv.down.out_channels == model.neck.lat3.conv.base.in_channels // 16
    for name, parameter in model.named_parameters():
        adapted = any(name.startswith(path + ".") for path in info["injected_modules"])
        assert parameter.requires_grad == (adapted and ".base." not in name)
    assert info["parameter_counts"]["frozen"] == info["parameters"]


def test_verify_with_and_without_injection(foundation):
    config = dict(action="adapter-verify", model="libreyolo26-n", model_path=foundation)
    assert "injected_modules" not in run_adapter_action(config)
    result = run_adapter_action(dict(config, adapter="drax-residual-fusion", train_head=True))
    assert result["identity_error"] == 0
    assert result["parameter_counts"]["frozen"] < result["parameters"]


@pytest.mark.parametrize("change, message", [
    ({"model_family": "yolox"}, "metadata"),
    ({"task": "segment"}, "metadata"),
    ({"size": "s"}, "metadata"),
    ({"model": {}}, "incompatible"),
])
def test_reject_incompatible_foundation(foundation, change, message):
    payload = torch.load(foundation, weights_only=True)
    torch.save({**payload, **change}, foundation)
    with pytest.raises(MLXUserError, match=message):
        VerifyFoundationCheckpoint("libreyolo26-n", foundation).execute()


@pytest.mark.parametrize("method, target, message", [
    ("drax", "neck", "convolution adapter"),
    ("drax-residual-fusion", "backbone", "only --adapter-target neck"),
])
def test_reject_unsupported_placement(foundation, method, target, message):
    with pytest.raises(MLXUserError, match=message):
        PrepareAdapterModel("libreyolo26-n", foundation, method, target=target).execute()


def test_family_resolution_and_experiment_boundary():
    assert resolve_adapter_family("yolox-x", experiment=True).name == "yolox"
    assert resolve_adapter_family("libreyolo26-xl").name == "libreyolo26"
    with pytest.raises(MLXUserError, match="adapter-verify only"):
        resolve_adapter_family("libreyolo26-l", experiment=True)
    with pytest.raises(MLXUserError, match="Unknown adapter model"):
        resolve_adapter_family("yolo26-l")


def test_missing_projection_is_an_error(foundation):
    model, _ = VerifyFoundationCheckpoint("libreyolo26-n", foundation).execute()
    del model.neck.pan_p4.out_proj
    family = resolve_adapter_family("libreyolo26-n")
    with pytest.raises(ValueError, match="neck.pan_p4.out_proj.conv"):
        family.select_targets(model, "neck", "drax-residual-fusion")


def test_legacy_yolox_foundation_remains_loadable(tmp_path):
    yolox = pytest.importorskip("libreyolo.models.yolox.nn")
    model = yolox.LibreYOLOXModel(config="n", nb_classes=2)
    path = tmp_path / "legacy.pt"
    torch.save(dict(model=model.state_dict(), model_family="yolox", size="n", task="detect",
                    nc=2, names={0: "a", 1: "b"}, imgsz=128), path)
    _, info = PrepareAdapterModel("yolox-n", path, "drax-residual-fusion").execute()
    assert info["identity_error"] == 0
    assert all(path.startswith("backbone.") for path in info["injected_modules"])
