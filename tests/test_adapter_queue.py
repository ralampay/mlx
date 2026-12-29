import json
from types import SimpleNamespace

import pytest

from mlx.core.exceptions import MLXUserError
from mlx.modes.object_detection import adapter_queue as queue
from mlx.modes.object_detection.adapter_transfer import RunQueuedTransferStudy


@pytest.mark.parametrize("executable,ignored", [("/usr/bin/nautilus", True), ("/tmp/nautilus", False), (None, False)])
def test_nautilus_requires_verified_executable(monkeypatch, executable, ignored):
    monkeypatch.setattr(queue.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="999, /usr/bin/nautilus\n888, python\n"))
    def readlink(path):
        if executable is None:
            raise PermissionError(path)
        return executable
    monkeypatch.setattr(queue.os, "readlink", readlink)
    result = queue.active_cuda_jobs()
    assert {r["pid"] for r in result} == ({888} if ignored else {888, 999})


def test_existing_clients_and_self_ignored(monkeypatch):
    monkeypatch.setattr(queue.os, "getpid", lambda: 123)
    monkeypatch.setattr(queue.subprocess, "run", lambda *a, **k: SimpleNamespace(
        stdout="123, python\n456, /usr/bin/ptyxis\n789, /tmp/nautilus\n\n"))
    assert queue.active_cuda_jobs() == [{"pid": 789, "name": "/tmp/nautilus"}]


@pytest.mark.parametrize('reported,actual,ignored', [
    ('/snap/snapd-desktop-integration/123/usr/bin/snapd-desktop-integration',
     '/snap/snapd-desktop-integration/123/usr/bin/snapd-desktop-integration', True),
    ('/snap/snapd-desktop-integration/456/usr/bin/snapd-desktop-integration',
     '/snap/snapd-desktop-integration/456/usr/bin/snapd-desktop-integration', True),
    ('/snap/snapd-desktop-integration/123/usr/bin/snapd-desktop-integration', '/tmp/python', False),
    ('/snap/snapd-desktop-integration/123/usr/bin/snapd-desktop-integration', None, False),
    ('/tmp/snapd-desktop-integration', '/tmp/snapd-desktop-integration', False),
    ('/snap/snapd-desktop-integration/current/usr/bin/snapd-desktop-integration',
     '/snap/snapd-desktop-integration/current/usr/bin/snapd-desktop-integration', False),
])
def test_snap_desktop_client_requires_exact_verified_revision_path(monkeypatch, reported, actual, ignored):
    monkeypatch.setattr(queue.os, 'getpid', lambda: 1)
    monkeypatch.setattr(queue.subprocess, 'run', lambda *a, **k: SimpleNamespace(
        stdout=f'999, {reported}\n888, /usr/bin/python\n'))
    def readlink(path):
        if actual is None:
            raise PermissionError(path)
        return actual
    monkeypatch.setattr(queue.os, 'readlink', readlink)
    assert {r['pid'] for r in queue.active_cuda_jobs()} == ({888} if ignored else {888,999})


def test_completed_study_reused_without_execution_or_writes(tmp_path, monkeypatch):
    config = tmp_path / "plan.json"
    config.write_text(json.dumps({"output": str(tmp_path), "methods": ["lora"], "seeds": [1]}))
    (tmp_path / "status.json").write_text('{"status":"completed"}')
    run = tmp_path / "lora/seed-1"
    run.mkdir(parents=True)
    (run / "metrics.json").write_text('{"status":"completed"}')
    for name in ("predictions.json", "inference.json", "scores.json"):
        (run / name).write_text('{}')
    before = {str(p):p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    verified = []
    monkeypatch.setattr(queue, "verify_transfer_inputs", lambda c: verified.append(c))
    monkeypatch.setattr(RunQueuedTransferStudy, "execute", lambda self: pytest.fail("Must not replay completed study"))
    queue.ReuseCompletedTransferStudy(config, resume=True).execute()
    assert verified
    assert before == {str(p):p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    (run / "scores.json").unlink()
    with pytest.raises(MLXUserError, match="missing evaluation"):
        queue.ReuseCompletedTransferStudy(config, resume=True).execute()


def test_waiting_study_delegates_with_explicit_resume(tmp_path, monkeypatch):
    config = tmp_path / "plan.json"
    config.write_text(json.dumps({"output": str(tmp_path)}))
    (tmp_path / "status.json").write_text('{"status":"queued"}')
    calls = []
    monkeypatch.setattr(RunQueuedTransferStudy, "execute", lambda self: calls.append((self.path, self.resume)))
    queue.ReuseCompletedTransferStudy(config, resume=True).execute()
    assert calls == [(config, True)]


def test_queue_lock_conflicts_and_unavailable_platform(tmp_path, monkeypatch):
    import sys
    from mlx.modes.object_detection.queue_lock import queue_lock

    lock = tmp_path / "queue.lock"
    if sys.platform != "win32":
        with queue_lock(lock), pytest.raises(MLXUserError, match="already running"):
            with queue_lock(lock):
                pytest.fail("Second caller should not acquire the lock")
    monkeypatch.setitem(sys.modules, "fcntl", None)
    with pytest.raises(MLXUserError, match="POSIX"):
        with queue_lock(lock):
            pytest.fail("Locking must fail closed")


def test_queue_reports_missing_gpu_query(monkeypatch):
    def unavailable(*args, **kwargs):
        raise FileNotFoundError
    monkeypatch.setattr(queue.subprocess, "run", unavailable)
    with pytest.raises(MLXUserError, match="nvidia-smi"):
        queue.active_cuda_jobs()


def test_transfer_plan_runs_with_injected_backend_and_custom_conditions(tmp_path):
    from mlx.core.artifacts import sha256_file, write_json_atomic
    from mlx.modes.object_detection.transfer_baseline import VerifyTransferBaseline

    dataset = tmp_path / "dataset"
    output = tmp_path / "output"
    manifest = {"classes": ["new"], "dataset": "sample", "selection_sha256": "split"}
    write_json_atomic(dataset / "manifest.json", manifest)
    write_json_atomic(dataset / "test.json", {"images": [], "annotations": [], "categories": []})
    write_json_atomic(dataset / "data.yaml", {"names": manifest["classes"]})
    for kind in ("images", "labels"):
        for split in ("train", "val", "test"):
            (dataset / kind / split).mkdir(parents=True)
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"weights")
    plan = dict(output=str(output), dataset=str(dataset), checkpoint=str(checkpoint),
                model="test-model", checkpoint_sha256=sha256_file(checkpoint),
                dataset_selection_sha256="split", sources={}, dataset_files={},
                methods=["lora"], seeds=[7, 11], epochs=3, image_size=32, device="cpu",
                amp=False, lr=.01, head_policy="reset-classifiers", train_head=True,
                rank=2, reduction=4, target="neck", effective_batch_size=6, report_gallery=False,
                conditions=[dict(id=name, method="lora", rank=rank, alpha=1)
                            for name, rank in [("small", 2), ("large", 4)]])
    path = output / "plan.json"
    write_json_atomic(path, plan)
    calls = []

    class Backend:
        def validate(self, request):
            assert request.model == "test-model"

        def resolve_device(self, device):
            return device

        def verify_foundation(self, request):
            return None, {"classes": {0: "old"}, "nc": 1, "sha256": sha256_file(checkpoint)}

        def collect_environment(self, request, device):
            write_json_atomic(request.output / "environment.json", {})
            return {}

        def study_metadata(self, request):
            return {}

        def calibrate(self, request, classes):
            assert classes == ["new"]
            return {"physical_batch_size": 3 if request.rank == 4 else 6}

        def run_condition(self, request, method, seed, dataset, foundation, device, registry):
            assert request.batch_size == 3 and request.gradient_accumulation == 2
            key = request.method_id(method)
            if request.output == output:
                calls.append((key, seed))
            run = request.output / key / f"seed-{seed}"
            metrics = dict(status="completed", method=key, seed=seed, epochs=request.epochs,
                           physical_batch_size=3, effective_batch_size=6, head_policy=request.head_policy,
                           train_head=True, checkpoint_sha256=foundation["sha256"],
                           dataset_selection_sha256="split", seconds_per_epoch=1, mAP50=.6,
                           mAP50_95=.4, precision=.5, recall=.5, training_seconds=3, trainable_percent=5)
            write_json_atomic(run / "metrics.json", metrics)
            write_json_atomic(run / "config.json", {})
            write_json_atomic(run / "adapter/checkpoint.pt", {})
            return metrics

        def cache_predictions(self, request, method, seed, classes):
            run = request.output / request.method_id(method) / f"seed-{seed}"
            write_json_atomic(run / "predictions.json", [])
            write_json_atomic(run / "scores.json", {"all": {"mAP50_95": .3}})
            write_json_atomic(run / "inference.json", {"mean_end_to_end_ms": 1})

        def release(self, device):
            assert device == "cpu"

    RunQueuedTransferStudy(path, backend=Backend(), active_jobs=lambda: []).execute()
    assert calls == [("small", 7), ("large", 7), ("large", 11), ("small", 11)]
    paired = json.loads((output / "aggregate/paired-superiority.json").read_text())
    assert paired["large_minus_small"]["holm_adjusted_p"] == 1
    baseline = VerifyTransferBaseline(output, plan).execute()
    assert baseline["runs"] == 4 and baseline["physical_batch_size"] == 3
    with pytest.raises(MLXUserError, match="Incompatible baseline"):
        VerifyTransferBaseline(output, dict(plan, required_physical_batch=2)).execute()
    checkpoint.write_bytes(b"changed")
    with pytest.raises(MLXUserError, match="snapshot changed"):
        queue.ReuseCompletedTransferStudy(path, resume=True).execute()
