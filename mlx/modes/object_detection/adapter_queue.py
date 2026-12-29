"""CUDA queue checks and read-only reuse of completed transfer studies."""

import json
import os
from pathlib import Path
import re
import subprocess

from .transfer_inputs import read_transfer_plan, verify_transfer_inputs

from mlx.core.exceptions import MLXUserError


def _verified_desktop_client(pid, name):
    """Recognize known desktop executables only after a procfs identity check."""
    known = name == "/usr/bin/nautilus" or re.fullmatch(
        r"/snap/snapd-desktop-integration/[0-9]+/usr/bin/snapd-desktop-integration", name
    ) is not None
    if not known:
        return False
    try:
        return os.readlink(f"/proc/{pid}/exe") == name
    except OSError:
        return False


def active_cuda_jobs():
    try:
        return _query_cuda_jobs()
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        raise MLXUserError(f"Cannot inspect GPU processes. Check nvidia-smi and driver access: {exc}") from exc


def _query_cuda_jobs():
    """Keep unknown clients blocking; verify additional desktop clients via procfs."""
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader,nounits"],
        check=True, text=True, capture_output=True,
    )
    jobs = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        pid_text, name = line.split(",", 1)
        pid, name = int(pid_text), name.strip()
        if pid == os.getpid() or Path(name).name in {"ptyxis", "gnome-shell", "Xorg"}:
            continue
        if _verified_desktop_client(pid, name):
            continue
        jobs.append({"pid": pid, "name": name})
    return jobs


class ReuseCompletedTransferStudy:
    """Resume a queue without rewriting already-completed dataset artifacts."""

    def __init__(self, configuration, *, resume=False):
        self.configuration, self.resume = Path(configuration), resume

    def execute(self):
        from mlx.modes.object_detection.adapter_transfer import RunQueuedTransferStudy

        config = read_transfer_plan(self.configuration)
        output = Path(config["output"])
        status = output / "status.json"
        if self.resume and status.exists() and json.loads(status.read_text()).get("status") == "completed":
            verify_transfer_inputs(config)
            conditions = config.get("conditions") or [{"id": m} for m in config["methods"]]
            for condition in conditions:
                for seed in config["seeds"]:
                    run = output / condition["id"] / f"seed-{seed}"
                    metrics = run / "metrics.json"
                    if not metrics.is_file() or json.loads(metrics.read_text()).get("status") != "completed":
                        raise MLXUserError(f"Completed study has missing or incomplete metrics: {run}")
                    if not all((run / name).is_file() for name in ("predictions.json", "inference.json", "scores.json")):
                        raise MLXUserError(f"Completed study has missing evaluation artifacts: {run}")
            return
        return RunQueuedTransferStudy(self.configuration, resume=self.resume).execute()
