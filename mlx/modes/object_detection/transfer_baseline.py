"""Read-only validation and receipts for completed taxonomy-transfer baselines."""

import json
from pathlib import Path

from mlx.core.artifacts import sha256_file
from mlx.core.exceptions import MLXUserError


class VerifyTransferBaseline:
    def __init__(self, root, configuration):
        self.root, self.configuration = Path(root), configuration

    def execute(self):
        try:
            return self._verify()
        except (KeyError, ValueError, OSError, TypeError) as exc:
            raise MLXUserError(f"Cannot verify baseline artifacts under {self.root}: {exc}") from exc

    def _verify(self):
        root, config = self.root.resolve(), self.configuration
        plan = json.loads((root / "plan.json").read_text())
        status = json.loads((root / "status.json").read_text())
        for key in (
            "checkpoint_sha256",
            "dataset_selection_sha256",
            "seeds",
            "epochs",
            "image_size",
            "lr",
            "device",
            "amp",
            "head_policy",
            "train_head",
            "target",
        ):
            if plan.get(key) != config.get(key):
                raise MLXUserError(f"Baseline protocol mismatch: {key}")
        if plan.get("model", "yolox-l") != config.get("model", "yolox-l"):
            raise MLXUserError("Baseline model differs from the transfer plan")
        methods = [item["id"] for item in plan["conditions"]] if plan.get("conditions") else plan["methods"]
        expected_runs = len(methods) * len(plan["seeds"])
        if (
            not expected_runs
            or len(set(methods)) != len(methods)
            or len(set(plan["seeds"])) != len(plan["seeds"])
        ):
            raise MLXUserError("Baseline requires distinct conditions and seeds")
        if status.get("status") != "completed" or status.get("completed_runs") != expected_runs:
            raise MLXUserError(f"Baseline requires {expected_runs} completed runs")
        if plan["effective_batch_size"] != config["effective_batch_size"]:
            raise MLXUserError("Baseline protocol mismatch: effective_batch_size")
        physical = config.get("required_physical_batch") or plan.get("required_physical_batch")
        for name, digest in plan["dataset_files"].items():
            if config["dataset_files"].get(name) != digest:
                raise MLXUserError(f"Baseline dataset differs: {name}")
        files = {}
        for name in ("plan.json", "status.json", "environment.json", "dataset.json"):
            files[name] = sha256_file(root / name)
        for method in methods:
            for seed in plan["seeds"]:
                directory = root / method / f"seed-{seed}"
                metrics = json.loads((directory / "metrics.json").read_text())
                if physical is None:
                    physical = metrics.get("physical_batch_size")
                if type(physical) is not int or physical < 1 or plan["effective_batch_size"] % physical:
                    raise MLXUserError(f"Invalid baseline physical batch: {directory}")
                expected = {
                    key: plan[key]
                    for key in (
                        "effective_batch_size",
                        "epochs",
                        "head_policy",
                        "train_head",
                        "checkpoint_sha256",
                        "dataset_selection_sha256",
                    )
                }
                expected.update(status="completed", physical_batch_size=physical)
                if any(metrics.get(k) != v for k, v in expected.items()):
                    raise MLXUserError(f"Incompatible baseline condition: {directory}")
                checkpoint = directory / "adapter" / "checkpoint.pt"
                if not checkpoint.exists():
                    checkpoint = Path(
                        metrics.get("export_checkpoint_path") or metrics["selected_checkpoint_path"]
                    ).resolve()
                for path in [
                    checkpoint,
                    *(
                        directory / name
                        for name in (
                            "metrics.json",
                            "config.json",
                            "scores.json",
                            "predictions.json",
                            "inference.json",
                        )
                    ),
                ]:
                    files[str(path.relative_to(root))] = sha256_file(path)
        return {
            "root": str(root.resolve()),
            "runs": expected_runs,
            "physical_batch_size": physical,
            "files": files,
            "policy": "read-only completed baseline; new results written only to the new output",
        }
