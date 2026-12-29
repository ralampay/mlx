"""Supervised taxonomy-transfer study lifecycle and queued local execution."""

from dataclasses import replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

from mlx.core.artifacts import write_json_atomic
from mlx.core.exceptions import MLXUserError
from mlx.modes.object_detection.adapter_experiment import AdapterExperimentRequest, RunAdapterExperiment
from mlx.modes.object_detection.adapter_report import GenerateAdapterReport
from mlx.modes.object_detection.adapter_queue import active_cuda_jobs
from .adapter_contracts import TransferBackend
from .adapter_composition import create_transfer_backend
from .prepared_adapter_data import load_prepared_adapter_dataset
from .queue_lock import queue_lock
from .transfer_inputs import read_transfer_plan, verify_transfer_inputs
from .transfer_report import GenerateTaxonomyTransferReport


class RunQueuedTransferStudy:
    def __init__(
        self,
        config_path,
        *,
        resume=False,
        poll_seconds=30,
        backend: TransferBackend | None = None,
        active_jobs=active_cuda_jobs,
        verify_inputs=verify_transfer_inputs,
    ):
        self.backend = backend
        self.active_jobs = active_jobs
        self.verify_inputs = verify_inputs
        self.path = Path(config_path)
        self.resume = resume
        self.poll_seconds = poll_seconds

    def execute(self):
        config = read_transfer_plan(self.path)
        output = Path(config["output"])
        with queue_lock(output / "study.lock"):
            state = output / "status.json"
            if state.exists() and not self.resume:
                raise MLXUserError(
                    "Existing queue state requires explicit --resume; no run will be overwritten"
                )
            try:
                self.verify_inputs(config)
                while True:
                    jobs = self.active_jobs()
                    if not jobs:
                        break
                    self._status(output, "queued", waiting_for=jobs)
                    time.sleep(self.poll_seconds)
                self.verify_inputs(config)
                self._run(config)
            except (KeyError, OSError, ValueError, TypeError) as exc:
                message = f"Check transfer plan {self.path} and its artifacts: {exc}"
                self._status(output, "failed", error=message)
                raise MLXUserError(message) from exc
            except Exception as exc:
                self._status(output, "failed", error=f"{type(exc).__name__}: {exc}")
                raise

    @staticmethod
    def _status(output, status, **details):
        write_json_atomic(
            output / "status.json",
            {
                "status": status,
                "pid": os.getpid(),
                "updated_at": datetime.now(timezone.utc).isoformat(),
                **details,
            },
        )

    def _run(self, config):
        output = Path(config["output"])
        manifest = load_prepared_adapter_dataset(Path(config["dataset"]))
        classes = manifest["classes"]
        config = {**config, "dataset_name": manifest["dataset"]}
        effective = config["effective_batch_size"]
        required = config.get(
            "required_physical_batch", config.get("baseline", {}).get("physical_batch_size")
        )
        if (
            type(effective) is not int
            or effective < 1
            or (required is not None and (type(required) is not int or required < 1 or effective % required))
        ):
            raise MLXUserError("Use a positive effective batch divisible by the required physical batch.")
        request, conditions, requests = self._requests(config, output, effective)
        backend = self.backend or create_transfer_backend()
        device = backend.resolve_device(request.device)
        if config.get("baseline"):
            self._check_environment(backend, request, device, config["baseline"]["root"])
        self._status(output, "calibrating")
        requests = self._calibrate(backend, requests, classes, output, effective, required)
        timings = self._smoke(config, request, conditions, requests, backend, classes)
        self._train(config, request, conditions, requests, backend, classes, device, timings)

    @staticmethod
    def _requests(config, output, effective):
        request = AdapterExperimentRequest(
            model=config.get("model", "yolox-l"),
            batch_size=effective,
            checkpoint=Path(config["checkpoint"]),
            dataset=Path(config["dataset"]),
            output=output,
            methods=tuple(config["methods"]),
            seeds=tuple(config["seeds"]),
            epochs=config["epochs"],
            image_size=config["image_size"],
            device=config["device"],
            amp=config["amp"],
            lr=config["lr"],
            head_policy=config["head_policy"],
            train_head=config["train_head"],
            rank=config["rank"],
            reduction=config["reduction"],
            target=config["target"],
            max_labels=config.get("max_labels", 50),
            max_detections=config.get("max_detections", 300),
        )
        if request.head_policy != "reset-classifiers" or len(set(request.seeds)) != len(request.seeds):
            raise MLXUserError("Transfer plans require reset-classifiers and unique seeds")
        conditions = config.get("conditions") or [
            {"id": method, "method": method, "rank": request.rank, "alpha": request.alpha}
            for method in request.methods
        ]
        requests = [
            replace(
                request,
                methods=(item["method"],),
                condition_id=item["id"] if config.get("conditions") else None,
                rank=item["rank"],
                alpha=item["alpha"],
            )
            for item in conditions
        ]
        if not conditions or len({item["id"] for item in conditions}) != len(conditions):
            raise MLXUserError("Condition IDs must be unique")
        for item in requests:
            item.validate()
        return request, conditions, requests

    @staticmethod
    def _check_environment(backend, request, device, root):
        environment = backend.collect_environment(request, device)
        original = json.loads((Path(root) / "environment.json").read_text())
        for key in (
            "gpu_name",
            "gpu_vram_bytes",
            "nvidia_driver",
            "pytorch_version",
            "pytorch_cuda_version",
            "cudnn_version",
            "amp",
        ):
            if environment[key] != original[key]:
                raise MLXUserError(f"Baseline environment mismatch: {key}")

    @staticmethod
    def _calibrate(backend, requests, classes, output, effective, required):
        calibration_path = output / "calibration.json"
        if calibration_path.exists():
            calibration = json.loads(calibration_path.read_text())
            if calibration.get("status") != "completed":
                raise MLXUserError("Incomplete calibration; inspect artifacts and use a new study")
        else:
            profiles = {}
            for item in requests:
                key = item.method_id(item.methods[0])
                probe = replace(item, output=output / "calibration" / key)
                profiles[key] = backend.calibrate(probe, classes)
            chosen = min(profile["physical_batch_size"] for profile in profiles.values())
            if required and chosen < required:
                raise MLXUserError(f"Cannot safely retain required physical batch {required}")
            selected = required or chosen
            if selected < 1 or effective % selected:
                raise MLXUserError("Calibrated physical batch must divide the effective batch")
            calibration = {
                "status": "completed",
                "physical_batch_size": selected,
                "gradient_accumulation": effective // selected,
                "effective_batch_size": effective,
                "profiles": profiles,
            }
            write_json_atomic(calibration_path, calibration)
        batch = calibration["physical_batch_size"]
        if (
            calibration.get("effective_batch_size") != effective
            or batch < 1
            or batch * calibration["gradient_accumulation"] != effective
            or (required and batch != required)
        ):
            raise MLXUserError("Cached calibration differs from the transfer plan")
        return [
            replace(
                item,
                batch_size=calibration["physical_batch_size"],
                gradient_accumulation=calibration["gradient_accumulation"],
            )
            for item in requests
        ]

    def _smoke(self, config, request, conditions, requests, backend, classes):
        output = request.output
        smoke_seed = config.get("smoke_seed", 42)
        self._status(output, "smoke-tests", physical_batch_size=requests[0].batch_size)
        self._declare_study(config, output / "smoke", conditions, (smoke_seed,))
        smoke_rows = []
        for item in requests:
            smoke = replace(item, output=output / "smoke", epochs=1, seeds=(smoke_seed,))
            smoke_rows.extend(RunAdapterExperiment(smoke, backend=backend).execute())
            backend.cache_predictions(smoke, item.methods[0], smoke_seed, classes)
        timings = {row["method"]: row["seconds_per_epoch"] for row in smoke_rows}
        estimate = sum(timings.values()) * request.epochs * len(request.seeds)
        write_json_atomic(
            output / "runtime-estimate.json",
            {
                "basis": "measured one-epoch CUDA smoke runs, includes training validation/checkpoint overhead",
                "seconds_per_epoch": timings,
                "estimated_training_hours": estimate / 3600,
                "limitations": "Excludes final cached prediction/report overhead; warmup and I/O can change runtime",
            },
        )
        return timings

    def _train(self, config, request, conditions, requests, backend, classes, device, timings):
        output = request.output
        self._declare_study(config, output, conditions, request.seeds)
        completed = 0
        total = len(requests) * len(request.seeds)
        for index, seed in enumerate(request.seeds):
            # Rotate deterministic method order so one method is not always first.
            offset = index % len(requests)
            ordered = requests[offset:] + requests[:offset]
            for item in ordered:
                method = item.methods[0]
                identifier = item.method_id(method)
                self._status(
                    output,
                    "training",
                    method=identifier,
                    seed=seed,
                    completed_runs=completed,
                    total_runs=total,
                    estimated_remaining_hours=sum(timings.values())
                    * request.epochs
                    * (total - completed)
                    / len(requests)
                    / 3600,
                )
                one = replace(item, seeds=(seed,))
                rows = RunAdapterExperiment(one, backend=backend).execute()
                timings[identifier] = rows[0]["seconds_per_epoch"]
                backend.cache_predictions(one, method, seed, classes)
                GenerateAdapterReport(
                    output, comparison_method=config.get("comparison_method", conditions[0]["id"])
                ).execute()
                GenerateTaxonomyTransferReport(
                    output,
                    request.dataset,
                    baseline=config.get("baseline", {}).get("root"),
                    gallery=config.get("report_gallery", True),
                ).execute()
                completed += 1
                write_json_atomic(
                    output / "runtime-estimate.json",
                    {
                        "basis": "most recent measured CUDA run per method (smoke until full run available)",
                        "seconds_per_epoch": timings,
                        "completed_runs": completed,
                        "estimated_remaining_training_hours": sum(timings.values())
                        * request.epochs
                        * (total - completed)
                        / len(requests)
                        / 3600,
                        "excludes": "queue delay and cached prediction/report overhead",
                    },
                )
                backend.release(device)
        self._status(output, "completed", completed_runs=completed, total_runs=total)

    @staticmethod
    def _declare_study(config, output, conditions, seeds):
        output.mkdir(parents=True, exist_ok=True)
        study = {
            "model": config.get("model", "yolox-l"),
            "foundation_checkpoint": config["checkpoint"],
            "foundation_sha256": config["checkpoint_sha256"],
            "dataset": config["dataset_name"],
            "dataset_selection_sha256": config["dataset_selection_sha256"],
            "available_methods": [item["id"] for item in conditions],
            "planned_seeds": list(seeds),
        }
        path = output / "study.json"
        if path.exists():
            previous = json.loads(path.read_text())
            previous.pop("research_question", None)
            if previous != study:
                raise MLXUserError(f"Existing study metadata differs at {path}")
        else:
            write_json_atomic(path, study)
