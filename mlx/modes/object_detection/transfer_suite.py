"""Run an ordered collection of configured dataset transfers."""

import json
from pathlib import Path

from mlx.core.artifacts import write_csv, write_json_atomic
from mlx.core.exceptions import MLXUserError
from .adapter_queue import ReuseCompletedTransferStudy
from .queue_lock import queue_lock
from .transfer_inputs import read_transfer_plan


class RunTransferSuite:
    def __init__(self, configuration, *, resume=False, study_runner=ReuseCompletedTransferStudy):
        self.configuration, self.resume = Path(configuration), resume
        self.study_runner = study_runner

    def execute(self):
        config = read_transfer_plan(self.configuration)
        output = Path(config["output"])
        studies = config.get("studies")
        if (
            not isinstance(studies, list)
            or not studies
            or any(
                not isinstance(item, dict)
                or not item.get("dataset")
                or not item.get("config")
                or type(item.get("runs")) is not int
                or item["runs"] < 1
                for item in studies
            )
        ):
            raise MLXUserError("Provide studies with a dataset, config path and positive run count")
        total = sum(item["runs"] for item in studies)
        if config.get("total_runs", total) != total:
            raise MLXUserError("Transfer suite total_runs differs from the sum of child runs")
        config = {**config, "total_runs": total}
        with queue_lock(output / "pilot.lock"):
            return self._run(config, output)

    def _run(self, config, output):
        if (output / "status.json").exists() and not self.resume:
            raise MLXUserError("Existing transfer suite requires explicit --resume")
        completed = 0
        try:
            for study in config["studies"]:
                write_json_atomic(
                    output / "status.json",
                    {
                        "status": "running",
                        "dataset": study["dataset"],
                        "completed_runs": completed,
                        "total_runs": config["total_runs"],
                        "child_status": str(Path(study["config"]).parent / "status.json"),
                    },
                )
                self.study_runner(study["config"], resume=self.resume).execute()
                completed += study["runs"]
                self._aggregate(config)
            write_json_atomic(
                output / "status.json",
                {"status": "completed", "completed_runs": completed, "total_runs": config["total_runs"]},
            )
        except Exception as exc:
            write_json_atomic(
                output / "status.json", {"status": "failed", "completed_runs": completed, "error": str(exc)}
            )
            raise

    @staticmethod
    def _aggregate(config):
        rows = []
        for study in config["studies"]:
            path = Path(study["config"]).parent / "aggregate" / "transfer-results.json"
            if path.exists():
                rows.extend({**row, "dataset_id": study["dataset"]} for row in json.loads(path.read_text()))
        destination = Path(config["output"]) / "aggregate"
        write_json_atomic(
            destination / "results.json", {"runs": rows, "interpretation": config.get("interpretation", "")}
        )
        write_csv(destination / "results.csv", rows, fieldnames=sorted({key for row in rows for key in row}))
