"""Read-only checks shared by transfer execution and completed-run reuse."""

import json
from pathlib import Path

from mlx.core.artifacts import sha256_file
from mlx.core.exceptions import MLXUserError


def read_transfer_plan(path):
    from .adapter_baselines import read_artifact

    plan = read_artifact(path)
    if not isinstance(plan.get("output"), str) or not plan["output"].strip():
        raise MLXUserError(f"Provide an output directory in {path}")
    return plan


def verify_transfer_inputs(config):
    try:
        _verify(config)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise MLXUserError(f"Cannot verify transfer inputs. Check plan and snapshots: {exc}") from exc


def _verify(config):
    if sha256_file(config["checkpoint"]) != config["checkpoint_sha256"]:
        raise MLXUserError("Foundation snapshot changed")
    manifest = json.loads((Path(config["dataset"]) / "manifest.json").read_text())
    if manifest["selection_sha256"] != config["dataset_selection_sha256"]:
        raise MLXUserError("Dataset split manifest changed")
    for name, digest in config["dataset_files"].items():
        if sha256_file(Path(config["dataset"]) / name) != digest:
            raise MLXUserError(f"Dataset file changed: {name}")
    for source in config["sources"].values():
        for name, digest in source["files"].items():
            if sha256_file(Path(source["snapshot"]) / name) != digest:
                raise MLXUserError(f"Source snapshot changed: {name}")
    if config.get("baseline"):
        for name, digest in config["baseline"]["files"].items():
            if sha256_file(Path(config["baseline"]["root"]) / name) != digest:
                raise MLXUserError(f"Baseline artifact changed: {name}")
