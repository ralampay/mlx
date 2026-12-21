"""Input protection and rollback for tracking artifact pairs."""
from __future__ import annotations

from collections.abc import Iterable
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from mlx.core.exceptions import MLXUserError
from .requests import TrackingRequest

if TYPE_CHECKING:
    from .protocols import TrackingWriter


def tracking_inputs(request: TrackingRequest) -> set[Path]:
    return {Path(value).expanduser().resolve() for value in (
        request.file_path, request.model_path, request.tracker_config,
        request.ground_truth, request.class_map,
    ) if value}


def session_outputs(directory: Path, *, replay: bool, metrics: bool,
                    writer: TrackingWriter | None = None) -> list[Path]:
    if writer is None:
        paths = [directory / "tracks.txt", directory / "tracks.jsonl"]
    else:
        paths = [writer.output_path]
        sidecar = getattr(writer, "class_aware_output_path", None)
        if sidecar is not None:
            paths.append(sidecar)
    if replay:
        paths.extend((directory / "replay.json", directory / "replay.html"))
    if metrics:
        paths.append(directory / "metrics.json")
    return paths


def protect_inputs(outputs: Iterable[Path], inputs: Iterable[Path | None]) -> None:
    protected = {path.resolve() for path in inputs if path is not None}
    seen = set()
    for path in outputs:
        target = path.resolve()
        if target in seen:
            raise MLXUserError(f"Tracking output paths must be distinct: {path}")
        seen.add(target)
        if target in protected:
            raise MLXUserError(f"Tracking output artifacts must not replace input files: {path}")


def temporary_path(target: Path) -> Path:
    return target.with_name(f".{target.name}.{uuid4().hex}.tmp")


@contextmanager
def publish_pair(first: Path, second: Path):
    """Both writers replace files atomically. Undo the first if the second fails."""
    if first.resolve() == second.resolve():
        raise MLXUserError("Tracking output paths must be distinct.")
    backup = temporary_path(first)
    previous = first.exists() or first.is_symlink()
    if previous:
        if first.is_dir():
            raise MLXUserError(f"Expected a tracking output file at '{first}'.")
        try:
            first.replace(backup)
        except OSError as exc:
            raise MLXUserError(f"Unable to back up '{first}': {exc}") from exc
    try:
        yield
    except BaseException as error:
        try:
            if previous:
                backup.replace(first)
            else:
                first.unlink(missing_ok=True)
        except OSError as exc:
            raise MLXUserError(
                f"Tracking publication failed ({error}). Unable to restore '{first}': "
                f"{exc}. Check for a backup at '{backup}'."
            ) from error
        raise
    if previous:
        try:
            backup.unlink()
        except OSError as exc:
            raise MLXUserError(f"Outputs saved but could not remove backup '{backup}': {exc}") from exc
