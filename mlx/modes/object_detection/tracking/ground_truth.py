"""Versioned annotations and class mapping, independent of inference and scoring."""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, NamedTuple

from mlx.core.exceptions import MLXUserError
from mlx.modes.object_detection.tracking.models import BoundingBox
from mlx.modes.object_detection.tracking.mot import MOTRecord, read_mot_file

GROUND_TRUTH_SCHEMA_VERSION = "mlx.tracking.ground-truth/v1"


@dataclass(frozen=True, slots=True)
class TrackingGroundTruthRecord:
    frame_id: int
    track_id: int
    class_id: int | None
    bounding_box: BoundingBox
    label: str | None = None
    confidence: float = 1.0

    def to_mot_record(self) -> MOTRecord:
        box = self.bounding_box
        return MOTRecord(self.frame_id, self.track_id, box.x1, box.y1, box.width, box.height, self.confidence)


def read_tracking_ground_truth(path: Path, format: str = "mot") -> tuple[TrackingGroundTruthRecord, ...]:
    if format == "mot":
        return tuple(
            TrackingGroundTruthRecord(r.frame_id, r.track_id, None,
                                      BoundingBox(r.left, r.top, r.left + r.width, r.top + r.height),
                                      confidence=r.confidence)
            for r in read_mot_file(path, ground_truth=True)
        )
    if format != "mlx-jsonl":
        raise MLXUserError(f"Unsupported ground-truth format {format!r}; use mot or mlx-jsonl.")
    records, seen, classes = [], set(), {}
    try:
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    record = _parse_ground_truth_record(line)
                    key = (record.frame_id, record.track_id)
                    if key in seen:
                        raise ValueError(f"Duplicate frame/track pair {key}.")
                    identity, category = record.track_id, record.class_id
                    if identity in classes and classes[identity] != category:
                        raise ValueError(f"Ground-truth track {identity} changes class.")
                    seen.add(key)
                    classes[identity] = category
                    records.append(record)
                except (ValueError, TypeError, KeyError) as exc:
                    raise MLXUserError(f"Invalid ground truth '{path}', line {number}: {exc}") from exc
    except (OSError, UnicodeError) as exc:
        raise MLXUserError(f"Unable to read ground truth '{path}': {exc}") from exc
    return tuple(records)


def _parse_ground_truth_record(line: str) -> TrackingGroundTruthRecord:
    row = json.loads(line)
    if not isinstance(row, dict) or row.get("schema_version") != GROUND_TRUTH_SCHEMA_VERSION:
        raise ValueError(f"Expected schema_version {GROUND_TRUTH_SCHEMA_VERSION!r}.")
    allowed = {"schema_version", "frame_id", "track_id", "class_id", "label", "bounding_box"}
    if row.keys() - allowed:
        raise ValueError(f"Unsupported fields: {sorted(row.keys() - allowed)}.")
    for field, minimum in (("frame_id", 1), ("track_id", 1), ("class_id", 0)):
        if type(row[field]) is not int or row[field] < minimum:
            raise ValueError(f"{field} must be an integer >= {minimum}.")
    label = row.get("label")
    if label is not None and not isinstance(label, str):
        raise ValueError("label must be a string or null.")
    raw_box = row["bounding_box"]
    if not isinstance(raw_box, dict) or set(raw_box) != {"x1", "y1", "x2", "y2"}:
        raise ValueError("bounding_box requires x1, y1, x2, y2.")
    if any(type(value) not in (int, float) for value in raw_box.values()):
        raise ValueError("Box coordinates must be numbers, not strings or booleans.")
    box = BoundingBox(**raw_box)
    if box.area <= 0:
        raise ValueError("Bounding box must have positive area.")
    return TrackingGroundTruthRecord(row["frame_id"], row["track_id"], row["class_id"], box, label)


def read_class_map(path: Path) -> dict[int, int]:
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate class-map key {key!r}.")
            result[key] = value
        return result

    try:
        raw = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
        if not isinstance(raw, dict):
            raise ValueError("Expected a JSON object mapping ground-truth IDs to detector IDs.")
        mapping = {}
        for key, value in raw.items():
            if not key.isascii() or not key.isdecimal() or str(int(key)) != key:
                raise ValueError(f"Invalid ground-truth class ID {key!r}.")
            if type(value) is not int or value < 0:
                raise ValueError(f"Mapped class ID for {key} must be a nonnegative integer.")
            mapping[int(key)] = value
        if len(set(mapping.values())) != len(mapping):
            raise ValueError("Class-map destination IDs must be distinct.")
        return mapping
    except (OSError, UnicodeError, ValueError, TypeError) as exc:
        raise MLXUserError(f"Invalid class map '{path}': {exc}") from exc


def validate_evaluation_options(mode: str, format: str, class_map_path: Path | None = None) -> None:
    if mode not in {"class-agnostic", "class-aware"}:
        raise MLXUserError("Evaluation mode must be class-agnostic or class-aware.")
    if format not in {"mot", "mlx-jsonl"}:
        raise MLXUserError("Ground-truth format must be mot or mlx-jsonl.")
    if mode == "class-aware" and format != "mlx-jsonl":
        raise MLXUserError("Class-aware evaluation requires --ground-truth-format mlx-jsonl.")
    if class_map_path is not None and mode != "class-aware":
        raise MLXUserError("--class-map requires class-aware evaluation.")


class PreparedTrackingGroundTruth(NamedTuple):
    records: tuple[TrackingGroundTruthRecord, ...]
    mapping: Mapping[int, int]


def prepare_tracking_ground_truth(
    path: Path, *, format: str = "mot", mode: str = "class-agnostic",
    class_map_path: Path | None = None, frame_count: int | None = None,
) -> PreparedTrackingGroundTruth:
    validate_evaluation_options(mode, format, class_map_path)
    records = read_tracking_ground_truth(path, format)
    if format == "mot" and not records:
        raise MLXUserError(f"Ground-truth MOT file contains no evaluable rows: {path}")
    if frame_count is not None:
        validate_frame_count(frame_count)
        validate_frame_range(records, frame_count, "Ground truth")
    mapping = read_class_map(class_map_path) if class_map_path is not None else {
        r.class_id: r.class_id for r in records if r.class_id is not None
    }
    if mode == "class-aware":
        missing = {r.class_id for r in records} - mapping.keys()
        if missing:
            raise MLXUserError(f"Class map '{class_map_path}' is missing ground-truth classes {sorted(missing)}.")
        records = tuple(replace(r, class_id=mapping[r.class_id]) for r in records)
    return PreparedTrackingGroundTruth(records, MappingProxyType(mapping))


def validate_frame_count(frame_count: int) -> None:
    if type(frame_count) is not int or frame_count < 1:
        raise MLXUserError("Evaluation requires a positive integer --frame-count.")


def validate_frame_range(records, frame_count: int, description: str) -> None:
    last = max((r.frame_id for r in records), default=0)
    if last > frame_count:
        raise MLXUserError(f"{description} contains frame {last}, beyond frame count {frame_count}. Check that the files match.")
