"""Adapter dataset views using existing, authoritative annotations."""

from collections import defaultdict
import json
import os
from pathlib import Path

import yaml

from mlx.core.artifacts import sha256_file, write_json_atomic
from mlx.core.exceptions import MLXUserError


class PrepareRemoteAdapterDataset:
    """Create a non-destructive adapter view; images and labels stay in their dataset."""

    def __init__(self, source, destination):
        self.source, self.destination = Path(source).resolve(), Path(destination).resolve()

    def execute(self):
        source, target = self.source, self.destination
        source_manifest = source / "manifest.json"
        original = json.loads(source_manifest.read_text())
        if target.exists():
            manifest = json.loads((target / "manifest.json").read_text())
            if manifest.get("source_manifest_sha256") != sha256_file(source_manifest):
                raise MLXUserError(f"Prepared remote dataset source changed: {source}")
            for filename, digest in manifest["source_receipts"].items():
                if sha256_file(source / filename) != digest:
                    raise MLXUserError(f"Prepared remote dataset file changed: {source / filename}")
            return manifest
        names = original["class_names"]
        records = []
        annotations = {}
        maximum = 0
        receipts = {"manifest.json": sha256_file(source_manifest)}
        members = {(m["split"], m["image"]): m for m in original["members"]}
        for split in ("train", "val", "test"):
            path = source / f"instances_{split}.json"
            coco = json.loads(path.read_text())
            receipts[path.name] = sha256_file(path)
            if {c["id"]: c["name"] for c in coco["categories"]} != dict(enumerate(names)):
                raise MLXUserError(f"COCO class order mismatch: {path}")
            boxes = defaultdict(list)
            for annotation in coco["annotations"]:
                boxes[annotation["image_id"]].append([annotation["category_id"], *annotation["bbox"]])
            for image in coco["images"]:
                name = image["file_name"]
                if Path(name).name != name:
                    raise MLXUserError(f"Expected flat prepared image filename: {name}")
                member = members[(split, name)]
                image_path = source / "images" / split / name
                label_path = source / "labels" / split / (Path(name).stem + ".txt")
                if not label_path.is_file():
                    raise MLXUserError(f"Missing prepared labels: {label_path}")
                if sha256_file(image_path) != member["sha256"]:
                    raise MLXUserError(f"Image checksum mismatch: {image_path}")
                receipts[str(image_path.relative_to(source))] = member["sha256"]
                receipts[str(label_path.relative_to(source))] = sha256_file(label_path)
                maximum = max(maximum, len(boxes[image["id"]]))
                records.append(
                    {
                        "stem": Path(name).stem,
                        "split": split,
                        "size": [image["width"], image["height"]],
                        "boxes": boxes[image["id"]],
                        "pixel_sha256": member["pixel_sha256"],
                        "scene": member.get("scene"),
                    }
                )
            annotations[split] = coco
        target.mkdir(parents=True)
        # Individual links allow the existing snapshot validator to hash every file.
        for split, coco in annotations.items():
            for kind in ("images", "labels"):
                (target / kind / split).mkdir(parents=True)
            for image in coco["images"]:
                name = image["file_name"]
                for kind, filename in (("images", name), ("labels", Path(name).stem + ".txt")):
                    link = target / kind / split / filename
                    original_path = source / kind / split / filename
                    link.symlink_to(os.path.relpath(original_path, link.parent))
            write_json_atomic(target / f"{split}.json", coco)
        (target / "data.yaml").write_text(
            yaml.safe_dump(
                {
                    "path": str(target),
                    "train": "images/train",
                    "val": "images/val",
                    "test": "images/test",
                    "nc": len(names),
                    "names": names,
                }
            )
        )
        manifest = {
            "dataset": original["dataset"],
            "classes": names,
            "splits": original["splits"],
            "selected_images": records,
            "selection_sha256": sha256_file(source_manifest),
            "source_manifest_sha256": sha256_file(source_manifest),
            "source": str(source),
            "source_receipts": receipts,
            "max_labels": max(50, maximum),
            "split_policy": original["split_policy"],
            "overlap": {
                key: original.get(key)
                for key in ("cross_split_exact_duplicates", "cross_split_source_scenes")
            },
            "limitations": [
                "Original splits and documented cross-split overlap are preserved.",
                "Standard YOLOX preprocessing filters boxes no larger than one resized pixel; label capacity does not remove this geometric filter.",
                "Primary COCO AP uses maxDets=100.",
            ],
        }
        write_json_atomic(target / "manifest.json", manifest)
        return manifest
