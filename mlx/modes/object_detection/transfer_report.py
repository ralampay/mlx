"""Paired transfer statistics and complete, non-cherry-picked qualitative comparisons."""

from collections import defaultdict
from itertools import combinations
import html
import json
from pathlib import Path
from statistics import mean

from mlx.core.artifacts import write_json_atomic, write_csv, sha256_file
from mlx.core.paired_superiority import AnalyzePairedSuperiority, holm_adjust
from mlx.modes.object_detection.zero_shot.gallery import GenerateTransferGallery
from mlx.modes.object_detection.zero_shot.scoring import ScoreTransferPredictions
from mlx.modes.object_detection.adapter_report import _summary
from mlx.core.exceptions import MLXUserError


class GenerateTaxonomyTransferReport:
    def __init__(self, output, dataset, *, baseline=None, gallery=True):
        self.output, self.dataset = Path(output), Path(dataset)
        self.baseline = Path(baseline) if baseline else None
        self.gallery = gallery

    def execute(self):
        ground_truth = json.loads((self.dataset / "test.json").read_text())
        manifest = json.loads((self.dataset / "manifest.json").read_text())
        name = manifest.get("dataset", self.dataset.name)
        images = [
            {
                **item,
                "path": str(self.dataset / "images" / "test" / item["file_name"]),
                "group": item.get("group", "all"),
                "sequence": item.get("sequence", "unknown"),
            }
            for item in ground_truth["images"]
        ]
        dataset = {"name": name, "annotations": str(self.dataset / "test.json"), "images": images}
        rows, models = [], []
        boxes = defaultdict(lambda: defaultdict(list))
        for annotation in ground_truth["annotations"]:
            boxes[annotation["image_id"]]["Ground truth"].append(
                [*annotation["bbox"], annotation["category_id"], 1.0, 0]
            )
        paths = sorted(self.output.glob("*/seed-*/predictions.json"))
        if self.baseline:
            paths += sorted(self.baseline.glob("*/seed-*/predictions.json"))
        known = set()
        for path in paths:
            run = path.parent
            method, seed = run.parent.name, int(run.name.removeprefix("seed-"))
            identifier = f"{method}/seed-{seed}"
            if identifier in known:
                raise MLXUserError(f"Duplicate comparison condition: {identifier}")
            known.add(identifier)
            metrics = json.loads((run / "metrics.json").read_text())
            if metrics.get("status") != "completed":
                continue
            scores_path = run / "scores.json"
            if self.baseline and run.is_relative_to(self.baseline) and not scores_path.exists():
                raise MLXUserError(f"Baseline has no cached scores: {run}")
            scores = (
                json.loads(scores_path.read_text())
                if scores_path.exists()
                else ScoreTransferPredictions(dataset, path, run).execute()
            )
            inference = json.loads((run / "inference.json").read_text())
            rows.append(
                {
                    **metrics,
                    "method": method,
                    "seed": seed,
                    **scores["all"],
                    "end_to_end_inference_ms": inference["mean_end_to_end_ms"],
                }
            )
            checkpoint = run / "adapter" / "checkpoint.pt"
            if not checkpoint.exists():
                checkpoint = Path(
                    metrics.get("export_checkpoint_path") or metrics["selected_checkpoint_path"]
                )
            models.append(
                {
                    "id": identifier,
                    "method": method,
                    "seed": seed,
                    "checkpoint": str(checkpoint),
                    "sha256": sha256_file(checkpoint),
                }
            )
            if self.gallery:
                for prediction in json.loads(path.read_text()):
                    if prediction["score"] >= 0.25:
                        boxes[prediction["image_id"]][identifier].append(
                            [*prediction["bbox"], prediction["category_id"], prediction["score"], 0]
                        )
        aggregate = self.output / "aggregate"
        write_json_atomic(aggregate / "transfer-results.json", rows)
        write_csv(
            aggregate / "transfer-results.csv", rows, fieldnames=sorted({k for row in rows for k in row})
        )
        planned = set()
        for root in (self.output, self.baseline):
            if root and (root / "study.json").is_file():
                study = json.loads((root / "study.json").read_text())
                planned.update(
                    (method, seed) for method in study["available_methods"] for seed in study["planned_seeds"]
                )
        completed = {(row["method"], row["seed"]) for row in rows}
        comparisons = self._combined_report(
            rows,
            aggregate,
            complete=bool(planned) and completed == planned,
            combined=self.baseline is not None,
        )
        write_json_atomic(self.output / "models" / "manifest.json", models)
        if not self.gallery:
            return {
                "completed_runs": len(rows),
                "test_images": len(images),
                "gallery": "deferred; predictions saved",
            }
        names = {c["id"]: c["name"] for c in ground_truth["categories"]}
        gallery = self.output / "gallery"
        directory = gallery / "images"
        directory.mkdir(parents=True, exist_ok=True)
        links = []
        representatives = {}
        for model in sorted(models, key=lambda m: (m["seed"], m["method"])):
            representatives.setdefault(model["method"], model["id"])
        panels = ["Ground truth", *list(representatives.values())[:3]]
        for item in images:
            GenerateTransferGallery._image_page(
                directory, item, boxes[item["id"]], names, models, panel_labels=panels
            )
            links.append(
                f'<a href="images/{item["id"]}.html"><img loading="lazy" width="400" src="images/{item["id"]}-comparison.jpg">{html.escape(item["file_name"])}</a>'
            )
        summary = (aggregate / "summary.md").read_text() if (aggregate / "summary.md").exists() else ""
        title = html.escape(name)
        (gallery / "index.html").write_text(
            f'<!doctype html><meta charset="utf-8"><h1>{title} test images</h1>'
            "<p>" + html.escape(" / ".join(panels)) + ". Confidence threshold 0.25.</p>" + "\n".join(links)
        )
        (aggregate / "index.html").write_text(
            f'<!doctype html><meta charset="utf-8"><h1>{title} transfer</h1>'
            '<a href="../gallery/index.html">All images</a> · <a href="transfer-results.csv">Detailed metrics</a>'
            "<pre>"
            + html.escape(summary)
            + "</pre><h2>Seed-paired comparisons</h2><pre>"
            + html.escape(json.dumps(comparisons, indent=2))
            + "</pre>"
        )
        return {"completed_runs": len(rows), "test_images": len(images)}

    @staticmethod
    def _combined_report(rows, aggregate, *, complete, combined=True):
        grouped = defaultdict(list)
        for row in rows:
            grouped[row["method"]].append(row)
        pairs = list(combinations(sorted(grouped), 2))
        paired = {}
        for candidate, baseline in pairs:
            a = {row["seed"]: row for row in grouped[candidate]}
            b = {row["seed"]: row for row in grouped[baseline]}
            seeds = sorted(a.keys() & b.keys())
            if len(seeds) >= 2:
                paired[f"{candidate}_minus_{baseline}"] = AnalyzePairedSuperiority(
                    [a[s]["mAP50_95"] for s in seeds], [b[s]["mAP50_95"] for s in seeds]
                ).execute()
        if complete and len(paired) == len(pairs):
            for value, p in zip(paired.values(), holm_adjust(value["p"] for value in paired.values())):
                value["holm_adjusted_p"] = p
        write_json_atomic(aggregate / "paired-superiority.json", paired)
        if not combined:
            return paired
        metrics = (
            "mAP50",
            "mAP50_95",
            "precision",
            "recall",
            "training_seconds",
            "peak_cuda_memory_mb",
            "end_to_end_inference_ms",
        )
        summaries = {
            method: {key: _summary([row[key] for row in runs]) for key in metrics}
            for method, runs in grouped.items()
        }
        write_json_atomic(
            aggregate / "results.json",
            {
                "runs": rows,
                "method_summaries": summaries,
                "paired_differences": paired,
                "evaluation": "cached-prediction COCO; AP in [0,1]",
            },
        )
        write_csv(aggregate / "results.csv", rows, fieldnames=sorted({key for row in rows for key in row}))
        lines = [
            "# Transfer results",
            "",
            f"Completed runs: {len(rows)}.",
            "",
            "| Condition | Seeds | mAP50 | mAP50–95 ± SD | Trainable M | Training min | CUDA MiB | End-to-end ms |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for method in sorted(summaries):
            runs, summary = grouped[method], summaries[method]
            ap = summary["mAP50_95"]
            lines.append(
                f"| {method} | {len(runs)} | {summary['mAP50']['mean'] * 100:.2f} | {ap['mean'] * 100:.2f} ± {ap['standard_deviation'] * 100:.2f} | "
                f"{mean(r['trainable_params'] for r in runs) / 1e6:.3f} | {summary['training_seconds']['mean'] / 60:.2f} | "
                f"{summary['peak_cuda_memory_mb']['mean']:.1f} | {summary['end_to_end_inference_ms']['mean']:.2f} |"
            )
        lines += [
            "",
            "The table uses cached-prediction COCO evaluation.",
            "Paired comparisons use shared seeds. Holm adjustment requires the complete declared run matrix.",
        ]
        (aggregate / "summary.md").write_text("\n".join(lines) + "\n")
        return paired
