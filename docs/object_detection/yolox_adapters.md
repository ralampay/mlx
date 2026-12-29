# Object-detection adapters

MLX owns adapter implementations, registration, injection and serialization under
`mlx.modes.object_detection.feature_adapters`. Detector-specific placement and
checkpoint reconstruction live at the LibreYOLO integration boundary. See
[adapter ownership](adapter-ownership.md) and [architecture](../../ARCHITECTURE.md).

Adapter workflows accept explicit checkpoint, dataset and output paths. Use the CLI or call the commands directly from Python.

## Prepare and verify inputs

Verify a compatible foundation checkpoint without supplying training paths:

```bash
python -m mlx --mode object-detection --action adapter-verify \
  --model yolox-l --checkpoint /path/to/foundation.pt
```

To verify injection on YOLOX or LibreYOLO26 without training, see the
[DRAX residual fusion guide](drax-residual-fusion.md#verify-injection-without-training).
The training workflows below are YOLOX-specific.

The dataset-specific DAWN converter remains available:

```bash
python -m mlx --mode object-detection --action adapter-prepare \
  --dataset /path/to/dawn/original --output /path/to/dawn/processed --seed 42
```

For other prepared datasets, supply a directory containing `manifest.json`,
`data.yaml`, and train/val/test image and label directories. The manifest's class
order must agree with the YAML and, for same-taxonomy training, the foundation.
Taxonomy transfer uses the separate transfer workflow and explicit head-reset policy.

## Train adapters

Choose methods, seeds and training settings for your workload:

```bash
python -m mlx --mode object-detection --action adapter-experiment \
  --model yolox-l --checkpoint /path/to/foundation.pt \
  --dataset /path/to/prepared-data --output /path/to/results \
  --methods lora --experiment-seeds 42 --epochs 12 --batch-size 1 --device cuda
```

`adapter-calibrate` accepts the same explicit input paths. Supported adapter names
come from the feature-adapter registry. `frozen`, `head-only` and `full-finetune`
are training strategies. Adapter rank, reduction, alpha and placement remain
explicit options. Existing initialization defaults and checkpoint formats are preserved.

Completed compatible runs can be reused; incompatible configuration or provenance
must use a separate output directory. `--baseline-study` selects an explicit compatible
baseline. Model selection uses validation metrics, not test metrics.

## Reports and inference

Generate a report from completed runs without the training dataset or checkpoint:

```bash
python -m mlx --mode object-detection --action adapter-report \
  --output /path/to/results --comparison-method lora
```

The existing weather-slice analysis is specialized to DAWN-style filenames.
`adapter-slice-predict` requires explicit checkpoint, dataset and output paths.
After prediction caching, `adapter-slice-report` requires only `--output`; it reads
cached ground truth and predictions without reopening the foundation or dataset.

Adapter-only checkpoints can be loaded with a compatible foundation and `--adapter`.
Self-contained exported adapter detectors load through `--model-path` without a
separate foundation. See [adapter ownership](adapter-ownership.md) for Python export
and loading commands, and [residual fusion](drax-residual-fusion.md) for that adapter's
configuration and reconstruction contract.

## Queued taxonomy transfer

Run `python -m scripts.experiments.transfer --config plan.json` from the checkout root on a POSIX host with CUDA and `nvidia-smi`. Use `--resume` to continue
after checking the previous status. Keep the following fields in the JSON plan.

- Provide an existing, dedicated `output` directory, prepared `dataset`, foundation
  `checkpoint` and `model`. Use stable paths across restarts.
- Record `checkpoint_sha256`, the manifest's `dataset_selection_sha256` (copied from
  `selection_sha256`), `dataset_files` mapping relative names to SHA-256 digests,
  and `sources` from `SnapshotRepositories.execute()`.
- Supply `methods`, unique integer `seeds`, `epochs`, `image_size`, `device`, `amp`,
  `lr`, `rank`, `reduction`, `target`, `effective_batch_size`, `head_policy`
  (`reset-classifiers`) and `train_head` (true). Optional `conditions` entries
  specify `id`, `method`, `rank` and `alpha` for distinct variants.
- Optional `required_physical_batch` must divide the effective batch. To reuse
  compatible baseline runs, pass the receipt from `VerifyTransferBaseline.execute()`
  as `baseline`. Keep the original artifacts available and read-only.
- `comparison_method` selects the reference for the training summary, defaulting
  to the first condition. Cached prediction reports compare all condition pairs.
  Set `report_gallery` to false to skip image rendering.

For multiple datasets, run `python -m scripts.experiments.transfer_suite --config suite.json`.
Supply `output` and ordered `studies` entries with `dataset`, `config`
and `runs`. Place each plan in its own output directory. The suite stops on failure
and checks completed artifacts before reusing them on explicit resume.
