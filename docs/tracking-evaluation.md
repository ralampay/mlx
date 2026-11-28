# Tracking evaluation formats and commands

MLX supports class-agnostic and class-aware tracking evaluation. Both measure the
combined detector/tracker pipeline, not standalone detector mAP. These are MLX
metrics, not implementations of official dataset protocols or crowd-region rules.
See [architecture](../ARCHITECTURE.md) for ownership and
[tracking usage](../TRACKING.md) for video and dataset workflows.

## Choose an evaluation policy

- `--evaluation-mode class-agnostic` is the default. Matching uses box overlap and
  identities, ignoring classes. Existing MOT commands retain their behavior.
- `--evaluation-mode class-aware` requires `--ground-truth-format mlx-jsonl`.
  Predictions and ground truth must have the same class and sufficient overlap to
  match. An overlapping wrong-class prediction is a false positive in its predicted
  class and a miss in the annotated class.
- `--benchmark-iou` sets the minimum intersection-over-union (IoU), default `0.5`.
  Predicted IDs do not need to equal annotated IDs; evaluation measures consistency
  of their association over time.
- `--track-class-id` filters detections before tracking, not ground truth. For a
  targeted run, supply annotations for that same target population. Offline
  evaluation uses every saved prediction and rejects `--track-class-id`.

## Ground-truth JSONL v1

Use UTF-8, one JSON object per line, with no enclosing array. Blank lines are allowed.
Here are two different objects in the first frame:

```jsonl
{"schema_version":"mlx.tracking.ground-truth/v1","frame_id":1,"track_id":7,"class_id":1,"label":"person","bounding_box":{"x1":100,"y1":60,"x2":150,"y2":180}}
{"schema_version":"mlx.tracking.ground-truth/v1","frame_id":1,"track_id":8,"class_id":3,"label":"car","bounding_box":{"x1":200,"y1":80,"x2":300,"y2":160}}
```

| Field | Contract |
| --- | --- |
| `schema_version` | Exactly `mlx.tracking.ground-truth/v1`. |
| `frame_id` | Positive integer, starting at 1 in the evaluated sequence. |
| `track_id` | Positive integer identifying one object across frames; unique across classes within a sequence. |
| `class_id` | Nonnegative integer; an identity's annotated class cannot change. |
| `label` | Optional string or null, for display only. It never determines matching. |
| `bounding_box` | Exactly `x1`, `y1`, `x2`, `y2`: finite numeric pixel coordinates, top-left origin, positive width and height. |

Duplicate frame/track pairs, booleans in numeric fields, unsupported schema versions,
unknown fields, and nonfinite coordinates are rejected. Errors identify the file
and offending line. There is no confidence, ignore, or crowd-region field: every
row is evaluated. Do not put unsupported annotations into spare MOT columns.

An empty file represents no annotated objects, not zero frames. Runs supply the
processed frame count; manifests supply their selected-frame count; offline
commands require `--frame-count`. Rows beyond that duration are errors.

Predictions remain the existing `mlx.tracking.record/v1` records in `tracks.jsonl`,
including confidence. Only confirmed tracks observed in the current frame are
saved. Prediction classes may change; the corresponding per-class trajectories
and metrics reflect that change. Standard `tracks.txt` remains a class-free,
10-column MOT projection.

## Align class IDs

By default, annotation IDs must already mean the same classes as the detector's
training label IDs. MLX cannot infer that correspondence from optional labels.
When they differ, provide `--class-map class-map.json`:

```json
{"1":2,"3":0}
```

This maps annotated class `1` to detector class `2`, and annotated class `3` to
detector class `0`. It changes ground-truth IDs for evaluation/replay, not predictions
or saved annotations. Supply every annotated class, even if the detector predicts
none of it. Keys are canonical nonnegative integer strings; values are distinct
nonnegative integers. Missing keys, duplicate keys, and many-to-one mappings are
errors. Extra valid entries are allowed for maps shared by several sequences.
Class maps are rejected in class-agnostic mode.

## Live display and evaluation

Install the evaluation extra from the MLX checkout:

```bash
python -m pip install -e '.[tracking]'
```

Then run with an installed detector integration, a supported model, and annotations
for the exact video. Replace the placeholder paths and use a fresh output directory:

```bash
python -m mlx --mode track --action run \
  --provider libreyolo --model-path /path/to/detector.pt \
  --file-path /path/to/video.mp4 --device cpu \
  --tracker bytetrack \
  --ground-truth /path/to/gt.jsonl --ground-truth-format mlx-jsonl \
  --evaluation-mode class-aware --class-map /path/to/class-map.json \
  --output ./tracking-class-aware
```

Omit `--class-map` when IDs already align. Omitting `--no-display` opens the OpenCV
window on a GUI-capable system; `--format json` also disables that window. Predictions
are recorded during processing; metrics are computed after the complete video.
Pressing `q` or `Esc` saves partial predictions and replay but skips evaluation.
On an overwrite run, old metrics are removed so they cannot be mistaken for new ones.

For legacy MOT evaluation, use `--ground-truth /path/to/gt.txt` and omit the new
options. For class-agnostic evaluation of labeled JSONL, select its format while
leaving the evaluation mode at its default; omit any class map.

## Reevaluate saved predictions

This loads no detector, tracker, video, or GUI. `--frame-count` must include trailing
frames with no observations and match the evaluated sequence:

```bash
python -m mlx --mode track --action evaluate \
  --tracking-jsonl ./tracking-class-aware/tracks.jsonl \
  --ground-truth /path/to/gt.jsonl --ground-truth-format mlx-jsonl \
  --evaluation-mode class-aware --class-map /path/to/class-map.json \
  --frame-count 120 --output ./reevaluation
```

It writes `reevaluation/metrics.json`; it does not regenerate the original replay.
Add `--format json` to emit the same metrics schema on standard output.
Omit `--class-map` when unnecessary. Use `--overwrite` to explicitly replace existing
metrics. For Python callers, `EvaluateTracking(...).execute()` accepts explicit
paths, format/mode, frame count, and replaceable readers/writer. The older
`BenchmarkMOTTracking` API remains available.

## Prepared datasets

Existing version-1 manifests without new fields still use MOT ground truth.
For labeled annotations, add these fields to the existing sequence manifest:

```json
{"ground_truth":"gt.jsonl","ground_truth_format":"mlx-jsonl","class_map":"class-map.json"}
```

This is a fragment, not a complete manifest; retain media, geometry, FPS, sequence
identity, and `frame_indices`. Both paths are relative to and contained within the
sequence directory. `class_map` is optional. Ground-truth frame IDs refer to the
contiguous one-based evaluation frames, not original source-frame indices.

```bash
python -m mlx --mode track --action benchmark \
  --dataset /path/to/prepared-sequences \
  --provider libreyolo --model-path /path/to/detector.pt \
  --evaluation-mode class-aware --output ./dataset-evaluation
```

Every sequence supplies its annotation format. An explicit CLI format must agree
with every manifest; a CLI class map overrides sequence maps. Class-aware runs
reject any MOT-only sequence before inference. Class-agnostic runs can mix MOT
and JSONL sequences but cannot apply class maps. Existing dataset preparation
adapters keep producing their documented MOT annotations; they do not infer classes.

Each sequence retains normal tracking, metrics, and replay artifacts. Root
`summary.json` and `summary.csv` report pooled scores per sequence, not an average
across sequences. Class-aware batches also write `per_class.csv` with one row per
sequence/class. Annotation/mapping validation precedes detector construction.

## Read the results

Legacy evaluation keeps its flat `metrics.json`. Class-aware evaluation uses:

```text
schema_version: mlx.tracking.evaluation/v1
evaluation_mode: class-aware
iou_threshold: 0.5
class_map: effective annotation-to-detector ID mapping
pooled: frames, counts, MOTA, mean matched IoU, IDF1, precision, recall
per_class: ordered entries with class_id and the same metrics
```

Both result levels include matches, misses, false positives, and ID switches. Every
class occurring in annotations or predictions is included. Undefined scores are
`null`, rendered as a dash; they are not silently treated as perfect results.

**Pooled metrics** combine class-separated accumulators through the metrics library.
They are not equal-weight averages: if one class has nine correctly tracked
observations and another has one missed observation, pooled recall is `0.9`, not
`0.5`. Identity assignment is independent between classes and sequences. The
reported `frames` is the actual sequence duration, not duration times class count.

The CLI prints pooled and per-class tables. Replay retains mapped ground-truth class
IDs and original optional labels, and shows both metric levels. Replay remains
compatible with legacy class-free ground truth and flat metrics. These scores do
not establish compatibility with official MOTChallenge, nuScenes, or other benchmark
protocols; those require their own matching, preprocessing, and ignore rules.

## Organize a local collection with an archive

Keep one benchmark-ready dataset per directory, separate from raw or archived data:

```text
~/datasets/tracking/
├── README.md
├── preparation.json
├── MOT15/train/<sequence>/sequence.json
├── MOT16/train/<sequence>/sequence.json
├── MathWorks/evaluation/<sequence>/sequence.json
├── TUD-Campus/evaluation/<sequence>/sequence.json
├── TUD-Crossing/evaluation/<sequence>/sequence.json
├── CAVIAR/evaluation/<sequence>/sequence.json
└── tmp/                         # Preserved original downloads, sources, and preparation
```

This is the local collection layout, not a required inventory for MLX. Each ready
sequence contains independent media copies, `gt/gt.jsonl`, `class-map.json`, and
its relative-path manifest. Retained MOT ground truth and source annotations support
auditing. The collection README and `preparation.json` describe counts, source-specific
exclusions, and validation. These prepared sequences contain people only, labeled
class `0`; they are not multi-class annotated scenes merely because a detector was
trained on multiple classes.

**Pass a ready dataset directory, not `~/datasets/tracking` or `tmp`.** Discovery
is recursive and does not exclude directories named `tmp`; the archive contains
legacy manifests that must not enter the new benchmark. Put results outside the
collection so future discovery cannot mistake them for dataset inputs.

For a detector whose person class is `0`:

```bash
python -m mlx --mode track --action benchmark \
  --dataset "$HOME/datasets/tracking/MOT16" \
  --provider libreyolo --model-path /path/to/detector.pt \
  --device cpu --tracker bytetrack --track-class-id 0 \
  --evaluation-mode class-aware \
  --output "$HOME/datasets/tracking-results/MOT16-run-01"
```

Manifests select the JSONL format and the default `{"0":0}` class map. The default
benchmark path renders trajectories, saves annotated videos, and opens an OpenCV
window. Add `--no-display` for saved video without a window, or
`--real-time-results False` to disable both video rendering and display.

If the detector instead uses class `2` for person, create an override outside the
output directory and change both the prediction filter and the mapping:

```bash
printf '%s\n' '{"0":2}' > "$HOME/datasets/person-class-map.json"
python -m mlx --mode track --action benchmark \
  --dataset "$HOME/datasets/tracking/MOT16" \
  --provider libreyolo --model-path /path/to/detector.pt \
  --device cpu --tracker bytetrack --track-class-id 2 \
  --evaluation-mode class-aware --class-map "$HOME/datasets/person-class-map.json" \
  --output "$HOME/datasets/tracking-results/MOT16-person2-run-01"
```

Class IDs must come from the detector's actual training label mapping. Existing
MathWorks frame exclusions, CAVIAR annotation coverage, and shared footage between
benchmark editions remain documented in the collection README. Ground-truth
self-evaluation validates conversion only; run your detector/tracker to measure
its performance.
