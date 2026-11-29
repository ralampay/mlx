# Build an external Kalman filter plugin for MLX

## Objectives

By the end of this guide, you will be able to:

- Explain how this tracker matches detections and preserves identities across frames.
- Build an external plugin with algorithm code separated from MLX input/output conversion.
- Install and load the plugin, configure it, and verify its behavior with synthetic tests.
- Run tracking from Python or the CLI and distinguish observed tracks from predictions.
- Reset sessions safely and recognize the algorithm's limitations.
- Evaluate class-labeled annotations and interpret per-class and pooled tracking scores.

## Theory

### Detections, tracks, and observations

A **detection** describes an object found in one image (a **frame**). Its **bounding
box** uses pixel coordinates `xyxy = (left, top, right, bottom)`. A **class ID** says
what kind of object it is; a **label** is the readable name. **Confidence** is the
detector's score, between 0 and 1 here, not a guarantee that the detection is correct.
A **track ID** instead identifies one object across frames: two cars share a class
but should have different track IDs. An **observation** is a detection accepted by
the tracker; a predicted position during a missed detection is not a new observation.

### MLX and plugin responsibilities

A **plugin** is a separately installed class that MLX loads by `module:ClassName`.
A **contract** describes the inputs and outputs the class must support. Here that
means `update(*, frame_index, detections, frame=None)` and `reset()`. The
**boundary** is where the plugin translates MLX values into algorithm-owned values
and back. Keeping that conversion separate lets the algorithm change independently.

```mermaid
flowchart LR
    Workflow["MLX workflow"] -->|"Frame index, detections, optional image"| Plugin["External plugin boundary"]
    Plugin -->|"Validated observations"| Algorithm["Algorithm and track state"]
    Algorithm -->|"Track snapshots"| Plugin
    Plugin -->|"TrackingFrameResult"| Workflow
    Workflow -->|"Observed confirmed tracks"| Output["MLX output writers"]
```

*MLX coordinates frames and writes results; the plugin owns tracking state.* The
algorithm returns **snapshots**, values that cannot be changed after creation.
`TrackingFrameResult` groups those snapshots for a frame. Output writers save only
confirmed tracks observed in that frame, not positions predicted during a miss.

A **session** is one independent tracking run. Its frame index advances once per
frame, including empty frames; these examples start at 1 and assume equal time
intervals. `reset()` clears track state and restarts IDs for another session. A
failed update may already have changed state, so reset before reusing the tracker.
The caller owns images and other resources; resetting a plugin does not close a
camera or an output file.

### Motion prediction and correction

A Kalman filter repeats two steps: **predict** where the object should be in the
next frame, then **correct** that prediction if a matching detection arrives.
It keeps both an estimated box and a measure of how uncertain that estimate is.

#### Terms and definitions

- **Kalman filter:** an estimator that combines a motion prediction with a noisy
  observation, weighting each according to its uncertainty.
- **State (`x`):** the eight numbers the filter remembers:
  `[cx, cy, width, height, vx, vy, vwidth, vheight]`.
- **Center and size:** `cx` and `cy` locate the box center; `width` and `height`
  describe its size, all in pixels. To convert to `xyxy`, subtract half the size
  for the left/top edges and add half the size for the right/bottom edges.
- **Velocity:** change per frame. `vx` and `vy` move the center; `vwidth` and
  `vheight` change the size. They are measured in pixels per frame.
- **Constant-velocity model:** assume those velocities stay the same during a
  prediction. With one frame between updates (`dt = 1`), add each velocity to
  its corresponding position or size. Later corrections can change velocities.
- **Measurement (`z`):** the detector's observed `[cx, cy, width, height]`.
  The detector does not directly measure velocity.
- **Prediction:** advance the state and its uncertainty before seeing the next
  observation: `x_pred = F @ x`, `P_pred = F @ P @ F.T + Q`.
- **Transition matrix (`F`):** the 8-by-8 matrix that performs that motion step.
- **Measurement matrix (`H`):** the 4-by-8 matrix that selects center and size
  from the state, allowing a prediction to be compared with a measurement.
- **Residual:** measurement minus predicted measurement,
  `residual = z - H @ x_pred`. A positive horizontal residual means the detector
  placed the center farther right than the prediction.
- **Covariance (`P`):** an 8-by-8 matrix describing state uncertainty. Diagonal
  entries are variances (larger means less certain); off-diagonal entries describe
  how errors in different state values vary together. It is not detector confidence.
- **Process noise (`Q`):** covariance added during prediction to allow for errors
  in the constant-velocity assumption, such as an object accelerating.
- **Measurement noise (`R`):** covariance describing detection errors. Larger
  measurement variance generally gives that measurement less influence.
- **Residual covariance (`S`):** uncertainty in the residual,
  `S = H @ P_pred @ H.T + R`. The implementation calls this `innovation`.
- **Kalman gain (`K`):** the 8-by-4 matrix that determines how much the residual
  changes each state value. It depends on predicted and measurement uncertainty.
- **Correction:** apply a matched measurement:
  `x_corrected = x_pred + K @ residual`, then update covariance. This can adjust
  velocity as well as geometry because their errors become correlated.
- **Transpose (`.T`, or superscript `ᵀ`):** swap a matrix's rows and columns.
  Python's `@` operator means matrix multiplication, not elementwise multiplication.
- **Joseph covariance update:** a numerically stable form of the correction's
  uncertainty update: with `A = I - K @ H`,
  `P_corrected = A @ P_pred @ A.T + K @ R @ K.T`.
  `I` is the identity matrix, which leaves a vector unchanged when multiplying it.

This guide fixes `Q` and `R`; detector confidence does not change them.

#### Python class used by the examples

All three examples use the complete **`BoxFilter` class** defined in
[Step 3, File 7: `components/kalman.py`](#file-srccustom_trackingcomponentskalmanpy).
Its `predict()` method advances one frame, `update(box)` corrects with an `xyxy`
measurement, and `box()` returns the current `xyxy` estimate. The attributes
`x`, `p`, `f`, `h`, `q`, and `r` correspond to the symbols above.

To run these snippets, first create and install the external project using
Steps 1–4 below, then run each block in Python in that environment. Each block
starts with a fresh filter and includes its imports. Only NumPy and that
`BoxFilter` implementation are needed for these calculations; no detector, GPU,
or MLX tracking session is needed. We set `vx` explicitly to demonstrate known
motion; a newly created `BoxFilter` otherwise starts with zero velocities and
learns them through corrections.

#### Example 1: Predict the next box

Start with center `(20, 30)`, size `(10, 8)`, and horizontal velocity `2`.
The initial `xyxy` box is `(15, 26, 25, 34)`. After one frame, the center is
`(22, 30)`, and the predicted box is `(17, 26, 27, 34)`.

```python
from custom_tracking.components.kalman import BoxFilter

motion = BoxFilter((15, 26, 25, 34))
motion.x[4] = 2.0  # vx; all other velocities remain zero.

predicted_box = motion.predict()
print(predicted_box)                 # (17.0, 26.0, 27.0, 34.0)
print(motion.x[:4].tolist())         # [22.0, 30.0, 10.0, 8.0]
```

Inside `predict()`, `F` adds velocity to geometry and `Q` adds motion uncertainty.
A prediction is an estimate, not evidence that the detector saw the object.

#### Example 2: Correct with a matched detection

Now suppose the detector reports center `(23, 30)` with the same size, giving
`xyxy = (18, 26, 28, 34)`. The predicted horizontal center was `22`, so the
horizontal residual is `23 - 22 = 1` pixel. Assume association has already decided
that this detection belongs to this track.

```python
from custom_tracking.components.kalman import BoxFilter

motion = BoxFilter((15, 26, 25, 34))
motion.x[4] = 2.0
motion.predict()

observed_box = (18, 26, 28, 34)
residual = motion.measurement(observed_box) - motion.h @ motion.x
print(residual.tolist())            # [1.0, 0.0, 0.0, 0.0]

predicted_variance = motion.p[0, 0]
corrected_box = motion.update(observed_box)
print(round(float(motion.x[0]), 3))  # 22.999: corrected cx
print(round(float(motion.x[4]), 3))  # 2.988: corrected vx
print(tuple(round(v, 3) for v in corrected_box))
# (17.999, 26.0, 27.999, 34.0)
print(float(predicted_variance), round(float(motion.p[0, 0]), 3))
# 1011.0 0.999: horizontal position uncertainty before and after correction
```

Why does the center move almost all the way to `23`? This class starts with
large velocity uncertainty (`1000`), so after prediction its horizontal position
variance is `1011`, while measurement variance is only `1`. The horizontal gain
is `1011 / (1011 + 1)`, approximately `0.999`. The correction therefore adds
about `0.999` of the one-pixel residual. These numbers follow from this class's
initial settings; a filter more certain about its prediction would move less.
The velocity also increases because the observation suggests faster rightward
motion. `update()` applies the Joseph covariance update after correcting the state.

#### Example 3: Continue when there is no matched detection

Starting again from the original box, suppose two frames pass without a match.
The centers advance to `(22, 30)` and then `(24, 30)`. Call `predict()` once per
frame and skip `update()`; a predicted box must not be fed back as an observation.

```python
from custom_tracking.components.kalman import BoxFilter

motion = BoxFilter((15, 26, 25, 34))
motion.x[4] = 2.0

for frame_index in (1, 2):
    predicted_box = motion.predict()
    print(frame_index, predicted_box, round(float(motion.p[0, 0]), 2))
# 1 (17.0, 26.0, 27.0, 34.0) 1011.0
# 2 (19.0, 26.0, 29.0, 34.0) 4012.01
```

Here uncertainty grows because there is no new observation to correct the motion.
`BoxFilter` only handles motion; the surrounding tracker counts misses and decides
when a track expires, as explained in [Track lifecycle](#track-lifecycle).

```mermaid
flowchart LR
    State["Previous box and velocity"] -->|"Predict one frame"| Prediction["Predicted box and uncertainty"]
    Prediction -->|"Candidate boxes"| Match["Associate detections"]
    Detections["Current detections"] -->|"Observed boxes"| Match
    Match -->|"Matched observation"| Correct["Correct box and uncertainty"]
    Match -->|"No match"| Missing["Keep prediction and count miss"]
```

*Predict first, decide which detection belongs to the track, then correct only
matched tracks.* Prediction alone cannot decide an object's identity.

### Association by class and overlap

**Association** assigns current detections to existing tracks. **Intersection over
union (IoU)** is overlap area divided by combined area, from 0 (no overlap) to 1
(identical boxes). This example's **gate** rejects pairs from different classes or
below `iou_threshold`. **Hungarian assignment** chooses one-to-one matches across
all remaining pairs. A **cost matrix** stores how undesirable each pairing is;
valid pairs cost `1 - IoU`. **Dummy unmatched columns** let a track stay unmatched
instead of forcing an invalid pairing. The chosen penalties maximize valid match
count first, then favor greater overlap. Similar-looking nearby objects can still
exchange IDs because this tracker does not inspect image appearance.

### Track lifecycle

A **tentative** track is not yet trusted; it becomes **confirmed** after `min_hits`
consecutive observations. A confirmed track is reported as **lost** when no
observation matches it. **Expiry** removes a track after more than `max_age`
consecutive misses. These names describe lifecycle, not the detector's confidence.

```mermaid
flowchart LR
    New["Unmatched detection"] -->|"min_hits greater than 1"| Tentative["Tentative"]
    New -->|"min_hits equals 1"| Confirmed["Confirmed and observed"]
    Tentative -->|"Enough consecutive observations"| Confirmed
    Tentative -->|"Miss within max_age; streak resets"| Tentative
    Tentative -->|"Misses exceed max_age"| Expired["Expired"]
    Confirmed -->|"Miss within max_age"| Lost["Lost"]
    Confirmed -->|"Misses exceed max_age"| Expired
    Lost -->|"Matched observation"| Confirmed
    Lost -->|"Misses exceed max_age"| Expired
```

*Confirmation requires evidence; a short gap can preserve identity.* Unlike the
Deep SORT example, a tentative track here can survive a miss, but its confirmation
streak restarts. Confirmation, once earned, is retained until expiry or reset.

### Class-aware evaluation

Tracking assigns identities; **evaluation** compares saved observations to annotated
**ground truth**. **Class-agnostic** evaluation ignores object categories during
matching. **Class-aware** evaluation requires the same category as well as enough
box overlap. **Intersection over union (IoU)** measures overlap area divided by union
area; `--benchmark-iou` is the minimum acceptable overlap, default `0.5`.

A **class map** explicitly translates annotation class IDs into detector class IDs;
labels such as "person" are display text, not matching keys. Without a map, IDs
must already mean the same thing. Ground-truth identities remain stable across frames.

```mermaid
flowchart LR
    GT["Annotated boxes, identities, classes"] -->|"Optional class map"| Classes["Detector class IDs"]
    Prediction["Saved confirmed observations"] -->|"Predicted class"| Gate["Same class and sufficient IoU?"]
    Classes -->|"Annotated class and box"| Gate
    Gate -->|"Yes: candidate association"| Match["Measure identity consistency"]
    Gate -->|"No valid association"| Errors["False positives and misses"]
    Match -->|"Per-class accumulators"| Scores["Per-class and pooled metrics"]
    Errors -->|"Per-class counts"| Scores
```

*Class agreement is required before a geometric match can count.* An overlapping
car prediction on a person annotation is a **false positive** for cars and a **miss**
for people. An **ID switch** occurs when association changes the predicted identity
for an annotated object. Predicted numeric IDs need not equal annotated IDs.

**Per-class metrics** score each category separately. **Pooled metrics** combine
those accumulators, not their percentages: nine correct observations in one class
and one miss in another give pooled **recall** (the fraction of annotated observations
recovered) of `0.9`, not `0.5`. Classes found only in predictions still contribute
false positives. Undefined scores are `null`, not perfect scores.

Evaluation follows a complete run. The **frame count** includes empty trailing
frames. Stopping the live display early saves partial tracks but skips metrics.
`--track-class-id` filters predictions only; supply matching annotations for a
single-category evaluation. These metrics evaluate the detector and tracker together,
not detector classification accuracy in isolation or an official benchmark protocol.

## Walkthrough

### Before you begin

**You do not need to fork MLX or add files inside its source tree.** In this guide you
create your own Python project, install it into the same environment as MLX, and tell
MLX the import path of your class. MLX already contains the plugin loader, tracking
commands, and output writers. Your project contains the custom tracking implementation.

```text
workspace/
├── mlx/                         # Existing MLX checkout; leave its source unchanged
└── custom-tracking-kalman-filter/       # New, user-owned project created in this guide
```

You will build `KalmanIoUTracker` and select it with
`--tracker custom_tracking.mlx_plugins.kalman:KalmanIoUTracker`. The text before `:` is an importable
Python module; the text after `:` is the class in that module. There is no registration
step inside MLX. The `mlx_plugins` directory below belongs to **your** package; its name
does not mean it belongs in MLX's source tree.

Follow the steps in order. All shell blocks use Bash on Linux/macOS. File blocks are
complete file contents: create the named file in your editor and paste the whole block.
Only replace paths explicitly marked as placeholders. For the other tracker guide,
use its own project directory and virtual environment; both examples use the package
name `custom_tracking`, so do not install both separate projects into one environment.

### Theory to practice

Use this map to find where each Theory concept is applied. The code explanations
link back to Theory and identify the corresponding files and inline markers.

| Theory concepts | Walkthrough application |
| --- | --- |
| [Evaluation, ground truth, class-agnostic/class-aware matching, IoU, class map, false positives, misses, ID switches, per-class/pooled metrics, recall, undefined scores, frame count, and cancellation](#class-aware-evaluation) | [Prepare and interpret evaluation](#prepare-and-interpret-evaluation) |
| [Detections, frames, observations, xyxy boxes, class IDs, labels, confidence, and track IDs](#detections-tracks-and-observations) | [K01: Observation validation](#k01-observation-validation) |
| [Plugin loading, contract, boundary conversion, immutable snapshots, and TrackingFrameResult](#mlx-and-plugin-responsibilities) | [K02: MLX value conversion](#k02-mlx-value-conversion) |
| [Sessions, frame indices, empty frames, equal intervals, reset, failure recovery, and resource ownership](#mlx-and-plugin-responsibilities) | [K10: Per-frame execution](#k10-per-frame-execution) |
| [Confirmed-observation output versus predicted positions](#mlx-and-plugin-responsibilities) | [K07: Correction and lifecycle](#k07-correction-and-lifecycle) |
| [State, center and size, velocity, constant-velocity prediction, and coordinate conversion](#motion-prediction-and-correction) | [K03: Filter state and coordinates](#k03-filter-state-and-coordinates) |
| [Residual, correction, covariance P, process noise Q, measurement noise R, F, H, transpose, Kalman gain, and Joseph update](#motion-prediction-and-correction) | [K04: Prediction and correction](#k04-prediction-and-correction) |
| [Association, IoU, class/overlap gating, Hungarian assignment, cost matrix, and dummy unmatched columns](#association-by-class-and-overlap) | [K06: Class-aware assignment](#k06-class-aware-assignment) |
| [Tentative, confirmed, lost, expiry, min_hits, max_age, and consecutive-hit streak](#track-lifecycle) | [K07: Correction and lifecycle](#k07-correction-and-lifecycle) |

### Step 1: Create your project outside MLX

Start in the directory containing your existing MLX checkout. The commands below assume
that checkout is named `mlx`. Choose a new, empty project directory so you do not overwrite
an existing plugin. You need Python 3.10 or newer and a supported Python/PyTorch environment
as described in [MLX setup](../README.md).

Run these commands in your terminal:

```bash
mkdir custom-tracking-kalman-filter
cd custom-tracking-kalman-filter
python -m venv .venv
source .venv/bin/activate
```

Keep this terminal open. Run the remaining commands from `custom-tracking-kalman-filter/` with
this virtual environment activated. On another day, return to this directory and run
`source .venv/bin/activate` again before using the plugin.

### Step 2: Create the folders

```bash
mkdir -p src/custom_tracking/components src/custom_tracking/mlx_plugins configs tests examples
```

Once you finish Step 3, your project will contain:

```text
custom-tracking-kalman-filter/
├── pyproject.toml
├── src/custom_tracking/
│   ├── __init__.py
│   ├── components/
│   │   ├── __init__.py
│   │   ├── observations.py
│   │   ├── kalman.py
│   │   └── kalman_tracker.py
│   └── mlx_plugins/
│       ├── __init__.py
│       ├── boundary.py
│       └── kalman.py
├── configs/kalman.json
├── tests/test_plugin.py
└── examples/
    ├── __init__.py
    ├── run_observations.py
    └── session_factory.py
```

`components/` contains algorithm/backend code. `mlx_plugins/` converts MLX inputs and
outputs. `configs/` holds constructor settings. `tests/` checks the plugin without a
detector, and `examples/` gives you a runnable Python entrypoint.

### Step 3: Add the files

The [code walkthrough](#code-walkthrough) explains the numbered inline markers
in these files, from input validation through session cleanup.

Create **every file below**, relative to the project directory you just created.
Do not run the Python file contents individually in the terminal. Save them in the
named files first. The `__init__.py` files make the directories Python packages.
There are no files to create or edit in the `mlx/` checkout.

**File 1 of 14.** This tells pip how to install your package and its dependencies. MLX itself is installed separately in Step 4.

#### File: `pyproject.toml`

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "custom-tracking-plugins"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = ["numpy", "scipy>=1.10"]

[project.optional-dependencies]
test = ["pytest>=7"]

[tool.setuptools.packages.find]
where = ["src"]
```

**File 2 of 14.** Save this file exactly as shown.

#### File: `src/custom_tracking/__init__.py`

```python
"""Standalone tracking plugin package."""
```

**File 3 of 14.** Save this file exactly as shown.

#### File: `src/custom_tracking/components/__init__.py`

```python
"""Standalone tracking plugin package."""
```

**File 4 of 14.** Save this file exactly as shown.

#### File: `src/custom_tracking/mlx_plugins/__init__.py`

```python
"""Standalone tracking plugin package."""
```

**File 5 of 14.** Internal observations and snapshots keep the tracking components independent of MLX.

#### File: `src/custom_tracking/components/observations.py`

```python
from dataclasses import dataclass
import math

# [K01] Validate immutable detector observations before changing tracker state.
@dataclass(frozen=True)
class Observation:
    box: tuple[float, float, float, float]
    score: float
    class_id: int
    label: str | None = None

    def __post_init__(self):
        x1, y1, x2, y2 = self.box
        if not all(math.isfinite(v) for v in (*self.box, self.score)):
            raise ValueError("Boxes and confidence must be finite.")
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Tracking boxes must have positive width and height.")
        if not 0 <= self.score <= 1:
            raise ValueError("Confidence must be between 0 and 1.")
        if type(self.class_id) is not int or self.class_id < 0:
            raise ValueError("Class IDs must be nonnegative integers.")

@dataclass(frozen=True)
class Snapshot:
    identity: int
    observation: Observation
    hits: int
    missing: int
    last_seen: int
    confirmed: bool
```

**File 6 of 14.** This is the shared conversion boundary between your components and MLX data types.

#### File: `src/custom_tracking/mlx_plugins/boundary.py`

```python
from mlx.modes.object_detection.tracking import (
    BoundingBox, TrackResult, TrackStatus, TrackingFrameResult,
)
from custom_tracking.components.observations import Observation

# [K02] Translate MLX detections into component-owned observations.
def observations(detections):
    return tuple(Observation(d.bounding_box.as_xyxy(), d.confidence,
                             d.class_id, d.label) for d in detections)

def validate_index(index, previous):
    if type(index) is not int or index != previous + 1:
        raise ValueError("Supply consecutive frame indices starting at 1; reset between sequences.")

def frame_result(index, snapshots):
    tracks = []
    for s in snapshots:
        status = (TrackStatus.LOST if s.confirmed and s.missing else
                  TrackStatus.CONFIRMED if s.confirmed else TrackStatus.TENTATIVE)
        tracks.append(TrackResult(
            track_id=s.identity, bounding_box=BoundingBox(*s.observation.box),
            confidence=s.observation.score, class_id=s.observation.class_id,
            label=s.observation.label, status=status, hits=s.hits,
            missing_frames=s.missing, last_seen_frame=s.last_seen,
        ))
    return TrackingFrameResult(frame_index=index, tracks=tuple(tracks))
```

**File 7 of 14.** The filter predicts bounding-box motion and corrects it using matched observations.

#### File: `src/custom_tracking/components/kalman.py`

```python
import numpy as np

# [K03] Represent box geometry and velocity as an eight-value Kalman state.
class BoxFilter:
    """State: cx, cy, width, height and their four velocities; dt=1."""
    def __init__(self, box):
        self.x = np.r_[self.measurement(box), np.zeros(4)]
        self.f = np.eye(8)
        self.f[:4, 4:] = np.eye(4)
        self.h = np.eye(4, 8)
        self.p = np.diag([10.] * 4 + [1000.] * 4)
        self.q = np.diag([1.] * 4 + [0.01] * 4)
        self.r = np.eye(4)

    @staticmethod
    def measurement(box):
        x1, y1, x2, y2 = box
        return np.array([(x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1])

    # [K04] Predict one frame before association; correct only after a match.
    def predict(self):
        self.x = self.f @ self.x
        self.p = self.f @ self.p @ self.f.T + self.q
        return self.box()

    def update(self, box):
        residual = self.measurement(box) - self.h @ self.x
        innovation = self.h @ self.p @ self.h.T + self.r
        gain = np.linalg.solve(innovation, self.h @ self.p).T
        self.x += gain @ residual
        # Joseph form preserves covariance symmetry more reliably.
        a = np.eye(8) - gain @ self.h
        self.p = a @ self.p @ a.T + gain @ self.r @ gain.T
        return self.box()

    def box(self):
        self.x[2:4] = np.maximum(self.x[2:4], 1e-6)
        cx, cy, w, h = self.x[:4]
        return tuple(float(v) for v in (cx-w/2, cy-h/2, cx+w/2, cy+h/2))
```

**File 8 of 14.** This component matches detections to predictions and manages track lifetimes.

#### File: `src/custom_tracking/components/kalman_tracker.py`

```python
from dataclasses import dataclass, replace
from typing import Protocol
import numpy as np
from scipy.optimize import linear_sum_assignment
from custom_tracking.components.kalman import BoxFilter
from custom_tracking.components.observations import Observation, Snapshot

def iou(a, b):
    intersection = max(0., min(a[2], b[2])-max(a[0], b[0])) * max(
        0., min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection / union if union > 0 else 0.

# [K05] Keep motion replaceable and lifecycle state local to each track.
class MotionFilter(Protocol):
    def predict(self) -> tuple[float, float, float, float]: ...
    def update(self, box) -> tuple[float, float, float, float]: ...

@dataclass
class Track:
    identity: int
    filter: MotionFilter
    observation: Observation
    last_seen: int
    hits: int = 1
    streak: int = 1
    missing: int = 0
    confirmed: bool = False

class KalmanTracker:
    def __init__(self, *, iou_threshold=0.3, max_age=30, min_hits=3,
                 filter_factory=BoxFilter):
        if not 0 < iou_threshold <= 1:
            raise ValueError("iou_threshold must be in (0, 1].")
        if type(max_age) is not int or max_age < 0:
            raise ValueError("max_age must be a nonnegative integer.")
        if type(min_hits) is not int or min_hits < 1:
            raise ValueError("min_hits must be a positive integer.")
        self.threshold, self.max_age, self.min_hits = iou_threshold, max_age, min_hits
        if not callable(filter_factory):
            raise ValueError("filter_factory must be callable.")
        self.filter_factory = filter_factory
        self.reset()

    def reset(self):
        self.tracks = []
        self.next_id = 1

    def update(self, index, detections):
        for track in self.tracks:
            track.observation = replace(track.observation, box=track.filter.predict())
            track.missing += 1
        # [K06] Match predicted boxes with same-class detections above the IoU gate.
        n, m = len(self.tracks), len(detections)
        matches = []
        if n and m:
            # Dummy columns let every track remain unmatched. A large penalty
            # maximizes valid match count before minimizing total IoU distance.
            penalty = float(n + m + 1)
            cost = np.full((n, m+n), penalty)
            cost[:, :m] = penalty * 2
            for i, track in enumerate(self.tracks):
                for j, detection in enumerate(detections):
                    overlap = iou(track.observation.box, detection.box)
                    if track.observation.class_id == detection.class_id and overlap >= self.threshold:
                        cost[i, j] = 1 - overlap
            rows, cols = linear_sum_assignment(cost)
            matches = [(i, j) for i, j in zip(rows, cols) if j < m and cost[i, j] < penalty]
        # [K07] Correct matches, expire missing tracks, and allocate IDs for new detections.
        used = set()
        matched_tracks = set()
        for i, j in matches:
            track, detection = self.tracks[i], detections[j]
            track.streak = track.streak + 1 if track.missing == 1 else 1
            track.observation = replace(detection, box=track.filter.update(detection.box))
            track.hits += 1
            track.missing = 0
            track.last_seen = index
            track.confirmed |= track.streak >= self.min_hits
            used.add(j)
            matched_tracks.add(i)
        for i, track in enumerate(self.tracks):
            if i not in matched_tracks:
                track.streak = 0
        self.tracks = [t for t in self.tracks if t.missing <= self.max_age]
        for j, detection in enumerate(detections):
            if j not in used:
                self.tracks.append(Track(self.next_id, self.filter_factory(detection.box), detection,
                                         index, confirmed=self.min_hits == 1))
                self.next_id += 1
        return tuple(Snapshot(t.identity, t.observation, t.hits, t.missing,
                              t.last_seen, t.confirmed) for t in self.tracks)
```

**File 9 of 14.** This is the `KalmanIoUTracker` class MLX will import. Its constructor accepts the algorithm-specific settings in the JSON file.

#### File: `src/custom_tracking/mlx_plugins/kalman.py`

```python
from mlx.core.exceptions import MLXUserError
from custom_tracking.components.kalman_tracker import KalmanTracker
from custom_tracking.components.kalman import BoxFilter
from custom_tracking.mlx_plugins.boundary import observations, frame_result, validate_index

# [K08] Expose the MLX keyword contract while delegating algorithm state to the core.
class KalmanIoUTracker:
    def __init__(self, *, iou_threshold=0.3, max_age=30, min_hits=3,
                 filter_factory=BoxFilter):
        self.core = KalmanTracker(iou_threshold=iou_threshold, max_age=max_age,
                                  min_hits=min_hits, filter_factory=filter_factory)
        self.index = 0

    def update(self, *, frame_index, detections, frame=None):
        try:
            validate_index(frame_index, self.index)
            result = self.core.update(frame_index, observations(detections))
            self.index = frame_index
            return frame_result(frame_index, result)
        except ValueError as exc:
            raise MLXUserError(f"Kalman tracker input failed: {exc}") from exc

    def reset(self):
        self.core.reset()
        self.index = 0
```

**File 10 of 14.** These keys are passed to your tracker constructor. Do not put detector paths or video paths here; those are MLX workflow arguments.

#### File: `configs/kalman.json`

```json
{
  "iou_threshold": 0.3,
  "max_age": 30,
  "min_hits": 3
}
```

**File 11 of 14.** These synthetic tests exercise identities, missed observations, class isolation, and reset.

#### File: `tests/test_plugin.py`

```python
from dataclasses import FrozenInstanceError
import gc
import weakref
import numpy as np
import pytest
from mlx.core.exceptions import MLXUserError
from mlx.modes.object_detection.tracking import (
    BoundingBox, TrackingDetection, TrackStatus, RunTrackByDetectionCommand,
)
from custom_tracking.mlx_plugins.kalman import KalmanIoUTracker

def make_tracker(**options):
    return KalmanIoUTracker(min_hits=2, max_age=1, **options)

def detection(class_id=0):
    return TrackingDetection(BoundingBox(4, 4, 20, 24), 0.9, class_id, "object")

# [K09] Exercise identity continuity, confirmation, loss, expiry, and reset.
def test_identity_confirmation_loss_expiry_and_reset():
    command = RunTrackByDetectionCommand(algorithm=make_tracker())
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    first = command.execute(detections=[detection()], frame=frame)
    second = command.execute(detections=[detection()], frame=frame)
    assert first.tracks[0].status is TrackStatus.TENTATIVE
    assert second.tracks[0].track_id == first.tracks[0].track_id == 1
    assert second.tracks[0].status is TrackStatus.CONFIRMED
    assert second.tracks[0].hits == 2
    assert second.tracks[0].label == "object"
    with pytest.raises(FrozenInstanceError):
        second.tracks[0].hits = 100
    lost = command.execute(detections=[])
    assert lost.tracks[0].status is TrackStatus.LOST
    assert lost.tracks[0].last_seen_frame == 2
    assert lost.tracks[0].missing_frames == 1
    assert command.execute(detections=[]).tracks == ()
    command.reset()
    restarted = command.execute(detections=[detection()], frame=frame)
    assert restarted.frame_index == restarted.tracks[0].track_id == 1

def test_classes_have_distinct_ids_and_absent_classes_age():
    command = RunTrackByDetectionCommand(algorithm=make_tracker())
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    for _ in range(2):
        result = command.execute(detections=[detection(0), detection(1)], frame=frame)
    identities = {t.class_id: t.track_id for t in result.tracks}
    assert len(set(identities.values())) == 2
    for _ in range(2):
        result = command.execute(detections=[detection(1)], frame=frame)
    assert [(t.class_id, t.track_id) for t in result.tracks] == [(1, identities[1])]
    result = command.execute(detections=[detection(0), detection(1)], frame=frame)
    assert next(t.track_id for t in result.tracks if t.class_id == 0) > max(identities.values())

def test_rejects_invalid_input_without_advancing_plugin():
    tracker = make_tracker()
    with pytest.raises(MLXUserError, match="consecutive"):
        tracker.update(frame_index=2, detections=[])
    bad = TrackingDetection(BoundingBox(1, 1, 1, 2), 0.9, 0)
    with pytest.raises(MLXUserError, match="positive"):
        tracker.update(frame_index=1, detections=[bad])
    assert tracker.update(frame_index=1, detections=[]).frame_index == 1

def test_does_not_retain_input_frame():
    tracker = make_tracker()
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    reference = weakref.ref(frame)
    tracker.update(frame_index=1, detections=[detection()], frame=frame)
    del frame
    gc.collect()
    assert reference() is None

def test_filter_learns_motion_and_predictions_remain_finite():
    from custom_tracking.components.kalman import BoxFilter
    motion = BoxFilter((0, 0, 10, 10))
    for x in range(1, 8):
        motion.predict()
        motion.update((x, 0, x+10, 10))
    predicted = motion.predict()
    assert predicted[0] > 7
    assert np.isfinite(predicted).all()
    assert np.allclose(motion.p, motion.p.T)
    assert np.linalg.eigvalsh(motion.p).min() >= -1e-10

def test_plugin_keyword_contract_and_frame_alignment():
    from inspect import signature
    from mlx.modes.object_detection.tracking import TrackingFrameResult
    tracker = make_tracker()
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    for index, detections in ((1, [detection()]), (2, [])):
        arguments = dict(frame_index=index, detections=detections, frame=frame)
        signature(tracker.update).bind(**arguments)
        result = tracker.update(**arguments)
        assert isinstance(result, TrackingFrameResult)
        assert result.frame_index == index
        assert len({t.track_id for t in result.tracks}) == len(result.tracks)
        assert all(type(t.track_id) is int and t.track_id > 0 for t in result.tracks)
        assert all(t.last_seen_frame <= index for t in result.tracks)
    signature(tracker.reset).bind()
    tracker.reset()
    assert tracker.update(frame_index=1, detections=[]).frame_index == 1

def test_session_factory_creates_independent_trackers():
    from examples.session_factory import make_session_factory
    from mlx.modes.object_detection.tracking import TrackingRequest
    factory = make_session_factory()
    first = factory(TrackingRequest())
    second = factory(TrackingRequest())
    assert first.algorithm is not second.algorithm
    # No detector/source is constructed until the session is executed.
    first.algorithm.update(frame_index=1, detections=[])
    assert second.algorithm.update(frame_index=1, detections=[]).frame_index == 1
    first.algorithm.reset()
    second.algorithm.reset()

def test_motion_filter_can_be_replaced_independently():
    class StationaryFilter:
        def __init__(self, box):
            self.box = box
        def predict(self):
            return self.box
        def update(self, box):
            self.box = box
            return box
    tracker = make_tracker(filter_factory=StationaryFilter)
    first = tracker.update(frame_index=1, detections=[detection()])
    second = tracker.update(frame_index=2, detections=[detection()])
    assert first.tracks[0].track_id == second.tracks[0].track_id
    assert second.tracks[0].status is TrackStatus.CONFIRMED
```

**File 12 of 14.** This complete script runs the plugin on synthetic observations without loading a detector. Run it in Step 7.

#### File: `examples/run_observations.py`

```python
from pathlib import Path
import numpy as np
from mlx.modes.object_detection.tracking import (
    BoundingBox, TrackingDetection, CreateTrackingAlgorithm, RunTrackByDetectionCommand,
)

algorithm = CreateTrackingAlgorithm(
    tracker="custom_tracking.mlx_plugins.kalman:KalmanIoUTracker",
    config_path=str(Path(__file__).resolve().parents[1] / "configs/kalman.json"),
).execute()
# [K10] Let the command own frame indexing and reset it after the example.
command = RunTrackByDetectionCommand(algorithm=algorithm)
frame = np.zeros((32, 32, 3), dtype=np.uint8)
try:
    for _ in range(3):
        result = command.execute(
            detections=[TrackingDetection(BoundingBox(4, 4, 20, 24), 0.9, 0, "object")],
            frame=frame,
        )
    assert result.tracks[0].track_id == 1
    missing = command.execute(detections=[])
    assert missing.tracks[0].missing_frames == 1
    print(f"Confirmed track ID: {result.tracks[0].track_id}")
    print(f"After an empty frame: {missing.tracks[0].status.value}")
finally:
    command.reset()
```

**File 13 of 14.** This optional-use factory lets dataset benchmarks construct a fresh tracker per sequence. Save it now; it will be exercised by the tests even if you do not run a dataset benchmark.

#### File: `examples/session_factory.py`

```python
from mlx.modes.object_detection.tracking import RunTrackingVideo
from custom_tracking.mlx_plugins.kalman import KalmanIoUTracker

# [K11] Create fresh tracking state for each benchmark sequence.
def make_session_factory():
    def create_session(request, **collaborators):
        algorithm = KalmanIoUTracker(iou_threshold=0.3, max_age=30, min_hits=3)
        return RunTrackingVideo(request, algorithm=algorithm, **collaborators)

    return create_session
```

**File 14 of 14.** This makes the example helpers importable from the project directory for the benchmark command and tests.

#### File: `examples/__init__.py`

```python
"""Runnable examples and composition helpers for this standalone project."""
```

### Step 4: Install MLX and your plugin into the same environment

You are still in `custom-tracking-kalman-filter/`, and `.venv` is active. With the sibling
checkout layout from Step 1, copy and run:

```bash
python -m pip install -e '../mlx[object-detection-libreyolo]'
python -m pip install -e '.[test]'
```

If your MLX checkout is elsewhere, replace only `../mlx` in the first command with its
actual path, keeping the quotes and `[object-detection-libreyolo]` extra. This installs
MLX and its LibreYOLO integration; it does not require editing MLX source. Do not run
`pip install mlx` from PyPI: Apple MLX is a different project with the same package name.

The second command installs **your** package. `-e` means edits to its Python files are
visible without reinstalling. After changing dependencies in `pyproject.toml`, rerun
that second command. No `PYTHONPATH` changes or copying files into site-packages are needed.

### Step 5: Verify MLX can load your class

Copy this complete command into the same terminal:

```bash
python - <<'PYTHON'
from mlx.modes.object_detection.tracking import CreateTrackingAlgorithm

tracker = CreateTrackingAlgorithm(
    tracker="custom_tracking.mlx_plugins.kalman:KalmanIoUTracker",
    config_path="configs/kalman.json",
).execute()
print(type(tracker).__name__)
tracker.reset()
PYTHON
```

Expected output includes `KalmanIoUTracker`. This proves the class can be imported and
constructed through MLX, rather than just imported by a script in your project.
It does not run detection or load video. Construction alone does not validate method
signatures or output semantics; Step 6 checks those contracts explicitly. `--action ls-trackers` lists registered aliases;
your external plugin does not need to appear there.

If you see `No module named custom_tracking`, activate this project's virtual environment
and rerun `python -m pip install -e '.[test]'` from the project directory. If MLX's modules
cannot be imported, check the checkout path used in Step 4. Always use the same `python`
for installation and execution.

### Step 6: Run the synthetic tests

```bash
python -m pytest -q tests
```

Expected result: **8 passed**. These tests require no detector checkpoint, dataset,
GPU, or video. They test the Kalman motion model as well as the tracking lifecycle.
Resolve any failures before continuing to a real video.

### Step 7: Run the Python example without a detector

You already saved the script in Step 3. Run:

```bash
python examples/run_observations.py
```

Expected output includes:

```text
Confirmed track ID: 1
After an empty frame: lost
```

This step needs only bounding-box observations. The optional image is not used by this tracker.

To adapt the script to your application, replace the synthetic observations with your
own observations and call `command.execute(...)` once per frame, including empty frames.
Create the algorithm **once before the loop** so identities persist. The script resets
it in `finally` when the session ends. Detection acquisition remains separate from tracking.

### Step 8: Track a real video through MLX

You now need an existing supported LibreYOLO `.pt` checkpoint and a video. The synthetic
steps do not create either file. In the command below, replace `/path/to/detector.pt`
and `/path/to/video.mp4` with your actual paths. Run from `custom-tracking-kalman-filter/`:

```bash
python -m mlx --mode track --action run \
  --provider libreyolo --model-path /path/to/detector.pt \
  --file-path /path/to/video.mp4 --device cpu --confidence 0.25 \
  --tracker custom_tracking.mlx_plugins.kalman:KalmanIoUTracker \
  --tracker-config configs/kalman.json \
  --output ./tracking-output --no-display
```

The `--tracker` argument is the exact module/class reference you verified in Step 5.
`--tracker-config` supplies algorithm-specific constructor settings. Model, video,
device, detector confidence, and output options belong to MLX's workflow.

On success, look in `tracking-output/` for:

- `tracks.jsonl`: class-aware observations with IDs.
- `tracks.txt`: MOTChallenge-format observations.
- `replay.json` and `replay.html`: open the HTML file in a browser to inspect trajectories.

The first frames may have no saved rows while tracks are tentative. Lost predictions
are not saved as fresh observations. Use a new output directory for another run, or
explicitly add `--overwrite` to replace output. `--no-display` disables the live window.

For evaluation, install the MLX `tracking` extra and supply a matching MOT ground-truth
file with `--ground-truth`. Compare IDF1, identity switches, and runtime on representative
video; the synthetic tests do not establish tracking accuracy.

### Step 9: Change your algorithm without editing MLX

Edit files under your project's `src/custom_tracking/`, adjust `configs/kalman.json`,
rerun the tests, and launch MLX again. Do not edit MLX's registry or CLI. An installed
package containing a compatible class is sufficient. Other users can install your
distributed package and use the same `--tracker` reference without writing plugin code.

Keep algorithm settings in JSON or the factory's Python `options` dictionary. Choose one
of `config_path` or `options`, not both. Injected encoders/backends are Python objects,
so pass them from Python rather than trying to encode callables in JSON.

If launching from a different directory, use absolute paths for `--tracker-config`, the
video, checkpoint, and output. Paths inside JSON are also relative to the process working
directory. Your Python class remains importable because you installed the package.

### Code walkthrough

Read these sections alongside the complete files in Step 3. Each heading has a matching
inline comment marker (for example, `# [K01]`) in the code above; search for that marker
to find the implementation without relying on line numbers. The markers are ordinary
Python comments and can stay in your copied project. Packaging and JSON configuration
remain as shown in Step 3; JSON does not support comments.

- [K01: Observation validation](#k01-observation-validation)
- [K02: MLX value conversion](#k02-mlx-value-conversion)
- [K03: Filter state and coordinates](#k03-filter-state-and-coordinates)
- [K04: Prediction and correction](#k04-prediction-and-correction)
- [K05: Track state and configuration](#k05-track-state-and-configuration)
- [K06: Class-aware assignment](#k06-class-aware-assignment)
- [K07: Correction and lifecycle](#k07-correction-and-lifecycle)
- [K08: Plugin entrypoint and errors](#k08-plugin-entrypoint-and-errors)
- [K09: Synthetic contract tests](#k09-synthetic-contract-tests)
- [K10: Per-frame execution](#k10-per-frame-execution)
- [K11: Independent benchmark sessions](#k11-independent-benchmark-sessions)

#### K01: Observation validation

Theory connection: [Detections tracks and observations](#detections-tracks-and-observations).

`components/observations.py` defines the internal data contract.
`Observation.__post_init__` rejects nonfinite coordinates, nonpositive box area, invalid
confidence, and invalid class IDs. `Snapshot` carries identity and lifecycle values
without exposing mutable tracker state. Neither type imports MLX or a detector provider.

Here `box`, `score`, `class_id`, and `label` carry Theory's bounding box, confidence,
class ID, and readable name. Track identity is assigned later, independently of the
class ID, so multiple objects of the same class can be tracked separately.

#### K02: MLX value conversion

Theory connection: [MLX and plugin responsibilities](#mlx-and-plugin-responsibilities).

Step 5 loads the plugin by `module:ClassName`; this conversion code implements
the input/output part of that contract. The returned `TrackingFrameResult` contains
immutable snapshots, so consumers cannot mutate the tracker through a result.

`mlx_plugins/boundary.py` converts MLX boxes to pixel-space `xyxy` tuples.
`validate_index` requires consecutive calls starting at 1, so an empty detection frame
must still advance the tracker. `frame_result` maps snapshots back to MLX: a confirmed
missing track is `LOST`, an observed confirmed track is `CONFIRMED`, and an unconfirmed
track is `TENTATIVE`. It preserves confidence, class, label, and last-observed frame;
the writer decides export eligibility.

#### K03: Filter state and coordinates

Theory connection: [Motion prediction and correction](#motion-prediction-and-correction).

`components/kalman.py` stores center, size, and their velocities in `x`. `measurement`
converts `xyxy` to center/size. `f` advances position and size by one velocity step; `h`
selects the four measured values. `p` represents state uncertainty, `q` process noise,
and `r` measurement noise. Large initial velocity uncertainty lets observations teach
motion. `box()` clamps width/height positive and converts back to `xyxy`.

The numerical example in Theory follows `measurement()` and `box()`: center `(22, 30)`
with size `(10, 8)` converts to `(17, 26, 27, 34)`. The upper-right block of `f`
adds velocity once per update, implementing the equal-frame-interval assumption.

#### K04: Prediction and correction

Theory connection: [Motion prediction and correction](#motion-prediction-and-correction).

`BoxFilter.predict` applies `F x` and propagates covariance with `F P Fᵀ + Q`. `update`
compares the matched measurement with the prediction, solves for the Kalman gain, and
corrects `x`. The Joseph covariance update reduces numerical loss of symmetry. Detector
confidence remains metadata; it does not scale measurement noise in this example.

`residual` is the observed box geometry minus `h @ x`; `gain` decides how much
of that difference corrects the state. The lowercase `f`, `h`, `p`, `q`, and `r`
in the file correspond to Theory's `F`, `H`, `P`, `Q`, and `R`; `.T` means transpose.
The final `a @ p @ a.T + gain @ r @ gain.T` is the Joseph covariance update.

#### K05: Track state and configuration

`components/kalman_tracker.py` defines the two-method `MotionFilter` protocol and
injects `filter_factory`, allowing motion to change independently of association. Each
mutable `Track` owns a filter, identity, latest observation, total hits, consecutive-hit
streak, and missing-frame count. The constructor validates thresholds and lifecycle
settings. `reset` removes tracks and restarts the session ID counter.

#### K06: Class-aware assignment

Theory connection: [Association by class and overlap](#association-by-class-and-overlap).

`KalmanTracker.update` first predicts every existing track and increments its missing
count. The assignment matrix has one row per track, detection columns, and dummy
unmatched columns. Same-class pairs above the IoU threshold cost `1 - IoU`; invalid
pairs cost more than unmatched choices. The penalty makes Hungarian assignment favor the
largest valid match count, then the smallest total IoU distance. Empty inputs bypass
assignment but still age tracks.

`linear_sum_assignment(cost)` performs Hungarian assignment. Columns after the
real detections are the dummy unmatched choices. This association uses class and
IoU only: changing `iou_threshold` changes the overlap gate but cannot add appearance
evidence to distinguish similar nearby objects.

#### K07: Correction and lifecycle

Theory connection: [MLX and plugin responsibilities](#mlx-and-plugin-responsibilities), [Track lifecycle](#track-lifecycle).

Matched tracks receive corrected geometry and current detection metadata. A match
immediately after the preceding frame extends the streak; recovery after a gap starts a
new streak. Confirmation becomes permanent once `min_hits` consecutive observations are
reached. Unmatched streaks reset, tracks with `missing > max_age` expire, and unused
detections create new IDs. The returned tuple contains snapshots of all surviving
tracks, including temporarily missing ones.

The boundary reports a confirmed snapshot with nonzero `missing` as lost. In Step 8,
MLX output writers save only confirmed snapshots observed in that frame; a predicted
box during a miss is still useful in memory but is not a saved observation. With
`min_hits=1`, construction confirms immediately; otherwise a tentative miss resets
the streak without immediate deletion unless `max_age` is exceeded.

#### K08: Plugin entrypoint and errors

`mlx_plugins/kalman.py` forwards constructor options to `KalmanTracker`. `update`
validates the frame index, converts all detections before calling the core, advances its
index, and converts snapshots to `TrackingFrameResult`. It translates `ValueError` into
`MLXUserError` with the original cause. `frame` is accepted for API compatibility but
unused. `reset` clears both core state and the plugin index. A failed update is not a
transactional rollback; reset before reuse.

#### K09: Synthetic contract tests

`tests/test_plugin.py` uses synthetic boxes and lightweight collaborators to test the
public plugin contract. The lifecycle test follows an ID from tentative to confirmed,
then through missing frames and expiry, and verifies that reset restarts IDs.
Neighboring tests cover class separation, invalid inputs, frame ownership, keyword
arguments, frame alignment, and independent sessions. These checks establish software
behavior, not tracking accuracy on a dataset.

#### K10: Per-frame execution

Theory connection: [MLX and plugin responsibilities](#mlx-and-plugin-responsibilities).

`examples/run_observations.py` loads the installed class through
`CreateTrackingAlgorithm` and the documented JSON options. `RunTrackByDetectionCommand`
supplies consecutive frame indices while the example supplies normalized detections.
Three observations exercise confirmation, then an empty update exercises loss. The
`finally` block resets the command and tracker even if an assertion fails. This path
needs no detector; the Deep SORT default encoder still needs its runtime dependencies
and weights.

Each call represents one equally spaced frame, not elapsed wall-clock time. The
empty update advances the frame index without inventing an observation. Resetting
in `finally` ends the session after success or failure; the caller still owns any
images or external resources. Do not retry a failed frame without resetting.

#### K11: Independent benchmark sessions

`examples/session_factory.py` returns a factory that constructs a new plugin and injects
it into `RunTrackingVideo` for each sequence. This keeps identities and histories
separate while forwarding workflow collaborators. The Deep SORT factory shares only its
encoder across sessions; each backend and appearance gallery is new. The Kalman factory
creates independent filters for every session.

### Implementation policies

This guide builds a custom `KalmanIoUTracker` from small NumPy/SciPy components.
It does not wrap MLX's internal tracker classes. A Kalman filter alone is not a complete
multi-object tracker: we add class-aware IoU assignment and identity lifecycle handling.
The result is an educational SORT-style baseline, not an exact reproduction of SORT.
See the [SORT paper](https://arxiv.org/abs/1602.00763).

The filter stores `[cx, cy, width, height, vx, vy, vwidth, vheight]`. Prediction applies
constant velocity and propagates covariance: `x = F x`, `P = F P Fᵀ + Q`.
Correction uses the detection residual and Kalman gain to balance motion and observation
uncertainty. This example uses fixed process/measurement noise; detector confidence is
metadata, not a measurement covariance. Assignment is a separate step after prediction.

#### Association and lifecycle policy

Disallow cross-class and below-threshold pairs before assignment. Dummy unmatched columns
avoid forcing invalid matches; costs prioritize the number of valid matches, then IoU.
New tracks confirm after `min_hits` consecutive observations. Confirmed tracks become lost
on a miss and can recover their ID; tracks expire after more than `max_age` misses.
Predicted widths/heights are kept positive. CPU-only NumPy/SciPy work is sufficient.

#### MLX contract

The public API is `update(*, frame_index, detections, frame=None)` returning
`TrackingFrameResult`, plus `reset()`. Each detection contains pixel-space `xyxy`,
confidence, integer class ID, and an optional label. These examples additionally require
positive box area and scores in [0, 1]. They deliberately require consecutive indices
starting at 1, matching MLX's commands; the general MLX data model also permits index 0.
Call once per frame, including empty frames. No detections means an empty sequence,
not a skipped update. They assume equal time intervals; indices are not timestamps.

IDs are positive, unique across classes, and never reused within a session. Reset clears
tracks and restarts IDs. Returned snapshots are immutable. Lost tracks retain their last
observed confidence/label and `last_seen_frame`; predictions must not be presented as new
measurements. MLX persists only confirmed tracks observed in the current frame.

If an update fails, stop and reset before reusing the session. Neither MLX's command frame
counter nor arbitrary backend updates are transactional.

### Working with the current MLX boundaries

The following points reflect the tracking structure reviewed for these guides. They are
important when you move beyond the basic CLI example. They do not require a fork of MLX.

#### Keep detector configuration separate from tracker configuration

`tracker_config` is passed only to the tracking algorithm. It cannot configure LibreYOLO.
MLX currently reconstructs detector configuration from selected `TrackingRequest` fields;
a separately supplied `adapter` is not forwarded through that path. Do not rely on adding
`adapter` to tracking configuration or `extras`. This does not affect self-contained
adapter detector checkpoints selected through `--model-path`.

For a separate detector adapter, construct the detector with an explicit
`ObjectDetectionRequest(adapter=...)`, then inject it through `RunTrackingVideo(detector=...)`
or `RunObjectDetectionTrackingCommand(detection_model=...)`. Keep the provider, model path,
confidence, image size, and device in the tracking request consistent with that detector:
replay metadata currently comes from the tracking request, not the injected object.
An `adapter` here is a detector feature adapter, not the tracking plugin class.

#### Verify the plugin contract, not just imports

The current factory checks protocol membership, which does not validate full signatures.
The frame command also does not reject a returned frame index that differs from its input.
The tests in Step 6 therefore check keyword-call compatibility, result type, frame alignment,
positive unique IDs, and reset. Retain these tests when replacing the example algorithm.
Treat a successful Step 5 as a construction check, not a complete compatibility check.

If a plugin rejects an input or fails mid-update, stop and reset the session. Do not retry
that frame on the same command: its counter may already have advanced, and backend state
may have changed. A wrapper cannot promise rollback of arbitrary algorithm internals.

#### Give each resource an explicit owner

In `run_observations.py`, the caller owns the command and resets it in `finally`.
The plugin owns track state; it does not open a camera, release caller frames, close a
writer, or manage a detector. Repeated `reset()` calls on these examples are safe.
Deep SORT reset discards session galleries while retaining reusable encoder weights.

The current video session resets tracking and releases sources/sinks during frame-loop
cleanup. Exceptions before that loop, such as an initial reporter failure, can bypass
cleanup. Dataset benchmarking also attempts to release sources/sinks after the session
has done so. When injecting resource-owning components today, make their `release()` /
`close()` operations idempotent, arrange outer `try/finally` cleanup for resources you
create, and preserve the original error if cleanup also fails. Do not assume reset frees
all model weights, or attach camera/storage ownership to the tracking algorithm.

#### Choose the per-frame command for custom storage

`RunTrackingVideo` currently expects file artifacts and always exports replay. Its writer
parameter is not a general database/in-memory sink interface. For a database, queue, or
in-memory consumer, use the per-frame loop from Step 7 and pass each `TrackingFrameResult`
to your own storage component. Keep serialization out of the algorithm. If matching MLX's
saved-observation behavior, store only confirmed tracks whose `last_seen_frame` equals
`result.frame_index`; a lost prediction is not a new observation.

#### Use a session factory for dataset benchmarks today

There is currently no `algorithm_factory` argument on `BenchmarkTrackingDataset`.
Use the `examples/session_factory.py` file from Step 3 through its existing `session_factory`
argument. It constructs a new tracker for each sequence. The Deep SORT version shares one
lazy encoder within a sequential benchmark while keeping track IDs and appearance galleries
separate. Do not share that encoder across concurrent workers without establishing its
thread safety; independent workers can each construct their own factory.

From the project directory, after installing MLX's `tracking` extra, the following is a
complete optional command. Replace the prepared dataset and detector checkpoint paths.
The dataset must already follow MLX's tracking-sequence manifest format. A directory of
arbitrary images is not sufficient. Select a fresh output directory.

```bash
python -m pip install -e '../mlx[tracking]'
python - <<'BENCHMARK'
from examples.session_factory import make_session_factory
from mlx.modes.object_detection.tracking.benchmark import BenchmarkTrackingDataset
from mlx.modes.object_detection.tracking.requests import TrackingBenchmarkRequest, TrackingRequest

request = TrackingBenchmarkRequest(
    dataset_path="/path/to/prepared-tracking-dataset",
    tracking=TrackingRequest(
        provider="libreyolo",
        model_path="/path/to/detector.pt",
        output_path="./benchmark-output",
        display=False,
    ),
    real_time_results=False,
)
result = BenchmarkTrackingDataset(
    request, session_factory=make_session_factory(),
).execute()
print(result.output_path)
BENCHMARK
```

The factory explicitly injects an algorithm, so it replaces the normal tracker/config
selection for those sessions. Change its constructor arguments to configure the benchmark;
`TrackingRequest.tracker_config` is not applied to an already constructed algorithm.
For a separately adapted detector, pass the explicitly constructed detector to
`BenchmarkTrackingDataset(detector=...)` as well. `real_time_results=False` avoids video
compilation/rendering but still writes the normal tracking, evaluation, and replay files.

#### Compose replaceable algorithm components

The Kalman example accepts `filter_factory` in Python. The factory receives an initial
`xyxy` box and returns an object implementing `predict()` and `update(box)`, each returning
an `xyxy` box. This lets motion estimation change without rewriting association or track
lifecycle. JSON cannot contain this callable; inject it from Python or wrap your selected
factory in another external plugin class for CLI use.

The Deep SORT example already accepts an encoder and backend factory. Keep these integration
details behind `components/`; only `mlx_plugins/` should translate MLX types. Extract shared
lifecycle operations when two local algorithms need them, rather than introducing a common
tracker base class or duplicating the whole implementation.

### Refactor backlog for MLX maintainers

These are proposed MLX runtime changes, **not APIs implemented by this guide**. The files
above work with the current API and apply the improvements possible in an external plugin.

| Priority | Proposed change | Why it helps |
| --- | --- | --- |
| 1 | Compose a typed detector request instead of copying selected fields | Prevent supported detector options, including `adapter`, from being lost. |
| 2 | Give each resource one owner and protect initialization with a cleanup scope | Cover early failures and eliminate duplicate cleanup between session and benchmark. |
| 3 | Validate plugin callable compatibility and execution results at the boundary | Report invalid signatures/results with contextual `MLXUserError` messages. |
| 4 | Introduce a narrow result-sink contract and optional artifact post-processing | Support other storage destinations without forcing MOT files and replay. |
| 5 | Add an optional per-sequence tracker factory to benchmarking | Allow composed trackers without replacing session construction. |
| 6 | Inject motion filters and extract proven shared lifecycle operations in built-ins | Make motion replaceable while preserving distinct association algorithms. |

Preserve current CLI behavior, public imports, the existing registry, and default output
artifacts while making these changes. Add portable regression tests for each boundary.
Do not introduce a second generic `Track` dispatcher or force external plugins to inherit
MLX's internal tracking classes.

### Limits and troubleshooting

- Raising `iou_threshold` makes matching stricter; increasing `max_age` permits longer
  gaps but can increase incorrect reacquisition. `min_hits` trades output latency for
  suppression of one-frame false positives.
- IoU fails when objects jump farther than their predicted boxes overlap. Appearance,
  camera-motion compensation, or a different motion model may be necessary.
- Noise is fixed in pixel units, and elapsed time is one update. Resolution changes,
  variable frame intervals, and long occlusion are not handled automatically.
- `frame` is intentionally unused: the tracker needs only supplied detections. This
  makes offline observation replay possible without decoding images.

See also [the MLX tracker extension tutorial](../docs/tutorials/adding-a-tracker.md) and
[the canonical architecture](../ARCHITECTURE.md).

### Prepare and interpret evaluation

Theory connection: [Class-aware evaluation](#class-aware-evaluation).

Create annotations for your actual video, using the dedicated ground-truth schema.
This illustrative `gt.jsonl` row describes one person in frame 1; it is not ground
truth for an arbitrary video. Annotate every evaluated object in every relevant
frame and reuse its `track_id` across frames:

```jsonl
{"schema_version":"mlx.tracking.ground-truth/v1","frame_id":1,"track_id":7,"class_id":1,"label":"person","bounding_box":{"x1":100,"y1":60,"x2":150,"y2":180}}
```

If your detector uses class `2` for person, save this as `class-map.json`:

```json
{"1":2}
```

The map applies the Theory class-ID translation to annotations. Cover every annotated
class, using distinct detector IDs; labels do not change matching. If IDs already
align, omit the map option. Keep all other classes annotated when evaluating them;
filtering detections with `--track-class-id` does not filter ground truth.

Install the evaluation dependency from the same plugin environment:

```bash
python -m pip install -e '../mlx[tracking]'
```

The final commands below select the class-aware evaluator. Its `metrics.json` contains
`pooled` and `per_class` results. Compare `class_id` entries with the mapped IDs:
a wrong-class box contributes `false_positives` in the predicted class and `misses`
in the annotated class, even when the overlap meets `--benchmark-iou`. An identity
change is counted in `id_switches`; matching does not require equal numeric IDs.

Read each class's `recall` alongside its observation count. The Theory example's
nine matches and one miss produce pooled recall `0.9`: the metric engine combines
class-separated accumulators rather than averaging the two class recalls. Check
prediction-only classes too. `null` scores mean a metric is undefined and appear
as dashes in the CLI/replay. Replay displays the annotated classes and both score levels.

Let playback finish to write evaluation. Pressing `q` or `Esc` stops early and skips
metrics; on overwrite, old metrics are removed. For offline reevaluation, replace
`120` below with the full video's evaluated frame count, including frames after the
last detection. This keeps misses and empty trailing frames aligned. The class-agnostic
command instead ignores categories and cannot establish classification correctness.
For exact schemas and dataset commands, see [tracking evaluation](../docs/tracking-evaluation.md).

### Run with MLX

After completing Steps 1–6, run the commands below from your
`custom-tracking-kalman-filter/` project directory. MLX, its LibreYOLO integration,
and your plugin must be installed in this project's virtual environment as shown
in Step 4. Replace the model and video placeholders with existing files; the guide
does not generate a detector checkpoint or a video.

Activate the environment and inspect the CLI options:

```bash
source .venv/bin/activate
python -m mlx --mode track --help
```

Run your custom tracker on a video using CPU inference:

```bash
python -m mlx --mode track --action run \
  --provider libreyolo \
  --model-path "/path/to/detector.pt" \
  --file-path "/path/to/video.mp4" \
  --device cpu --confidence 0.25 \
  --tracker custom_tracking.mlx_plugins.kalman:KalmanIoUTracker \
  --tracker-config configs/kalman.json \
  --output ./tracking-output-kalman-filter \
  --no-display
```

The `--tracker` reference selects the class you built, and `--tracker-config` loads
its constructor settings. Use a supported LibreYOLO checkpoint for `--model-path`.
The Kalman plugin uses bounding-box detections and needs no appearance encoder;
MLX still runs the detector on each video frame.

On success, `tracking-output-kalman-filter/` contains `tracks.jsonl`, `tracks.txt`,
`replay.json`, and `replay.html`. Open `replay.html` in a browser to inspect the
trajectories. Initial tentative tracks and lost predictions are not saved as
confirmed observations. Remove `--no-display` to show the live tracking window.
For another run, choose a fresh `--output` directory; add `--overwrite` only when
you intend to replace the previous output. See [Step 8](#step-8-track-a-real-video-through-mlx)
for output details and optional evaluation.

#### Live display with legacy class-agnostic evaluation

After installing the tracking extra above, supply matching 10-column MOT annotations.
The absence of `--no-display` opens the OpenCV window on a GUI-capable machine:

```bash
python -m mlx --mode track --action run \
  --provider libreyolo --model-path "/path/to/detector.pt" \
  --file-path "/path/to/video.mp4" --device cpu \
  --tracker custom_tracking.mlx_plugins.kalman:KalmanIoUTracker \
  --tracker-config configs/kalman.json \
  --ground-truth "/path/to/gt.txt" \
  --output ./tracking-mot-evaluation
```

#### Live display with class-aware evaluation

Replace the annotation/map paths with your prepared files. Omit `--class-map` when
annotation and detector IDs already agree. Evaluation is saved after playback finishes:

```bash
python -m mlx --mode track --action run \
  --provider libreyolo --model-path "/path/to/detector.pt" \
  --file-path "/path/to/video.mp4" --device cpu \
  --tracker custom_tracking.mlx_plugins.kalman:KalmanIoUTracker \
  --tracker-config configs/kalman.json \
  --ground-truth "/path/to/gt.jsonl" --ground-truth-format mlx-jsonl \
  --evaluation-mode class-aware --class-map "/path/to/class-map.json" \
  --benchmark-iou 0.5 --output ./tracking-class-evaluation
```

#### Reevaluate saved predictions without inference

Use the same annotations and map, and replace `120` with the actual frame count:

```bash
python -m mlx --mode track --action evaluate \
  --tracking-jsonl ./tracking-class-evaluation/tracks.jsonl \
  --ground-truth "/path/to/gt.jsonl" --ground-truth-format mlx-jsonl \
  --evaluation-mode class-aware --class-map "/path/to/class-map.json" \
  --frame-count 120 --benchmark-iou 0.5 --output ./tracking-reevaluation
```

This writes a new `metrics.json` without modifying the original run or replay.
Use a fresh output directory or explicitly add `--overwrite` to replace prior results.

#### Benchmark a prepared class-aware dataset

From this plugin project's environment, select one ready dataset directory from
[your local collection](../docs/tracking-evaluation.md#organize-a-local-collection-with-an-archive).
Do not select the collection parent or its `tmp` archive. The example assumes that
both the annotations and your detector use class `0` for person:

```bash
python -m mlx --mode track --action benchmark \
  --dataset "$HOME/datasets/tracking/MOT16" \
  --provider libreyolo --model-path "/path/to/detector.pt" --device cpu \
  --tracker custom_tracking.mlx_plugins.kalman:KalmanIoUTracker \
  --tracker-config configs/kalman.json --track-class-id 0 \
  --evaluation-mode class-aware \
  --output "$HOME/datasets/tracking-results/kalman-filter-MOT16-run-01"
```

The sequence manifests select labeled JSONL and the default person-class map.
The default path displays trajectories in OpenCV and saves annotated videos;
metrics are written after each complete sequence. Add `--no-display` for saved
video without a window, or `--real-time-results False` for evaluation without video
rendering. A different detector person ID requires both `--track-class-id` and a
`--class-map` override. The linked collection instructions show that mapping.
Keep the output outside the dataset directory and choose a fresh path per run.
