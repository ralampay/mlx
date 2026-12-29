# Local feature distillation

MLX can train a LibreYOLO detector with a frozen detector teacher, either from
random initialization or by fine-tuning a student checkpoint. The teacher runs
only during training. The student remains independently usable for inference.
Package ownership and data flow are documented in [ARCHITECTURE.md](../../ARCHITECTURE.md).

## Train locally

Install the `object-detection-libreyolo` extra and choose compatible teacher and student architectures.

```bash
python -m mlx --mode object-detection --action train --provider libreyolo \
  --model yolox-l --dataset ./data/data.yaml --output ./runs/student \
  --distiller ./models/teacher.pt --distill-loss cwd --no-pretrained
```

For fine-tuning, use `--action fine-tune --model-path ./models/student.pt`.

## CLI and Python interface

`--distiller` is the teacher path, while `--model-path` initializes the student.
Distillation supports local object-detection `train` and `fine-tune` with
`--provider libreyolo`. Other providers, AWS runs, and inference actions reject
these options. Without a teacher, normal training behavior is unchanged.

| Option | Default with teacher | Meaning |
|---|---|---|
| `--distiller PATH` | Required to enable | Existing local teacher `.pt` |
| `--distill-loss cwd\|mgd` | `cwd` | Feature-distillation objective |
| `--distill-weight FLOAT` | CWD: 1.0; MGD: 0.00002 | Positive loss weight |
| `--distill-temperature FLOAT` | 1.0 | Positive CWD temperature, CWD only |
| `--distill-mask-ratio FLOAT` | 0.65 | MGD mask fraction in `[0,1)`, MGD only |

The CLI defaults to CWD and accepts `--distill-loss mgd` for MGD. If weight is
omitted, the selected method's default applies; CWD's weight is not reused for MGD. CLI fields are also
available on `TrainObjectDetectionRequest` and `FineTuneObjectDetectionRequest`
for direct Python calls through the existing training commands.

CWD compares channel-wise spatial distributions at the three YOLOX neck outputs
(P3/P4/P5). Both L variants expose matching 256/512/1024 channels. This is feature
distillation, not matching final class scores or predicted boxes. The objective
is detection loss plus weighted feature loss. MGD instead reconstructs teacher
features using training-only generator modules. Teacher features are detached;
only student and applicable distillation-module parameters are optimized.

`distillation.json` records the teacher SHA-256 and effective loss settings.
Resume requires matching contents/settings and this provenance file. Relocating
an identical teacher is allowed. To add distillation to an ordinary checkpoint,
use explicit fine-tuning in a new output, not resume. Preserve the original run
configuration when resuming; changing epochs can alter scheduling semantics.

Prediction loads the student independently of the teacher. Full training
checkpoints can also contain optimizer and distiller state for recovery.

## Verification

Focused MLX tests cover CLI/request mapping, invalid options, resume provenance,
and provider forwarding.
An opt-in offline synthetic test exercises real CWD/MGD scratch training,
fine-tuning, recovery, frozen teacher parameters, and student-only reload:

```bash
MLX_DISTILLATION_SMOKE=1 python -m pytest -q tests/test_distillation_integration.py
```

This uses tiny CPU models and verifies integration, not full-size GPU throughput,
convergence, or accuracy. LibreYOLO is reused without source modifications.
