# Research adapter ownership and portable exports

New research adapter implementations belong to MLX's
`mlx.modes.object_detection.feature_adapters`. MLX verifies initialization, gradients and
checkpoint round trips directly for each registered feature adapter.
These modules originate in this project's LibreYOLO worktree, licensed MIT by
Libre YOLO Contributors. The original license is retained beside the modules.

YOLOX target selection belongs to `libreyolo.adapter_targets` inside the MLX
object-detection mode, while generic feature modules have no provider dependency.
See the repository's canonical [architecture](../../ARCHITECTURE.md).

## Loading a complete adapter detector

The `mlx-yolox-adapter-detector-v1` checkpoint includes all foundation and adapter
tensors. It does not need the foundation file at its historical path and does
not pickle a custom module instance. MLX's LibreYOLO inference integration detects
this format from checkpoint metadata, so camera/video inference accepts it directly:

```bash
mlx --mode object_detection --action infer-video --provider libreyolo \
  --model-path ./adapter-detector.pt --file-path ./video.mp4 --device cuda:0
```

Do not supply `--adapter` with this format; that option is for a separate adapter
and its exact foundation. On ROCm PyTorch, use the same `cuda:0` device name.
Ordinary checkpoints and ONNX retain provider loading. Training, conversion, and
benchmark actions do not use this embedded-adapter inference loader.

For direct Python use, load it with MLX's command:

```python
from pathlib import Path
from mlx.modes.object_detection.libreyolo.adapter_checkpoint import LoadAdapterDetector

detector = LoadAdapterDetector(
    Path("./adapter-detector.pt"), device="cuda"
).execute()
result = detector.predict("image.jpg")
```

CUDA requests fail explicitly when unavailable. CPU is supported for inspection
and tests. The exporter selects the highest validation AP50–95 over the requested
seeds, breaks ties by lower seed, verifies reconstruction, and backs up an existing
destination before atomic replacement. Test scores never select the export.
