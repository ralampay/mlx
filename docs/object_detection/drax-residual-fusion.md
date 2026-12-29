# DRAX residual fusion adapter

`drax-residual-fusion` is implemented in MLX's `object_detection/feature_adapters/residual_fusion.py`
and exposed through MLX's existing adapter experiment flow. See
[ARCHITECTURE.md](../../ARCHITECTURE.md) for ownership and data flow.

The adapter uses a down-projection, channel LayerNorm at each pixel, SiLU,
local and dilated depthwise 3x3 filters, and a two-channel spatial softmax gate.
It adds the fused spatial update to the compressed features before SiLU and the
up-projection. There is no intermediate dense mixer or LoRA branch. The frozen
base convolution remains the outer bypass. Gates start equally weighted;
the zero-initialized up-projection preserves foundation outputs exactly.
A singleton bottleneck uses LayerNorm's affine parameters without normalization
because centering a single channel would erase its input.

## Verify injection without training

Use a LibreYOLO installation that provides `libreyolo.models.libreyolo26` and a
metadata-wrapped detection checkpoint matching the requested size. Supported aliases
are `libreyolo26-n`, `libreyolo26-s`, `libreyolo26-m`, `libreyolo26-l` and
`libreyolo26-xl`. The Ultralytics `yolo26` alias belongs to a different provider.

```bash
python -m mlx --mode object-detection --action adapter-verify \
  --model libreyolo26-n --checkpoint /path/to/foundation.pt \
  --adapter drax-residual-fusion --adapter-target neck \
  --adapter-reduction 16 --adapter-alpha 1 --format json
```

Omit `--adapter` to check only the foundation. With an adapter, MLX compares
outputs on the same synthetic 128×128 input before and after injection on CPU.
No dataset, output directory or GPU is required. The checkpoint is unchanged.
Look for `identity_error` of zero, 11 paths in `injected_modules` and the
post-injection `parameter_counts`. The top-level `parameters` count describes
the foundation. By default only adapter parameters are trainable. Add
`--train-head` to include the head in the trainable count.

To keep the injected PyTorch model in memory, call the command directly.

```python
from mlx.modes.object_detection.libreyolo.adapter_verification import PrepareAdapterModel

model, report = PrepareAdapterModel(
    "libreyolo26-n", "/path/to/foundation.pt",
    "drax-residual-fusion", reduction=16,
).execute()
print(report["parameter_counts"])
```

LibreYOLO26 supports neck verification only. Placement covers `lat3`, `lat4`,
`lat5` and the input and output projections of `fpn_p4`, `fpn_p3`, `pan_p4`
and `pan_p5`. Pooling, attention, downsampling, backbone and head receive no
adapters. Training, calibration and adapted checkpoint export or reload are
currently available only for YOLOX.

## YOLOX training handoff

MLX registers the adapter. Add these options to the existing YOLOX experiment invocation:

```text
--adapter drax-residual-fusion --adapter-reduction 16 --adapter-alpha 1 --adapter-target neck
```

For Python callers, use `inject_adapters(model, "drax-residual-fusion", targets,
reduction=16, alpha=1.0, train_head=True)` with targets obtained through
`yolox_targets(model, "neck", "drax-residual-fusion")`. Set `train_head` to match
the comparison protocol. The direct class defaults to reduction 16; shared CLI
and injection defaults remain 8, so specify 16 explicitly. Rank is unused.
Keep checkpoint, dataset, head policy, batch size, seeds and training schedule
matched to the baselines. Use a fresh output directory. Existing study queues
are not modified automatically. No accuracy improvement has yet been measured.

## Parameter comparison

Counts use YOLOX-L's same 26 neck convolution targets. Adapter counts include
all trainable weights and biases. The six-class head contributes 7,552,801
parameters when fully trained; frozen foundation parameters are excluded.

| Method | Adapter parameters | Adapter + six-class head | New adapter savings versus method |
| --- | ---: | ---: | --- |
| LoRA-8 | 178,176 | 7,730,977 | 783,548 more (5.40x adapter size) |
| LoRA-100 | 2,227,200 | 9,780,001 | 1,265,476 fewer (56.8%) |
| DRAX spatial, reduction 8 | 2,056,724 | 9,609,525 | 1,095,000 fewer (53.2%) |
| DRAX residual fusion, reduction 16 | 961,724 | 8,514,525 | Reference |

Per adapted convolution, with input/output channels I/O and hidden width
h = max(1, floor(I / reduction)), the new adapter has
`h * (I + O) + 25 * h + O + 2` trainable parameters.
Use `adapter-verify` with your YOLOX checkpoint to measure its parameter counts.
