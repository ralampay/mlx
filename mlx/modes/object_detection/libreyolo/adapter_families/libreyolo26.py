"""Detection-only LibreYOLO26 construction and CSP-PAFPN placement."""

from torch import nn

from ...feature_adapters import DEFAULT_FEATURE_ADAPTER_REGISTRY

_PROJECTIONS = (
    "neck.lat3.conv",
    "neck.lat4.conv",
    "neck.lat5.conv",
    *(f"neck.{stage}.{projection}.conv"
      for stage in ("fpn_p4", "fpn_p3", "pan_p4", "pan_p5")
      for projection in ("in_proj", "out_proj")),
)


def build_model(size, num_classes):
    from libreyolo.models.libreyolo26.nn import LibreYOLO26Model

    return LibreYOLO26Model(size=size, num_classes=num_classes, task="detect")


def libreyolo26_targets(model: nn.Module, placement: str = "neck",
                        adapter: str = "drax-residual-fusion", *, registry=None) -> dict[str, int]:
    """Require all lateral and CSP projections, excluding pooling and attention."""
    if getattr(model, "task", None) != "detect":
        raise ValueError("LibreYOLO26 adapters require a detection model")
    if placement != "neck":
        raise ValueError("LibreYOLO26 currently supports only --adapter-target neck")
    definition = (registry or DEFAULT_FEATURE_ADAPTER_REGISTRY).resolve(adapter)
    if definition.attachment != "conv":
        raise ValueError(f"LibreYOLO26 neck placement requires a convolution adapter, got {adapter!r}")
    targets = {}
    for path in _PROJECTIONS:
        try:
            module = model.get_submodule(path)
            definition.validate(module, getattr(module, "out_channels", 0))
        except (AttributeError, ValueError) as exc:
            raise ValueError(f"Incompatible LibreYOLO26 projection {path}: {exc}") from exc
        targets[path] = module.out_channels
    return targets
