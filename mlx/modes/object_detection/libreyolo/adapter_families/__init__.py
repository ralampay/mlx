"""Resolve adapter foundations independently of the feature adapter registry."""

from dataclasses import dataclass
from typing import Callable

from torch import nn

from mlx.core.exceptions import MLXUserError
from . import libreyolo26, yolox


@dataclass(frozen=True)
class AdapterDetectorFamily:
    name: str
    sizes: tuple[str, ...]
    build_model: Callable[[str, int], nn.Module]
    select_targets: Callable[..., dict[str, int]]
    supports_experiments: bool = False
    allow_legacy_metadata: bool = False


YOLOX = AdapterDetectorFamily(
    "yolox", tuple("ntsmlx"), yolox.build_model, yolox.select_targets,
    supports_experiments=True, allow_legacy_metadata=True,
)
LIBREYOLO26 = AdapterDetectorFamily(
    "libreyolo26", ("n", "s", "m", "l", "xl"), libreyolo26.build_model, libreyolo26.libreyolo26_targets,
)


def resolve_adapter_family(model_name: str, *, experiment: bool = False) -> AdapterDetectorFamily:
    families = (YOLOX, LIBREYOLO26)
    name, _, size = model_name.rpartition("-")
    for family in families:
        if name == family.name and size in family.sizes:
            if experiment and not family.supports_experiments:
                raise MLXUserError(
                    f"{model_name} supports adapter-verify only. Training and calibration are unavailable."
                )
            return family
    names = ", ".join(f"{family.name}-{size}" for family in families for size in family.sizes)
    raise MLXUserError(f"Unknown adapter model {model_name!r}. Choose --model from {names}.")
