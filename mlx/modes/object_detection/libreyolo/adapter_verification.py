"""CPU foundation verification with optional in-memory adapter injection."""

import torch

from mlx.core.exceptions import MLXUserError
from ..adapter_tensors import _flatten_tensors
from ..feature_adapters import count_parameters, inject_adapters
from .adapter_backend import VerifyFoundationCheckpoint
from .adapter_families import resolve_adapter_family


def _identity_error(model: torch.nn.Module, inject) -> float:
    model.eval()
    device = next(model.parameters()).device
    sample = torch.randn(1, 3, 128, 128, device=device)
    with torch.inference_mode():
        expected = _flatten_tensors(model(sample))
    # Modules created under inference_mode contain inference tensors that
    # optimizers cannot update. Injection must happen in normal mode.
    inject()
    model.eval()
    with torch.inference_mode():
        actual = _flatten_tensors(model(sample))
    if not expected or len(expected) != len(actual) or any(
        left.shape != right.shape for left, right in zip(expected, actual)
    ):
        raise MLXUserError("Adapter injection changed the detector output structure")
    errors = [(left - right).abs().max() for left, right in zip(expected, actual)]
    return float(torch.stack(errors).max().item())


def inject_verified(model, family, method, target, *, registry, **options):
    """Apply the same placement and identity checks for verification and training."""
    targets = family.select_targets(model, target, method, registry=registry)
    error = _identity_error(
        model, lambda: inject_adapters(model, method, targets, registry=registry, **options),
    )
    if error != 0.0:
        raise MLXUserError(f"Identity verification failed for {method}: max error {error}")
    return targets, error


class PrepareAdapterModel:
    """Load a detector and check that injection preserves its initial outputs."""

    def __init__(self, model_name, checkpoint, adapter, *, target="neck", reduction=8,
                 rank=8, alpha=1.0, train_head=False, registry=None):
        self.model_name = model_name
        self.checkpoint = checkpoint
        self.adapter = adapter
        self.target = target
        self.registry = registry
        self.options = dict(reduction=reduction, rank=rank, alpha=alpha, train_head=train_head)

    def execute(self):
        family = resolve_adapter_family(self.model_name)
        model, info = VerifyFoundationCheckpoint(self.model_name, self.checkpoint).execute()
        try:
            targets, error = inject_verified(
                model, family, self.adapter, self.target, registry=self.registry, **self.options,
            )
        except (AttributeError, ValueError, TypeError, RuntimeError) as exc:
            raise MLXUserError(
                f"Cannot verify {self.adapter!r} on {self.model_name}: {exc}"
            ) from exc
        return model, {
            **info,
            "adapter": self.adapter,
            "adapter_target": self.target,
            "injected_modules": list(targets),
            "identity_error": error,
            "parameter_counts": count_parameters(model),
        }
