from __future__ import annotations

from typing import Any

from mlx.core.commands import NullWorkflowReporter
from mlx.core.exceptions import MLXUserError
from mlx.core.configuration import load_component_options, with_explicit_options
from mlx.modes.autoencoder.commands import (
    EmbedAutoencoder,
    ListAutoencoderLosses,
    ListAutoencoderModels,
    TrainAutoencoder,
)
from mlx.modes.autoencoder.presentation import RichAutoencoderReporter, display_inventory
from mlx.modes.autoencoder.requests import AutoencoderEmbedRequest, AutoencoderTrainRequest


def _reporter(config):
    return (
        NullWorkflowReporter()
        if config.get("output_format") == "json"
        else RichAutoencoderReporter()
    )


def _train(config: dict[str, Any], **registries):
    values = _mode_defaults(config, training=True)
    values["loss"] = values.get("loss") or "mse"
    for key in ("autoencoder_config", "loss_config"):
        values[key] = load_component_options(values.get(key), purpose=key)
    return TrainAutoencoder(
        AutoencoderTrainRequest.from_config(values), reporter=_reporter(config), **registries
    ).execute()


def _embed(config: dict[str, Any]):
    values = _mode_defaults(config, training=False)
    if "model" not in set(config.get("_explicit_options") or ()):
        values["model"] = None
    return EmbedAutoencoder(
        AutoencoderEmbedRequest.from_config(values), reporter=_reporter(config)
    ).execute()


def _mode_defaults(config: dict[str, Any], *, training: bool) -> dict[str, Any]:
    values = dict(config)
    explicit = set(config.get("_explicit_options") or ())
    defaults = {
        "batch_size": 64,
        "workers": 0,
        "random_seed": 42,
        "hidden_dim": 256,
        "bottleneck_dim": 128,
    }
    if training:
        defaults.update({"epochs": 50, "lr": 0.001, "val_ratio": 0.2})
    for name, value in defaults.items():
        if name not in explicit:
            values[name] = value
    return values


def _list_models(config: dict[str, Any], **options):
    values = ListAutoencoderModels(**options).execute()
    if config.get("output_format") != "json":
        display_inventory("Autoencoder Models", values)
    return values


def _list_losses(config: dict[str, Any], **options):
    values = ListAutoencoderLosses(**options).execute()
    if config.get("output_format") != "json":
        display_inventory("Autoencoder Loss Functions", values)
    return values


ACTION_HANDLERS = {
    "embed": _embed,
    "ls-loss-functions": _list_losses,
    "ls-losses": _list_losses,
    "ls-models": _list_models,
    "train": _train,
}


def run_autoencoder(config: dict[str, Any], *, model_registry=None, loss_registry=None):
    config = with_explicit_options(config)
    action = config.get("action") or "ls-models"
    handler = ACTION_HANDLERS.get(action)
    if handler is None:
        raise MLXUserError(
            f"Unsupported action '{action}' for autoencoder. Available actions: "
            + ", ".join(sorted(ACTION_HANDLERS))
            + "."
        )
    options = {}
    if action == "train":
        if model_registry is not None:
            options["model_registry"] = model_registry
        if loss_registry is not None:
            options["loss_registry"] = loss_registry
    elif action == "ls-models" and model_registry is not None:
        options["registry"] = model_registry
    elif action in {"ls-loss-functions", "ls-losses"} and loss_registry is not None:
        options["registry"] = loss_registry
    return handler(config, **options)


__all__ = ["run_autoencoder"]
