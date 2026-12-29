"""Default adapter infrastructure; alternative backends are injected by Python callers."""


def create_experiment_backend():
    from .libreyolo.adapter_execution import LibreYOLOExperimentBackend
    return LibreYOLOExperimentBackend()


def create_transfer_backend():
    from .libreyolo.transfer_backend import LibreYOLOTransferBackend
    return LibreYOLOTransferBackend()


ADAPTER_ACTIONS = frozenset({
    "adapter-verify", "adapter-prepare", "adapter-calibrate", "adapter-experiment",
    "adapter-report", "adapter-slice-predict", "adapter-slice-report",
})


def run_adapter_action(config):
    """Construct only the inputs and dependencies needed by the selected action."""
    from mlx.core.exceptions import MLXUserError
    from .adapter_configuration import adapter_path

    action = config.get("action")
    if action not in ADAPTER_ACTIONS:
        raise MLXUserError(f"Unsupported adapter action: {action!r}")
    if action == "adapter-verify":
        from .libreyolo.adapter_backend import VerifyFoundationCheckpoint
        from .libreyolo.adapter_verification import PrepareAdapterModel

        name = config.get("model") or "yolox-l"
        checkpoint = adapter_path(config, "model_path", "--checkpoint")
        if config.get("adapter"):
            command = PrepareAdapterModel(
                name, checkpoint, config["adapter"], target=config.get("adapter_target", "neck"),
                reduction=config.get("adapter_reduction", 8), rank=config.get("adapter_rank", 8),
                alpha=config.get("adapter_alpha", 1.0), train_head=config.get("train_head", False),
            )
        else:
            command = VerifyFoundationCheckpoint(name, checkpoint)
        _, info = command.execute()
        return info
    if action == "adapter-prepare":
        from .adapter_data import PrepareDawnAdapterDataset
        return PrepareDawnAdapterDataset(
            adapter_path(config, "dataset_path", "--dataset"),
            adapter_path(config, "output_path", "--output"),
            seed=config.get("random_seed") if config.get("random_seed") is not None else 42,
        ).execute()
    if action == "adapter-report":
        from .adapter_report import GenerateAdapterReport
        return GenerateAdapterReport(
            adapter_path(config, "output_path", "--output"),
            baseline_study=config.get("baseline_study"),
            comparison_method=config.get("comparison_method") or "drax",
        ).execute()
    if action in {"adapter-slice-predict", "adapter-slice-report"}:
        from .adapter_slices import AdapterSliceRequest, CacheAdapterSlicePredictions, GenerateAdapterSliceReport
        command = CacheAdapterSlicePredictions if action == "adapter-slice-predict" else GenerateAdapterSliceReport
        return command(
            AdapterSliceRequest.from_config(config),
            **({"backend": create_slice_backend()} if action == "adapter-slice-predict" else {}),
        ).execute()
    from .adapter_experiment import AdapterExperimentRequest, RunAdapterExperiment
    request = AdapterExperimentRequest.from_config(config)
    if action == "adapter-calibrate":
        from .libreyolo.adapter_execution import CalibrateAdapterExperiment
        return CalibrateAdapterExperiment(request).execute()
    return RunAdapterExperiment(request, backend=create_experiment_backend()).execute()


def create_slice_backend():
    from .libreyolo.adapter_slice_backend import LibreYOLOSliceBackend
    return LibreYOLOSliceBackend()
