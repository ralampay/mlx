"""Inventory calls use caller registries without affecting later invocations."""


def test_custom_model_inventories():
    from mlx.modes.autoencoder.model_registry import AutoencoderRegistry
    from mlx.modes.autoencoder.runner import run_autoencoder
    from mlx.modes.segmentation.models.registry import SegmentationModelRegistry
    from mlx.modes.segmentation.runner import run_segmentation
    from mlx.modes.time_series.registry import TemporalModelRegistry
    from mlx.modes.time_series.runner import run_time_series

    config = {"action": "ls-models", "output_format": "json", "names_only": True}
    custom = AutoencoderRegistry({"custom": "unused:Model"})
    assert [r["name"] for r in run_autoencoder(config, model_registry=custom)] == ["custom"]
    assert "custom" not in {r["name"] for r in run_autoencoder(config)}
    segmentation = SegmentationModelRegistry({"custom": "unused:Builder"})
    assert [r.name for r in run_segmentation(config, model_registry=segmentation)] == ["custom"]
    temporal = TemporalModelRegistry({}).register("custom", "mlx.modes.time_series.models:TimeVAEDefinition")
    assert [r["name"] for r in run_time_series(config, model_registry=temporal)] == ["custom"]


def test_custom_retrieval_inventories():
    from mlx.modes.text_embedding.metric_registry import RetrievalMetricRegistry
    from mlx.modes.text_embedding.vector_store.registry import VectorStoreRegistry
    from mlx.modes.text_embedding.runner import run_text_embedding

    registries = {
        "metric_registry": RetrievalMetricRegistry({"custom": "unused:score"}),
        "vector_store_registry": VectorStoreRegistry({"custom": "unused:factory"}),
    }
    for action in ("ls-metrics", "ls-vector-stores"):
        config = {"action": action, "output_format": "json"}
        assert [r.name for r in run_text_embedding(config, **registries)] == ["custom"]
        assert "custom" not in {r.name for r in run_text_embedding(config)}
