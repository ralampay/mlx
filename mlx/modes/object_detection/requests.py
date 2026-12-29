from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from mlx.core.requests import ConfigRequest


@dataclass(frozen=True)
class ObjectDetectionRequest(ConfigRequest):
    provider: str = "ultralytics"
    model: Optional[str] = None
    model_path: Optional[str] = None
    device: str = "cpu"
    height: int = 640
    width: int = 640
    confidence: float = 0.25
    adapter: Optional[str] = None

@dataclass(frozen=True)
class TrainObjectDetectionRequest(ObjectDetectionRequest):
    dataset_path: str = "./tmp/dataset"
    dataset_s3_uri: Optional[str] = None
    dataset_cache_dir: str = "~/.cache/mlx/datasets"
    output_path: Optional[str] = None
    epochs: int = 100
    batch_size: int = 16
    use_best: bool = True
    run_name: Optional[str] = None
    pretrained: bool = False
    distiller: Optional[str] = None
    distill_loss: Optional[str] = None
    distill_weight: Optional[float] = None
    distill_temperature: Optional[float] = None
    distill_mask_ratio: Optional[float] = None
    incremental_adapter: bool = False
    incremental_adapter_train_only: bool = False
    incremental_adapter_type: Optional[str] = None
    optimizer: str = "auto"
    nbs: int = 64
    warmup_epochs: float = 3.0
    amp: bool = True
    lr0: Optional[float] = None
    loss_clip: Optional[float] = None
    random_seed: Optional[int] = None
    plots: bool = True
    save_period: int = -1
    validate_after_training: bool = False
    validation_split: str = "val"
    validation_confidence: float = 0.001
    validation_iou: float = 0.6
    validation_max_detections: int = 300
    workers: Optional[int] = None
    eval_interval: Optional[int] = None
    no_aug_epochs: Optional[int] = None
    patience: Optional[int] = None
    max_labels: Optional[int] = None


@dataclass(frozen=True)
class FineTuneObjectDetectionRequest(TrainObjectDetectionRequest):
    """Train an object detector from an explicitly supplied checkpoint."""


@dataclass(frozen=True)
class BenchmarkObjectDetectionRequest(ObjectDetectionRequest):
    confidence: float = 0.001
    dataset_path: str = "./tmp/dataset"
    output_path: Optional[str] = None
    batch_size: int = 16
    split: str = "test"
    iou: float = 0.6
    max_detections: int = 300
    workers: int = 4
    save_predictions: bool = True
    plots: bool = True
    verbose: bool = True


@dataclass(frozen=True)
class ConvertObjectDetectionRequest(ObjectDetectionRequest):
    output_path: Optional[str] = None


@dataclass(frozen=True)
class StreamObjectDetectionRequest(ObjectDetectionRequest):
    source: str = "camera"
    file_path: Optional[str] = None
    camera_index: int = 0
    frame_skip: int | str | None = None


@dataclass(frozen=True)
class ListObjectDetectionModelsRequest(ConfigRequest):
    provider: str = "ultralytics"
