"""Standard YOLOX detector construction and placement."""

import torch
from torch import nn

from mlx.core.exceptions import MLXUserError
from .. import adapter_targets


def build_model(size, num_classes):
    from libreyolo.models.yolox.nn import LibreYOLOXModel

    return LibreYOLOXModel(config=size, nb_classes=num_classes)


def select_targets(model, placement, adapter, *, registry=None):
    return adapter_targets.yolox_targets(model, placement, adapter, registry=registry)


class _AdapterYOLOXTrainerMixin:
    """Keep frozen BN statistics and trainable counts fixed during setup."""

    def _train_epoch(self, epoch):
        if not getattr(self.wrapper_model, "_adapter_measure_epochs", False):
            return super()._train_epoch(epoch)
        import time
        gpu = self.device.type == "cuda"
        if gpu:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        started = time.perf_counter()
        result = super()._train_epoch(epoch)
        if gpu:
            torch.cuda.synchronize(self.device)
        self.wrapper_model._adapter_epoch_cuda.append({
            "epoch": epoch + 1,
            "epoch_seconds": time.perf_counter() - started,
            "peak_cuda_memory_mb": torch.cuda.max_memory_allocated(self.device) / 2**20 if gpu else None,
            "peak_cuda_reserved_mb": torch.cuda.max_memory_reserved(self.device) / 2**20 if gpu else None,
        })
        return result

    def _apply_freeze_config(self):
        super()._apply_freeze_config()
        expected = getattr(self.wrapper_model, "_adapter_expected_trainable", None)
        actual = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        if expected is not None and actual != expected:
            raise MLXUserError(f"Adapter trainable parameter count changed during trainer setup: "
                               f"expected {expected}, found {actual}. Check checkpoint loading and freeze settings.")
        self._frozen_bn_modules = tuple(module for module in self.model.modules()
            if isinstance(module, nn.modules.batchnorm._BatchNorm)
            and all(not p.requires_grad for p in module.parameters()))


def build_experimental_yolox(raw, info, device):
    from libreyolo.models.yolox.model import LibreYOLOX
    from libreyolo.models.yolox.trainer import YOLOXTrainer

    class AdapterYOLOXTrainer(_AdapterYOLOXTrainerMixin, YOLOXTrainer):
        pass

    class ExperimentalYOLOX(LibreYOLOX):
        def _trainer_class(self):
            return AdapterYOLOXTrainer

    wrapper = ExperimentalYOLOX(model_path=None, size=info["size"], nb_classes=info["nc"], device=device)
    wrapper.model = raw.to(wrapper.device)
    wrapper.names = {int(key): value for key, value in info["classes"].items()}
    wrapper.model_path = str(info["checkpoint"])
    return wrapper
