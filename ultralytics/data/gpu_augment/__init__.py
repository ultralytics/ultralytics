# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""GPU training augmentation for YOLO detection (``gpu_aug=True``), equivalent to the CPU ``v8_transforms`` path."""

from .pipeline import GPUAugDataset, GPUAugLoader, GPUAugment, check_gpu_aug_args

__all__ = ("GPUAugDataset", "GPUAugLoader", "GPUAugment", "check_gpu_aug_args")
