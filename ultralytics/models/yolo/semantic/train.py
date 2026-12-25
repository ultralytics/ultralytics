# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import numpy as np

from ultralytics.data.utils import add_polygon_background
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import SemanticSegmentationModel
from ultralytics.utils import LOGGER
from ultralytics.utils.plots import Plots

from .val import SemanticSegmentationValidator


class SemanticSegmentationTrainer(DetectionTrainer):
    """Trainer for YOLO semantic segmentation models.

    This trainer handles semantic segmentation training, including dataset building, model initialization, and
    validation setup.

    Examples:
        >>> from ultralytics.models.yolo.semantic import SemanticSegmentationTrainer
        >>> args = dict(model="yolo26n-sem.yaml", data="cityscapes8.yaml", epochs=3)
        >>> trainer = SemanticSegmentationTrainer(overrides=args)
        >>> trainer.train()
    """

    task = "semantic"
    model_cls = SemanticSegmentationModel
    validator_cls = SemanticSegmentationValidator

    def get_dataset(self):
        """Parse the dataset YAML and add background metadata for polygon labels when required."""
        return add_polygon_background(super().get_dataset())

    def set_class_weights(self):
        """Compute pixel-frequency class weights; skipped for binary (nc==1, unweighted BCE in the loss)."""
        if self.data["nc"] > 1:
            super().set_class_weights()

    def get_class_counts(self, max_masks=None):
        """Return per-class pixel counts from training masks, optionally sampled to max_masks."""
        nc = self.data["nc"]
        k = 2 if nc == 1 else nc  # binary masks store the class as 1 and background as 0
        pixel_counts = np.zeros(k, dtype=np.int64)
        dataset = self.train_loader.dataset
        labels = getattr(dataset, "labels", [])
        indices = np.arange(len(labels))
        if max_masks and len(indices) > max_masks:
            indices = np.linspace(0, len(labels) - 1, max_masks).astype(int)
        include_class = getattr(dataset, "include_class", None)
        for idx in indices:
            shape = labels[idx].get("shape")
            try:
                mask = dataset.load_mask(idx, image_shape=tuple(shape) if shape is not None else None)
            except Exception:  # noqa: S112
                continue
            pixel_counts += np.bincount(mask.ravel(), minlength=max(k, 256))[:k]
        if k > 255:
            pixel_counts[255] = 0
        if include_class is not None:
            pixel_counts[~np.isin(np.arange(k), include_class)] = 0
        return pixel_counts[-nc:].astype(np.float32)

    def compute_class_weights(self, class_counts):
        """Compute ENet inverse-log `(1/ln(1.02 + p))**cls_pw` weights (Paszke et al., 2016, arXiv:1606.02147)."""
        p = class_counts / max(class_counts.sum(), 1.0)  # pixel frequency, bounded for rare classes unlike detection
        return (1.0 / np.log(1.02 + p)) ** self.args.cls_pw

    def plot_training_labels(self):
        """Plot training labels class distribution for semantic segmentation.

        Samples up to 1000 mask files from the training dataset, accumulates per-class pixel
        counts, and plots a bar chart of class distribution saved to 'labels.jpg'.
        """
        fname = self.save_dir / "labels.jpg"
        LOGGER.info(f"Plotting labels to {fname}...")
        pixel_counts = self.get_class_counts(max_masks=1000)
        if not pixel_counts.any():
            LOGGER.warning("No semantic mask files found, skipping label plot.")
            return

        Plots.bars(pixel_counts.astype(np.int64), self.data["names"], "Training pixels per class", fname, self.on_plot)
