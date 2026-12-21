# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Depth estimation trainer for YOLO models."""

from __future__ import annotations

from copy import copy
from pathlib import Path
from typing import Any

import torch

from ultralytics.models import yolo
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DepthModel
from ultralytics.utils import DEFAULT_CFG, LOGGER, RANK
from ultralytics.utils.plots import Plots


class DepthTrainer(DetectionTrainer):
    """Trainer for YOLO depth estimation models.

    Multi-source training (list of img_paths) is handled transparently by the base DetectionTrainer/BaseDataset.

    Examples:
        >>> from ultralytics.models.yolo.depth import DepthTrainer
        >>> args = dict(model="yolo26s-depth.yaml", data="nyu-depth.yaml", epochs=100)
        >>> trainer = DepthTrainer(overrides=args)
        >>> trainer.train()
    """

    def __init__(
        self, cfg=DEFAULT_CFG, overrides: dict[str, Any] | None = None, _callbacks: dict | None = None
    ) -> None:
        """Initialize DepthTrainer."""
        if overrides is None:
            overrides = {}
        overrides["task"] = "depth"
        super().__init__(cfg, overrides, _callbacks)

    def get_model(
        self, cfg: str | dict | None = None, weights: torch.nn.Module | None = None, verbose: bool = True
    ) -> DepthModel:
        """Return a DepthModel initialized with the given config and weights."""
        model = DepthModel(cfg, ch=self.data.get("channels", 3), nc=self.data["nc"], verbose=verbose and RANK == -1)
        if weights:
            model.load(weights)
        return model

    def preprocess_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Preprocess batch: normalize images and keep depth as float32."""
        batch = super().preprocess_batch(batch)
        batch["depth"] = batch["depth"].float()
        return batch

    def get_validator(self) -> yolo.depth.DepthValidator:
        """Return a DepthValidator for model validation."""
        return yolo.depth.DepthValidator(
            self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks
        )

    def plot_training_labels(self) -> None:
        """Plot the training-set GT depth distribution to ``labels.jpg``.

        The depth analog of the detection/semantic label plots. The inherited DetectionTrainer
        version concatenates per-image ``bboxes``/``cls`` (all empty for depth) and hands them to
        ``plot_labels``, whose reductions raise "zero-size array to reduction operation maximum
        which has no identity". Instead, sample GT depth maps from the training set and plot a
        histogram of valid (``> 0``) depth values, annotated with basic statistics.
        """
        import numpy as np

        LOGGER.info(f"Plotting labels to {self.save_dir / 'labels.jpg'}...")
        dataset = self.train_loader.dataset
        n = len(dataset.im_files)
        if n == 0:
            LOGGER.warning("No depth maps found, skipping label plot.")
            return

        sample_size = min(1000, n)
        indices = np.linspace(0, n - 1, sample_size).astype(int)
        per_map_cap = max(1, 1_000_000 // sample_size)  # bound total memory to ~1M values
        values = []
        for idx in indices:
            d = dataset._load_depth(idx)
            if d is None:
                continue
            v = d[d > 0].ravel()
            if v.size == 0:
                continue
            if v.size > per_map_cap:  # uniform stride keeps the spatial distribution unbiased
                v = v[np.linspace(0, v.size - 1, per_map_cap).astype(int)]
            values.append(v)

        if not values:
            LOGGER.warning("No valid depth values found, skipping label plot.")
            return

        values = np.concatenate(values)
        vmin, vmax = float(values.min()), float(np.percentile(values, 99.5))
        mean, median, std = float(values.mean()), float(np.median(values)), float(values.std())

        counts, edges = np.histogram(values, bins=np.linspace(vmin, max(vmax, vmin + 1e-6), 101))
        chart = Plots(1200, 820)
        chart.panel(
            "Depth distribution",
            f"{sample_size} images   ·   Min {vmin:.2f} m   ·   Max {values.max():.2f} m   ·   Std {std:.2f} m",
        )
        project = chart.axes((104, 132, 1040, 538), (vmin, edges[-1]), (0, counts.max()))
        bins = project(edges, np.append(counts, 0)).astype(int)
        for (x, y), (right, _) in zip(bins, bins[1:]):
            if y < 670:
                chart.rect(x, y, right - x - 1, 670 - y, Plots.palette[0])  # Pillow includes the right edge
        for value, color in ((mean, Plots.palette[2]), (median, Plots.palette[1])):
            if value <= edges[-1]:
                x = project([value], [0])[0, 0]
                chart.line([(x, 132), (x, 670)], color, 3)
        chart.text(620, 724, "Depth (m)", 17)
        chart.legend([(f"Mean {mean:.2f} m", Plots.palette[2]), (f"Median {median:.2f} m", Plots.palette[1])], 764)
        fname = self.save_dir / "labels.jpg"
        chart.image.save(fname, quality=92)
        if self.on_plot:
            self.on_plot(fname)

    def final_eval(self) -> None:
        """Run the standard final evaluation, then calibrate the saved checkpoints.

        After training, selects the log-affine calibration (``cal_a``/``cal_b``) on the validation
        set — identity, the checkpoint's current calibration, or a scale-only refit, see
        :func:`calibrate_checkpoint` — and writes it into best.pt/last.pt, so the model outputs
        metric-scaled depth out of the box. When ``plots`` is set, also writes
        ``val_batch{ni}_calibrated.jpg`` (RGB | GT | raw | calibrated) comparison panels.
        """
        super().final_eval()
        if RANK not in {-1, 0}:
            return
        try:
            from .calibrate import calibrate_checkpoint

            LOGGER.info("Calibrating depth output scale on the validation set...")
            plot_ckpt = self.best if self.best.exists() else self.last
            for ckpt in (self.best, self.last):
                if ckpt.exists():
                    plot_dir = self.save_dir if self.args.plots and ckpt == plot_ckpt else None
                    validation_path = self.data[self.args.split]
                    validation_split = None
                    if isinstance(validation_path, (str, Path)):
                        try:
                            validation_split = (
                                Path(validation_path)
                                .resolve()
                                .relative_to(Path(self.data["path"]).resolve())
                                .as_posix()
                            )
                        except ValueError:
                            pass  # External validation paths have no portable dataset-root-relative identifier.
                    provenance = calibrate_checkpoint(
                        ckpt,
                        self.test_loader,
                        self.device,
                        plot_dir=plot_dir,
                        dataset_hash=self.data.get("hash"),
                        validation_split=validation_split,
                        max_depth=self.data.get("max_depth") or 100.0,
                    )
                    if ckpt == plot_ckpt and provenance is not None:
                        self.depth_calibration = provenance
        except Exception as e:
            LOGGER.warning(f"Calibration skipped ({type(e).__name__}: {e}); checkpoints left uncalibrated.")
