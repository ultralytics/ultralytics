# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ultralytics.utils import LOGGER

from .base import BaseBackend


class PostMoBackend(BaseBackend):
    """Run RGB NCHW PMM models on a PostMo M50 IPU."""

    def load_model(self, weight: str | Path) -> None:
        """Load a PMM model and its embedded Ultralytics metadata."""
        try:
            from tcim_lite import runtime
        except ImportError as e:
            raise ImportError(
                f"PostMo M50 inference requires PostMo Runtime ({e}). See https://docs.ultralytics.com/integrations/postmo"
            ) from e

        device = "m50" if self.device is None else str(self.device).lower()
        name, sep, index = device.partition(":")
        if name != "m50" or (sep and not index.isdecimal()):
            raise ValueError(f"Invalid PostMo device '{device}'. Use 'm50' or 'm50:<index>'.")
        index = int(index or 0)
        self.device = torch.device("cpu")  # Host preprocessing and postprocessing
        LOGGER.info(f"Loading {weight} for PostMo M50 inference on device {index}...")
        self.model = runtime.load(str(weight), runtime.Option(index))
        inputs = self.model.input_infos
        info = next(iter(inputs.values()))
        if len(inputs) != 1 or len(info.shape) != 4 or info.shape[1] != 3 or info.dtype not in (np.float16, np.float32):
            raise ValueError("PostMo M50 requires a single floating-point RGB NCHW input.")
        self.fp16 = info.dtype == np.float16
        self.apply_metadata({**self.read_metadata(weight), "batch": info.shape[0], "imgsz": info.shape[2:]})

    def forward(self, im: torch.Tensor) -> list[np.ndarray]:
        """Run inference on a normalized RGB NCHW tensor and return the model outputs in FP32."""
        self.model.set_input(self.model.input_names[0], im.cpu().numpy())
        self.model.run(sync=True)
        return [self.model.get_output(name).numpy().astype(np.float32, copy=False) for name in self.model.output_names]
