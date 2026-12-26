# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ultralytics.utils import LOGGER
from ultralytics.utils.checks import check_requirements

from .base import BaseBackend


class CoreMLBackend(BaseBackend):
    """CoreML inference backend for Apple hardware.

    Loads and runs inference with CoreML models (.mlpackage files) using the coremltools library. Supports both static
    and dynamic input shapes and handles NMS-included model outputs.
    """

    def load_model(self, weight: str | Path) -> None:
        """Load a CoreML model from a .mlpackage file.

        Args:
            weight (str | Path): Path to the .mlpackage model file.
        """
        check_requirements("coremltools>=9.0")
        import coremltools as ct

        LOGGER.info(f"Loading {weight} for CoreML inference...")
        # Run on the Neural Engine (CPU_AND_NE): ~5x faster than CPU at FP16/INT8. ComputeUnit.ALL / CPU_AND_GPU aborted
        # the process via an MPSGraph compiler bug on macOS 26.5 with coremltools 9.0 (#24885), but run on macOS 27.2.
        # CPU_AND_NE needs macOS >= 13, so fall back to CPU_ONLY below that. CoreML inference is macOS-only.
        # Exception: RT-DETR loses FP16 accuracy and runs slower on the Neural Engine alone, so route it through ALL.
        meta = self.read_metadata(weight)
        default_unit = ct.ComputeUnit.ALL if meta.get("head") == "RTDETRDecoder" else ct.ComputeUnit.CPU_AND_NE
        try:
            self.model = ct.models.MLModel(str(weight), compute_units=default_unit)
            # Enable prefetch when Core ML is allowed to use an accelerator
            self.prefetch = True
        except Exception:
            self.model = ct.models.MLModel(str(weight), compute_units=ct.ComputeUnit.CPU_ONLY)
        spec = self.model.get_spec()
        self.input_name = spec.description.input[0].name
        self.output_names = [x.name for x in spec.description.output]  # export order; predict() dicts are unordered
        self.dynamic = spec.description.input[0].type.HasField("multiArrayType")

        self.apply_metadata(meta)

    def forward(self, im: torch.Tensor) -> np.ndarray | list[np.ndarray]:
        """Run CoreML inference with automatic input format handling.

        Args:
            im (torch.Tensor): Input image tensor in BHWC format (converted from BCHW by AutoBackend).

        Returns:
            (np.ndarray | list[np.ndarray]): Model predictions as numpy array(s).
        """
        h, w = im.shape[1:3]

        if self.dynamic:  # the batch dim is capped at the export batch, so predict larger batches in chunks
            im = im.permute(0, 3, 1, 2).cpu().numpy()
            y = [self.model.predict({self.input_name: im[i : i + self.batch]}) for i in range(0, len(im), self.batch)]
            y = [np.concatenate([d[k] for d in y]) for k in self.output_names]
        else:  # static exports take one image per request: predict the batch as a list and stack the outputs
            im = im.mul(255).to(torch.uint8).contiguous().cpu().numpy()
            y = self.model.predict([{self.input_name: Image.fromarray(x.squeeze())} for x in im])
            if "confidence" in y[0]:  # NMS included: zero-pad per image, return (B, n, 6)
                from ultralytics.utils.ops import xywh2xyxy

                y = [(xywh2xyxy(d["coordinates"] * [[w, h, w, h]]), d["confidence"]) for d in y]
                y = [
                    np.concatenate((box, conf.max(1, keepdims=True), conf.argmax(1, keepdims=True)), 1)
                    for box, conf in y
                ]
                n = max(map(len, y))
                return np.stack([np.pad(d, ((0, n - len(d)), (0, 0))) for d in y]).astype(np.float32)  # MPS has no fp64
            arrays = [k for k in self.output_names if isinstance(y[0][k], np.ndarray)]
            if arrays:
                y = [np.concatenate([d[k] for d in y]) for k in arrays]
            else:  # neuralnetwork classifiers emit only the label and a name-to-probability dict
                probs = next(k for k, v in y[0].items() if isinstance(v, dict))
                y = [np.array([[d[probs][n] for n in self.names.values()] for d in y], dtype=np.float32)]
        return y
