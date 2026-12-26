# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import contextlib
from pathlib import Path

import numpy as np
import torch

from ultralytics.utils import LOGGER

from .base import BaseBackend


class TensorFlowBackend(BaseBackend):
    """Google TensorFlow inference backend supporting SavedModel and GraphDef (.pb) formats.

    Loads and runs inference with Google TensorFlow models in SavedModel and GraphDef (.pb) formats, handling
    task-specific output formatting.
    """

    def __init__(self, weight: str | Path, device: torch.device | str, fp16: bool = False, format: str = "saved_model"):
        """Initialize the Google TensorFlow backend.

        Args:
            weight (str | Path): Path to the SavedModel directory or .pb file.
            device (torch.device | str): Device to run inference on.
            fp16 (bool): Whether to use FP16 half-precision inference.
            format (str): Model format, either "saved_model" or "pb".
        """
        assert format in {"saved_model", "pb"}, f"Unsupported TensorFlow format: {format}."
        self.format = format
        super().__init__(weight, device, fp16)

    def load_model(self, weight: str | Path) -> None:
        """Load a Google TensorFlow model in SavedModel or GraphDef format.

        Args:
            weight (str | Path): Path to the model file or directory.
        """
        import torchvision  # noqa (import before TensorFlow, whose LLVM options clash with triton's)
        import tensorflow as tf

        with contextlib.suppress(Exception):  # fails only if TF GPUs are already initialized by earlier user code
            tf.config.set_visible_devices([], "GPU")  # AutoBackend runs these formats on CPU

        if self.format == "saved_model":
            LOGGER.info(f"Loading {weight} for TensorFlow SavedModel inference...")
            self.model = tf.saved_model.load(str(weight))
        else:  # pb
            LOGGER.info(f"Loading {weight} for TensorFlow GraphDef inference...")
            from ultralytics.utils.export.tensorflow import gd_outputs

            def wrap_frozen_graph(gd, inputs, outputs):
                """Wrap a TensorFlow frozen graph for inference by pruning to specified input/output nodes."""
                x = tf.compat.v1.wrap_function(lambda: tf.compat.v1.import_graph_def(gd, name=""), [])
                ge = x.graph.as_graph_element
                return x.prune(tf.nest.map_structure(ge, inputs), tf.nest.map_structure(ge, outputs))

            gd = tf.Graph().as_graph_def()
            with open(weight, "rb") as f:
                gd.ParseFromString(f.read())
            self.frozen_func = wrap_frozen_graph(gd, inputs="x:0", outputs=gd_outputs(gd))
        self.apply_metadata(self.read_metadata(weight))

    def forward(self, im: torch.Tensor) -> list[np.ndarray]:
        """Run Google TensorFlow inference with format-specific execution and output post-processing.

        Args:
            im (torch.Tensor): Input image tensor in BHWC format (converted from BCHW by AutoBackend).

        Returns:
            (list[np.ndarray]): Model predictions as a list of numpy arrays.
        """
        im = im.cpu().numpy()
        if self.format == "saved_model":
            y = self.model.serving_default(im)
            if not isinstance(y, list):
                y = [y]
        else:  # pb
            import tensorflow as tf

            y = self.frozen_func(x=tf.constant(im))

        if self.task == "segment" and len(y[1].shape) != 4:  # segment with (det, proto) output order reversed
            y[0], y[1] = y[1], y[0]  # should be y = (1, 116, 8400), (1, 160, 160, 32)
        y = [x if isinstance(x, np.ndarray) else x.numpy() for x in y]
        # NHWC → NCHW for segment protos, semantic and depth maps and `embed` feature maps: (1, 32, 160, 160)
        return [x.transpose(0, 3, 1, 2) if x.ndim == 4 else x for x in y]
