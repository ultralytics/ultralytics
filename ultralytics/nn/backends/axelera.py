# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import torch

from ultralytics.utils.checks import check_requirements

from .base import BaseBackend


class AxeleraBackend(BaseBackend):
    """Axelera AI inference backend for Axelera Metis and Europa AI accelerators.

    Loads compiled Axelera models (.axm files) and runs inference using the Axelera AI runtime SDK.
    """

    def load_model(self, weight: str | Path) -> None:
        """Load an Axelera model from a directory containing a .axm file.

        Args:
            weight (str | Path): Path to the Axelera model directory containing the .axm binary.
        """
        from ultralytics.utils.export.axelera import AXELERA_SDK

        if not check_requirements(
            f"axelera-rt=={AXELERA_SDK}",
            cmds="--extra-index-url https://software.axelera.ai/artifactory/api/pypi/axelera-pypi/simple",
        ):
            raise ModuleNotFoundError(f"Axelera inference requires axelera-rt=={AXELERA_SDK}.")
        from axelera.runtime import op

        w = Path(weight)
        found = next(w.rglob("*.axm"), None)
        if found is None:
            raise FileNotFoundError(f"No .axm file found in: {w}")

        metadata = self.read_metadata(found)
        args = metadata.get("args") or {}
        if isinstance(args, str):
            args = ast.literal_eval(args)
        self.check_device(w, str(args.get("name") or "metis").lower())
        self.model = op.load(str(found)).optimized()

        self.apply_metadata(metadata)

    @staticmethod
    def check_device(weight: Path, target: str) -> None:
        """Raise unless every Axelera device of this machine is of the chip the model was compiled for.

        A model compiled for one chip fails on the other with a runtime error that does not name the chip: a Europa
        model runs out of L2 memory when it loads on Metis, and a Metis model loads on Europa and then fails its first
        image with EXECUTION_ERROR. The mismatch is reported here instead, with the export that fixes it. The runtime
        spreads a model over the cores of every device, so a machine with both chips is refused too. A machine whose
        devices cannot be listed, or a chip name this version does not know, is left to the runtime to report.

        Args:
            weight (Path): Path to the Axelera model directory, for the message.
            target (str): Chip the model was compiled for, `metis` or `europa`; exports without one are Metis.
        """
        from axelera.runtime import objects

        from ultralytics.utils.export.axelera import AXELERA_TARGETS

        if target not in AXELERA_TARGETS:
            return
        try:
            with objects.Context() as ctx:
                chips = {d.hw_generation.name for d in ctx.list_devices(load_firmware=False)} - {"unknown"}
        except Exception:
            return
        if len(chips) > 1:
            raise RuntimeError(
                f"{weight} was compiled for Axelera {target.capitalize()}, but this machine has both Metis and Europa "
                f"devices, and the Axelera runtime runs a model on the cores of every device. Run it on a machine "
                f"with {target.capitalize()} devices only."
            )
        if chips and target not in chips:
            chip = next(iter(chips))
            raise RuntimeError(
                f"{weight} was compiled for Axelera {target.capitalize()}, but this machine has "
                f"{chip.capitalize()} devices only. Export it again with format='axelera' and name='{chip}'."
            )

    def forward(self, im: torch.Tensor) -> np.ndarray | list[np.ndarray]:
        """Run inference on the Axelera hardware accelerator.

        A compiled model accepts a single image, so batches go through the Axelera scheduler, which
        overlaps host-side quantization with execution on the device. `batch()` takes the whole tensor
        as one argument and expands its leading dimension: its `*inputs` varargs mean one entry per
        model input, not per image, and passing one image per argument is rejected. It returns one
        result per image in input order, each keeping its singleton batch dimension, hence the
        concatenate below rather than a stack.

        Args:
            im (torch.Tensor): Input image tensor in BCHW format, normalized to [0, 1].

        Returns:
            (np.ndarray | list[np.ndarray]): Model predictions, one array per model output.
        """
        im = im.cpu()
        if im.shape[0] == 1:
            return self.model(im)

        outputs = self.model.batch(im)
        if isinstance(outputs[0], (list, tuple)):  # multi-output head, e.g. detections plus masks
            return [np.concatenate(o, axis=0) for o in zip(*outputs)]
        return np.concatenate(outputs, axis=0)
