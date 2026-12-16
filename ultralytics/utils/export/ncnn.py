# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from ultralytics.utils import LOGGER, YAML


def torch2ncnn(
    model: torch.nn.Module,
    im: torch.Tensor,
    output_dir: Path | str,
    quantize: int | str | None = None,
    metadata: dict | None = None,
    device: torch.device | None = None,
    prefix: str = "",
) -> str:
    """Export a PyTorch model to NCNN format using PNNX.

    Args:
        model (torch.nn.Module): The PyTorch model to export.
        im (torch.Tensor): Example input tensor for tracing.
        output_dir (Path | str): Directory to save the exported NCNN model.
        quantize (int | str | None): Precision scheme, e.g. 16 for FP16.
        metadata (dict | None): Optional metadata saved as ``metadata.yaml``.
        device (torch.device | None): Device the model lives on.
        prefix (str): Prefix for log messages.

    Returns:
        (str): Path to the exported ``_ncnn_model`` directory.

    Raises:
        RuntimeError: If NCNN cannot load the converted model.
    """
    from ultralytics.utils.checks import check_requirements

    check_requirements("ncnn", cmds="--no-deps")  # no deps to avoid installing opencv-python
    # Pin until PNNX 20260704 NCNN inference segfault is fixed: https://github.com/pnnx/pnnx/issues/293
    check_requirements("pnnx==20260526")
    import ncnn
    import pnnx

    LOGGER.info(f"\n{prefix} starting export with NCNN {ncnn.__version__} and PNNX {pnnx.__version__}...")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    param = (output_dir / "model.ncnn.param").as_posix()
    weights = (output_dir / "model.ncnn.bin").as_posix()
    with TemporaryDirectory() as tmp:
        # PNNX export calls torch.jit.trace, removed in torch 2.16. Pass the traced file directly.
        path = (Path(tmp) / "model.pt").as_posix()
        torch.jit._trace.trace(model.eval(), im).save(path)
        pnnx.convert(
            path,
            inputs=im,
            fp16=quantize == 16,
            device=device.type if device is not None else "cpu",
            ncnnparam=param,
            ncnnbin=weights,
            ncnnpy=(output_dir / "model_ncnn.py").as_posix(),
        )

    # PNNX exits cleanly even when NCNN cannot load its output
    net = ncnn.Net()
    if net.load_param(param) or net.load_model(weights):
        raise RuntimeError("NCNN failed to load the exported model, it may contain layers NCNN does not support.")

    if metadata:
        YAML.save(output_dir / "metadata.yaml", metadata)  # add metadata.yaml
    return str(output_dir)
