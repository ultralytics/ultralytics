# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Callable

import torch

from .engine import torch2onnx


def torch2postmo(model: torch.nn.Module, image: torch.Tensor, file: Path, metadata: dict, get_loader: Callable) -> str:
    """Quantize and compile a static YOLO model for the PostMo M50 IPU.

    Args:
        model (torch.nn.Module): Model prepared for export.
        image (torch.Tensor): NCHW example input for ONNX tracing.
        file (Path): Destination PMM file.
        metadata (dict): Ultralytics export metadata to embed in the model.
        get_loader (Callable): Build the RGB calibration loader after checking the PostMo SDK.

    Returns:
        (str): Path to the compiled PMM file.
    """
    try:
        import tcim

        if hasattr(tcim, "build_from_pmonnx"):
            import postmo_quant.api as pq

            convert, build, target = pq.convert_quanted_model_to_pmonnx, tcim.build_from_pmonnx, {"arch": "m50"}
        else:  # The public M50 SDK 1.6 uses XH2 and HMONNX names.
            import xhquant.api as pq

            convert, build, target = pq.convert_quanted_model_to_hmonnx, tcim.build_from_hmonnx, {"target": "xh2"}
    except ImportError as e:
        raise ImportError(
            f"PostMo M50 export requires PostMo Quant and Compiler ({e}). "
            "See https://docs.ultralytics.com/integrations/postmo"
        ) from e

    # M50 SEFP quantizes weights directly and only uses the first RGB batch to infer shapes.
    inputs = [next(iter(get_loader()))["img"].half().div_(255)]
    with tempfile.TemporaryDirectory(dir=file.parent) as tmp:
        outputs = ["output0", "output1"] if metadata["task"] == "segment" else ["output0"]
        onnx = torch2onnx(
            model, image, Path(tmp) / "model.onnx", opset=metadata["args"]["opset"] or 13, output_names=outputs
        )
        # An FP16 tensor port keeps preprocessing on the host and disables the hardware image resizer.
        scheme = pq.QuantScheme(quant_type="w8a8h1_sefp", input_ppc_config=["float16"])
        config = pq.create_quant_config(scheme)
        graph = pq.to_frontend_graph(
            onnx,
            pq.FrontendType.ONNX,
            inputs,
            quant_config=config,
            target_device=scheme.target_device,
            simplify=True,  # The SDK needs constant Split sizes and Resize scales.
        )
        graph = pq.to_quant_graph(graph, scheme.target_device.name, config)
        pq.ptq_quantize(graph, [inputs], execution_devices=image.device)
        quantized = str(Path(tmp) / "quant.onnx")
        convert(graph, inputs, quantized, ["images"], outputs)
        build(quantized, output_dir=tmp, work_dir=f"{tmp}/work", ncore=1, custom_msg=json.dumps(metadata), **target)
        return str((Path(tmp) / "model.hmm").replace(file))
