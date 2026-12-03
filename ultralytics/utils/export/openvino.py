# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from ultralytics.utils import LOGGER


def torch2openvino(
    model: torch.nn.Module,
    im: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...],
    output_dir: Path | str | None = None,
    dynamic: bool = False,
    quantize: int | str | None = None,
    calibration_dataset: Any | None = None,
    int8_detect: bool = False,
    device: str | None = None,
    prefix: str = "",
) -> Any:
    """Export a PyTorch model to OpenVINO format with optional INT8 quantization.

    Args:
        model (torch.nn.Module): The model to export (may be NMS-wrapped).
        im (torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...]): Example input tensor(s) for tracing.
        output_dir (Path | str | None): Directory to save the exported OpenVINO model.
        dynamic (bool): Whether to use dynamic input shapes.
        quantize (int | str | None): Precision scheme, e.g. 16 for FP16 or 8 for INT8.
        calibration_dataset (nncf.Dataset | None): Dataset for INT8 calibration (required when ``quantize=8``).
        int8_detect (bool): Whether to keep the detection head in floating-point precision during INT8 quantization
            (depth heads are always kept float).
        device (str | None): Inference device; ``npu`` selects symmetric INT8 activations for CNN detection heads.
        prefix (str): Prefix for log messages.

    Returns:
        (ov.Model): The converted OpenVINO model.
    """
    import openvino as ov

    LOGGER.info(f"\n{prefix} starting export with openvino {ov.__version__}...")

    input_shape = [i.shape for i in im] if isinstance(im, (list, tuple)) else im.shape
    # Hand OpenVINO an already-traced ScriptModule (torchscript/coreml exports trace the same way), not a raw
    # nn.Module, so it doesn't re-trace internally with check_trace=True - that re-trace-and-diff sanity check is
    # non-deterministic on NMS models and fails with "Graphs differed across invocations!". check_trace=False skips
    # the same check on our own trace.
    ts = torch.jit._trace.trace(model, im, strict=False, check_trace=False)
    ov_model = ov.convert_model(ts, input=None if dynamic else input_shape, example_input=im)
    if quantize == 8:
        import nncf

        from ultralytics.nn.modules import Depth, RTDETRDecoder

        transformer = any(isinstance(m, RTDETRDecoder) for m in model.modules())
        depth = any(isinstance(m, Depth) for m in model.modules())
        ignored_scope = None
        if int8_detect or depth:
            operations = ov_model.get_ordered_ops()
            sigmoid_names = [op.get_friendly_name() for op in operations if op.get_type_name() == "Sigmoid"]
            # Depth heads decode with Exp and have no Sigmoid: anchor on the Exp decode instead
            anchor = (
                sigmoid_names[-1]
                if sigmoid_names
                else next((o.get_friendly_name() for o in operations if o.get_type_name() == "Exp"), "")
            )
            head_scope = anchor.split("/", 1)[0]
            ignored_scope = nncf.IgnoredScope(
                names=[
                    op.get_friendly_name()
                    for op in operations
                    if op.get_type_name() == "Sigmoid"
                    or op.get_friendly_name().startswith((f"{head_scope}/", f"{head_scope}.dfl"))
                    # Unscoped ops stay float: NMSModel's IoU math (quantizing it drops boxes) and stray frontend ops
                    or (
                        not op.get_friendly_name().startswith("__module.")
                        and op.get_type_name() not in {"Parameter", "Constant", "Result"}
                    )
                ]
            )
        ov_model = nncf.quantize(
            model=ov_model,
            calibration_dataset=calibration_dataset,
            # NPU runs CNN detection heads about 2x faster with symmetric activations; CPU and GPU gain little
            preset=nncf.QuantizationPreset.PERFORMANCE
            if int8_detect and not transformer and str(device).lower().startswith("npu")
            else nncf.QuantizationPreset.MIXED,
            model_type=nncf.ModelType.TRANSFORMER if transformer else None,
            # Calibrate on the full dataset like other INT8 backends, not nncf's 300-batch default
            subset_size=calibration_dataset.get_length() or 300,
            ignored_scope=ignored_scope,
        )

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / "model.xml"
        ov.save_model(ov_model, output_file, compress_to_fp16=quantize == 16)
    return ov_model
