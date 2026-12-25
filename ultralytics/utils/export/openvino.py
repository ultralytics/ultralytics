# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from ultralytics.utils import LOGGER
from ultralytics.utils.checks import check_version
from ultralytics.utils.torch_utils import TORCH_2_9


def torch2openvino(
    model: torch.nn.Module,
    im: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...],
    output_dir: Path | str | None = None,
    dynamic: bool | list | tuple = False,
    quantize: int | str | None = None,
    calibration_dataset: Any | None = None,
    device: str | None = None,
    prefix: str = "",
) -> Any:
    """Export a PyTorch model to OpenVINO format with optional INT8 quantization.

    Args:
        model (torch.nn.Module): The model to export (may be NMS-wrapped).
        im (torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...]): Example input tensor(s) for tracing.
        output_dir (Path | str | None): Directory to save the exported OpenVINO model.
        dynamic (bool | list | tuple): Whether to use dynamic input shapes, or per-input shape specs (``-1`` dynamic).
        quantize (int | str | None): Precision scheme, e.g. 16 for FP16 or 8 for INT8.
        calibration_dataset (nncf.Dataset | None): Dataset for INT8 calibration (required when ``quantize=8``).
        device (str | None): Inference device; ``npu`` selects symmetric INT8 activations for CNN detection heads.
        prefix (str): Prefix for log messages.

    Returns:
        (ov.Model): The converted OpenVINO model.
    """
    import openvino as ov

    LOGGER.info(f"\n{prefix} starting export with openvino {ov.__version__}...")

    input_shape = [i.shape for i in im] if isinstance(im, (list, tuple)) else im.shape
    ov_input = (
        [ov.PartialShape(s) for s in dynamic]
        if isinstance(dynamic, (list, tuple))
        else (None if dynamic else input_shape)
    )
    ep = None
    # Prefer torch.export on torch>=2.9 + openvino>=2026.5; NMSModel stays on TorchScript for data-dependent NMS ops
    if TORCH_2_9 and check_version(ov.__version__, "2026.5.0") and type(model).__name__ != "NMSModel":
        from openvino.frontend.pytorch import ConversionExtension

        Dim = torch.export.Dim
        inputs = list(im) if isinstance(im, (list, tuple)) else [im]
        stride = int(torch.as_tensor(getattr(model, "stride", 1)).max()) if dynamic is True else 1
        specs = []
        for j, t in enumerate(inputs):
            if isinstance(dynamic, (list, tuple)):
                dims = {i: Dim.AUTO for i, v in enumerate(dynamic[j]) if v == -1}
            elif dynamic:
                dims = {
                    i: stride * Dim(f"d{j}_{i}", min=1)
                    if t.ndim == 4 and i >= 2 and stride > 1 and t.shape[i] % stride == 0
                    else Dim.AUTO
                    for i in ((0, 2, 3) if t.ndim == 4 else (0,))
                }
            else:
                dims = {}
            # Expand size-1 dynamic dims (and size-stride spatial dims) to 2x so torch.export avoids 0/1 specialization
            reps = [
                2 if i in dims and s == (stride if t.ndim == 4 and i >= 2 else 1) else 1 for i, s in enumerate(t.shape)
            ]
            if any(r > 1 for r in reps):
                inputs[j] = t.repeat(*reps)
            specs.append(dims or None)
        ep = torch.export.export(model, tuple(inputs), dynamic_shapes=tuple(specs) if any(specs) else None)
        # OpenVINO's FX frontend lacks built-in translators for torch.sym_min / torch.sym_max from dynamic min/max
        exts = [
            ConversionExtension(str(fn), lambda ctx, op=op: op(ctx.get_input(0), ctx.get_input(1)).outputs())
            for fn, op in ((torch.sym_min, ov.opset13.minimum), (torch.sym_max, ov.opset13.maximum))
        ]
        ov_model = ov.convert_model(ep, input=ov_input, extension=exts)
    else:
        # Hand OpenVINO an already-traced ScriptModule (torchscript/coreml exports trace the same way), not a raw
        # nn.Module, so it doesn't re-trace internally with check_trace=True - that re-trace-and-diff sanity check is
        # non-deterministic on NMS models and fails with "Graphs differed across invocations!". check_trace=False skips
        # the same check on our own trace.
        ts = torch.jit._trace.trace(model, im, strict=False, check_trace=False)
        ov_model = ov.convert_model(ts, input=ov_input, example_input=im)
    if quantize == 8:
        import nncf

        from ultralytics.nn.modules import Depth, Detect, RTDETRDecoder

        name, head = next(
            ((n, m) for n, m in model.named_modules() if isinstance(m, (Depth, Detect, RTDETRDecoder))), ("", None)
        )
        ignored_scope = None
        # Keep the head decode float: one INT8 scale over boxes and scores, or over the exp of depth, clips it
        if head is not None:
            node_mod = (
                {n.name: next(reversed(s.values()))[0] for n in ep.graph.nodes if (s := n.meta.get("nn_module_stack"))}
                if ep is not None
                else None
            )
            names = []
            for op in ov_model.get_ordered_ops():
                fname, op_type = op.get_friendly_name(), op.get_type_name()
                mod = (
                    node_mod.get(fname.split("/", 1)[0])
                    if node_mod is not None
                    else (fname[9:].split("/", 1)[0] if fname.startswith("__module.") else None)
                )
                if (
                    op_type == "Sigmoid"
                    # Unscoped ops stay float: NMSModel's IoU math (quantizing it drops boxes) and stray frontend ops
                    or (mod is None and op_type not in {"Parameter", "Constant", "Result", "ConvolutionBackpropData"})
                    or (mod is not None and (mod == name or mod.startswith(f"{name}.dfl")))
                ):
                    names.append(fname)
            ignored_scope = (getattr(nncf, "Scope", None) or nncf.IgnoredScope)(names=names)  # nncf>=3.5 renamed it
        ov_model = nncf.quantize(
            model=ov_model,
            calibration_dataset=calibration_dataset,
            # NPU runs CNN detection heads about 2x faster with symmetric activations; CPU and GPU gain little
            preset=nncf.QuantizationPreset.PERFORMANCE
            if isinstance(head, Detect) and str(device).lower().startswith("npu")
            else nncf.QuantizationPreset.MIXED,
            model_type=nncf.ModelType.TRANSFORMER if isinstance(head, RTDETRDecoder) else None,
            # Calibrate on the full dataset like other INT8 backends, not nncf's 300-batch default
            subset_size=calibration_dataset.get_length() or 300,
            ignored_scope=ignored_scope,
        )

    if output_dir is not None:
        output_path = Path(output_dir)
        output_file = output_path if output_path.suffix == ".xml" else output_path / "model.xml"
        output_file.parent.mkdir(parents=True, exist_ok=True)
        ov.save_model(ov_model, output_file, compress_to_fp16=quantize == 16)
    return ov_model
