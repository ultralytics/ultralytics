# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from ultralytics.utils import LOGGER
from ultralytics.utils.checks import check_version
from ultralytics.utils.torch_utils import TORCH_2_9

from .torchscript import torch2exported_program

ELEMENTWISE = {"Add", "Multiply", "Subtract"}
WEIGHTED = {"Convolution", "GroupConvolution", "ConvolutionBackpropData", "MatMul"}
# Ops that only move or pick values, so INT8 passes through them without a new range
MOVES = {"Split", "VariadicSplit", "Reshape", "Transpose", "Squeeze", "Unsqueeze", "StridedSlice", "Gather", "Pad"}
MOVES |= {"MaxPool", "Interpolate", "Concat"}


def _quantize(ov_model, dataset, ignored: set[str], symmetric: bool = False) -> None:
    """Quantize an OpenVINO model to INT8 in place with per-channel weights and calibrated activation ranges.

    Args:
        ov_model (ov.Model): FP32 model to quantize.
        dataset (Iterable): Calibration batches as FP32 numpy arrays.
        ignored (set[str]): Friendly names of the ops that stay float.
        symmetric (bool): Center the activation ranges on zero.
    """
    import openvino as ov

    op = ov.opset13 if hasattr(ov, "opset13") else ov.runtime.opset13  # openvino<2025.0

    values, groups, layers = {}, {}, []  # values to quantize, values sharing a range, (op, bias)

    def trace(target):
        """Register the values that reach an op input through ops that only move them, and return their keys."""
        source = target.get_source_output()
        node, kind = source.get_node(), source.get_node().get_type_name()
        if kind == "Constant" or not source.get_element_type().is_real():  # integers compute shapes
            return set()
        if kind in MOVES:
            keys = set().union(*(trace(i) for i in (node.inputs() if kind == "Concat" else node.inputs()[:1])))
            if kind == "Concat":  # joins its inputs in INT8 only if they share one range
                keys = set().union(*(groups[k] for k in keys))
                groups.update(dict.fromkeys(keys, keys))
            return keys
        key = node.get_name(), source.get_index()  # friendly names can repeat
        # A value read by several ops is quantized once, for all of them
        values.setdefault(key, (source, {}))[1][target.get_node().get_name(), target.get_index()] = target
        groups.setdefault(key, {key})
        return {key}

    for node in ov_model.get_ordered_ops():
        kind = node.get_type_name()
        if kind in WEIGHTED | ELEMENTWISE and node.get_friendly_name() not in ignored:
            constant = [i.get_node().get_type_name() == "Constant" for i in node.input_values()]
            if kind in ELEMENTWISE and any(constant):  # biases and fixed factors
                continue
            trace(node.input(0))
            if not constant[1]:
                trace(node.input(1))
                continue
            target = next(iter(node.output(0).get_target_inputs()))
            bias = None
            if kind in {"Convolution", "GroupConvolution"} and target.get_node().get_type_name() == "Add":
                bias = target.get_node().input(1 - target.get_index())
                if bias.get_source_output().get_node().get_type_name() != "Constant":
                    bias = None
            layers.append((node, bias))

    # Average over the batches: the smallest and largest of each value, and the channel means of inputs to biased layers
    results = []
    for source, _ in values.values():
        axes = np.arange(source.get_partial_shape().rank.get_length())
        results += [op.result(reduce(source, axes)) for reduce in (op.reduce_min, op.reduce_max)]
    for node, bias in layers:
        if bias is not None:
            axes = np.array([0, *range(2, node.input_value(0).get_partial_shape().rank.get_length())])
            results.append(op.result(op.reduce_mean(node.input_value(0), axes, True)))
    stats_model = ov.Model(results, ov_model.get_parameters())
    request = ov.compile_model(stats_model, "CPU", {"INFERENCE_PRECISION_HINT": "f32"}).create_infer_request()
    count, stats = 0, [0.0] * len(results)
    for count, batch in enumerate(dataset, 1):
        stats = [total + y for total, y in zip(stats, request.infer(batch).values())]
    stats = [total / count for total in stats]
    ranges = {k: (stats[2 * i].item(), stats[2 * i + 1].item()) for i, k in enumerate(values)}
    means = iter(stats[2 * len(values) :])

    for node, bias in layers:
        weight, kind = node.input_value(1).get_node().data, node.get_type_name()
        if kind == "MatMul":
            channels = {weight.ndim - 1 - node.get_attributes()["transpose_b"]}
        else:
            channels = {"Convolution": {0}, "GroupConvolution": {0, 1}, "ConvolutionBackpropData": {1}}[kind]
        axes = tuple(i for i in range(weight.ndim) if i not in channels)
        scale = np.maximum(np.abs(weight).max(axes, keepdims=True) / 127, 1e-8).astype(np.float32)
        weight_int8 = np.round(weight / scale).astype(np.int8)
        quantized = op.multiply(op.convert(op.constant(weight_int8), "f32"), op.constant(scale))
        node.input(1).replace_source_output(quantized.output(0))
        if bias is not None:  # rounding the weights shifts the mean of every output channel, so take that shift back
            mean = next(means)
            error = (weight - weight_int8 * scale).sum(tuple(range(weight.ndim - mean.ndim + 2, weight.ndim)))
            shift = np.einsum("...oi,...i->...o", error, mean.reshape(*error.shape[:-2], -1))
            shift = shift.reshape(-1, *mean.shape[2:]) + bias.get_source_output().get_node().data
            bias.replace_source_output(op.constant(shift.astype(np.float32)).output(0))

    for key, (source, targets) in values.items():
        low = min(0.0, *(ranges[k][0] for k in groups[key]))
        high = max(1e-6, *(ranges[k][1] for k in groups[key]))
        if low and symmetric:
            high = max(-low, high)
            low = -high * 128 / 127
        elif low:  # widen the range until one of its 256 levels is exactly zero
            zero = min(max(round(-low / (high - low) * 255), 1), 254)
            step = max(-low / zero, high / (255 - zero))
            low, high = -zero * step, (255 - zero) * step
        low, high = np.float32(low), np.float32(high)
        quantized = op.fake_quantize(source, low, high, low, high, 256)
        for target in targets.values():
            target.replace_source_output(quantized.output(0))


def save_openvino(ov_model: Any, output_file: Path | str, compress_to_fp16: bool = False) -> None:
    """Save an OpenVINO model to IR XML/BIN, keeping GridSample ops in FP32 on BF16 CPUs.

    Args:
        ov_model (ov.Model): OpenVINO model to serialize.
        output_file (Path | str): Output path for the ``.xml`` IR file.
        compress_to_fp16 (bool): Whether to compress FP32 weights to FP16.
    """
    import openvino as ov

    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    ov.save_model(ov_model, output_file, compress_to_fp16=compress_to_fp16)
    # Keep the sampling points of deformable attention in FP32, as BF16 shifts them. OpenVINO>=2026.5 reads this
    # mark, which its Python API cannot set
    layer = b'type="GridSample" version="opset9">'
    info = b'<rt_info><attribute name="DisablePrecisionConversion" version="0" value="f32:bf16" /></rt_info>'
    if layer in (xml := output_file.read_bytes()):
        output_file.write_bytes(xml.replace(layer, layer + info))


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
        calibration_dataset (Iterable | None): FP32 numpy batches for INT8 calibration (required when ``quantize=8``).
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

        ep = torch2exported_program(model, im, dynamic=dynamic)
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
        from ultralytics.nn.modules import Depth, Detect, RTDETRDecoder

        name, head = next(
            ((n, m) for n, m in model.named_modules() if isinstance(m, (Depth, Detect, RTDETRDecoder))), ("", None)
        )
        names = []
        # Keep the head decode float: one INT8 scale over boxes and scores, or over the exp of depth, clips it
        if head is not None:
            node_mod = (
                {n.name: next(reversed(s.values()))[0] for n in ep.graph.nodes if (s := n.meta.get("nn_module_stack"))}
                if ep is not None
                else None
            )
            for op in ov_model.get_ordered_ops():
                fname, op_type = op.get_friendly_name(), op.get_type_name()
                mod = (
                    node_mod.get(fname.split("/", 1)[0])
                    if node_mod is not None
                    else (fname[9:].split("/", 1)[0] if fname.startswith("__module.") else None)
                )
                if (
                    # Transformer decoders add small offsets to large values, which one INT8 range cannot hold
                    (isinstance(head, RTDETRDecoder) and op_type in ELEMENTWISE)
                    # Unscoped ops stay float: NMSModel's IoU math (quantizing it drops boxes) and stray frontend ops
                    or (mod is None and op_type != "ConvolutionBackpropData")
                    or (mod is not None and (mod == name or mod.startswith(f"{name}.dfl")))
                    # The bare convolutions of the head make its outputs and stay float, as in ONNX and TensorRT
                    or (op_type == "Convolution" and mod.startswith(f"{name}.") and not mod.endswith("conv"))
                ):
                    names.append(fname)
        # NPU runs CNN detection heads about 2x faster with symmetric activations; CPU and GPU gain little
        symmetric = isinstance(head, Detect) and str(device).lower().startswith("npu")
        _quantize(ov_model, calibration_dataset, {*names}, symmetric)

    if output_dir is not None:
        output_path = Path(output_dir)
        output_file = output_path if output_path.suffix == ".xml" else output_path / "model.xml"
        save_openvino(ov_model, output_file, compress_to_fp16=quantize == 16)
    return ov_model
