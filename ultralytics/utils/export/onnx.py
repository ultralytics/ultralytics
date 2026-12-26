# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from ultralytics.utils import LOGGER


def onnx_calibration_reader(dataset, transform_fn, input_name: str = "images"):
    """Create an ONNX Runtime calibration data reader from an Ultralytics calibration dataloader.

    Args:
        dataset (Iterable): Calibration dataloader yielding batch dicts.
        transform_fn (Callable): Function converting a batch dict to a float32 NCHW numpy array.
        input_name (str): Name of the ONNX graph input to feed.

    Returns:
        (onnxruntime.quantization.CalibrationDataReader): Calibration data reader over `dataset`.
    """
    from onnxruntime.quantization import CalibrationDataReader

    class _CalibrationReader(CalibrationDataReader):
        def __init__(self):
            """Initialize calibration dataset iteration."""
            self.iterator = iter(dataset)

        def get_next(self):
            """Return the next calibration sample, or None when exhausted."""
            b = next(self.iterator, None)
            return None if b is None else {input_name: transform_fn(b)}

        def rewind(self):
            """Reset the iterator for an additional calibration pass."""
            self.iterator = iter(dataset)

    return _CalibrationReader()


def onnx_int8_quantize(
    onnx_file,
    output_file,
    dataset,
    transform_fn,
    input_name: str = "images",
    prefix: str = "",
    whole_graph: bool = False,
) -> str:
    """Quantize an ONNX model to QDQ INT8 using ONNX Runtime static quantization.

    Args:
        onnx_file (str | Path): Path to the FP32 ONNX model.
        output_file (str | Path): Path to save the INT8 ONNX model.
        dataset (Iterable): Calibration dataloader yielding batch dicts.
        transform_fn (Callable): Function converting a batch dict to a float32 NCHW numpy array.
        input_name (str): Name of the ONNX graph input to feed.
        prefix (str): Prefix for log messages.
        whole_graph (bool): Quantize every op instead of only the weighted ones; needs input-normalized head outputs.

    Returns:
        (str): Path to the quantized ONNX file.
    """
    import onnx
    from onnxruntime.quantization import quantize_static

    from ultralytics.utils.export.engine import head_output_pattern

    # Quantize only weighted ops so the head decode stays float: one INT8 scale spanning box pixels (~0-640) and class
    # probs (0-1) rounds every score to 0. Excluding by node (not op_types) still calibrates all tensors, avoiding an
    # ONNX Runtime crash on the uncalibrated attention Softmax. The head's output layers stay float as in TensorRT.
    model = onnx.load(onnx_file)
    head = head_output_pattern(model.graph)
    exclude = [n.name for n in model.graph.node if n.op_type not in {"Conv", "Gemm", "MatMul"} or head.match(n.name)]
    # Per-channel weight scales keep small-magnitude output channels from rounding away under one per-tensor scale
    # (INT8 depth maps go near-constant). Per-axis DequantizeLinear needs opset>=13, so opset 12 stays per-tensor.
    per_channel = next(o.version for o in model.opset_import if o.domain in {"", "ai.onnx"}) >= 13
    del model

    LOGGER.info(f"{prefix} quantizing INT8 with ONNX Runtime...")
    quantize_static(
        onnx_file,
        output_file,
        onnx_calibration_reader(dataset, transform_fn, input_name),
        nodes_to_exclude=[] if whole_graph else exclude,
        per_channel=per_channel,
    )
    return str(output_file)


def onnx_to_fp16(model, nms: bool = False, op_block_list: list | None = None):
    """Convert an ONNX model to FP16 with FP32 inputs and outputs.

    Args:
        model (onnx.ModelProto): FP32 ONNX model, with or without INT8 Q/DQ nodes.
        nms (bool): Whether the model embeds NMS, whose `NMS_SCOPE` nodes then stay in FP32.
        op_block_list (list | None): Operator types to keep in FP32, or None for those ONNX Runtime recommends.

    Returns:
        (onnx.ModelProto): Converted ONNX model.
    """
    import onnx
    from onnxruntime.transformers import float16

    from ultralytics.utils.export.engine import NMS_SCOPE

    nodes = [n for n in model.graph.node if nms and NMS_SCOPE.match(n.name)]
    opset = next(o.version for o in model.opset_import if o.domain in {"", "ai.onnx"})
    if opset < 19 and any(n.op_type == "QuantizeLinear" for n in model.graph.node):
        model = onnx.version_converter.convert_version(model, 19)  # first opset with FP16 Q/DQ
    if nodes:  # without value_info for the outputs of NMS_SCOPE the converter adds no FP16 round trips
        model = onnx.shape_inference.infer_shapes(model)
        for v in [v for v in model.graph.value_info if any(v.name in n.output for n in nodes)]:
            model.graph.value_info.remove(v)
    model = float16.convert_float_to_float16(
        model,
        keep_io_types=True,
        disable_shape_infer=bool(nodes),
        op_block_list=op_block_list,
        node_block_list=[n.name for n in nodes],
    )
    unique = {n.SerializeToString(): n for n in model.graph.node}  # onnxruntime 1.30 repeats shared Casts
    del model.graph.node[:]
    model.graph.node.extend(unique.values())
    return model


def head_outputs(graph, head):
    """Return the tensors where an INT8 NPU graph ends: the head's per-level output convs plus extra graph outputs.

    Args:
        graph (onnx.GraphProto): Graph of the exported ONNX model.
        head (str): ONNX node-name scope of the model head, e.g. ``"/model.23/"``.

    Returns:
        (list[str]): Output tensor names, empty when the graph has no per-level head convs (e.g. classification).
    """
    ops = {"Reshape", "Concat"}  # head convs feed only these per-level ops, e.g. Concat in WorldDetect
    ends = {x for n in graph.node if n.op_type in ops for x in n.input}
    ends -= {x for n in graph.node if n.op_type not in ops for x in n.input}
    # Per-tensor INT8 cannot hold the decode's pixel-range DFL, anchor and stride math, so stop at the head convs
    outputs = [
        n.output[0]
        for n in graph.node
        if n.op_type == "Conv" and head in n.name and "/dfl/" not in n.name and n.output[0] in ends
    ]
    return outputs + [x.name for x in graph.output if x.name != "output0"] if outputs else []  # e.g. segment protos


def save_head_tail(onnx_file, output_dir, inputs, graph):
    """Save the FP32 decoder after an NPU head cut or remove a stale decoder on whole-graph export.

    Args:
        onnx_file (str | Path): Full ONNX model including the decoder.
        output_dir (Path): Export directory containing the compiled model.
        inputs (list[str]): NPU output names in the order received by the decoder.
        graph (onnx.GraphProto): Graph of the full model.
    """
    import onnx

    tail = output_dir / "tail.onnx"
    if inputs:
        onnx.utils.extract_model(str(onnx_file), str(tail), inputs, [x.name for x in graph.output])
    else:
        tail.unlink(missing_ok=True)
