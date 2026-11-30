# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

import re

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


def head_output_pattern(graph) -> str:
    """Return a regex for the head's output layers, which INT8 exports keep in float.

    The output layers are the bare convolutions outside the head's `Conv` blocks and DFL's fixed convolution. They cost
    most of the INT8 accuracy for a small share of the runtime.

    Args:
        graph (onnx.GraphProto): Graph of the exported ONNX model.

    Returns:
        (str): Regex matching the names of the head's output layer nodes.
    """
    # search, not match: nms=True exports wrap the model in NMSModel, prefixing every name with "/model"
    head = max(int(m[1]) for n in graph.node if (m := re.search(r"/model\.(\d+)/", n.name)))
    return rf".*/model\.{head}/((?!.*/conv/).*/Conv(Transpose)?$|dfl/)"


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

    # Quantize only weighted ops so the head decode stays float: one INT8 scale spanning box pixels (~0-640) and class
    # probs (0-1) rounds every score to 0. Excluding by node (not op_types) still calibrates all tensors, avoiding an
    # ONNX Runtime crash on the uncalibrated attention Softmax. The head's output layers stay float as in TensorRT.
    model = onnx.load(onnx_file)
    head = re.compile(head_output_pattern(model.graph))
    int8 = {"Conv", "Gemm", "MatMul"}
    exclude = [] if whole_graph else [n.name for n in model.graph.node if n.op_type not in int8 or head.match(n.name)]
    # Per-channel weight scales keep small-magnitude output channels from rounding away under one per-tensor scale
    # (INT8 depth maps go near-constant). Per-axis DequantizeLinear needs opset>=13, so opset 12 stays per-tensor.
    per_channel = next(o.version for o in model.opset_import if o.domain in {"", "ai.onnx"}) >= 13
    del model

    LOGGER.info(f"{prefix} quantizing INT8 with ONNX Runtime...")
    quantize_static(
        onnx_file,
        output_file,
        onnx_calibration_reader(dataset, transform_fn, input_name),
        nodes_to_exclude=exclude,
        per_channel=per_channel,
    )
    return str(output_file)
