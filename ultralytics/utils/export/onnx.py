# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import tempfile
from contextlib import contextmanager

import numpy as np

from ultralytics.utils import LOGGER, WINDOWS


def add_onnx_metadata(model, metadata: dict | None):
    """Add metadata to an ONNX model as ``metadata_props``, keeping the entries it already holds.

    Args:
        model (onnx.ModelProto): Model to update in place.
        metadata (dict | None): Metadata to add, with values stored as strings.

    Returns:
        (onnx.ModelProto): The updated model.
    """
    existing = {p.key for p in model.metadata_props}
    for k, v in (metadata or {}).items():
        if k not in existing:
            model.metadata_props.add(key=k, value=str(v))
    return model


def simplify_onnx(model):
    """Fold constants and shape math, and drop nodes without effect and unused nodes in an ONNX model.

    Args:
        model (onnx.ModelProto): Model to simplify in place.

    Returns:
        (onnx.ModelProto): Equivalent model with inferred shapes.
    """
    import onnx
    from onnx.numpy_helper import from_array, to_array
    from onnx.reference import ReferenceEvaluator

    def captured(node):
        """Return the names that the If, Loop, and Scan subgraphs of a node read."""
        return {x for a in node.attribute for g in (a.g, *a.graphs) for n in g.node for x in (*n.input, *captured(n))}

    def dims(x):
        """Return the shape of a tensor, with one large negative number per unknown dimension."""
        shape = [
            d.dim_value
            if d.HasField("dim_value")
            else unknown.setdefault(d.dim_param or (x, i), -(2**40) - len(unknown))
            for i, d in enumerate(types[x].shape.dim)
        ]
        return np.array(shape, np.int64)

    def unchanged(op, x, out):
        """Return True if a node outputs its first input as is."""
        if x[0] not in types or out not in types or types[x[0]].elem_type != types[out].elem_type:
            return False
        if op in neutral or (op == "Slice" and len(x) > 4):  # neutral operand, or steps of 1
            last = x[1 if op in neutral else 4]
            if last not in const or (to_array(const[last]) != neutral.get(op, 1)).any():
                return False
        elif op not in {"Cast", "Concat", "Expand", "Reshape", "Slice"}:
            return False
        old, new = dims(x[0]), dims(out)
        return op == "Cast" or np.array_equal(old, new) or (op == "Reshape" and len(old) == len(new) == 1)

    def evaluate(node, x):
        """Return the outputs of a node if they follow from constants and known shapes, else None."""
        if node.op_type == "Shape" and x[0] in types and not node.attribute:
            return [dims(x[0])]
        merges = node.op_type in {"Concat", "Where"}
        moves = merges or node.op_type in {"Gather", "Slice", "Squeeze", "Unsqueeze"}
        # Unknown dimensions never equal a negative number
        moves |= node.op_type == "Equal" and x[1] in const and (to_array(const[x[1]]) < 0).all()
        if not all(not i or i in const or (moves and i in shapes and (merges or not k)) for k, i in enumerate(x)):
            return None
        feeds = {i: shapes[i] if i in shapes else to_array(const[i]) for i in x if i}
        # A graph, because the evaluator ignores opsets for a bare node
        io = [[onnx.ValueInfoProto(name=i) for i in v] for v in (feeds, node.output)]
        evaluator = ReferenceEvaluator(onnx.GraphProto(node=[node], input=io[0], output=io[1]), opsets=opsets)
        return [np.asarray(v) for v in evaluator.run(None, feeds)]

    def store(name, value, symbolic=False):
        """Store a constant or a shape with unknown dimensions, and return False if an equal one replaces it."""
        table, known = (shapes, seen) if symbolic else (const, values)
        same = known.setdefault((value.dtype, value.shape, value.tobytes()), name)
        if same in table:
            names[name] = same
            return False
        table[name] = value if symbolic else from_array(value, name)
        return True

    graph, count = model.graph, None
    opsets = {o.domain: o.version for o in model.opset_import}
    outputs = {x.name for x in graph.output}.union(*map(captured, graph.node))
    # Calibrated ranges, random values, and values that no initializer can store
    fixed = "Quantize", "Dequantize", "Random", "Bernoulli", "Multinomial", "Sequence", "Optional"
    neutral, values = {"Mul": 1, "Div": 1, "Add": 0, "Sub": 0}, {}
    while count != (count := len(graph.node)):  # folded shapes let the next pass infer and fold more
        inferred = onnx.shape_inference.infer_shapes(model, data_prop=True).graph
        types = {x.name: x.type.tensor_type for x in (*inferred.input, *inferred.value_info)}
        types = {k: t for k, t in types.items() if t.HasField("shape")}
        const, names, nodes = {x.name: x for x in graph.initializer}, {}, []
        unknown, shapes, seen, reshaped, splits = {}, {}, {}, {}, []
        for node in graph.node:
            node.input[:] = [names.get(x, x) for x in node.input]
            op, x, out = node.op_type, node.input, node.output[0]
            if op in {"Add", "Mul"} and x[0] in const:
                x[:] = x[::-1]
            axis = [a.i for a in node.attribute if a.name == "axis"]
            if op == "Split":
                splits.append((axis, [*node.output], x[0]))
            elif op == "Concat":  # join the input of a Split instead of all its outputs
                for a, parts, whole in splits:
                    if a == axis and parts[0] in x and x[(i := [*x].index(parts[0])) : i + len(parts)] == parts:
                        x[i : i + len(parts)] = [whole]
            elif op == "Reshape":
                if x[1] in shapes and x[0] in types:
                    shape = shapes[x[1]].copy()
                    if (shape < 0).sum() > 1 and shape[0] == dims(x[0])[0]:
                        shape[0] = 0  # copies the batch size of the input
                    if (shape < 0).sum() <= 1:
                        store(f"{out}_shape", np.maximum(shape, -1))
                        x[1] = names.get(f"{out}_shape", f"{out}_shape")
                if x[0] in reshaped and x[1] in const and to_array(const[x[1]]).all():
                    x[0] = reshaped[x[0]]
                reshaped[out] = x[0]
            if node.domain or any(k in op for k in fixed) or captured(node) or not outputs.isdisjoint(node.output):
                nodes.append(node)
            elif op == "Identity" or (x and unchanged(op, x, out)):
                names[out] = x[0]
            elif (results := evaluate(node, x)) is None:
                nodes.append(node)
            elif np.isin(results[0], [*unknown.values()]).any() and (op == "Shape" or shapes.keys() & set(x)):
                if store(out, results[0], symbolic=True):
                    nodes.append(node)
            else:
                for name, value in zip(node.output, results):
                    store(name, value)
        used, live = set(outputs), []
        for node in reversed(nodes):
            if not used.isdisjoint(node.output):
                used.update(x for x in node.input if x)
                live.append(node)
        new = onnx.GraphProto(node=live[::-1], initializer=[v for k, v in const.items() if k in used])
        new.input.extend(x for x in graph.input if x.name not in const)  # opset 8 and older also list initializers
        for field in ("node", "initializer", "value_info", "input"):
            graph.ClearField(field)
        graph.MergeFrom(new)
    model.ir_version = max(model.ir_version, 4)  # the first that allows initializers outside the graph inputs
    return onnx.shape_inference.infer_shapes(model)


@contextmanager
def non_ascii_shape_inference(file):
    """Let ONNX Runtime quantization infer shapes in non-ASCII folders, which ONNX C++ code cannot write to on Windows.

    Args:
        file (str | Path): Path to the ONNX model to quantize.
    """
    import onnx

    # Remove once the minimum ONNX version includes a fix for https://github.com/onnx/onnx/issues/9057
    infer_shapes_path = onnx.shape_inference.infer_shapes_path
    if WINDOWS and not f"{file}{tempfile.gettempdir()}".isascii():
        onnx.shape_inference.infer_shapes_path = lambda model_path, output_path="", *args, **kwargs: onnx.save(
            onnx.shape_inference.infer_shapes(onnx.load(model_path), *args, **kwargs), output_path or model_path
        )
    try:
        yield
    finally:
        onnx.shape_inference.infer_shapes_path = infer_shapes_path


def onnx_calibration_reader(dataset, nhwc: bool = False):
    """Create an ONNX Runtime calibration data reader from an Ultralytics calibration dataloader.

    Args:
        dataset (Iterable): Batches with float32 RGB NCHW images in 0-1 under the "img" key.
        nhwc (bool): Whether the ONNX model takes channel-last images.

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
            return None if b is None else {"images": (b["img"].permute(0, 2, 3, 1) if nhwc else b["img"]).numpy()}

        def rewind(self):
            """Reset the iterator for an additional calibration pass."""
            self.iterator = iter(dataset)

    return _CalibrationReader()


def onnx_int8_quantize(
    onnx_file,
    output_file,
    dataset,
    prefix: str = "",
    whole_graph: bool = False,
) -> str:
    """Quantize an ONNX model to QDQ INT8 using ONNX Runtime static quantization.

    Args:
        onnx_file (str | Path): Path to the FP32 ONNX model.
        output_file (str | Path): Path to save the INT8 ONNX model.
        dataset (Iterable): Batches with float32 RGB NCHW images in 0-1 under the "img" key.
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
    # ONNX Runtime deletes a Clip that follows a Conv and gives the Conv its narrower range.
    convs = {n.output[0] for n in model.graph.node if n.op_type == "Conv"}
    exclude = [
        n.name
        for n in model.graph.node
        if (n.op_type not in {"Conv", "Gemm", "MatMul"} and not (n.op_type == "Clip" and n.input[0] in convs))
        or head.match(n.name)
    ]
    # Per-channel weight scales keep small-magnitude output channels from rounding away under one per-tensor scale
    # (INT8 depth maps go near-constant). Per-axis DequantizeLinear needs opset>=13, so opset 12 stays per-tensor.
    per_channel = next(o.version for o in model.opset_import if o.domain in {"", "ai.onnx"}) >= 13
    # Linear layers of RT-DETR export as MatMul and Add, and a range between the two would ignore the bias
    weights = {x.name for x in model.graph.initializer}
    linear = any(n.op_type == "MatMul" and n.input[1] in weights for n in model.graph.node)
    del model

    LOGGER.info(f"{prefix} quantizing INT8 with ONNX Runtime...")
    with non_ascii_shape_inference(onnx_file):
        quantize_static(
            onnx_file,
            output_file,
            onnx_calibration_reader(dataset),
            nodes_to_exclude=[] if whole_graph else exclude,
            per_channel=per_channel,
            extra_options={"OpTypesToExcludeOutputQuantization": ["MatMul"]} if linear else {},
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
        model = onnx.shape_inference.infer_shapes(onnx.load(onnx_file))
        model.graph.value_info.extend(x for x in model.graph.output if x.name in inputs)  # passthroughs for onnx<1.19
        onnx.save(onnx.utils.Extractor(model).extract_model(inputs, [x.name for x in graph.output]), tail)
        onnx.checker.check_model(str(tail))
    else:
        tail.unlink(missing_ok=True)
