# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import contextlib
from functools import partial
from importlib import metadata
from pathlib import Path

import numpy as np
import torch

from ultralytics.nn.modules import Detect, Pose, Segment, YOLOESegment
from ultralytics.utils import ARM64, AUTOINSTALL, LINUX, LOGGER, MACOS, USER_CONFIG_DIR
from ultralytics.utils.checks import (
    IS_PYTHON_MINIMUM_3_13,
    check_requirements,
    check_version,
    parse_requirements,
)
from ultralytics.utils.downloads import safe_download
from ultralytics.utils.export.litert import drop_int8_limits
from ultralytics.utils.export.onnx import add_onnx_metadata
from ultralytics.utils.tal import make_anchors


def tf_wrapper(model: torch.nn.Module) -> torch.nn.Module:
    """Normalize box and keypoint coordinates and scale segmentation outputs for Edge TPU and ST Edge AI exports.

    Segment heads divide their mask coefficients by 16 and multiply their prototypes by 16, so the coefficients fit the
    per-tensor INT8 range they share with boxes and scores. The reciprocal factors preserve the float mask logits.

    Args:
        model (torch.nn.Module): Model whose Detect, Pose and Segment heads are patched in place.

    Returns:
        (torch.nn.Module): The same model with patched head methods.
    """
    for m in model.modules():
        if not isinstance(m, Detect):
            continue
        import types

        m._get_decode_boxes = types.MethodType(_tf_decode_boxes, m)
        if isinstance(m, Pose):
            m.kpts_decode = types.MethodType(_tf_kpts_decode, m)
        if isinstance(m, (Segment, YOLOESegment)):
            m._inference = lambda x, f=m._inference: f({**x, "mask_coefficient": x["mask_coefficient"] / 16})
            m.proto.forward = lambda *a, f=m.proto.forward, **k: f(*a, **k) * 16
    return model


def _tf_decode_boxes(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
    """Decode bounding boxes for TensorFlow export."""
    shape = x["feats"][0].shape[2:]  # HW
    boxes = x["boxes"]
    if self.dynamic or self.shape != shape:
        self.anchors, self.strides = (a.transpose(0, 1) for a in make_anchors(x["feats"], self.stride, 0.5))
        self.shape = shape
    grid_h, grid_w = shape
    grid_size = torch.tensor([grid_w, grid_h, grid_w, grid_h], device=boxes.device).reshape(1, 4, 1)
    norm = self.strides / (self.stride[0] * grid_size)
    dbox = self.decode_bboxes(self.dfl(boxes) * norm, self.anchors.unsqueeze(0) * norm[:, :2], x.get("angle"))
    return dbox


def _tf_kpts_decode(self, kpts: torch.Tensor) -> torch.Tensor:
    """Decode keypoints for TensorFlow export."""
    ndim = self.kpt_shape[1]
    bs = kpts.shape[0]
    # Precompute normalization factor to increase numerical stability
    y = kpts.view(bs, *self.kpt_shape, -1)
    grid_h, grid_w = self.shape
    grid_size = torch.tensor([grid_w, grid_h], device=y.device).reshape(1, 2, 1)
    norm = self.strides / (self.stride[0] * grid_size)
    xy = y[:, :, :2] * 2.0 + (self.anchors - 0.5) if self._kpt_anchor_offset else y[:, :, :2] + self.anchors
    a = xy * norm
    if ndim == 3:
        a = torch.cat((a, y[:, :, 2:3].sigmoid()), 2)
    return a.view(bs, self.nk, -1)


def check_tf_requirements():
    """Install the TensorFlow export requirements in one step, before an ONNX export imports onnx and protobuf."""
    # Any installed TensorFlow build is accepted
    builds = [
        d.metadata["Name"]
        for d in metadata.distributions()
        if "tensorflow" in (d.read_text("top_level.txt") or "").split()
    ]
    onnx = "onnx>=1.13.0,<2.0.0" + ",!=1.18.*,!=1.19.*,!=1.20.*,!=1.21.*" * MACOS  # these hang TensorFlow 2.19
    requirements = [
        onnx,
        # protobuf as an installed TensorFlow requires it, so an environment out of step with it is repaired
        *(f"protobuf{r.specifier}" for b in builds for r in parse_requirements(package=b) if r.name == "protobuf"),
    ]
    if not builds:
        # TensorFlow 2.20 and newer abort in the same macOS process as MNN and PaddlePaddle
        requirements.insert(0, f"tensorflow>=2.0.0{',<=2.19.0' * (MACOS and not IS_PYTHON_MINIMUM_3_13)}")
    # One install that re-resolves onnx against TensorFlow's protobuf pin, with any installed TensorFlow pinned into it
    check_requirements(requirements, constrain=[onnx, *(f"{b}=={metadata.version(b)}" for b in builds)])


def onnx2tf(onnx_file: str | Path):
    """Build a channels-last TensorFlow function from an ONNX model.

    Every ONNX node maps to TensorFlow ops. Values produced by spatial ops are held channels-last and stay so through
    elementwise and axis ops, so convolutional graphs convert without Transpose ops; any other op first takes its inputs
    back to the ONNX channels-first layout and follows ONNX semantics. Nodes with constant inputs are folded. Operators
    and attributes are covered as PyTorch exports them; an unsupported one fails the export with the name of its node.

    Args:
        onnx_file (str | Path): ONNX file path.

    Returns:
        (tf.types.experimental.ConcreteFunction): Function mapping the model inputs to the list of model outputs, with
            4D inputs and outputs in NHWC layout.
    """
    import functools
    import math

    import onnx
    import tensorflow as tf

    graph = onnx.load(onnx_file).graph
    v = {x.name: onnx.numpy_helper.to_array(x) for x in graph.initializer}  # values by name
    last = set()  # names of values held channels-last, all others are in the ONNX channels-first layout
    inputs = [x for x in graph.input if x.name not in v]
    a, i = {}, []  # attributes and input names of the node being converted
    tnp = tf.experimental.numpy

    def tr(x, perm):
        """Transpose a constant eagerly or a tensor in the graph."""
        return x.transpose(perm) if isinstance(x, np.ndarray) else tf.transpose(x, perm)

    def first(k):
        """Return value k in the ONNX channels-first layout."""
        r = len(v[k].shape)
        return tr(v[k], [0, r - 1, *range(1, r - 1)]) if k in last else v[k]

    def to_last(x):
        """Move the channels of a channels-first value last."""
        return tr(x, [0, *range(2, len(x.shape)), 1])

    def align(names):
        """Return the named values in one shared layout, channels-last if the highest-rank value is."""
        r = max(len(v[k].shape) for k in names)
        if not any(k in last and len(v[k].shape) == r for k in names):
            return [first(k) for k in names], False
        xs = []
        for k in names:
            x = v[k]
            if k not in last or len(x.shape) < r:
                x = first(k)
                if len(x.shape):  # broadcast to rank r as ONNX would, then move the channels last
                    x = to_last(x[(None,) * (r - len(x.shape))] if len(x.shape) < r else x)
            xs.append(x)
        return xs, True

    def ax(j, r, cl):
        """Return ONNX axis j of a rank-r value as the axis that holds it in a channels-last or ONNX layout."""
        j = int(j) % r
        return j if not cl or j == 0 else r - 1 if j == 1 else j - 1

    def arg(j, name=None):
        """Return input j or the attribute that held it in older opsets."""
        return a[name] if name in a else first(i[j]) if len(i) > j and i[j] else None

    def window(x, kernel, strides, dilations, p, value=0.0, ceil=False, same=True):
        """Return x and the TensorFlow padding mode that reproduce ONNX pads p (all begins, then all ends)."""
        pads = []
        for n, k, s, d, b, e in zip(x.shape[1:-1], kernel, strides, dilations, p, p[len(kernel) :]):
            k = (k - 1) * d + 1  # dilated kernel size
            out = (n + b + e - k + (s - 1 if ceil else 0)) // s + 1
            if ceil and (out - 1) * s >= n + b:  # the last window must start inside the input or its begin pad
                out -= 1
            e = max((out - 1) * s + k - n - b, 0)  # end pad that the output reads
            t = max((-(n // -s) - 1) * s + k - n, 0)  # total pad of TensorFlow SAME
            same &= (b, e) == (t // 2, t - t // 2)
            pads.append([b, e])
        if not any(map(any, pads)):
            return x, "VALID"
        return (x, "SAME") if same else (tf.pad(x, [[0, 0], *pads, [0, 0]], constant_values=value), "VALID")

    def grouped(f, x, w, g):
        """Apply convolution f once per group."""
        return tf.concat([f(x, w) for x, w in zip(tf.split(x, g, -1), tf.split(w, g, -1))], -1)

    def normalize(x, axes, scale, bias=0):
        """Normalize x over axes to zero mean and unit variance, then scale and shift."""
        mean, var = tf.nn.moments(x, list(axes), keepdims=True)
        return (x - mean) * tf.math.rsqrt(var + a.get("epsilon", 1e-5)) * scale + bias

    def grid_sample(x, grid):
        """Sample channels-last images x bilinearly at grid xy in [-1, 1], with zeros outside the image."""
        size = tf.constant([x.shape[2], x.shape[1]], grid.dtype)  # width, height
        grid = (grid + 1) * (size - 1) / 2 if a.get("align_corners") else ((grid + 1) * size - 1) / 2
        low, y = tf.floor(grid), 0.0
        for corner in ((0, 0), (1, 0), (0, 1), (1, 1)):
            xy = low + corner
            inside = tf.reduce_all((xy >= 0) & (xy <= size - 1), -1)
            weight = tf.reduce_prod(1 - tf.abs(grid - xy), -1) * tf.cast(inside, grid.dtype)
            index = tf.cast(tf.clip_by_value(xy, 0, size - 1), tf.int32)[..., ::-1]
            y += tf.gather_nd(x, index, batch_dims=1) * weight[..., None]
        return y

    def index(f):
        """Wrap index reduction f in the (x, axes, keepdims) signature of the other reductions."""
        return lambda x, axes, keep: tf.expand_dims(f(x, axes[0]), axes[0]) if keep else f(x, axes[0])

    elementwise = {  # ops that broadcast their inputs elementwise, so they run in either layout
        "Abs": tf.abs,
        "Add": tf.add,
        "And": tf.logical_and,
        "Atan": tf.atan,
        "Cast": lambda x: tf.cast(x, onnx.helper.tensor_dtype_to_np_dtype(a["to"])),
        "Ceil": tf.math.ceil,
        "Cos": tf.cos,
        "Div": lambda x, y: (tf.truncatediv if tf.as_dtype(x.dtype).is_integer else tf.divide)(x, y),
        "Elu": lambda x: tf.where(x > 0, x, a.get("alpha", 1.0) * (tf.exp(x) - 1)),
        "Equal": tf.equal,
        "Erf": tf.math.erf,
        "Exp": tf.exp,
        "Floor": tf.floor,
        "Gelu": lambda x: tf.nn.gelu(x, a.get("approximate") == b"tanh"),
        "Greater": tf.greater,
        "GreaterOrEqual": tf.greater_equal,
        "HardSigmoid": lambda x: tf.clip_by_value(x * a.get("alpha", 0.2) + a.get("beta", 0.5), 0, 1),
        "HardSwish": lambda x: x * tf.nn.relu6(x + 3) / 6,
        "Identity": tf.identity,
        "LeakyRelu": lambda x: tf.nn.leaky_relu(x, a.get("alpha", 0.01)),
        "Less": tf.less,
        "LessOrEqual": tf.less_equal,
        "Log": tf.math.log,
        "Max": lambda *xs: functools.reduce(tf.maximum, xs),
        "Mean": lambda *xs: tf.convert_to_tensor(functools.reduce(tf.add, xs)) / len(xs),
        "Min": lambda *xs: functools.reduce(tf.minimum, xs),
        "Mish": lambda x: x * tf.tanh(tf.nn.softplus(x)),
        "Mod": lambda x, y: (tf.truncatemod if a.get("fmod") else tf.math.floormod)(x, y),
        "Mul": tf.multiply,
        "Neg": tf.negative,
        "Not": tf.logical_not,
        "Or": tf.logical_or,
        "Pow": lambda x, y: tf.cast(tnp.power(x, y), x.dtype),
        "PRelu": lambda x, slope: tf.nn.relu(x) - slope * tf.nn.relu(-x),
        "Reciprocal": tf.math.reciprocal,
        "Relu": tf.nn.relu,
        "Round": tf.round,
        "Sigmoid": tf.sigmoid,
        "Sign": tf.sign,
        "Sin": tf.sin,
        "Softplus": tf.nn.softplus,
        "Sqrt": tf.sqrt,
        "Sub": tf.subtract,
        "Sum": lambda *xs: functools.reduce(tf.add, xs),
        "Tan": tf.tan,
        "Tanh": tf.tanh,
        "Where": tf.where,
        "Xor": tf.math.logical_xor,
    }
    spatial = {"Conv", "ConvTranspose", "MaxPool", "AveragePool", "GlobalAveragePool", "GlobalMaxPool", "Resize"}
    spatial |= {"Upsample", "GridSample", "DepthToSpace", "SpaceToDepth", "BatchNormalization", "InstanceNormalization"}
    reduce = {  # ops that reduce over axes, as (x, axes, keepdims)
        "ArgMax": index(tf.argmax),
        "ArgMin": index(tf.argmin),
        "ReduceL2": tf.math.reduce_euclidean_norm,
        "ReduceMax": tf.reduce_max,
        "ReduceMean": tf.reduce_mean,
        "ReduceMin": tf.reduce_min,
        "ReduceProd": tf.reduce_prod,
        "ReduceSum": tf.reduce_sum,
    }

    general = {  # ops that follow ONNX semantics on inputs in the ONNX layout
        "Constant": lambda: next(  # a tensor, or a number or list of numbers in a value_* attribute
            onnx.numpy_helper.to_array(x) if k == "value" else np.array(x, np.int64 if "int" in k else np.float32)
            for k, x in a.items()
        ),
        "ConstantOfShape": lambda x: tf.fill(x, onnx.numpy_helper.to_array(a["value"])[0] if "value" in a else 0.0),
        "CumSum": lambda x, axis: tf.cumsum(x, int(axis), bool(a.get("exclusive")), bool(a.get("reverse"))),
        "Einsum": lambda *xs: tf.einsum(a["equation"].decode(), *xs),
        "Flatten": lambda x: tf.reshape(x, [math.prod(tuple(x.shape)[: a.get("axis", 1)]), -1]),
        "Gemm": lambda x, w, b=0.0: (
            tf.matmul(x, w, bool(a.get("transA")), bool(a.get("transB"))) * a.get("alpha", 1.0) + b * a.get("beta", 1.0)
        ),
        "LayerNormalization": lambda x, *wb: normalize(x, range(a.get("axis", -1) % len(x.shape), len(x.shape)), *wb),
        "MatMul": tf.matmul,
        "NonZero": lambda x: tf.transpose(tf.where(x)),
        "Range": tf.range,
        "Tile": tf.tile,
        "Transpose": lambda x: tf.transpose(x, a.get("perm")),
    }

    def convert(op, o):
        """Return the outputs of the node being converted and whether they are channels-last."""
        if op in elementwise:
            xs, cl = align([k for k in i if k])
            return elementwise[op](*xs), cl
        if op in spatial:
            x = v[i[0]] if i[0] in last or len(v[i[0]].shape) < 3 else to_last(v[i[0]])
            nd = len(x.shape) - 2  # spatial dimensions
            s, d, p = a.get("strides", [1] * nd), a.get("dilations", [1] * nd), a.get("pads", [0] * 2 * nd)
            if op == "Conv":
                w, g = tr(first(i[1]), [*range(2, nd + 2), 1, 0]), a.get("group", 1)  # filters as (*kernel, in, out)
                if a.get("auto_pad") == b"SAME_UPPER":  # PyTorch padding="same", which requires a stride of 1
                    t = [(k - 1) * d for k, d in zip(w.shape[:nd], d)]
                    p = [n // 2 for n in t] + [n - n // 2 for n in t]
                x, pad = window(x, w.shape[:nd], s, d, p)
                conv = partial(tf.nn.convolution, strides=s, padding=pad, dilations=d)
                if g == 1:
                    y = conv(x, w)
                elif nd == 2 and g == x.shape[-1] and isinstance(w, np.ndarray):  # depthwise
                    y = tf.nn.depthwise_conv2d(x, w.reshape(*w.shape[:2], g, -1), [1, *s, 1], pad, dilations=d)
                else:
                    y = grouped(conv, x, w, g)
            elif op == "ConvTranspose":
                if any(j != 1 for j in d):
                    raise NotImplementedError("dilated ConvTranspose")
                w, extra = tr(first(i[1]), [*range(2, nd + 2), 1, 0]), a.get("output_padding", [0] * nd)
                full = [(n - 1) * s + k for n, s, k in zip(x.shape[1:-1], s, w.shape[:nd])]

                def conv(x, w):
                    return tf.nn.conv_transpose(x, w, [x.shape[0], *full, w.shape[-2]], s, "VALID")

                y = conv(x, w) if a.get("group", 1) == 1 else grouped(conv, x, w, a["group"])
                if any(e > p for e, p in zip(extra, p[nd:])):
                    y = tf.pad(y, [[0, 0], *([0, max(e - p, 0)] for e, p in zip(extra, p[nd:])), [0, 0]])
                y = y[(slice(None), *(slice(b, n - p + e) for b, n, p, e in zip(p, full, p[nd:], extra)))]
            elif op in {"MaxPool", "AveragePool"}:
                k, avg = a["kernel_shape"], op == "AveragePool"
                ceil, include = a.get("ceil_mode"), a.get("count_include_pad")
                pool = partial(tf.nn.pool, window_shape=k, strides=s, dilations=d)
                xp, pad = window(x, k, s, d, p, 0.0 if avg else tf.as_dtype(x.dtype).min, ceil, not include)
                y = pool(xp, pooling_type="AVG" if avg else "MAX", padding=pad)
                if avg and xp is not x and (ceil or not include):  # count explicit pads only when requested
                    ones = tf.ones_like(x[:1, ..., :1])
                    if include:
                        ones, p = tf.pad(ones, [[0, 0], *zip(p, p[nd:]), [0, 0]], constant_values=1), [0] * nd
                    pads = [[b, max(m - n - b, 0)] for b, m, n in zip(p, xp.shape[1:-1], ones.shape[1:-1])]
                    y /= pool(tf.pad(ones, [[0, 0], *pads, [0, 0]]), pooling_type="AVG", padding="VALID")
            elif op in {"GlobalAveragePool", "GlobalMaxPool"}:
                y = (tf.reduce_mean if op == "GlobalAveragePool" else tf.reduce_max)(x, list(range(1, nd + 1)), True)
            elif op in {"Resize", "Upsample"}:
                mode, method = a.get("coordinate_transformation_mode", b"asymmetric"), a.get("mode", b"nearest")
                size, hw = arg(3), np.array(x.shape[1:3], np.float32)
                if size is None:
                    scales = arg(2 if len(i) > 2 else 1)[2:]
                    size = np.floor(hw * scales)
                    if not np.array_equal(scales, size / hw):  # TensorFlow samples at the ratio of the sizes
                        raise NotImplementedError(f"Resize scales {scales} of size {hw}")
                size = size[-2:].astype(np.int32)
                corners = mode == b"align_corners"
                half = mode == b"half_pixel" or (mode == b"pytorch_half_pixel" and 1 not in size)
                if method == b"nearest" and mode == b"asymmetric" and a.get("nearest_mode", b"floor") == b"floor":
                    y = tf.raw_ops.ResizeNearestNeighbor(images=x, size=size)
                elif method == b"linear" and (corners or half or mode == b"asymmetric") and not a.get("antialias"):
                    y = tf.raw_ops.ResizeBilinear(images=x, size=size, align_corners=corners, half_pixel_centers=half)
                    y = tf.cast(y, x.dtype)  # from float32
                else:
                    raise NotImplementedError(f"unsupported Resize: {a}")
            elif op == "GridSample":
                if not a.get("mode", b"linear").endswith(b"linear") or a.get("padding_mode", b"zeros") != b"zeros":
                    raise NotImplementedError("unsupported GridSample")
                y = grid_sample(x, first(i[1]))
            elif op == "DepthToSpace":
                if a.get("mode") == b"CRD":  # reorder the channels to TensorFlow's depth-column-row
                    y = tf.reshape(x, [*x.shape[:3], -1, a["blocksize"] ** 2])
                    x = tf.reshape(tf.transpose(y, [0, 1, 2, 4, 3]), x.shape)
                y = tf.nn.depth_to_space(x, a["blocksize"])
            elif op == "SpaceToDepth":
                y = tf.nn.space_to_depth(x, a["blocksize"])
            elif op == "BatchNormalization" and not a.get("training_mode"):
                scale = v[i[1]] * (v[i[4]] + a.get("epsilon", 1e-5)) ** -0.5
                y = x * scale + (v[i[2]] - v[i[3]] * scale)
            else:  # InstanceNormalization, or BatchNormalization without running statistics
                y = normalize(x, range(int(op == "InstanceNormalization"), nd + 1), v[i[1]], v[i[2]])
            if op.startswith("Conv") and len(i) > 2 and i[2]:
                y = tf.nn.bias_add(y, v[i[2]])
            return y, nd > 0
        if op in reduce or op in {"Clip", "Concat", "Split", "Slice", "Pad", "Softmax", "LogSoftmax"}:
            xs, cl = align(i if op == "Concat" else i[:1])
            x, r = xs[0], len(xs[0].shape)
            if op == "Clip":
                low, high = arg(1, "min"), arg(2, "max")
                x = x if low is None else tf.maximum(x, low)
                y = x if high is None else tf.minimum(x, high)
            elif op == "Concat":
                y = tf.concat(xs, ax(a["axis"], r, cl))
            elif op == "Split":  # Edge TPU compiler fails when it partitions the outputs of a split
                sizes, axis = arg(1, "split"), ax(a.get("axis", 0), r, cl)
                n, count = x.shape[axis], len(o)
                ends = np.minimum(np.cumsum([math.ceil(n / count)] * count if sizes is None else sizes), n)
                y = [x[(slice(None),) * axis + (slice(int(b), int(e)),)] for b, e in zip([0, *ends], ends)]
            elif op == "Slice":
                axes, steps = arg(3, "axes"), arg(4)
                b, e = (  # int32 bounds, as ONNX marks an open end with INT64_MAX or INT64_MIN
                    tf.saturate_cast(t, tf.int32)
                    if tf.is_tensor(t)
                    else np.clip(t, -(2**31), 2**31 - 1).astype(np.int32)
                    for t in (arg(1, "starts"), arg(2, "ends"))
                )
                y = [slice(None)] * r
                for j in range(b.shape[0]):
                    step = None if steps is None else int(steps[j])
                    y[ax(j if axes is None else axes[j], r, cl)] = slice(b[j], e[j], step)
                y = tf.convert_to_tensor(x)[tuple(y)]
            elif op == "Pad":
                pads, value, order = arg(1, "pads"), arg(2, "value"), [0, *range(2, r), 1] if cl else list(range(r))
                if tf.is_tensor(pads):
                    pads = tf.gather(tf.transpose(tf.reshape(pads, [2, -1])), order)
                else:
                    pads = np.reshape(pads, (2, -1)).T[order]
                mode = a.get("mode", b"constant").decode().upper()
                if mode == "EDGE":  # repeat the border values, which tf.pad cannot
                    for j, (b, e) in enumerate(pads):
                        if b or e:
                            x = tf.gather(x, np.clip(np.arange(-b, x.shape[j] + e), 0, x.shape[j] - 1), axis=j)
                    return x, cl
                y = tf.pad(x, pads, mode, constant_values=0 if value is None else value)
            elif op in reduce:
                keep = bool(a.get("keepdims", 1))
                axes = [a.get("axis", 0)] if op.startswith("Arg") else arg(1, "axes")
                if cl and not keep:  # the rank changes, so reduce in the ONNX layout
                    x, cl = first(i[0]), False
                y = reduce[op](x, None if axes is None or not len(axes) else [ax(j, r, cl) for j in axes], keep)
            else:
                y = (tf.nn.softmax if op == "Softmax" else tf.nn.log_softmax)(x, ax(a.get("axis", -1), r, cl))
            return y, cl
        xs = [first(k) for k in i if k]  # inputs in the ONNX layout
        if op in general:
            return general[op](*xs), False
        x, r = xs[0], len(xs[0].shape)
        if op == "Reshape":
            shape = xs[1]  # a constant 0 copies the input dimension unless allowzero is set
            if not (tf.is_tensor(shape) or a.get("allowzero")):
                shape = [int(n) or x.shape[j] for j, n in enumerate(shape)]
            y = tf.reshape(x, shape)
        elif op == "Squeeze":
            axes = arg(1, "axes")
            y = tf.squeeze(x, None if axes is None else [int(j) for j in axes])
        elif op == "Unsqueeze":
            y, axes = x, arg(1, "axes")
            for j in sorted(int(j) % (r + len(axes)) for j in axes):
                y = tf.expand_dims(y, j)
        elif op == "Expand":
            shape = xs[1]
            if tf.is_tensor(shape) or None in x.shape:
                shape = tf.broadcast_dynamic_shape(tf.shape(x, tf.int64), shape)
            else:
                shape = np.broadcast_shapes(tuple(x.shape), tuple(shape))
            y = tf.broadcast_to(x, shape)
        elif op == "Shape":
            y = np.array(x.shape, np.int64) if None not in tuple(x.shape) else tf.shape(x, tf.int64)
            y = y[a.get("start", 0) : a.get("end")]
        elif op in {"Gather", "GatherND", "GatherElements", "Scatter", "ScatterND", "ScatterElements"}:
            idx, axis, batch = xs[1], a.get("axis", 0) % r, a.get("batch_dims", 0)
            if isinstance(idx, np.ndarray):  # negative constant indices count from the end
                idx = idx % tuple(x.shape)[slice(batch, batch + idx.shape[-1]) if op.endswith("ND") else axis]
            if op == "Gather":
                return tf.gather(x, idx, axis=axis), False
            if not op.endswith("ND"):
                shape = idx.shape if None not in idx.shape else tf.unstack(tf.shape(idx))
                grid = tf.meshgrid(*(tf.range(n, dtype=idx.dtype) for n in shape), indexing="ij")
                grid[axis] = idx
                idx = tf.stack(grid, -1)
            if op.startswith("Gather"):
                y = tf.gather_nd(x, idx, batch_dims=batch)
            else:
                scatter = {
                    b"none": tf.tensor_scatter_nd_update,
                    b"add": tf.tensor_scatter_nd_add,
                    b"min": tf.tensor_scatter_nd_min,
                    b"max": tf.tensor_scatter_nd_max,
                }
                y = scatter[a.get("reduction", b"none")](x, idx, xs[2])
        elif op == "Trilu":
            n, k = tf.shape(x, tf.int64)[-2:], 0 if len(xs) == 1 else xs[1]
            diagonal = tf.range(n[1])[None] - tf.range(n[0])[:, None]
            y = tf.where(diagonal >= k if a.get("upper", 1) else diagonal <= k, x, tf.zeros_like(x))
        elif op == "TopK":
            axis, largest, k = a.get("axis", -1) % r, a.get("largest", 1), arg(1, "k")
            k = tf.cast(tf.reshape(k, []), tf.int32) if tf.is_tensor(k) else int(np.reshape(k, ()))
            invert = tf.bitwise.invert if tf.as_dtype(x.dtype).is_integer else tf.negative
            x = x if axis == r - 1 else tnp.moveaxis(x, axis, -1)
            values, indices = tf.math.top_k(x if largest else invert(x), k)
            y = [values if largest else invert(values), tf.cast(indices, tf.int64)]
            y = y if axis == r - 1 else [tnp.moveaxis(t, -1, axis) for t in y]
        elif op == "NonMaxSuppression":
            n, iou, score = (None if t is None else tf.reshape(t, []) for t in (arg(2), arg(3), arg(4)))
            y = []
            for b, c in np.ndindex(*xs[1].shape[:2]):  # per batch and class
                keep = tf.image.non_max_suppression(
                    x[b],
                    xs[1][b, c],
                    0 if n is None else tf.saturate_cast(n, tf.int32),
                    0.0 if iou is None else iou,
                    -np.inf if score is None else score,
                )
                y.append(tf.stack([tf.zeros_like(keep) + b, tf.zeros_like(keep) + c, keep], 1))
            y = tf.cast(tf.concat(y, 0), tf.int64)
        else:
            raise NotImplementedError("unsupported operator")
        return y, False

    def run(*images):
        """Convert the graph node by node for the given input tensors."""
        nonlocal a, i
        for x, k in zip(images, inputs):
            v[k.name] = x
            if len(x.shape) == 4:
                last.add(k.name)
        for n in graph.node:
            a, i = {x.name: onnx.helper.get_attribute_value(x) for x in n.attribute}, list(n.input)
            const = all(isinstance(v[k], np.ndarray) for k in i if k)
            try:
                with tf.init_scope() if const else contextlib.nullcontext():  # nodes with constant inputs fold eagerly
                    ys, cl = convert(n.op_type, n.output)
            except Exception as e:
                raise NotImplementedError(f"TensorFlow export failed at ONNX node '{n.name}' ({n.op_type}): {e}") from e
            for k, y in zip(n.output, ys if isinstance(ys, (list, tuple)) else [ys]):
                v[k] = y.numpy() if const and not isinstance(y, np.ndarray) else y
                if cl:
                    last.add(k)
        return [
            first(k) if len(v[k].shape) != 4 else v[k] if k in last else to_last(v[k])
            for k in (x.name for x in graph.output)
        ]

    specs = []
    for x in inputs:
        shape = [d.dim_value or None for d in x.type.tensor_type.shape.dim]
        shape = [shape[0], *shape[2:], shape[1]] if len(shape) == 4 else shape
        specs.append(tf.TensorSpec(shape, onnx.helper.tensor_dtype_to_np_dtype(x.type.tensor_type.elem_type), x.name))
    return tf.function(run, autograph=False).get_concrete_function(*specs)


def onnx2saved_model(
    onnx_file: str,
    output_dir: Path | str,
    quantize: int | str | None = None,
    images: np.ndarray | None = None,
    cuda: bool = False,
    prefix: str = "",
):
    """Convert an ONNX model to TensorFlow SavedModel format.

    Args:
        onnx_file (str): ONNX file path.
        output_dir (Path | str): Output directory path for the SavedModel.
        quantize (int | str | None): Precision scheme, 8 to also write the full-integer INT8 TFLite model that the Edge
            TPU compiler reads.
        images (np.ndarray | None, optional): Calibration images for INT8 quantization in BHWC format, 0-255.
        cuda (bool, optional): True if exporting on a CUDA device; keeps GPUs visible to TensorFlow, which are otherwise
            hidden so CPU exports never touch GPU memory. Defaults to False.
        prefix (str, optional): Logging prefix. Defaults to "".

    Returns:
        (tf.types.experimental.ConcreteFunction): Converted TensorFlow function with NHWC input.
    """
    check_tf_requirements()
    import torchvision  # noqa (import before TensorFlow, whose LLVM options clash with triton's)
    import tensorflow as tf
    from tensorflow.lite.tools import flatbuffer_utils

    if not cuda:
        with contextlib.suppress(Exception):  # fails only if TF GPUs are already initialized by earlier user code
            tf.config.set_visible_devices([], "GPU")  # hide GPUs so non-CUDA exports never allocate GPU memory

    LOGGER.info(f"\n{prefix} starting export with tensorflow {tf.__version__}...")
    check_version(
        tf.__version__,
        ">=2.0.0",
        name="tensorflow",
        verbose=True,
        msg="https://github.com/ultralytics/ultralytics/issues/5161",
    )

    output_dir = Path(output_dir)
    model = tf.Module()
    model.serving_default = function = onnx2tf(onnx_file)
    tf.saved_model.save(model, str(output_dir), signatures=function)
    if quantize == 8:
        converter = tf.lite.TFLiteConverter.from_concrete_functions([function], model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.representative_dataset = lambda: ([x[None].astype(np.float32, copy=False) / 255] for x in images)
        converter.inference_input_type = converter.inference_output_type = tf.int8
        (output_dir / f"{Path(onnx_file).stem}_full_integer_quant.tflite").write_bytes(
            drop_int8_limits(converter.convert(), flatbuffer_utils)
        )
    return function


def keras2pb(model, output_file: Path | str, metadata: dict | None = None, prefix: str = "") -> str:
    """Write a TensorFlow function as a frozen GraphDef (.pb) file.

    Args:
        model (tf.types.experimental.ConcreteFunction): Function that `onnx2saved_model` returns.
        output_file (Path | str): Output ``.pb`` file path.
        metadata (dict | None): Optional metadata embedded in the ``.pb`` as ONNX ``metadata_props``.
        prefix (str, optional): Logging prefix. Defaults to "".

    Returns:
        (str): Path to the exported ``.pb`` file.
    """
    import tensorflow as tf
    from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

    LOGGER.info(f"\n{prefix} starting export with tensorflow {tf.__version__}...")
    m = tf.function(lambda x: model(x))  # input named x
    m = m.get_concrete_function(tf.TensorSpec(model.inputs[0].shape, model.inputs[0].dtype))
    output_file = Path(output_file)
    tf.io.write_graph(
        graph_or_graph_def=convert_variables_to_constants_v2(m).graph,
        logdir=str(output_file.parent),
        name=output_file.name,
        as_text=False,
    )
    if metadata:
        import onnx

        with open(output_file, "ab") as f:  # protobuf messages concatenate, and GraphDef parsers skip unknown fields
            f.write(add_onnx_metadata(onnx.ModelProto(), metadata).SerializeToString())
    return str(output_file)


def tflite2edgetpu(tflite_file: str | Path, output_dir: str | Path, prefix: str = "") -> str:
    """Convert a TensorFlow Lite model to Edge TPU format using the Edge TPU compiler.

    Args:
        tflite_file (str | Path): Path to the input TensorFlow Lite (.tflite) model file.
        output_dir (str | Path): Output directory path for the compiled Edge TPU model.
        prefix (str, optional): Logging prefix. Defaults to "".

    Returns:
        (str): Path to the exported Edge TPU model file.

    Raises:
        FileNotFoundError: If the Edge TPU compiler is missing and auto-install is disabled.

    Notes:
        Auto-installs the Edge TPU compiler if not found. The function compiles the TFLite model
        for optimal performance on Google's Edge TPU hardware accelerator.
    """
    import shlex
    import shutil
    import subprocess

    help_url = "https://coral.ai/docs/edgetpu/compiler/"
    assert LINUX and not ARM64, f"export only supported on Linux x86_64. See {help_url}"
    # Google's Coral apt repo is gone, so a missing compiler installs from the unmodified edgetpu-compiler 16.0
    # package files, needing no apt or sudo
    bundle = USER_CONFIG_DIR / "edgetpu-compiler" / "usr" / "bin" / "edgetpu_compiler_bin"
    system = shutil.which("edgetpu_compiler")
    if not system and not (bundle / "edgetpu_compiler").is_file():
        if not AUTOINSTALL:
            raise FileNotFoundError(
                f"Edge TPU compiler not found and YOLO_AUTOINSTALL=False. Install it from {help_url}"
            )
        LOGGER.info(f"\n{prefix} export requires Edge TPU compiler, downloading...")
        safe_download(
            "https://github.com/ultralytics/assets/releases/download/v0.0.0/edgetpu-compiler_16.0_amd64.tar.gz",
            dir=bundle.parents[2],
            delete=True,
        )
        for f in bundle.iterdir():
            f.chmod(0o755)  # tar extraction does not restore mode bits
    # The bundled loader runs directly: Google's launcher script breaks on paths with spaces
    compiler = (
        [system]
        if system
        else [str(bundle / "ld-linux-x86-64.so.2"), "--library-path", str(bundle), str(bundle / "edgetpu_compiler")]
    )

    ver = (
        subprocess.run([*compiler, "--version"], capture_output=True, check=True).stdout.decode().rsplit(maxsplit=1)[-1]
    )
    LOGGER.info(f"\n{prefix} starting export with Edge TPU compiler {ver}...")

    cmd = [
        *compiler,
        "--out_dir",
        str(output_dir),
        "--show_operations",
        "--search_delegate",
        "--delegate_search_step",
        "20",
        "--timeout_sec",
        "180",
        str(tflite_file),
    ]  # argv list avoids shell metacharacter issues in output_dir/tflite_file paths
    LOGGER.info(f"{prefix} running '{shlex.join(cmd)}'")
    subprocess.run(cmd, check=True)
    return str(Path(output_dir) / f"{Path(tflite_file).stem}_edgetpu.tflite")


def gd_outputs(gd):
    """Return TensorFlow GraphDef model output node names."""
    consumed = {x.split(":")[0].lstrip("^") for n in gd.node for x in n.input}  # inputs are "name:port" or "^name"
    return sorted(f"{n.name}:0" for n in gd.node if n.name not in consumed)
