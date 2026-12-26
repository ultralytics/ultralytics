# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import ast
import json
import re
import types
from collections import Counter
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path

import torch

from ultralytics.utils import IS_JETSON, LOGGER, TORCH_VERSION, ThreadingLocked, is_dgx, is_jetson
from ultralytics.utils.checks import (
    ONNXRUNTIME_BUILDS,
    ONNXRUNTIME_CUDA,
    check_requirements,
    check_tensorrt,
    check_version,
)
from ultralytics.utils.export.onnx import onnx_to_fp16
from ultralytics.utils.torch_utils import TORCH_2_4, TORCH_2_13, is_qat


@lru_cache
def get_tensorrt_logger():
    """Return the shared TensorRT logger, kept alive for every builder and inference runtime."""
    import tensorrt as trt

    return trt.Logger(trt.Logger.INFO)


class _NormalizeCoords(torch.nn.Module):
    """Wrap a model with input-relative box and pose coordinates for per-tensor quantization."""

    def __init__(self, model: torch.nn.Module, h: int, w: int, task: str, nc: int, kpt_shape: tuple | None):
        """Initialize with the wrapped model and prediction metadata."""
        super().__init__()
        self.model = model
        self.h = h
        self.w = w
        self.task = task
        self.nc = nc
        self.kpt_shape = kpt_shape

    def forward(self, x: torch.Tensor):
        """Run the wrapped model and normalize its coordinate channels by input size."""
        y = self.model(x)
        det = y[0] if isinstance(y, (tuple, list)) else y
        box_wh = torch.tensor([self.w, self.h, self.w, self.h], dtype=det.dtype, device=det.device).view(1, 4, 1)
        parts = [det[:, :4] / box_wh]
        if self.task == "pose" and self.kpt_shape:
            parts.append(det[:, 4 : 4 + self.nc])
            b, _, a = det.shape
            kpts = det[:, 4 + self.nc :].view(b, self.kpt_shape[0], self.kpt_shape[1], a)
            kpt_wh = torch.tensor([self.w, self.h], dtype=det.dtype, device=det.device).view(1, 1, 2, 1)
            kpts = torch.cat([kpts[:, :, :2] / kpt_wh, kpts[:, :, 2:]], dim=2)
            parts.append(kpts.reshape(b, -1, a))
        else:
            parts.append(det[:, 4 : 4 + self.nc])
            if det.shape[1] > 4 + self.nc:
                parts.append(det[:, 4 + self.nc :])
        det = torch.cat(parts, dim=1)
        return (det, *y[1:]) if isinstance(y, (tuple, list)) else det


# NMSModel's own ops in nms=True exports (root ONNX scope, the wrapped model is under /model): its class-offset boxes
# lose their geometry below FP32 and same-class duplicates survive embedded NMS
NMS_SCOPE = re.compile(r"^/[^/]+$")


def best_onnx_opset(onnx: types.ModuleType) -> int:
    """Return max ONNX opset for this torch version with ONNX fallback.

    Args:
        onnx (types.ModuleType): The imported `onnx` module, used to cap the opset at the installed ONNX version.

    Returns:
        (int): The ONNX opset version to export with.
    """
    version = ".".join(TORCH_VERSION.split(".")[:2])
    opset = {
        "1.8": 12,
        "1.9": 12,
        "1.10": 13,
        "1.11": 14,
        "1.12": 15,
        "1.13": 17,
        "2.0": 17,  # reduced from 18 to fix ONNX errors
        "2.1": 17,  # reduced from 19
        "2.2": 17,  # reduced from 19
        "2.3": 17,  # reduced from 19
    }.get(version, 18)
    # torch>=2.4 supports opset>=19, but ONNX Runtime CUDA has no Resize-19 or ReduceMax-20 kernel, so opset>=19 runs
    # those nodes on the CPU and copies their tensors back and forth. Its static INT8 quantization also rejects opset>=21.
    return min(opset, onnx.defs.onnx_opset_version())


@ThreadingLocked()
def torch2onnx(
    model: torch.nn.Module,
    im: torch.Tensor | tuple[torch.Tensor, ...],
    output_file: Path | str,
    opset: int = 14,
    input_names: list[str] | None = None,
    output_names: list[str] | None = None,
    dynamic: dict | None = None,
) -> str:
    """Export a PyTorch model to ONNX format.

    torch>=2.13 exports opset>=18 with the torch.export-based exporter. Older torch and opsets, QAT models whose Q/DQ
    nodes need its symbolics, and models torch.export cannot trace use the deprecated TorchScript-based exporter. Both
    name nodes by module scope (e.g. ``/model.23/cv2.0/cv2.0.2/Conv``) and dynamic axes as declared, so tools that
    select layers by name, like TensorRT INT8 precision constraints, work with either.

    Args:
        model (torch.nn.Module): The PyTorch model to export.
        im (torch.Tensor | tuple[torch.Tensor, ...]): Example input tensor(s) for tracing.
        output_file (Path | str): Path to save the exported ONNX file.
        opset (int): ONNX opset version to use for export.
        input_names (list[str] | None): List of input tensor names. Defaults to ``["images"]``.
        output_names (list[str] | None): List of output tensor names. Defaults to ``["output0"]``.
        dynamic (dict | None): Dictionary specifying dynamic axes for inputs and outputs.

    Returns:
        (str): Path to the exported ONNX file.
    """
    if input_names is None:
        input_names = ["images"]
    if output_names is None:
        output_names = ["output0"]
    if TORCH_2_13 and opset >= 18 and not is_qat(model):
        try:  # torch.export does not trace every model yet, e.g. YOLOv9 with dynamic shapes
            check_requirements("onnxscript>=0.7.2")  # torch 2.14 NMS exports fail with onnxscript<0.7.2
            # torch.export can specialize a size-1 batch, e.g. YOLOE heads or attention on 1x1 maps
            batch = dynamic and isinstance(im, torch.Tensor) and len(im) == 1 and 0 in dynamic.get(input_names[0], ())
            program = torch.onnx.export(
                model.eval(),  # wrappers like NMSModel are built in train mode, which the TorchScript exporter overrode
                torch.cat((im, im)) if batch else im,
                opset_version=opset,
                input_names=input_names,
                output_names=output_names,
                dynamic_shapes=tuple(dynamic.get(name) for name in input_names) if dynamic else None,
                dynamo=True,
                verbose=False,
            )
        except Exception as e:
            e = e.__cause__ or e  # torch.onnx wraps the torch.export error in a multi-line report
            LOGGER.warning(f"torch.export-based ONNX export failed, using the TorchScript-based exporter: {e!r:.300}")
        else:
            for value in program.model.graph.outputs:  # torch.export derives output axes, keep the declared names
                axes = (dynamic or {}).get(value.name)
                for axis, name in axes.items() if isinstance(axes, dict) else ():
                    value.shape[axis] = name
            seen = Counter()
            for node in program.model.graph:
                # e.g. ['', 'model.23', 'model.23.cv2.0', 'model.23.cv2.0.2', 'conv2d'] -> /model.23/cv2.0/cv2.0.2/Conv
                if scopes := node.metadata_props.get("pkg.torch.onnx.name_scopes"):
                    scopes = ast.literal_eval(scopes)[1:-1]
                    scope = "/".join(["", *(re.sub(r".*\.(?=[^.]*[^.\d])", "", s) for s in scopes)])
                else:  # optimizer-fused nodes have no scope, take their input's so NMS_SCOPE matches only NMS nodes
                    producer = node.inputs[0].producer() if node.inputs and node.inputs[0] is not None else None
                    scope = producer.name.rpartition("/")[0] if producer else ""
                name = f"{scope}/{node.op_type}"
                node.name = f"{name}_{seen[name]}" if seen[name] else name
                seen[name] += 1
                node.metadata_props.clear()  # drop stack traces and local source paths
            program.save(output_file)
            return str(output_file)
    kwargs = {"dynamo": False} if TORCH_2_4 else {}
    torch.onnx.export(
        model,
        im,
        str(output_file),
        opset_version=opset,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic,
        **kwargs,
    )
    return str(output_file)


def head_output_pattern(graph) -> re.Pattern:
    """Return a pattern for the head's output layers in an ONNX graph: its bare convolutions and DFL."""
    # search, not match: nms=True exports prefix every name with "/model"; torch<1.13 and YOLO-NAS graphs have none
    head = max((int(m[1]) for n in graph.node if (m := re.search(r"/model\.(\d+)/", n.name))), default=-1)
    return re.compile(rf".*/model\.{head}/((?!.*/conv/).*/Conv(Transpose)?$|dfl/)")


def check_tensorrt_11() -> bool:
    """Install TensorRT if it is missing or unsupported, and return whether its version is 11 or newer.

    The version comes from the package metadata, because importing TensorRT before the ONNX export can crash it
    https://github.com/ultralytics/ultralytics/issues/7016
    """
    # Force re-install TensorRT on CUDA 13 ARM devices to >=10.15 for RT-DETR exports
    # https://github.com/ultralytics/ultralytics/issues/22873
    if is_jetson(jetpack=7) or is_dgx():
        check_tensorrt("10.15")
    elif not find_spec("tensorrt"):
        check_tensorrt()
    # NVIDIA containers still list their own `tensorrt` after check_tensorrt installs another version over it
    names = "tensorrt-cu13", "tensorrt-cu12", "tensorrt"
    return next((check_version(name, ">=11") for name in names if check_version(name, "")), False)


def onnx2engine(
    onnx_file: str,
    output_file: Path | str | None = None,
    workspace: float | None = None,
    quantize: int | str | None = None,
    dynamic: bool = False,
    shape: tuple[int, int, int, int] = (1, 3, 640, 640),
    dla: int | None = None,
    dataset=None,
    metadata: dict | None = None,
    verbose: bool = False,
    prefix: str = "",
    profiles: dict[str, tuple] | None = None,
    optimize: bool = False,
) -> str:
    """Export a YOLO model to TensorRT engine format.

    Args:
        onnx_file (str): Path to the ONNX file to be converted.
        output_file (Path | str | None): Path to save the generated TensorRT engine file.
        workspace (float | None): Workspace size in GiB for TensorRT, or None for TensorRT auto-allocation.
        quantize (int | str | None): Precision scheme, 16 for FP16 or 8 for INT8.
        dynamic (bool, optional): Enable dynamic input shapes.
        shape (tuple[int, int, int, int], optional): Input shape (batch, channels, height, width).
        dla (int | None): DLA core to use (Jetson devices only).
        dataset (ultralytics.data.build.InfiniteDataLoader, optional): Dataset for INT8 calibration, unused when the
            ONNX graph already carries Q/DQ ranges.
        metadata (dict | None): Metadata to include in the engine file; its `stride` sizes the dynamic minimum shape.
        verbose (bool, optional): Enable verbose logging.
        prefix (str, optional): Prefix for log messages.
        profiles (dict[str, tuple] | None): Optional per-input TensorRT optimization profiles mapping input name to
            ``(min_shape, opt_shape, max_shape)``.
        optimize (bool, optional): Build at the highest builder optimization level (5) instead of the TensorRT default
            (3), which searches more tactics for a faster engine at the cost of a longer build.

    Returns:
        (str): Path to the exported engine file.

    Raises:
        ValueError: If INT8 calibration lacks a dataset, or DLA is requested on a non-Jetson device, on TensorRT 11, or
            without FP16/INT8 precision.
        RuntimeError: If the ONNX file cannot be parsed or the engine build fails.

    Notes:
        TensorRT version compatibility is handled for workspace size and engine building. On TensorRT 7-10, INT8
        calibration uses an ``IInt8Calibrator`` over ``dataset``, while FP16/INT8 are enabled with builder flags. On
        TensorRT 11 these were removed in favor of strongly-typed networks, so INT8 needs an ONNX graph with Q/DQ nodes,
        and all other operators are converted to FP16 by `onnx_to_fp16`. The TensorRT 7-10 path keeps the head Sigmoid
        layers in FP32 to preserve confidence-score calibration (see #24668) and the head's output layers in FP16 for
        accuracy. Metadata is serialized and written to the engine file if provided.
    """
    import onnx

    check_tensorrt_11()
    import tensorrt as trt

    check_version(trt.__version__, ">=7.0.0", name="tensorrt", hard=True)
    check_version(
        trt.__version__,
        "!=10.2.0",
        name="tensorrt",
        verbose=True,
        msg="https://github.com/ultralytics/ultralytics/pull/24367",
    )

    LOGGER.info(f"\n{prefix} starting export with TensorRT {trt.__version__}...")
    output_file = output_file or Path(onnx_file).with_suffix(".engine")

    logger = get_tensorrt_logger()
    logger.min_severity = trt.Logger.VERBOSE if verbose else trt.Logger.INFO

    # Engine builder
    builder = trt.Builder(logger)
    config = builder.create_builder_config()
    if optimize:
        if hasattr(config, "builder_optimization_level"):  # TensorRT >= 8.6
            config.builder_optimization_level = 5  # longer build, faster engine; TensorRT defaults to 3
        else:
            LOGGER.warning(f"{prefix} optimize=True requires TensorRT>=8.6 (got {trt.__version__}), ignoring.")
    workspace_bytes = int((workspace or 0) * (1 << 30))
    trt_major = int(trt.__version__.split(".", 1)[0])
    is_trt10 = trt_major >= 10
    # TensorRT >= 11 is strongly-typed only: precision builder flags and IInt8Calibrator removed
    is_trt11 = trt_major >= 11
    if workspace_bytes > 0:
        if hasattr(config, "set_memory_pool_limit"):
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_bytes)
        else:  # TensorRT 7 fallback
            config.max_workspace_size = workspace_bytes
    # EXPLICIT_BATCH flag is removed in TensorRT 10 (explicit batch is the only/default mode); keep it for TRT 7/8
    flag = 0 if is_trt10 else (1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    network = builder.create_network(flag)
    # platform_has_fast_fp16/int8 were removed from the Builder in TensorRT 10; default to True when absent
    use_fp16 = getattr(builder, "platform_has_fast_fp16", True) and quantize == 16
    use_int8 = getattr(builder, "platform_has_fast_int8", True) and quantize == 8
    onnx_graph = onnx.load(onnx_file, load_external_data=False).graph
    qdq = any(n.op_type == "QuantizeLinear" for n in onnx_graph.node)
    fp16_onnx = any(i.type.tensor_type.elem_type == 10 for i in onnx_graph.input)  # TensorProto.FLOAT16
    calibrate = use_int8 and not qdq  # explicit quantization carries its ranges in the graph
    nms = (metadata or {}).get("args", {}).get("nms")  # NMSModel-wrapped export, the only owner of NMS_SCOPE
    if calibrate and is_trt11:
        raise ValueError("TensorRT 11 INT8 needs an ONNX model with Q/DQ nodes, as written by the YOLO exporter.")
    if calibrate and dataset is None:
        raise ValueError("INT8 TensorRT export requires a calibration dataset.")

    # Optionally switch to DLA if enabled
    if dla is not None:
        if not IS_JETSON:
            raise ValueError("DLA is only available on NVIDIA Jetson devices")
        if is_trt11:
            # DLA is unsupported in TensorRT 11 (through at least 11.4) and is planned to return in a later release
            # https://docs.nvidia.com/deeplearning/tensorrt/latest/api/migration/tensorrt-10x-to-11x-jetson.html
            raise ValueError("DLA is not supported in TensorRT 11; export with TensorRT 10.x to use DLA.")
        LOGGER.info(f"{prefix} enabling DLA on core {dla}...")
        if not use_fp16 and not use_int8:
            raise ValueError(
                "DLA requires either quantize=16 (FP16) or quantize=8 (INT8). Please enable one of them and try again."
            )
        config.default_device_type = trt.DeviceType.DLA
        config.DLA_core = int(dla)
        config.set_flag(trt.BuilderFlag.GPU_FALLBACK)

    # TensorRT 11 is strongly-typed and removed the FP16/INT8 builder flags and INT8 calibrator, so the ONNX graph must
    # carry the precision: Q/DQ nodes for INT8, and FP16 for everything else
    if is_trt11 and (use_int8 or (use_fp16 and not fp16_onnx)):
        LOGGER.info(f"{prefix} converting ONNX to FP16...")
        check_requirements([(ONNXRUNTIME_CUDA, *ONNXRUNTIME_BUILDS)])
        # TensorRT runs every operator in FP16, except these three that ONNX defines with FP32 inputs
        fp32 = ["NonMaxSuppression", "Range", "Upsample"]
        model = onnx_to_fp16(onnx.load(onnx_file), nms=nms, op_block_list=fp32)
        onnx_file = str(Path(onnx_file).with_suffix(".fp16.onnx"))
        onnx.save(model, onnx_file)

    # Read ONNX file
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(onnx_file):
        raise RuntimeError(f"failed to load ONNX file: {onnx_file}")

    # Network inputs
    inputs = [network.get_input(i) for i in range(network.num_inputs)]
    outputs = [network.get_output(i) for i in range(network.num_outputs)]
    for inp in inputs:
        LOGGER.info(f'{prefix} input "{inp.name}" with shape{inp.shape} {inp.dtype}')
    for out in outputs:
        LOGGER.info(f'{prefix} output "{out.name}" with shape{out.shape} {out.dtype}')

    hint = ""
    if profiles:
        profile = builder.create_optimization_profile()
        for name, (mn, opt, mx) in profiles.items():
            profile.set_shape(name, min=mn, opt=opt, max=mx)
        config.add_optimization_profile(profile)
    elif dynamic:
        profile = builder.create_optimization_profile()
        old_qdq_gpu = (qdq or (is_trt11 and use_int8)) and torch.cuda.get_device_capability() <= (7, 5)  # e.g. T4
        min_side = max(64, 2 * (metadata or {}).get("stride", 32)) if old_qdq_gpu else 32  # lacks 1x1 INT8 Q/DQ
        min_shape = (1, shape[1], *(min(min_side, d) for d in shape[2:]))  # minimum input shape, capped at imgsz
        max_shape = (*shape[:2], *(2 * d for d in shape[2:]))  # max input shape, 2x imgsz
        for inp in inputs:
            inp_min = tuple(d if d != -1 else lo for d, lo in zip(inp.shape, min_shape))
            inp_max = tuple(d if d != -1 else hi for d, hi in zip(inp.shape, max_shape))
            profile.set_shape(inp.name, min=inp_min, opt=shape, max=inp_max)
            hint = f" or lower batch or imgsz: dynamic=True builds for inputs up to {inp_max}"
        config.add_optimization_profile(profile)
        if calibrate and not is_trt10:  # deprecated in TensorRT 10, causes internal errors
            config.set_calibration_profile(profile)

    LOGGER.info(
        f"{prefix} building {'INT8' if use_int8 else 'FP' + ('16' if use_fp16 else '32')} engine as {output_file}"
    )
    if use_int8 and not is_trt11:
        config.set_flag(trt.BuilderFlag.INT8)
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    # Explicit Q/DQ graphs need neither calibration nor per-layer Sigmoid constraints.
    if calibrate:

        class EngineCalibrator(trt.IInt8Calibrator):
            """Custom INT8 calibrator for TensorRT engine optimization.

            This calibrator provides the necessary interface for TensorRT to perform INT8 quantization calibration using
            a dataset. It handles batch generation and calibration algorithm selection.

            Attributes:
                dataset: Dataset for calibration.
                data_iter: Iterator over the calibration dataset.
                algo (trt.CalibrationAlgoType): Calibration algorithm type.
                batch (int): Batch size for calibration.

            Methods:
                get_algorithm: Get the calibration algorithm to use.
                get_batch_size: Get the batch size to use for calibration.
                get_batch: Get the next batch to use for calibration.
                read_calibration_cache: Return no cache so every export calibrates the current model and data.
                write_calibration_cache: Discard the calibration cache.
            """

            def __init__(self, dataset) -> None:  # ultralytics.data.build.InfiniteDataLoader
                """Initialize the INT8 calibrator with a dataset."""
                trt.IInt8Calibrator.__init__(self)
                self.dataset = dataset
                self.data_iter = iter(dataset)
                self.algo = (
                    trt.CalibrationAlgoType.ENTROPY_CALIBRATION_2  # DLA quantization needs ENTROPY_CALIBRATION_2
                    if dla is not None
                    else trt.CalibrationAlgoType.MINMAX_CALIBRATION
                )
                self.batch = dataset.batch_size

            def get_algorithm(self) -> trt.CalibrationAlgoType:
                """Get the calibration algorithm to use."""
                return self.algo

            def get_batch_size(self) -> int:
                """Get the batch size to use for calibration."""
                return self.batch or 1

            def get_batch(self, names) -> list[int] | None:
                """Get the next batch to use for calibration, as a list of device memory pointers."""
                try:
                    # Keep the active calibration batch on self so CUDA memory stays alive while TensorRT reads it
                    self.im = next(self.data_iter)["img"].to("cuda").float() / 255.0
                    return [int(self.im.data_ptr())]
                except StopIteration:
                    self.im = None
                    # Return None to signal to TensorRT there is no calibration data remaining
                    return None

            def read_calibration_cache(self) -> None:
                """Return no cache so every export calibrates the current model and data."""

            def write_calibration_cache(self, cache: bytes) -> None:
                """Discard the calibration cache, which would be stale for any other model or data."""

        # Load dataset w/ builder (for batching) and calibrate
        config.int8_calibrator = EngineCalibrator(dataset)

    if (use_fp16 or use_int8 or qdq) and not is_trt11:  # unquantized layers take the fastest precision allowed
        config.set_flag(trt.BuilderFlag.FP16)
        # Implicit quantization cannot exclude op types, so keep the head Sigmoid (an ACTIVATION layer named after its
        # ONNX node) in FP32 via per-layer precision constraints to preserve confidence-score calibration, mirroring the
        # OpenVINO IgnoredScope
        # https://github.com/ultralytics/ultralytics/issues/24668, and the head's output layers and DFL in FP16 as
        # `prepare_qat` does. Scope this to the head: every SiLU activation is also a Sigmoid, and
        # constraining all of them costs INT8 speed across backbone and neck.
        names = [network.get_layer(i).name for i in range(network.num_layers)]
        # search, not match: nms=True exports wrap the model in NMSModel, prefixing every name with "/model"
        indices = [int(m.group(1)) for n in names if (m := re.search(r"/model\.(\d+)/", n))]
        head = f"/model.{max(indices)}/" if indices else "/"
        count = 0
        for i in range(network.num_layers):
            layer = network.get_layer(i)
            float_out = [j for j in range(layer.num_outputs) if layer.get_output(j).dtype == trt.float32]
            # FP32 as on TRT 11, with the NMS layer itself (LayerType.NMS since TRT 8.5, a plugin before)
            if nms and NMS_SCOPE.match(layer.name) and (float_out or str(layer.type).endswith(("NMS", "PLUGIN_V2"))):
                dtype = trt.float32
            elif not calibrate or head not in layer.name:
                continue
            elif layer.type == trt.LayerType.ACTIVATION and "sigmoid" in layer.name.lower():
                dtype = trt.float32
            elif layer.name.endswith(("/Conv", "/ConvTranspose")) and (
                "/conv/" not in layer.name or "/dfl/" in layer.name
            ):
                dtype = trt.float16
            else:
                continue
            layer.precision = dtype
            for j in float_out:
                layer.set_output_type(j, dtype)
            count += 1
        if count:
            flag = (
                trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS
                if hasattr(trt.BuilderFlag, "OBEY_PRECISION_CONSTRAINTS")
                else trt.BuilderFlag.STRICT_TYPES
            )
            config.set_flag(flag)  # OBEY_PRECISION_CONSTRAINTS replaced STRICT_TYPES in TensorRT 8.2
            LOGGER.info(f"{prefix} keeping {count} layers at their accuracy precision")

    # Write file
    if hasattr(builder, "build_serialized_network"):
        engine = builder.build_serialized_network(network, config)
    else:
        engine = builder.build_engine(network, config)
        engine = None if engine is None else engine.serialize()
    if engine is None:
        raise RuntimeError(f"TensorRT engine build failed, check logs for errors{hint}")
    with open(output_file, "wb") as t:
        if metadata is not None:
            meta = json.dumps(metadata)
            t.write(len(meta).to_bytes(4, byteorder="little", signed=True))
            t.write(meta.encode())
        t.write(engine)
    return str(output_file)
