# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import json
import math
import subprocess
import sys
import threading
import types
import zipfile
from pathlib import Path

import numpy as np
import torch

from ultralytics.nn.modules import OBB, Classify, Depth, Detect
from ultralytics.utils import LOGGER, TORCH_VERSION
from ultralytics.utils.export.engine import _NormalizeCoords

_QUANT_LOCK = threading.Lock()


def _litert_cat_levels(
    self, head: torch.nn.ModuleList, x: list[torch.Tensor], c: int, *args: torch.Tensor
) -> torch.Tensor:
    """Join feature levels in LiteRT's NHWC layout before transposing once to (batch, channels, anchors)."""
    bs = x[0].shape[0]
    levels = [m(xi, *args).permute(0, 2, 3, 1).reshape(bs, -1, c) for m, xi in zip(head, x)]
    return torch.cat(levels, 1).transpose(1, 2).contiguous()


def _litert_grouped_topk(x: torch.Tensor, k: int, groups: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Select the top k of x along dim 1 with int32 indices, which GPU delegates accept and int64 they do not."""
    values, index = Detect._grouped_topk(x, k, groups)
    return values, index.int()


def _litert_gather(self, x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Select index (batch, k) rows of x along dim 1 without gather_nd, which GPU delegates do not implement."""
    b, n = x.shape[:2]
    offset = torch.arange(b, device=x.device, dtype=index.dtype)[..., None] * n
    return x.flatten(0, 1).index_select(0, (index + offset).flatten()).view(b, index.shape[1], *x.shape[2:])


def _litert_depth_forward(self, x: list[torch.Tensor]) -> torch.Tensor:
    """Predict depth without EXP or POW (NPU-safe) using (sigmoid(y/2) / sigmoid(-y/2)) squared."""
    y = (self.cal_a * self.log_depth(x) + self.cal_b) / 2
    depth = (r := torch.sigmoid(y) / torch.sigmoid(-y)) * r
    if self.export:
        depth = torch.nn.functional.interpolate(depth, scale_factor=4.0, mode="bilinear", align_corners=True)
        if self.format == "litert":  # no-op ReLU stops the Intel NPU compiler corrupting the final reshape
            depth = depth.relu()
    return depth


def _litert_obb_decode_bboxes(bboxes: torch.Tensor, anchors: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Decode rotated boxes like dist2rbox without SIN, COS, FLOOR, or ROUND (unsupported on MediaTek NPUs)."""
    q, p = torch.ops.quantized_decomposed, (1.0, 0, -128, 127, torch.int8)  # registered by litert_torch
    turns = q.dequantize_per_tensor(q.quantize_per_tensor(angle / (2 * math.pi), *p), *p)
    h = (angle - 2 * math.pi * turns) / 2  # [-pi/2, pi/2]
    h2 = h * h
    sin = h * (1 + h2 * (-1 / 6 + h2 * (1 / 120 + h2 * (-1 / 5040 + h2 / 362880))))
    cos = 1 + h2 * (-1 / 2 + h2 * (1 / 24 + h2 * (-1 / 720 + h2 * (1 / 40320 - h2 / 3628800))))
    sin, cos = 2 * sin * cos, cos * cos - sin * sin
    lt, rb = bboxes.split(2, dim=1)
    xf, yf = ((rb - lt) / 2).split(1, dim=1)
    return torch.cat([torch.cat([xf * cos - yf * sin, xf * sin + yf * cos], dim=1) + anchors, lt + rb], dim=1)


def _drop_int8_limits(file: Path, utils) -> None:
    """Drop each MAXIMUM with the lowest INT8 value, as a SiLU input limit becomes once quantized: it changes nothing."""
    model = utils.read_model(str(file))
    for b in model.buffers:
        b.data = None if b.data is None else np.array(b.data, np.uint8)  # other types are written byte by byte
    for g in model.subgraphs:
        source = {}  # output of each dropped op to its input
        for op in g.operators:
            op.inputs = [source.get(i, i) for i in op.inputs]
            maximum = model.operatorCodes[op.opcodeIndex].builtinCode == utils.schema_fb.BuiltinOperator.MAXIMUM
            if maximum and np.array_equal(model.buffers[g.tensors[op.inputs[1]].buffer].data, [128]):  # -128 as INT8
                source[op.outputs[0]] = op.inputs[0]
        g.operators = [op for op in g.operators if op.outputs[0] not in source]
    utils.write_model(model, str(file))


def torch2litert(
    model: torch.nn.Module,
    im: torch.Tensor,
    file: Path | str,
    quantize: int | str | None = None,
    calibration_dataset: torch.utils.data.DataLoader | None = None,
    metadata: dict | None = None,
    prefix: str = "",
) -> str:
    """Export a PyTorch model to LiteRT format using litert_torch, with optional INT8 quantization.

    Three INT8 schemes are supported via ``quantize``: ``8`` applies static INT8 (int8 weights + int8 activations) and
    ``'w8a16'`` static INT8 weights with int16 activations, both with FP32 Detect, Depth, and Classify head outputs plus
    the upsample-and-add steps of the Depth decoder, and both requiring a ``calibration_dataset``; ``'w8a32'`` applies
    dynamic/weight-only INT8 (int8 weights + FP32 activations) and needs no calibration. ``None``/``32`` exports FP32.
    FP16 is not exported as a separate model: LiteRT runs an FP32 model in FP16 at runtime via the GPU delegate (FP16 by
    default) or the XNNPACK ``FORCE_FP16`` flag on ARM.

    Args:
        model (torch.nn.Module): The PyTorch model to export.
        im (torch.Tensor): Example input tensor for tracing.
        file (Path | str): Source model file path used to derive the output ``.tflite`` path.
        quantize (int | str | None): Quantization scheme: ``8`` (static INT8), ``'w8a16'`` (static int8 weights + int16
            activations), ``'w8a32'`` (dynamic INT8), or ``None``/``32`` (FP32).
        calibration_dataset (DataLoader | None): Calibration dataloader for static quantization, as returned by
            ``get_int8_calibration_dataloader``. Required when ``quantize`` is ``8`` or ``'w8a16'``.
        metadata (dict | None): Optional metadata embedded in the ``.tflite`` as a ``metadata.json`` entry.
        prefix (str): Prefix for log messages.

    Returns:
        (str): Path to the exported ``.tflite`` file with metadata embedded as a ``metadata.json`` entry.
    """
    from ultralytics.utils.checks import check_requirements, check_version

    # litert-torch pulls torchao, and torchao>=0.18 declares no torch floor but needs torch>=2.10 (ScalingType import)
    cap = () if check_version(TORCH_VERSION, "2.10.0") else ("torchao<0.18.0",)
    check_requirements(("litert-torch>=0.11.0", *cap), constrain=cap)  # brings ai-edge-litert and litert-quantizer
    import litert_torch

    static_int8 = quantize == 8
    static_int16 = quantize == "w8a16"
    dynamic_int8 = quantize == "w8a32"
    if (static_int8 or static_int16) and calibration_dataset is None:
        raise ValueError(f"LiteRT quantize={quantize!r} export requires a calibration dataset.")
    LOGGER.info(f"\n{prefix} starting export with litert_torch {litert_torch.__version__}...")
    file = Path(file)
    quant_tag = "_int8" if static_int8 else "_w8a16" if static_int16 else "_w8a32" if dynamic_int8 else ""

    # Normalize coordinate channels by input size so static quantization keeps scores (denormalized in LiteRTBackend).
    # End-to-end models output post-NMS pixel coordinates in FP32 (no scale collapse), so they are left as-is.
    meta = metadata or {}
    task = meta.get("task")
    if (
        task in {"detect", "segment", "pose", "obb"}
        and not meta.get("end2end", False)
        and meta.get("head") != "RTDETRDecoder"
    ):
        model = _NormalizeCoords(
            model, int(im.shape[2]), int(im.shape[3]), task, len(meta.get("names", {})), meta.get("kpt_shape")
        )

    for m in model.modules():  # int32 indices, gather_nd-free gather, and NPU-safe depth/OBB keep graphs on GPU/NPU
        if isinstance(m, Detect):
            m._cat_levels = types.MethodType(_litert_cat_levels, m)
            m._grouped_topk = _litert_grouped_topk
            m._gather = types.MethodType(_litert_gather, m)
        if isinstance(m, OBB):
            m.decode_bboxes = _litert_obb_decode_bboxes
        if isinstance(m, Depth):
            m.forward = types.MethodType(_litert_depth_forward, m)

    # Lower index_select to tfl.gather: the default lowering emits GATHER_ND, which GPU delegates do not implement
    litert_torch.fx_infra.decomp.add_pre_lower_decomp(
        torch.ops.aten.index_select.default, lambda x, dim, index: torch.ops.tfl.gather(x, index.int(), dim)
    )
    edge_model = litert_torch.convert(model.eval(), (im,))  # export wrappers default to training mode
    tflite_file = file.with_name(f"{file.stem}{quant_tag}.tflite")
    if static_int8 or static_int16 or dynamic_int8:
        from ai_edge_litert.tools import flatbuffer_utils
        from litert_quantizer import calibrator, qtyping, quantizer, recipe
        from litert_quantizer.algorithms.uniform_quantize import uniform_quantize_tensor as uqt

        tflite_file.parent.mkdir(parents=True, exist_ok=True)  # litert-quantizer, unlike export(), creates no folders
        qt = quantizer.Quantizer(edge_model.model_content())  # quantize in memory, no FP32 file to overwrite
        if static_int8 or static_int16:  # static schemes calibrate over representative images
            act = "int8" if static_int8 else "int16"
            LOGGER.info(f"{prefix} applying static quantization (int8 weights + {act} activations)...")
            calib_samples = [{"args_0": batch["img"].numpy()} for batch in calibration_dataset]
            qt.load_quantization_recipe(recipe.static_wi8_ai8() if static_int8 else recipe.static_wi8_ai16())
            # Keep FP32 graph input/output (weights/activations stay int8/int16 internally): matches the historical
            # onnx2tf "fp32 in/out" contract that downstream consumers (LiteRT GPU delegate, on-device runtimes) expect,
            # and avoids forcing every consumer to (de)quantize at the boundary. Must run after load_quantization_recipe.
            for op in (qtyping.TFLOperationName.INPUT, qtyping.TFLOperationName.OUTPUT):
                qt.update_quantization_recipe(
                    regex=".*", operation_name=op, algorithm_key=recipe.AlgorithmName.NO_QUANTIZE
                )
            if any(isinstance(m, (Classify, Depth, Detect)) for m in model.modules()):
                # Keep head output convs and decode float: calibrated ranges clip class logits and depth, one int8
                # scale coarsens boxes. Depth's ConvTranspose2d upsampling stays quantized like Conv and Proto for NPUs
                qt.update_quantization_recipe(
                    regex=r"\.modules\.head\.(?!.*(ultralytics\.nn\.modules\.(conv\.|block\.Proto)|ConvTranspose2d))"
                    r"|_NormalizeCoords;|serving_default_output_",
                    operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
                    algorithm_key=recipe.AlgorithmName.NO_QUANTIZE,
                )
                # Classify linear uses FP16 weights with float logits: dynamic w8a32 breaks MediaTek NPU partitioning
                qt.add_weight_only_config(
                    regex=r"Classify_\d+/torch\.nn\.modules\.linear",
                    operation_name=qtyping.TFLOperationName.FULLY_CONNECTED,
                    num_bits=16,
                    algorithm_key=recipe.AlgorithmName.FLOAT_CASTING,
                )
            result = qt.calibrate(
                {"serving_default": calib_samples}, mode=calibrator.CalibrationMode.CALIBRATION_PROFILER_BASED
            )
            # Floor per-channel symmetric int8 weight scales so dead folded-BN channels never overflow int32 biases
            with _QUANT_LOCK:
                orig_scale = uqt.tensor_zp_scale_from_min_max

                def _safe_zp_scale(min_value, max_value, num_bits, symmetric, *args, **kwargs):
                    zp, scale = orig_scale(min_value, max_value, num_bits, symmetric, *args, **kwargs)
                    if symmetric and num_bits == 8 and isinstance(scale, np.ndarray) and scale.size > 1:
                        scale = np.maximum(scale, np.float32(1e-5))
                    return zp, scale

                uqt.tensor_zp_scale_from_min_max = _safe_zp_scale
                try:
                    qt.quantize(calibration_result=result).export_model(str(tflite_file), overwrite=True)
                finally:
                    uqt.tensor_zp_scale_from_min_max = orig_scale
            if static_int8:
                _drop_int8_limits(tflite_file, flatbuffer_utils)
        else:  # dynamic / weight-only INT8: int8 weights, FP32 activations, no calibration needed
            LOGGER.info(f"{prefix} applying dynamic INT8 quantization (int8 weights + FP32 activations)...")
            qt.load_quantization_recipe(recipe.dynamic_wi8_afp32())
            qt.quantize().export_model(str(tflite_file), overwrite=True)
    else:
        edge_model.export(tflite_file)

    # Embed metadata as a JSON entry appended to the .tflite (zip-tolerant flatbuffer), so the model is a single
    # self-contained file that LiteRTBackend reads back at load time.
    with zipfile.ZipFile(tflite_file, "a", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("metadata.json", json.dumps(metadata or {}))
    return str(tflite_file)


def tflite2nxp(tflite_file: str, output_file: Path, metadata: dict) -> str:
    """Compile an INT8 LiteRT model for i.MX95 using NXP's Neutron SDK 3.3.0.

    Args:
        tflite_file (str): Calibrated INT8 LiteRT model.
        output_file (Path): Destination for the compiled model.
        metadata (dict): Ultralytics metadata to preserve in the compiled model.

    Returns:
        (str): Path to the compiled model, requiring the matching Neutron runtime on i.MX95.
    """
    from ultralytics.utils.checks import check_requirements

    check_requirements("eiq-neutron-sdk==3.3.0", cmds="--extra-index-url https://eiq.nxp.com/repository")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "eiq_neutron_sdk.neutron_compiler.compiler",
            "--input",
            str(tflite_file),
            "--output",
            str(output_file),
            "--target",
            "imx95",
            "--dump-statistics",
        ],
        check=True,
    )
    with zipfile.ZipFile(output_file, "a", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("metadata.json", json.dumps(metadata))
    return str(output_file)
