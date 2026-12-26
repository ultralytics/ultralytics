# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import os
from functools import partial
from pathlib import Path

import numpy as np
import torch

from ultralytics.utils import ARM64, LINUX, LOGGER, WINDOWS, cpu_threads
from ultralytics.utils.checks import check_requirements

from .base import BaseBackend


class OpenVINOBackend(BaseBackend):
    """Intel OpenVINO inference backend for Intel hardware acceleration.

    Loads OpenVINO IR directories, XML files, or ONNX models. Supports automatic device selection and Intel-specific
    device targeting.
    """

    def __init__(self, weight: str | Path, device: torch.device | str, fp16: bool = False, bf16: bool = False):
        """Initialize the OpenVINO backend with an optional CPU BF16 precision hint.

        Args:
            weight (str | Path): Path to an .onnx file, .xml file, or OpenVINO model directory.
            device (torch.device | str): Device to run inference on (e.g., 'cpu', 'xpu', 'npu').
            fp16 (bool): Whether to use FP16 half-precision inference.
            bf16 (bool): Whether to enable CPU BF16 inference precision hint on supported x86 CPUs.
        """
        self.bf16 = bf16
        super().__init__(weight, device, fp16)

    def load_model(self, weight: str | Path) -> None:
        """Load an OpenVINO IR or ONNX model.

        Args:
            weight (str | Path): Path to an .onnx file, .xml file, or OpenVINO model directory.
        """
        LOGGER.info(f"Loading {weight} for OpenVINO inference...")
        w = Path(weight)
        check_requirements("openvino>=2024.0.0")
        if WINDOWS:
            # Windows VMs that report AMX as enabled can still fault on AMX INT8 kernels (0xc000001d), see
            # https://github.com/openvinotoolkit/openvino/issues/37076, so cap oneDNN just below AMX before load
            os.environ.setdefault("ONEDNN_MAX_CPU_ISA", "AVX512_CORE_FP16")
        import openvino as ov

        core = ov.Core()
        if WINDOWS:  # Avoid reduced-precision CPU kernel failures without restricting native FP32 instructions
            core.set_property("CPU", {"INFERENCE_PRECISION_HINT": ov.Type.f32})
        fallback_device = "CPU" if core.available_devices == ["CPU"] else "AUTO"
        name, _, index = str(self.device).upper().partition(":")  # PyTorch device names, 'xpu' is the Intel GPU
        device_name = {"CPU": "CPU", "XPU": f"GPU.{index}" if index else "GPU", "NPU": "NPU"}.get(name, fallback_device)
        self.device = torch.device("cpu")
        if not any(
            device_name in {d, f"{d}.0"} or d.startswith(f"{device_name}.") for d in [*core.available_devices, "AUTO"]
        ):
            LOGGER.warning(f"OpenVINO device '{device_name}' not available. Using '{fallback_device}' instead.")
            device_name = fallback_device

        if not w.is_file():
            w = next(w.glob("*.xml"))

        read_model = partial(core.read_model, str(w))  # OpenVINO finds the matching .bin for XML models
        ov_model = read_model()
        self.apply_metadata(self.read_metadata(w))

        # OpenVINO CPU plugin crashes running INT8 models with dynamic shapes on Intel AMX CPUs (Sapphire Rapids and
        # newer), see https://github.com/openvinotoolkit/openvino/issues/37577, so run those as static models by
        # reshaping and recompiling per input shape in forward() instead
        cpuinfo = Path("/proc/cpuinfo")
        self.read_model = (
            read_model
            if device_name in {"CPU", "AUTO"}
            and len(ov_model.inputs) == 1
            and ov_model.input().get_partial_shape().is_dynamic
            and any(op.get_type_name() == "FakeQuantize" for op in ov_model.get_ops())
            and LINUX
            and cpuinfo.exists()
            and "amx_int8" in cpuinfo.read_text()
            else None
        )
        if self.read_model is not None:
            self.dynamic = False  # fixed letterbox shapes so recompiles stay rare

        # Force sync inference because AsyncInferQueue can hang indefinitely on Intel and AMD CPUs, see
        # https://github.com/ultralytics/ultralytics/issues/25923.
        config = {"PERFORMANCE_HINT": "LATENCY"}
        # ARM CPUs and Intel GPUs default to FP16, which also collapses embedded NMS class-offset boxes into duplicates
        nms = self.metadata.get("args", {}).get("nms")
        if (ARM64 and device_name == "CPU" and (LINUX or nms)) or (nms and device_name.startswith(("GPU", "AUTO"))):
            config["EXECUTION_MODE_HINT"] = ov.properties.hint.ExecutionMode.ACCURACY
            config["INFERENCE_PRECISION_HINT"] = ov.Type.f32
        elif self.bf16 and not WINDOWS and not ARM64 and device_name == "CPU":
            config["INFERENCE_PRECISION_HINT"] = ov.Type.bf16
        if device_name.startswith("NPU"):  # NPU is wrong at batch>1, so compile batch 1 and AutoBackend splits batches
            shape = list(ov_model.input().partial_shape)
            if self.metadata.get("dynamic"):  # NPU needs static shapes, so pin dynamic exports to imgsz
                shape[2:] = self.imgsz
                self.dynamic = self.metadata["dynamic"] = False  # and run them as fixed letterbox models
            ov_model.reshape([1, *shape[1:]])
            self.batch = 1
            if self.task == "depth":  # drop the final upsample NPU gets wrong; depth predict/val resize to input size
                up = ov_model.output().get_node().input_value(0).get_node()
                ov_model = ov.Model([up.input_value(0)], ov_model.get_parameters())
            if self.task == "classify" and "NPU_TURBO" in core.get_property(device_name, "SUPPORTED_PROPERTIES"):
                config["NPU_TURBO"] = "YES"

        self.compile_model = partial(core.compile_model, device_name=device_name, config=config)
        self.ov_compiled_model = self.compile_model(ov_model)
        if LINUX and device_name == "CPU":  # CPU plugin ignores cgroup quotas, openvinotoolkit/openvino#37838
            native = self.ov_compiled_model.get_property("INFERENCE_NUM_THREADS")
            if (threads := cpu_threads(native)) < native:  # recompile only when the quota is tighter than the pool
                config["INFERENCE_NUM_THREADS"] = threads  # partial holds this dict, so reshape recompiles keep it
                self.ov_compiled_model = self.compile_model(ov_model)
        LOGGER.info(
            f"Using OpenVINO LATENCY mode for batch={self.batch} inference on "
            f"{', '.join(np.atleast_1d(self.ov_compiled_model.get_property('EXECUTION_DEVICES')))}..."  # NPU is a str
        )
        # Sync CPU inference leaves the main thread waiting, so the predictor can load the next batch meanwhile. Not
        # AUTO, whose EXECUTION_DEVICES can report CPU while an accelerator is still compiling
        self.prefetch = device_name == "CPU"
        self.ov = ov

    def forward(self, *ims: torch.Tensor) -> list[np.ndarray]:
        """Run Intel OpenVINO inference.

        Args:
            *ims (torch.Tensor): Input tensor(s) in BCHW format.

        Returns:
            (list[np.ndarray]): Model predictions as a list of numpy arrays, one per output layer.
        """
        if len(ims) > 1:
            return list(self.ov_compiled_model([t.cpu().numpy().astype(np.float32, copy=False) for t in ims]).values())
        im = ims[0].cpu().numpy().astype(np.float32, copy=False)
        if self.read_model is not None and self.ov_compiled_model.input().get_partial_shape() != self.ov.PartialShape(
            im.shape
        ):
            ov_model = self.read_model()
            ov_model.reshape(list(im.shape))
            self.ov_compiled_model = self.compile_model(ov_model)

        return list(self.ov_compiled_model(im).values())
