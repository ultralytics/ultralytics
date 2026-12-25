# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from collections import OrderedDict, namedtuple
from pathlib import Path

import numpy as np
import torch

from ultralytics.utils import IS_JETSON, LOGGER, PYTHON_VERSION, ThreadingLocked
from ultralytics.utils.checks import check_requirements, check_tensorrt, check_version
from ultralytics.utils.torch_utils import TORCH_2_1

from .base import BaseBackend


class TensorRTBackend(BaseBackend):
    """NVIDIA TensorRT inference backend for GPU-accelerated deployment.

    Loads and runs inference with NVIDIA TensorRT serialized engines (.engine files). Supports both TensorRT 7-9 and
    TensorRT 10/11 APIs, dynamic input shapes, FP16 precision, and DLA core offloading.
    """

    @ThreadingLocked()  # one load at a time: another load's device work invalidates this load's CUDA graph capture
    def load_model(self, weight: str | Path | bytes) -> None:
        """Load an NVIDIA TensorRT engine from a serialized .engine file or raw engine bytes.

        Args:
            weight (str | Path | bytes): Path to the .engine file with optional embedded metadata, or serialized bytes.
        """
        if not isinstance(weight, (bytes, bytearray)):
            LOGGER.info(f"Loading {weight} for TensorRT inference...")

        if IS_JETSON and check_version(PYTHON_VERSION, "<=3.8.10"):
            check_requirements("numpy==1.23.5")

        try:
            import tensorrt as trt
        except ImportError:
            check_tensorrt()
            import tensorrt as trt

        check_version(trt.__version__, ">=7.0.0", hard=True)
        check_version(trt.__version__, "!=10.2.0", msg="https://github.com/ultralytics/ultralytics/pull/24367")

        if self.device.type == "cpu":
            self.device = torch.device("cuda:0")

        from ultralytics.utils.export.engine import get_tensorrt_logger

        Binding = namedtuple("Binding", ("name", "dtype", "shape", "data"))
        logger = get_tensorrt_logger()

        # Read engine file or serialized bytes
        if isinstance(weight, (bytes, bytearray)):
            metadata, blob = {}, bytes(weight)
        else:
            offset, metadata = self.engine_header(weight)
            with open(weight, "rb") as f:
                f.seek(offset)  # skip the metadata header, if any, that precedes the engine
                blob = f.read()
        with torch.cuda.device(self.device):
            runtime = trt.Runtime(logger)
            if (dla := metadata.get("dla")) is not None:
                runtime.DLA_core = int(dla)
            engine = runtime.deserialize_cuda_engine(blob)
            self.apply_metadata(metadata)
            try:
                self.context = engine.create_execution_context()  # TensorRT binds this to the current device
            except Exception:
                LOGGER.error("TensorRT model exported with a different version than expected\n")
                raise

        # Setup bindings
        self.bindings = OrderedDict()
        self.input_names = []
        self.output_names = []
        self.fp16 = False
        self.dynamic = False
        # TensorRT 10 and 11 both drop the legacy binding API in favor of named I/O tensors
        self.is_trt10 = not hasattr(engine, "num_bindings")
        num = range(engine.num_io_tensors) if self.is_trt10 else range(engine.num_bindings)

        for i in num:
            if self.is_trt10:
                name = engine.get_tensor_name(i)
                dtype = trt.nptype(engine.get_tensor_dtype(name))
                is_input = engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
                shape = tuple(engine.get_tensor_shape(name))
                profile_shape = tuple(engine.get_tensor_profile_shape(name, 0)[1]) if is_input else None
            else:
                name = engine.get_binding_name(i)
                dtype = trt.nptype(engine.get_binding_dtype(i))
                is_input = engine.binding_is_input(i)
                shape = tuple(engine.get_binding_shape(i))
                profile_shape = tuple(engine.get_profile_shape(0, i)[1]) if is_input else None

            if is_input:
                self.input_names.append(name)
                self.input = self.input_names[0]  # "images" in YOLO engines
                if -1 in shape:
                    self.dynamic = True
                    if self.is_trt10:
                        self.context.set_input_shape(name, profile_shape)
                    else:
                        self.context.set_binding_shape(i, profile_shape)
                if dtype == np.float16:
                    self.fp16 = True
            else:
                self.output_names.append(name)

            shape = (
                tuple(self.context.get_tensor_shape(name))
                if self.is_trt10
                else tuple(self.context.get_binding_shape(i))
            )
            im = torch.empty(
                () if is_input and self.dynamic else shape,
                dtype=torch.from_numpy(np.empty(0, dtype=dtype)).dtype,
                device=self.device,
            )
            self.bindings[name] = Binding(name, dtype, shape, im)
        self.output_names.sort()

        # Replay the engine from one captured CUDA graph instead of relaunching every kernel, worth ~50 us per call.
        # A dynamic engine would recapture on every shape change, and DLA or an embedded NMS does host work mid-stream
        # that cannot be captured, so both keep `execute_v2`.
        host = dla is not None or metadata.get("args", {}).get("nms", False)
        self.graph = None
        if TORCH_2_1 and self.is_trt10 and not self.dynamic and not host and len(self.input_names) == 1:
            for name, binding in self.bindings.items():
                self.context.set_tensor_address(name, binding.data.data_ptr())
            stream, graph = torch.cuda.Stream(self.device), torch.cuda.CUDAGraph()
            # Non-blocking auxiliary streams in place of TensorRT's blocking ones, which other threads' default-stream
            # work would join, and a thread-local capture, so CUDA work in other threads neither fails nor breaks it
            aux = (torch.cuda.Stream(self.device) for _ in range(engine.num_aux_streams))
            self.context.set_aux_streams([s.cuda_stream for s in aux])
            with torch.cuda.stream(stream):  # selects the engine's device as well, which the capture records on
                ok = self.context.execute_async_v3(stream.cuda_stream)  # TensorRT allocates on its first run
                stream.synchronize()
                with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
                    ok &= self.context.execute_async_v3(stream.cuda_stream)
            self.graph = graph if ok else None  # a refused enqueue records nothing and would replay stale outputs

        self.model = engine

    def forward(self, *ims: torch.Tensor) -> list[torch.Tensor]:
        """Run NVIDIA TensorRT inference with dynamic shape handling.

        Args:
            *ims (torch.Tensor): Input tensor(s) in BCHW format on the CUDA device.

        Returns:
            (list[torch.Tensor]): Model predictions as a list of tensors on the CUDA device.
        """
        if self.dynamic and any(im.shape != self.bindings[n].shape for n, im in zip(self.input_names, ims)):
            for n, im in zip(self.input_names, ims):
                if im.shape != self.bindings[n].shape:
                    ok = (
                        self.context.set_input_shape(n, im.shape)
                        if self.is_trt10
                        else self.context.set_binding_shape(self.model.get_binding_index(n), im.shape)
                    )
                    if not ok:  # the profile refused the shape, so the bindings below would describe the wrong state
                        raise ValueError(f"input size {tuple(im.shape)} is outside the TensorRT optimization profile")
                    self.bindings[n] = self.bindings[n]._replace(shape=im.shape)
            for name in self.output_names:
                shape = (
                    self.context.get_tensor_shape(name)
                    if self.is_trt10
                    else self.context.get_binding_shape(self.model.get_binding_index(name))
                )
                self.bindings[name].data.resize_(tuple(shape))

        for n, im in zip(self.input_names, ims):
            s = self.bindings[n].shape
            assert im.shape == s, f"input size {im.shape} {'>' if self.dynamic else 'not equal to'} max model size {s}"

        if self.graph is None:
            for n, im in zip(self.input_names, ims):
                self.bindings[n] = self.bindings[n]._replace(
                    data=im.to(device=self.device, dtype=self.bindings[n].data.dtype).contiguous()
                )
            if not self.context.execute_v2([binding.data.data_ptr() for binding in self.bindings.values()]):
                raise RuntimeError("TensorRT inference execution failed")
        else:
            self.bindings[self.input].data.copy_(ims[0])  # the capture reads this address, so the input must land in it
            self.graph.replay()
        return [self.bindings[x].data for x in self.output_names]
