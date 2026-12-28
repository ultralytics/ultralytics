# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Ultralytics YOLO inference backends.

This package provides modular inference backends for various deep learning frameworks and hardware accelerators.
Each backend implements the `BaseBackend` interface and can be used independently or through the unified
`AutoBackend` dispatcher for automatic format detection and inference routing.
"""

from .ascend import AscendBackend
from .axelera import AxeleraBackend
from .axera import AxeraBackend
from .base import BaseBackend
from .coreai import CoreAIBackend
from .coreml import CoreMLBackend
from .deepx import DeepXBackend
from .executorch import ExecuTorchBackend
from .hailo import HailoBackend
from .litert import LiteRTBackend
from .mnn import MNNBackend
from .ncnn import NCNNBackend
from .onnx import ONNXBackend, ONNXIMXBackend, STEdgeAIBackend
from .openvino import OpenVINOBackend
from .paddle import PaddleBackend
from .postmo import PostMoBackend
from .pytorch import PyTorchBackend, TorchScriptBackend
from .qnn import QNNBackend
from .rknn import RKNNBackend
from .tensorflow import TensorFlowBackend
from .tensorrt import TensorRTBackend
from .triton import TritonBackend

__all__ = [
    "AscendBackend",
    "AxeleraBackend",
    "AxeraBackend",
    "BaseBackend",
    "CoreAIBackend",
    "CoreMLBackend",
    "DeepXBackend",
    "ExecuTorchBackend",
    "HailoBackend",
    "LiteRTBackend",
    "MNNBackend",
    "NCNNBackend",
    "ONNXBackend",
    "ONNXIMXBackend",
    "OpenVINOBackend",
    "PaddleBackend",
    "PostMoBackend",
    "PyTorchBackend",
    "QNNBackend",
    "RKNNBackend",
    "STEdgeAIBackend",
    "TensorFlowBackend",
    "TensorRTBackend",
    "TorchScriptBackend",
    "TritonBackend",
]
