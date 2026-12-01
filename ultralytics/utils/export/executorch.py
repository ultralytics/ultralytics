# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import shutil
from copy import deepcopy
from functools import partial
from importlib.util import find_spec
from pathlib import Path
from types import MethodType
from typing import TYPE_CHECKING

import torch

from ultralytics.nn.modules import C3k2, Detect, Pose, Pose26
from ultralytics.utils import LOGGER, YAML
from ultralytics.utils.checks import check_executorch_requirements, check_version

if TYPE_CHECKING:
    from executorch.export import ExportRecipe


class _ExecutorchFp16Wrapper(torch.nn.Module):
    """Run an FP16 model with FP32 input and output for ExecuTorch export.

    XNNPACK lowers FP16 weights and activations to its FP16 kernels, while the Ultralytics runtime always feeds FP32
    images and expects FP32 detections, so the casts live in the exported graph.
    """

    def __init__(self, model: torch.nn.Module, *, channels_last: bool = False):
        super().__init__()
        self.model = model
        self.channels_last = channels_last

    def forward(self, x: torch.Tensor):
        x = x.half()
        if self.channels_last:
            x = x.to(memory_format=torch.channels_last)
        return torch.utils._pytree.tree_map_only(torch.Tensor, torch.Tensor.float, self.model(x))


def executorch_wrapper(model: torch.nn.Module) -> torch.nn.Module:
    """Apply ExecuTorch-specific model patches required for export/runtime compatibility."""
    for m in model.modules():
        if not isinstance(m, Pose):
            continue
        m.kpts_decode = MethodType(partial(_executorch_kpts_decode, is_pose26=type(m) is Pose26), m)
    return model


def _c3k2_forward(self: C3k2, x: torch.Tensor) -> torch.Tensor:
    """Reuse the unsplit projection as the first concatenation input."""
    projection = self.cv1(x)
    branch = projection.narrow(1, self.c, self.c)
    parts = [projection]
    for block in self.m:
        branch = block(branch)
        parts.append(branch)
    return self.cv2(torch.cat(parts, 1))


def _reuse_c3k2_projection(model: torch.nn.Module) -> torch.nn.Module:
    """Reuse each C3k2 projection on the recipe's export copy."""
    for block in model.modules():
        if type(block) is C3k2:
            block.forward = MethodType(_c3k2_forward, block)
    return model


def _prepare_fp16(model: torch.nn.Module) -> torch.nn.Module:
    """Convert the export copy to FP16 while preserving the FP32 model interface."""
    return _ExecutorchFp16Wrapper(model.half(), channels_last=True)


def get_executorch_recipe(*, fp16: bool = False) -> ExportRecipe | None:
    """Build the FP32 or FP16 XNNPACK recipe when ExecuTorch supports source transforms."""
    if find_spec("executorch.export") is None:
        return None
    import executorch.export as et_export

    if not hasattr(getattr(et_export, "ExportRecipe", None), "source_transform_passes"):
        return None
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
    from executorch.backends.xnnpack.utils.configs import (
        get_transform_passes,
        get_xnnpack_edge_compile_config,
        get_xnnpack_executorch_backend_config,
    )

    def edge_transform_passes(_method, _program):
        if find_spec("executorch.backends.transforms.replace_split_with_slice") is None:
            return get_transform_passes()
        from executorch.backends.transforms.replace_split_with_slice import ReplaceSplitWithSlicePass

        return get_transform_passes([ReplaceSplitWithSlicePass()])

    return et_export.ExportRecipe(
        name="ultralytics_xnnpack_fp16" if fp16 else "ultralytics_xnnpack_fp32",
        strict=fp16,  # Keep FP32's non-strict capture and the FP16 recipe's strict capture.
        source_transform_passes=[_reuse_c3k2_projection, _prepare_fp16] if fp16 else [_reuse_c3k2_projection],
        lowering_recipe=et_export.LoweringRecipe(
            partitioners=[XnnpackPartitioner()],
            edge_transform_passes=[edge_transform_passes],
            edge_compile_config=get_xnnpack_edge_compile_config(),
        ),
        executorch_backend_config=get_xnnpack_executorch_backend_config(),
    )


def _executorch_kpts_decode(self, kpts: torch.Tensor, is_pose26: bool = False) -> torch.Tensor:
    """Decode pose keypoints for ExecuTorch export with XNNPACK-safe broadcasting."""
    ndim = self.kpt_shape[1]
    bs = kpts.shape[0]
    y = kpts.view(bs, *self.kpt_shape, -1)

    # XNNPACK requires explicit dim matching for broadcasting, expand 2D tensors to 4D.
    anchors = self.anchors[None, None]
    strides = self.strides[None, None]
    a = ((y[:, :, :2] + anchors) if is_pose26 else (y[:, :, :2] * 2.0 + (anchors - 0.5))) * strides
    if ndim == 3:
        a = torch.cat((a, y[:, :, 2:3].sigmoid()), 2)
    return a.view(bs, self.nk, -1)


def _lower_xnnpack(model: torch.nn.Module, im: torch.Tensor, fp16: bool) -> bytes:
    """Lower a floating-point model with the export recipe supported by the installed ExecuTorch version."""
    recipe = get_executorch_recipe(fp16=fp16)
    if recipe is not None:
        from executorch.export import export

        return export(model, [(im,)], export_recipe=recipe).get_pte_buffer()
    if fp16:
        model = _ExecutorchFp16Wrapper(deepcopy(model).half())
    return _lower_xnnpack_default(model, im)


def _lower_xnnpack_default(model: torch.nn.Module, im: torch.Tensor) -> bytes:
    """Use XNNPACK defaults for calibrated graphs and exports without recipe source hooks."""
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
    from executorch.exir import to_edge_transform_and_lower

    program = torch.export.export(model, (im,))
    try:
        from executorch.backends.xnnpack.utils.configs import (
            get_transform_passes,
            get_xnnpack_edge_compile_config,
            get_xnnpack_executorch_backend_config,
        )
    except ImportError:  # Older releases predate XNNPACK's lowering configs.
        return to_edge_transform_and_lower(program, partitioner=[XnnpackPartitioner()]).to_executorch().buffer
    return (
        to_edge_transform_and_lower(
            program,
            partitioner=[XnnpackPartitioner()],
            compile_config=get_xnnpack_edge_compile_config(),
            transform_passes=get_transform_passes(),
        )
        .to_executorch(config=get_xnnpack_executorch_backend_config())
        .buffer
    )


def torch2executorch(
    model: torch.nn.Module,
    im: torch.Tensor,
    output_dir: Path | str,
    metadata: dict | None = None,
    prefix: str = "",
    calibration_dataset: torch.utils.data.DataLoader | None = None,
    *,
    fp16: bool = False,
) -> str:
    """Export a PyTorch model to ExecuTorch with FP32, FP16, or calibrated static INT8 compute.

    Args:
        model (torch.nn.Module): The PyTorch model to export, on CPU.
        im (torch.Tensor): Example input tensor for tracing/export, on CPU.
        output_dir (Path | str): Directory to save the exported ExecuTorch model.
        metadata (dict | None, optional): Optional metadata to save as YAML.
        prefix (str, optional): Prefix for log messages.
        calibration_dataset (DataLoader | None, optional): Calibration dataloader for static INT8 (int8 weights + int8
            activations, FP32 head on Detect models), as returned by ``get_int8_calibration_dataloader``.
            Requires executorch>=1.6.0.
        fp16 (bool): Export FP16 compute with FP32 image input and predictions.

    Returns:
        (str): Path to the exported ExecuTorch model directory.
    """
    check_executorch_requirements()
    from executorch import version as executorch_version

    LOGGER.info(f"\n{prefix} starting export with ExecuTorch {executorch_version.__version__}...")

    if fp16 and calibration_dataset is not None:
        raise ValueError("FP16 export cannot use INT8 calibration")
    if calibration_dataset is not None:
        # Earlier releases quantize the head concat despite the exclusion below, which zeroes the scores
        assert check_version(executorch_version.__version__, "1.6.0"), "INT8 export requires executorch>=1.6.0"
        from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
            XNNPACKQuantizer,
            get_symmetric_quantization_config,
        )
        from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

        quantizer = XNNPACKQuantizer().set_global(get_symmetric_quantization_config(is_per_channel=True))
        for m in model.modules():
            if isinstance(m, Detect):  # keep the head float: one int8 scale over boxes and scores zeroes the scores
                quantizer.set_module_type(type(m), None)
        model = prepare_pt2e(torch.export.export(model, (im,)).module(), quantizer)
        for batch in calibration_dataset:
            model(batch["img"].float() / 255)
        model = convert_pt2e(model)

        pte = _lower_xnnpack_default(model, im)
    else:
        pte = _lower_xnnpack(model, im, fp16)
    output_dir = Path(output_dir).resolve()  # rmtree refuses a symlinked directory
    shutil.rmtree(output_dir, ignore_errors=True)  # a re-export would keep an older export's <stem>.pte
    output_dir.mkdir(parents=True)
    (output_dir / "model.pte").write_bytes(pte)

    if metadata is not None:
        YAML.save(output_dir / "metadata.yaml", metadata)

    return str(output_dir)
