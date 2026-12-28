# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import json
from pathlib import Path

import torch

from ultralytics.utils import LOGGER, TORCH_VERSION
from ultralytics.utils.torch_utils import TORCH_2_9


def torch2torchscript(
    model: torch.nn.Module,
    im: torch.Tensor,
    output_file: Path | str,
    metadata: dict | None = None,
    prefix: str = "",
) -> str:
    """Export a PyTorch model to TorchScript format.

    Args:
        model (torch.nn.Module): The PyTorch model to export (may be NMS-wrapped).
        im (torch.Tensor): Example input tensor for tracing.
        output_file (Path | str): Path to save the exported TorchScript model.
        metadata (dict | None): Optional metadata to embed in the TorchScript archive.
        prefix (str): Prefix for log messages.

    Returns:
        (str): Path to the exported ``.torchscript`` file.
    """
    LOGGER.info(f"\n{prefix} starting export with torch {TORCH_VERSION}...")

    output_file = str(output_file)
    # torch>=2.16 removes the public torch.jit.trace alias (pytorch/pytorch#203621); every torch defines it here
    ts = torch.jit._trace.trace(model, im, strict=False, check_trace=False)
    extra_files = {"config.txt": json.dumps(metadata or {})}  # torch._C.ExtraFilesMap()
    # Write through Python, torch cannot open non-ASCII paths on Windows
    Path(output_file).write_bytes(ts.save_to_buffer(_extra_files=extra_files))
    return output_file


def torch2exported_program(
    model: torch.nn.Module,
    im: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...],
    output_file: Path | str | None = None,
    dynamic: bool | list | tuple = False,
    metadata: dict | None = None,
) -> torch.export.ExportedProgram:
    """Trace a PyTorch model with torch.export on torch>=2.9 and optionally save it as a ``.pt2`` file.

    Args:
        model (torch.nn.Module): The PyTorch model to export.
        im (torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...]): Example input tensor(s) for tracing.
        output_file (Path | str | None): Path to save the exported program.
        dynamic (bool | list | tuple): Whether to use dynamic input shapes, or per-input shape specs (``-1`` dynamic).
        metadata (dict | None): Optional metadata to embed in the saved archive.

    Returns:
        (torch.export.ExportedProgram): The traced program.
    """
    assert TORCH_2_9, f"ExportedProgram export requires torch>=2.9.0 but torch=={TORCH_VERSION} is installed"
    Dim = torch.export.Dim
    inputs = list(im) if isinstance(im, (list, tuple)) else [im]
    stride = int(torch.as_tensor(getattr(model, "stride", 1)).max()) if dynamic is True else 1
    specs = []
    for j, t in enumerate(inputs):
        if isinstance(dynamic, (list, tuple)):
            dims = {i: Dim.AUTO for i, v in enumerate(dynamic[j]) if v == -1}
        elif dynamic:
            dims = {
                i: stride * Dim(f"d{j}_{i}", min=1)
                if t.ndim == 4 and i >= 2 and stride > 1 and t.shape[i] % stride == 0
                else Dim.AUTO
                for i in ((0, 2, 3) if t.ndim == 4 else (0,))
            }
        else:
            dims = {}
        # Double dynamic dims that are, or shrink to, size 1 in the backbone so torch.export avoids 0/1 specialization
        side = max(stride, 32) if dynamic is True and t.ndim == 4 else 1
        reps = [2 if i in dims and s <= (side if i >= 2 else 1) else 1 for i, s in enumerate(t.shape)]
        if any(r > 1 for r in reps):
            inputs[j] = t.repeat(*reps)
        specs.append(dims or None)
    ep = torch.export.export(model, tuple(inputs), dynamic_shapes=tuple(specs) if any(specs) else None)
    if output_file is not None:
        ep.constants.update({k: v.contiguous() for k, v in ep.constants.items()})  # transposed anchors make save() warn
        # AOTInductor reads only the shape of the example input. One element saves 5 MB at 640 px (10 MB if dynamic)
        ep.example_inputs = (tuple(t.new_zeros(()).expand(t.shape) for t in inputs), {})
        with open(output_file, "wb") as f:  # torch cannot open non-ASCII paths on Windows
            torch.export.save(ep, f, extra_files={"config.txt": json.dumps(metadata or {})})
    return ep
