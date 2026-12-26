# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import operator
from itertools import islice
from pathlib import Path

import torch

from ultralytics.utils import LOGGER
from ultralytics.utils.checks import check_coreai_requirements


def _remainder_scalar(x: torch.Tensor, s: float) -> torch.Tensor:
    """Decompose aten.remainder.Scalar, which Core AI has no lowering for.

    Floor division, not torch.fmod: fmod takes the sign of the dividend where remainder takes the sign of the divisor,
    so fmod is only equivalent for non-negative inputs.
    """
    if x.dtype in {torch.int64, torch.int32, torch.int16, torch.int8}:
        return x - s * torch.div(x, s, rounding_mode="floor")
    return x - s * torch.floor(x / s)


def _upsample_bilinear2d(
    x: torch.Tensor, output_size: list[int] | None, align_corners: bool, scale_factors: list[float] | None
) -> torch.Tensor:
    """Decompose align_corners=True bilinear resizing into two matmuls.

    The Neural Engine compiler fails or crashes on the native op next to INT8 weights, and runs it slower in FP16.
    """
    if not align_corners:
        return NotImplemented

    def weights(n: int, m: int) -> torch.Tensor:  # (m, n) linear interpolation matrix from n to m samples
        src = torch.arange(m, dtype=torch.float32, device=x.device) * ((n - 1) / max(m - 1, 1))
        i = torch.arange(n, dtype=torch.float32, device=x.device)
        return (1 - (src[:, None] - i).abs()).clamp(min=0).to(x.dtype)

    h, w = x.shape[-2:]
    oh, ow = output_size or (int(h * scale_factors[0]), int(w * scale_factors[1]))
    return weights(h, oh) @ x @ weights(w, ow).T


def _quantize(model: torch.nn.Module, im: torch.Tensor, dataset=None) -> torch.fx.GraphModule:
    """Rewrite a model with INT8 weights and activations in Core AI's compressed ops.

    Args:
        model (torch.nn.Module): FP32 model to quantize.
        im (torch.Tensor): FP32 example input.
        dataset (DataLoader | None): Calibration images for INT8 activations, None to quantize only the weights.

    Returns:
        (torch.fx.GraphModule): Graph with one INT8 scale per weight output channel and per activation.
    """
    import coreai_torch._compression.custom_layers  # noqa: F401 (registers torch.ops.coreai)

    from ultralytics.nn.tasks import BaseModel

    # One INT8 scale over boxes and scores rounds every score to 0, so the head's own decode ops stay float
    head = f"model.{len(model.model) - 1}" if isinstance(model, BaseModel) else None
    with torch.no_grad():
        model = torch.export.export(model, (im,)).module()
    graph, ops, aten = model.graph, torch.ops.coreai, torch.ops.aten
    tiny = torch.finfo(torch.float16).tiny  # smallest scale, as scales are cast to FP16

    def buffers(name, **values):
        """Register tensors on the model and return the nodes that read them."""
        for k, v in values.items():
            model.register_buffer(f"{name}_{k}", v)
        return [graph.get_attr(f"{name}_{k}") for k in values]

    def decodes(node):
        """Return True for the output and for ops that the head runs itself, not in a submodule."""
        stack = [*(node.meta.get("nn_module_stack") or {"": ("",)}).values()]
        return node.op == "output" or stack[-1][0] == head

    ranges = {}  # sums of the smallest and largest value of every activation over the calibration batches
    if dataset is not None:
        for node in graph.nodes:
            users = [u for u in node.users if u.op == "call_function" and not decodes(u)]
            if (
                node.op in {"placeholder", "call_function"}
                and not decodes(node)
                and isinstance(x := node.meta.get("val"), torch.Tensor)
                and x.is_floating_point()
                and any(u.target not in {aten.silu.default, aten.silu_.default, aten.relu_.default} for u in users)
            ):
                ranges[node] = torch.zeros(2)

        class Calibrator(torch.fx.Interpreter):
            def run_node(self, node):
                """Run a node and add the range of its output."""
                y = super().run_node(node)
                if node in ranges:
                    ranges[node] += torch.stack(y.aminmax()).cpu()
                return y

        # Past 64 batches a larger dataset only adds export time. A smaller dataset is read again from the start
        with torch.no_grad():
            for batch in islice((b for _ in range(64) for b in dataset), 64):
                Calibrator(model).run(batch["img"].to(im.dtype) / 255)

    for node in [*graph.nodes]:
        if node.target in {aten.conv2d.default, aten.linear.default} and node.args[1].op == "get_attr":
            # INT8 ConvTranspose2d weights fail the Neural Engine compile, so they stay FP16
            weight = operator.attrgetter(node.args[1].target)(model).detach()
            scale = (weight.abs().flatten(1).amax(1) / 127.5).clamp(min=tiny).view(-1, *[1] * (weight.ndim - 1))
            with graph.inserting_before(node):
                data = (weight / scale).round().clamp(-128, 127).to(torch.int8)
                args = buffers(
                    f"{node.name}_weight", data=data, scale=scale, zero=torch.zeros_like(scale).to(torch.int8)
                )
                node.update_arg(1, graph.call_function(ops.constexpr_blockwise_shift_scale.default, (*args,)))
        if node in ranges:
            # SiLU outputs are one-sided, so a symmetric range spends half of the 256 levels on values that never occur
            low, high = (ranges[node] / 64).tolist()
            users = [u for u in node.users if not decodes(u)]
            low, high = min(low, 0.0), max(high, 0.0)
            scale = max((high - low) / 255, tiny)
            with graph.inserting_before(node.next):
                scale, zero = buffers(
                    f"{node.name}_range",
                    scale=torch.tensor(scale),
                    zero=torch.tensor(round(-128 - low / scale), dtype=torch.int8),
                )
                q = graph.call_function(ops.quantize.default, (node, scale, torch.int8, zero))
                y = graph.call_function(ops.dequantize.default, (q, scale, zero))
            for user in users:
                user.replace_input_with(node, y)
    graph.eliminate_dead_code()
    model.delete_all_unused_submodules()
    model.recompile()
    return model


def torch2coreai(
    model: torch.nn.Module,
    im: torch.Tensor,
    output_file: Path | str,
    quantize: int | str | None = None,
    metadata: dict | None = None,
    prefix: str = "",
    calibration_dataset: torch.utils.data.DataLoader | None = None,
) -> str:
    """Export a PyTorch model to an Apple Core AI `.aimodel` asset.

    Args:
        model (torch.nn.Module): FP32 model to export, calibrated in FP32 and cast to the requested precision.
        im (torch.Tensor): FP32 example input driving `torch.export`.
        output_file (Path | str): Destination `.aimodel` asset directory.
        quantize (int | str | None): 16 for an FP16 asset, 8 for INT8 weights and activations, 'w8a16' for INT8 weights
            with FP16 activations, None or 32 for FP32.
        metadata (dict | None): Ultralytics metadata, written into the asset's own metadata.json.
        prefix (str): Log message prefix.
        calibration_dataset (DataLoader | None): Required for `quantize=8`. Each batch supplies uint8 images under the
            `img` key to calibrate the activation ranges.

    Returns:
        (str): Path to the exported asset.
    """
    if quantize == 8 and calibration_dataset is None:
        raise ValueError("Core AI quantize=8 export requires a calibration dataset.")
    check_coreai_requirements()
    import coreai_torch
    from coreai.runtime import AIModelAssetMetadata
    from coreai_torch import TorchConverter

    LOGGER.info(f"\n{prefix} starting export with coreai-torch {coreai_torch.__version__}...")

    if quantize in {8, "w8a16"}:
        model = _quantize(model, im, calibration_dataset if quantize == 8 else None)
    if quantize in {16, 8, "w8a16"}:
        model, im = model.half(), im.half()

    with torch.no_grad():
        ep = torch.export.export(model, (im,))
    table = coreai_torch.get_decomp_table()
    table[torch.ops.aten.remainder.Scalar] = _remainder_scalar  # (index % nc) in the end2end head
    table[torch.ops.aten.upsample_bilinear2d.vec] = _upsample_bilinear2d  # Depth head feature fusion
    ep = ep.run_decompositions(table)

    converter = TorchConverter()
    n_outputs = len(ep.graph_signature.user_outputs)
    converter.add_exported_program(
        ep,
        entrypoint_name="main",
        input_names=["images"],
        output_names=[f"output{i}" for i in range(n_outputs)],
    )
    program = converter.to_coreai()  # already optimized

    asset_metadata = AIModelAssetMetadata()
    asset_metadata.author = "Ultralytics"
    asset_metadata.license = "AGPL-3.0 License (https://ultralytics.com/license)"
    asset_metadata.model_description = (metadata or {}).get("description", "")
    for k, v in (metadata or {}).items():
        asset_metadata.set_custom(k, str(v))  # matches the CoreML exporter; set_custom rejects nested dicts

    output_file = Path(output_file)
    program.save_asset(output_file, metadata=asset_metadata)
    return str(output_file)
