# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from itertools import islice
from pathlib import Path

import torch

from ultralytics.utils import LOGGER
from ultralytics.utils.checks import check_coreai_requirements, check_requirements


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
        check_requirements("coreai-opt>=0.5.0")
        from coreai_opt.quantization import ModuleQuantizerConfig, QuantizationSpec, Quantizer, QuantizerConfig

        if quantize == 8:
            from ultralytics.nn.tasks import BaseModel

            # SiLU outputs are one-sided, so a symmetric range spends half of the 256 levels on values that never occur
            act = QuantizationSpec(dtype=torch.int8, qscheme="asymmetric")
            config = QuantizerConfig(
                global_config=ModuleQuantizerConfig(op_input_spec={"*": act}, op_output_spec={"*": act})
            )
            if isinstance(model, BaseModel):
                # One INT8 scale over boxes and scores rounds every score to 0. Keep decode FP16 and convs INT8.
                config = config.set_module_name(f"model.{len(model.model) - 1}", None)
        else:
            # INT8 ConvTranspose2d weights fail the Neural Engine compile, so they stay FP16
            config = QuantizerConfig.presets.w8().set_module_type(torch.nn.ConvTranspose2d, None)
        quantizer = Quantizer(model, config)
        prepared = quantizer.prepare((im,))
        if quantize == 8:
            with torch.no_grad(), quantizer.calibration_mode():
                # The ranges are moving averages that start at the first batch: a few updates leave them too narrow
                # (4 images cost YOLO26n-pose 5 mAP), and past 64 a larger dataset only adds export time. A smaller
                # dataset is read again from the start
                for batch in islice((b for _ in range(64) for b in calibration_dataset), 64):
                    prepared(batch["img"].to(im.dtype) / 255)
        model = quantizer.finalize()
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
