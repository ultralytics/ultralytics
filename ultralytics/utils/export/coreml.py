# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from ultralytics.nn.modules import Detect
from ultralytics.utils import LOGGER, PREDICT_IOU


class IOSDetectModel(nn.Module):
    """Wrap an Ultralytics YOLO model for Apple iOS CoreML export."""

    def __init__(self, model: nn.Module, im: torch.Tensor, mlprogram: bool = True):
        """Initialize the IOSDetectModel class with a YOLO model and example image.

        Args:
            model (nn.Module): The YOLO model to wrap.
            im (torch.Tensor): Example input tensor with shape (B, C, H, W).
            mlprogram (bool): Whether exporting to MLProgram format.
        """
        super().__init__()
        _, _, h, w = im.shape  # batch, channel, height, width
        self.model = model
        self.nc = len(model.names)  # number of classes
        self.mlprogram = mlprogram
        if w == h:
            self.normalize = 1.0 / w  # scalar
        else:
            self.normalize = torch.tensor(
                [1.0 / w, 1.0 / h, 1.0 / w, 1.0 / h],  # broadcast (slower, smaller)
                device=next(model.parameters()).device,
            )

    def forward(self, x: torch.Tensor):
        """Normalize predictions of object detection model with input size-dependent factors.

        Args:
            x (torch.Tensor): Input image tensor with shape (B, C, H, W).

        Returns:
            cls (torch.Tensor): Class scores, padded to a multiple of 80 classes for MLProgram.
            xywh (torch.Tensor): xywh boxes normalized to [0, 1] by image size.
        """
        xywh, cls = self.model(x)[0].transpose(0, 1).split((4, self.nc), 1)
        if self.mlprogram and self.nc % 80 != 0:  # NMS bug https://github.com/ultralytics/ultralytics/issues/22309
            pad_length = int(((self.nc + 79) // 80) * 80) - self.nc  # pad class length to multiple of 80
            cls = torch.nn.functional.pad(cls, (0, pad_length, 0, 0), "constant", 0)
        return cls, xywh * self.normalize


def pipeline_coreml(
    model: Any,
    output_shape: tuple[int, ...],
    metadata: dict,
    mlmodel: bool = False,
    iou: float = PREDICT_IOU,
    conf: float = 0.25,
    agnostic_nms: bool = False,
    weights_dir: Path | str | None = None,
    prefix: str = "",
):
    """Create CoreML pipeline with NMS for YOLO detection models.

    Args:
        model (ct.models.MLModel): CoreML detection model to combine with an NMS stage.
        output_shape (tuple[int, ...]): Output shape tuple from the exporter.
        metadata (dict): Model metadata.
        mlmodel (bool): Whether the model is an MLModel (vs MLProgram).
        iou (float): IoU threshold for NMS; the exporter passes its `iou` arg.
        conf (float): Confidence threshold for NMS.
        agnostic_nms (bool): Whether to use class-agnostic NMS.
        weights_dir (Path | str | None): Weights directory for MLProgram models.
        prefix (str): Prefix for log messages.

    Returns:
        (ct.models.MLModel): CoreML pipeline model with NMS.
    """
    import coremltools as ct

    LOGGER.info(f"{prefix} starting pipeline with coremltools {ct.__version__}...")

    spec = model.get_spec()
    outs = list(iter(spec.description.output))
    if mlmodel:  # mlmodel doesn't infer shapes automatically
        outs[0].type.multiArrayType.shape[:] = output_shape[2], output_shape[1] - 4
        outs[1].type.multiArrayType.shape[:] = output_shape[2], 4

    names = metadata["names"]
    nx = spec.description.input[0].type.imageType.width
    ny = spec.description.input[0].type.imageType.height
    nc = outs[0].type.multiArrayType.shape[-1]
    if len(names) != nc:  # Hack fix for MLProgram NMS bug https://github.com/ultralytics/ultralytics/issues/22309
        names = {**names, **{i: str(i) for i in range(len(names), nc)}}

    # Create NMS protobuf
    nms_spec = ct.proto.Model_pb2.Model()
    nms_spec.specificationVersion = spec.specificationVersion
    for i in range(len(outs)):
        decoder_output = spec.description.output[i].SerializeToString()
        nms_spec.description.input.add()
        nms_spec.description.input[i].ParseFromString(decoder_output)
        nms_spec.description.output.add()
        nms_spec.description.output[i].ParseFromString(decoder_output)

    output_names = ["confidence", "coordinates"]
    for i, name in enumerate(output_names):
        nms_spec.description.output[i].name = name

    for i, out in enumerate(outs):
        ma_type = nms_spec.description.output[i].type.multiArrayType
        ma_type.shapeRange.sizeRanges.add()
        ma_type.shapeRange.sizeRanges[0].lowerBound = 0
        ma_type.shapeRange.sizeRanges[0].upperBound = -1
        ma_type.shapeRange.sizeRanges.add()
        ma_type.shapeRange.sizeRanges[1].lowerBound = out.type.multiArrayType.shape[-1]
        ma_type.shapeRange.sizeRanges[1].upperBound = out.type.multiArrayType.shape[-1]
        del ma_type.shape[:]

    nms = nms_spec.nonMaximumSuppression
    nms.confidenceInputFeatureName = outs[0].name  # 1x507x80
    nms.coordinatesInputFeatureName = outs[1].name  # 1x507x4
    nms.confidenceOutputFeatureName = output_names[0]
    nms.coordinatesOutputFeatureName = output_names[1]
    nms.iouThresholdInputFeatureName = "iouThreshold"
    nms.confidenceThresholdInputFeatureName = "confidenceThreshold"
    nms.iouThreshold = iou
    nms.confidenceThreshold = conf
    nms.pickTop.perClass = not agnostic_nms
    nms.stringClassLabels.vector.extend(names.values())
    nms_model = ct.models.MLModel(nms_spec, skip_model_load=True)

    # Pipeline models together
    pipeline = ct.models.pipeline.Pipeline(
        input_features=[
            ("image", ct.models.datatypes.Array(3, ny, nx)),
            ("iouThreshold", ct.models.datatypes.Double()),
            ("confidenceThreshold", ct.models.datatypes.Double()),
        ],
        output_features=output_names,
    )
    pipeline.add_model(spec)
    pipeline.add_model(nms_model)

    # Correct datatypes
    pipeline.spec.description.input[0].ParseFromString(spec.description.input[0].SerializeToString())
    pipeline.spec.description.output[0].ParseFromString(nms_model._spec.description.output[0].SerializeToString())
    pipeline.spec.description.output[1].ParseFromString(nms_model._spec.description.output[1].SerializeToString())

    # Update metadata
    pipeline.spec.specificationVersion = spec.specificationVersion
    pipeline.spec.description.metadata.CopyFrom(spec.description.metadata)
    pipeline.spec.description.metadata.userDefined.update(
        {"IoU threshold": str(nms.iouThreshold), "Confidence threshold": str(nms.confidenceThreshold)}
    )

    # Save the model
    model = ct.models.MLModel(pipeline.spec, weights_dir=weights_dir, skip_model_load=True)
    model.input_description["image"] = "Input image"
    model.input_description["iouThreshold"] = f"(optional) IoU threshold override (default: {nms.iouThreshold})"
    model.input_description["confidenceThreshold"] = (
        f"(optional) Confidence threshold override (default: {nms.confidenceThreshold})"
    )
    model.output_description["confidence"] = 'Boxes × Class confidence (see user-defined metadata "classes")'
    model.output_description["coordinates"] = "Boxes × [x, y, width, height] (relative to image size)"
    LOGGER.info(f"{prefix} pipeline success")
    return model


def _coreml_gather(self, x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Select index (batch, k) rows of x along dim 1, keeping the indices int32 through MIL."""
    return x[torch.arange(x.shape[0])[..., None], index]


def _coreml_cast(context, node, dtype: type, dtype_name: str):
    """Convert a scalar or one-element tensor to a Python number, which coremltools 9.0 cannot do with NumPy>=2.4."""
    from coremltools.converters.mil import Builder
    from coremltools.converters.mil.frontend.torch import ops

    x = ops._get_inputs(context, node, expected=1)[0]
    if x.can_be_folded_to_const():
        y = Builder.const(val=dtype(np.asarray(x.val).item()), name=node.name)
    else:
        y = Builder.cast(x=Builder.squeeze(x=x) if x.shape else x, dtype=dtype_name, name=node.name)
    context.add(y, node.name)


def kmeans_lut(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Group the values of a weight into 256 clusters with 1D k-means.

    Args:
        weight (np.ndarray): Weight to palettize.

    Returns:
        lut (np.ndarray): The 256 cluster centers.
        indices (np.ndarray): Flat uint8 index of the center of every weight value.
    """
    # Iterations look up cluster sums in cumulative sums over the sorted values, so they never read the whole weight
    x, inverse, n = np.unique(weight, return_inverse=True, return_counts=True)
    x, lut = x.astype(np.float64), np.zeros(256)
    if len(x) <= 256:
        lut[: len(x)] = x
        index = np.arange(len(x))
    else:
        width = np.gradient(x)
        density = np.cumsum(np.cbrt(n / width) * width)  # the optimal center density is the cube root of the values'
        lut = np.interp((np.arange(256) + 0.5) / 256 * density[-1], density, x)
        count, total, squares = (np.concatenate([[0], np.cumsum(v)]) for v in (n, n * x, n * x * x))
        for _ in range(300):
            edges = np.concatenate([[0], np.searchsorted(x, (lut[1:] + lut[:-1]) / 2), [len(x)]])
            size = np.diff(count[edges])
            new = np.where(size > 0, np.diff(total[edges]) / np.maximum(size, 1), lut)
            if len(unused := np.flatnonzero(size == 0)):  # split the clusters with the largest errors
                error = np.maximum(np.diff(squares[edges]) - size * new**2, 0)
                split = np.argsort(error)[-len(unused) :]
                new[unused] = new[split] + np.sqrt(error[split] / np.maximum(size[split], 1))
                new.sort()
            if np.array_equal(new, lut):
                break
            lut = new
        index = np.searchsorted((lut[1:] + lut[:-1]) / 2, x)
    return lut.astype(weight.dtype), index[inverse.ravel()].astype(np.uint8)


def torch2coreml(
    model: nn.Module,
    inputs: list,
    im: torch.Tensor,
    classifier_names: list[str] | None,
    output_file: Path | str | None = None,
    mlmodel: bool = False,
    quantize: int | str | None = None,
    metadata: dict | None = None,
    prefix: str = "",
) -> Any:
    """Export a PyTorch model to CoreML ``.mlpackage`` or ``.mlmodel`` format.

    Args:
        model (nn.Module): The PyTorch model to export.
        inputs (list): CoreML input descriptions for the model.
        im (torch.Tensor): Example input tensor for tracing.
        classifier_names (list[str] | None): Class names for classifier config, or None if not a classifier.
        output_file (Path | str | None): Output file path, or None to skip saving.
        mlmodel (bool): Whether to export as ``.mlmodel`` (neural network) instead of ``.mlpackage`` (ML program).
        quantize (int | str | None): Precision scheme, e.g. 16 for FP16 or 8/``"w8a16"`` for 8-bit weights (linear
            quantization for neural networks, k-means palettization for ML programs).
        metadata (dict | None): Metadata to embed in the CoreML model.
        prefix (str): Prefix for log messages.

    Returns:
        (ct.models.MLModel): The converted CoreML model.
    """
    import coremltools as ct
    from coremltools.converters.mil.frontend.torch import ops

    ops._cast = _coreml_cast  # https://github.com/apple/coremltools/issues/2633
    LOGGER.info(f"\n{prefix} starting export with coremltools {ct.__version__}...")
    for m in model.modules():  # MIL types int64 gather indices as fp32 and then rejects them
        if isinstance(m, Detect):
            m._gather = types.MethodType(_coreml_gather, m)
    # skip re-trace check, like other exports
    ts = torch.jit._trace.trace(model.eval(), im, strict=False, check_trace=False)
    bits = 8 if quantize in {8, "w8a16"} else 16 if quantize == 16 else 32

    # Based on apple's documentation it is better to leave out the minimum_deployment target and let that get set
    # internally based on the model conversion and output type.
    # Setting minimum_deployment_target >= iOS16 will require setting compute_precision=ct.precision.FLOAT32.
    # iOS16 adds in better support for FP16, but none of the CoreML NMS specifications handle FP16 as input.
    convert_kwargs = {
        "inputs": inputs,
        "classifier_config": ct.ClassifierConfig(classifier_names) if classifier_names else None,
        "convert_to": "neuralnetwork" if mlmodel else "mlprogram",
        "skip_model_load": True,
    }
    if not mlmodel:
        # ML Program conversion defaults to FP16. Pin FP32 unless FP16/INT8 was requested.
        from ultralytics.engine.exporter import NMSModel
        from ultralytics.nn.modules.head import RTDETRDecoder

        if bits == 32:
            convert_kwargs["compute_precision"] = ct.precision.FLOAT32
        elif any(isinstance(m, RTDETRDecoder) for m in model.modules()):
            # RT-DETR decoder class logits and deformable-sampling indices drift in fp16; pin those op types to fp32.
            fp32_ops = {"linear", "gather", "gather_nd", "gather_along_axis"}
            convert_kwargs["compute_precision"] = ct.transform.FP16ComputePrecision(
                op_selector=lambda op: op.op_type not in fp32_ops
            )
        elif isinstance(model, NMSModel) and not model.obb:
            # NMSModel's class-offset boxes lose their geometry in fp16 and duplicates survive NMS: pin its own box math
            # (single-level torch scopes, unlike the wrapped model's ops) and torchvision NMS to fp32.
            from coremltools.converters.mil.mil.scope import ScopeSource

            nms_ops = [["div"], ["mul"], ["add"], ["cat"], ["torchvision::nms"]]
            convert_kwargs["compute_precision"] = ct.transform.FP16ComputePrecision(
                op_selector=lambda op: op.scopes[ScopeSource.TORCHSCRIPT_MODULE_TYPE] not in nms_ops
            )
    ct_model = ct.convert(ts, **convert_kwargs)
    if bits < 32:
        if mlmodel:
            ct_model = ct.models.neural_network.quantization_utils.quantize_weights(ct_model, bits, "linear")
        elif bits == 8:  # mlprogram already quantized to FP16
            import coremltools.optimize.coreml as cto

            op_config = cto.OpPalettizerConfig(mode="custom", lut_function=kmeans_lut, weight_threshold=512)
            # k-means rejects non-finite weights such as RT-DETR's inf-masked anchors, so leave those unpalettized
            consts = ct_model._mil_program.find_ops(op_type="const")
            skip = {op.name: None for op in consts if np.size(op.val.val) > 512 and not np.isfinite(op.val.val).all()}
            config = cto.OptimizationConfig(global_config=op_config, op_name_configs=skip)
            ct_model = cto.palettize_weights(ct_model, config=config)

    m = dict(metadata or {})  # copy to avoid mutating original
    ct_model.short_description = m.pop("description", "")
    ct_model.author = m.pop("author", "")
    ct_model.license = m.pop("license", "")
    ct_model.version = m.pop("version", "")
    ct_model.user_defined_metadata.update({k: str(v) for k, v in m.items()})

    if output_file is not None:
        ct_model.save(str(output_file))  # save *.mlpackage or *.mlmodel
    return ct_model
