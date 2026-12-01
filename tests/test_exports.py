# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

import ast
import io
import shutil
import sys
import threading
import time
from contextlib import redirect_stderr, redirect_stdout
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tests import SOURCE
from tests.conftest import isolated_model_path
from ultralytics import YOLO
from ultralytics.cfg import TASK2DATA, TASK2MODEL, TASKS, _handle_deprecation, get_cfg
from ultralytics.engine.exporter import EXPORT_ENVS, Exporter, export_formats, validate_args
from ultralytics.utils import (
    ARM64,
    IS_RASPBERRYPI,
    LINUX,
    MACOS,
    MACOS_VERSION,
    WEIGHTS_DIR,
    WINDOWS,
    checks,
)
from ultralytics.utils.export.engine import modelopt_quantize_onnx, torch2onnx
from ultralytics.utils.torch_utils import (
    TORCH_1_10,
    TORCH_1_11,
    TORCH_1_13,
    TORCH_2_0,
    TORCH_2_1,
    TORCH_2_9,
)


def skip_rpi_semantic(task):
    """Skip semantic segmentation export tests on Raspberry Pi due to memory constraints."""
    if IS_RASPBERRYPI and task == "semantic":
        pytest.skip("Semantic segmentation export tests are skipped on Raspberry Pi due to memory constraints.")


@pytest.mark.parametrize("nms", [None, False])
def test_export_torchscript(nms, isolated_model):
    """Test YOLO model export to TorchScript format for compatibility and correctness."""
    file = YOLO(isolated_model).export(format="torchscript", imgsz=32, nms=nms)
    model = YOLO(file)
    model(SOURCE, imgsz=32)  # exported model inference
    model(SOURCE, imgsz=64)  # predictor reuse must keep the fixed export imgsz
    assert model.predictor.imgsz == [32, 32]


@pytest.mark.parametrize(("model_name", "nc"), [("yolo26n.yaml", 80), ("yolo26n-cls.yaml", 1000)])
def test_export_torchscript_missing_names(model_name, nc, tmp_path):
    """Test TorchScript export reconstructs missing class names from the model head's class count."""
    model = YOLO(model_name)
    model.model.names = None  # legacy and foreign checkpoints reach the exporter without names
    model.model.pt_path = str(tmp_path / Path(model_name).with_suffix(".pt").name)

    names = YOLO(model.export(format="torchscript", imgsz=32)).names

    assert len(names) == nc  # a 999-name fallback would leave names[999] missing on a 1000-class head
    assert names[nc - 1] == f"class{nc - 1}"


@pytest.mark.parametrize("nms", [None, False])
def test_export_onnx(nms, isolated_model):
    """Test YOLO model export to ONNX format with dynamic axes."""
    file = YOLO(isolated_model).export(format="onnx", dynamic=True, imgsz=32, nms=nms)
    YOLO(file)(SOURCE, imgsz=32)  # exported model inference


@pytest.mark.skipif(not TORCH_1_13, reason="ONNX export with NMS requires torch>=1.13")
def test_export_onnx_nms_conf(isolated_model):
    """Bake explicit zero confidence into the NMS graph instead of the 0.25 default."""
    import onnx
    from onnx import numpy_helper

    path = YOLO(isolated_model).export(format="onnx", imgsz=32, nms=True, conf=0.0)
    model = onnx.load(path)
    initializers = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    thresholds = {
        initializers[n.input[1]].item()
        for n in model.graph.node
        if n.op_type == "Greater" and n.input[1] in initializers
    }
    assert 0.0 in thresholds


@pytest.mark.slow
@pytest.mark.parametrize("precision", [{"int8": True}, {"quantize": 8}])
def test_export_onnx_int8(isolated_model, precision):
    """Test INT8 ONNX export via both the legacy int8 alias and the unified quantize arg."""
    file = YOLO(isolated_model).export(format="onnx", data=Path("coco8.yaml"), fraction=0.25, imgsz=32, **precision)
    assert Path(file).name.endswith("_int8.onnx")
    YOLO(file)(SOURCE, imgsz=32)  # exported model inference
    Path(file).unlink()  # cleanup


def test_quantize_canonicalization():
    """Quantize accepts 8/16/32 (int or str) and w-notation, canonicalizing to the int form (unset stays None)."""
    for value, expected in [
        (8, 8),
        (16, 16),
        (32, 32),
        ("8", 8),
        ("int8", 8),
        ("INT8", 8),
        ("w8a8", 8),
        ("W8A8", 8),
        ("fp16", 16),
        ("Fp16", 16),
        ("w16a16", 16),
        ("fp32", 32),
        ("fP32", 32),
        ("w8a16", "w8a16"),
        ("W8a16", "w8a16"),
        ("w8a32", "w8a32"),
        ("W8A32", "w8a32"),
    ]:
        assert get_cfg(overrides={"quantize": value}).quantize == expected
    assert get_cfg().quantize is None  # unset default is FP32
    with pytest.raises(ValueError, match="quantize"):
        get_cfg(overrides={"quantize": "x4"})
    with pytest.raises(ValueError, match="quantize"):
        get_cfg(overrides={"quantize": "a8w8"})


def test_quantize_deprecation():
    """Legacy half/int8 forward to the unified quantize arg in all modes; int8 wins on conflict."""
    assert _handle_deprecation({"int8": True})["quantize"] == 8
    assert _handle_deprecation({"half": True})["quantize"] == 16
    assert _handle_deprecation({"half": True, "int8": True})["quantize"] == 8  # int8 wins
    assert "half" not in _handle_deprecation({"half": True})  # legacy flag is removed after forwarding
    assert _handle_deprecation({"half": True, "quantize": None})["quantize"] is None  # explicit quantize wins
    assert _handle_deprecation({"half": True, "quantize": 8})["quantize"] == 8  # explicit quantize still wins


def test_qnn_quantize_requires_w8a16():
    """QNN exports are W8A16; explicit INT8 activation quantization is not supported."""
    valid_args = ["batch", "data", "dynamic", "fraction", "nms"]
    validate_args("qnn", SimpleNamespace(quantize="w8a16"), valid_args)
    with pytest.raises(AssertionError, match=r"quantize=8 \(INT8\) is not supported"):
        validate_args("qnn", SimpleNamespace(quantize=8), valid_args)


def test_modelopt_quantize_onnx_requires_int8_dataset():
    """Check INT8 ModelOpt quantization fails early without calibration data."""
    with pytest.raises(ValueError, match="requires a calibration dataset"):
        modelopt_quantize_onnx("model.onnx", quantize=8)


def test_int8_calibration_validates_split():
    """Check INT8 calibration rejects dataset splits that do not exist."""
    exporter = object.__new__(Exporter)
    exporter.model = SimpleNamespace(task="obb")
    exporter.args = get_cfg(overrides={"data": "coco8.yaml", "split": "trainval"})
    exporter.imgsz = [32]
    with pytest.raises(FileNotFoundError, match="trainval"):
        exporter.get_int8_calibration_dataloader()


@pytest.mark.parametrize("task", ["classify", "detect"])
@pytest.mark.parametrize(("fraction", "expected"), [(2, 2), ([1, 3, 0], 3)])
def test_int8_calibration_fraction(task, fraction, expected, tmp_path):
    """Check scalar and list fractions select the requested calibration split size for classification and detection."""
    data = "coco8.yaml"
    if task == "classify":
        for split, count in (("train", 2), ("val", 4)):
            (split_dir := tmp_path / split / "0").mkdir(parents=True)
            for i in range(count):
                shutil.copy(SOURCE, split_dir / f"{i}.jpg")
        data = str(tmp_path)
    exporter = object.__new__(Exporter)
    exporter.model = SimpleNamespace(task=task)
    exporter.args = get_cfg(overrides={"data": data, "split": "val", "fraction": fraction, "batch": 1})
    exporter.imgsz = [32]
    assert len(exporter.get_int8_calibration_dataloader().dataset) == expected


def test_torch2onnx_serializes_concurrent_exports(monkeypatch, tmp_path):
    """Ensure ONNX exports do not overlap across worker threads."""
    active = 0
    max_active = 0
    errors = []
    state_lock = threading.Lock()

    def fake_export(*args, **kwargs):
        nonlocal active, max_active
        with state_lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.05)
        with state_lock:
            active -= 1

    monkeypatch.setattr(torch.onnx, "export", fake_export)

    def export_model(index: int):
        try:
            torch2onnx(torch.nn.Identity(), torch.zeros(1, 3, 8, 8), str(tmp_path / f"export-{index}.onnx"))
        except Exception as error:  # pragma: no cover - assertion handled below
            errors.append(error)

    threads = [threading.Thread(target=export_model, args=(i,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not errors, f"Concurrent export errors: {errors}"
    assert max_active == 1, f"Expected max 1 concurrent export, got {max_active}"


@pytest.mark.skipif(not TORCH_2_1, reason="OpenVINO requires torch>=2.1")
@pytest.mark.parametrize("nms", [None, False])
def test_export_openvino(nms, isolated_model):
    """Test YOLO export to OpenVINO format for model inference compatibility."""
    file = YOLO(isolated_model).export(format="openvino", imgsz=32, nms=nms)
    YOLO(file)(SOURCE, imgsz=32)  # exported model inference


@pytest.mark.slow
@pytest.mark.skipif(not TORCH_2_1, reason="OpenVINO requires torch>=2.1")
@pytest.mark.parametrize(
    "task, dynamic, quantize, batch, nms",
    [  # generate all combinations except for exclusion cases
        (task, dynamic, quantize, batch, nms)
        for task, dynamic, quantize, batch, nms in product(TASKS, [True, False], [8, 16], [1, 2], [False])
    ],
)
# Keep one-to-many INT8 cases disabled until OpenVINO runner OOM is resolved.
def test_export_openvino_matrix(task, dynamic, quantize, batch, nms):
    """Test YOLO model export to OpenVINO under various configuration matrix conditions."""
    skip_rpi_semantic(task)
    file = YOLO(TASK2MODEL[task]).export(
        format="openvino",
        imgsz=32,
        dynamic=dynamic,
        quantize=quantize,
        batch=batch,
        data=TASK2DATA[task],  # use the smallest task datasets for fast INT8 calibration
        nms=nms,
    )
    YOLO(file)([SOURCE] * batch, imgsz=64 if dynamic else 32, batch=batch)  # exported model inference
    shutil.rmtree(file, ignore_errors=True)  # retry in case of potential lingering multi-threaded file usage errors


@pytest.mark.slow
@pytest.mark.parametrize(
    "task, dynamic, batch, simplify, nms",
    [  # generate all combinations except for exclusion cases
        (task, dynamic, batch, simplify, nms)
        for task, dynamic, batch, simplify, nms in product(
            TASKS, [True, False], [1, 2], [True, False], [None, True, False]
        )
        if not (nms is True and (task == "classify" or not TORCH_1_13))
    ],
)
def test_export_onnx_matrix(task, dynamic, batch, simplify, nms):
    """Test YOLO export to ONNX format with various configurations and parameters."""
    skip_rpi_semantic(task)
    file = YOLO(TASK2MODEL[task]).export(
        format="onnx",
        imgsz=32,
        dynamic=dynamic,
        batch=batch,
        simplify=simplify,
        nms=nms,
    )
    r = YOLO(file)([SOURCE] * batch, imgsz=64 if dynamic else 32)  # exported model inference
    if task == "semantic":
        assert r[0].semantic_mask is not None
        assert r[0].semantic_mask.data.dtype in {torch.uint8, torch.int32}
    Path(file).unlink()  # cleanup


def test_export_onnx_semantic_dnn():
    """Test semantic ONNX class-map output with OpenCV DNN."""
    skip_rpi_semantic("semantic")
    file = YOLO(TASK2MODEL["semantic"]).export(format="onnx", imgsz=32)
    r = YOLO(file).predict(SOURCE, imgsz=32, dnn=True)
    assert r[0].semantic_mask is not None
    Path(file).unlink()


@pytest.mark.slow
@pytest.mark.parametrize(
    "task, dynamic, batch, nms",
    [  # generate all combinations except for exclusion cases
        (task, dynamic, batch, nms)
        for task, dynamic, batch, nms in product(TASKS, [False, True], [1, 2], [None, True, False])
        if not (task == "classify" and nms is True)
    ],
)
def test_export_torchscript_matrix(task, dynamic, batch, nms, tmp_path):
    """Test YOLO model export to TorchScript format under varied configurations."""
    skip_rpi_semantic(task)
    file = YOLO(isolated_model_path(tmp_path, WEIGHTS_DIR / TASK2MODEL[task])).export(
        format="torchscript", imgsz=32, dynamic=dynamic, batch=batch, nms=nms
    )
    YOLO(file)([SOURCE] * batch, imgsz=64 if dynamic else 32)  # exported model inference
    Path(file).unlink()  # cleanup


@pytest.mark.slow
@pytest.mark.skipif(not MACOS, reason="CoreML inference only supported on macOS")
@pytest.mark.skipif(not TORCH_1_11, reason="CoreML export requires torch>=1.11")
@pytest.mark.skipif(
    MACOS and MACOS_VERSION and MACOS_VERSION >= "15", reason="CoreML YOLO26 matrix test crashes on macOS 15+"
)
@pytest.mark.parametrize(
    "task, dynamic, quantize, nms, batch",
    [  # generate all combinations except for exclusion cases
        (task, dynamic, quantize, nms, batch)
        for task, dynamic, quantize, nms, batch in product(TASKS, [True, False], [8, 16], [None, True, False], [1])
        if not (task not in {"detect", "segment", "pose"} and nms is True)
        and not (dynamic and nms is True)
        and not (task == "classify" and dynamic)
    ],
)
def test_export_coreml_matrix(task, dynamic, quantize, nms, batch):
    """Test YOLO export to CoreML format with various parameter configurations."""
    skip_rpi_semantic(task)
    file = YOLO(TASK2MODEL[task]).export(
        format="coreml",
        imgsz=32,
        dynamic=dynamic,
        quantize=quantize,
        batch=batch,
        nms=nms,
    )
    YOLO(file)([SOURCE] * batch, imgsz=32)  # exported model inference
    shutil.rmtree(file)  # cleanup


@pytest.mark.skipif(not TORCH_1_11, reason="CoreML export requires torch>=1.11")
@pytest.mark.skipif(WINDOWS, reason="CoreML not supported on Windows")  # RuntimeError: BlobWriter not loaded
@pytest.mark.skipif(LINUX and ARM64, reason="CoreML not supported on aarch64 Linux")
@pytest.mark.skipif(
    MACOS and checks.IS_PYTHON_MINIMUM_3_13,
    reason="coremltools deadlocks after OpenVINO on macOS Python 3.13 (conflicting OpenMP runtimes)",
)
@pytest.mark.parametrize("format,quantize", [("coreml", None), ("mlmodel", None), ("mlmodel", 8), ("mlmodel", "w8a16")])
def test_export_coreml(isolated_model, format, quantize, tmp_path):
    """Test YOLO export to CoreML format and check for errors."""
    # Capture stdout and stderr
    stdout, stderr = io.StringIO(), io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        file = YOLO(isolated_model_path(tmp_path, WEIGHTS_DIR / "yolo11n.pt")).export(
            format=format, nms=True, imgsz=32, iou=0.42, conf=0.24, quantize=quantize
        )
        import coremltools as ct

        spec = ct.utils.load_spec(str(file))
        metadata = spec.description.metadata
        assert metadata.author and metadata.shortDescription and metadata.license and metadata.versionString
        assert ast.literal_eval(metadata.userDefined["args"])["quantize"] == (16 if format == "coreml" else quantize)
        assert metadata.userDefined["IoU threshold"] == "0.42"
        assert metadata.userDefined["Confidence threshold"] == "0.24"
        assert all(key in metadata.userDefined for key in ("names", "stride", "task"))
        assert next(iter(spec.pipeline.models[1].nonMaximumSuppression.stringClassLabels.vector)) == "person"
        assert [output.name for output in spec.description.output] == ["confidence", "coordinates"]
        if quantize in {8, "w8a16"}:
            layers = spec.pipeline.models[0].neuralNetwork.layers
            assert any(layer.convolution.weights.quantization.numberOfBits == 8 for layer in layers)
        if MACOS:  # CoreML inference is only supported on macOS
            YOLO(file)(SOURCE, imgsz=32)
            if format == "coreml" and quantize is None:  # raw-output model once, not per parametrization
                YOLO(YOLO(isolated_model).export(format="coreml", imgsz=32))(SOURCE, imgsz=32)

    # Check captured output for errors
    output = stdout.getvalue() + stderr.getvalue()
    assert "Error" not in output, f"CoreML export produced errors: {output}"
    assert "You will not be able to run predict()" not in output, "CoreML export has predict() error"


@pytest.mark.skipif(not TORCH_1_11, reason="RTDETR CoreML export requires torch>=1.11")
@pytest.mark.skipif(WINDOWS, reason="CoreML not supported on Windows")
@pytest.mark.skipif(LINUX and ARM64, reason="CoreML not supported on aarch64 Linux")
@pytest.mark.skipif(
    MACOS and checks.IS_PYTHON_MINIMUM_3_13,
    reason="coremltools deadlocks after OpenVINO on macOS Python 3.13 (conflicting OpenMP runtimes)",
)
def test_export_coreml_rtdetr():
    """Test RT-DETR export to CoreML format and check for errors."""
    stdout, stderr = io.StringIO(), io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        file = YOLO(WEIGHTS_DIR / "rtdetr-l.pt").export(format="coreml", imgsz=160)
        import coremltools as ct

        shape = ct.models.MLModel(str(file)).get_spec().description.output[0].type.multiArrayType.shape
        assert shape[-2] == 300
        if MACOS:
            YOLO(file)(SOURCE, imgsz=160)

    output = stdout.getvalue() + stderr.getvalue()
    assert "Error" not in output, f"RTDETR CoreML export produced errors: {output}"
    assert "You will not be able to run predict()" not in output, "RTDETR CoreML export has predict() error"


@pytest.mark.skipif(not LINUX, reason="TF suffers from install conflicts on Windows and macOS")
def test_export_pb(isolated_model):
    """Test YOLO export to TensorFlow's Protobuf (*.pb) format."""
    model = YOLO(isolated_model)
    file = model.export(format="pb", imgsz=32)
    YOLO(file)(SOURCE, imgsz=32)


def test_export_paddle(isolated_model):
    """Test YOLO export to Paddle format and inference with the exported model."""
    file = YOLO(isolated_model).export(format="paddle", imgsz=32)
    YOLO(file)(SOURCE, imgsz=32)


@pytest.mark.skipif(not TORCH_1_10, reason="MNN export requires torch>=1.10")
@pytest.mark.skipif(
    LINUX and checks.IS_PYTHON_MINIMUM_3_13,
    reason="MNN ONNX-parser protobuf conflicts with TensorFlow protobuf>=6.31.1 loaded earlier in the shared Python 3.13 test process",
)
def test_export_mnn(isolated_model):
    """Test YOLO export to MNN format (WARNING: MNN test must precede NCNN test or CI error on Windows)."""
    file = YOLO(isolated_model).export(format="mnn", imgsz=32)
    YOLO(file)(SOURCE, imgsz=32)  # exported model inference


@pytest.mark.parametrize(
    "model,kwargs,error",
    [
        ("yolo11n.yaml", {"batch": 2, "dynamic": True, "nms": True}, "combining"),
        ("yolo11n-seg.yaml", {"nms": True}, "only supports detect and pose"),
        ("yolo11n-obb.yaml", {"nms": True}, "only supports detect and pose"),
    ],
)
def test_export_mnn_rejects_unsupported_nms(model, kwargs, error):
    """Test MNN rejects NMS combinations that fail or lose task outputs at runtime."""
    with pytest.raises(ValueError, match=error):
        YOLO(model).export(format="mnn", imgsz=32, **kwargs)


@pytest.mark.slow
@pytest.mark.parametrize(
    "model,task,kwargs",
    [
        ("yolo11n.yaml", "detect", {"batch": 2, "dynamic": True}),
        ("yolo11n.yaml", "detect", {"nms": True}),
        ("yolo11n-pose.yaml", "pose", {"nms": True}),
    ],
)
def test_export_mnn_options(model, task, kwargs):
    """Test MNN dynamic shapes and supported embedded NMS tasks through inference."""
    batch = kwargs.get("batch", 1)
    file = YOLO(model).export(format="mnn", imgsz=32, **kwargs)
    assert len(YOLO(file, task=task)([SOURCE] * batch, imgsz=64 if kwargs.get("dynamic") else 32)) == batch
    Path(file).unlink()


@pytest.mark.slow
@pytest.mark.skipif(not TORCH_1_10, reason="MNN export requires torch>=1.10")
@pytest.mark.parametrize(
    "task, quantize, batch, nms",
    [  # generate all combinations except for exclusion cases
        (task, quantize, batch, nms) for task, quantize, batch, nms in product(TASKS, [8, 16], [1, 2], [None, False])
    ],
)
def test_export_mnn_matrix(task, quantize, batch, nms):
    """Test YOLO export to MNN format considering various export configurations."""
    skip_rpi_semantic(task)
    file = YOLO(TASK2MODEL[task]).export(format="mnn", imgsz=32, quantize=quantize, batch=batch, nms=nms)
    YOLO(file)([SOURCE] * batch, imgsz=32)  # exported model inference
    Path(file).unlink()  # cleanup


@pytest.mark.skipif(not TORCH_2_0, reason="NCNN inference causes segfault on PyTorch<2.0")
def test_export_ncnn(isolated_model):
    """Test YOLO export to NCNN format."""
    file = YOLO(isolated_model).export(format="ncnn", imgsz=32)
    YOLO(file)(SOURCE, imgsz=32)  # exported model inference


@pytest.mark.slow
@pytest.mark.skipif(not TORCH_2_0, reason="NCNN inference causes segfault on PyTorch<2.0")
@pytest.mark.parametrize("task", sorted(TASKS))
def test_export_ncnn_matrix(task):
    """Test YOLO export to NCNN format for every task."""
    skip_rpi_semantic(task)
    file = YOLO(TASK2MODEL[task]).export(format="ncnn", imgsz=32, quantize=16)
    YOLO(file)(SOURCE, imgsz=32)  # exported model inference
    shutil.rmtree(file, ignore_errors=True)  # retry in case of potential lingering multi-threaded file usage errors


@pytest.mark.skipif(not TORCH_2_9, reason="IMX export requires torch>=2.9.0")
@pytest.mark.skipif(
    not checks.IS_PYTHON_MINIMUM_3_10 or checks.IS_PYTHON_MINIMUM_3_13, reason="IMX export requires Python>=3.10,<3.13"
)
@pytest.mark.skipif(not LINUX, reason="IMX export only supported on Linux")
@pytest.mark.skipif(
    IS_RASPBERRYPI, reason="Test disabled as IMX export suffers from OOM (Out of Memory) on Raspberry Pi 5 16GB"
)
@pytest.mark.parametrize("conf,expected", [(0.0, 0.0), (None, 0.25)])
def test_export_imx(tmp_path, conf, expected):
    """Test IMX export and inference, preserving zero confidence and the public export default."""
    import onnx

    model = YOLO(isolated_model_path(tmp_path, WEIGHTS_DIR / "yolo11n.pt"))
    output_dir = model.export(format="imx", imgsz=32, data="coco8.yaml", conf=conf)
    nodes = [
        n
        for n in onnx.load(str(Path(output_dir) / "model_imx.onnx")).graph.node
        if n.op_type == "MultiClassNMSWithIndices"
    ]
    assert len(nodes) == 1, "MultiClassNMSWithIndices node missing from the exported ONNX"
    attrs = {a.name: a.f for a in nodes[0].attribute}
    assert attrs["score_threshold"] == pytest.approx(expected)
    YOLO(output_dir)(SOURCE, imgsz=32)


@pytest.mark.slow
@pytest.mark.skipif(not LINUX or ARM64, reason="RKNN export only supported on non-aarch64 Linux")
@pytest.mark.parametrize("quantize,batch", [(8, 8), (16, 1)])
def test_export_rknn(isolated_model, quantize, batch):
    """Test YOLO export to RKNN format."""
    file = YOLO(isolated_model).export(format="rknn", imgsz=64, quantize=quantize, batch=batch, data="coco8.yaml")
    assert next(Path(file).rglob("*.rknn"), None), f"RKNN export failed, no RKNN model found in: {file}"
    shutil.rmtree(file, ignore_errors=True)


@pytest.mark.parametrize("fp16", [False, True], ids=["fp32", "fp16"])
def test_executorch_recipe_preserves_source_and_outputs(fp16):
    """The recipe takes FP32 images, preserves tuple outputs and leaves the caller's module untouched."""
    from copy import deepcopy
    from importlib.util import find_spec

    et_export = pytest.importorskip("executorch.export")

    from ultralytics.nn.modules import C3k2
    from ultralytics.utils.export.executorch import get_executorch_recipe

    recipe = get_executorch_recipe(fp16=fp16)
    if not hasattr(getattr(et_export, "ExportRecipe", None), "source_transform_passes"):
        assert recipe is None
        return
    assert recipe is not None

    class Features(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.block = C3k2(8, 16, n=2)

        def forward(self, x):
            return self.block(x).split([7, 9], dim=1)[0], x

    net = Features().eval()
    image = torch.rand(2, 8, 9, 11)
    with torch.no_grad():
        reference = deepcopy(net).half()(image.half().to(memory_format=torch.channels_last)) if fp16 else net(image)
        prepared = deepcopy(net)
        for transform in recipe.source_transform_passes:
            prepared = transform(prepared)
        session = et_export.export(net, [(image,)], export_recipe=recipe)
        program = session.get_exported_program()
        for actual in (prepared(image), program.module()(image)):
            for result, expected in zip(actual, reference, strict=True):
                torch.testing.assert_close(result, expected.float(), rtol=0, atol=0)
            assert actual[1].is_contiguous(memory_format=torch.channels_last if fp16 else torch.contiguous_format)
    (concat,) = (node for node in program.graph.nodes if node.target == torch.ops.aten.cat.default)
    assert len(concat.args[0]) == 1 + len(net.block.m)  # Whole projection followed by each block's output.
    operators = session.get_executorch_program().execution_plan[0].operators
    assert all(op.name != "dim_order_ops::_clone_dim_order" for op in operators)  # Layout stays in XNNPACK.
    if find_spec("executorch.backends.transforms.replace_split_with_slice") is not None:
        assert all(op.name != "aten::split_with_sizes_copy" for op in operators)
    assert next(net.parameters()).dtype == torch.float32
    assert net.block.forward.__func__ is C3k2.forward


@pytest.mark.parametrize("has_export_module", [False, True], ids=["before-recipes", "before-source-hooks"])
def test_export_executorch_legacy_fp16(monkeypatch, tmp_path, has_export_module):
    """Legacy FP16 export preserves the caller's FP32 weights and predictions."""
    pytest.importorskip("executorch.backends.xnnpack.partition.xnnpack_partitioner")
    from ultralytics.utils.export.executorch import torch2executorch

    if has_export_module:
        et_export = pytest.importorskip("executorch.export")
        monkeypatch.setattr(et_export, "ExportRecipe", object, raising=False)
    else:
        monkeypatch.setitem(sys.modules, "executorch.export", None)
        monkeypatch.setitem(sys.modules, "executorch.backends.xnnpack.utils.configs", None)

    model = torch.nn.Conv2d(3, 2, 1).eval()
    image = torch.rand(1, 3, 4, 4)
    expected = model(image).detach()
    output = Path(torch2executorch(model, image, tmp_path / "fp16", fp16=True))
    assert (output / "model.pte").stat().st_size > 0
    assert model.weight.dtype == torch.float32
    torch.testing.assert_close(model(image), expected, rtol=0, atol=0)


def test_export_executorch_int8_calibration(tmp_path):
    """Calibration produces an INT8 program and rejects a simultaneous request for FP16."""
    version = pytest.importorskip("executorch.version")
    from ultralytics.utils.export.executorch import torch2executorch

    model = torch.nn.Conv2d(3, 2, 1).eval()
    image = torch.rand(1, 3, 4, 4)
    calibration = torch.utils.data.DataLoader([{"img": (image[0] * 255).byte()}])
    with pytest.raises(ValueError, match="FP16 export cannot use INT8 calibration"):
        torch2executorch(model, image, tmp_path / "fp16", calibration_dataset=calibration, fp16=True)
    if checks.check_version(version.__version__, "1.6.0"):
        output = Path(torch2executorch(model, image, tmp_path / "int8", calibration_dataset=calibration))
        assert (output / "model.pte").stat().st_size > 0


# @pytest.mark.skipif(True, reason="Disabled for debugging ruamel.yaml installation required by executorch")
@pytest.mark.skipif(not checks.IS_PYTHON_MINIMUM_3_10 or not TORCH_2_9, reason="Requires Python>=3.10 and Torch>=2.9.0")
@pytest.mark.skipif(WINDOWS, reason="Skipping test on Windows")
@pytest.mark.parametrize("quantize", [None, 16], ids=["fp32", "fp16"])
def test_export_executorch(isolated_model, quantize):
    """Test YOLO model export to ExecuTorch format."""
    file = YOLO(isolated_model).export(format="executorch", imgsz=32, quantize=quantize)
    assert Path(file).exists(), f"ExecuTorch export failed, directory not found: {file}"
    # Check that .pte file exists in the exported directory
    pte_file = Path(file) / "model.pte"
    assert pte_file.exists(), f"ExecuTorch .pte file not found: {pte_file}"
    # Check that metadata.yaml exists
    metadata_file = Path(file) / "metadata.yaml"
    assert metadata_file.exists(), f"ExecuTorch metadata.yaml not found: {metadata_file}"
    # Note: Inference testing skipped as ExecuTorch requires special runtime setup
    shutil.rmtree(file, ignore_errors=True)  # cleanup


@pytest.mark.slow
@pytest.mark.skipif(not LINUX or ARM64, reason="NXP compilation requires Linux x86_64")
@pytest.mark.skipif(not checks.IS_PYTHON_MINIMUM_3_10, reason="NXP SDK and LiteRT require Python>=3.10")
@pytest.mark.parametrize("task", TASKS)
def test_export_nxp(task, tmp_path):
    """Compile real models and verify that the artifact contains NPU graphs and task metadata."""
    from ai_edge_litert import schema_py_generated as schema

    from ultralytics.nn.backends.litert import LiteRTBackend

    model = isolated_model_path(tmp_path, WEIGHTS_DIR / TASK2MODEL[task])
    file = Path(YOLO(model).export(format="nxp", imgsz=64, data=TASK2DATA[task]))
    flatbuffer = schema.Model.GetRootAsModel(file.read_bytes(), 0)
    assert any(
        flatbuffer.OperatorCodes(i).CustomCode() == b"NeutronGraph" for i in range(flatbuffer.OperatorCodesLength())
    )
    assert LiteRTBackend.read_metadata(file)["task"] == task


@pytest.mark.slow
@pytest.mark.skipif(not (MACOS or (LINUX and not ARM64)), reason="LiteRT export only supported on Linux x86 and macOS")
@pytest.mark.skipif(not checks.IS_PYTHON_MINIMUM_3_10, reason="litert-torch requires Python>=3.10")
@pytest.mark.parametrize(
    "task, quantize",
    [(task, quantize) for task in sorted(TASKS) for quantize in (None, 8, "w8a16", "w8a32")],
)
def test_export_litert_matrix(task, quantize):
    """Test YOLO export to LiteRT format (FP32, static INT8, static w8a16, and dynamic w8a32) for various tasks."""
    file = Path(YOLO(TASK2MODEL[task]).export(format="litert", imgsz=32, quantize=quantize))
    assert file.is_file() and file.suffix == ".tflite", f"LiteRT export is not a single .tflite for '{task}': {file}"
    # Contract: exports keep float32 graph I/O (int8/int16 stays internal) so downstream runtimes feed/read floats
    # without boundary (de)quantization; an int8/int16 I/O regression would silently break on-device consumers.
    import numpy as np
    from ai_edge_litert.interpreter import Interpreter

    interpreter = Interpreter(model_path=str(file))
    interpreter.allocate_tensors()
    io_details = interpreter.get_input_details() + interpreter.get_output_details()
    assert all(d["dtype"] == np.float32 for d in io_details), (
        f"LiteRT '{task}' quantize={quantize} must keep float32 I/O, got {[d['dtype'] for d in io_details]}"
    )
    YOLO(file)(SOURCE, imgsz=32)  # exported model inference (also exercises the embedded metadata)
    file.unlink()  # cleanup


@pytest.mark.slow
@pytest.mark.skipif(not checks.IS_PYTHON_MINIMUM_3_10 or not TORCH_2_9, reason="Requires Python>=3.10 and Torch>=2.9.0")
@pytest.mark.skipif(WINDOWS, reason="Skipping test on Windows")
@pytest.mark.parametrize("task", sorted(TASKS))
def test_export_executorch_matrix(task):
    """Test YOLO export to ExecuTorch format for various task types."""
    skip_rpi_semantic(task)
    file = YOLO(TASK2MODEL[task]).export(format="executorch", imgsz=32)
    assert Path(file).exists(), f"ExecuTorch export failed for task '{task}', directory not found: {file}"
    # Check that .pte file exists in the exported directory
    pte_file = Path(file) / "model.pte"
    assert pte_file.exists(), f"ExecuTorch .pte file not found for task '{task}': {pte_file}"
    # Check that metadata.yaml exists
    metadata_file = Path(file) / "metadata.yaml"
    assert metadata_file.exists(), f"ExecuTorch metadata.yaml not found for task '{task}': {metadata_file}"
    # Note: Inference testing skipped as ExecuTorch requires special runtime setup
    shutil.rmtree(file, ignore_errors=True)  # cleanup


@pytest.mark.skipif(
    not (WINDOWS or LINUX) or sys.version_info < (3, 11),
    reason="onnxruntime-qnn ships prebuilt wheels only for Windows and Linux on Python>=3.11",
)
def test_export_qnn(isolated_model):
    """Test YOLO export to Qualcomm QNN format via the ONNX Runtime QNN Execution Provider."""
    import importlib.util

    # QNN EP ships either as the 'onnxruntime_qnn' plugin module or as a provider library bundled in onnxruntime/capi.
    has_qnn = importlib.util.find_spec("onnxruntime_qnn") is not None
    if not has_qnn and importlib.util.find_spec("onnxruntime") is not None:
        import onnxruntime

        capi = Path(onnxruntime.__file__).parent / "capi"
        has_qnn = (capi / "libonnxruntime_providers_qnn.so").exists() or (
            capi / "onnxruntime_providers_qnn.dll"
        ).exists()
    if not has_qnn:
        pytest.skip("onnxruntime-qnn / QNN Execution Provider not available")
    file = YOLO(isolated_model).export(format="qnn", imgsz=32)
    assert Path(file).is_file() and file.endswith("_qnn.onnx"), f"QNN export failed, no context binary found: {file}"
    # ONNX Runtime's built-in QNN EP (onnxruntime-android-qnn) cannot load EPContext nodes with I/O name overrides
    import onnx

    ep_nodes = [n for n in onnx.load(file).graph.node if n.op_type == "EPContext"]
    assert ep_nodes and not any(a.name == "io_name_overrides" for n in ep_nodes for a in n.attribute)
    # Note: on-device inference is not exercised here as it requires Qualcomm Snapdragon hardware
    Path(file).unlink(missing_ok=True)  # cleanup


def test_export_stedgeai(isolated_model):
    """Test YOLO export to whole-graph INT8 ONNX for ST Edge AI Core."""
    file = YOLO(isolated_model).export(format="stedgeai", imgsz=32, quantize=8, data="coco8.yaml", fraction=0.25)
    YOLO(file)(SOURCE, imgsz=32)  # exported model inference


@pytest.mark.parametrize("env", [k for k, v in EXPORT_ENVS.items() if k != "base" or v["smoke"]])
def test_export_env_has_smoke(env):
    """Ensure every non-base export environment declares a build-time smoke export."""
    assert EXPORT_ENVS[env]["smoke"], f"export env '{env}' has no smoke command"


def test_every_format_env_is_registered():
    """Ensure every export format points at a registered export environment."""
    for fmt, env in zip(export_formats()["Argument"], export_formats()["Env"]):
        assert env in EXPORT_ENVS, f"format '{fmt}' references unknown env '{env}'"
