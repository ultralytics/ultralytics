# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

import os
from itertools import product
from pathlib import Path

import pytest
import torch

from tests import CUDA_DEVICE_COUNT, CUDA_IS_AVAILABLE, MODEL, SOURCE
from ultralytics import YOLO
from ultralytics.cfg import TASK2DATA, TASK2MODEL, TASKS
from ultralytics.utils import ASSETS, IS_JETSON, WEIGHTS_DIR
from ultralytics.utils.autodevice import GPUInfo
from ultralytics.utils.checks import check_amp, check_tensorrt
from ultralytics.utils.torch_utils import TORCH_1_13, TORCH_2_3

# Try to find idle devices if CUDA is available
DEVICES = []
if CUDA_IS_AVAILABLE:
    if IS_JETSON:
        DEVICES = [0]  # NVIDIA Jetson only has one GPU and does not fully support pynvml library
    else:
        gpu_info = GPUInfo()
        gpu_info.print_status()
        autodevice_fraction = float(__import__("os").environ.get("YOLO_AUTODEVICE_FRACTION_FREE", 0.3))
        if idle_gpus := gpu_info.select_idle_gpu(
            count=2,
            min_memory_fraction=autodevice_fraction,
            min_util_fraction=autodevice_fraction,
        ):
            DEVICES = idle_gpus


def test_checks():
    """Validate CUDA settings against torch CUDA functions."""
    assert torch.cuda.is_available() == CUDA_IS_AVAILABLE
    assert torch.cuda.device_count() == CUDA_DEVICE_COUNT


@pytest.mark.skipif(not DEVICES, reason="No CUDA devices available")
def test_amp():
    """Test AMP training checks."""
    model = YOLO("yolo26n.pt").model.to(f"cuda:{DEVICES[0]}")
    assert check_amp(model)


@pytest.mark.skipif(not DEVICES, reason="No CUDA devices available")
def test_onnx_dynamic_spatial_outputs(tmp_path):
    """Run a real feature backbone with fixed batch and dynamic spatial outputs on CUDA."""
    from torchvision.models import resnet18

    from ultralytics.nn.backends.onnx import ONNXBackend
    from ultralytics.utils.export import torch2onnx

    model = torch.nn.Sequential(*list(resnet18(weights=None).children())[:-2]).eval()
    im = torch.randn(1, 3, 64, 96)
    file = torch2onnx(model, im, tmp_path / "features.onnx", dynamic={"images": {2: "height", 3: "width"}})
    backend = ONNXBackend(file, torch.device(f"cuda:{DEVICES[0]}"))
    assert "CUDAExecutionProvider" in backend.session.get_providers()
    for x in (im, im.transpose(2, 3)):
        actual = torch.as_tensor(backend(x.to(backend.device))[0]).cpu()
        expected = backend.session.run(backend.output_names, {"images": x.numpy()})[0]
        torch.testing.assert_close(actual, torch.from_numpy(expected), rtol=0, atol=0)


@pytest.mark.slow
@pytest.mark.skipif(not DEVICES, reason="No CUDA devices available")
@pytest.mark.parametrize(
    "task, dynamic, batch, simplify, nms",
    [  # generate all combinations except for exclusion cases
        (task, dynamic, batch, simplify, nms)
        for task, dynamic, batch, simplify, nms in product(
            ["detect"] if IS_JETSON else sorted(TASKS), [True, False], [1, 2], [True, False], [None, True, False]
        )
        if not ((task == "classify" and nms is True) or (task == "obb" and nms is True and not TORCH_1_13))
    ],
)
def test_export_onnx_matrix(task, dynamic, batch, simplify, nms):
    """Test YOLO exports to ONNX format with various configurations and parameters."""
    file = YOLO(TASK2MODEL[task]).export(
        format="onnx",
        imgsz=32,
        dynamic=dynamic,
        batch=batch,
        simplify=simplify,
        nms=nms,
        device=DEVICES[0],
    )
    model = YOLO(file)
    model([SOURCE] * batch, imgsz=64 if dynamic else 32, device=DEVICES[0])  # exported model inference
    assert "CUDAExecutionProvider" in model.predictor.model.backend.session.get_providers()
    Path(file).unlink()  # cleanup


@pytest.mark.slow
@pytest.mark.skipif(not DEVICES, reason="No CUDA devices available")
@pytest.mark.parametrize(
    "task, dynamic, quantize, batch",
    [
        (task, dynamic, quantize, batch)
        # Limit Jetson task coverage for slow CI speed; full task coverage remains on GPU CI.
        # for task, dynamic, quantize, batch in product(TASKS, [True, False], [8, 16], [1, 2])
        for task, dynamic, quantize, batch in product(["detect"] if IS_JETSON else sorted(TASKS), [True], [8, 16], [2])
    ]
    + [("detect", False, 8, 2)],  # exercise TensorRT 7-10 implicit INT8 quantization on GPU CI
)
def test_export_engine_matrix(task, dynamic, quantize, batch):
    """Test YOLO model export to TensorRT format for various configurations and run inference."""
    check_tensorrt()
    import tensorrt as trt

    is_trt11 = int(trt.__version__.split(".", 1)[0]) >= 11
    if not is_trt11 and quantize == 8 and dynamic:
        # TensorRT 7-10 calibrator path cannot quantize dynamic-shape models; TensorRT 11 uses ModelOpt explicit Q/DQ
        pytest.skip("INT8 + dynamic export requires explicit quantization, available on TensorRT 11+")

    file = YOLO(TASK2MODEL[task]).export(
        format="engine",
        imgsz=32,
        dynamic=dynamic,
        quantize=quantize,
        batch=batch,
        data=TASK2DATA[task],  # use the smallest task datasets for fast INT8 calibration
        workspace=1,  # reduce workspace GB for less resource utilization during testing
        simplify=True,
        device=DEVICES[0],
    )
    model = YOLO(file)
    model([SOURCE] * batch, imgsz=64 if dynamic else 32, device=DEVICES[0])  # exported model inference
    model.val(data=TASK2DATA[task], imgsz=32, device=DEVICES[0], batch=batch)  # exported model validation
    Path(file).unlink()  # cleanup
    if quantize == 8:
        Path(file).with_suffix(".int8.onnx").unlink(missing_ok=True)  # cleanup TensorRT 11 ModelOpt INT8 ONNX
    if quantize == 16:
        Path(file).with_suffix(".fp16.onnx").unlink(missing_ok=True)  # cleanup TensorRT 11 ModelOpt FP16 ONNX


@pytest.mark.skipif(not DEVICES, reason="No CUDA devices available")
@pytest.mark.parametrize("nc", [1, 3])
def test_semantic_loss_all_ignore_amp(nc):
    """All-ignore guard must stay finite with large fp16 logits, where sum() overflows to inf (AMP is a GPU path)."""
    from ultralytics.cfg import get_cfg
    from ultralytics.nn.tasks import SemanticSegmentationModel
    from ultralytics.utils.loss import SemanticSegmentationLoss

    model = SemanticSegmentationModel(cfg="yolo26-sem.yaml", nc=nc, verbose=False)
    model.args = get_cfg()
    loss_fn = SemanticSegmentationLoss(model)
    preds = (torch.randn(1, nc, 64, 64, device=f"cuda:{DEVICES[0]}") + 50).half().requires_grad_()
    loss, items = loss_fn(preds, {"semantic_mask": torch.full((1, 64, 64), 255, dtype=torch.long)})
    assert torch.isfinite(loss).all() and all(torch.isfinite(x).all() for x in items.values())
    loss.backward()
    assert preds.grad is not None


@pytest.mark.skipif(not DEVICES, reason="No CUDA devices available")
@pytest.mark.skipif(IS_JETSON, reason="Edge devices not intended for training")
def test_train():
    """Test model training on a minimal dataset using available CUDA devices."""
    device = "-1,-1" if len(DEVICES) > 1 else DEVICES[0]  # DDP picks idle GPUs at launch; shared GPUs fill up later
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    results = YOLO(MODEL).train(data="coco8-grayscale.yaml", imgsz=64, epochs=1, device=DEVICES[0], batch=-1)
    model = YOLO(MODEL)
    results = model.train(data="coco8.yaml", imgsz=64, epochs=1, device=device, batch=15, compile=True, tile=320)
    assert model.trainer.device.index == int(model.trainer.args.device.split(",")[0]), "trained on wrong GPU"
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == visible, "CUDA_VISIBLE_DEVICES must never be mutated"
    results = YOLO(MODEL).train(data="coco128.yaml", imgsz=64, epochs=1, device=device, batch=15, val=False)
    # Both single-GPU and DDP return metrics (recovered from the saved checkpoint under DDP)
    assert results is not None


@pytest.mark.skipif(not DEVICES or max(DEVICES) == 0, reason="requires an idle CUDA device with nonzero index")
@pytest.mark.skipif(IS_JETSON, reason="Edge devices not intended for training")
def test_train_cold_process_nonzero_device():
    """Train on a nonzero GPU index in a fresh process with cold CUDA state, reproducing real CLI usage.

    A warm pytest process has CUDA initialized, so a subprocess without CUDA_VISIBLE_DEVICES is the only way to
    reproduce cold-start device selection as on production pods (e.g. Ultralytics Platform).
    """
    import subprocess

    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    cmd = ["yolo", "train", f"model={MODEL}", "data=coco8.yaml", "imgsz=32", "epochs=1", f"device={max(DEVICES)}"]
    subprocess.run(cmd, check=True, env=env)


@pytest.mark.slow
@pytest.mark.skipif(not DEVICES, reason="No CUDA devices available")
def test_predict_multiple_devices():
    """Validate model prediction consistency across CPU and CUDA devices."""
    model = YOLO("yolo26n.pt")

    # Test CPU
    model = model.cpu()
    assert str(model.device) == "cpu"
    _ = model(SOURCE)
    assert str(model.device) == "cpu"

    # Test CUDA
    cuda_device = f"cuda:{DEVICES[0]}"
    model = model.to(cuda_device)
    assert str(model.device) == cuda_device
    _ = model(SOURCE)
    assert str(model.device) == cuda_device

    # Test CPU again
    model = model.cpu()
    assert str(model.device) == "cpu"
    _ = model(SOURCE)
    assert str(model.device) == "cpu"

    # Test CUDA again
    model = model.to(cuda_device)
    assert str(model.device) == cuda_device
    _ = model(SOURCE)
    assert str(model.device) == cuda_device


@pytest.mark.skipif(not DEVICES, reason="No CUDA devices available")
@pytest.mark.parametrize("tile", [False, 320])
def test_track_exported_model(tile):
    """Track with an exported model on GPU; exported backends return raw preds as a single Tensor."""
    file = YOLO(MODEL).export(format="torchscript", imgsz=160, device=DEVICES[0])
    results = YOLO(file).track(SOURCE, imgsz=160, device=DEVICES[0], tile=tile, batch=3)
    assert len(results[0].boxes)
    Path(file).unlink()  # cleanup


@pytest.mark.skipif(not DEVICES, reason="No CUDA devices available")
def test_engine_load_while_predicting():
    """Loading a TensorRT engine captures a CUDA graph, which must not break predictions or loads in other threads."""
    import threading

    check_tensorrt()
    file = YOLO(MODEL).export(format="engine", imgsz=32, workspace=1, device=DEVICES[0])
    model, errors, stop = YOLO(file), [], threading.Event()
    model(SOURCE, imgsz=32, device=DEVICES[0])

    def predict():
        while not stop.is_set():
            try:
                model(SOURCE, imgsz=32, device=DEVICES[0], verbose=False)
            except Exception as e:
                errors.append(e)

    def load():
        for _ in range(3):
            try:
                YOLO(file)(SOURCE, imgsz=32, device=DEVICES[0], verbose=False)  # each load captures a CUDA graph
            except Exception as e:
                errors.append(e)

    thread = threading.Thread(target=predict)
    thread.start()
    loaders = [threading.Thread(target=load) for _ in range(2)]
    for t in loaders:
        t.start()
    for t in loaders:
        t.join()
    stop.set()
    thread.join()
    assert not errors, errors[0]
    Path(file).unlink()  # cleanup


@pytest.mark.skipif(not DEVICES, reason="No CUDA devices available")
def test_autobatch():
    """Check optimal batch size for YOLO model training using autobatch utility."""
    from ultralytics.utils.autobatch import check_train_batch_size

    # imgsz < 2 * stride fails the batch-1 probe in train-mode BatchNorm, which is not a memory ceiling
    assert check_train_batch_size(YOLO(MODEL).model.to(f"cuda:{DEVICES[0]}"), imgsz=32, amp=True) > 1


@pytest.mark.slow
@pytest.mark.skipif(not DEVICES, reason="No CUDA devices available")
def test_utils_benchmarks(isolated_model):
    """Profile YOLO models for performance benchmarks."""
    from ultralytics.utils.benchmarks import ProfileModels

    ProfileModels(
        [isolated_model],
        imgsz=32,
        quantize=32,
        min_time=1,
        num_timed_runs=3,
        num_warmup_runs=1,
        device=DEVICES[0],
    ).run()


@pytest.mark.skipif(not DEVICES, reason="No CUDA devices available")
def test_predict_sam(tmp_path):
    """Run the SAM 2 and SAM 3 image, video and interactive predictors with each documented prompt type."""
    import cv2

    from ultralytics import SAM
    from ultralytics.models.sam import (
        SAM2DynamicInteractivePredictor,
        SAM2VideoPredictor,
        SAM3SemanticPredictor,
        SAM3VideoPredictor,
        SAM3VideoSemanticPredictor,
    )

    device, box, zidane = DEVICES[0], [439, 437, 524, 709], ASSETS / "zidane.jpg"
    video = str(tmp_path / "video.mp4")
    writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), 30, (810, 1080))
    for _ in range(3):
        writer.write(cv2.imread(str(SOURCE)))
    writer.release()

    model = SAM(WEIGHTS_DIR / "sam2.1_t.pt")
    model.info()
    model(SOURCE, device=device)  # segment everything
    model(SOURCE, bboxes=box, device=device)
    model(zidane, points=[900, 370], labels=[1], device=device)
    model(zidane, points=[[400, 370], [900, 370]], labels=[1, 0], device=device)
    model(zidane, points=[[[900, 370], [1000, 100]]], labels=[[1, 1]], device=device)

    overrides = {"model": WEIGHTS_DIR / "sam2.1_t.pt", "device": device, "quantize": 16, "save": False}
    predictor = SAM2VideoPredictor(overrides=overrides)
    assert len(predictor(source=video, points=[[400, 600], [100, 300]], labels=[1, 1])) == 3  # two objects
    state = predictor.inference_state
    predictor.clear_all_points_in_frame(state, 0, obj_id=0)
    predictor.remove_object(state, 1)
    assert list(state["obj_id_to_idx"]) == [0]
    predictor.clear_all_points_in_video(state)
    predictor = SAM2DynamicInteractivePredictor(overrides=overrides)
    predictor(source=SOURCE, bboxes=[box], obj_ids=[0], update_memory=True)
    assert predictor(source=zidane)[0].masks is not None

    if not TORCH_2_3:  # SAM 3 uses torch.nn.attention (torch>=2.3), e.g. JetPack 5 ships torch 2.2
        return

    # SAM 3 weights are gated, so an empty checkpoint gives a randomly initialized model with identical code paths
    overrides["model"] = tmp_path / "sam3.pt"
    torch.save({}, overrides["model"])
    SAM(overrides["model"])(SOURCE, points=[400, 600], labels=[1], device=device)
    predictor = SAM3SemanticPredictor(overrides=overrides)
    predictor.set_image(SOURCE)
    predictor(text=["person", "bus"])
    predictor(bboxes=[box])
    SAM3VideoPredictor(overrides=overrides)(source=video, bboxes=[box])
    SAM3VideoSemanticPredictor(overrides=overrides)(source=video, text=["person"])
