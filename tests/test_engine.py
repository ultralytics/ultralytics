# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

import sys
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from tests import MODEL, SOURCE
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.engine.exporter import Exporter
from ultralytics.engine.trainer import BaseTrainer
from ultralytics.models.yolo import classify, depth, detect, obb, pose, segment, semantic
from ultralytics.nn.distill_model import DistillationModel
from ultralytics.nn.tasks import DetectionModel, load_checkpoint
from ultralytics.utils import ASSETS, DEFAULT_CFG, IS_RASPBERRYPI, WEIGHTS_DIR
from ultralytics.utils.torch_utils import unwrap_model


def test_func(*args, **kwargs):
    """Test function used as a callback stub to verify callback registration."""
    print("callback test passed")


def test_export(monkeypatch, tmp_path):
    """Test model exporting functionality by adding a callback and verifying its execution."""
    monkeypatch.chdir(tmp_path)
    exporter = Exporter()
    exporter.add_callback("on_export_start", test_func)
    assert test_func in exporter.callbacks["on_export_start"], "on_export_start callback not registered"
    f = exporter(model=YOLO("yolo26n.yaml").model)
    YOLO(f)(SOURCE)  # exported model inference


@pytest.mark.parametrize(
    "trainer_cls,validator_cls,predictor_cls,data,model,weights",
    [
        (
            detect.DetectionTrainer,
            detect.DetectionValidator,
            detect.DetectionPredictor,
            "coco8.yaml",
            "yolo26n.yaml",
            MODEL,
        ),
        (
            segment.SegmentationTrainer,
            segment.SegmentationValidator,
            segment.SegmentationPredictor,
            "coco8-seg.yaml",
            "yolo26n-seg.yaml",
            WEIGHTS_DIR / "yolo26n-seg.pt",
        ),
        (
            classify.ClassificationTrainer,
            classify.ClassificationValidator,
            classify.ClassificationPredictor,
            "imagenet10",
            "yolo26n-cls.yaml",
            None,
        ),
        (obb.OBBTrainer, obb.OBBValidator, obb.OBBPredictor, "dota8.yaml", "yolo26n-obb.yaml", None),
        (pose.PoseTrainer, pose.PoseValidator, pose.PosePredictor, "coco8-pose.yaml", "yolo26n-pose.yaml", None),
        (
            semantic.SemanticSegmentationTrainer,
            semantic.SemanticSegmentationValidator,
            semantic.SemanticSegmentationPredictor,
            "cityscapes8.yaml",
            "yolo26n-sem.yaml",
            None,
        ),
        (depth.DepthTrainer, depth.DepthValidator, depth.DepthPredictor, "depth8.yaml", "yolo26-depth.yaml", None),
    ],
)
@pytest.mark.skipif(IS_RASPBERRYPI, reason="Edge devices not intended for training")
def test_task(trainer_cls, validator_cls, predictor_cls, data, model, weights, tmp_path):
    """Test YOLO training, resume from an interrupted checkpoint, validation, and prediction for every task."""
    overrides = {
        "data": data,
        "model": model,
        "imgsz": 32,
        "epochs": 2,
        "cache": "disk",
        "project": tmp_path,
        "mask_ratio": 1,
        "overlap_mask": False,
    }

    # Trainer, interrupted after the first epoch to leave a resumable checkpoint
    trainer = trainer_cls(overrides=overrides)
    trainer.add_callback("on_train_start", test_func)
    assert test_func in trainer.callbacks["on_train_start"], "on_train_start callback not registered"
    trainer.add_callback("on_train_epoch_end", lambda t: setattr(t, "stop", True))
    trainer.final_eval = lambda: None
    trainer.train()
    assert load_checkpoint(trainer.last)[1]["epoch"] == 0, "checkpoint should be resumable"

    # Resume through the Model API, reusing the cached images and the checkpoint's train args
    resumed = YOLO(trainer.last)
    resumed.train(resume=True)
    trainer = resumed.trainer
    assert trainer.start_epoch == trainer.epoch == 1, "resume test failed"

    # Validator
    cfg = get_cfg(DEFAULT_CFG)
    cfg.data = data
    cfg.imgsz = 32
    val = validator_cls(args=cfg)
    val.add_callback("on_val_start", test_func)
    assert test_func in val.callbacks["on_val_start"], "on_val_start callback not registered"
    val(model=trainer.best)

    # Predictor
    pred = predictor_cls(overrides={"imgsz": [64, 64]})
    pred.add_callback("on_predict_start", test_func)
    assert test_func in pred.callbacks["on_predict_start"], "on_predict_start callback not registered"

    # Determine model path for prediction
    model_path = weights if weights else trainer.best
    if model == "yolo26n.yaml":  # only for detection
        # Confirm there is no issue with sys.argv being empty
        with mock.patch.object(sys, "argv", []):
            result = pred(source=ASSETS, model=model_path)
            assert len(result) > 0, f"Predictor returned no results for {model}"
    else:
        result = pred(source=ASSETS, model=model_path)
        assert len(result) > 0, f"Predictor returned no results for {model}"

    # A finished run has nothing left to resume
    with pytest.raises(AssertionError):
        trainer_cls(overrides={**overrides, "resume": trainer.last}).train()


def test_semantic_polygon_val_background():
    """Test standalone semantic val adds the polygon background class instead of mislabeling it as the last class."""
    from ultralytics.data.utils import check_det_dataset

    cfg = get_cfg(DEFAULT_CFG)
    cfg.data = "coco8-seg.yaml"
    cfg.imgsz = 64
    validator = semantic.SemanticSegmentationValidator(args=cfg)
    validator.data = check_det_dataset(cfg.data)  # standalone val dataset setup (engine/validator.py)
    validator.stride = 32  # normally set from the model during validation
    validator.device = torch.device("cpu")  # normally set from the model during validation
    dataset = validator.get_dataloader(validator.data["val"], 4).dataset
    assert dataset.bg_class_idx == 80, "background class missing on standalone polygon val"
    assert (dataset[0]["semantic_mask"] == 80).any(), "background pixels mislabeled on standalone polygon val"


def test_resume_invalid_checkpoint_args(tmp_path):
    """Test resuming a checkpoint with invalid train args raises the real error, not a missing-checkpoint error."""
    _, ckpt = load_checkpoint(MODEL)
    ckpt["train_args"]["epochs"] = 0  # ultralytics <= 8.4.154 stored epochs < 1 without validating it
    torch.save(ckpt, last := tmp_path / "last.pt")
    with pytest.raises(ValueError, match="epochs"):
        detect.DetectionTrainer(overrides={"model": MODEL, "data": "coco8.yaml", "resume": str(last)})


def test_distill_resume(tmp_path: Path):
    """Test knowledge distillation resumes from an incomplete checkpoint."""
    overrides = {
        "data": "coco8.yaml",
        "model": "yolo26n.yaml",
        "distill_model": WEIGHTS_DIR / "yolo26s.pt",
        "imgsz": 32,
        "multi_scale": 0.5,  # vary per-batch image size to exercise dynamic distillation score splitting
        "epochs": 2,
        "save": True,
        "plots": False,
        "workers": 0,
        "project": tmp_path,
        "name": "distill",
        "exist_ok": True,
    }

    # Train for one epoch then interrupt to produce a resumable checkpoint
    trainer = detect.DetectionTrainer(overrides=overrides)

    def stop_after_first_epoch(trainer):
        if trainer.epoch == 0:
            trainer.stop = True

    trainer.final_eval = lambda: None
    trainer.add_callback("on_train_epoch_end", stop_after_first_epoch)
    trainer.train()
    _, ckpt = load_checkpoint(trainer.last)
    assert ckpt["epoch"] == 0, "checkpoint should be resumable"
    assert isinstance(ckpt["ema"], DistillationModel), "distillation EMA wraps the student model"
    assert ckpt["ema"].teacher_model is None, "teacher should be stripped from the EMA/checkpoint"
    assert ckpt["ema"].projector is not None, "the distillation projector should be persisted in the EMA checkpoint"

    overrides["resume"] = trainer.last
    trainer = detect.DetectionTrainer(overrides=overrides)
    trainer.train()  # final_eval strips the teacher, saving a plain student checkpoint
    model = unwrap_model(trainer.model)
    assert isinstance(model, DistillationModel), "resume should rebuild the DistillationModel"
    assert model.teacher_model is not None, "resume should rebuild the teacher from the distill_model path"
    assert trainer.start_epoch == trainer.epoch == 1, "resume test failed"


def test_distill_grayscale(tmp_path: Path):
    """Test knowledge distillation on a single-channel dataset (https://github.com/ultralytics/ultralytics/issues/25066)."""
    teacher = DetectionModel("yolo26n.yaml", ch=3, nc=80, verbose=False)
    teacher_path = tmp_path / "teacher.pt"
    torch.save({"model": teacher}, teacher_path)
    teacher = load_checkpoint(teacher_path)[0]
    student = DetectionModel("yolo26n.yaml", ch=1, nc=80, verbose=False)
    student.args = SimpleNamespace(imgsz=32, dis=1.0)
    model = DistillationModel(teacher_model=teacher, student_model=student)
    assert isinstance(model, DistillationModel)
    assert model.teacher_model.yaml["channels"] == 1


@pytest.mark.parametrize(
    "ckpt",
    [
        {"model": OrderedDict([("a", torch.zeros(1))])},  # state_dict saved under the "model" key
        {"model": {"a": torch.zeros(1)}},  # plain-dict "model" value
        OrderedDict([("a", torch.zeros(1))]),  # bare state_dict, no "model" key
    ],
)
def test_load_checkpoint_state_dict_rejected(ckpt, tmp_path):
    """Test a state_dict checkpoint raises a clear TypeError instead of a cryptic AttributeError/KeyError."""
    weight = tmp_path / "bad.pt"
    torch.save(ckpt, weight)
    with pytest.raises(TypeError, match="supported Ultralytics checkpoint format"):
        load_checkpoint(weight)


def test_nan_recovery():
    """Test NaN loss detection and recovery during training."""
    nan_injected = [False]

    def inject_nan(trainer):
        """Inject NaN into loss during batch processing to test recovery mechanism."""
        if trainer.epoch == 1 and trainer.tloss is not None and not nan_injected[0]:
            trainer.loss = torch.tensor(float("nan"))  # the loss _handle_nan_recovery checks at epoch end
            nan_injected[0] = True

    overrides = {"data": "coco8.yaml", "model": "yolo26n.yaml", "imgsz": 32, "epochs": 3}
    trainer = detect.DetectionTrainer(overrides=overrides)
    trainer.add_callback("on_train_batch_end", inject_nan)
    trainer.train()
    assert nan_injected[0], "NaN injection failed"


def test_checkpoint_fp16_overflow():
    """Test a finite model whose weights overflow fp16 is still checkpointed (clamped) instead of skipped."""

    def inflate_ema(trainer):
        """Push an EMA weight above the fp16 max (65504) so its fp16 snapshot would otherwise become Inf."""
        if trainer.ema is not None:
            next(iter(trainer.ema.ema.parameters())).data[0] = 1.0e5

    overrides = {"data": "coco8.yaml", "model": "yolo26n.yaml", "imgsz": 32, "epochs": 2}
    trainer = detect.DetectionTrainer(overrides=overrides)
    trainer.add_callback("on_train_epoch_end", inflate_ema)
    trainer.train()
    assert trainer.last.exists(), "checkpoint not saved for a finite model with fp16-overflowing weights"
    model, _ = load_checkpoint(trainer.last)
    assert all(torch.isfinite(v).all() for v in model.state_dict().values() if isinstance(v, torch.Tensor)), (
        "saved checkpoint contains NaN/Inf"
    )
    # Validation must leave the live EMA fp32 and unchanged; checkpoint serialization may clamp its fp16 copy.
    ema_param = next(iter(trainer.ema.ema.parameters()))
    assert ema_param.dtype == torch.float32 and torch.isfinite(ema_param).all() and ema_param.flatten()[0] == 1.0e5, (
        "validation corrupted the live EMA"
    )


def test_checkpoint_nonfinite_ema_resync():
    """Test a non-finite EMA on a finite model is resynced (not skipped) so the run still produces a checkpoint."""

    def poison_ema(trainer):
        """Make the live fp32 EMA genuinely non-finite while the model stays finite (sticky-NaN on a finite-loss run)."""
        if trainer.ema is not None:
            next(iter(trainer.ema.ema.parameters())).data[0] = float("inf")

    overrides = {"data": "coco8.yaml", "model": "yolo26n.yaml", "imgsz": 32, "epochs": 2}
    trainer = detect.DetectionTrainer(overrides=overrides)
    trainer.add_callback("on_train_epoch_end", poison_ema)
    trainer.train()
    assert trainer.last.exists(), "no checkpoint saved when the EMA went non-finite on a finite model"
    model, _ = load_checkpoint(trainer.last)
    assert all(torch.isfinite(v).all() for v in model.state_dict().values() if isinstance(v, torch.Tensor)), (
        "saved checkpoint contains NaN/Inf"
    )


def test_checkpoint_nonfinite_ema_and_model_sanitized():
    """Test a tensor non-finite in both EMA and model is sanitized (not skipped) so the run still produces a checkpoint."""

    def poison_ema_and_model(trainer):
        """Force the first parameter non-finite in both the live EMA and the model (finite-loss sticky-NaN)."""
        if trainer.ema is not None:
            next(iter(trainer.ema.ema.parameters())).data[0] = float("inf")
            next(iter(unwrap_model(trainer.model).parameters())).data[0] = float("nan")

    overrides = {"data": "coco8.yaml", "model": "yolo26n.yaml", "imgsz": 32, "epochs": 1}
    trainer = detect.DetectionTrainer(overrides=overrides)
    trainer.add_callback("on_train_epoch_end", poison_ema_and_model)
    trainer.train()
    assert trainer.last.exists(), "no checkpoint saved when a tensor went non-finite in both EMA and model"
    model, _ = load_checkpoint(trainer.last)
    assert all(torch.isfinite(v).all() for v in model.state_dict().values() if isinstance(v, torch.Tensor)), (
        "saved checkpoint contains NaN/Inf"
    )


def test_train_multi_custom_trainer_metrics_and_failure_keys(monkeypatch, tmp_path):
    """Test custom multi-dataset runs keep memory metrics and unique failure keys."""
    model = YOLO(MODEL)
    calls = 0

    class FakeTrainer:
        def __init__(self, overrides=None, _callbacks=None):
            pass

        def get_model(self, cfg=None, weights=None, verbose=True):
            return model.model

        def train(self):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("failed repeated dataset")
            self.validator = SimpleNamespace(metrics=SimpleNamespace(results_dict={"fitness": 1.0}))

    monkeypatch.setattr("ultralytics.engine.model.checks.check_pip_update_available", lambda: None)
    results = model.train(
        data=["coco8.yaml", "coco8.yaml"],
        project=tmp_path,
        plots=False,
        save=False,
        trainer=FakeTrainer,
    )

    assert model.trainer.trainer is FakeTrainer
    assert results == {"coco8": {"fitness": 1.0}, "coco8-2": None}


@pytest.mark.parametrize("pretrained,uses_weights", [(True, True), (False, False), (MODEL, True)])
def test_setup_model_respects_pretrained_arg_for_pt_models(monkeypatch, pretrained, uses_weights):
    """Test .pt models use checkpoint config while respecting the pretrained argument."""
    captured = {}
    checkpoint_model = SimpleNamespace(yaml={"nc": 80})
    trainer = object.__new__(BaseTrainer)
    trainer.model = "yolo26n.pt"
    trainer.args = SimpleNamespace(pretrained=pretrained)
    trainer.resume = False

    def fake_get_model(cfg=None, weights=None, verbose=True):
        captured["cfg"] = cfg
        captured["weights"] = weights
        return SimpleNamespace()

    trainer.get_model = fake_get_model
    monkeypatch.setattr(
        "ultralytics.engine.trainer.load_checkpoint", lambda path: (checkpoint_model, {"checkpoint": True})
    )

    trainer.setup_model()

    assert captured["cfg"] == checkpoint_model.yaml, "Checkpoint config was not used"
    assert captured["weights"] is (checkpoint_model if uses_weights else None), "Unexpected weights loaded"


def test_exporter_output_dir_preserves_earlier_suffix(monkeypatch, tmp_path):
    """Ensure Exporter output directory names only replace the trailing suffix, not earlier path occurrences."""
    import os
    from types import ModuleType

    import ultralytics.engine.exporter as exporter_mod

    parent = tmp_path / "models.pt"
    parent.mkdir()
    weights = parent / "weights.pt.bak.pt"

    exporter = object.__new__(Exporter)
    exporter.file = weights
    exporter.model = SimpleNamespace(names={0: "person"}, task="detect")
    exporter.im = torch.zeros(1, 3, 32, 32)
    exporter.pretty_name = "YOLO26n"
    exporter.metadata = {"head": "Detect"}
    exporter.device = torch.device("cpu")
    exporter.args = SimpleNamespace(
        quantize=None,
        nms=False,
        dynamic=False,
        device="cpu",
        iou=0.7,
        conf=0.25,
        max_det=300,
        format="saved_model",
        data=None,
        opset=None,
        simplify=False,
        name=None,
        batch=1,
    )
    exporter.export_onnx = lambda: str(weights.with_suffix(".onnx"))

    monkeypatch.setattr(exporter_mod, "file_size", lambda *a, **kw: 1.0)
    monkeypatch.setattr(exporter_mod, "check_requirements", lambda *a, **kw: None)
    monkeypatch.setattr(exporter_mod, "TORCH_2_1", True)
    monkeypatch.setattr(exporter_mod, "TORCH_2_9", True)
    monkeypatch.setattr(exporter_mod, "MACOS", False)
    monkeypatch.setattr(exporter_mod, "LINUX", True)
    monkeypatch.setattr(exporter_mod, "IS_PYTHON_MINIMUM_3_10", True)
    monkeypatch.setattr(exporter_mod, "IS_PYTHON_MINIMUM_3_13", False)

    saved = {}

    def stub_module(name, **attrs):
        mod = ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        monkeypatch.setitem(sys.modules, name, mod)

    def fake_ov_save(ov_model, file, **kw):
        saved["openvino_xml"] = file
        Path(file).parent.mkdir(parents=True, exist_ok=True)

    def fake_saved_model(f_onnx, f, **kw):
        saved["saved_model"] = f
        f.mkdir(parents=True, exist_ok=True)

    stub_module("openvino", save_model=fake_ov_save)
    stub_module(
        "ultralytics.utils.export.openvino",
        torch2openvino=lambda **kw: SimpleNamespace(set_rt_info=lambda *a, **kw: None),
    )
    stub_module("ultralytics.utils.export.paddle", torch2paddle=lambda **kw: kw["output_dir"])
    stub_module("ultralytics.utils.export.ncnn", torch2ncnn=lambda **kw: kw["output_dir"])
    stub_module("ultralytics.utils.export.tensorflow", onnx2saved_model=fake_saved_model)
    stub_module("ultralytics.utils.export.executorch", torch2executorch=lambda **kw: kw["output_dir"])
    stub_module("ultralytics.utils.export.rknn", onnx2rknn=lambda **kw: kw["output_dir"])
    stub_module("ultralytics.utils.export.imx", torch2imx=lambda **kw: kw["output_dir"])

    ov_out = exporter.export_openvino()
    assert ov_out == f"{parent / 'weights.pt.bak_openvino_model'}{os.sep}"
    assert saved["openvino_xml"] == str(parent / "weights.pt.bak_openvino_model" / "weights.pt.bak.xml")
    assert exporter.export_paddle() == f"{parent / 'weights.pt.bak_paddle_model'}{os.sep}"
    assert exporter.export_ncnn() == f"{parent / 'weights.pt.bak_ncnn_model'}/"
    sm_out, _ = exporter.export_saved_model()
    assert saved["saved_model"] == parent / "weights.pt.bak_saved_model"
    assert isinstance(saved["saved_model"], Path)
    assert sm_out == str(parent / "weights.pt.bak_saved_model")
    assert exporter.export_executorch() == f"{parent / 'weights.pt.bak_executorch_model'}/"
    rknn_out = exporter.export_rknn()
    assert rknn_out == parent / "weights.pt.bak_rknn_model"
    assert isinstance(rknn_out, Path)
    assert exporter.export_imx() == f"{parent / 'weights.pt.bak_imx_model'}/"
