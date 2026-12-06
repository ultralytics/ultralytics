# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torchvision.transforms as T
from PIL import Image

from ultralytics.cfg import get_cfg
from ultralytics.data.augment import ClassifyLetterBox, classify_augmentations, classify_transforms
from ultralytics.data.dataset import ClassificationDataset
from ultralytics.engine.model import Model
from ultralytics.engine.predictor import BasePredictor
from ultralytics.models.yolo.classify.predict import ClassificationPredictor


def _edge_image(height=64, width=128):
    """Create an RGB image with class-relevant markers at opposite borders."""
    image = np.zeros((height, width, 3), dtype=np.uint8)
    if width > height:
        image[:, :8, 0] = 255
        image[:, -8:, 1] = 255
    else:
        image[:8, :, 0] = 255
        image[-8:, :, 1] = 255
    return Image.fromarray(image)


@pytest.mark.parametrize("shape", [(64, 128), (128, 64)])
def test_classify_full_frame_preserves_rectangular_edges(shape):
    """Letterboxing retains markers removed by the default center crop."""
    image = _edge_image(*shape)
    cropped = classify_transforms(64)(image)
    full_frame = classify_transforms(64, full_frame=True)(image)

    assert cropped.shape == full_frame.shape == (3, 64, 64)
    assert cropped[:2].amax().item() == 0  # default classification still crops the image
    assert full_frame[0].amax().item() > 0.8
    assert full_frame[1].amax().item() > 0.8


def test_classify_full_frame_training_keeps_edges():
    """Full-frame training replaces RandomResizedCrop but retains other augmentations."""
    augmentations = classify_augmentations(
        size=64,
        hflip=0.0,
        vflip=0.0,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
        erasing=0.0,
        full_frame=True,
    )
    assert isinstance(augmentations.transforms[0], ClassifyLetterBox)
    image = augmentations(_edge_image())
    assert image.shape == (3, 64, 64)
    assert image[0].amax().item() > 0.8
    assert image[1].amax().item() > 0.8
    assert isinstance(classify_augmentations(size=64).transforms[0], T.RandomResizedCrop)


def test_classify_letterbox_accepts_pil_without_changing_ndarray_behavior():
    """Both dataset PIL images and existing NumPy callers can use ClassifyLetterBox."""
    letterbox = ClassifyLetterBox(64)
    image = _edge_image()
    pil_result = letterbox(image)
    array_result = letterbox(np.asarray(image))
    assert isinstance(pil_result, Image.Image)
    assert isinstance(array_result, np.ndarray)
    assert np.array_equal(np.asarray(pil_result), array_result)
    assert array_result.shape == (64, 64, 3)


@pytest.mark.parametrize("augment", [False, True])
def test_classification_dataset_full_frame(tmp_path, augment):
    """ClassificationDataset uses the option in both training and validation."""
    root = tmp_path / "dataset" / "defect"
    root.mkdir(parents=True)
    _edge_image().save(root / "sample.png")
    args = get_cfg(
        overrides={
            "imgsz": 64,
            "classify_full_frame": True,
            "auto_augment": None,
            "erasing": 0.0,
            "hsv_h": 0.0,
            "hsv_s": 0.0,
            "hsv_v": 0.0,
            "fliplr": 0.0,
            "flipud": 0.0,
        }
    )
    dataset = ClassificationDataset(root.parent, args, augment=augment)
    assert isinstance(dataset.torch_transforms.transforms[0], ClassifyLetterBox)
    output = dataset[0]["img"]
    assert output.shape == (3, 64, 64)
    assert output[0].amax().item() > 0.8
    assert output[1].amax().item() > 0.8


def test_predictor_rebuilds_transforms_for_mode_override_and_imgsz(monkeypatch, tmp_path):
    """Explicit False overrides a saved True, and a new image size rebuilds letterboxing."""
    monkeypatch.setattr(BasePredictor, "setup_source", lambda self, source: None)
    saved_transforms = classify_transforms(64, full_frame=True)
    predictor = ClassificationPredictor(overrides={"classify_full_frame": True, "project": str(tmp_path)})
    predictor.model = SimpleNamespace(
        model=SimpleNamespace(transforms=saved_transforms),
        format="pt",
        channels=3,
    )
    predictor.imgsz = (64, 64)
    predictor.setup_source(None)
    assert predictor.transforms is saved_transforms

    predictor.args.classify_full_frame = False
    predictor.setup_source(None)
    assert isinstance(predictor.transforms.transforms[0], T.Resize)
    assert predictor.transforms is not saved_transforms

    predictor.args.classify_full_frame = True
    predictor.imgsz = (96, 96)
    predictor.setup_source(None)
    assert predictor.transforms is not saved_transforms
    assert isinstance(predictor.transforms.transforms[0], ClassifyLetterBox)
    assert predictor.transforms.transforms[0].h == predictor.transforms.transforms[0].w == 96


def test_full_frame_survives_checkpoint_argument_filtering():
    """Loading older checkpoints defaults to False, while new ones retain the saved mode."""
    assert Model._reset_ckpt_args({"task": "classify", "classify_full_frame": True}) == {
        "task": "classify",
        "classify_full_frame": True,
    }
    assert "classify_full_frame" not in Model._reset_ckpt_args({"task": "classify"})
    assert get_cfg(overrides={"classify_full_frame": False}).classify_full_frame is False


@pytest.mark.parametrize("builder", [classify_transforms, classify_augmentations])
@pytest.mark.parametrize(
    ("name", "mode"),
    [("NEAREST", cv2.INTER_NEAREST), ("BILINEAR", cv2.INTER_LINEAR), ("BICUBIC", cv2.INTER_CUBIC)],
)
def test_full_frame_interpolation(builder, name, mode):
    """Full-frame resizing honors the interpolation requested by either builder."""
    image = np.random.default_rng(0).integers(0, 256, (37, 83, 3), dtype=np.uint8)
    transform = builder(size=64, full_frame=True, interpolation=name).transforms[0]
    expected = cv2.resize(image, (64, round(37 * 64 / 83)), interpolation=mode)
    output = np.asarray(transform(Image.fromarray(image)))
    top = round((64 - expected.shape[0]) / 2 - 0.1)
    assert np.array_equal(output[top : top + expected.shape[0]], expected)


def test_predictor_preserves_nested_custom_letterbox(monkeypatch, tmp_path):
    """Reuse the documented custom pipeline when no mode override is requested."""
    monkeypatch.setattr(BasePredictor, "setup_source", lambda self, source: None)
    letterbox = T.Compose([np.asarray, ClassifyLetterBox(64), T.ToPILImage()])
    saved_transforms = T.Compose([letterbox, T.ToTensor()])
    predictor = ClassificationPredictor(overrides={"project": str(tmp_path)})
    predictor.model = SimpleNamespace(
        model=SimpleNamespace(transforms=saved_transforms),
        format="pt",
        channels=3,
    )
    predictor.imgsz = (64, 64)
    predictor.setup_source(None)
    assert predictor.transforms is saved_transforms
    output = predictor.transforms(_edge_image())
    assert output.shape == (3, 64, 64)
    assert output[0].amax().item() > 0.8
    assert output[1].amax().item() > 0.8

    predictor.args.classify_full_frame = True
    predictor.setup_source(None)
    assert predictor.transforms is not saved_transforms
    assert isinstance(predictor.transforms.transforms[0], ClassifyLetterBox)
