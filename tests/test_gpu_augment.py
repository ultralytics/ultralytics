# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Parity of the GPU training augmentation (``gpu_aug=True``) with the CPU ``v8_transforms`` stages.

Every stage replays the parameters the CPU transform drew and must reproduce its pixels exactly (warps: with OpenCV 4.x;
OpenCV 5 interpolates in float32, so there the mean difference must stay below one level) and its boxes to float32
rounding. The tests run on CPU tensors (torch reference path) and, when CUDA is available, on the GPU (Triton path).
"""

import random
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from tests import CUDA_IS_AVAILABLE
from ultralytics.cfg import get_cfg
from ultralytics.data.augment import Format, MixUp, Mosaic, RandomFlip, RandomHSV, RandomPerspective
from ultralytics.data.build import build_yolo_dataset
from ultralytics.data.gpu_augment import (
    GPUAugDataset,
    GPUAugment,
    check_gpu_aug_args,
    mixup,
    mosaic,
    perspective,
    photometric,
)
from ultralytics.data.gpu_augment.contract import Boxes, MixupParams, MosaicParams, PerspectiveParams, PhotometricParams
from ultralytics.data.utils import check_det_dataset
from ultralytics.utils.checks import check_version
from ultralytics.utils.instance import Instances
from ultralytics.utils.torch_utils import TORCH_2_0

pytestmark = pytest.mark.skipif(not TORCH_2_0, reason="gpu_aug requires torch>=2.0")
DEVICES = ["cpu", "cuda"] if CUDA_IS_AVAILABLE else ["cpu"]
# OpenCV 5 interpolates warps in float32 instead of OpenCV 4's 1/32-px fixed point
OPENCV_5 = check_version(cv2.__version__, "5.0.0")
S = 64  # imgsz


class _Dataset:
    """Stand-in for ``YOLODataset``: random BGR images with a long side of ``S`` and random boxes."""

    cache = None

    def __init__(self, n: int = 6, seed: int = 0):
        """Create ``n`` square, landscape and portrait images with 1-5 boxes each."""
        rng = np.random.default_rng(seed)
        self.items = []
        for i in range(n):
            hw = (S, S - 16 * (i % 3))[:: 1 if i % 2 else -1]
            k = int(rng.integers(1, 6))
            xywh = np.concatenate([rng.uniform(0.2, 0.8, (k, 2)), rng.uniform(0.05, 0.5, (k, 2))], 1)
            cls = rng.integers(0, 3, (k, 1)).astype(np.float32)
            self.items.append((rng.integers(0, 256, (*hw, 3), dtype=np.uint8), cls, xywh.astype(np.float32)))
        self.buffer = list(range(n))

    def __len__(self) -> int:
        """Return the number of images."""
        return len(self.items)

    def get_image_and_label(self, i: int) -> dict:
        """Return a fresh label dict of image ``i``, as ``BaseDataset.get_image_and_label`` does."""
        img, cls, xywh = self.items[i]
        return {
            "img": img.copy(),
            "cls": cls.copy(),
            "instances": Instances(xywh.copy(), bbox_format="xywh", normalized=True),
            "im_file": str(i),
            "ori_shape": img.shape[:2],
            "resized_shape": img.shape[:2],
            "index": i,
        }

    def ring(self, device: str) -> mosaic.RingBuffer:
        """Return a ring buffer holding image ``i`` in slot ``i``."""
        ring = mosaic.RingBuffer(len(self) + 1, len(self), S, torch.device(device))
        for img, cls, xywh in self.items:
            ring.push(torch.from_numpy(img).to(device), cls, xywh)
        return ring


def _hyp(p: float, scale=0.5) -> SimpleNamespace:
    return SimpleNamespace(degrees=10.0, translate=0.1, scale=scale, shear=5.0, perspective=p)


def _affine(hyp: SimpleNamespace) -> RandomPerspective:
    keys = ("degrees", "translate", "scale", "shear", "perspective")
    return RandomPerspective(**{k: getattr(hyp, k) for k in keys}, size=(S, S))


def _check(img, boxes, cpu):
    """Compare warped images (bit for bit with OpenCV 4.x, mean difference below one level with OpenCV 5) and the
    surviving boxes (to float32 rounding) with the CPU results.
    """
    for i, labels in enumerate(cpu):
        diff = (img[i].cpu().int() - torch.from_numpy(labels["img"]).permute(2, 0, 1).int()).abs()
        assert diff.float().mean() < 1 if OPENCV_5 else diff.max() == 0
        keep = boxes.valid & (boxes.owner == i)
        torch.testing.assert_close(boxes.xyxy[keep], torch.from_numpy(labels["instances"].bboxes), rtol=0, atol=1e-3)
        torch.testing.assert_close(boxes.cls[keep], torch.from_numpy(labels["cls"]).view(-1))


@pytest.mark.parametrize("scale", [0.5, (0.6, 1.2)])
def test_perspective_matrix(scale):
    """The GPU matrix equals RandomPerspective's for the same random draws."""
    hyp = _hyp(0.001, scale)
    img = np.zeros((48, S, 3), np.uint8)
    random.seed(0)
    params = _affine(hyp).get_params({"img": img})
    random.seed(0)
    draws = [random.uniform(a, b) for a, b in zip(*perspective.draw_bounds(hyp))]
    np.testing.assert_array_equal(perspective.build_matrix(draws, img.shape[:2], (S, S)), params["M"])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("p", [0.0, 0.001])
def test_perspective(device, p):
    """RandomPerspective of whole images of mixed sizes (the close_mosaic phase)."""
    ds, rp = _Dataset(), _affine(_hyp(p))
    ring, cpu, params = ds.ring(device), [], []
    random.seed(0)
    for i in range(len(ds)):
        labels = ds.get_image_and_label(i)
        params.append(rp.get_params(labels))
        cpu.append(rp.apply_instances(rp.apply_image(labels, params[-1]), params[-1]))
    pp = PerspectiveParams(
        M=torch.from_numpy(np.stack([x["M"] for x in params])), scale=torch.tensor([x["scale"] for x in params])
    )
    rows = list(range(len(ds)))
    hw = [ring.hw[i] for i in rows]
    img = perspective.warp(ring.images, pp, (S, S), rows, hw, affine=not p)
    boxes = perspective.boxes_from_labels([ring.labels[i] for i in rows], hw)
    _check(img, perspective.transform_boxes(boxes, pp, (S, S), affine=not p), cpu)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("p", [0.0, 0.001])
def test_mosaic_perspective(device, p):
    """Mosaic4 of mixed-size tiles followed by RandomPerspective, warped straight from the ring."""
    ds, rp = _Dataset(), _affine(_hyp(p))
    ring, mosaic4 = ds.ring(device), Mosaic(ds, imgsz=S)
    cpu, slots, centers, params = [], [], [], []
    random.seed(0)
    for i in range(len(ds)):
        labels = ds.get_image_and_label(i)
        layout = mosaic4.get_params(labels)
        labels = mosaic4.apply_instances(mosaic4.apply_image(labels, layout), layout)
        params.append(rp.get_params(labels))
        cpu.append(rp.apply_instances(rp.apply_image(labels, params[-1]), params[-1]))
        slots.append([x["labels_patch"]["index"] for x in layout["layout"]])
        centers.append((layout["layout"][0]["y2a"], layout["layout"][0]["x2a"]))  # tile 0 ends at (yc, xc)
    mp = MosaicParams(
        slots=torch.tensor(slots),
        center=torch.tensor(centers),
        hw=torch.tensor([[ring.hw[s] for s in row] for row in slots]),
    )
    pp = PerspectiveParams(
        M=torch.from_numpy(np.stack([x["M"] for x in params])), scale=torch.tensor([x["scale"] for x in params])
    )
    img = perspective.warp_mosaic(ring.images, mp, pp, S, affine=not p)
    _check(img, perspective.transform_boxes(mosaic.boxes(ring.labels, mp, S), pp, (S, S), affine=not p), cpu)


@pytest.mark.parametrize("device", DEVICES)
def test_mixup(device):
    """MixUp blends the partner into its main image only and lists the partner's boxes after the main's."""
    rng = np.random.default_rng(0)
    imgs = rng.integers(0, 256, (3, S, S, 3), dtype=np.uint8)  # two mains, one partner
    r = 0.4321
    cpu = MixUp(None).apply_image({"img": imgs[1].copy(), "mix_labels": [{"img": imgs[2]}]}, {"r": r})["img"]
    img = torch.from_numpy(imgs).permute(0, 3, 1, 2).contiguous().to(device)
    xyxy = torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], device=device)
    main = Boxes(xyxy, torch.tensor([0.0, 1.0], device=device), torch.tensor([0, 1], device=device), xyxy[:, 0] > 0)
    part = Boxes(xyxy[:1] + 10, torch.tensor([2.0], device=device), torch.tensor([0], device=device), xyxy[:1, 0] > 0)
    mp = MixupParams(owner=torch.tensor([1]), r=torch.tensor([r], dtype=torch.float64))
    out, boxes = mixup.apply(img[:2], main, img[2:], part, mp)
    assert torch.equal(out[0].cpu(), torch.from_numpy(imgs[0]).permute(2, 0, 1))
    assert torch.equal(out[1].cpu(), torch.from_numpy(cpu).permute(2, 0, 1))
    assert boxes.owner.tolist() == [0, 1, 1] and boxes.cls.tolist() == [0.0, 1.0, 2.0]


@pytest.mark.parametrize("device", DEVICES)
def test_photometric(device):
    """RandomHSV, vertical and horizontal RandomFlip and Format (with and without the BGR -> RGB swap).

    The kernel reproduces OpenCV's x86-64 SIMD HSV -> BGR conversion (fused multiply-add, truncation) bit for bit; ARM
    builds of OpenCV skip the fused multiply-add and differ by one level on ~0.02% of values. Rows are a multiple of 64
    pixels wide, as training images are, because OpenCV converts the remainder of other widths with a scalar path that
    rounds instead.
    """
    rng = np.random.default_rng(0)
    n, h, w = 4, 40, 64
    imgs = rng.integers(0, 256, (n, h, w, 3), dtype=np.uint8)
    x1y1 = rng.uniform(0, 0.5, (n, 2)) * (w, h)
    xyxy = np.concatenate([x1y1, x1y1 + rng.uniform(2, h / 2, (n, 2))], 1).astype(np.float32)
    lr, ud, rgb = [True, False, True, False], [False, False, True, True], [True, True, False, True]
    gains, cpu = [], []
    for i in range(n):
        np.random.seed(i)
        gains.append(np.random.uniform(-1, 1, 3) * [0.015, 0.7, 0.4])  # the draw RandomHSV makes next
        np.random.seed(i)
        labels = {"img": imgs[i].copy(), "cls": np.zeros((1, 1), np.float32)}
        labels["instances"] = Instances(xyxy[i : i + 1].copy(), bbox_format="xyxy", normalized=False)
        labels = RandomHSV(0.015, 0.7, 0.4)(labels)
        labels = RandomFlip(p=float(ud[i]), direction="vertical")(labels)
        labels = RandomFlip(p=float(lr[i]), direction="horizontal")(labels)
        cpu.append(Format(bgr=0.0 if rgb[i] else 1.0)(labels))
    params = PhotometricParams(torch.tensor(np.array(gains)), torch.tensor(lr), torch.tensor(ud), torch.tensor(rgb))
    boxes = Boxes(
        torch.from_numpy(xyxy).to(device),
        torch.zeros(n, device=device),
        torch.arange(n, device=device),
        torch.ones(n, dtype=torch.bool, device=device),
    )
    out = photometric.apply(torch.from_numpy(imgs).permute(0, 3, 1, 2).contiguous().to(device), boxes, params)
    for i, labels in enumerate(cpu):
        diff = (out["img"][i].cpu().int() - labels["img"].int()).abs()
        assert diff.max() <= 1 and (diff > 0).float().mean() < 1e-3
        torch.testing.assert_close(out["bboxes"][i].cpu(), labels["bboxes"][0], rtol=0, atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_gpu_aug_pipeline(device):
    """GPUAugDataset batches through GPUAugment in both phases produce well-formed training batches."""
    cfg = get_cfg(overrides={"gpu_aug": True, "imgsz": 128, "mixup": 1.0, "flipud": 0.5, "bgr": 0.5})
    data = check_det_dataset("coco8.yaml")
    dataset = build_yolo_dataset(cfg, data["train"], batch=4, data=data, mode="train")
    assert isinstance(dataset, GPUAugDataset)
    aug = GPUAugment(cfg, cfg.imgsz, torch.device(device), dataset.ring_capacity, batch=4)
    for phase in ("mosaic", "close_mosaic"):
        if phase == "close_mosaic":
            dataset.close_mosaic(cfg)
        batch = dataset.collate_fn([dataset[i] for i in range(len(dataset))])
        assert batch["mosaic"] == (phase == "mosaic") and len(batch["mix_owner"]) == (4 if phase == "mosaic" else 0)
        out = aug(batch)
        assert out["img"].shape == (4, 3, 128, 128) and out["img"].dtype == torch.uint8
        n = len(out["bboxes"])
        assert n and out["cls"].shape == (n, 1) and out["batch_idx"].shape == (n,)
        assert ((0 <= out["bboxes"]) & (out["bboxes"] <= 1)).all() and (out["batch_idx"] < 4).all()


@pytest.mark.parametrize(
    "override", [{"cache": "ram"}, {"cache": True}, {"cutmix": 0.5}, {"rect": True}, {"task": "segment"}]
)
def test_check_gpu_aug_args(override):
    """Settings the GPU pipeline does not reproduce raise instead of silently changing the augmentation."""
    check_gpu_aug_args(get_cfg(overrides={"cache": "disk"}), torch.device("cuda"))  # disk cache keeps the buffer
    with pytest.raises(ValueError, match="gpu_aug=True does not support"):
        check_gpu_aug_args(get_cfg(overrides=override), torch.device("cuda"))
