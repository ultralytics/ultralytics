# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from copy import copy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from ultralytics.data.dataset import YOLODataset
from ultralytics.data.utils import get_split_fraction
from ultralytics.nn.modules import HabitatHead
from ultralytics.nn.tasks import RGBMSDetectionModel
from ultralytics.utils import DEFAULT_CFG, RANK, colorstr
from ultralytics.utils.torch_utils import unwrap_model

from .train import DetectionTrainer
from .val import DetectionValidator

CLUSTER = 1000  # cluster ids ride through augmentation as cls + CLUSTER * (cluster + 1)


class RGBMSDataset(YOLODataset):
    """YOLO dataset that adds each image's habitat and each label's duplicate-cluster id from `data['meta']`.

    The meta JSON maps image stems to {"habitat": <name in data['habitats'] or index>, "clusters": [one id per label
    line, -1 for none]}. Mosaic and MixUp partners of a training sample are redrawn from the same habitat, so the
    habitat label holds for every tile, and with probability 0.5 from the other views of its duplicate clusters, so both
    views of a nest meet in one batch for MVC. Images missing from the meta get habitat -1 and no clusters.

    Attributes:
        habitat (np.ndarray): Habitat index of every image, -1 if unknown.
        clusters (list[np.ndarray]): Duplicate-cluster id of every label line of every image.
    """

    def __init__(self, *args, data: dict, **kwargs):
        """Initialize the dataset and load the habitat and cluster metadata."""
        super().__init__(*args, data=data, **kwargs)
        meta = {}
        if data.get("meta"):
            f = Path(data["meta"])
            meta = json.loads((f if f.is_absolute() else Path(data["path"]) / f).read_text())
        names = list(data.get("habitats", []))
        info = [meta.get(Path(f).stem, {}) for f in self.im_files]
        self.habitat = np.array(
            [names.index(m["habitat"]) if isinstance(m.get("habitat"), str) else m.get("habitat", -1) for m in info]
        )
        self.clusters = [np.array(m.get("clusters", []), dtype=np.float32) for m in info]
        self.by_habitat, self.by_cluster = defaultdict(list), defaultdict(list)
        for i, (h, c) in enumerate(zip(self.habitat, self.clusters)):
            self.by_habitat[h].append(i)
            for k in set(c[c >= 0].tolist()):
                self.by_cluster[k].append(i)
        self.anchor = None  # index of the sample being built, whose mix-transform partners get redrawn

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Return the transformed sample with decoded `cls`, per-label `cluster` and the image `habitat`."""
        self.anchor = index
        label = super().__getitem__(index)
        self.anchor = None
        cluster = torch.div(label["cls"], CLUSTER, rounding_mode="floor") - 1
        label["cls"] = label["cls"] - (cluster + 1) * CLUSTER
        label["cluster"], label["habitat"] = cluster, int(self.habitat[index])
        return label

    def get_image_and_label(self, index: int) -> dict[str, Any]:
        """Load a sample, redrawing mix-transform partners, and encode its cluster ids into `cls`."""
        if self.augment and self.anchor is not None and index != self.anchor:
            index = self.partner(self.anchor)
        label = super().get_image_and_label(index)
        c = self.clusters[index]
        if len(c) == len(label["cls"]):  # labels filtered by `classes` lose their cluster ids
            label["cls"] = label["cls"] + CLUSTER * (c[:, None] + 1)
        return label

    def partner(self, i: int) -> int:
        """Return another view of a duplicate cluster of image i with probability 0.5, else an image of its habitat."""
        c = self.clusters[i]
        views = [j for k in set(c[c >= 0].tolist()) for j in self.by_cluster[k] if j != i]
        if views and random.random() < 0.5:
            return random.choice(views)
        return random.choice(self.by_habitat[self.habitat[i]]) if self.habitat[i] >= 0 else random.randrange(len(self))

    @staticmethod
    def collate_fn(batch: list[dict]) -> dict:
        """Collate samples, concatenating `cluster` and stacking `habitat`."""
        new_batch = YOLODataset.collate_fn(batch)
        new_batch["cluster"] = torch.cat(new_batch["cluster"], 0)
        new_batch["habitat"] = torch.tensor(new_batch["habitat"])
        return new_batch


def build_rgbms_dataset(cfg, img_path: str, batch: int | None, data: dict, mode: str, stride: int) -> RGBMSDataset:
    """Build an RGBMSDataset with the augmentation and padding of `mode`, like build_yolo_dataset."""
    return RGBMSDataset(
        img_path=img_path,
        imgsz=cfg.imgsz,
        batch_size=batch,
        augment=mode == "train",
        hyp=cfg,
        rect=cfg.rect or mode == "val",
        cache=cfg.cache or None,
        single_cls=cfg.single_cls or False,
        stride=stride,
        pad=0.0 if mode == "train" else 0.5,
        prefix=colorstr(f"{mode}: "),
        task=cfg.task,
        classes=cfg.classes,
        data=data,
        fraction=get_split_fraction(cfg.fraction, "train" if mode == "train" else cfg.split),
    )


def true_habitat_heads(model) -> list[HabitatHead]:
    """Return the HabitatHead layers built with `use_gt` of a model or its PyTorch AutoBackend; none for other formats."""
    m = getattr(model, "model", None)
    return [h for h in m.modules() if isinstance(h, HabitatHead) and h.use_gt] if isinstance(m, torch.nn.Module) else []


class RGBMSValidator(DetectionValidator):
    """Detection validator on RGBMSDataset that feeds the true habitat to HabitatHead layers built with `use_gt`.

    Examples:
        >>> from ultralytics.models.yolo.detect import RGBMSValidator
        >>> validator = RGBMSValidator(args={"model": "best.pt", "data": "fireant-rgbms.yaml", "imgsz": 1280})
        >>> validator()
    """

    def build_dataset(self, img_path: str, mode: str = "val", batch: int | None = None) -> RGBMSDataset:
        """Build an RGBMSDataset for validation."""
        return build_rgbms_dataset(self.args, img_path, batch, self.data, mode, self.stride)

    def init_metrics(self, model: torch.nn.Module) -> None:
        """Initialize metrics and find the habitat heads that receive the true habitat."""
        super().init_metrics(model)
        self.habitat_heads = true_habitat_heads(model)

    def preprocess(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Preprocess the batch and set the true habitat for the coming forward."""
        batch = super().preprocess(batch)
        for h in self.habitat_heads:
            h.gt = batch["habitat"]
        return batch


class RGBMSTrainer(DetectionTrainer):
    """Trainer for the RGB-multispectral fire-ant nest detector (yolo11-rgbms.yaml).

    Besides a standard detection dataset the data YAML holds:
        channels (int): 7, the [R, G, B, G_ms, R_ms, RE, NIR] TIFF bands on the RGB grid.
        margins (dict[int, float]): CPCL margin m_c of each confuser ROI class; all other classes are detected.
        habitats (list[str]): Habitat names, the HabitatHead classes.
        meta (str): JSON with the habitat and duplicate-cluster ids of each image, see RGBMSDataset.

    Examples:
        >>> from ultralytics.models.yolo.detect import RGBMSTrainer
        >>> trainer = RGBMSTrainer(
        ...     overrides={"model": "yolo11s-rgbms.yaml", "data": "fireant-rgbms.yaml", "imgsz": 1280}
        ... )
        >>> trainer.train()
    """

    def __init__(self, cfg=DEFAULT_CFG, overrides: dict[str, Any] | None = None, _callbacks: dict | None = None):
        """Initialize the trainer and split the dataset classes into detection and confuser classes."""
        super().__init__(cfg, overrides, _callbacks)
        margins = {int(k): float(v) for k, v in (self.data.get("margins") or {}).items()}
        self.det_nc = len(self.data["names"]) - len(margins)
        if sorted(margins) != list(range(self.det_nc, len(self.data["names"]))):
            raise ValueError(f"'margins' must cover the last dataset classes, got {sorted(margins)}")
        self.margins = torch.tensor([margins[k] for k in sorted(margins)])

    def build_dataset(self, img_path: str, mode: str = "train", batch: int | None = None):
        """Build an RGBMSDataset; validation keeps only detection-class labels, like standalone val does."""
        stride = max(int(unwrap_model(self.model).stride.max()), 32)
        dataset = build_rgbms_dataset(self.args, img_path, batch, self.data, mode, stride)
        if mode != "train":
            dataset.update_labels(list(range(self.det_nc)))
        return dataset

    def get_model(self, cfg: str | dict | None = None, weights: torch.nn.Module | None = None, verbose: bool = True):
        """Return an RGBMSDetectionModel that detects only the detection classes."""
        model = RGBMSDetectionModel(cfg, nc=self.det_nc, ch=self.data["channels"], verbose=verbose and RANK == -1)
        if weights:
            model.load(weights)
        return model

    def set_model_attributes(self):
        """Attach detection class names, hyperparameters and CPCL margins to the model."""
        self.model.nc = self.det_nc
        self.model.names = {i: self.data["names"][i] for i in range(self.det_nc)}
        self.model.args = self.args
        self.model.margins = self.margins

    def get_class_counts(self):
        """Return per-class instance counts of the detection classes."""
        return super().get_class_counts()[: self.det_nc]

    def set_class_weights(self):
        """Set detection class weights and the inverse-frequency habitat weights of the HSVD cross-entropy."""
        super().set_class_weights()
        h = self.train_loader.dataset.habitat
        counts = np.bincount(h[h >= 0], minlength=len(self.data.get("habitats", [])))
        if counts.any():
            w = np.where(counts > 0, 1 / np.maximum(counts, 1), 0.0)
            unwrap_model(self.model).habitat_weights = torch.tensor(w / w[counts > 0].mean(), dtype=torch.float32)

    def preprocess_batch(self, batch: dict) -> dict:
        """Preprocess the batch, attach the epoch for the adversarial warmup and set the true habitat if used."""
        batch = super().preprocess_batch(batch)
        batch["epoch"] = self.epoch
        for h in true_habitat_heads(unwrap_model(self.model)):
            h.gt = batch["habitat"]
        return batch

    def get_validator(self):
        """Return an RGBMSValidator."""
        return RGBMSValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks)


def solar_azimuth(t: datetime, lat: float, lon: float) -> float:
    """Return the solar azimuth in degrees clockwise from north at time t (naive times are UTC) and latitude/longitude.

    Uses the NOAA low-accuracy equations, good to about 1 degree, enough for the SDR relief direction.

    Examples:
        >>> round(solar_azimuth(datetime(2024, 12, 21, 4, 0), 40.0, 116.4))  # Beijing, 12:00 CST, just before noon
        177
    """
    t = t.astimezone(timezone.utc) if t.tzinfo else t
    g = 2 * math.pi / 365 * (t.timetuple().tm_yday - 1 + (t.hour - 12) / 24)
    eqt = 229.18 * (
        0.000075
        + 0.001868 * math.cos(g)
        - 0.032077 * math.sin(g)
        - 0.014615 * math.cos(2 * g)
        - 0.040849 * math.sin(2 * g)
    )
    decl = (
        0.006918
        - 0.399912 * math.cos(g)
        + 0.070257 * math.sin(g)
        - 0.006758 * math.cos(2 * g)
        + 0.000907 * math.sin(2 * g)
        - 0.002697 * math.cos(3 * g)
        + 0.00148 * math.sin(3 * g)
    )
    ha = math.radians((t.hour * 60 + t.minute + t.second / 60 + eqt + 4 * lon) / 4 - 180)  # hour angle
    phi = math.radians(lat)
    zen = math.acos(math.sin(phi) * math.sin(decl) + math.cos(phi) * math.cos(decl) * math.cos(ha))
    az = math.degrees(
        math.acos(
            max(-1.0, min(1.0, (math.sin(decl) - math.sin(phi) * math.cos(zen)) / (math.cos(phi) * math.sin(zen))))
        )
    )
    return (360 - az) % 360 if ha > 0 else az


def add_sdr_band(
    src: str | Path, dst: str | Path, theta: float, bands: list[int] = (0, 1, 2), sigma: float = 2.0
) -> None:
    """Append the SDR sun-direction relief band to a multi-page TIFF.

    The band is the directional derivative u·∇L of the smoothed mean brightness L of `bands` along the sun direction u,
    so raised nests show their sunlit-bright / shaded-dark antisymmetry. It is centered on mid-grey and scaled by 3
    robust standard deviations to the input dtype. Feed it to WTE through `extra` and raise `channels` in the data YAML
    by one.

    Args:
        src (str | Path): Input multi-page TIFF, one band per page.
        dst (str | Path): Output TIFF with the SDR band appended as the last page.
        theta (float): Sun direction in the image in degrees clockwise from image up, i.e. solar_azimuth() minus the
            gimbal yaw of the frame.
        bands (list[int]): Bands averaged into the brightness L.
        sigma (float): Gaussian smoothing of L in pixels before the gradient.
    """
    ok, pages = cv2.imreadmulti(str(src), flags=cv2.IMREAD_UNCHANGED)
    if not ok:
        raise FileNotFoundError(f"Cannot read TIFF '{src}'")
    L = cv2.GaussianBlur(np.mean([pages[i].astype(np.float32) for i in bands], 0), (0, 0), sigma)
    t = math.radians(theta)
    d = math.sin(t) * cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3) - math.cos(t) * cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    mad = np.median(np.abs(d - np.median(d))) * 1.4826 + 1e-6
    top = np.iinfo(pages[0].dtype).max if np.issubdtype(pages[0].dtype, np.integer) else 1.0
    sdr = ((np.clip(d / (3 * mad), -1, 1) + 1) / 2 * top).astype(pages[0].dtype)
    cv2.imwritemulti(str(dst), [*pages, sdr])
