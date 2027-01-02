# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import math
import random
from typing import Any

import numpy as np
import torch
from torch import nn

from ultralytics.data import build_dataloader, build_yolo_dataset
from ultralytics.engine.trainer import BaseTrainer
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import DEFAULT_CFG, LOCAL_RANK, LOGGER, RANK, colorstr
from ultralytics.utils.checks import check_imgsz
from ultralytics.utils.ops import mirror_classes
from ultralytics.utils.patches import override_configs
from ultralytics.utils.plotting import plot_images, plot_labels
from ultralytics.utils.torch_utils import BLOCKING_TRANSFER_DEVICES, torch_distributed_zero_first, unwrap_model

from .val import DetectionValidator


class DetectionTrainer(BaseTrainer):
    """A class extending the BaseTrainer class for training based on a detection model.

    This trainer specializes in object detection tasks, handling the specific requirements for training YOLO models for
    object detection including dataset building, data loading, preprocessing, and model configuration.

    Attributes:
        model (DetectionModel): The YOLO detection model being trained.
        data (dict): Dictionary containing dataset information including class names and number of classes.
        loss_names (tuple): Names of the loss components, derived from the loss dict returned by the criterion.

    Methods:
        build_dataset: Build YOLO dataset for training or validation.
        get_dataloader: Construct and return dataloader for the specified mode.
        preprocess_batch: Move a batch to the device, normalize images, and apply optional multi-scale resizing.
        set_model_attributes: Set model attributes based on dataset information.
        get_model: Return a YOLO detection model.
        get_validator: Return a validator for model evaluation.
        progress_string: Return a formatted string of training progress.
        plot_training_samples: Plot training samples with their annotations.
        plot_training_labels: Plot the class and bounding box label distributions of the training dataset.

    Examples:
        >>> from ultralytics.models.yolo.detect import DetectionTrainer
        >>> args = dict(model="yolo26n.pt", data="coco8.yaml", epochs=3)
        >>> trainer = DetectionTrainer(overrides=args)
        >>> trainer.train()
    """

    model_cls = DetectionModel
    validator_cls = DetectionValidator

    def build_dataset(self, img_path: str, mode: str = "train", batch: int | None = None):
        """Build YOLO Dataset for training or validation.

        Args:
            img_path (str): Path to the folder containing images.
            mode (str): 'train' mode or 'val' mode, users are able to customize different augmentations for each mode.
            batch (int, optional): Size of batches, this is for 'rect' mode.

        Returns:
            (Dataset): YOLO dataset object configured for the specified mode.
        """
        gs = max(int(unwrap_model(self.model).stride.max()), 32)
        return build_yolo_dataset(self.args, img_path, batch, self.data, mode=mode, rect=mode == "val", stride=gs)

    def auto_imgsz(self) -> int:
        """Return a training size that enlarges small objects, for `imgsz=-1`.

        The size grows with the square root of 94 pixels over the median object size at 640 pixels, which spends the
        extra compute on datasets with small objects only.

        Returns:
            (int): Training size, at least that of the pretrained model, above that at most 1024 and the median image
                size.
        """
        if self.args.task not in {"detect", "segment", "pose", "obb"}:  # semantic and depth trainers inherit this
            return super().auto_imgsz()
        imgsz = check_imgsz(getattr(self.model, "ckpt_imgsz", None) or DEFAULT_CFG.imgsz, stride=self.stride, max_dim=1)
        if self.args.tile or imgsz >= 1024:  # tiles keep the image resolution
            return imgsz
        with torch_distributed_zero_first(LOCAL_RANK), override_configs(self.args, {"cache": False, "imgsz": imgsz}):
            dataset = self.build_dataset(self.data["train"], batch=16)
        labels = [x for d in getattr(dataset, "datasets", [dataset]) for x in d.labels]
        sides = np.array([max(x["shape"]) for x in labels])
        wh = np.concatenate([x["bboxes"][:, 2:] * x["shape"][::-1] / max(x["shape"]) for x in labels])
        if len(size := wh.prod(1)[wh.all(1)] ** 0.5):
            size = 640 * (94 / (640 * np.median(size))) ** 0.5  # from the median object in pixels at 640
            imgsz = max(imgsz, round(min(size, 1024, np.median(sides)) / self.stride) * self.stride)
        LOGGER.info(f"{colorstr('AutoImgsz: ')}using imgsz={imgsz} for {len(wh)} objects in {len(labels)} images")
        return imgsz

    def get_dataloader(self, dataset_path: str, batch_size: int = 16, rank: int = 0, mode: str = "train"):
        """Construct and return dataloader for the specified mode.

        Args:
            dataset_path (str): Path to the dataset.
            batch_size (int): Number of images per batch.
            rank (int): Process rank for distributed training.
            mode (str): 'train' for training dataloader, 'val' for validation dataloader.

        Returns:
            (DataLoader): PyTorch dataloader object.
        """
        assert mode in {"train", "val"}, f"Mode must be 'train' or 'val', not {mode}."
        with torch_distributed_zero_first(rank):  # init dataset *.cache only once if DDP
            dataset = self.build_dataset(dataset_path, mode, batch_size)
        shuffle = mode == "train"
        if getattr(dataset, "rect", False) and shuffle and not np.all(dataset.batch_shapes == dataset.batch_shapes[0]):
            LOGGER.warning("'rect=True' is incompatible with DataLoader shuffle, setting shuffle=False")
            shuffle = False
        return build_dataloader(
            dataset,
            batch=batch_size,
            workers=self.args.workers if mode == "train" else self.args.workers * 2,
            shuffle=shuffle,
            rank=rank,
            drop_last=self.args.compile and mode == "train",
            device=self.device,
        )

    def preprocess_batch(self, batch: dict) -> dict:
        """Move a batch to the device, normalize images to [0, 1], and apply optional multi-scale resizing.

        Args:
            batch (dict): Dictionary containing batch data with 'img' tensor.

        Returns:
            (dict): Preprocessed batch with normalized images.
        """
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.to(self.device, non_blocking=self.device.type not in BLOCKING_TRANSFER_DEVICES)
        batch["img"] = batch["img"].float().div_(255)  # in place on the new float copy of the uint8 batch
        if self.args.multi_scale > 0.0:
            imgs = batch["img"]
            sz = (
                random.randrange(
                    max(self.stride, int(self.args.imgsz * (1.0 - self.args.multi_scale))),  # min imgsz
                    int(self.args.imgsz * (1.0 + self.args.multi_scale) + self.stride),  # max imgsz
                )
                // self.stride
                * self.stride
            )  # size
            sf = sz / max(imgs.shape[2:])  # scale factor
            if sf != 1:
                ns = [
                    math.ceil(x * sf / self.stride) * self.stride for x in imgs.shape[2:]
                ]  # new shape (stretched to gs-multiple)
                imgs = nn.functional.interpolate(imgs, size=ns, mode="bilinear", align_corners=False)
            batch["img"] = imgs
        return batch

    def set_model_attributes(self):
        """Set model attributes based on dataset information."""
        self.model.nc = self.data["nc"]  # attach number of classes to model
        self.model.names = self.data["names"]  # attach class names to model
        self.model.colors = self.data.get("colors")  # attach optional class colors to model
        self.model.args = self.args  # attach hyperparameters to model
        self.model.flip_cls = mirror_classes(self.data["names"], self.args.classes)  # for augment=True inference

    def set_model_names_for_load(self, model):
        """Set target dataset names before loading weights so cls heads can remap by name."""
        if getattr(self.args, "cls_remap", True) and self.data.get("names"):
            model.names = self.data["names"]
        return model

    def get_class_counts(self):
        """Return per-class instance counts from the training dataset labels."""
        labels = self.train_loader.dataset.labels
        labels = {lb.get("source_index", i): lb for i, lb in enumerate(labels)}  # count each tiled source once
        classes = np.concatenate([lb["cls"].flatten() for lb in labels.values()], 0)
        return np.bincount(classes.astype(int), minlength=self.data["nc"]).astype(np.float32)

    def get_model(self, cfg: str | dict | None = None, weights: torch.nn.Module | None = None, verbose: bool = True):
        """Return a YOLO model of `self.model_cls` initialized with `cfg` and optional `weights`.

        Args:
            cfg (str | dict, optional): Model configuration file path or dictionary.
            weights (torch.nn.Module, optional): Pretrained model whose weights are loaded into the new model.
            verbose (bool): Whether to display model information.

        Returns:
            (torch.nn.Module): Initialized YOLO model.
        """
        model = self.set_model_names_for_load(
            self.model_cls(cfg, nc=self.data["nc"], ch=self.data.get("channels", 3), verbose=verbose and RANK == -1)
        )
        if weights:
            model.load(weights)
        return model

    def _build_train_pipeline(self):
        """Build the training pipeline and align the default detection limit with observed dataset object counts."""
        super()._build_train_pipeline()
        if self.args.task in {"detect", "segment", "pose", "obb"}:
            datasets = {"train": self.train_loader.dataset, "val": self.test_loader.dataset}
            DetectionValidator._check_max_det(self.args, datasets)
            unwrap_model(self.model).set_head_attr(max_det=self.args.max_det)

    def plot_training_samples(self, batch: dict[str, Any], ni: int) -> None:
        """Plot training samples with their annotations.

        Args:
            batch (dict[str, Any]): Dictionary containing batch data.
            ni (int): Batch index used for naming the output file.
        """
        plot_images(
            labels=batch,
            paths=batch["im_file"],
            fname=self.save_dir / f"train_batch{ni}.jpg",
            names=self.data["names"] if "semantic_mask" in batch else None,  # World/YOLOE remap cls to prompt slots
            class_colors=self.data.get("colors"),
            on_plot=self.on_plot,
        ).join()  # complete before epoch-end callbacks read trainer.plots

    def plot_training_labels(self):
        """Plot the class and bounding box label distributions of the training dataset."""
        boxes = np.concatenate([lb["bboxes"] for lb in self.train_loader.dataset.labels], 0)
        cls = np.concatenate([lb["cls"] for lb in self.train_loader.dataset.labels], 0)
        plot_labels(boxes, cls.squeeze(), names=self.data["names"], save_dir=self.save_dir, on_plot=self.on_plot)
