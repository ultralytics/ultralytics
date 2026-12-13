# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils import LOGGER, ops
from ultralytics.utils.metrics import SegmentMetrics, _mask_areas, mask_iou


class SegmentationValidator(DetectionValidator):
    """A class extending the DetectionValidator class for validation based on a segmentation model.

    This validator handles the evaluation of segmentation models, processing both bounding box and mask predictions to
    compute metrics such as mAP for both detection and segmentation tasks.

    Attributes:
        process (callable): Function to process masks based on save_json and save_txt flags.
        args (SimpleNamespace): Arguments for the validator.
        metrics (SegmentMetrics): Metrics calculator for segmentation tasks.

    Examples:
        >>> from ultralytics.models.yolo.segment import SegmentationValidator
        >>> args = dict(model="yolo26n-seg.pt", data="coco8-seg.yaml")
        >>> validator = SegmentationValidator(args=args)
        >>> validator()
    """

    def __init__(self, dataloader=None, save_dir=None, args=None, _callbacks: dict | None = None) -> None:
        """Initialize SegmentationValidator and set task to 'segment', metrics to SegmentMetrics.

        Args:
            dataloader (torch.utils.data.DataLoader, optional): DataLoader to use for validation.
            save_dir (Path, optional): Directory to save results.
            args (dict, optional): Arguments for the validator.
            _callbacks (dict, optional): Dictionary of callback functions.
        """
        super().__init__(dataloader, save_dir, args, _callbacks)
        self.process = None
        self.args.task = "segment"
        self.metrics = SegmentMetrics()

    def preprocess_targets(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Move segmentation targets to the device as float32.

        With `overlap_mask` during training, `masks` becomes the loss's layout (one map per image where j + 1 marks the
        image's j-th object and smaller objects cover larger ones) and the per-object masks move to `instance_masks`
        for scoring.

        Args:
            batch (dict[str, Any]): Batch containing images and annotations.

        Returns:
            (dict[str, Any]): Preprocessed batch.
        """
        batch = super().preprocess_targets(batch)
        batch["masks"] = batch["masks"].float()
        if self.training and self.args.overlap_mask:
            masks, idx = batch["masks"], batch["batch_idx"].long()
            n = torch.bincount(idx, minlength=len(batch["img"]))
            slots = masks.new_zeros(len(n), int(n.max()) + 1, *masks.shape[1:])  # slot j + 1 holds object j
            area = masks.sum((1, 2), keepdim=True).clamp(min=1)
            slots[idx, torch.arange(len(idx), device=idx.device) - (n.cumsum(0) - n)[idx] + 1] = masks / area
            batch.update(masks=slots.argmax(1).float(), instance_masks=masks)  # smallest covering object, 0 if none
        return batch

    def init_metrics(self, model: torch.nn.Module) -> None:
        """Initialize metrics and select mask processing function based on save_json and save_txt flags.

        Args:
            model (torch.nn.Module): Model to validate.
        """
        super().init_metrics(model)
        # More accurate vs faster
        self.process = (
            ops.process_mask_native
            if self.coco_labels is not None or self.args.save_json or self.args.save_txt or self.args.tile
            else ops.process_mask
        )

    def postprocess(self, preds: list[torch.Tensor]) -> list[dict[str, torch.Tensor]]:
        """Post-process YOLO predictions and return output detections with proto.

        Args:
            preds (list[torch.Tensor]): Raw predictions from the model.

        Returns:
            (list[dict[str, torch.Tensor]]): Processed detection predictions with masks.
        """
        proto = preds[0][1] if isinstance(preds[0], tuple) else preds[1]
        preds = super().postprocess(preds[0])
        imgsz = [4 * x for x in proto.shape[2:]]  # get image size from proto
        for i, pred in enumerate(preds):
            coefficient = pred.pop("extra")
            pred["masks"] = self.process(proto[i], coefficient, pred["bboxes"], shape=imgsz)
        return preds

    def _prepare_batch(self, batch: dict[str, Any]) -> Iterator[dict[str, Any]]:
        """Yield each image's annotations for validation, adding target masks at the evaluated mask resolution.

        Args:
            batch (dict[str, Any]): Batch data containing images and annotations.

        Yields:
            (dict[str, Any]): Prepared annotations of the next image in the batch.
        """
        if self.coco_labels is not None and not (self.args.plots and self.args.visualize):
            yield from super()._prepare_batch(batch)  # the scorer reads the original COCO masks
            return
        native = self.process is ops.process_mask_native and not self.args.tile  # tiled targets stay at mask_ratio
        mask_size = tuple(s if native else s // 4 for s in batch["img"].shape[2:])
        for pbatch in super()._prepare_batch(batch, masks=batch.get("instance_masks", batch["masks"])):
            masks = pbatch["masks"]
            if len(masks) and masks.shape[1:] != mask_size:  # one image at a time bounds full-size mask memory
                masks = F.interpolate(masks[None], mask_size, mode="bilinear", align_corners=False)[0].gt_(0.5)
            yield {**pbatch, "masks": masks}

    def _process_batch(self, preds: dict[str, torch.Tensor], batch: dict[str, Any]) -> dict[str, np.ndarray]:
        """Compute correct prediction matrix for a batch based on bounding boxes and optional masks.

        Args:
            preds (dict[str, torch.Tensor]): Dictionary containing predictions with keys like 'cls' and 'masks'.
            batch (dict[str, Any]): Dictionary containing batch data with keys like 'cls' and 'masks'.

        Returns:
            (dict[str, np.ndarray]): A dictionary containing correct prediction matrices including 'tp_m' for mask IoU.

        Examples:
            >>> preds = {"cls": torch.tensor([1, 0]), "masks": torch.rand(2, 640, 640), "bboxes": torch.rand(2, 4)}
            >>> batch = {"cls": torch.tensor([1, 0]), "masks": torch.rand(2, 640, 640), "bboxes": torch.rand(2, 4)}
            >>> correct_preds = validator._process_batch(preds, batch)

        Notes:
            - This method computes IoU between predicted and ground truth masks.
        """
        tp = super()._process_batch(preds, batch)
        gt_cls = batch["cls"]
        if gt_cls.shape[0] == 0 or preds["cls"].shape[0] == 0:
            tp_m = np.zeros((preds["cls"].shape[0], self.niou), dtype=bool)
        else:
            masks, (h, w) = preds["masks"], batch["masks"].shape[1:]
            if masks.shape[1:] != (h, w):  # sample source-size tiled masks at the target resolution
                ry, rx = masks.shape[1] // h, masks.shape[2] // w
                masks = masks[:, ry // 2 :: ry, rx // 2 :: rx][:, :h, :w]
            iou = mask_iou(batch["masks"].flatten(1), masks.flatten(1))
            tp_m = self.match_predictions(preds["cls"], gt_cls, iou).cpu().numpy()
        tp.update({"tp_m": tp_m})  # update tp with mask IoU
        return tp

    def plot_predictions(
        self, batch: dict[str, Any], preds: list[dict[str, torch.Tensor]], ni: int, max_det: int | None = None
    ) -> None:
        """Plot batch predictions with masks and bounding boxes.

        Args:
            batch (dict[str, Any]): Batch containing images and annotations.
            preds (list[dict[str, torch.Tensor]]): List of predictions from the model.
            ni (int): Batch index.
            max_det (int | None): Maximum number of detections to plot per image, defaults to `args.max_det`.
        """
        max_det = max_det or self.args.max_det
        for p in preds:
            masks = p["masks"]
            if masks.shape[0] > max_det:
                LOGGER.warning(f"Limiting validation plots to 'max_det={max_det}' items.")
            p["masks"] = torch.as_tensor(masks[:max_det], dtype=torch.uint8).cpu()
        super().plot_predictions(batch, preds, ni, max_det=max_det)  # plot bboxes

    def save_one_txt(self, predn: dict[str, torch.Tensor], save_conf: bool, shape: tuple[int, int], file: Path) -> None:
        """Save YOLO detections to a txt file in normalized coordinates in a specific format.

        Args:
            predn (dict[str, torch.Tensor]): Prediction dictionary containing 'bboxes', 'conf', 'cls', and 'masks' keys.
            save_conf (bool): Whether to save confidence scores.
            shape (tuple[int, int]): Shape of the original image.
            file (Path): File path to save the detections.
        """
        from ultralytics.engine.results import Results

        Results(
            np.zeros((shape[0], shape[1]), dtype=np.uint8),
            path=None,
            names=self.names,
            boxes=torch.cat([predn["bboxes"], predn["conf"].unsqueeze(-1), predn["cls"].unsqueeze(-1)], dim=1),
            masks=torch.as_tensor(predn["masks"], dtype=torch.uint8),
        ).save_txt(file, save_conf=save_conf)

    def _coco_predictions(self, predn, pbatch):
        """Save one JSON result for COCO evaluation.

        Args:
            predn (dict[str, torch.Tensor]): Predictions containing bboxes, masks, confidence scores, and classes.
            pbatch (dict[str, Any]): Batch dictionary containing 'imgsz', 'ori_shape', 'ratio_pad', and 'im_file'.
        """
        masks = predn["masks"]
        n, h, w = masks.shape
        area = h * w
        # COCO RLE runs down columns: find transitions inside each column and from each column end to the next column
        # start (column 0 against background), then sort them by column-major position offset by mask index.
        i, y, x = torch.where(masks[:, 1:] != masks[:, :-1])
        j, k = torch.where(F.pad(masks[:, -1, :-1], (1, 0)) != masks[:, 0])
        positions = torch.cat((i * area + x * h + y + 1, j * area + k * h)).sort().values.cpu().numpy()
        edges = np.arange(n + 1) * area
        first = np.searchsorted(positions, edges)
        size = np.diff(first) + 1  # runs per mask
        runs = np.diff(np.insert(positions, first, edges))
        ends = np.cumsum(size)
        local = np.arange(len(runs)) - np.repeat(ends - size, size)  # run index within its mask
        runs[2:] -= runs[:-2] * (local[2:] > 2)  # delta-encode from the fourth run on
        chunks = runs[:, None] >> np.arange(0, area.bit_length() + 1, 5)  # signed 5-bit groups
        more = (chunks < -16) | (chunks > 15)
        keep = np.concatenate((np.ones((len(runs), 1), dtype=bool), more[:, :-1]), axis=1)
        text = (((chunks & 0x1F) | (more << 5)) + 48)[keep].astype(np.uint8).tobytes().decode()
        stops = keep.sum(1).cumsum()[ends - 1].tolist()
        records = super()._coco_predictions(predn, pbatch)
        for record, a, b in zip(records, [0, *stops], stops):
            record["segmentation"] = {"size": [h, w], "counts": text[a:b]}
        return records

    def scale_preds(self, predn: dict[str, torch.Tensor], pbatch: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Scale predictions to the original image size."""
        masks = ops.scale_masks(predn["masks"][None], pbatch["ori_shape"], ratio_pad=pbatch["ratio_pad"])[0]
        if "tile" not in pbatch:  # untiled masks keep the existing COCO-evaluated rounding
            return {**super().scale_preds(predn, pbatch), "masks": masks.byte()}
        masks = masks.gt_(0.5).byte()
        if self.coco_labels is None and not (self.args.save_json or self.args.save_txt):
            # Sample source pixels 2 mod 4, the target mask centers.
            x0, y0 = pbatch["tile"][:2]
            masks = masks[:, (2 - y0) % 4 :: 4, (2 - x0) % 4 :: 4].contiguous()  # pending tile masks 16x smaller
        return {**super().scale_preds(predn, pbatch), "masks": masks}

    def _coco_task_overlap(self, anns, predn, idx, crowd, records):
        """Compare original COCO annotations with the masks used by JSON export, as RLE when JSON export encoded them."""
        from faster_coco_eval.core.mask import decode, iou, segmToRle

        masks = predn["masks"]
        h, w = masks.shape[-2:]
        gt = [segmToRle(a["segmentation"], w, h) for a in anns]
        if "segmentation" in records[0]:
            return iou([records[i]["segmentation"] for i in idx], gt, crowd.tolist()).T
        gt = decode(gt).transpose(2, 0, 1)
        inter, g, d = _mask_areas(torch.from_numpy(gt).to(masks.device).flatten(1), masks[idx.tolist()].flatten(1))
        return self._coco_iou(inter.cpu().numpy().astype(np.float64), g.cpu().numpy(), d.cpu().numpy(), crowd)
