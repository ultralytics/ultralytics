# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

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
            starts = n.cumsum(0) - n  # flat index of each image's first object
            area = masks.sum((1, 2)).clamp(min=1)
            best = masks.new_zeros(len(n), *masks.shape[1:])  # best mask / area value seen per pixel
            overlap = masks.new_zeros(len(n), *masks.shape[1:])  # loss layout, j + 1 marks object j
            for j in range(len(masks)):  # one (h, w) candidate at a time, not a (B, n_max + 1, h, w) slot stack
                cand = masks[j] / area[j]
                sel = cand > best[idx[j]]  # strict > keeps the earliest object on ties, like argmax
                best[idx[j]] = torch.where(sel, cand, best[idx[j]])  # boolean indexing would sync per object on CUDA
                overlap[idx[j]].masked_fill_(sel, j - starts[idx[j]] + 1)
            batch.update(masks=overlap, instance_masks=masks)  # smallest covering object, 0 if none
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

    def _prepare_batch(self, si: int, batch: dict[str, Any]) -> dict[str, Any]:
        """Prepare a batch for validation by processing images and targets.

        Args:
            si (int): Sample index within the batch.
            batch (dict[str, Any]): Batch data containing images and annotations.

        Returns:
            (dict[str, Any]): Prepared batch with processed annotations.
        """
        prepared_batch = super()._prepare_batch(si, batch)
        if self.coco_labels is not None and not (self.args.plots and self.args.visualize):
            return prepared_batch  # the scorer reads the original COCO masks
        masks = batch.get("instance_masks", batch["masks"])[batch["batch_idx"] == si]
        if len(masks):
            native = self.process is ops.process_mask_native and not self.args.tile  # tiled targets stay at mask_ratio
            mask_size = [s if native else s // 4 for s in prepared_batch["imgsz"]]
            if masks.shape[1:] != mask_size:
                masks = F.interpolate(masks[None], mask_size, mode="bilinear", align_corners=False)[0]
                masks = masks.gt_(0.5)
        prepared_batch["masks"] = masks
        return prepared_batch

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

        def to_string(counts: list[int]) -> str:
            """Convert RLE counts into a compact string representation.

            Each count is delta-encoded and variable-length encoded as a string, matching the COCO compressed RLE format.

            Args:
                counts (list[int]): List of RLE counts.

            Returns:
                (str): Compressed RLE string.
            """
            x = np.asarray(counts, dtype=np.int64)
            x[3:] -= x[1:-2]  # delta encoding starts at the fourth count
            chunks = x[:, None] >> np.arange(0, (h * w).bit_length() + 1, 5)  # signed 5-bit groups
            more = (chunks < -16) | (chunks > 15)
            keep = np.concatenate((np.ones((len(x), 1), dtype=bool), more[:, :-1]), axis=1)
            return (((chunks & 0x1F) | (more << 5)) + 48)[keep].astype(np.uint8).tobytes().decode()

        def multi_encode(pixels: torch.Tensor) -> list[list[int]]:
            """Convert multiple binary masks using Run-Length Encoding (RLE).

            Args:
                pixels (torch.Tensor): A 2D tensor where each row represents a flattened binary mask with shape [N,
                    H*W].

            Returns:
                (list[list[int]]): A list of RLE counts for each mask.
            """
            num_masks, width = pixels.shape
            transitions = pixels[:, 1:] != pixels[:, :-1]
            row_idx, col_idx = torch.where(transitions)
            n = len(row_idx)
            # Pack each (mask, position) pair into one integer for a compact, single device-to-host transfer.
            row_idx.mul_(width).add_(col_idx).add_(1)
            del col_idx
            packed = torch.cat((row_idx, pixels[:, 0].to(row_idx.dtype))).cpu().numpy()
            positions, starts = np.split(packed, (n,))
            boundaries = np.searchsorted(positions, np.arange(num_masks + 1) * width)

            # Compute run lengths
            counts = []
            for i in range(num_masks):
                mask_positions = positions[boundaries[i] : boundaries[i + 1]] - i * width
                if mask_positions.size:
                    count = np.diff(mask_positions).tolist()
                    count.insert(0, mask_positions[0])
                    count.append(width - mask_positions[-1])
                else:
                    count = [width]

                # Ensure starting with background (0) count
                if starts[i] == 1:
                    count = [0, *count]
                counts.append(count)

            return counts

        pred_masks = predn["masks"].transpose(2, 1).contiguous().view(len(predn["masks"]), -1)  # N, H*W
        h, w = predn["masks"].shape[1:3]
        counts = multi_encode(pred_masks)
        records = super()._coco_predictions(predn, pbatch)
        for record, runs in zip(records, counts):
            record["segmentation"] = {"size": [h, w], "counts": to_string(runs)}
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

    def _coco_task_overlap(self, anns, predn, idx, crowd):
        """Decode original COCO annotations and compare their pixels with the masks used by JSON export."""
        from faster_coco_eval.core.mask import decode, segmToRle

        masks = predn["masks"]
        h, w = masks.shape[-2:]
        gt = decode([segmToRle(a["segmentation"], w, h) for a in anns]).transpose(2, 0, 1)
        inter, g, d = _mask_areas(torch.from_numpy(gt).to(masks.device).flatten(1), masks[idx.tolist()].flatten(1))
        return self._coco_iou(inter.cpu().numpy().astype(np.float64), g.cpu().numpy(), d.cpu().numpy(), crowd)
