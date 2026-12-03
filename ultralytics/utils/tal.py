# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from . import LOGGER
from .metrics import bbox_iou, probiou
from .ops import crop_mask, xywh2xyxy, xywhr2xyxyxyxy, xyxy2xywh
from .torch_utils import TORCH_1_10, TORCH_1_11, autocast


class TaskAlignedAssigner(nn.Module):
    """A task-aligned assigner for object detection.

    This class assigns ground-truth (gt) objects to anchors based on the task-aligned metric, which combines both
    classification and localization information.

    Attributes:
        topk (int): The number of top candidates to consider.
        topk2 (int): Secondary topk value for additional filtering, defaults to topk.
        num_classes (int): The number of object classes.
        alpha (float): The alpha parameter for the classification component of the task-aligned metric.
        beta (float): The beta parameter for the localization component of the task-aligned metric.
        stride (list): List of stride values for different feature levels.
        stride_val (int): Minimum ground-truth box side in select_candidates_in_gts; smaller sides are enlarged to it.
        eps (float): A small value to prevent division by zero.
    """

    def __init__(
        self,
        topk: int = 13,
        num_classes: int = 80,
        alpha: float = 1.0,
        beta: float = 6.0,
        stride: list | None = None,
        eps: float = 1e-9,
        topk2: int | None = None,
    ):
        """Initialize a TaskAlignedAssigner object with customizable hyperparameters.

        Args:
            topk (int, optional): The number of top candidates to consider.
            num_classes (int, optional): The number of object classes.
            alpha (float, optional): The alpha parameter for the classification component of the task-aligned metric.
            beta (float, optional): The beta parameter for the localization component of the task-aligned metric.
            stride (list, optional): List of stride values for different feature levels.
            eps (float, optional): A small value to prevent division by zero.
            topk2 (int, optional): Secondary topk value for additional filtering. If None, topk is used.
        """
        super().__init__()
        self.topk = topk
        self.topk2 = topk2 or topk
        self.num_classes = num_classes
        self.alpha = alpha
        self.beta = beta
        self.stride = stride if stride is not None else [8, 16, 32]
        self.stride_val = self.stride[1] if len(self.stride) > 1 else self.stride[0]
        self.eps = eps
        self._oom_warned = False

    @torch.no_grad()
    def forward(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt, **extra):
        """Compute the task-aligned assignment.

        Args:
            pd_scores (torch.Tensor): Predicted classification scores with shape (bs, num_total_anchors, num_classes).
            pd_bboxes (torch.Tensor): Predicted bounding boxes with shape (bs, num_total_anchors, 4).
            anc_points (torch.Tensor): Anchor points with shape (num_total_anchors, 2).
            gt_labels (torch.Tensor): Ground truth labels with shape (bs, n_max_boxes, 1).
            gt_bboxes (torch.Tensor): Ground truth boxes with shape (bs, n_max_boxes, 4).
            mask_gt (torch.Tensor): Mask for valid ground truth boxes with shape (bs, n_max_boxes, 1).
            **extra (torch.Tensor): Batch-first tensors passed through to `pair_overlaps`.

        Returns:
            target_labels (torch.Tensor): Target labels with shape (bs, num_total_anchors).
            target_bboxes (torch.Tensor): Target bounding boxes with shape (bs, num_total_anchors, 4).
            target_scores (torch.Tensor): Target scores with shape (bs, num_total_anchors, num_classes).
            fg_mask (torch.Tensor): Foreground mask with shape (bs, num_total_anchors).
            target_gt_idx (torch.Tensor): Target ground truth indices with shape (bs, num_total_anchors).

        Notes:
            On a CUDA out-of-memory error the assignment is retried one image at a time.

        References:
            https://github.com/Nioolek/PPYOLOE_pytorch/blob/master/ppyoloe/assigner/tal_assigner.py
        """
        self.bs, _, self.num_classes = pd_scores.shape
        self.n_max_boxes = gt_bboxes.shape[1]
        if self.n_max_boxes == 0:
            return (
                torch.full_like(pd_scores[..., 0], self.num_classes),
                torch.zeros_like(pd_bboxes),
                torch.zeros_like(pd_scores),
                torch.zeros_like(pd_scores[..., 0], dtype=torch.bool),
                torch.zeros_like(pd_scores[..., 0]),
            )

        try:
            return self._forward(pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt, **extra)
        except RuntimeError as e:
            if "out of memory" not in str(e).lower():
                raise
        # Recover outside the except block so e.__traceback__ releases the failed attempt's GPU intermediates.
        bs, n_max_boxes = self.bs, self.n_max_boxes
        if not self._oom_warned:
            LOGGER.warning(
                f"CUDA out of memory in TaskAlignedAssigner with batch_size={bs} and max_num_obj={n_max_boxes}; "
                "retrying assignment one image at a time on GPU. Model forward batch size is unchanged."
            )
            self._oom_warned = True
        last_gt_idx = (
            mask_gt.squeeze(-1)
            .bool()
            .mul(torch.arange(1, n_max_boxes + 1, device=mask_gt.device))
            .amax(1)
            .clamp_(min=1)
            .tolist()
        )
        self.bs = 1
        results = None
        try:
            for i, self.n_max_boxes in enumerate(last_gt_idx):
                result = self._forward(
                    pd_scores[i : i + 1],
                    pd_bboxes[i : i + 1],
                    anc_points,
                    gt_labels[i : i + 1, : self.n_max_boxes],
                    gt_bboxes[i : i + 1, : self.n_max_boxes],
                    mask_gt[i : i + 1, : self.n_max_boxes],
                    **{k: v[i : i + 1] for k, v in extra.items()},
                )
                if results is None:
                    results = tuple(x.new_empty((bs, *x.shape[1:])) for x in result)
                for output, x in zip(results, result):
                    output[i] = x[0]
        finally:
            self.bs, self.n_max_boxes = bs, n_max_boxes
        return results

    def _forward(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt, **extra):
        """Compute the task-aligned assignment.

        Args:
            pd_scores (torch.Tensor): Predicted classification scores with shape (bs, num_total_anchors, num_classes).
            pd_bboxes (torch.Tensor): Predicted bounding boxes with shape (bs, num_total_anchors, 4).
            anc_points (torch.Tensor): Anchor points with shape (num_total_anchors, 2).
            gt_labels (torch.Tensor): Ground truth labels with shape (bs, n_max_boxes, 1).
            gt_bboxes (torch.Tensor): Ground truth boxes with shape (bs, n_max_boxes, 4).
            mask_gt (torch.Tensor): Mask for valid ground truth boxes with shape (bs, n_max_boxes, 1).
            **extra (torch.Tensor): Batch-first tensors passed through to `pair_overlaps`.

        Returns:
            target_labels (torch.Tensor): Target labels with shape (bs, num_total_anchors).
            target_bboxes (torch.Tensor): Target bounding boxes with shape (bs, num_total_anchors, 4).
            target_scores (torch.Tensor): Target scores with shape (bs, num_total_anchors, num_classes).
            fg_mask (torch.Tensor): Foreground mask with shape (bs, num_total_anchors).
            target_gt_idx (torch.Tensor): Target ground truth indices with shape (bs, num_total_anchors).
        """
        mask_pos, align_metric, overlaps = self.get_pos_mask(
            pd_scores, pd_bboxes, gt_labels, gt_bboxes, anc_points, mask_gt, **extra
        )

        target_gt_idx, fg_mask, mask_pos = self.select_highest_overlaps(
            mask_pos, overlaps, self.n_max_boxes, align_metric
        )

        # Assigned target
        target_labels, target_bboxes, target_scores = self.get_targets(gt_labels, gt_bboxes, target_gt_idx, fg_mask)

        # Normalize
        align_metric *= mask_pos
        pos_align_metrics = align_metric.amax(dim=-1, keepdim=True)  # b, max_num_obj
        overlaps *= mask_pos
        pos_overlaps = overlaps.amax(dim=-1, keepdim=True)  # b, max_num_obj
        align_metric.mul_(pos_overlaps).div_(pos_align_metrics + self.eps)
        norm_align_metric = align_metric.amax(-2).unsqueeze(-1)
        target_scores = target_scores * norm_align_metric

        return target_labels, target_bboxes, target_scores, fg_mask.bool(), target_gt_idx

    def get_pos_mask(self, pd_scores, pd_bboxes, gt_labels, gt_bboxes, anc_points, mask_gt, **extra):
        """Get positive mask for each ground truth box.

        Args:
            pd_scores (torch.Tensor): Predicted classification scores with shape (bs, num_total_anchors, num_classes).
            pd_bboxes (torch.Tensor): Predicted bounding boxes with shape (bs, num_total_anchors, 4).
            gt_labels (torch.Tensor): Ground truth labels with shape (bs, n_max_boxes, 1).
            gt_bboxes (torch.Tensor): Ground truth boxes with shape (bs, n_max_boxes, 4).
            anc_points (torch.Tensor): Anchor points with shape (num_total_anchors, 2).
            mask_gt (torch.Tensor): Mask for valid ground truth boxes with shape (bs, n_max_boxes, 1).
            **extra (torch.Tensor): Batch-first tensors passed through to `pair_overlaps`.

        Returns:
            mask_pos (torch.Tensor): Positive mask with shape (bs, max_num_obj, h*w).
            align_metric (torch.Tensor): Alignment metric with shape (bs, max_num_obj, h*w).
            overlaps (torch.Tensor): Overlaps between predicted vs ground truth boxes with shape (bs, max_num_obj, h*w).
        """
        mask_in_gts = self.select_candidates_in_gts(anc_points, gt_bboxes, mask_gt)
        # Get anchor_align metric, (b, max_num_obj, h*w)
        align_metric, overlaps = self.get_box_metrics(
            pd_scores, pd_bboxes, gt_labels, gt_bboxes, mask_in_gts * mask_gt, **extra
        )
        # Get topk_metric mask, (b, max_num_obj, h*w)
        mask_topk = self.select_topk_candidates(align_metric, topk_mask=mask_gt.expand(-1, -1, self.topk).bool())
        # Merge all mask to a final mask, (b, max_num_obj, h*w)
        mask_pos = mask_topk.mul_(mask_in_gts).mul_(mask_gt.bool())

        return mask_pos, align_metric, overlaps

    def get_box_metrics(self, pd_scores, pd_bboxes, gt_labels, gt_bboxes, mask_gt, **extra):
        """Compute alignment metric given predicted and ground truth bounding boxes.

        Args:
            pd_scores (torch.Tensor): Predicted classification scores with shape (bs, num_total_anchors, num_classes).
            pd_bboxes (torch.Tensor): Predicted bounding boxes with shape (bs, num_total_anchors, 4).
            gt_labels (torch.Tensor): Ground truth labels with shape (bs, n_max_boxes, 1).
            gt_bboxes (torch.Tensor): Ground truth boxes with shape (bs, n_max_boxes, 4).
            mask_gt (torch.Tensor): Mask for valid ground truth boxes with shape (bs, n_max_boxes, h*w).
            **extra (torch.Tensor): Batch-first tensors passed through to `pair_overlaps`.

        Returns:
            align_metric (torch.Tensor): Alignment metric combining classification and localization with shape (bs,
                n_max_boxes, h*w).
            overlaps (torch.Tensor): IoU overlaps between predicted and ground truth boxes with shape (bs, n_max_boxes,
                h*w).
        """
        na = pd_bboxes.shape[-2]
        mask_gt = mask_gt.bool()  # b, max_num_obj, h*w
        indices = mask_gt.nonzero(as_tuple=True)
        bbox_scores = pd_scores[indices[0], indices[2], gt_labels[indices[0], indices[1], 0].long()]
        overlap_values = self.pair_overlaps(indices, gt_bboxes, pd_bboxes, **extra)
        align_values = bbox_scores.pow(self.alpha) * overlap_values.pow(self.beta)

        flat = (indices[0] * self.n_max_boxes + indices[1]) * na + indices[2]  # x[indices] = v is very slow on MPS
        overlaps = overlap_values.new_zeros(mask_gt.numel()).scatter_(0, flat, overlap_values).view_as(mask_gt)
        align_metric = align_values.new_zeros(mask_gt.numel()).scatter_(0, flat, align_values).view_as(mask_gt)
        return align_metric, overlaps

    def pair_overlaps(self, indices, gt_bboxes, pd_bboxes):
        """Return the overlap of each candidate (batch, gt, anchor) pair in `indices`, shape (N,)."""
        return self.iou_calculation(gt_bboxes[indices[:2]], pd_bboxes[indices[0], indices[2]])

    def iou_calculation(self, gt_bboxes, pd_bboxes):
        """Calculate CIoU for horizontal bounding boxes, clamped to be non-negative.

        Args:
            gt_bboxes (torch.Tensor): Ground truth boxes in xyxy format with shape (N, 4).
            pd_bboxes (torch.Tensor): Predicted boxes in xyxy format with shape (N, 4).

        Returns:
            (torch.Tensor): CIoU values between each pair of boxes with shape (N,).
        """
        return bbox_iou(gt_bboxes, pd_bboxes, xywh=False, CIoU=True).squeeze(-1).clamp_(0)

    def select_topk_candidates(self, metrics, topk_mask=None):
        """Select the top-k candidates based on the given metrics.

        Args:
            metrics (torch.Tensor): A tensor of shape (b, max_num_obj, h*w), where b is the batch size, max_num_obj is
                the maximum number of objects, and h*w represents the total number of anchor points.
            topk_mask (torch.Tensor, optional): An optional boolean tensor of shape (b, max_num_obj, topk), where topk
                is the number of top candidates to consider. If not provided, it is derived from whether each row's
                largest metric exceeds eps.

        Returns:
            (torch.Tensor): An int8 tensor of shape (b, max_num_obj, h*w) that is 1 for the selected top-k candidates
                and 0 elsewhere.
        """
        # (b, max_num_obj, topk)
        topk_metrics, topk_idxs = torch.topk(metrics, self.topk, dim=-1, largest=True)
        if topk_mask is None:
            topk_mask = (topk_metrics.max(-1, keepdim=True)[0] > self.eps).expand_as(topk_idxs)
        # (b, max_num_obj, topk)
        topk_idxs.masked_fill_(~topk_mask, 0)

        # Count how many of the topk lists select each anchor; scatter_add_ accumulates duplicate indices in one pass
        count_tensor = torch.zeros(metrics.shape, dtype=torch.int8, device=topk_idxs.device)
        count_tensor.scatter_add_(-1, topk_idxs, torch.ones_like(topk_idxs, dtype=torch.int8))
        # Filter invalid bboxes
        count_tensor.masked_fill_(count_tensor > 1, 0)

        return count_tensor

    def get_targets(self, gt_labels, gt_bboxes, target_gt_idx, fg_mask):
        """Compute target labels, target bounding boxes, and target scores for the positive anchor points.

        Args:
            gt_labels (torch.Tensor): Ground truth labels of shape (b, max_num_obj, 1), where b is the batch size and
                max_num_obj is the maximum number of objects.
            gt_bboxes (torch.Tensor): Ground truth bounding boxes of shape (b, max_num_obj, 4).
            target_gt_idx (torch.Tensor): Indices of the assigned ground truth objects for positive anchor points, with
                shape (b, h*w), where h*w is the total number of anchor points.
            fg_mask (torch.Tensor): A boolean tensor of shape (b, h*w) indicating the positive (foreground) anchor
                points.

        Returns:
            target_labels (torch.Tensor): Target labels for positive anchor points with shape (b, h*w).
            target_bboxes (torch.Tensor): Target bounding boxes for positive anchor points with shape (b, h*w, 4).
            target_scores (torch.Tensor): Target scores for positive anchor points with shape (b, h*w, num_classes).
        """
        # Assigned target labels, (b, 1)
        batch_ind = torch.arange(end=self.bs, dtype=torch.int64, device=gt_labels.device)[..., None]
        target_gt_idx = target_gt_idx + batch_ind * self.n_max_boxes  # (b, h*w)
        target_labels = gt_labels.long().flatten()[target_gt_idx]  # (b, h*w)

        # Assigned target boxes, (b, max_num_obj, 4) -> (b, h*w, 4)
        target_bboxes = gt_bboxes.view(-1, gt_bboxes.shape[-1])[target_gt_idx]

        # Assigned target scores
        target_labels.clamp_(0)

        # 10x faster than F.one_hot()
        target_scores = torch.zeros(
            (target_labels.shape[0], target_labels.shape[1], self.num_classes),
            dtype=torch.int8,
            device=target_labels.device,
        )  # (b, h*w, 80)
        target_scores.scatter_(2, target_labels.unsqueeze(-1), 1)

        target_scores = target_scores * (fg_mask[:, :, None] > 0)

        return target_labels, target_bboxes, target_scores

    def select_candidates_in_gts(self, xy_centers, gt_bboxes, mask_gt, eps=1e-9):
        """Select positive anchor centers within ground truth bounding boxes.

        Args:
            xy_centers (torch.Tensor): Anchor center coordinates, shape (h*w, 2).
            gt_bboxes (torch.Tensor): Ground truth bounding boxes, shape (b, n_boxes, 4).
            mask_gt (torch.Tensor): Mask for valid ground truth boxes, shape (b, n_boxes, 1).
            eps (float, optional): Small value for numerical stability.

        Returns:
            (torch.Tensor): Boolean mask of positive anchors, shape (b, n_boxes, h*w).

        Notes:
            - b: batch size, n_boxes: number of ground truth boxes, h: height, w: width.
            - Bounding box format: [x_min, y_min, x_max, y_max].
            - Valid boxes with a side smaller than stride_val are enlarged to stride_val about their center.
        """
        gt_bboxes_xywh = xyxy2xywh(gt_bboxes)
        wh_mask = gt_bboxes_xywh[..., 2:] < self.stride_val  # floor tiny sides so the pool grows monotonically
        gt_bboxes_xywh[..., 2:] = torch.where(
            (wh_mask * mask_gt).bool(),
            torch.tensor(self.stride_val, dtype=gt_bboxes_xywh.dtype, device=gt_bboxes_xywh.device),
            gt_bboxes_xywh[..., 2:],
        )
        gt_bboxes = xywh2xyxy(gt_bboxes_xywh)

        lt, rb = gt_bboxes.unsqueeze(2).chunk(2, 3)  # (b, n_boxes, 1, 2) left-top, right-bottom
        mask = xy_centers[:, 0] - lt[..., 0] > eps
        mask &= xy_centers[:, 1] - lt[..., 1] > eps
        mask &= rb[..., 0] - xy_centers[:, 0] > eps
        mask &= rb[..., 1] - xy_centers[:, 1] > eps
        return mask

    def select_highest_overlaps(self, mask_pos, overlaps, n_max_boxes, align_metric):
        """Select anchor boxes with highest IoU when assigned to multiple ground truths.

        Args:
            mask_pos (torch.Tensor): Positive mask, shape (b, n_max_boxes, h*w).
            overlaps (torch.Tensor): IoU overlaps, shape (b, n_max_boxes, h*w).
            n_max_boxes (int): Maximum number of ground truth boxes.
            align_metric (torch.Tensor): Alignment metric, shape (b, n_max_boxes, h*w), used for the topk2 filtering.

        Returns:
            target_gt_idx (torch.Tensor): Indices of assigned ground truths, shape (b, h*w).
            fg_mask (torch.Tensor): Foreground mask, shape (b, h*w).
            mask_pos (torch.Tensor): Updated positive mask, shape (b, n_max_boxes, h*w).
        """
        # Convert (b, n_max_boxes, h*w) -> (b, h*w)
        fg_mask = mask_pos.sum(-2)
        # Anchors assigned to multiple gt_bboxes keep the highest overlap; a no-op when there are none, without a sync
        mask_multi_gts = (fg_mask.unsqueeze(1) > 1).expand(-1, n_max_boxes, -1)  # (b, n_max_boxes, h*w)
        max_overlaps_idx = overlaps.max(1).indices  # (b, h*w)
        is_max_overlaps = torch.zeros(mask_pos.shape, dtype=mask_pos.dtype, device=mask_pos.device)
        is_max_overlaps.scatter_(1, max_overlaps_idx.unsqueeze(1), 1)
        mask_pos = torch.where(mask_multi_gts, is_max_overlaps, mask_pos)  # (b, n_max_boxes, h*w)

        if self.topk2 != self.topk:
            align_metric = align_metric * mask_pos  # update overlaps
            # (b, n_max_boxes, topk2)
            max_overlaps_idx = torch.topk(align_metric, self.topk2, dim=-1, largest=True).indices
            topk_idx = torch.zeros(mask_pos.shape, dtype=mask_pos.dtype, device=mask_pos.device)  # update mask_pos
            topk_idx.scatter_(-1, max_overlaps_idx, 1.0)
            mask_pos *= topk_idx
        # Column max gives fg flag + gt idx; NPU aclnnMaxDim lacks INT8 through CANN 9.1.1; cast 0/1 mask to int64
        fg_mask, target_gt_idx = (mask_pos.to(torch.int64) if mask_pos.device.type == "npu" else mask_pos).max(-2)
        return target_gt_idx, fg_mask, mask_pos


class PoseTaskAlignedAssigner(TaskAlignedAssigner):
    """Task-aligned assigner for pose whose overlap is keypoint OKS, with an FCOS-style pyramid-level gate.

    Positives, conflict resolution and the soft classification targets then all favor anchors with accurate keypoints,
    so the score ranks detections by pose quality. OKS carries no scale prior, so each ground truth is only a candidate
    for anchors whose stride s satisfies ``lo * s <= sqrt(box area) <= hi * s`` (the finest and coarsest levels stay
    open below and above). Call it with ``pd_kpts`` (b, h*w, K, 2) and ``gt_kpts`` (b, max_num_obj, K, 3) in pixels and
    ``anc_strides`` (h*w,); ground truths without visible keypoints keep the box IoU.
    """

    level_range = (2.0, 12.0)  # (lo, hi) ground-truth size range per stride, in strides

    def __init__(self, sigmas: torch.Tensor, **kwargs):
        """Initialize with the per-keypoint OKS sigmas (K,) and the TaskAlignedAssigner arguments."""
        super().__init__(**kwargs)
        self.sigmas = sigmas

    def forward(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt, anc_strides, **extra):
        """Assign like TaskAlignedAssigner, gating candidates by the per-anchor strides ``anc_strides`` (h*w,)."""
        self.anc_strides = anc_strides
        return super().forward(pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt, **extra)

    def select_candidates_in_gts(self, xy_centers, gt_bboxes, mask_gt, eps=1e-9):
        """Select anchors inside each ground-truth box on the pyramid levels that fit its size.

        A ground truth that the gate would leave without candidates (e.g. a thin box narrower than the coarse strides)
        keeps its ungated candidates.
        """
        mask = super().select_candidates_in_gts(xy_centers, gt_bboxes, mask_gt, eps)
        side = (gt_bboxes[..., 2:] - gt_bboxes[..., :2]).prod(-1, keepdim=True).clamp(min=0).sqrt()  # (b, n, 1)
        s, (lo, hi) = self.anc_strides, self.level_range
        gated = mask & ((side >= lo * s) | (s == s.min())) & ((side <= hi * s) | (s == s.max()))
        return torch.where(gated.any(-1, keepdim=True), gated, mask)

    def pair_overlaps(self, indices, gt_bboxes, pd_bboxes, pd_kpts, gt_kpts):
        """Return the OKS of each candidate pair, or the box IoU for ground truths without visible keypoints."""
        b, g, a = indices
        iou = super().pair_overlaps(indices, gt_bboxes, pd_bboxes)
        gt_kpts = gt_kpts[b, g]  # (P, K, 3)
        vis = gt_kpts[..., 2] > 0
        area = (gt_bboxes[b, g, 2:] - gt_bboxes[b, g, :2]).prod(-1, keepdim=True) * 0.53  # as in PoseValidator
        d = (pd_kpts[b, a].float() - gt_kpts[..., :2]).pow(2).sum(-1)
        oks = ((-d / ((2 * self.sigmas).pow(2) * (area + self.eps) * 2)).exp() * vis).sum(-1) / vis.sum(-1).clamp(min=1)
        return torch.where(vis.any(-1), oks.to(iou.dtype), iou)


class SegTaskAlignedAssigner(TaskAlignedAssigner):
    """Task-aligned assigner for segmentation whose overlap is the mean of box IoU and predicted-mask IoU.

    Positives, conflict resolution and the soft classification targets then all favor anchors with accurate masks, so
    the score ranks detections by mask quality. Call it with mask coefficients ``pd_coef`` (b, h*w, nm), per-image
    prototype-pixel scales ``mask_scale`` (b, 1), prototypes ``proto`` (b, nm, mh, mw) and binary ground-truth masks
    ``gt_masks`` (b, max_num_obj, mh, mw). Predicted masks are binarized and cropped to their box as in validation.
    """

    def get_box_metrics(self, pd_scores, pd_bboxes, gt_labels, gt_bboxes, mask_gt, **extra):
        """Compute the alignment metric, also passing the class scores and labels on to `pair_overlaps`."""
        extra.update(scores=pd_scores, labels=gt_labels)
        return super().get_box_metrics(pd_scores, pd_bboxes, gt_labels, gt_bboxes, mask_gt, **extra)

    def pair_overlaps(self, indices, gt_bboxes, pd_bboxes, scores, labels, pd_coef, mask_scale, proto, gt_masks):
        """Return (IoU + mask IoU) / 2 per pair; mask IoU only for each gt's 3 * topk best box-metric pairs, else 0."""
        b, g, a = indices
        iou = super().pair_overlaps(indices, gt_bboxes, pd_bboxes)
        dense = iou.new_zeros(self.bs, self.n_max_boxes, pd_bboxes.shape[1])
        # Box alignment metric of each pair; eps keeps zero-metric pairs selectable
        metric = scores[b, a, labels[b, g, 0].long()].pow(self.alpha) * iou.pow(self.beta) + self.eps
        dense.view(-1).scatter_(0, (b * self.n_max_boxes + g) * dense.shape[-1] + a, metric)
        top = dense.topk(min(3 * self.topk, dense.shape[-1]), dim=-1).indices
        sel = torch.zeros_like(dense, dtype=torch.bool).scatter_(-1, top, True)[indices].nonzero().squeeze(1)
        miou = torch.zeros_like(iou)
        if len(sel):  # decode each selected anchor's mask once, packed into per-image slots
            na, (mh, mw) = dense.shape[-1], proto.shape[-2:]
            key, inv = (b[sel] * na + a[sel]).unique(return_inverse=True)
            ub, ua = key // na, key % na
            n = torch.bincount(ub, minlength=self.bs)
            slot = torch.arange(len(key), device=key.device) - (n.cumsum(0) - n)[ub]
            order = n.argsort(descending=True)  # images by anchor count, so each chunk pads only to its own largest
            # Boolean masks only (as built in training); any other dtype takes the dense decode, like the rest
            fast = TORCH_1_10 and gt_masks.dtype == torch.bool and _exact_domain(proto, pd_bboxes, mask_scale)
            r, cnt = order.argsort()[ub], n[order]  # image rank of each anchor; anchors per image rank
            K, N, npx, dev = len(key), len(sel), mh * mw, pd_coef.device
            windows = (
                fast and K * npx > _DENSE_PIXELS
            )  # up to that many anchor pixels: dense decode whatever the windows
            bits = None  # log2 of the index buffer budget, queried at most once per call
            sb = pd_bboxes[ub, ua] * mask_scale[ub]  # scaled boxes, for the box buffer and the crop windows
            host = cnt  # what the route decision needs, copied in one transfer
            if windows:  # crop windows of the scaled boxes, rounded to pd_bboxes.dtype as the box buffer rounds them
                c = sb.to(pd_bboxes.dtype).ceil().clamp(min=0)
                c[:, 0::2].clamp_(max=mw)  # scalar bounds: no tensor to upload
                c[:, 1::2].clamp_(max=mh)
                wd, ht = (c[:, 2:] - c[:, :2]).nan_to_num().clamp(min=0).long().unbind(1)  # kept columns / rows
                wh = wd * ht  # window pixels per anchor; only their total joins the transfer, no sort on dense calls
                host = torch.cat([cnt, (wh.sum() + wh[inv].sum())[None]])
            host = host.tolist()  # one host transfer
            counts = host[: self.bs]
            wpix = host[self.bs] if windows else 0  # window pixels to gather: of the anchors and the selected pairs
            coef = pd_coef.new_zeros(self.bs, counts[0], pd_coef.shape[-1])
            boxes = pd_bboxes.new_zeros(self.bs, counts[0], 4)
            row = (r * counts[0] + slot)[:, None]
            coef.view(-1, coef.shape[-1]).scatter_(0, row.expand(-1, coef.shape[-1]), pd_coef[ub, ua])
            boxes.view(-1, 4).scatter_(0, row.expand(-1, 4), sb)
            i, chunks = 0, []  # ~128M mask pixels per matrix product, the only floating-point step
            while i < self.bs and counts[i]:
                chunks.append((i, min(self.bs, i + max(1, _PRODUCT_PIXELS // (counts[i] * npx)))))
                i = chunks[-1][1]
            if not windows or K * npx <= 4 * wpix:  # little to skip: dense decode is faster
                dtype = torch.half if proto.device.type == "cuda" else torch.float
                ious = iou.new_zeros(self.bs, gt_masks.shape[1], counts[0])  # gt_masks may exceed n_max_boxes
                G = gt_masks.shape[1]  # row blocks count every gt against every anchor: few gts only
                for lo, hi in chunks:
                    m, s = counts[lo], slice(lo, hi)
                    o = order[s]
                    L = coef[s, :m] @ proto[o].flatten(2)
                    rows_ok = G <= _ROW_BLOCK_GTS and m * npx >= _ROW_BLOCK_MIN and mw <= 2048 and npx < 1 << 24
                    if fast and L.dtype in (torch.half, torch.float) and rows_ok:
                        # Row blocks (FP16 or FP32 logits, not BF16): threshold and column crop in place, row crop
                        # applied to exact per-row intersection counts; a ones row in place of a gt gives the area
                        C = hi - lo
                        x1, y1, x2, y2 = boxes[s, :m].unbind(-1)
                        cx = torch.arange(mw, device=dev, dtype=x1.dtype)  # as crop_mask builds them
                        cy = torch.arange(mh, device=dev, dtype=x1.dtype)
                        colthr = torch.where((cx >= x1[..., None]) & (cx < x2[..., None]), 0.0, float("inf"))
                        rows = ((cy >= y1[..., None]) & (cy < y2[..., None])).to(L.dtype).transpose(1, 2)[:, :, None]
                        pm = L.view(C, m, mh, mw).gt_(colthr.to(L.dtype)[:, :, None])  # 0/1, outside columns cleared
                        step = _ROW_BLOCK_MIN // ((G + 1) * m)  # grid rows per product with the least free memory
                        if step < mh:  # else one product per image, so free memory is not queried
                            bits = bits or _index_bits(dev)
                            step = max(1, (1 << (bits - 3)) // ((G + 1) * m))
                        nj = C if G + 1 <= m else 1  # images per gt buffer, which is no larger than the logits
                        gj, garea, acc = L.new_empty(nj, G + 1, mh, mw), [], []
                        gjt, pmt = gj.transpose(1, 2), pm.permute(0, 2, 3, 1)  # (nj, mh, G + 1, mw), (C, mh, mw, m)
                        # 0/1 operands, so each product is a count <= mw <= 2048: exact in FP16 and in FP32 (also with
                        # TF32 or BF16 inputs, which keep 0 and 1, and FP32 accumulation); sums over rows in FP32
                        with autocast(False):
                            for j in range(0, C, nj):
                                gj[:, :G], gj[:, G] = gt_masks[o[j : j + nj]], 1  # slice index: no host transfer
                                garea.append(gj[:, :G].flatten(2).sum(-1, dtype=torch.float))
                                acc += [_row_counts(gjt[u], pmt[j + u], rows[j + u], step) for u in range(nj)]
                        garea, acc = torch.cat(garea), torch.stack(acc)
                        inter = acc[:, :G]
                        ious[s, :, :m] = inter / (garea[..., None] + acc[:, G:] - inter).clamp(min=1)
                        continue
                    pm = L > 0
                    del L
                    pm = crop_mask(pm.view(-1, mh, mw), boxes[s, :m].reshape(-1, 4)).view(pm.shape)
                    gm, pmt = gt_masks[o].flatten(2).to(dtype), pm.to(dtype).transpose(1, 2)
                    with autocast(False):  # intersections over <=2048-pixel blocks are exact FP16 integers, unlike BF16
                        inter = sum((gm[..., k : k + 2048] @ pmt[:, k : k + 2048]).float() for k in range(0, npx, 2048))
                    union = gm.sum(-1, dtype=torch.float)[..., None] + pmt.sum(1, dtype=torch.float)[:, None] - inter
                    ious[s, :, :m] = inter / union.clamp(min=1)
                miou.scatter_(0, sel, ious[r[inv], g[sel], slot[inv]])
            else:  # gather only the pixels inside each anchor's box, row by row, from the same logits
                g0 = c[:, 1].nan_to_num().long() * mw + c[:, 0].nan_to_num().long()  # first kept pixel
                pos = (cnt.cumsum(0) - cnt)[r] + slot  # anchor row in image-rank order
                gs, ws, hs, rs, ss = torch.empty(5, K, dtype=torch.long, device=dev).index_copy_(
                    1, pos, torch.stack([g0, wd, ht, r, slot])
                )  # grid start, width, height, image rank, slot, sorted by `pos`
                pa = pos[inv]
                pp = pa.argsort()
                pa = pa[pp]
                wp, hp = ws[pa], hs[pa]
                # Cumulative sizes: exact integer sums on device, copied to the host once (this route's one extra
                # transfer, so dense calls skip the sort) and never uploaded
                z = cnt.new_zeros(1)
                cAd, cPd, rAd, rPd = cum = [torch.cat([z, v.cumsum(0)]) for v in (ws * hs, wp * hp, hs, hp)]
                cA, cP, rA, rP = np.split(torch.cat(cum).cpu().numpy(), np.cumsum([K + 1, N + 1, K + 1]))
                bits = _index_bits(dev)
                gi = (order[r[inv]] * gt_masks.shape[1] + g[sel])[pp]  # gt_masks may exceed n_max_boxes
                offs, fs = np.cumsum([0, *counts]), torch.empty(2, K, dtype=torch.long, device=dev)
                for lo, hi in chunks:  # per sorted anchor: its chunk's first image rank and anchor count
                    fs[0, offs[lo] : offs[hi]], fs[1, offs[lo] : offs[hi]] = lo, counts[lo]
                ls = ((rs - fs[0]) * fs[1] + ss) * npx + gs  # logit start
                ra = torch.repeat_interleave(torch.arange(K, device=dev), hs, output_size=int(rA[-1]))
                jr = torch.arange(len(ra), device=dev) - rAd[:-1][ra]  # row within its window
                base = (
                    ls[ra] + jr * mw - cAd[:-1][ra] - jr * ws[ra]
                )  # logit index of a row start minus its element index
                rp = torch.repeat_interleave(torch.arange(N, device=dev), hp, output_size=int(rP[-1]))
                jr = torch.arange(len(rp), device=dev) - rPd[:-1][rp]
                gbase = (
                    gi[rp] * npx + gs[pa][rp] + jr * mw - cPd[:-1][rp] - jr * wp[rp]
                )  # the gt mask's row starts, per pair
                win, apx = (
                    torch.empty(int(cA[-1]), dtype=torch.bool, device=dev),
                    torch.zeros(K, device=dev, dtype=torch.float),
                )
                # int32 indices when every flat index (and its running offsets) fits, else int64
                lim, lmax = 2**31 - 1 - npx, max(counts[lo] * (hi - lo) * npx for lo, hi in chunks)
                gflat = gt_masks.reshape(-1)
                iA = torch.int32 if max(lmax, cA[-1]) < lim else torch.long
                iP = torch.int32 if max(gflat.numel(), cA[-1], cP[-1]) < lim else torch.long
                base, gbase = base.to(iA), gbase.to(iP)
                for lo, hi in chunks:
                    L = (coef[lo:hi, : counts[lo]] @ proto[order[lo:hi]].flatten(2)).view(-1)  # logits of images lo..hi
                    for a0, a1 in _runs(cA, offs[lo], offs[hi], 1 << (bits - 4)):
                        (e0, e1), (r0, r1) = cA[[a0, a1]], rA[[a0, a1]]
                        idx = torch.repeat_interleave(base[r0:r1], ws[ra[r0:r1]], output_size=e1 - e0)
                        win[e0:e1] = v = L.index_select(0, idx.add_(torch.arange(e0, e1, device=dev, dtype=iA))) > 0
                        cs = torch.zeros(e1 - e0 + 1, dtype=torch.int32, device=dev)  # <= 2**24 items per run: exact
                        cs[1:] = v.cumsum(0, dtype=torch.int32)
                        apx[a0:a1] = (cs[cAd[a0 + 1 : a1 + 1] - e0] - cs[cAd[a0:a1] - e0]).float()
                    del L  # this chunk's logits are no longer needed
                inter = apx.new_zeros(N)
                for a0, a1 in _runs(cP, 0, N, 1 << (bits - 4)):
                    (e0, e1), (r0, r1) = cP[[a0, a1]], rP[[a0, a1]]
                    x = torch.arange(e0, e1, device=dev, dtype=iP)
                    idx = torch.repeat_interleave(gbase[r0:r1], wp[rp[r0:r1]], output_size=e1 - e0)
                    hit = gflat.index_select(0, idx.add_(x)) != 0
                    off = (cAd[:-1][pa[a0:a1]] - cPd[a0:a1]).to(iP)
                    idx = torch.repeat_interleave(off, wp[a0:a1] * hp[a0:a1], output_size=e1 - e0)
                    hit &= win.index_select(0, idx.add_(x))
                    cs = torch.zeros(e1 - e0 + 1, dtype=torch.int32, device=dev)
                    cs[1:] = hit.cumsum(0, dtype=torch.int32)
                    inter[a0:a1] = (cs[cPd[a0 + 1 : a1 + 1] - e0] - cs[cPd[a0:a1] - e0]).float()
                gr = gt_masks.reshape(-1, npx).split(
                    max(1, (1 << bits) // npx)
                )  # every mask, so no unique and no host transfer
                garea = torch.cat([q.sum(-1, dtype=torch.float) for q in gr])[gi]
                miou[sel[pp]] = (inter / (garea + apx[pa] - inter).clamp(min=1)).to(miou.dtype)
        return (iou + miou) / 2


_DENSE_PIXELS = 1 << 25  # anchor pixels up to which the dense decode is used whatever the windows hold
_PRODUCT_PIXELS = 1 << 27  # mask pixels per matrix product
_ROW_BLOCK_GTS = 64  # most gts per image for row blocks; their counting grows with gts x anchors
_ROW_BLOCK_MIN = (
    1 << 20
)  # fewest mask pixels per product for row blocks; also their product size with least free memory


def _exact_domain(proto, pd_bboxes, mask_scale):
    """Return True if the crop-window and row-block routes give the dense decode's bits (shapes and dtypes only).

    The grid must hold at most 2**24 pixels, so every count and area is an exact FP32 integer; every grid coordinate
    must be exact in the box dtype (FP16: grid side <= 2048, BF16: <= 256); and no autocast may be active on a non-CUDA
    device, since ``autocast(False)`` disables CUDA autocast only.
    """
    mh, mw = proto.shape[-2:]
    bdt = pd_bboxes.dtype
    if mh * mw > 1 << 24 or torch.promote_types(bdt, mask_scale.dtype) != bdt or not bdt.is_floating_point:
        return False
    if max(mh, mw) > round(2 / torch.finfo(bdt).eps):
        return False
    dt = proto.device.type
    try:
        return dt == "cuda" or not torch.is_autocast_enabled(dt)
    except (TypeError, RuntimeError):  # torch < 2.4: no device-type query; only CPU autocast can be checked
        return dt == "cpu" and not torch.is_autocast_cpu_enabled()


def _index_bits(device):
    """Return log2 of the element budget of the integer index buffers (23 to 27), from free memory on CUDA.

    Free memory sizes these buffers and the grid rows per row-block product only, never the matrix products.
    """
    free = torch.cuda.mem_get_info(device)[0] // 2 - (32 << 20) if device.type == "cuda" else 1 << 27
    return min(27, max(23, (max(free, 0) // 4).bit_length() - 1))


def _row_counts(g, p, w, step):
    """Return the sum over grid rows of ``w * (g @ p)`` in FP32, with `step` grid rows per batched matrix product.

    `g` (mh, G, mw) and `p` (mh, mw, m) hold 0/1 values, so each product is an exact count; `w` (mh, 1, m) marks the
    grid rows inside each anchor's box.
    """
    if step >= len(g):
        return torch.bmm(g, p).mul_(w).sum(0, dtype=torch.float)
    k = range(0, len(g), step)
    return sum(torch.bmm(g[i : i + step], p[i : i + step]).mul_(w[i : i + step]).sum(0, dtype=torch.float) for i in k)


def _runs(cum, a, b, cap):
    """Yield runs (a, e) of items [a, b) holding at most `cap` elements each; `cum` is the cumulative size from 0."""
    while a < b:
        e = min(max(int(np.searchsorted(cum, cum[a] + cap, "right")) - 1, a + 1), b)
        if cum[e] > cum[a]:
            yield a, e
        a = e


class RotatedTaskAlignedAssigner(TaskAlignedAssigner):
    """Assigns ground-truth objects to rotated bounding boxes using a task-aligned metric."""

    def iou_calculation(self, gt_bboxes, pd_bboxes):
        """Calculate probabilistic IoU (ProbIoU) for rotated bounding boxes, clamped to be non-negative."""
        return probiou(gt_bboxes, pd_bboxes).squeeze(-1).clamp_(0)

    def select_candidates_in_gts(self, xy_centers, gt_bboxes, mask_gt):
        """Select positive anchor centers within rotated ground truth bounding boxes.

        Args:
            xy_centers (torch.Tensor): Anchor center coordinates with shape (h*w, 2).
            gt_bboxes (torch.Tensor): Ground truth bounding boxes in xywhr format with shape (b, n_boxes, 5).
            mask_gt (torch.Tensor): Mask for valid ground truth boxes with shape (b, n_boxes, 1).

        Returns:
            (torch.Tensor): Boolean mask of positive anchors with shape (b, n_boxes, h*w).
        """
        gt_bboxes_clone = gt_bboxes.clone()
        wh_mask = gt_bboxes_clone[..., 2:4] < self.stride_val
        gt_bboxes_clone[..., 2:4] = torch.where(
            (wh_mask * mask_gt).bool(),
            torch.tensor(self.stride_val, dtype=gt_bboxes_clone.dtype, device=gt_bboxes_clone.device),
            gt_bboxes_clone[..., 2:4],
        )

        # (b, n_boxes, 5) --> (b, n_boxes, 4, 2)
        corners = xywhr2xyxyxyxy(gt_bboxes_clone)
        # (b, n_boxes, 1, 2)
        a, b, _, d = corners.split(1, dim=-2)
        ab = b - a
        ad = d - a

        # (b, n_boxes, h*w) per coordinate
        apx = xy_centers[:, 0] - a[..., 0]
        apy = xy_centers[:, 1] - a[..., 1]
        norm_ab = (ab * ab).sum(dim=-1)
        norm_ad = (ad * ad).sum(dim=-1)
        ap_dot_ab = apx * ab[..., 0] + apy * ab[..., 1]
        ap_dot_ad = apx * ad[..., 0] + apy * ad[..., 1]
        return (ap_dot_ab >= 0) & (ap_dot_ab <= norm_ab) & (ap_dot_ad >= 0) & (ap_dot_ad <= norm_ad)  # is_in_box


def make_anchors(feats, strides, grid_cell_offset=0.5):
    """Generate anchor points and stride tensors from feature maps.

    Args:
        feats (list[torch.Tensor] | torch.Tensor): Feature maps with shape (b, c, h, w) per level, or a tensor of
            per-level (h, w) sizes.
        strides (torch.Tensor | list): Stride of each feature level.
        grid_cell_offset (float): Offset added to grid cell indices, 0.5 for cell centers.

    Returns:
        anchor_points (torch.Tensor): Anchor points in grid units with shape (N, 2), where N is the sum of h*w over all
            levels.
        stride_tensor (torch.Tensor): Stride of each anchor point with shape (N, 1).
    """
    anchor_points, stride_tensor = [], []
    assert feats is not None
    dtype = feats[0].dtype
    for i in range(len(feats)):  # use len(feats) to avoid TracerWarning from iterating over strides tensor
        stride = strides[i]
        h, w = feats[i].shape[2:] if isinstance(feats, list) else (int(feats[i][0]), int(feats[i][1]))
        # no cumsum (nondeterministic on CUDA), no device= (baked into traces), no out= (does not convert to CoreML)
        sx = torch.arange(w).type_as(feats[0]) + grid_cell_offset  # shift x
        sy = torch.arange(h).type_as(feats[0]) + grid_cell_offset  # shift y
        sy, sx = torch.meshgrid(sy, sx, indexing="ij") if TORCH_1_11 else torch.meshgrid(sy, sx)
        anchor_points.append(torch.stack((sx, sy), -1).view(-1, 2))
        stride_tensor.append(feats[0].new_full((h * w, 1), stride, dtype=dtype))
    return torch.cat(anchor_points), torch.cat(stride_tensor)


def dist2bbox(distance, anchor_points, xywh=True, dim=-1):
    """Transform distance (ltrb) to box (xywh or xyxy).

    Args:
        distance (torch.Tensor): Left, top, right, bottom distances from the anchor points with size 4 along dim.
        anchor_points (torch.Tensor): Anchor points with size 2 along dim.
        xywh (bool): Whether to return boxes in xywh format (True) or xyxy format (False).
        dim (int): Dimension along which to split and concatenate.

    Returns:
        (torch.Tensor): Decoded bounding boxes.
    """
    lt, rb = distance.chunk(2, dim)
    x1y1 = anchor_points - lt
    x2y2 = anchor_points + rb
    if xywh:
        c_xy = (x1y1 + x2y2) / 2
        wh = x2y2 - x1y1
        return torch.cat([c_xy, wh], dim)  # xywh bbox
    return torch.cat((x1y1, x2y2), dim)  # xyxy bbox


def bbox2dist(anchor_points: torch.Tensor, bbox: torch.Tensor, reg_max: int | None = None) -> torch.Tensor:
    """Transform bbox (xyxy) to distance (ltrb).

    Args:
        anchor_points (torch.Tensor): Anchor points with shape (..., 2).
        bbox (torch.Tensor): Bounding boxes in xyxy format with shape (..., 4).
        reg_max (int, optional): If provided, distances are clamped to [0, reg_max - 0.01].

    Returns:
        (torch.Tensor): Left, top, right, bottom distances with shape (..., 4).
    """
    x1y1, x2y2 = bbox.chunk(2, -1)
    dist = torch.cat((anchor_points - x1y1, x2y2 - anchor_points), -1)
    if reg_max is not None:
        dist = dist.clamp_(0, reg_max - 0.01)  # dist (lt, rb)
    return dist


def dist2rbox(pred_dist, pred_angle, anchor_points, dim=-1):
    """Decode predicted rotated bounding box coordinates from anchor points and distribution.

    Args:
        pred_dist (torch.Tensor): Predicted left, top, right, bottom distances with shape (bs, h*w, 4).
        pred_angle (torch.Tensor): Predicted angle with shape (bs, h*w, 1).
        anchor_points (torch.Tensor): Anchor points with shape (h*w, 2).
        dim (int, optional): Dimension along which to split.

    Returns:
        (torch.Tensor): Predicted rotated bounding boxes in xywh format (angle excluded) with shape (bs, h*w, 4).
    """
    lt, rb = pred_dist.split(2, dim=dim)
    cos, sin = torch.cos(pred_angle), torch.sin(pred_angle)
    # (bs, h*w, 1)
    xf, yf = ((rb - lt) / 2).split(1, dim=dim)
    x, y = xf * cos - yf * sin, xf * sin + yf * cos
    xy = torch.cat([x, y], dim=dim) + anchor_points
    return torch.cat([xy, lt + rb], dim=dim)


def rbox2dist(
    target_bboxes: torch.Tensor,
    anchor_points: torch.Tensor,
    target_angle: torch.Tensor,
    dim: int = -1,
    reg_max: int | None = None,
):
    """Transform rotated bounding box (xywh) to distance (ltrb). This is the inverse of dist2rbox.

    Args:
        target_bboxes (torch.Tensor): Target rotated bounding boxes with shape (bs, h*w, 4), format [x, y, w, h].
        anchor_points (torch.Tensor): Anchor points with shape (h*w, 2).
        target_angle (torch.Tensor): Target angle with shape (bs, h*w, 1).
        dim (int, optional): Dimension along which to split.
        reg_max (int, optional): Maximum regression value for clamping.

    Returns:
        (torch.Tensor): Rotated distance with shape (bs, h*w, 4), format [l, t, r, b].
    """
    xy, wh = target_bboxes.split(2, dim=dim)
    offset = xy - anchor_points  # (bs, h*w, 2)
    offset_x, offset_y = offset.split(1, dim=dim)
    cos, sin = torch.cos(target_angle), torch.sin(target_angle)
    xf = offset_x * cos + offset_y * sin
    yf = -offset_x * sin + offset_y * cos

    w, h = wh.split(1, dim=dim)
    target_l = w / 2 - xf
    target_t = h / 2 - yf
    target_r = w / 2 + xf
    target_b = h / 2 + yf

    dist = torch.cat([target_l, target_t, target_r, target_b], dim=dim)
    if reg_max is not None:
        dist = dist.clamp_(0, reg_max - 0.01)

    return dist
