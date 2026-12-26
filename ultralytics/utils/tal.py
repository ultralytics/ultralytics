# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import torch
from torch import nn

from . import LOGGER
from .metrics import bbox_iou, probiou
from .ops import crop_mask, xywh2xyxy, xywhr2xyxyxyxy, xyxy2xywh
from .torch_utils import TORCH_1_11, autocast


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
        reg_max (int): Number of DFL bins of the head, 1 without DFL.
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
        reg_max: int = 16,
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
            reg_max (int, optional): Number of DFL bins of the head, 1 without DFL.
        """
        super().__init__()
        self.topk = topk
        self.topk2 = topk2 or topk
        self.num_classes = num_classes
        self.alpha = alpha
        self.beta = beta
        self.stride = stride if stride is not None else [8, 16, 32]
        self.stride_val = self.stride[1] if len(self.stride) > 1 else self.stride[0]
        self.reg_max = reg_max
        self.eps = eps
        self._oom_warned = False

    @torch.no_grad()
    def forward(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt, anc_strides, **extra):
        """Compute the task-aligned assignment.

        Args:
            pd_scores (torch.Tensor): Predicted classification scores with shape (bs, num_total_anchors, num_classes).
            pd_bboxes (torch.Tensor): Predicted bounding boxes with shape (bs, num_total_anchors, 4).
            anc_points (torch.Tensor): Anchor points with shape (num_total_anchors, 2).
            gt_labels (torch.Tensor): Ground truth labels with shape (bs, n_max_boxes, 1).
            gt_bboxes (torch.Tensor): Ground truth boxes with shape (bs, n_max_boxes, 4).
            mask_gt (torch.Tensor): Mask for valid ground truth boxes with shape (bs, n_max_boxes, 1).
            anc_strides (torch.Tensor): Stride of each anchor with shape (num_total_anchors,).
            **extra (torch.Tensor): Batch-first tensors passed through to `pair_overlaps`.

        Returns:
            target_labels (torch.Tensor): Target labels with shape (bs, num_total_anchors).
            target_bboxes (torch.Tensor): Target bounding boxes with shape (bs, num_total_anchors, 4).
            target_scores (torch.Tensor): Target scores with shape (bs, num_total_anchors, num_classes).
            fg_mask (torch.Tensor): Foreground mask with shape (bs, num_total_anchors).
            target_gt_idx (torch.Tensor): Target ground truth indices with shape (bs, num_total_anchors).

        Notes:
            Batches above 2^24 (image, gt, anchor) pairs may be assigned in chunks of images sorted by ground-truth
            count, and on an out-of-memory error one image at a time.

        References:
            https://github.com/Nioolek/PPYOLOE_pytorch/blob/master/ppyoloe/assigner/tal_assigner.py
        """
        self.bs, _, self.num_classes = pd_scores.shape
        self.n_max_boxes = gt_bboxes.shape[1]
        self.anc_strides = anc_strides
        if self.n_max_boxes == 0:
            return (
                torch.full_like(pd_scores[..., 0], self.num_classes),
                torch.zeros_like(pd_bboxes),
                torch.zeros_like(pd_scores),
                torch.zeros_like(pd_scores[..., 0], dtype=torch.bool),
                torch.zeros_like(pd_scores[..., 0]),
            )

        bs, n_max_boxes, na = self.bs, self.n_max_boxes, pd_scores.shape[1]
        # (image, gt, anchor) pairs at once, one image at a time after an OOM; MPS first runs its 2^n padding (#26742)
        for budget in (bs * n_max_boxes * na if mask_gt.device.type == "mps" else 1 << 24, 0):
            results = result = output = x = None  # the retry runs outside the except block, so this frees the attempt
            try:
                chunks = []
                if bs * n_max_boxes * na > budget:
                    last = mask_gt.squeeze(-1).bool().mul(torch.arange(1, n_max_boxes + 1, device=mask_gt.device))
                    last = last.amax(1).clamp_(min=1)
                    if not budget:  # views of the batch, in its own order
                        chunks = [(slice(i, i + 1), 1, n) for i, n in enumerate(last.tolist())]
                    else:  # images sorted by last real gt, each chunk padded to its own largest
                        order = last.sort(descending=True)
                        counts, i = order.values.tolist(), 0
                        while i < bs:
                            k = min(bs - i, max(1, budget // (counts[i] * na)))
                            chunks.append((order.indices[i : i + k], k, counts[i]))
                            i += k
                saved = (bs * n_max_boxes - sum(k * n for _, k, n in chunks)) * na
                if not chunks or saved < len(chunks) * (budget // 4):  # each launch costs ~budget / 4 pairs of work
                    return self._forward(pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt, **extra)
                for idx, self.bs, self.n_max_boxes in chunks:
                    gt = (x[idx, : self.n_max_boxes] for x in (gt_labels, gt_bboxes, mask_gt))
                    result = self._forward(
                        pd_scores[idx], pd_bboxes[idx], anc_points, *gt, **{k: v[idx] for k, v in extra.items()}
                    )
                    if results is None:
                        results = tuple(x.new_empty((bs, *x.shape[1:])) for x in result)
                    for output, x in zip(results, result):
                        output[idx] = x
                return results
            except RuntimeError as e:
                if not budget or "out of memory" not in str(e).lower():
                    raise
            finally:
                self.bs, self.n_max_boxes = bs, n_max_boxes
            if not self._oom_warned:
                LOGGER.warning(
                    f"{mask_gt.device.type.upper()} out of memory in TaskAlignedAssigner with batch_size={bs} and "
                    f"max_num_obj={n_max_boxes}; retrying one image at a time. Model forward batch size is unchanged."
                )
                self._oom_warned = True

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
        mask_gt = mask_gt.bool()
        mask_in_gts = self.select_candidates_in_gts(anc_points, gt_bboxes, mask_gt) & mask_gt
        # Get anchor_align metric, (b, max_num_obj, h*w)
        align_metric, overlaps = self.get_box_metrics(pd_scores, pd_bboxes, gt_labels, gt_bboxes, mask_in_gts, **extra)
        # Get topk_metric mask, (b, max_num_obj, h*w)
        mask_topk = self.select_topk_candidates(align_metric, topk_mask=mask_gt.expand(-1, -1, self.topk))
        # Merge all mask to a final mask, (b, max_num_obj, h*w)
        mask_pos = mask_topk.mul_(mask_in_gts)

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
        return count_tensor.eq_(1)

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

        target_scores = target_labels.new_zeros((*target_labels.shape, self.num_classes), dtype=torch.int8)
        index = target_labels.unsqueeze(-1)
        if target_scores.is_cuda and torch.are_deterministic_algorithms_enabled():
            # A tensor source triggers a costly deterministic sort on CUDA.
            target_scores.scatter_(2, index, 1)
            target_scores.masked_fill_((fg_mask <= 0).unsqueeze(-1), 0)
        else:
            target_scores.scatter_(2, index, (fg_mask > 0).to(torch.int8).unsqueeze(-1))

        return target_labels, target_bboxes, target_scores

    def widen_thin_boxes(self, wh, mask_gt):
        """Widen thin ground truth boxes in place and return the finest stride that may predict each one.

        An anchor reaches reg_max - 1 strides to each side (the DFL range), so a long box needs a coarse level. The
        centers of that level can all miss a thin box, which finer levels would then cut short. A DFL box also has to
        contain its center, so boxes under a third of a cell thick stay on finer levels: the coarse one could more than
        double them.

        Args:
            wh (torch.Tensor): Ground truth box sides in pixels, shape (b, n_boxes, 2), modified in place.
            mask_gt (torch.Tensor): Mask for valid ground truth boxes, shape (b, n_boxes, 1).

        Returns:
            (torch.Tensor): Finest stride open to each box, shape (b, n_boxes, 1), or 0 for boxes that were not widened.
        """
        short, long = wh.amin(-1, keepdim=True), wh.amax(-1, keepdim=True)
        stride = torch.full_like(short, self.stride[0])
        reach = 2 * (self.reg_max - 1) or 30  # strides per box, heads without DFL also cut long boxes on fine levels
        for fine, coarse in zip(self.stride, self.stride[1:]):
            stride.masked_fill_((long > reach * fine) & (short > coarse / 3), coarse)
        floor = (stride * 1.001).clamp(min=self.stride_val) * mask_gt  # over one cell, so a center is always inside
        stride *= short < floor
        wh.copy_(torch.maximum(wh, floor))  # no masked_fill_ on this view: wrong on MPS with torch<2.5
        return stride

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
            - Thin boxes are first widened about their center by widen_thin_boxes.
        """
        gt_bboxes_xywh = xyxy2xywh(gt_bboxes)
        min_stride = self.widen_thin_boxes(gt_bboxes_xywh[..., 2:], mask_gt)
        gt_bboxes = xywh2xyxy(gt_bboxes_xywh)

        lt, rb = gt_bboxes.unsqueeze(2).chunk(2, 3)  # (b, n_boxes, 1, 2) left-top, right-bottom
        mask = xy_centers[:, 0] - lt[..., 0] > eps
        mask &= xy_centers[:, 1] - lt[..., 1] > eps
        mask &= rb[..., 0] - xy_centers[:, 0] > eps
        mask &= rb[..., 1] - xy_centers[:, 1] > eps
        mask &= self.anc_strides >= min_stride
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
        # Clear one positive per anchor. A remaining positive means a conflict, without summing an int64 mask.
        # NPU aclnnMaxDim lacks INT8 through CANN 9.1.1.
        dtype = torch.int64 if mask_pos.device.type == "npu" else mask_pos.dtype
        mask = mask_pos.to(dtype, copy=True)
        fg_mask, target_gt_idx = mask.max(1, keepdim=True)
        mask.scatter_(1, target_gt_idx, 0)
        multi = mask.amax(1, keepdim=True).bool()
        target_gt_idx = torch.where(multi, overlaps.max(1, keepdim=True).indices, target_gt_idx)
        # A scalar scatter avoids sorting all anchor indices in deterministic CUDA mode.
        mask = mask.zero_().scatter_(1, target_gt_idx, 1).mul_(fg_mask).to(mask_pos.dtype)

        if self.topk2 != self.topk:
            top = torch.topk(align_metric * mask, self.topk2, dim=-1).indices
            mask *= torch.zeros_like(mask).scatter_(-1, top, 1)
            # Filtering can drop the winner but cannot assign the anchor to another ground truth.
            fg_mask = mask.gather(1, target_gt_idx).to(dtype)
            target_gt_idx.masked_fill_(fg_mask == 0, 0)
        return target_gt_idx.squeeze(1), fg_mask.squeeze(1), mask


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
            r, counts = order.argsort()[ub], n[order].tolist()
            coef = pd_coef.new_zeros(self.bs, counts[0], pd_coef.shape[-1])
            boxes = pd_bboxes.new_zeros(self.bs, counts[0], 4)
            row = (r * counts[0] + slot)[:, None]
            coef.view(-1, coef.shape[-1]).scatter_(0, row.expand(-1, coef.shape[-1]), pd_coef[ub, ua])
            boxes.view(-1, 4).scatter_(0, row.expand(-1, 4), pd_bboxes[ub, ua] * mask_scale[ub])
            dtype = torch.half if proto.device.type == "cuda" else torch.float
            ious = iou.new_zeros(self.bs, gt_masks.shape[1], counts[0])  # gt_masks may exceed n_max_boxes
            i = 0
            while i < self.bs and counts[i]:
                m = counts[i]
                s = slice(i, i + max(1, (1 << 27) // (m * mh * mw)))  # ~128M mask pixels per chunk
                o = order[s]
                pm = (coef[s, :m] @ proto[o].flatten(2)) > 0
                pm = crop_mask(pm.view(-1, mh, mw), boxes[s, :m].reshape(-1, 4)).view(pm.shape)
                gm, pmt = gt_masks[o].flatten(2).to(dtype), pm.to(dtype).transpose(1, 2)
                blk = mh * mw if proto.device.type in {"cpu", "mps"} and mh * mw <= 1 << 24 else 2048  # exact FP32 sums
                with autocast(
                    False, device=proto.device.type
                ):  # intersections over <=2048-pixel blocks are exact FP16 integers, unlike BF16
                    inter = sum((gm[..., k : k + blk] @ pmt[:, k : k + blk]).float() for k in range(0, mh * mw, blk))
                union = gm.sum(-1, dtype=torch.float)[..., None] + pmt.sum(1, dtype=torch.float)[:, None] - inter
                ious[s, :, :m] = inter / union.clamp(min=1)
                i = s.stop
            miou.scatter_(0, sel, ious[r[inv], g[sel], slot[inv]])
        return (iou + miou) / 2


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
        min_stride = self.widen_thin_boxes(gt_bboxes_clone[..., 2:4], mask_gt)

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
        # Reuse the offsets on their last read. Keep separate products so rounding at box edges stays unchanged.
        ap_dot_ab = (apx * ab[..., 0]).add_(apy * ab[..., 1])
        ap_dot_ad = apx.mul_(ad[..., 0]).add_(apy.mul_(ad[..., 1]))
        is_in_box = (ap_dot_ab >= 0) & (ap_dot_ab <= norm_ab) & (ap_dot_ad >= 0) & (ap_dot_ad <= norm_ad)
        return is_in_box & (self.anc_strides >= min_stride)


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
