# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Model validation metrics."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from ultralytics.utils import LOGGER, DataExportMixin, SimpleClass, TryExcept
from ultralytics.utils.ops import xywhr2xyxyxyxy
from ultralytics.utils.plots import Plots
from ultralytics.utils.torch_utils import autocast

OKS_SIGMA = (
    np.array(
        [0.26, 0.25, 0.25, 0.35, 0.35, 0.79, 0.79, 0.72, 0.72, 0.62, 0.62, 1.07, 1.07, 0.87, 0.87, 0.89, 0.89],
        dtype=np.float32,
    )
    / 10.0
)
RLE_WEIGHT = np.array(
    [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.2, 1.2, 1.5, 1.5, 1.0, 1.0, 1.2, 1.2, 1.5, 1.5], dtype=np.float32
)
CITYSCAPES_WEIGHT = np.array(
    [
        0.8373,
        0.918,
        0.866,
        1.0345,
        1.0166,
        0.9969,
        0.9754,
        1.0489,
        0.8786,
        1.0023,
        0.9539,
        0.9843,
        1.1116,
        0.9037,
        1.0865,
        1.0955,
        1.0865,
        1.1529,
        1.0507,
    ]
)


def bbox_ioa(box1: np.ndarray, box2: np.ndarray, iou: bool = False, eps: float = 1e-7) -> np.ndarray:
    """Calculate the intersection over box2 area given box1 and box2.

    Args:
        box1 (np.ndarray): A numpy array of shape (N, 4) representing N bounding boxes in x1y1x2y2 format.
        box2 (np.ndarray): A numpy array of shape (M, 4) representing M bounding boxes in x1y1x2y2 format.
        iou (bool, optional): Calculate the standard IoU if True else return inter_area/box2_area.
        eps (float, optional): A small value to avoid division by zero.

    Returns:
        (np.ndarray): A numpy array of shape (N, M) representing the intersection over box2 area, or the IoU if
            iou=True.
    """
    inter_area = _box_intersection(box1, box2)
    area = (box2[:, 2] - box2[:, 0]) * (box2[:, 3] - box2[:, 1])
    if iou:
        box1_area = (box1[:, 2] - box1[:, 0]) * (box1[:, 3] - box1[:, 1])
        area = area + box1_area[:, None] - inter_area

    # Intersection over box2 area
    return inter_area / (area + eps)


def _box_intersection(box1: np.ndarray, box2: np.ndarray) -> np.ndarray:
    """Return pairwise intersection areas for two sets of xyxy boxes."""
    x1, y1, x2, y2 = box1.T
    x3, y3, x4, y4 = np.ascontiguousarray(box2.T)  # unit stride speeds up broadcasting
    return (np.minimum(x2[:, None], x4) - np.maximum(x1[:, None], x3)).clip(0) * (
        np.minimum(y2[:, None], y4) - np.maximum(y1[:, None], y3)
    ).clip(0)


def _signed_area(poly: np.ndarray) -> np.ndarray:
    """Return signed areas of convex polygons with shape (..., K, 2)."""
    return 0.5 * (
        poly[..., 0] * np.roll(poly[..., 1], -1, axis=-1)
        - poly[..., 1] * np.roll(poly[..., 0], -1, axis=-1)
    ).sum(-1)


def _polygon_intersection(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Return pairwise intersection areas for convex float32 polygons via vectorized Sutherland-Hodgman clipping.

    Replaces ``cv2.intersectConvexConvex``, which miscomputes intersections for some parallel rotated rectangles
    (https://github.com/opencv/opencv/issues/22812, https://github.com/ultralytics/ultralytics/issues/28018).
    """
    lo, hi = np.maximum(p1.min(1)[:, None], p2.min(1)), np.minimum(p1.max(1)[:, None], p2.max(1))
    inter = np.zeros((len(p1), len(p2)), dtype=np.float32)
    ii, jj = np.nonzero((hi > lo).all(-1))  # only pairs whose axis-aligned extents overlap
    if not len(ii):
        return inter
    subj, clip = p1[ii].astype(np.float64), p2[jj].astype(np.float64)
    subj = np.where((_signed_area(subj) < 0)[:, None, None], subj[:, ::-1, :], subj)
    clip = np.where((_signed_area(clip) < 0)[:, None, None], clip[:, ::-1, :], clip)
    P, idx = len(ii), np.arange(len(ii))
    out = np.zeros((P, 2 * subj.shape[1], 2), dtype=np.float64)
    out[:, : subj.shape[1], :] = subj
    cnt = np.full(P, subj.shape[1], dtype=np.int32)
    for e in range(clip.shape[1]):
        a = clip[:, e, :]
        edge = clip[:, (e + 1) % clip.shape[1], :] - a
        nxt, ncnt = np.zeros_like(out), np.zeros(P, dtype=np.int32)
        for k in range(out.shape[1]):
            valid = k < cnt
            cur = out[:, k, :]
            prev = np.where(k == 0, out[idx, np.maximum(cnt - 1, 0)], out[:, k - 1, :])
            cur_s = np.where(valid, edge[:, 0] * (cur[:, 1] - a[:, 1]) - edge[:, 1] * (cur[:, 0] - a[:, 0]), 0.0)
            prev_s = np.where(valid, edge[:, 0] * (prev[:, 1] - a[:, 1]) - edge[:, 1] * (prev[:, 0] - a[:, 0]), 0.0)
            cross = valid & ((cur_s >= 0) != (prev_s >= 0))
            if cross.any():
                ci = np.flatnonzero(cross)
                t = prev_s[ci] / (prev_s[ci] - cur_s[ci])
                nxt[ci, ncnt[ci], :] = prev[ci] + t[:, None] * (cur[ci] - prev[ci])
                ncnt[ci] += 1
            inside = valid & (cur_s >= 0)
            if inside.any():
                ci = np.flatnonzero(inside)
                nxt[ci, ncnt[ci], :] = cur[ci]
                ncnt[ci] += 1
        out, cnt = nxt, ncnt
    pad = np.arange(out.shape[1])[None, :] >= cnt[:, None]
    out = np.where(pad[:, :, None], out[:, :1, :], out)
    area = 0.5 * np.abs(
        (out[..., 0] * np.roll(out[..., 1], -1, axis=1) - out[..., 1] * np.roll(out[..., 0], -1, axis=1)).sum(1)
    )
    inter[ii, jj] = area.astype(np.float32)
    return inter


def _match_iou(iou: np.ndarray, thresholds: np.ndarray, ignore=None, crowd=None) -> np.ndarray:
    """Greedily match ranked detections at each threshold, preferring ordinary targets and allowing crowd reuse."""
    result = np.zeros((iou.shape[1], len(thresholds)), dtype=bool if ignore is None else np.int8)
    matched = np.zeros((iou.shape[0], len(thresholds)), dtype=bool)
    has_ignored = ignore is not None and ignore.any()
    cols = np.arange(len(thresholds))
    for j in np.flatnonzero((iou >= thresholds.min()).any(0)):
        available = np.where(matched, 0, iou[:, j, None])
        if has_ignored:
            available[ignore] *= ~(available[~ignore] >= thresholds).any(0)
        k = available.argmax(0)
        hits = available[k, cols] >= thresholds
        result[j] = hits
        if has_ignored:
            result[j, ignore[k]] *= -1
            hits &= ~crowd[k]
        matched[k, cols] |= hits
    return result


def box_iou(box1: torch.Tensor, box2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Calculate intersection-over-union (IoU) of boxes.

    Args:
        box1 (torch.Tensor): A tensor of shape (N, 4) representing N bounding boxes in (x1, y1, x2, y2) format, or (N,
            5) representing N rotated boxes in (x, y, w, h, r) format.
        box2 (torch.Tensor): A tensor of shape (M, 4) or (M, 5), in the same format as box1.
        eps (float, optional): A small value to avoid division by zero.

    Returns:
        (torch.Tensor): An NxM tensor containing the pairwise IoU values for every element in box1 and box2.

    Notes:
        Rotated boxes are scored by the exact area of their polygon intersection on the CPU, as in the DOTA evaluation.

    References:
        https://github.com/pytorch/vision/blob/main/torchvision/ops/boxes.py
    """
    if box1.shape[-1] == 5:
        b1, b2 = box1.float().cpu(), box2.float().cpu()
        inter = _polygon_intersection(xywhr2xyxyxyxy(b1).numpy(), xywhr2xyxyxyxy(b2).numpy())
        a1, a2 = b1[:, 2:4].prod(1).numpy(), b2[:, 2:4].prod(1).numpy()  # numpy: dense torch CPU ops are slower here
        return torch.from_numpy(inter / (a1[:, None] + a2 - inter + eps)).to(box1.device)
    a, b = box1.float().T, box2.float().T
    # Skip CUDA copies during evaluation. Contiguous rows speed up CPU and MPS and preserve gradient reduction order.
    if not a.is_cuda or a.requires_grad or b.requires_grad:
        a, b = a.contiguous(), b.contiguous()
    a1, a2 = a.unsqueeze(2).chunk(2, 0)
    b1, b2 = b.unsqueeze(1).chunk(2, 0)
    wh, wh1, wh2 = (torch.min(a2, b2) - torch.max(a1, b1)).clamp_(0), a2 - a1, b2 - b1
    inter = wh[0] * wh[1]  # avoid prod(0): MPS compiles a reduction graph per input shape
    return inter / (wh1[0] * wh1[1] + wh2[0] * wh2[1] - inter + eps)


def bbox_iou(
    box1: torch.Tensor,
    box2: torch.Tensor,
    xywh: bool = True,
    GIoU: bool = False,
    DIoU: bool = False,
    CIoU: bool = False,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Calculate the Intersection over Union (IoU) between bounding boxes.

    This function supports various shapes for `box1` and `box2` as long as the last dimension is 4. For instance, you
    may pass tensors shaped like (4,), (N, 4), (B, N, 4), or (B, N, 1, 4). Internally, the code will split the last
    dimension into (x, y, w, h) if `xywh=True`, or (x1, y1, x2, y2) if `xywh=False`.

    Args:
        box1 (torch.Tensor): A tensor representing one or more bounding boxes, with the last dimension being 4.
        box2 (torch.Tensor): A tensor representing one or more bounding boxes, with the last dimension being 4.
        xywh (bool, optional): If True, input boxes are in (x, y, w, h) format. If False, input boxes are in (x1, y1,
            x2, y2) format.
        GIoU (bool, optional): If True, calculate Generalized IoU.
        DIoU (bool, optional): If True, calculate Distance IoU.
        CIoU (bool, optional): If True, calculate Complete IoU.
        eps (float, optional): A small value to avoid division by zero.

    Returns:
        (torch.Tensor): IoU, GIoU, DIoU, or CIoU values depending on the specified flags.
    """
    box1, box2 = box1.float(), box2.float()  # FP16 gives NaN gradients for a box without height
    # Get the coordinates of bounding boxes
    if xywh:  # transform from xywh to xyxy
        (x1, y1, w1, h1), (x2, y2, w2, h2) = box1.chunk(4, -1), box2.chunk(4, -1)
        w1_, h1_, w2_, h2_ = w1 / 2, h1 / 2, w2 / 2, h2 / 2
        b1_x1, b1_x2, b1_y1, b1_y2 = x1 - w1_, x1 + w1_, y1 - h1_, y1 + h1_
        b2_x1, b2_x2, b2_y1, b2_y2 = x2 - w2_, x2 + w2_, y2 - h2_, y2 + h2_
    else:  # x1, y1, x2, y2 = box1
        b1_x1, b1_y1, b1_x2, b1_y2 = box1.chunk(4, -1)
        b2_x1, b2_y1, b2_x2, b2_y2 = box2.chunk(4, -1)
        w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1 + eps
        w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1 + eps

    # Intersection area
    inter = (b1_x2.minimum(b2_x2) - b1_x1.maximum(b2_x1)).clamp_(0) * (
        b1_y2.minimum(b2_y2) - b1_y1.maximum(b2_y1)
    ).clamp_(0)

    # Union Area
    union = w1 * h1 + w2 * h2 - inter + eps

    # IoU
    iou = inter / union
    if CIoU or DIoU or GIoU:
        cw = b1_x2.maximum(b2_x2) - b1_x1.minimum(b2_x1)  # convex (smallest enclosing box) width
        ch = b1_y2.maximum(b2_y2) - b1_y1.minimum(b2_y1)  # convex height
        if CIoU or DIoU:  # Distance or Complete IoU https://arxiv.org/abs/1911.08287v1
            c2 = cw.pow(2) + ch.pow(2) + eps  # convex diagonal squared
            rho2 = (
                (b2_x1 + b2_x2 - b1_x1 - b1_x2).pow(2) + (b2_y1 + b2_y2 - b1_y1 - b1_y2).pow(2)
            ) / 4  # center dist**2
            if CIoU:  # https://github.com/Zzh-tju/DIoU-SSD-pytorch/blob/master/utils/box/box_utils.py#L47
                v = (4 / math.pi**2) * ((w2 / h2).atan() - (w1 / h1).atan()).pow(2)
                with torch.no_grad():
                    alpha = v / (1 - iou + v + eps)
                return iou - (rho2 / c2 + v * alpha)  # CIoU
            return iou - rho2 / c2  # DIoU
        c_area = cw * ch + eps  # convex area
        return iou - (c_area - union) / c_area  # GIoU https://arxiv.org/pdf/1902.09630.pdf
    return iou  # IoU


def mask_iou(mask1: torch.Tensor, mask2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Calculate masks IoU.

    Args:
        mask1 (torch.Tensor): A tensor of shape (N, n) where N is the number of ground truth objects and n is the
            product of image width and height.
        mask2 (torch.Tensor): A tensor of shape (M, n) where M is the number of predicted objects and n is the product
            of image width and height.
        eps (float, optional): A small value to avoid division by zero.

    Returns:
        (torch.Tensor): A tensor of shape (N, M) representing masks IoU.
    """
    intersection, area1, area2 = _mask_areas(mask1, mask2)
    return intersection / (area1[:, None] + area2 - intersection + eps)


def _mask_areas(mask1, mask2):
    """Return pairwise mask intersection and individual pixel areas without integer or FP16 overflow."""
    dtype = torch.promote_types(torch.promote_types(mask1.dtype, mask2.dtype), torch.float32)
    mask1, mask2 = mask1.to(dtype), mask2.to(dtype)
    with autocast(False, device=mask1.device.type):
        intersection = torch.matmul(mask1, mask2.T).clamp_(0)
    return intersection, mask1.sum(1), mask2.sum(1)


def kpt_iou(
    kpt1: torch.Tensor,
    kpt2: torch.Tensor,
    area: torch.Tensor,
    sigma: list[float],
    eps: float = 1e-7,
    bboxes: torch.Tensor | None = None,
) -> torch.Tensor:
    """Calculate Object Keypoint Similarity (OKS).

    Args:
        kpt1 (torch.Tensor): A tensor of shape (N, 17, 3) representing ground truth keypoints.
        kpt2 (torch.Tensor): A tensor of shape (M, 17, 3) representing predicted keypoints.
        area (torch.Tensor): A tensor of shape (N,) representing areas from ground truth.
        sigma (list[float]): A list containing 17 values representing keypoint scales.
        eps (float, optional): A small value to avoid division by zero.
        bboxes (torch.Tensor, optional): Original COCO xywh boxes (top-left origin) for targets without visible
            keypoints.

    Returns:
        (torch.Tensor): A tensor of shape (N, M) representing keypoint similarities.
    """
    d = (kpt1[:, None, :, 0] - kpt2[..., 0]).pow(2) + (kpt1[:, None, :, 1] - kpt2[..., 1]).pow(2)  # (N, M, 17)
    sigma = torch.tensor(sigma, device=kpt1.device, dtype=kpt1.dtype)  # (17, )
    kpt_mask = kpt1[..., 2] != 0  # (N, 17)
    if bboxes is not None:
        hidden = ~kpt_mask.any(1)
        xy, wh = bboxes[hidden, None, None, :2], bboxes[hidden, None, None, 2:]
        points = kpt2[None, ..., :2]
        d[hidden] = ((xy - wh - points).clamp_min(0) + (points - xy - 2 * wh).clamp_min(0)).square().sum(-1)
        kpt_mask[hidden] = True
    e = d / (2 * sigma).square() / (area[:, None, None] + eps) / 2
    count = kpt_mask.sum(-1)[:, None]
    return ((-e).exp() * kpt_mask[:, None]).sum(-1) / (count if bboxes is not None else count + eps)


def _get_covariance_matrix(boxes: torch.Tensor, floor: float = 0.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate covariance matrix from oriented bounding boxes.

    Args:
        boxes (torch.Tensor): A tensor of shape (N, 5) representing rotated bounding boxes, with xywhr format.
        floor (float, optional): Small value added to width/height to bound gradients for sub-stride boxes.

    Returns:
        (tuple[torch.Tensor, torch.Tensor, torch.Tensor]): Covariance matrix components (a, b, c) where the covariance
            matrix is [[a, c], [c, b]], each of shape (N, 1).
    """
    # Gaussian bounding boxes, ignore the center points (the first two columns) because they are not needed here.
    gbbs = torch.cat((boxes[:, 2:4].pow(2) / 12 + floor, boxes[:, 4:]), dim=-1)
    a, b, c = gbbs.split(1, dim=-1)
    cos = c.cos()
    sin = c.sin()
    cos2 = cos.pow(2)
    sin2 = sin.pow(2)
    return a * cos2 + b * sin2, a * sin2 + b * cos2, (a - b) * cos * sin


def probiou(
    obb1: torch.Tensor, obb2: torch.Tensor, CIoU: bool = False, eps: float = 1e-7, floor: float = 0.0
) -> torch.Tensor:
    """Calculate probabilistic IoU between oriented bounding boxes.

    Args:
        obb1 (torch.Tensor): Ground truth OBBs, shape (N, 5), format xywhr.
        obb2 (torch.Tensor): Predicted OBBs, shape (N, 5), format xywhr.
        CIoU (bool, optional): If True, subtract the CIoU aspect-ratio penalty term.
        eps (float, optional): Small value to avoid division by zero.
        floor (float, optional): Small value passed to `_get_covariance_matrix` to bound gradients for sub-stride boxes.

    Returns:
        (torch.Tensor): Element-wise OBB similarities, shape (N, 1).

    Notes:
        OBB format: [center_x, center_y, width, height, rotation_angle].

    References:
        https://arxiv.org/pdf/2106.06072v1.pdf
    """
    x1, y1 = obb1[..., :2].split(1, dim=-1)
    x2, y2 = obb2[..., :2].split(1, dim=-1)
    a1, b1, c1 = _get_covariance_matrix(obb1, floor)
    a2, b2, c2 = _get_covariance_matrix(obb2, floor)

    det = ((a1 + a2) * (b1 + b2) - (c1 + c2).pow(2)).clamp(0)
    t1 = (((a1 + a2) * (y1 - y2).pow(2) + (b1 + b2) * (x1 - x2).pow(2)) / (det + eps)) * 0.25
    t2 = (((c1 + c2) * (x2 - x1) * (y1 - y2)) / (det + eps)) * 0.5
    t3 = (
        det / (4 * ((a1 * b1 - c1.pow(2)).clamp_(0) * (a2 * b2 - c2.pow(2)).clamp_(0)).sqrt() + eps) + eps
    ).log() * 0.5
    bd = (t1 + t2 + t3).clamp(eps, 100.0)
    hd = (1.0 - (-bd).exp() + eps).sqrt()
    iou = 1 - hd
    if CIoU:  # only include the wh aspect ratio part
        w1, h1 = obb1[..., 2:4].split(1, dim=-1)
        w2, h2 = obb2[..., 2:4].split(1, dim=-1)
        v = (4 / math.pi**2) * ((w2 / h2).atan() - (w1 / h1).atan()).pow(2)
        with torch.no_grad():
            alpha = v / (v - iou + (1 + eps))
        return iou - v * alpha  # CIoU
    return iou


def batch_probiou(obb1: torch.Tensor | np.ndarray, obb2: torch.Tensor | np.ndarray, eps: float = 1e-7) -> torch.Tensor:
    """Calculate the probabilistic IoU between oriented bounding boxes.

    Args:
        obb1 (torch.Tensor | np.ndarray): A tensor of shape (N, 5) representing ground truth obbs, with xywhr format.
        obb2 (torch.Tensor | np.ndarray): A tensor of shape (M, 5) representing predicted obbs, with xywhr format.
        eps (float, optional): A small value to avoid division by zero.

    Returns:
        (torch.Tensor): A tensor of shape (N, M) representing obb similarities.

    References:
        https://arxiv.org/pdf/2106.06072v1.pdf
    """
    obb1 = torch.from_numpy(obb1) if isinstance(obb1, np.ndarray) else obb1
    obb2 = torch.from_numpy(obb2) if isinstance(obb2, np.ndarray) else obb2

    x1, y1 = obb1[..., :2].split(1, dim=-1)
    x2, y2 = (x[None, :, 0] for x in obb2[..., :2].split(1, dim=-1))  # squeeze(-1) exports to an ONNX If node
    cov1 = _get_covariance_matrix(obb1)
    a1, b1, c1 = cov1
    a2, b2, c2 = (x[None, :, 0] for x in (cov1 if obb2 is obb1 else _get_covariance_matrix(obb2)))

    # (N, M) sums and determinant shared by t1, t2 and t3: computed once and updated in place to bound peak memory
    a, b, c = a1 + a2, b1 + b2, c1 + c2
    det = (a * b - c.pow(2)).clamp_(0)
    det_eps = det + eps
    dx, dy = x1 - x2, y1 - y2
    if torch.is_grad_enabled() and (obb1.requires_grad or obb2.requires_grad):
        a, b, c = a.clone(), b.clone(), c.clone()  # autograd saved a, b, c for det; update copies instead
    t1 = a.mul_(dy.pow(2)).add_(b.mul_(dx.pow(2))).div_(det_eps).mul_(0.25)
    del b
    t2 = c.mul_(dx).mul_(dy).div_(det_eps).mul_(-0.5)
    s1 = (a1 * b1 - c1.pow(2)).clamp_(0).sqrt()
    s2 = s1.T if obb2 is obb1 else (a2 * b2 - c2.pow(2)).clamp_(0).sqrt()
    t3 = det.div_(4 * (s1 * s2) + eps).add_(eps).log_().mul_(0.5)
    bd = t1.add_(t2).add_(t3).clamp_(eps, 80.0)  # exp(-100) is subnormal in float32 and slow on CPU, hd is 1 either way
    hd = (1.0 - (-bd).exp() + eps).sqrt()
    return 1 - hd


def smooth_bce(eps: float = 0.1) -> tuple[float, float]:
    """Compute smoothed positive and negative Binary Cross-Entropy targets.

    Args:
        eps (float, optional): The epsilon value for label smoothing.

    Returns:
        pos (float): Positive label smoothing BCE target.
        neg (float): Negative label smoothing BCE target.

    References:
        https://github.com/ultralytics/yolov3/issues/238#issuecomment-598028441
    """
    return 1.0 - 0.5 * eps, 0.5 * eps


class ConfusionMatrix(DataExportMixin):
    """A class for calculating and updating a confusion matrix for object detection and classification tasks.

    Attributes:
        task (str): The type of task, one of 'detect', 'semantic', 'classify', or 'obb'.
        matrix (np.ndarray): The confusion matrix indexed as [predicted, true], of shape (nc, nc) for 'semantic' and
            'classify' or (nc + 1, nc + 1) with a trailing background row and column otherwise.
        nc (int): The number of classes.
        names (dict[int, str]): The names of the classes, used as labels on the plot.
        matches (dict | None): Contains the indices of ground truths and predictions categorized into TP, FP and FN.
    """

    def __init__(self, names: dict[int, str] | None = None, task: str = "detect", save_matches: bool = False):
        """Initialize a ConfusionMatrix instance.

        Args:
            names (dict[int, str], optional): Names of classes, used as labels on the plot.
            task (str, optional): Type of task, one of 'detect', 'semantic', 'classify', or 'obb'.
            save_matches (bool, optional): Save the indices of GTs, TPs, FPs, FNs for visualization.
        """
        names = names if names is not None else {}
        self.task = task
        self.nc = len(names)  # number of classes
        self.matrix = (
            np.zeros((self.nc, self.nc))
            if self.task in {"classify", "semantic"}
            else np.zeros((self.nc + 1, self.nc + 1))
        )
        self.names = names  # name of classes
        self.matches = {} if save_matches else None

    def _append_matches(self, mtype: str, batch: dict[str, Any], idx: int) -> None:
        """Append the matches to TP, FP, FN or GT list for the last batch.

        This method updates the matches dictionary by appending specific batch data to the appropriate match type (True
        Positive, False Positive, or False Negative).

        Args:
            mtype (str): Match type identifier ('TP', 'FP', 'FN' or 'GT').
            batch (dict[str, Any]): Batch data containing detection results with keys like 'bboxes', 'cls', 'conf',
                'keypoints', 'masks'.
            idx (int): Index of the specific detection to append from the batch.
        """
        if self.matches is None:
            return
        for k, v in batch.items():
            if k in {"bboxes", "cls", "conf", "keypoints"}:
                x = v[[idx]]
                if k == "keypoints" and x.shape[-1] == 2:
                    x = torch.cat((x, (x != 0).any(-1, keepdim=True).to(x.dtype)), -1)
                self.matches[mtype][k] += x
            elif k == "masks":
                self.matches[mtype][k] += [v[idx]]

    def process_cls_preds(self, preds: list[torch.Tensor], targets: list[torch.Tensor]) -> None:
        """Update confusion matrix for classification task.

        Args:
            preds (list[torch.Tensor]): Predicted class indices, each of shape (N, k) sorted by confidence; only the
                top-1 column is used.
            targets (list[torch.Tensor]): Ground truth class indices, each of shape (N,).
        """
        np.add.at(self.matrix, (torch.cat(preds)[:, 0].cpu().numpy(), torch.cat(targets).cpu().numpy()), 1)

    def process_batch(
        self,
        detections: dict[str, torch.Tensor],
        batch: dict[str, Any],
        conf: float = 0.25,
        iou_thres: float = 0.5,
    ) -> None:
        """Update confusion matrix for object detection task.

        Args:
            detections (dict[str, torch.Tensor]): Dictionary containing detected bounding boxes and their associated
                information. Should contain 'cls', 'conf', and 'bboxes' keys, where 'bboxes' can be Array[N, 4] for
                regular boxes or Array[N, 5] for OBB with angle.
            batch (dict[str, Any]): Batch dictionary containing ground truth data with 'bboxes' (Array[M, 4]| Array[M,
                5]) and 'cls' (Array[M]) keys, where M is the number of ground truth objects.
            conf (float, optional): Confidence threshold for detections.
            iou_thres (float, optional): IoU threshold for matching detections to ground truth, the same criterion as
                mAP50. This is a matching threshold, not the NMS `iou` argument.

        Notes:
            Matching is greedy and one-to-one: each detection claims its best unclaimed ground truth at or above
            `iou_thres` in descending confidence order, the same policy the detection validator applies, but
            class-agnostic so cross-class confusions are still counted.
        """
        gt_cls, gt_bboxes = batch["cls"], batch["bboxes"]
        if self.matches is not None:  # only if visualization is enabled
            self.matches = {k: defaultdict(list) for k in ("TP", "FP", "FN", "GT")}
            for i in range(gt_cls.shape[0]):
                self._append_matches("GT", batch, i)  # store GT
        keep = detections["conf"] > conf  # copy masks and keypoints only when matches are saved
        detections = {k: v[keep] for k, v in detections.items() if k in {"bboxes", "conf", "cls"} or self.matches}
        if gt_cls.shape[0] == 0:  # Check if labels is empty
            for i, dc in enumerate(detections["cls"].int().tolist()):
                self.matrix[dc, self.nc] += 1  # FP
                self._append_matches("FP", detections, i)
            return
        if detections["cls"].shape[0] == 0:
            gt_classes = gt_cls.int().tolist()
            for i, gc in enumerate(gt_classes):
                self.matrix[self.nc, gc] += 1  # FN
                self._append_matches("FN", batch, i)
            return

        gt_classes = gt_cls.int().tolist()
        detection_classes = detections["cls"].int().tolist()
        bboxes = detections["bboxes"]
        iou = box_iou(gt_bboxes, bboxes)

        iou = iou.cpu().numpy()
        gt_match = np.full(len(gt_classes), -1)
        candidates = np.flatnonzero((iou > 0 if iou_thres <= 0 else iou >= iou_thres).any(0))
        for det_idx in candidates[np.argsort(-detections["conf"].cpu().numpy()[candidates], kind="stable")]:
            gt_idx = iou[:, det_idx].argmax()
            if (overlap := iou[gt_idx, det_idx]) > 0 and overlap >= iou_thres:  # zero marks claimed targets
                gt_match[gt_idx] = det_idx
                iou[gt_idx] = 0
        matched_det = set(gt_match[gt_match >= 0].tolist())
        for i, gc in enumerate(gt_classes):
            if (di := gt_match[i].item()) >= 0:
                dc = detection_classes[di]
                self.matrix[dc, gc] += 1  # TP if class is correct else both an FP and an FN
                if dc == gc:
                    self._append_matches("TP", detections, di)
                else:
                    self._append_matches("FP", detections, di)
                    self._append_matches("FN", batch, i)
            else:
                self.matrix[self.nc, gc] += 1  # FN
                self._append_matches("FN", batch, i)

        for i, dc in enumerate(detection_classes):
            if i not in matched_det:
                self.matrix[dc, self.nc] += 1  # FP
                self._append_matches("FP", detections, i)

    def tp_fp(self) -> tuple[np.ndarray, np.ndarray]:
        """Return true positives and false positives.

        Returns:
            tp (np.ndarray): True positives.
            fp (np.ndarray): False positives.
        """
        tp = self.matrix.diagonal()  # true positives
        fp = self.matrix.sum(1) - tp  # false positives
        # fn = self.matrix.sum(0) - tp  # false negatives (missed detections)
        return (tp, fp) if self.task in {"classify", "semantic"} else (tp[:-1], fp[:-1])  # remove background row/col

    def plot_matches(
        self, img: torch.Tensor, im_file: str, save_dir: Path, show_labels: bool = True, show_conf: bool = True
    ) -> None:
        """Plot grid of GT, TP, FP, FN for each image.

        Args:
            img (torch.Tensor): Image to plot onto.
            im_file (str | Path): Image path relative to the split's common root, used as the visualization path.
            save_dir (Path): Location to save the visualizations to.
            show_labels (bool): Whether to display class labels in the visualization.
            show_conf (bool): Whether to display confidence values in the visualization.
        """
        if not self.matches:
            return
        from .ops import xyxy2xywh
        from .plotting import plot_images

        # Create batch of 4 (GT, TP, FP, FN)
        labels = defaultdict(list)
        for i, mtype in enumerate(["GT", "FP", "TP", "FN"]):
            mbatch = self.matches[mtype]
            if "conf" not in mbatch:
                mbatch["conf"] = [torch.ones_like(c) for c in mbatch["cls"]]
            mbatch["batch_idx"] = torch.ones(len(mbatch["bboxes"]), device=img.device) * i
            for k in mbatch:
                labels[k] += mbatch[k]

        labels = {k: torch.stack(v, 0) if len(v) else torch.empty(0) for k, v in labels.items()}
        if self.task != "obb" and labels["bboxes"].shape[0]:
            labels["bboxes"] = xyxy2xywh(labels["bboxes"])
        (save_dir / "visualizations" / im_file).parent.mkdir(parents=True, exist_ok=True)
        plot_images(
            labels,
            img.repeat(4, 1, 1, 1),
            paths=["Ground Truth", "False Positives", "True Positives", "False Negatives"],
            fname=save_dir / "visualizations" / im_file,
            names=self.names,
            max_subplots=4,
            conf_thres=0.001,
            show_labels=show_labels,
            show_conf=show_conf,
        )

    @TryExcept(msg="ConfusionMatrix plot failure")
    def plot(self, normalize: bool | tuple[bool, ...] = True, save_dir: str | Path = "", on_plot=None):
        """Save confusion matrix SVGs. Above 30 classes, omit classes with neither predictions nor labels.

        Both axes use the same class order. The underlying counts, callback data and normalization totals stay complete.

        Args:
            normalize (bool | tuple[bool, ...], optional): Normalize columns if True. Pass (True, False) for both plots.
            save_dir (str | Path, optional): Directory where the plot will be saved.
            on_plot (callable, optional): An optional callback to pass plots path and data when they are rendered.
        """
        # Select the same classes on both axes before sampling large matrices. Keep the background and empty plots.
        totals = self.matrix.sum(0)
        idx = np.arange(self.nc)
        if self.nc > 30 and (len(self.matrix) > self.nc or totals.any()):
            idx = np.flatnonzero((self.matrix.any(1) | (totals > 0))[: self.nc])
        active = len(idx)
        if active >= 100:
            idx = idx[np.linspace(0, active - 1, 64, dtype=int)]
        names = list(self.names.values())
        names = [Plots.shorten(names[i]) for i in idx]
        shown = len(names)
        if len(self.matrix) > self.nc:
            idx = np.append(idx, self.nc)
            names.append("background")
        matrix = self.matrix[np.ix_(idx, idx)]
        nc = len(matrix)
        cell = max(17, math.ceil(620 / max(nc, 1)))
        side = nc * cell
        margin = max((sum(10 if c.isascii() else 16 for c in name) for name in names), default=0)
        left = 60 + margin
        top = 128
        size = left + side + top
        counts = self.matrix.tolist() if on_plot else None
        for norm in normalize if isinstance(normalize, tuple) else (normalize,):
            array = matrix / (totals[idx] + 1e-9 if norm else 1)
            vmax = 1 if norm else array.max(initial=0.0) or 1
            plot_fname = Path(save_dir) / ("confusion_matrix_normalized.svg" if norm else "confusion_matrix.svg")

            def draw(chart, array=array, vmax=vmax, norm=norm):
                title = "Normalized confusion matrix" if norm else "Confusion matrix"
                subtitle = (
                    f"{shown} of {active:,} active classes"
                    if shown < active
                    else f"{shown} class{'es' if shown != 1 else ''}"
                )
                chart.panel(title, subtitle + ("   ·   By true class" if norm else "   ·   Counts"))
                chart.text(left + side / 2, chart.height - 24, "True", 16)
                chart.text(25, top + side / 2, "Predicted", 16, angle=90)
                for i, name in enumerate(names):
                    pos = (i + 0.5) * cell
                    chart.text(left - 12, top + pos, name, min(16, cell - 3), "end")
                    chart.text(
                        left + pos, top + 13 + side, name, min(16, cell - 3), "end", angle=90 if cell < 26 else 45
                    )
                for i, j in zip(*np.where(array >= 0.005)):
                    v = array[i, j]
                    x, y = left + j * cell, top + i * cell
                    chart.rect(x, y, cell - 1, cell - 1, Plots.tint(Plots.palette[0], v / vmax), min(6, cell // 10))
                    if nc < 30:
                        label = f"{v:.0%}" if norm else str(int(v))
                        chart.text(
                            x + cell / 2,
                            y + cell / 2,
                            label,
                            min(20, cell // 3, max(6, int(1.5 * cell / len(label)))),
                            color="white" if v > 0.74 * vmax else Plots.ink,
                        )
                x = left + side + 26
                for i in range(100):
                    chart.rect(x, top + i * side / 100, 15, side / 100 + 0.2, Plots.tint(Plots.palette[0], 1 - i / 100))
                for i in range(5):
                    v = vmax * i / 4
                    chart.text(x + 24, top + side * (1 - i / 4), f"{v:.0%}" if norm else f"{v:.4g}", 13, "start")

            with TryExcept(msg=f"Failed to save {plot_fname}"):
                Plots.save(plot_fname, size, size, draw, on_plot)
                if on_plot:
                    on_plot(plot_fname, {"type": "confusion_matrix", "matrix": counts})

    def print(self):
        """Print the confusion matrix to the console."""
        for i in range(self.matrix.shape[0]):
            LOGGER.info(" ".join(map(str, self.matrix[i])))

    def summary(self, normalize: bool = False, decimals: int = 5) -> list[dict[str, float]]:
        """Generate a summarized representation of the confusion matrix as a list of dictionaries.

        Values are optionally normalized per true class. This is useful for exporting the matrix to various formats
        such as CSV, XML, HTML, JSON, or SQL.

        Args:
            normalize (bool): Whether to normalize the confusion matrix values.
            decimals (int): Number of decimal places to round the output values to.

        Returns:
            (list[dict[str, float]]): A list of dictionaries, each representing one predicted class with corresponding
                values for all actual classes.

        Examples:
            >>> from ultralytics import YOLO
            >>> model = YOLO("yolo26n.pt")
            >>> results = model.val(data="coco8.yaml", plots=True)
            >>> cm_dict = results.confusion_matrix.summary(normalize=True, decimals=5)
            >>> print(cm_dict)
        """
        import re

        names = (
            list(self.names.values())
            if self.task in {"classify", "semantic"}
            else [*list(self.names.values()), "background"]
        )
        clean_names, seen = [], set()
        for name in names:
            clean_name = re.sub(r"[^a-zA-Z0-9_]", "_", name)
            original_clean = clean_name
            counter = 1
            while clean_name.lower() in seen:
                clean_name = f"{original_clean}_{counter}"
                counter += 1
            seen.add(clean_name.lower())
            clean_names.append(clean_name)
        array = (self.matrix / ((self.matrix.sum(0).reshape(1, -1) + 1e-9) if normalize else 1)).round(decimals)
        return [
            dict({"Predicted": clean_names[i]}, **{clean_names[j]: array[i, j] for j in range(len(clean_names))})
            for i in range(len(clean_names))
        ]


def smooth(y: np.ndarray, f: float = 0.05) -> np.ndarray:
    """Smooth a 1D array with a box filter whose width is fraction f of its length."""
    nf = round(len(y) * f) | 1  # number of filter elements (must be odd)
    p = np.ones(nf // 2)  # ones padding
    yp = np.concatenate((p * y[0], y, p * y[-1]), 0)  # y padded
    return np.convolve(yp, np.ones(nf) / nf, mode="valid")  # y-smoothed


def plot_pr_curve(
    px: np.ndarray,
    py: np.ndarray,
    ap: np.ndarray,
    save_dir: Path = Path("pr_curve.svg"),
    names: dict[int, str] | None = None,
    on_plot=None,
):
    """Plot precision-recall curve.

    Args:
        px (np.ndarray): Recall values (x-axis) for the PR curve, shape (1000,).
        py (np.ndarray): Precision values for each class, shape (nc, 1000).
        ap (np.ndarray): Average precision values, shape (nc, 10); the first column (mAP50) is shown.
        save_dir (Path, optional): Path to save the plot.
        names (dict[int, str], optional): Dictionary mapping class indices to class names.
        on_plot (callable, optional): Function to call after plot is saved.
    """
    _plot_curve(px, py, names, "Recall", "Precision", save_dir, on_plot, ap)


def plot_mc_curve(
    px: np.ndarray,
    py: np.ndarray,
    save_dir: Path = Path("mc_curve.svg"),
    names: dict[int, str] | None = None,
    xlabel: str = "Confidence",
    ylabel: str = "Metric",
    on_plot=None,
):
    """Plot metric-confidence curve.

    Args:
        px (np.ndarray): Confidence values (x-axis) for the metric-confidence curve, shape (1000,).
        py (np.ndarray): Metric values for each class, shape (nc, 1000).
        save_dir (Path, optional): Path to save the plot.
        names (dict[int, str], optional): Dictionary mapping class indices to class names.
        xlabel (str, optional): X-axis label.
        ylabel (str, optional): Y-axis label.
        on_plot (callable, optional): Function to call after plot is saved.
    """
    _plot_curve(px, py, names, xlabel, ylabel, save_dir, on_plot)


def _plot_curve(x, ys, names, xlabel, ylabel, file, on_plot, ap=None):
    """Plot individual validation curves beneath the highlighted aggregate."""
    ys = np.asarray(ys)
    mean = ys.mean(0)
    if ap is not None:
        title, kind = "Precision–recall curve", "pr_curve"
        label = f"{ap[:, 0].mean():.1%} mAP50"
    else:
        mean = smooth(mean, 0.1)
        title, kind = f"{ylabel} vs. {xlabel.lower()}", f"{ylabel.lower()}_curve"
        label = f"{mean.max():.1%} at {x[mean.argmax()]:.3f}"
    entries = []
    if len(ys) <= len(Plots.palette):
        for i in range(len(ys)):
            name = names[i] if names and len(names) == len(ys) else str(i)
            entries.append((f"{name} {ap[i, 0]:.3f}" if ap is not None else name, Plots.palette[i]))
    summary = f"{label}   ·   {len(ys):,} class{'es' if len(ys) != 1 else ''}"

    def draw(chart):
        chart.panel(title, summary)
        project = chart.axes((163, 126, 660, 660), (0, 1), (0, 1), 5)
        chart.text(493, 843, xlabel, 19)
        chart.text(99, 456, ylabel, 19, angle=90)
        for y, (_, color) in zip(ys, entries):
            chart.line(project(x, y), Plots.tint(color, 0.65), 2)
        chart.line(project(x, mean), Plots.models[0], 5)
        chart.legend([("Average", Plots.models[0]), *entries], 892)

    Plots.save(file, 956, 956, draw, on_plot)
    if on_plot:
        data = {"type": kind, "x": x.tolist(), "y": ys.tolist()}
        if ap is not None:
            data["ap"] = ap.tolist()
        on_plot(file, data)


_AP_X = np.linspace(0, 1, 101)  # COCO recall thresholds


def compute_ap(recall: list[float], precision: list[float]) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute COCO average precision (AP) at 101 recall thresholds given the recall and precision curves.

    Args:
        recall (list[float]): The recall curve.
        precision (list[float]): The precision curve.

    Returns:
        ap (float): Average precision.
        mpre (np.ndarray): Precision envelope curve.
        mrec (np.ndarray): Modified recall curve with sentinel values added at the beginning and end.
    """
    # Append sentinel values to beginning and end
    mrec = np.concatenate(([0.0], recall, [recall[-1] if len(recall) else 1.0], [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0], [0.0]))

    # Compute the precision envelope
    np.maximum.accumulate(mpre[::-1], out=mpre[::-1])

    ap = mpre[1 + np.searchsorted(recall, _AP_X)].mean()  # first detection reaching each recall, zero past max recall

    return ap, mpre, mrec


def ap_per_class(
    tp: np.ndarray,
    conf: np.ndarray,
    pred_cls: np.ndarray,
    target_cls: np.ndarray,
    plot: bool = False,
    on_plot=None,
    save_dir: Path = Path(),
    names: dict[int, str] | None = None,
    eps: float = 1e-16,
    prefix: str = "",
) -> tuple:
    """Compute the average precision per class for object detection evaluation.

    Args:
        tp (np.ndarray): Array of matches at each IoU threshold (1 true positive, 0 false positive, -1 ignored).
        conf (np.ndarray): Array of confidence scores of the detections.
        pred_cls (np.ndarray): Array of predicted classes of the detections.
        target_cls (np.ndarray): Array of true classes of the targets.
        plot (bool, optional): Whether to plot PR curves or not.
        on_plot (callable, optional): A callback to pass plots path and data when they are rendered.
        save_dir (Path, optional): Directory to save the PR curves.
        names (dict[int, str], optional): Dictionary of class names to plot PR curves.
        eps (float, optional): A small value to avoid division by zero.
        prefix (str, optional): A prefix string for saving the plot files.

    Returns:
        tp (np.ndarray): True positive counts for each class at the confidence threshold that maximizes the mean F1.
        fp (np.ndarray): False positive counts for each class at the confidence threshold that maximizes the mean F1.
        p (np.ndarray): Precision values for each class at the confidence threshold that maximizes the mean F1.
        r (np.ndarray): Recall values for each class at the confidence threshold that maximizes the mean F1.
        f1 (np.ndarray): F1-score values for each class at the confidence threshold that maximizes the mean F1.
        ap (np.ndarray): Average precision for each class at the 10 IoU thresholds, shape (nc, 10).
        unique_classes (np.ndarray): An array of unique classes present in target_cls.
        p_curve (np.ndarray): Precision-confidence curves for each class, shape (nc, 1000).
        r_curve (np.ndarray): Recall-confidence curves for each class, shape (nc, 1000).
        f1_curve (np.ndarray): F1-confidence curves for each class, shape (nc, 1000).
        x (np.ndarray): X-axis values for the curves, shape (1000,).
        prec_values (np.ndarray): Precision at each x recall value at IoU 0.5 for each class, shape (nc, 1000).
    """
    names = names if names is not None else {}
    # Find unique classes
    unique_classes, nt = np.unique(target_cls, return_counts=True)
    nc = unique_classes.shape[0]  # number of classes with labels

    # Create Precision-Recall curve and compute AP for each class
    x = np.linspace(0, 1, 1000)
    prec_values = np.zeros((max(nc, 1), x.size))

    # Average precision, precision and recall curves
    ap, p_curve, r_curve = np.zeros((nc, tp.shape[1])), np.zeros((nc, 1000)), np.zeros((nc, 1000))
    # Group once, then stably rank each class by confidence as in COCO.
    order = np.argsort(pred_cls, kind="stable")
    starts = np.searchsorted(pred_cls, unique_classes, sorter=order)
    ends = np.searchsorted(pred_cls, unique_classes, side="right", sorter=order)
    for ci, (start, end) in enumerate(zip(starts, ends)):
        idx = order[start:end]
        if not idx.size:
            continue

        idx = idx[np.argsort(-conf[idx], kind="stable")]
        for j, correct in enumerate(tp[idx].T):
            scored = idx
            # A crowd match may be ignored at only some IoU thresholds.
            if correct.dtype != bool and (correct < 0).any():
                keep = correct >= 0
                scored, correct = idx[keep], correct[keep]
            if j == 0:  # confidence curves need every scored detection
                ranks = np.arange(1, correct.size + 1)
                tpc = correct.cumsum()
            else:  # only true positives can raise recall or the precision envelope
                ranks = np.flatnonzero(correct) + 1
                tpc = np.arange(1, ranks.size + 1)
            recall, precision = tpc / nt[ci], tpc / ranks
            ap[ci, j], mpre, _ = compute_ap(recall, precision)
            if j == 0 and correct.size:
                neg_conf = -conf[scored]
                r_curve[ci] = np.interp(-x, neg_conf, recall, left=0)
                p_curve[ci] = np.interp(-x, neg_conf, precision, left=1)
                prec_values[ci] = mpre[1 + np.searchsorted(recall, x)]  # same envelope as AP50

    # Compute F1 (harmonic mean of precision and recall)
    f1_curve = 2 * p_curve * r_curve / (p_curve + r_curve + eps)
    names = {i: names[k] for i, k in enumerate(unique_classes) if k in names}  # dict: only classes that have data
    if plot and nc:
        plot_pr_curve(x, prec_values, ap, save_dir / f"{prefix}PR_curve.svg", names, on_plot=on_plot)
        plot_mc_curve(x, f1_curve, save_dir / f"{prefix}F1_curve.svg", names, ylabel="F1", on_plot=on_plot)
        plot_mc_curve(x, p_curve, save_dir / f"{prefix}P_curve.svg", names, ylabel="Precision", on_plot=on_plot)
        plot_mc_curve(x, r_curve, save_dir / f"{prefix}R_curve.svg", names, ylabel="Recall", on_plot=on_plot)

    i = smooth(f1_curve.mean(0), 0.1).argmax() if nc else 0  # max F1 index
    p, r, f1 = p_curve[:, i], r_curve[:, i], f1_curve[:, i]  # max-F1 precision, recall, F1 values
    tp = (r * nt).round()  # true positives
    fp = (tp / (p + eps) - tp).round()  # false positives
    return tp, fp, p, r, f1, ap, unique_classes.astype(int), p_curve, r_curve, f1_curve, x, prec_values


class Metric(SimpleClass):
    """Class for computing evaluation metrics for Ultralytics YOLO models.

    Attributes:
        p (list): Precision for each class. Shape: (nc,).
        r (list): Recall for each class. Shape: (nc,).
        f1 (list): F1 score for each class. Shape: (nc,).
        all_ap (list): AP scores for all classes and all IoU thresholds. Shape: (nc, 10).
        ap_class_index (list): Index of class for each AP score. Shape: (nc,).
        nc (int): Number of classes.
        image_metrics (dict[str, dict]): Per-image precision, recall, F1, TP, FP, and FN keyed by image path.

    Methods:
        ap50: AP at IoU threshold of 0.5 for all classes.
        ap: AP at IoU thresholds from 0.5 to 0.95 for all classes.
        mp: Mean precision of all classes.
        mr: Mean recall of all classes.
        map50: Mean AP at IoU threshold of 0.5 for all classes.
        map75: Mean AP at IoU threshold of 0.75 for all classes.
        map: Mean AP at IoU thresholds from 0.5 to 0.95 for all classes.
        mean_results: Mean of results, returns mp, mr, map50, map.
        class_result: Class-aware result, returns p[i], r[i], ap50[i], ap[i].
        maps: mAP of each class.
        fitness: Model fitness as a weighted combination of metrics.
        update: Update metric attributes with new evaluation results.
        curves: Provides a list of curves for accessing specific metrics like precision, recall, F1, etc.
        curves_results: Provide a list of results for accessing specific metrics like precision, recall, F1, etc.
    """

    def __init__(self) -> None:
        """Initialize a Metric instance for computing evaluation metrics for the YOLO model."""
        self.p = []  # (nc, )
        self.r = []  # (nc, )
        self.f1 = []  # (nc, )
        self.all_ap = []  # (nc, 10)
        self.ap_class_index = []  # (nc, )
        self.nc = 0
        self.image_metrics = {}

    @property
    def ap50(self) -> np.ndarray | list:
        """Return the Average Precision (AP) at an IoU threshold of 0.5 for all classes.

        Returns:
            (np.ndarray | list): Array of shape (nc,) with AP50 values per class, or an empty list if not available.
        """
        return self.all_ap[:, 0] if len(self.all_ap) else []

    @property
    def ap(self) -> np.ndarray | list:
        """Return the Average Precision (AP) at an IoU threshold of 0.5-0.95 for all classes.

        Returns:
            (np.ndarray | list): Array of shape (nc,) with AP50-95 values per class, or an empty list if not available.
        """
        return self.all_ap.mean(1) if len(self.all_ap) else []

    @property
    def mp(self) -> float:
        """Return the Mean Precision of all classes.

        Returns:
            (float): The mean precision of all classes.
        """
        return self.p.mean() if len(self.p) else 0.0

    @property
    def mr(self) -> float:
        """Return the Mean Recall of all classes.

        Returns:
            (float): The mean recall of all classes.
        """
        return self.r.mean() if len(self.r) else 0.0

    @property
    def map50(self) -> float:
        """Return the mean Average Precision (mAP) at an IoU threshold of 0.5.

        Returns:
            (float): The mAP at an IoU threshold of 0.5.
        """
        return self.all_ap[:, 0].mean() if len(self.all_ap) else 0.0

    @property
    def map75(self) -> float:
        """Return the mean Average Precision (mAP) at an IoU threshold of 0.75.

        Returns:
            (float): The mAP at an IoU threshold of 0.75.
        """
        return self.all_ap[:, 5].mean() if len(self.all_ap) else 0.0

    @property
    def map(self) -> float:
        """Return the mean Average Precision (mAP) over IoU thresholds of 0.5 - 0.95 in steps of 0.05.

        Returns:
            (float): The mAP over IoU thresholds of 0.5 - 0.95 in steps of 0.05.
        """
        return self.all_ap.mean() if len(self.all_ap) else 0.0

    def mean_results(self) -> list[float]:
        """Return mean of results, mp, mr, map50, map."""
        return [self.mp, self.mr, self.map50, self.map]

    def class_result(self, i: int) -> tuple[float, float, float, float]:
        """Return class-aware result, p[i], r[i], ap50[i], ap[i]."""
        return self.p[i], self.r[i], self.ap50[i], self.ap[i]

    @property
    def maps(self) -> np.ndarray:
        """Return mAP of each class."""
        maps = np.zeros(self.nc) + self.map
        for i, c in enumerate(self.ap_class_index):
            maps[c] = self.ap[i]
        return maps

    def fitness(self) -> float:
        """Return model fitness as a weighted combination of metrics."""
        w = [0.0, 0.0, 0.0, 1.0]  # weights for [P, R, mAP50, mAP50-95]
        return float((np.nan_to_num(np.array(self.mean_results())) * w).sum())

    def update(self, results: tuple):
        """Update the evaluation metrics with a new set of results.

        Args:
            results (tuple): A tuple containing evaluation metrics:
                - p (list): Precision for each class.
                - r (list): Recall for each class.
                - f1 (list): F1 score for each class.
                - all_ap (list): AP scores for all classes and all IoU thresholds.
                - ap_class_index (list): Index of class for each AP score.
                - p_curve (list): Precision curve for each class.
                - r_curve (list): Recall curve for each class.
                - f1_curve (list): F1 curve for each class.
                - px (list): X values for the curves.
                - prec_values (list): Precision values for each class.
        """
        (
            self.p,
            self.r,
            self.f1,
            self.all_ap,
            self.ap_class_index,
            self.p_curve,
            self.r_curve,
            self.f1_curve,
            self.px,
            self.prec_values,
        ) = results

    def clear_image_metrics(self) -> None:
        """Clear stored per-image metrics from the current validation run."""
        self.image_metrics.clear()

    @property
    def curves(self) -> list:
        """Return a list of curves for accessing specific metrics curves."""
        return []

    @property
    def curves_results(self) -> list[list]:
        """Return a list of curves results for accessing specific metrics curves."""
        return [
            [self.px, self.prec_values, "Recall", "Precision"],
            [self.px, self.f1_curve, "Confidence", "F1"],
            [self.px, self.p_curve, "Confidence", "Precision"],
            [self.px, self.r_curve, "Confidence", "Recall"],
        ]

    def update_image_metrics(self, tp: np.ndarray, target_cls: np.ndarray, pred_cls: np.ndarray, im_name: str) -> None:
        """Update per-image precision, recall, F1, TP, FP, and FN at IoU threshold 0.5.

        Args:
            tp (np.ndarray): True positive array of shape (num_preds, num_iou_thresholds), where the first column (IoU
                >= 0.5) is used.
            target_cls (np.ndarray): Ground truth class labels for the image.
            pred_cls (np.ndarray): Predicted class labels for the image.
            im_name (str): Image path relative to the common image directory.
        """
        # Use the default IoU=0.5 column to match the validator's image-level matching policy.
        num_preds = pred_cls.shape[0] - (tp[:, 0] < 0).sum()
        tp = int((tp[:, 0] > 0).sum())
        num_targets = target_cls.shape[0]
        fp = num_preds - tp
        fn = num_targets - tp
        if num_preds == 0 and num_targets == 0:
            # Empty-GT image with no predictions is a trivially correct call, so report a perfect score rather than
            # zeroing out P/R/F1 by the standard 0/0 fallback below.
            precision = recall = f1 = 1.0
        else:
            precision = tp / num_preds if num_preds else 0.0
            recall = tp / num_targets if num_targets else 0.0
            denom = precision + recall
            f1 = 2 * precision * recall / denom if denom else 0.0
        self.image_metrics[im_name] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
        }


class DetMetrics(SimpleClass, DataExportMixin):
    """Utility class for computing detection metrics such as precision, recall, and mean average precision (mAP).

    Attributes:
        names (dict[int, str]): A dictionary of class names.
        box (Metric): An instance of the Metric class for storing detection results.
        speed (dict[str, float]): A dictionary for storing execution times of different parts of the detection process.
        stats (dict[str, list]): A dictionary containing lists for true positives, confidence scores, predicted classes,
            target classes, and target images.
        nt_per_class (np.ndarray): Number of targets per class.
        nt_per_image (np.ndarray): Number of images containing each class.
        area_ap (dict[str, float]): Small, medium and large object mAP from faster-coco-eval when `save_json=True`.

    Methods:
        update_stats: Update statistics by appending new values to existing stat collections.
        process: Process predicted results for object detection and update metrics.
        clear_stats: Clear the stored statistics.
        keys: Return a list of keys for accessing specific metrics.
        mean_results: Return mean precision, recall, mAP50, and mAP50-95.
        class_result: Return the result of evaluating the performance of an object detection model on a specific class.
        maps: Return mean Average Precision (mAP) scores per class.
        fitness: Return the fitness of box object.
        ap_class_index: Return the average precision index per class.
        results_dict: Return dictionary of computed performance metrics and statistics.
        curves: Return a list of curves for accessing specific metrics curves.
        curves_results: Return a list of computed performance metrics and statistics.
        summary: Generate a summarized representation of per-class detection metrics as a list of dictionaries.
    """

    _ap_fields = (("Box", "tp", "box"),)

    def __init__(self, names: dict[int, str] | None = None) -> None:
        """Initialize a DetMetrics instance with class names.

        Args:
            names (dict[int, str], optional): Dictionary of class names.
        """
        self.names = names if names is not None else {}
        self.speed = {"preprocess": 0.0, "inference": 0.0, "loss": 0.0, "postprocess": 0.0}
        self.stats = {"conf": [], "pred_cls": [], "target_cls": [], "target_img": []}
        for _, key, attr in self._ap_fields:
            setattr(self, attr, Metric())
            self.stats[key] = []
        self.nt_per_class = None
        self.nt_per_image = None
        self.area_ap = {}

    def _ap_metrics(self):
        """Yield the label, match array key and Metric for each evaluated output."""
        for prefix, key, attr in self._ap_fields:
            yield prefix, key, getattr(self, attr)

    def update_stats(self, stat: dict[str, Any]) -> None:
        """Update statistics by appending new values to existing stat collections.

        Args:
            stat (dict[str, Any]): Dictionary containing new statistical values to append. Keys should match existing
                keys in self.stats, plus 'im_name' for per-image metrics.
        """
        for key in ("image_id", "target_cls_p"):  # extra fields supplied by official COCO annotations
            if key in stat:
                self.stats.setdefault(key, [])
        for k in self.stats:
            self.stats[k].append(stat[k])
        for _, key, metric in self._ap_metrics():
            targets = stat.get("target_cls_p", stat["target_cls"]) if key == "tp_p" else stat["target_cls"]
            metric.update_image_metrics(stat[key], targets, stat["pred_cls"], stat["im_name"])

    def process(self, save_dir: Path = Path("."), plot: bool = False, on_plot=None) -> dict[str, np.ndarray]:
        """Process predicted results for object detection and update metrics.

        Args:
            save_dir (Path): Directory to save plots. Defaults to Path(".").
            plot (bool): Whether to plot precision-recall curves. Defaults to False.
            on_plot (callable, optional): Function to call after plots are generated. Defaults to None.

        Returns:
            (dict[str, np.ndarray]): Dictionary containing concatenated statistics arrays.
        """
        stats = self.stats.copy()
        if "image_id" in stats:  # COCO breaks equal-score ties in ascending image ID order, including across DDP ranks
            order = np.argsort(stats.pop("image_id"))
            stats = {k: [v[i] for i in order] for k, v in stats.items()}
        stats = {k: np.concatenate(v, 0) for k, v in stats.items()}
        if not stats:
            return stats
        for prefix, key, metric in self._ap_metrics():
            targets = stats.get("target_cls_p", stats["target_cls"]) if key == "tp_p" else stats["target_cls"]
            metric.nc = len(self.names)
            metric.update(
                ap_per_class(
                    stats[key],
                    stats["conf"],
                    stats["pred_cls"],
                    targets,
                    plot=plot,
                    save_dir=save_dir,
                    names=self.names,
                    on_plot=on_plot,
                    prefix=prefix,
                )[2:]
            )
        self.nt_per_class = np.bincount(stats["target_cls"].astype(int), minlength=len(self.names))
        self.nt_per_image = np.bincount(stats["target_img"].astype(int), minlength=len(self.names))
        return stats

    def clear_stats(self):
        """Clear the stored statistics."""
        self.stats.pop("image_id", None)
        self.stats.pop("target_cls_p", None)
        for v in self.stats.values():
            v.clear()

    def clear_image_metrics(self) -> None:
        """Clear stored per-image metrics."""
        for _, _, metric in self._ap_metrics():
            metric.clear_image_metrics()

    @property
    def keys(self) -> list[str]:
        """Return a list of keys for accessing specific metrics."""
        return [
            f"metrics/{key}({prefix[0]})"
            for prefix, _, _ in self._ap_fields
            for key in ("precision", "recall", "mAP50", "mAP50-95")
        ]

    def mean_results(self) -> list[float]:
        """Return mean precision, recall, mAP50, and mAP50-95."""
        return [value for _, _, metric in self._ap_metrics() for value in metric.mean_results()]

    def _class_metrics(self, i):
        """Align each output's AP rows to the box class, including classes with no labeled keypoints."""
        cls = self.ap_class_index[i]
        for prefix, _, metric in self._ap_metrics():
            classes = metric.ap_class_index
            j = np.searchsorted(classes, cls)
            yield prefix, metric, j if j < len(classes) and classes[j] == cls else None

    def class_result(self, i: int) -> tuple[float, ...]:
        """Return precision, recall, mAP50 and mAP50-95 for each output for the given box class index."""
        return tuple(
            v for _, m, j in self._class_metrics(i) for v in (m.class_result(j) if j is not None else (0.0,) * 4)
        )

    @property
    def maps(self) -> np.ndarray:
        """Return mean Average Precision (mAP) scores per class."""
        return sum(metric.maps for _, _, metric in self._ap_metrics())

    @property
    def fitness(self) -> float:
        """Return the fitness of box object."""
        return sum(metric.fitness() for _, _, metric in self._ap_metrics())

    @property
    def ap_class_index(self) -> list:
        """Return the average precision index per class."""
        return self.box.ap_class_index

    @property
    def results_dict(self) -> dict[str, float]:
        """Return dictionary of computed performance metrics and statistics."""
        keys = [*self.keys, "fitness"]
        values = ((float(x) if hasattr(x, "item") else x) for x in ([*self.mean_results(), self.fitness]))
        return dict(zip(keys, values), **self.area_ap)

    @property
    def curves(self) -> list[str]:
        """Return a list of curves for accessing specific metrics curves."""
        return [
            f"{curve}({prefix[0]})"
            for prefix, _, _ in self._ap_fields
            for curve in ("Precision-Recall", "F1-Confidence", "Precision-Confidence", "Recall-Confidence")
        ]

    @property
    def curves_results(self) -> list[list]:
        """Return a list of computed performance metrics and statistics."""
        return [curve for _, _, metric in self._ap_metrics() for curve in metric.curves_results]

    def summary(self, normalize: bool = True, decimals: int = 5) -> list[dict[str, Any]]:
        """Generate a summarized representation of per-class detection metrics as a list of dictionaries.

        Each row includes the class image and instance counts, precision, recall, F1-score, mAP50, mAP75, and
        mAP50-95.

        Args:
            normalize (bool): For Detect metrics, everything is normalized by default [0-1].
            decimals (int): Number of decimal places to round the metrics values to.

        Returns:
            (list[dict[str, Any]]): A list of dictionaries, each representing one class with corresponding metric
                values.

        Examples:
            >>> from ultralytics import YOLO
            >>> model = YOLO("yolo26n.pt")
            >>> results = model.val(data="coco8.yaml")
            >>> detection_summary = results.summary()
            >>> print(detection_summary)
        """
        rows = []
        for i, cls in enumerate(self.ap_class_index):
            row = {
                "Class": self.names[cls],
                "Images": int(self.nt_per_image[cls]),
                "Instances": int(self.nt_per_class[cls]),
            }
            for prefix, metric, j in self._class_metrics(i):
                values = (0.0,) * 6
                if j is not None:
                    p, r, ap50, ap = metric.class_result(j)
                    values = (p, r, metric.f1[j], ap50, metric.all_ap[j, 5], ap)
                for key, value in zip(("P", "R", "F1", "mAP50", "mAP75", "mAP50-95"), values):
                    name = key if prefix == "Box" and key.startswith("mAP") else f"{prefix}-{key}"
                    row[name] = float(round(value, decimals))
            rows.append(row)
        return rows


class SegmentMetrics(DetMetrics):
    """Calculate and aggregate detection and segmentation metrics over a given set of classes.

    Attributes:
        names (dict[int, str]): Dictionary of class names.
        box (Metric): An instance of the Metric class for storing detection results.
        seg (Metric): An instance of the Metric class to calculate mask segmentation metrics.
        speed (dict[str, float]): A dictionary for storing execution times of different parts of the detection process.
        stats (dict[str, list]): A dictionary containing lists for true positives, confidence scores, predicted classes,
            target classes, and target images.
        nt_per_class (np.ndarray): Number of targets per class.
        nt_per_image (np.ndarray): Number of images containing each class.

    Methods:
        process: Process the detection and segmentation metrics over the given set of predictions.
        keys: Return a list of keys for accessing metrics.
        mean_results: Return the mean metrics for bounding box and segmentation results.
        class_result: Return classification results for a specified class index.
        maps: Return mAP scores for object detection and segmentation models.
        fitness: Return the fitness score for both segmentation and bounding box models.
        curves: Return a list of curves for accessing specific metrics curves.
        curves_results: Provide a list of computed performance metrics and statistics.
        summary: Generate a summarized representation of per-class segmentation metrics as a list of dictionaries.
    """

    _ap_fields = (*DetMetrics._ap_fields, ("Mask", "tp_m", "seg"))


class PoseMetrics(DetMetrics):
    """Calculate and aggregate detection and pose metrics over a given set of classes.

    Attributes:
        names (dict[int, str]): Dictionary of class names.
        pose (Metric): An instance of the Metric class to calculate pose metrics.
        box (Metric): An instance of the Metric class for storing detection results.
        speed (dict[str, float]): A dictionary for storing execution times of different parts of the detection process.
        stats (dict[str, list]): A dictionary containing lists for true positives, confidence scores, predicted classes,
            target classes, and target images.
        nt_per_class (np.ndarray): Number of targets per class.
        nt_per_image (np.ndarray): Number of images containing each class.

    Methods:
        process: Process the detection and pose metrics over the given set of predictions.
        keys: Return a list of keys for accessing metrics.
        mean_results: Return the mean results of box and pose.
        class_result: Return the class-wise detection results for a specific class i.
        maps: Return the mean average precision (mAP) per class for both box and pose detections.
        fitness: Return combined fitness score for pose and box detection.
        curves: Return a list of curves for accessing specific metrics curves.
        curves_results: Provide a list of computed performance metrics and statistics.
        summary: Generate a summarized representation of per-class pose metrics as a list of dictionaries.
    """

    _ap_fields = (*DetMetrics._ap_fields, ("Pose", "tp_p", "pose"))


class ClassifyMetrics(SimpleClass, DataExportMixin):
    """Class for computing classification metrics including top-1 and top-5 accuracy, or mAP for multi-label data.

    Attributes:
        top1 (float): The top-1 accuracy.
        top5 (float): The top-5 accuracy.
        map (float): The mean over classes of each class's average precision, 0 for single-label data.
        multi_label (bool): Whether targets are multi-hot, reported as mAP instead of top-1 and top-5 accuracy.
        speed (dict[str, float]): A dictionary containing the time taken for each step in the pipeline.

    Methods:
        process: Process target classes and predicted classes to compute metrics.
        fitness: Return mean of top-1 and top-5 accuracies, or mAP for multi-label data, as fitness score.
        results_dict: Return a dictionary with model's performance metrics and fitness score.
        keys: Return a list of keys for the results_dict property.
        curves: Return a list of curves for accessing specific metrics curves.
        curves_results: Provide a list of computed performance metrics and statistics.
        summary: Generate a single-row summary of classification metrics (Top-1 and Top-5 accuracy, or mAP).
    """

    def __init__(self) -> None:
        """Initialize a ClassifyMetrics instance."""
        self.top1 = 0
        self.top5 = 0
        self.map = 0
        self.multi_label = False
        self.speed = {"preprocess": 0.0, "inference": 0.0, "loss": 0.0, "postprocess": 0.0}

    def process(self, targets: list[torch.Tensor], pred: list[torch.Tensor]):
        """Process target classes and predicted classes to compute metrics.

        Args:
            targets (list[torch.Tensor]): Target classes, each of shape (N,), or multi-hot labels of shape (N, nc).
            pred (list[torch.Tensor]): Top-k predicted classes sorted by confidence, each of shape (N, k), or all class
                scores of shape (N, nc) for multi-hot labels.
        """
        pred, targets = torch.cat(pred), torch.cat(targets)
        if self.multi_label:  # rank the images by each class's score, as detection ranks boxes
            cls = torch.arange(targets.shape[1]).repeat(len(targets)).numpy()
            tp = targets.flatten().numpy() > 0
            self.map = float(ap_per_class(tp[:, None], pred.flatten().numpy(), cls, cls[tp])[5].mean())
            return
        correct = (targets[:, None] == pred).float()
        acc = torch.stack((correct[:, 0], correct.max(1).values), dim=1)  # (top1, top5) accuracy
        self.top1, self.top5 = acc.mean(0).tolist()

    @property
    def fitness(self) -> float:
        """Return mean of top-1 and top-5 accuracies, or mAP for multi-label data, as fitness score."""
        return self.map if self.multi_label else (self.top1 + self.top5) / 2

    @property
    def results_dict(self) -> dict[str, float]:
        """Return a dictionary with model's performance metrics and fitness score."""
        values = [self.map] if self.multi_label else [self.top1, self.top5]
        return dict(zip([*self.keys, "fitness"], [*values, self.fitness]))

    @property
    def keys(self) -> list[str]:
        """Return a list of keys for the results_dict property."""
        return ["metrics/mAP"] if self.multi_label else ["metrics/accuracy_top1", "metrics/accuracy_top5"]

    @property
    def curves(self) -> list:
        """Return a list of curves for accessing specific metrics curves."""
        return []

    @property
    def curves_results(self) -> list:
        """Return a list of curves results for accessing specific metrics curves."""
        return []

    def summary(self, normalize: bool = True, decimals: int = 5) -> list[dict[str, float]]:
        """Generate a single-row summary of classification metrics (Top-1 and Top-5 accuracy, or mAP if multi-label).

        Args:
            normalize (bool): For Classify metrics, everything is normalized by default [0-1].
            decimals (int): Number of decimal places to round the metrics values to.

        Returns:
            (list[dict[str, float]]): A list with one dictionary containing Top-1 and Top-5 accuracy, or mAP.

        Examples:
            >>> from ultralytics import YOLO
            >>> model = YOLO("yolo26n-cls.pt")
            >>> results = model.val(data="imagenet10")
            >>> classify_summary = results.summary(decimals=4)
            >>> print(classify_summary)
        """
        row = {"mAP": self.map} if self.multi_label else {"top1_acc": self.top1, "top5_acc": self.top5}
        return [{k: round(v, decimals) for k, v in row.items()}]


class OBBMetrics(DetMetrics):
    """Metrics for evaluating oriented bounding box (OBB) detection.

    Attributes:
        names (dict[int, str]): Dictionary of class names.
        box (Metric): An instance of the Metric class for storing detection results.
        speed (dict[str, float]): A dictionary for storing execution times of different parts of the detection process.
        stats (dict[str, list]): A dictionary containing lists for true positives, confidence scores, predicted classes,
            target classes, and target images.
        nt_per_class (np.ndarray): Number of targets per class.
        nt_per_image (np.ndarray): Number of images containing each class.
    """


class SemanticMetrics(SimpleClass, DataExportMixin):
    """Metrics for semantic segmentation, including mIoU, pixel accuracy, and per-class IoU.

    Attributes:
        names (dict): Class names mapping.
        nc (int): Number of classes.
        cm_nc (int): Confusion matrix side length (2 for binary segmentation, else nc).
        matrix (torch.Tensor | None): Accumulated confusion matrix of shape (cm_nc, cm_nc).
        speed (dict): Processing speed statistics.
        nt_per_image (np.ndarray): Number of images containing each class.
        nt_per_class (np.ndarray): Number of pixels per class.
        _miou (float): Cached mean IoU.
        _pixel_accuracy (float): Cached pixel accuracy.
        _per_class_iou (np.ndarray): Cached per-class IoU values.
        _per_class_pixel_acc (np.ndarray): Cached per-class pixel accuracy.
    """

    def __init__(self, names: dict[int, str] | None = None) -> None:
        """Initialize semantic segmentation metrics.

        Args:
            names (dict, optional): Dictionary mapping class indices to names.
        """
        self.names = names or {}
        self.nc = len(self.names)
        self.cm_nc = 2 if self.nc == 1 else self.nc
        self.matrix = None
        self.speed = {"preprocess": 0.0, "inference": 0.0, "loss": 0.0, "postprocess": 0.0}
        self.nt_per_image = np.zeros(self.nc, dtype=np.int32)
        self._miou = 0.0
        self._pixel_accuracy = 0.0
        self._per_class_iou = np.zeros(self.nc, dtype=np.float32)
        self._per_class_pixel_acc = np.zeros(self.nc, dtype=np.float32)
        self.nt_per_class = np.zeros(self.nc, dtype=np.int64)

    def update_stats(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        """Accumulate confusion matrix from predictions and targets.

        Args:
            preds (torch.Tensor): Predicted class IDs [B, H, W].
            targets (torch.Tensor): Ground truth class IDs [B, H, W].
        """
        if self.matrix is None:
            self.matrix = torch.zeros((self.cm_nc, self.cm_nc), device=preds.device, dtype=torch.float32)

        valid = (targets != 255) & (preds >= 0) & (preds < self.cm_nc) & (targets >= 0) & (targets < self.cm_nc)
        nz = torch.nonzero(valid.flatten()).squeeze(1)  # single device sync; every later op gathers
        t = targets.flatten()[nz].long()
        idx = self.cm_nc * t + preds.flatten()[nz]
        for i in idx.split(1 << 24):  # float32 counts are exact up to 2**24 per chunk; bincount is very slow on MPS
            hist = torch.zeros(self.cm_nc**2, device=i.device, dtype=self.matrix.dtype)
            self.matrix += hist.scatter_add_(0, i, torch.ones_like(i, dtype=hist.dtype)).view_as(self.matrix)

        present = torch.zeros((targets.shape[0], self.cm_nc), dtype=torch.bool, device=targets.device)
        batch_idx = torch.div(nz, targets.numel() // targets.shape[0], rounding_mode="floor")
        present.view(-1).index_fill_(0, batch_idx * self.cm_nc + t, True)
        if self.nc == 1:
            self.nt_per_image[0] += int(present[:, 1].sum())
        else:
            self.nt_per_image += present[:, : self.nc].sum(0).cpu().numpy()

    def process(self, save_dir: Path = Path("."), plot: bool = False, on_plot: callable | None = None) -> None:
        """Compute final metrics from accumulated confusion matrix.

        Args:
            save_dir (Path): Directory to save plots. Defaults to Path('.').
            plot (bool): Whether to plot the per-class IoU bar chart. Defaults to False.
            on_plot (callable, optional): Function to call after plots are generated. Defaults to None.
        """
        if self.matrix is None:
            return

        intersection = torch.diagonal(self.matrix)
        union = self.matrix.sum(1) + self.matrix.sum(0) - intersection
        iou = torch.where(union > 0, intersection / union, torch.zeros_like(intersection, dtype=torch.float32))
        row_sum = self.matrix.sum(1)
        pa = intersection / (row_sum + 1e-10)

        if self.nc == 1:
            self._miou = float(iou[1].item())
            self._per_class_iou = iou[1:].cpu().numpy()
            self._per_class_pixel_acc = pa[1:].cpu().numpy()
            self.nt_per_class = np.array([row_sum[1].item()], dtype=np.int64)
        else:
            # Average IoU only over classes present in the ground truth; classes with no GT pixels (absent
            # from the val set or removed by the `classes` filter) are excluded.
            present = row_sum > 0
            self._miou = float(iou[present].mean().item()) if present.any() else 0.0
            self._per_class_iou = iou.cpu().numpy()
            self._per_class_pixel_acc = pa.cpu().numpy()
            self.nt_per_class = row_sum[: self.nc].cpu().numpy().astype(np.int64)

        self._pixel_accuracy = float((intersection.sum() / (self.matrix.sum() + 1e-10)).item())

        if plot:
            names = list(self.names.values())
            Plots.bars(self._per_class_iou, names, "IoU per class", Path(save_dir) / "iou_bar_chart.svg", on_plot)

    def clear_stats(self):
        """Clear accumulated statistics."""
        self.matrix = None
        self.nt_per_image.fill(0)

    @property
    def miou(self):
        """Return mean IoU (foreground IoU only for binary segmentation)."""
        return self._miou

    @property
    def pixel_accuracy(self):
        """Return overall pixel accuracy."""
        return self._pixel_accuracy

    @property
    def per_class_iou(self):
        """Return per-class IoU values (foreground IoU only for binary segmentation)."""
        return self._per_class_iou

    @property
    def per_class_pixel_accuracy(self):
        """Return per-class pixel accuracy (diagonal / row sum for each class)."""
        return self._per_class_pixel_acc

    @property
    def fitness(self):
        """Return model fitness as mean IoU."""
        return self.miou

    @property
    def keys(self):
        """Return metric keys for logging."""
        return ["metrics/mIoU", "metrics/pixel_acc"]

    def mean_results(self):
        """Return mean results for logging."""
        return [self.miou, self.pixel_accuracy]

    def class_result(self, i: int) -> list[float]:
        """Return the result of evaluating the performance on a specific class."""
        if self._per_class_iou is None or len(self._per_class_iou) == 0:
            return [0.0, 0.0]
        c = self.ap_class_index[i]
        return [float(self._per_class_iou[c]), float(self._per_class_pixel_acc[c])]

    @property
    def ap_class_index(self):
        """Return the indices of classes present in the ground truth for per-class reporting."""
        return [i for i in range(self.nc) if self.nt_per_class[i] > 0]

    @property
    def results_dict(self):
        """Return results dictionary."""
        return dict(zip([*self.keys, "fitness"], [*self.mean_results(), self.fitness]))

    @property
    def curves(self):
        """Return an empty list because semantic segmentation has no PR curves."""
        return []

    @property
    def curves_results(self):
        """Return empty list (no PR curve results)."""
        return []

    def summary(self, normalize: bool = True, decimals: int = 5) -> list[dict]:
        """Generate a per-class summary of semantic segmentation metrics.

        Each row includes the class image and pixel counts, per-class IoU and pixel accuracy, and the global mIoU and
        pixel accuracy.

        Args:
            normalize (bool): For semantic metrics, values are already in [0, 1].
            decimals (int): Number of decimal places to round the metric values to.

        Returns:
            (list[dict]): A list of dictionaries, one per class, with per-class IoU, pixel accuracy, and shared scalars.
        """
        miou = round(self.miou, decimals)
        pixel_acc = round(self.pixel_accuracy, decimals)
        per_class = self.per_class_iou
        names = self.names or {i: str(i) for i in range(len(per_class))}
        return [
            {
                "Class": names.get(c, str(c)),
                "Images": int(self.nt_per_image[c]),
                "Pixels": int(self.nt_per_class[c]),
                "IoU": round(float(per_class[c]), decimals),
                "mIoU": miou,
                "pixel_acc": pixel_acc,
                "class_pixel_acc": round(float(self.per_class_pixel_accuracy[c]), decimals),
            }
            for c in self.ap_class_index
        ]


class DepthMetrics(SimpleClass, DataExportMixin):
    """Monocular depth estimation metrics: delta1-3, abs_rel, rmse, silog.

    Metrics are finalized per image, then averaged across the val set so every image weighs equally regardless of its
    valid-pixel count, matching the per-sample averaging used by Depth Anything V2 and Monodepth2. Images with fewer
    than 10 valid ground-truth pixels are skipped entirely, the same floor Depth Anything V2 applies to its own valid
    mask. Non-finite predictions are scored at a depth bound rather than hiding the image from the average. Per-image
    results are accumulated in float64 on CPU, so DDP reduction is still a plain sum-then-all_reduce. Following the
    standard Eigen evaluation protocol, pixels with gt outside (min_depth, max_depth) are excluded and predictions are
    clamped into that range.

    Attributes:
        min_depth (float): Minimum valid depth in meters.
        max_depth (float): Maximum valid depth in meters.
        align (str): Per-image scale alignment mode, "median" or "none".
        speed (dict[str, float]): Processing speed statistics.
    """

    def __init__(
        self,
        min_depth: float = 0.001,
        max_depth: float = 100.0,
        align: str = "median",
    ) -> None:
        """Initialize depth metric accumulators.

        Args:
            min_depth (float): Minimum valid depth in meters; pixels with gt <= min_depth are ignored.
            max_depth (float): Maximum valid depth in meters; pixels with gt >= max_depth are ignored and predictions
                are clamped to it.
            align (str): Per-image scale alignment before scoring, following the Depth Anything eval protocol. "median"
                rescales each prediction by median(gt)/median(pred) so affine-invariant (scale-ambiguous) outputs are
                comparable to metric GT; "none" disables alignment and scores predictions in their raw output scale.
        """
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.align = align
        self.speed = {"preprocess": 0.0, "inference": 0.0, "loss": 0.0, "postprocess": 0.0}
        self._totals = None
        self._count = 0.0
        self._results = {}

    def update_stats(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        """Accumulate per-image metrics, with per-image scale alignment.

        Args:
            preds (torch.Tensor): Predicted depth (B,1,H,W) or (B,H,W).
            targets (torch.Tensor): Ground-truth depth in meters, same shape.
        """
        p = preds.squeeze(1) if preds.ndim == 4 else preds
        g = targets.squeeze(1) if targets.ndim == 4 else targets
        if p.ndim == 2:  # single image (H,W) -> (1,H,W) so alignment is always per-image
            p, g = p[None], g[None]
        # Eigen protocol: score only pixels with gt inside (min_depth, max_depth)
        mask = (g > self.min_depth) & (g < self.max_depth)
        counts = mask.sum((1, 2)).tolist()
        if not any(c >= 10 for c in counts):  # Depth Anything V2 floor: aligning a few pixels is meaningless
            return
        if sum(counts) == mask.numel():
            p_flat, g_flat = p.reshape(-1).float(), g.reshape(-1).float()
        else:
            idx = mask.flatten(1).nonzero(as_tuple=True)
            p_flat, g_flat = p.flatten(1)[idx].float(), g.flatten(1)[idx].float()
        all_finite = True if self.align != "median" else bool(torch.isfinite(p_flat).all())
        batch_metrics = []
        for pv, gv, c in zip(p_flat.split(counts), g_flat.split(counts), counts):
            if c < 10:
                continue
            if self.align == "median":
                if all_finite:
                    pv = pv * (torch.median(gv) / torch.median(pv.clamp_min(self.min_depth)))
                else:
                    finite = torch.isfinite(pv)
                    if finite.any():
                        pv = pv * (torch.median(gv[finite]) / torch.median(pv[finite].clamp_min(self.min_depth)))
            pv = torch.nan_to_num(pv, nan=self.max_depth, posinf=self.max_depth, neginf=self.min_depth).clamp(
                self.min_depth, self.max_depth
            )
            thresh = torch.maximum(pv / gv, gv / pv)
            log_diff = torch.log(pv) - torch.log(gv)
            # λ=1 variance form (ZoeDepth/KITTI), centered to avoid float32 cancellation
            silog = (log_diff - log_diff.mean()).pow(2).mean().sqrt() * 100
            batch_metrics.append(
                torch.stack(
                    [
                        (thresh < 1.25).float().mean(),
                        (thresh < 1.25**2).float().mean(),
                        (thresh < 1.25**3).float().mean(),
                        (torch.abs(pv - gv) / gv).mean(),
                        ((pv - gv) ** 2).mean().sqrt(),
                        silog,
                    ]
                )
            )
        if self._totals is None:
            self._totals = torch.zeros(6, dtype=torch.float64)
        self._totals += torch.stack(batch_metrics).cpu().double().sum(0)  # float64 on CPU; MPS lacks float64
        self._count += len(batch_metrics)

    def process(self, *args, **kwargs) -> None:
        """Finalize metrics by averaging the accumulated per-image results.

        Arguments are accepted for interface parity with the other metrics classes and ignored.
        """
        if self._totals is None or self._count == 0:
            self._results = dict.fromkeys(self.keys, 0.0)
            return
        d1, d2, d3, abs_rel, rmse, silog = (float(x) for x in self._totals / self._count)
        self._results = {
            "metrics/delta1": d1,
            "metrics/delta2": d2,
            "metrics/delta3": d3,
            "metrics/abs_rel": abs_rel,
            "metrics/rmse": rmse,
            "metrics/silog": silog,
        }

    def clear_stats(self) -> None:
        """Reset accumulators."""
        self._totals = None
        self._count = 0.0
        self._results = {}

    @property
    def keys(self) -> list[str]:
        """Metric keys for logging."""
        return [
            "metrics/delta1",
            "metrics/delta2",
            "metrics/delta3",
            "metrics/abs_rel",
            "metrics/rmse",
            "metrics/silog",
        ]

    def mean_results(self) -> list[float]:
        """Return metric values in `keys` order."""
        return [self._results.get(k, 0.0) for k in self.keys]

    @property
    def delta1(self) -> float:
        """Mean per-image fraction of pixels with max(p/g, g/p) < 1.25."""
        return self._results.get("metrics/delta1", 0.0)

    @property
    def delta2(self) -> float:
        """Mean per-image fraction of pixels with max(p/g, g/p) < `1.25**2`."""
        return self._results.get("metrics/delta2", 0.0)

    @property
    def delta3(self) -> float:
        """Mean per-image fraction of pixels with max(p/g, g/p) < `1.25**3`."""
        return self._results.get("metrics/delta3", 0.0)

    @property
    def abs_rel(self) -> float:
        """Mean per-image absolute relative error."""
        return self._results.get("metrics/abs_rel", 0.0)

    @property
    def rmse(self) -> float:
        """Mean per-image root mean squared error (meters)."""
        return self._results.get("metrics/rmse", 0.0)

    @property
    def silog(self) -> float:
        """Mean per-image scale-invariant logarithmic error (x100)."""
        return self._results.get("metrics/silog", 0.0)

    @property
    def fitness(self) -> float:
        """Fitness = delta1 (higher is better)."""
        return self._results.get("metrics/delta1", 0.0)

    @property
    def results_dict(self) -> dict[str, float]:
        """Results dict including fitness."""
        return dict(zip([*self.keys, "fitness"], [*self.mean_results(), self.fitness]))

    @property
    def curves(self) -> list:
        """No PR curves for depth."""
        return []

    @property
    def curves_results(self) -> list:
        """No PR curve results for depth."""
        return []

    def summary(self, normalize: bool = True, decimals: int = 5) -> list[dict]:
        """Return a single-row summary of global depth metrics."""
        return [{k.split("/")[-1]: round(v, decimals) for k, v in self._results.items()}]
