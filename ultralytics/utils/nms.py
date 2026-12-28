# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import sys
import time

import numpy as np
import torch

from ultralytics.utils import LOGGER, PREDICT_IOU, PREDICT_MAX_DET
from ultralytics.utils.metrics import batch_probiou, box_iou
from ultralytics.utils.ops import xywh2xyxy
from ultralytics.utils.torch_utils import TORCH_1_13

TORCHVISION_NMS_MIN = 128  # more boxes run torchvision's NMS kernel, imported (~1s) only when first needed
_XPU_TORCHVISION_NMS = None  # whether torchvision.ops.nms runs on XPU, decided by the first XPU call


def non_max_suppression(
    prediction,
    conf_thres: float = 0.25,
    iou_thres: float = PREDICT_IOU,
    classes=None,
    agnostic: bool = False,
    multi_label: bool = False,
    max_det: int = PREDICT_MAX_DET,
    nc: int = 0,  # number of classes (optional)
    max_time_img: float = 0.05,
    max_nms: int = 30000,
    max_wh: int = 7680,
    rotated: bool = False,
    end2end: bool = False,
    return_idxs: bool = False,
    candidates=None,
):
    """Perform non-maximum suppression (NMS) on prediction results.

    Applies NMS to filter overlapping bounding boxes based on confidence and IoU thresholds. Supports multiple detection
    formats including standard boxes, rotated boxes, and masks. End-to-end outputs are only filtered by confidence,
    class, and max_det.

    Args:
        prediction (torch.Tensor | list | tuple): Predictions with shape (batch_size, 4 + num_classes + num_extra,
            num_boxes) containing xywh boxes, class scores, and optional extra channels (mask coefficients, keypoints,
            or angle), or end-to-end predictions with shape (batch_size, num_boxes, 6 + num_extra). For a list or tuple,
            the first element is used.
        conf_thres (float): Confidence threshold for filtering detections. Valid values are between 0.0 and 1.0.
        iou_thres (float): IoU threshold for NMS filtering. Valid values are between 0.0 and 1.0.
        classes (list[int], optional): List of class indices to consider. If None, all classes are considered.
        agnostic (bool): Whether to perform class-agnostic NMS.
        multi_label (bool): Whether each box can have multiple labels.
        max_det (int): Maximum number of detections to keep per image.
        nc (int): Number of classes; channels after 4 + nc are treated as extra channels. If 0, inferred as
            prediction.shape[1] - 4.
        max_time_img (float): Per-image allowance in seconds before warning about slow NMS.
        max_nms (int): Maximum number of boxes for NMS.
        max_wh (int): Per-class coordinate offset in pixels used to separate classes for class-aware NMS.
        rotated (bool): Whether to handle Oriented Bounding Boxes (OBB).
        end2end (bool): Whether the model is end-to-end and doesn't require NMS.
        return_idxs (bool): Whether to return the indices of kept detections.
        candidates (list | None): Optional destination for each image's detections before suppression.

    Returns:
        (list[torch.Tensor] | tuple[list[torch.Tensor], list[torch.Tensor]]): List of detections per image with shape
            (num_boxes, 6 + num_extra) containing (x1, y1, x2, y2, confidence, class, extra1, extra2, ...); with
            rotated=True the boxes stay in (x, y, w, h) format and the angle is the last extra channel. If
            return_idxs=True, returns a tuple of (output, keepi) where keepi contains, per image, the indices of the
            kept detections in the input predictions.
    """
    # Checks
    assert 0 <= conf_thres <= 1, f"Invalid Confidence threshold {conf_thres}, valid values are between 0.0 and 1.0"
    assert 0 <= iou_thres <= 1, f"Invalid IoU {iou_thres}, valid values are between 0.0 and 1.0"
    while isinstance(prediction, (list, tuple)):  # (inference_out, loss_out), Segment nests (inference_out, proto)
        prediction = prediction[0]  # select only inference output
    if classes is not None:
        classes = torch.tensor(classes, device=prediction.device)

    if prediction.shape[-1] == 6 or end2end:  # end-to-end model (BNC, i.e. 1,300,6)
        mask = prediction[..., 4] > conf_thres
        if classes is not None:
            mask &= (prediction[..., 5:6] == classes).any(-1)
        mask &= mask.cumsum(1) <= max_det  # limit before gathering, so results retain only the rows they return
        b, idx = mask.nonzero(as_tuple=True)  # one device sync for the whole batch
        counts = [len(b)] if len(mask) == 1 else mask.sum(1).tolist()
        # half backend outputs: match the float32 rows the NMS branch returns
        output = list(prediction[b, idx].float().split(counts))
        return (output, list(idx.split(counts))) if return_idxs else output

    bs = prediction.shape[0]  # batch size (BCN, i.e. 1,84,6300)
    nc = nc or (prediction.shape[1] - 4)  # number of classes
    extra = prediction.shape[1] - nc - 4  # number of extra info
    mi = 4 + nc  # mask start index

    # Settings
    # min_wh = 2  # (pixels) minimum box width and height
    time_limit = 2.0 + max_time_img * bs
    multi_label &= nc > 1  # multiple labels per box (adds 0.5ms/img)

    # Gather the candidates of every image at once: one device sync per batch instead of one or two per image
    is_cuda = prediction.is_cuda
    if is_cuda and not multi_label:  # single-pass CUDA max avoids transpose and a second reduction
        scores, cls_idx = prediction[:, 4:mi].max(1)
        b, a = (scores > conf_thres).nonzero(as_tuple=True)
        box, conf, j = prediction[b, :4, a], scores[b, a], cls_idx[b, a]
        mask = prediction[b, mi:, a] if extra else None
    else:  # vectorized amax on CPU/MPS avoids scanning argmax indices over rejected anchors
        b, a = (prediction[:, 4:mi].amax(1) > conf_thres).nonzero(as_tuple=True)
        box, cls, mask = prediction.transpose(-1, -2)[b, a].split((4, nc, extra), 1)
        if multi_label:
            i, j = torch.where(cls > conf_thres)
            box, conf, mask, b, a = box[i], cls[i, j], mask[i], b[i], a[i]
        else:  # older torch cannot reduce an empty tensor
            conf, j = cls.max(1) if len(cls) else (cls[:, 0], cls[:, 0].long())
    boxes_xy = box if rotated else xywh2xyxy(box)
    det = torch.cat((boxes_xy, conf[:, None], j[:, None].float(), *((mask,) if extra else ())), 1)
    if classes is not None:  # filter by class
        filt = (det[:, 5:6] == classes).any(1)
        det, b, a = det[filt], b[filt], a[filt]

    # One NMS call for the whole batch, bounded by its suppression-mask memory
    batched = bs > 1 and not (rotated or multi_label) and is_cuda and TORCH_1_13 and len(b) <= min(max_nms, 8192)
    if not batched or candidates is not None:
        counts = [len(b)] if bs == 1 else torch.bincount(b, minlength=bs).tolist()
        detections = det.split(counts)
        if candidates is not None:
            candidates.extend(detections)
    if batched:
        # The class offsets of the loop below, then one row offset per image that float64 adds without rounding
        boxes = (det[:, :4] + det[:, 5:6] * (0 if agnostic else max_wh)).double()
        boxes[:, 1::2] += (b * ((nc + 1) * max_wh))[:, None]
        i = nms_boxes(boxes, det[:, 4].double(), iou_thres)
        i = i[b[i].argsort(stable=True)]  # group by image, each still in descending confidence order
        counts = torch.bincount(b[i], minlength=bs).tolist()
        output = [v[:max_det] for v in det[i].split(counts)]
        return (output, [v[:max_det] for v in a[i].split(counts)]) if return_idxs else output

    if not rotated and prediction.device.type != "xpu" and min(max(counts, default=0), max_nms) > TORCHVISION_NMS_MIN:
        import torchvision  # noqa: F401, before the time limit starts: large candidate sets use its NMS kernel

    t = time.time()
    output, keepi = [det.new_empty((0, 6 + extra))] * bs, [a.new_empty(0)] * bs
    for xi, (x, xk) in enumerate(zip(detections, a.split(counts))):  # image index, (preds, preds indices)
        # Check shape
        n = x.shape[0]  # number of boxes
        if not n:  # no boxes
            continue
        if n > max_nms:  # excess boxes
            filt = x[:, 4].argsort(descending=True)[:max_nms]  # sort by confidence and remove excess boxes
            x, xk = x[filt], xk[filt]

        c = x[:, 5:6] * (0 if agnostic else max_wh)  # classes
        scores = x[:, 4]  # scores
        boxes = torch.cat((x[:, :2] + c, x[:, 2:4], x[:, -1:]), dim=-1) if rotated else x[:, :4] + c
        i = nms_boxes(boxes, scores, iou_thres, rotated=rotated, max_det=max_det)

        output[xi], keepi[xi] = x[i], xk[i]
    if time.time() - t > time_limit:  # a slow image must not leave the rest of the batch empty
        LOGGER.warning(f"NMS took longer than {time_limit:.3f}s for {bs} images")

    return (output, keepi) if return_idxs else output


def nms_boxes(
    boxes: torch.Tensor, scores: torch.Tensor, iou: float, rotated: bool = False, max_det: int | None = None
) -> torch.Tensor:
    """Suppress boxes already offset by class and return up to max_det indices in descending score order."""
    block = 1024 if boxes.is_cuda else 128
    if rotated and len(boxes) > 2 * block and boxes.device.type in {"cpu", "cuda"}:
        # Dense text: Fast NMS compares each column only with earlier rows, including those already suppressed.
        order = scores.argsort(descending=True)
        boxes = boxes[order]
        keep = torch.zeros_like(order, dtype=torch.bool)
        for j in range(0, len(boxes), block):
            end = j + block
            overlaps = batch_probiou(boxes[:end], boxes[j:end])
            keep[j:end] = ~(overlaps.triu_(diagonal=1 - j) > iou).any(0)
            if max_det is not None and end >= max_det and keep[:end].sum() >= max_det:
                break
        indices = order[keep]
    elif rotated:
        indices = TorchNMS.fast_nms(boxes, scores, iou, iou_func=batch_probiou)
    elif (boxes.is_cuda and "torchvision" in sys.modules) or len(boxes) > TORCHVISION_NMS_MIN:  # lazy for small sets
        if boxes.device.type == "xpu":
            indices = xpu_torchvision_nms(boxes, scores, iou)
            if indices is None:
                indices = TorchNMS.nms(boxes, scores, iou)
        else:
            import torchvision

            indices = torchvision.ops.nms(boxes, scores, iou)
    else:
        indices = TorchNMS.nms(boxes, scores, iou)
    return indices[:max_det]


def xpu_torchvision_nms(boxes: torch.Tensor, scores: torch.Tensor, iou: float) -> torch.Tensor | None:
    """Run torchvision NMS on XPU, or return None so the caller falls back to TorchNMS.

    The first XPU call decides for the process: without torchvision or its XPU NMS kernel, every later call returns
    None. After a successful call, a RuntimeError such as running out of memory falls back for that call only.
    """
    global _XPU_TORCHVISION_NMS
    if _XPU_TORCHVISION_NMS is False:
        return None
    try:
        import torchvision

        i = torchvision.ops.nms(boxes, scores, iou)
    except (ImportError, RuntimeError) as e:
        if _XPU_TORCHVISION_NMS and not isinstance(e, NotImplementedError):
            LOGGER.debug(f"torchvision NMS failed on XPU, using TorchNMS for this call: {e}")
        else:
            LOGGER.warning(f"torchvision NMS is unavailable on XPU, using slower TorchNMS: {e}")
            _XPU_TORCHVISION_NMS = False
        return None
    _XPU_TORCHVISION_NMS = True
    return i


class TorchNMS:
    """Ultralytics custom NMS implementation optimized for YOLO.

    This class provides static methods for performing non-maximum suppression (NMS) operations on bounding boxes,
    including standard NMS and fast NMS.

    Methods:
        fast_nms: Fast-NMS using upper triangular matrix operations.
        nms: Optimized NMS with early termination that matches torchvision behavior exactly.

    Examples:
        Perform standard NMS on boxes and scores
        >>> boxes = torch.tensor([[0, 0, 10, 10], [5, 5, 15, 15]])
        >>> scores = torch.tensor([0.9, 0.8])
        >>> keep = TorchNMS.nms(boxes, scores, 0.5)
    """

    @staticmethod
    def fast_nms(
        boxes: torch.Tensor,
        scores: torch.Tensor,
        iou_threshold: float,
        use_triu: bool = True,
        iou_func=box_iou,
        exit_early: bool = True,
    ) -> torch.Tensor:
        """Fast-NMS implementation from https://arxiv.org/pdf/1904.02689 using upper triangular matrix operations.

        Args:
            boxes (torch.Tensor): Bounding boxes with shape (N, 4) in xyxy format, or (N, 5) in xywhr format when
                iou_func is batch_probiou.
            scores (torch.Tensor): Confidence scores with shape (N,).
            iou_threshold (float): IoU threshold for suppression.
            use_triu (bool): Whether to use torch.triu operator for upper triangular matrix operations. If False, the
                lower triangle is masked by index instead, which exports without Trilu and traces device-agnostically.
            iou_func (callable): Function to compute IoU between boxes.
            exit_early (bool): Whether to return early if there are no boxes.

        Returns:
            (torch.Tensor): Indices of boxes to keep after NMS, sorted by descending score.

        Examples:
            Apply NMS to a set of boxes
            >>> boxes = torch.tensor([[0, 0, 10, 10], [5, 5, 15, 15]])
            >>> scores = torch.tensor([0.9, 0.8])
            >>> keep = TorchNMS.fast_nms(boxes, scores, 0.5)
        """
        if boxes.numel() == 0 and exit_early:
            return torch.empty((0,), dtype=torch.int64, device=boxes.device)

        sorted_idx = torch.argsort(scores, descending=True)
        boxes = boxes[sorted_idx]
        ious = iou_func(boxes, boxes)
        if use_triu:
            ious = ious.triu_(diagonal=1)
        else:
            i = torch.ones_like(sorted_idx).cumsum(0)
            ious = ious * (i.view(-1, 1) < i.view(1, -1))
        # NOTE: no if-else on len(boxes), keeping this path exportable
        pick = torch.nonzero((ious > iou_threshold).sum(0) <= 0)[:, 0]
        return sorted_idx[pick]

    @staticmethod
    def nms(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float) -> torch.Tensor:
        """Greedy NMS matching torchvision, run on the host after a single device-to-host copy.

        Each kept box, in descending score order, suppresses the later boxes that overlap it by more than the threshold.
        Overlaps are evaluated in blocks of 256 sorted boxes against the boxes still kept, bounding memory.

        Args:
            boxes (torch.Tensor): Bounding boxes with shape (N, 4) in xyxy format.
            scores (torch.Tensor): Confidence scores with shape (N,).
            iou_threshold (float): IoU threshold for suppression.

        Returns:
            (torch.Tensor): Indices of boxes to keep after NMS, sorted by descending score.

        Examples:
            Apply NMS to a set of boxes
            >>> boxes = torch.tensor([[0, 0, 10, 10], [5, 5, 15, 15]])
            >>> scores = torch.tensor([0.9, 0.8])
            >>> keep = TorchNMS.nms(boxes, scores, 0.5)
        """
        f64 = boxes.dtype == torch.float64  # torchvision accumulates in float64 for float64 boxes, otherwise float32
        dtype = torch.float64 if f64 or scores.dtype == torch.float64 else torch.float32  # sort at score precision
        x = torch.cat((boxes.to(dtype), scores[:, None].to(dtype)), 1).detach().cpu().numpy()
        order = np.argsort(-x[:, 4], kind="stable")
        x1, y1, x2, y2 = x[order, :4].astype(np.float64 if f64 else np.float32, copy=False).T
        # torchvision compares IoUs in float64 on CPU and against a float32 threshold on accelerators; an array, as
        # NumPy 1.x would cast a float64 scalar down to the float32 IoUs
        thr = np.array([iou_threshold if boxes.device.type == "cpu" else np.float32(iou_threshold)], np.float64)
        keep = np.ones(len(order), dtype=bool)
        with np.errstate(invalid="ignore", divide="ignore"):  # degenerate boxes give NaN IoUs that suppress nothing
            area = (x2 - x1) * (y2 - y1)
            for s in range(0, len(order), 256):
                r, c = np.arange(s, min(s + 256, len(order)))[:, None], np.flatnonzero(keep[s:]) + s
                w = (np.minimum(x2[r], x2[c]) - np.maximum(x1[r], x1[c])).clip(0)
                inter = w * (np.minimum(y2[r], y2[c]) - np.maximum(y1[r], y1[c])).clip(0)
                over = (inter / (area[r] + area[c] - inter) > thr) & (c > r)
                for i, row in zip(r[:, 0].tolist(), over):
                    if keep[i]:
                        keep[c[row]] = False
        return torch.from_numpy(order[keep]).to(boxes.device)
