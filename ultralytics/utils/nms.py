# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

import sys
import time

import torch

from ultralytics.utils import LOGGER, PREDICT_IOU
from ultralytics.utils.metrics import batch_probiou, box_iou
from ultralytics.utils.ops import xywh2xyxy
from ultralytics.utils.torch_utils import TORCH_1_13

_TORCHVISION_NMS = None  # False after an ImportError


def _get_torchvision_nms(load: bool = False):
    """Return torchvision.ops.nms when loaded, or lazily import it once when load=True."""
    global _TORCHVISION_NMS
    if _TORCHVISION_NMS is None and (load or sys.modules.get("torchvision") is not None):
        try:
            import torchvision

            _TORCHVISION_NMS = torchvision.ops.nms
        except ImportError:
            _TORCHVISION_NMS = False
    return _TORCHVISION_NMS or None


def non_max_suppression(
    prediction,
    conf_thres: float = 0.25,
    iou_thres: float = PREDICT_IOU,
    classes=None,
    agnostic: bool = False,
    multi_label: bool = False,
    max_det: int = 300,
    nc: int = 0,  # number of classes (optional)
    max_time_img: float = 0.05,
    max_nms: int = 30000,
    max_wh: int = 7680,
    rotated: bool = False,
    end2end: bool = False,
    return_idxs: bool = False,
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
        max_time_img (float): Maximum time in seconds for processing one image.
        max_nms (int): Maximum number of boxes for NMS.
        max_wh (int): Per-class coordinate offset in pixels used to separate classes for class-aware NMS.
        rotated (bool): Whether to handle Oriented Bounding Boxes (OBB).
        end2end (bool): Whether the model is end-to-end and doesn't require NMS.
        return_idxs (bool): Whether to return the indices of kept detections.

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
    if isinstance(prediction, (list, tuple)):  # model in validation mode, output = (inference_out, loss_out)
        prediction = prediction[0]  # select only inference output
    if classes is not None:
        classes = torch.tensor(classes, device=prediction.device)

    if prediction.shape[-1] == 6 or end2end:  # end-to-end model (BNC, i.e. 1,300,6)
        if not prediction.shape[0]:
            return ([], []) if return_idxs else []
        mask = prediction[:, :, 4] > conf_thres
        if classes is not None:
            mask &= (prediction[:, :, 5:6] == classes).any(-1)
        if prediction.shape[0] > 1:
            b_idx, n_idx = mask.nonzero(as_tuple=True)
            if not b_idx.numel():
                output = [prediction.new_zeros((0, prediction.shape[-1]), dtype=torch.float32)] * prediction.shape[0]
                keepi = [torch.empty(0, dtype=torch.long, device=prediction.device)] * prediction.shape[0]
                return (output, keepi) if return_idxs else output
            counts = mask.sum(1).tolist()
            output = [t[:max_det] for t in prediction[b_idx, n_idx].float().split(counts)]
            keepi = [t[:max_det] for t in n_idx.split(counts)] if return_idxs else []
            return (output, keepi) if return_idxs else output
        idx = mask[0].nonzero(as_tuple=False).view(-1)[:max_det]
        output, keepi = [prediction[0, idx].float()], [idx]
        return (output, keepi) if return_idxs else output

    bs = prediction.shape[0]  # batch size (BCN, i.e. 1,84,6300)
    nc = nc or (prediction.shape[1] - 4)  # number of classes
    extra = prediction.shape[1] - nc - 4  # number of extra info
    mi = 4 + nc  # mask start index
    xc = prediction[:, 4:mi].amax(1) > conf_thres  # candidates

    # Settings
    # min_wh = 2  # (pixels) minimum box width and height
    time_limit = 2.0 + max_time_img * bs  # seconds to quit after
    multi_label &= nc > 1  # multiple labels per box (adds 0.5ms/img)

    prediction = prediction.transpose(-1, -2)  # shape(1,84,6300) to shape(1,6300,84)

    def decode(x: torch.Tensor):
        if not rotated:
            x[:, :4] = xywh2xyxy(x[:, :4])
        box, cls, mask = x.split((4, nc, extra), 1)
        sel = None
        if multi_label:
            i, j = torch.where(cls > conf_thres)
            x, sel = torch.cat((box[i], x[i, 4 + j, None], j[:, None].float(), mask[i]), 1), i
        else:
            conf, j = cls.max(1, keepdim=True)  # every row already passed `xc`, the same best-class threshold
            x = torch.cat((box, conf, j.float(), mask), 1)
        if classes is not None:
            filt = (x[:, 5:6] == classes).any(1)
            x = x[filt]
            sel = filt if sel is None else sel[filt]
        return x, sel

    output = [torch.zeros((0, 6 + extra), device=prediction.device)] * bs
    keepi = [torch.empty(0, dtype=torch.long, device=prediction.device)] * bs  # to store the kept idxs
    if (
        bs > 1
        and not rotated
        and not multi_label
        and TORCH_1_13
        and prediction.device.type == "cuda"
        and (tv_nms := _get_torchvision_nms(load=True))
    ):
        b_idx, a_idx = xc.nonzero(as_tuple=True)
        if not b_idx.numel():
            return (output, keepi) if return_idxs else output
        batch_max_nms = min(max_nms, 8192)
        if classes is not None or b_idx.numel() <= batch_max_nms:
            x, sel = decode(prediction[b_idx, a_idx])
            if sel is not None:
                b_idx = b_idx[sel]
                if return_idxs:
                    a_idx = a_idx[sel]
            if x.shape[0] <= batch_max_nms:
                if not x.shape[0]:
                    return (output, keepi) if return_idxs else output
                y_span = (x[:, 1::2].max() - x[:, 1::2].min()).clamp_(min=0) + 1.0
                y_span = torch.where(torch.isfinite(y_span), y_span, x.new_tensor(max(max_wh, 1)))
                cx = x[:, 5] * (0 if agnostic else max_wh)
                by = b_idx * y_span
                keep = tv_nms(x[:, :4] + torch.stack((cx, by, cx, by), 1), x[:, 4], iou_thres)
                b_keep = b_idx[keep]
                keep = keep[b_keep.argsort(stable=True)]
                counts = torch.bincount(b_keep, minlength=bs).tolist()
                output = [t[:max_det] for t in x[keep].split(counts)]
                if return_idxs:
                    keepi = [t[:max_det] for t in a_idx[keep].split(counts)]
                return (output, keepi) if return_idxs else output
    xinds = (
        torch.arange(prediction.shape[1], device=prediction.device).expand(bs, -1)[..., None]
        if return_idxs
        else [None] * bs
    )
    t = time.time()
    for xi, (x, xk) in enumerate(zip(prediction, xinds)):  # image index, (preds, preds indices)
        # Apply constraints
        # x[((x[:, 2:4] < min_wh) | (x[:, 2:4] > max_wh)).any(1), 4] = 0  # width-height
        filt = xc[xi]  # confidence
        x = x[filt]
        if not x.shape[0]:
            continue
        x, sel = decode(x)
        if return_idxs:
            xk = xk[filt]
            if sel is not None:
                xk = xk[sel]

        # Check shape
        n = x.shape[0]  # number of boxes
        if not n:  # no boxes
            continue
        if n > max_nms:  # excess boxes
            filt = x[:, 4].argsort(descending=True)[:max_nms]  # sort by confidence and remove excess boxes
            x = x[filt]
            if return_idxs:
                xk = xk[filt]

        c = x[:, 5:6] * (0 if agnostic else max_wh)  # classes
        scores = x[:, 4]  # scores
        boxes = torch.cat((x[:, :2] + c, x[:, 2:4], x[:, -1:]), dim=-1) if rotated else x[:, :4] + c
        i = nms_boxes(boxes, scores, iou_thres, rotated=rotated)
        i = i[:max_det]  # limit detections

        output[xi] = x[i]
        if return_idxs:
            keepi[xi] = xk[i].view(-1)
        if (time.time() - t) > time_limit:
            LOGGER.warning(f"NMS time limit {time_limit:.3f}s exceeded")
            break  # time limit exceeded

    return (output, keepi) if return_idxs else output


def nms_boxes(boxes: torch.Tensor, scores: torch.Tensor, iou: float, rotated: bool = False) -> torch.Tensor:
    """Suppress boxes already offset by class, retaining the existing device-specific NMS implementation."""
    if rotated:
        return TorchNMS.fast_nms(boxes, scores, iou, iou_func=batch_probiou)
    if boxes.device.type != "xpu" and (
        tv_nms := _get_torchvision_nms(load=boxes.device.type == "cuda" and boxes.shape[0] > 32)
    ):
        return tv_nms(boxes, scores, iou)
    return TorchNMS.nms(boxes, scores, iou)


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
        pick = torch.nonzero((ious > iou_threshold).sum(0) <= 0).squeeze_(-1)
        return sorted_idx[pick]

    @staticmethod
    def nms(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float) -> torch.Tensor:
        """Optimized NMS with early termination that matches torchvision behavior exactly.

        Args:
            boxes (torch.Tensor): Bounding boxes with shape (N, 4) in xyxy format.
            scores (torch.Tensor): Confidence scores with shape (N,).
            iou_threshold (float): IoU threshold for suppression.

        Returns:
            (torch.Tensor): Indices of boxes to keep after NMS.

        Examples:
            Apply NMS to a set of boxes
            >>> boxes = torch.tensor([[0, 0, 10, 10], [5, 5, 15, 15]])
            >>> scores = torch.tensor([0.9, 0.8])
            >>> keep = TorchNMS.nms(boxes, scores, 0.5)
        """
        if boxes.numel() == 0:
            return torch.empty((0,), dtype=torch.int64, device=boxes.device)

        # Pre-allocate and extract coordinates once
        x1, y1, x2, y2 = boxes.unbind(1)
        areas = (x2 - x1) * (y2 - y1)

        # Sort by scores descending
        order = scores.argsort(0, descending=True)

        # Pre-allocate keep list with maximum possible size
        keep = torch.zeros(order.numel(), dtype=torch.int64, device=boxes.device)
        keep_idx = 0
        while order.numel() > 0:
            i = order[0]
            keep[keep_idx] = i
            keep_idx += 1

            if order.numel() == 1:
                break
            # Vectorized IoU calculation for remaining boxes
            rest = order[1:]
            xx1 = torch.maximum(x1[i], x1[rest])
            yy1 = torch.maximum(y1[i], y1[rest])
            xx2 = torch.minimum(x2[i], x2[rest])
            yy2 = torch.minimum(y2[i], y2[rest])

            # Fast intersection and IoU
            w = (xx2 - xx1).clamp_(min=0)
            h = (yy2 - yy1).clamp_(min=0)
            inter = w * h
            # Early exit: skip IoU calculation if no intersection
            if inter.sum() == 0:
                # No overlaps with current box, keep all remaining boxes
                order = rest
                continue
            iou = inter / (areas[i] + areas[rest] - inter)
            # Keep boxes with IoU <= threshold
            order = rest[iou <= iou_threshold]

        return keep[:keep_idx]
