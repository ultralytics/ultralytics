# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import contextlib
import math
import re
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ultralytics.utils import NOT_MACOS14, TORCH_VERSION
from ultralytics.utils.checks import check_version
from ultralytics.utils.torch_utils import get_torch_device_backend


class Profile(contextlib.ContextDecorator):
    """Ultralytics Profile class for timing code execution.

    Use as a decorator with @Profile() or as a context manager with 'with Profile():'. Provides accurate timing
    measurements with accelerator synchronization support.

    Attributes:
        t (float): Accumulated time in seconds.
        dt (float): Elapsed time in seconds of the most recent timed block.
        device (torch.device): Device used for model inference.
        accelerator (module | None): PyTorch device module used for timing synchronization, None if not needed.

    Examples:
        Use as a context manager to time code execution
        >>> with Profile() as dt:
        ...     pass  # slow operation here
        >>> str(dt).startswith("Elapsed time is ")
        True

        Use as a decorator to time function execution
        >>> @Profile()
        ... def slow_function():
        ...     time.sleep(0.1)
    """

    def __init__(self, t: float = 0.0, device: torch.device | None = None):
        """Initialize the Profile class.

        Args:
            t (float): Initial accumulated time in seconds.
            device (torch.device, optional): Device used for model inference to enable accelerator synchronization.
        """
        self.t = t
        self.device = device
        device_type = getattr(device, "type", str(device).split(":")[0] if device else None)
        self.accelerator = get_torch_device_backend(device_type) if device_type in {"cuda", "npu", "xpu"} else None

    def __enter__(self):
        """Start timing."""
        self.start = self.time()
        return self

    def __exit__(self, type, value, traceback):
        """Stop timing."""
        self.dt = self.time() - self.start  # delta-time
        self.t += self.dt  # accumulate dt

    def __str__(self):
        """Return a human-readable string representing the accumulated elapsed time."""
        return f"Elapsed time is {self.t} s"

    def time(self):
        """Return the current time with accelerator synchronization if applicable."""
        if self.accelerator is not None:
            self.accelerator.current_stream(self.device).synchronize()  # a device sync breaks CUDA graph captures
        return time.perf_counter()


def merge_tiles(
    predictions: list[dict], windows: list[tuple], shape: tuple[int, int], iou: float, agnostic: bool, max_det: int
) -> dict:
    """Merge tile payloads after task postprocessing has restored their native window coordinates.

    Each payload contains bboxes (xyxy or xywhr), conf and cls, optionally with masks, keypoints or extra columns;
    alternatively it contains one semantic_mask, depth or probs tensor. Masks match their window size or a whole-pixel
    stride of it, inferred from the larger side; dense maps match their window size. Boxes cut by an interior window
    edge are dropped when another window sees them clear of its edges and a kept box covers them, then NMS removes
    duplicates. Masks, dense or box-local `(rois, masks, shape)`, return box-local in the full image frame.
    """
    from ultralytics.utils.nms import nms_boxes

    first = predictions[0]
    if len(windows) == 1 and windows[0] == (0, 0, shape[1], shape[0]):
        return first
    if "probs" in first:
        return {"probs": torch.stack([p["probs"] for p in predictions]).mean(0)}
    if "bboxes" not in first:
        key = next(iter(first))  # semantic class map or depth
        discrete = key == "semantic_mask"
        template = first[key]
        output = template.new_zeros(shape)
        weights = template.new_zeros(shape, dtype=torch.float32)
        h, w = template.shape
        y, x = torch.arange(h, device=output.device), torch.arange(w, device=output.device)
        weight = torch.minimum(torch.minimum(y + 1, h - y)[:, None], torch.minimum(x + 1, w - x)[None]).float()
        for pred, (x1, y1, x2, y2) in zip(predictions, windows):
            if discrete:
                current = weights[y1:y2, x1:x2]
                output[y1:y2, x1:x2] = torch.where(weight > current, pred[key], output[y1:y2, x1:x2])
                weights[y1:y2, x1:x2] = torch.maximum(weight, current)
            else:
                output[y1:y2, x1:x2].add_(pred[key] * weight)
                weights[y1:y2, x1:x2].add_(weight)
        return {key: output if discrete else output / weights}

    boxes = torch.cat([p["bboxes"] for p in predictions]).float()
    rotated = boxes.shape[1] == 5
    regions = boxes.new_tensor(windows)
    own = torch.cat([r.expand(len(p["bboxes"]), 4) for r, p in zip(regions, predictions)])  # MPS-safe when empty
    offsets = own[:, :2]
    boxes[:, :2].add_(offsets)
    if not rotated:
        boxes[:, 2:4].add_(offsets)
    corners = xywhr2xyxyxyxy(boxes) if rotated else boxes.reshape(-1, 2, 2)
    # PyTorch<1.9 raises on reductions of empty tensors
    extent = torch.cat((corners.amin(1), corners.amax(1)), 1) if len(boxes) else boxes.new_zeros(0, 4)
    # A box touching an interior window edge is a cut fragment when another window sees it clear of its own interior
    # edges, because that window saw the whole object.
    border = own.new_tensor([0, 0, shape[1], shape[0]])
    fragment = torch.cat((extent[:, :2] <= own[:, :2] + 2, extent[:, 2:] >= own[:, 2:] - 2), 1) & (own != border)
    fragment = fragment.any(1)
    if fragment.any():
        e = extent[fragment, None]
        inside = torch.cat((regions[:, :2] + 2 < e[..., :2], regions[:, 2:] - 2 > e[..., 2:]), -1) | (regions == border)
        fragment[fragment.clone()] = inside.all(-1).any(1)
    valid = (~fragment).nonzero().squeeze(1)
    output = {k: torch.cat([p[k] for p in predictions]) for k in first if k not in {"bboxes", "masks", "keypoints"}}
    classes = output["cls"][:, None] * (0 if agnostic else 2 * max(shape) + 1)
    candidates = torch.cat((boxes[:, :2] + classes, boxes[:, 2:]), 1) if rotated else boxes + classes
    keep = valid[nms_boxes(candidates[valid], output["conf"][valid].float(), iou, rotated, max_det)]
    if fragment.any():  # restore fragments no kept box of their class covers by half, i.e. the whole view missed them
        lone = fragment.nonzero().squeeze(1)
        e, k = (extent + classes)[lone, None], (extent + classes)[keep]  # class offsets separate classes as in NMS
        overlap = (torch.min(e[..., 2:], k[:, 2:]) - torch.max(e[..., :2], k[:, :2])).clamp(0).prod(-1)
        keep = torch.cat((keep, lone[~(overlap > (e[..., 2:] - e[..., :2]).prod(-1) / 2).any(1)]))
        keep = keep[nms_boxes(candidates[keep], output["conf"][keep].float(), iou, rotated, max_det)]
    output = {"bboxes": boxes[keep], **{k: v[keep] for k, v in output.items()}}
    if "keypoints" in first:
        keypoints = torch.cat([p["keypoints"] for p in predictions])[keep]
        keypoints[..., :2].add_(offsets[keep, None])
        output["keypoints"] = keypoints
    if tiles := [(p["masks"], window) for p, window in zip(predictions, windows) if "masks" in p]:
        template, (x1, y1, x2, y2) = tiles[0]
        r = round(max(x2 - x1, y2 - y1) / max(template[2] if isinstance(template, tuple) else template.shape[-2:]))
        h, w = -(-shape[0] // r), -(-shape[1] // r)
        rois, masks = [], []
        for m, window in tiles:
            if not isinstance(m, tuple):  # a dense stack is box-local with every box spanning its window
                rows = [[0, 0, m.shape[2], m.shape[1], 0, j] for j in range(len(m))]
                m = torch.tensor(rows, dtype=torch.long, device=m.device).view(-1, 6), [m]
            x1, y1 = ((v - r // 2 + r - 1) // r for v in window[:2])  # first sampled pixel, x1 when r=1
            rois.append(m[0] + m[0].new_tensor([x1, y1, x1, y1, len(masks), 0]))
            masks += m[1]
        output["masks"] = clip_boxes(torch.cat(rois)[keep], (h, w)), masks, (h, w)
    return output


def segment2box(segment: np.ndarray, width: int = 640, height: int = 640) -> np.ndarray:
    """Convert segment coordinates to bounding box coordinates.

    Converts a single segment label to a box label by finding the minimum and maximum x and y coordinates of the polygon
    clipped to the image, so segments crossing the image boundary keep their visible extent. Segments entirely inside
    the image, or whose bounding box lies entirely outside it, return immediately without clipping.

    Args:
        segment (np.ndarray): Segment coordinates in format (N, 2) where N is number of points.
        width (int): Width of the image in pixels.
        height (int): Height of the image in pixels.

    Returns:
        (np.ndarray): Bounding box coordinates in xyxy format [x1, y1, x2, y2], or zeros if the segment is empty or
            entirely outside the image.
    """
    if not len(segment):
        return np.zeros(4, dtype=segment.dtype)
    x, y = segment[:, 0], segment[:, 1]
    xmin, ymin, xmax, ymax = x.min(), y.min(), x.max(), y.max()
    if xmin >= 0 and ymin >= 0 and xmax <= width and ymax <= height:  # fully inside image
        return np.array([xmin, ymin, xmax, ymax], dtype=segment.dtype)
    if xmax < 0 or ymax < 0 or xmin > width or ymin > height:  # fully outside image
        return np.zeros(4, dtype=segment.dtype)
    visible, points = np.ones(len(segment), bool), []
    for axis, low, high, size, other_size in ((0, xmin, xmax, width, height), (1, ymin, ymax, height, width)):
        for bound, crossed, beyond in ((0, low < 0, np.less), (size, high > size, np.greater)):
            if crossed:  # intersect only the edges whose endpoints lie on different sides of this boundary line
                outside = beyond(segment[:, axis], bound)
                visible &= ~outside
                i = np.flatnonzero(outside != np.concatenate((outside[1:], outside[:1])))
                start = segment[i]
                delta = segment[(i + 1) % len(segment)] - start
                inter = start + ((segment.dtype.type(bound) - start[:, axis]) / delta[:, axis])[:, None] * delta
                other = inter[:, 1 - axis]
                points.append(inter[(other >= 0) & (other <= other_size)])
    for px, py in ((0, 0), (width, 0), (0, height), (width, height)):
        in_bounds = xmin <= px <= xmax and ymin <= py <= ymax  # only then can the corner be inside the segment
        if in_bounds and cv2.pointPolygonTest(segment.astype(np.float32), (float(px), float(py)), False) >= 0:
            points.append([(px, py)])
    points = np.concatenate((segment.compress(visible, 0), *points))
    if not len(points):
        return np.zeros(4, dtype=segment.dtype)
    x, y = points[:, 0], points[:, 1]  # per-column reductions are much faster than points.min(0) on (N, 2)
    box = max(x.min(), 0), max(y.min(), 0), min(x.max(), width), min(y.max(), height)  # intersections can round outside
    return np.array(box, dtype=segment.dtype)


def scale_boxes(
    img1_shape: tuple[int, int],
    boxes: torch.Tensor | np.ndarray,
    img0_shape: tuple[int, int],
    ratio_pad: tuple | None = None,
    padding: bool = True,
    xywh: bool = False,
) -> torch.Tensor | np.ndarray:
    """Rescale bounding boxes from one image shape to another.

    Rescales bounding boxes from img1_shape to img0_shape, accounting for padding and aspect ratio changes. Supports
    both xyxy and xywh box formats. Boxes are modified in place.

    Args:
        img1_shape (tuple[int, int]): Shape of the source image (height, width).
        boxes (torch.Tensor | np.ndarray): Bounding boxes to rescale in format (N, 4).
        img0_shape (tuple[int, int]): Shape of the target image (height, width).
        ratio_pad (tuple, optional): Ratio and padding as ((ratio_h, ratio_w), (pad_w, pad_h)).
        padding (bool): Whether boxes are based on YOLO-style augmented images with padding.
        xywh (bool): Whether box format is xywh (True) or xyxy (False).

    Returns:
        (torch.Tensor | np.ndarray): Rescaled bounding boxes in the same format as input, clipped to img0_shape for xyxy
            boxes.
    """
    if not len(boxes):
        return boxes
    if ratio_pad is None:  # calculate from img0_shape
        pad_y, pad_x, new_h, new_w = letterbox_span(img1_shape, img0_shape)
        gain_y, gain_x = new_h / img0_shape[0], new_w / img0_shape[1]
    else:
        gain_y, gain_x = ratio_pad[0]
        pad_x, pad_y = ratio_pad[1]

    for axis, pad, gain in ((0, pad_x, gain_x), (1, pad_y, gain_y)):
        if isinstance(boxes, torch.Tensor):
            coords = boxes[..., axis:4:2]
            if padding and pad:
                (coords[..., :1] if xywh else coords).sub_(pad)
            if gain != 1:
                coords.div_(gain)
        else:  # Individual NumPy columns preserve scalar precision and scale efficiently on strided arrays.
            for i in (axis, axis + 2):
                coord = boxes[..., i]
                if padding and pad and (not xywh or i < 2):
                    coord -= pad
                if gain != 1:
                    coord /= gain
    return boxes if xywh else clip_boxes(boxes, img0_shape)


def make_divisible(x: float, divisor):
    """Return the smallest number >= x that is divisible by the given divisor.

    Args:
        x (int | float): The number to make divisible.
        divisor (int | torch.Tensor): The divisor.

    Returns:
        (int): The smallest number >= x divisible by the divisor.
    """
    if isinstance(divisor, torch.Tensor):
        divisor = int(divisor.max())  # to int
    return math.ceil(x / divisor) * divisor


def clip_boxes(boxes, shape):
    """Clip bounding boxes to image boundaries in place.

    Args:
        boxes (torch.Tensor | np.ndarray): Bounding boxes in xyxy format to clip.
        shape (tuple): Image shape as HWC or HW (supports both).

    Returns:
        (torch.Tensor | np.ndarray): Clipped bounding boxes.
    """
    h, w = shape[:2]  # supports both HWC or HW shapes
    if isinstance(boxes, torch.Tensor):
        if NOT_MACOS14 and not (boxes.device.type == "mps" and check_version(TORCH_VERSION, "<2.5.0")):
            boxes[..., 0:4:2].clamp_(0, w)  # x1, x2
            boxes[..., 1:4:2].clamp_(0, h)  # y1, y2
        else:  # MPS strided in-place bug on macOS 14 or torch<2.5
            boxes[..., 0] = boxes[..., 0].clamp(0, w)
            boxes[..., 1] = boxes[..., 1].clamp(0, h)
            boxes[..., 2] = boxes[..., 2].clamp(0, w)
            boxes[..., 3] = boxes[..., 3].clamp(0, h)
    else:  # np.ndarray
        for i, limit in enumerate((w, h, w, h)):
            col = boxes[..., i]
            col.clip(0, limit, out=col, casting="unsafe")  # fractional limits may clip integer boxes
    return boxes


def clip_coords(coords, shape):
    """Clip line coordinates to image boundaries in place.

    Args:
        coords (torch.Tensor | np.ndarray): Line coordinates to clip, with x and y in the first two channels of the last
            dimension.
        shape (tuple): Image shape as HWC or HW (supports both).

    Returns:
        (torch.Tensor | np.ndarray): Clipped coordinates.
    """
    h, w = shape[:2]  # supports both HWC or HW shapes
    if isinstance(coords, torch.Tensor):
        if NOT_MACOS14 and not (coords.device.type == "mps" and check_version(TORCH_VERSION, "<2.5.0")):
            coords[..., 0].clamp_(0, w)  # x
            coords[..., 1].clamp_(0, h)  # y
        else:  # MPS strided in-place bug on macOS 14 or torch<2.5
            coords[..., 0] = coords[..., 0].clamp(0, w)
            coords[..., 1] = coords[..., 1].clamp(0, h)
    else:  # np.array
        coords[..., 0] = coords[..., 0].clip(0, w)  # x
        coords[..., 1] = coords[..., 1].clip(0, h)  # y
    return coords


def xyxy2xywh(x):
    """Convert bounding box coordinates from (x1, y1, x2, y2) format to (x, y, width, height) format.

    (x1, y1) is the top-left corner, (x2, y2) is the bottom-right corner, and (x, y) is the box center.

    Args:
        x (np.ndarray | torch.Tensor | list | tuple): Input bounding box coordinates in (x1, y1, x2, y2) format.

    Returns:
        (np.ndarray | torch.Tensor): Bounding box coordinates in (x, y, width, height) format.
    """
    if isinstance(x, (list, tuple)):
        x = np.asarray(x, dtype=np.float32)  # float so odd integer boxes keep fractional centers
    assert x.shape[-1] == 4, f"input shape last dimension expected 4 but input shape is {x.shape}"
    y = empty_like(x)
    if isinstance(x, torch.Tensor):
        lo, hi = x.chunk(2, -1)
        y[..., :2] = (lo + hi) / 2
        y[..., 2:] = hi - lo
        return y
    x1, y1, x2, y2 = x[..., 0], x[..., 1], x[..., 2], x[..., 3]
    y[..., 0] = (x1 + x2) / 2  # x center
    y[..., 1] = (y1 + y2) / 2  # y center
    y[..., 2] = x2 - x1  # width
    y[..., 3] = y2 - y1  # height
    return y


def xywh2xyxy(x):
    """Convert bounding box coordinates from (x, y, width, height) format to (x1, y1, x2, y2) format.

    (x, y) is the box center, (x1, y1) is the top-left corner, and (x2, y2) is the bottom-right corner.

    Args:
        x (np.ndarray | torch.Tensor | list | tuple): Input bounding box coordinates in (x, y, width, height) format.

    Returns:
        (np.ndarray | torch.Tensor): Bounding box coordinates in (x1, y1, x2, y2) format.
    """
    if isinstance(x, (list, tuple)):
        x = np.asarray(x, dtype=np.float32)  # float so odd integer boxes keep fractional centers
    assert x.shape[-1] == 4, f"input shape last dimension expected 4 but input shape is {x.shape}"
    if isinstance(x, torch.Tensor) and x.is_floating_point():
        xy, wh = x[..., :2], x[..., 2:]
        return torch.cat((torch.sub(xy, wh, alpha=0.5), torch.add(xy, wh, alpha=0.5)), -1)
    y = empty_like(x)
    for i in range(2):
        center, half = x[..., i], x[..., i + 2] / 2
        y[..., i], y[..., i + 2] = center - half, center + half
    return y


def xywhn2xyxy(x, w: int = 640, h: int = 640, padw: int = 0, padh: int = 0):
    """Convert normalized bounding box coordinates to pixel coordinates.

    Args:
        x (np.ndarray | torch.Tensor): Normalized bounding box coordinates in (x, y, w, h) format.
        w (int): Image width in pixels.
        h (int): Image height in pixels.
        padw (int): Horizontal padding in pixels added to x coordinates.
        padh (int): Vertical padding in pixels added to y coordinates.

    Returns:
        (np.ndarray | torch.Tensor): Bounding box coordinates in (x1, y1, x2, y2) format.
    """
    assert x.shape[-1] == 4, f"input shape last dimension expected 4 but input shape is {x.shape}"
    y = empty_like(x)  # faster than clone/copy
    xc, yc, xw, xh = x[..., 0], x[..., 1], x[..., 2], x[..., 3]
    half_w, half_h = xw / 2, xh / 2
    y[..., 0] = w * (xc - half_w) + padw  # top left x
    y[..., 1] = h * (yc - half_h) + padh  # top left y
    y[..., 2] = w * (xc + half_w) + padw  # bottom right x
    y[..., 3] = h * (yc + half_h) + padh  # bottom right y
    return y


def xyxy2xywhn(x, w: int = 640, h: int = 640, clip: bool = False, eps: float = 0.0):
    """Convert bounding box coordinates from (x1, y1, x2, y2) format to normalized (x, y, width, height) format.

    x, y, width and height are normalized to image dimensions.

    Args:
        x (np.ndarray | torch.Tensor): Input bounding box coordinates in (x1, y1, x2, y2) format.
        w (int): Image width in pixels.
        h (int): Image height in pixels.
        clip (bool): Whether to clip boxes to image boundaries (in place) before conversion.
        eps (float): Margin subtracted from image width and height when clipping.

    Returns:
        (np.ndarray | torch.Tensor): Normalized bounding box coordinates in (x, y, width, height) format.
    """
    if clip:
        x = clip_boxes(x, (h - eps, w - eps))
    assert x.shape[-1] == 4, f"input shape last dimension expected 4 but input shape is {x.shape}"
    y = empty_like(x)  # faster than clone/copy
    x1, y1, x2, y2 = x[..., 0], x[..., 1], x[..., 2], x[..., 3]
    y[..., 0] = ((x1 + x2) / 2) / w  # x center
    y[..., 1] = ((y1 + y2) / 2) / h  # y center
    y[..., 2] = (x2 - x1) / w  # width
    y[..., 3] = (y2 - y1) / h  # height
    return y


def xywh2ltwh(x):
    """Convert bounding box format from [x, y, w, h] to [x1, y1, w, h] where x1, y1 are top-left coordinates.

    Args:
        x (np.ndarray | torch.Tensor): Input bounding box coordinates in xywh format.

    Returns:
        (np.ndarray | torch.Tensor): Bounding box coordinates in ltwh format.
    """
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[..., 0] = x[..., 0] - x[..., 2] / 2  # top left x
    y[..., 1] = x[..., 1] - x[..., 3] / 2  # top left y
    return y


def xyxy2ltwh(x):
    """Convert bounding boxes from [x1, y1, x2, y2] to [x1, y1, w, h] format.

    Args:
        x (np.ndarray | torch.Tensor): Input bounding box coordinates in xyxy format.

    Returns:
        (np.ndarray | torch.Tensor): Bounding box coordinates in ltwh format.
    """
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[..., 2] = x[..., 2] - x[..., 0]  # width
    y[..., 3] = x[..., 3] - x[..., 1]  # height
    return y


def ltwh2xywh(x):
    """Convert bounding boxes from [x1, y1, w, h] to [x, y, w, h] where xy1=top-left, xy=center.

    Args:
        x (np.ndarray | torch.Tensor): Input bounding box coordinates.

    Returns:
        (np.ndarray | torch.Tensor): Bounding box coordinates in xywh format.
    """
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[..., 0] = x[..., 0] + x[..., 2] / 2  # center x
    y[..., 1] = x[..., 1] + x[..., 3] / 2  # center y
    return y


def xyxyxyxy2xywhr(x):
    """Convert batched Oriented Bounding Boxes (OBB) from [xy1, xy2, xy3, xy4] to [xywh, rotation] format.

    Args:
        x (np.ndarray | torch.Tensor): Input box corners with shape (N, 8) or (N, 4, 2) in [xy1, xy2, xy3, xy4] format.
            Polygons with more than four points are accepted in the same two layouts, (N, 2P) or (N, P, 2), and are
            reduced to their minimum-area rectangle. Any real dtype is accepted, e.g. float64 corners from `np.loadtxt`;
            corners are cast to float32 for `cv2.minAreaRect`.

    Returns:
        (np.ndarray | torch.Tensor): Converted data in [cx, cy, w, h, rotation] format with shape (N, 5), as float64 for
            NumPy input and with the input dtype and device for tensor input. The parameterization is canonical rather
            than the caller's: w is the longer side and rotation is in radians from [-pi/4, 3pi/4), so a box given with
            w < h comes back with w and h swapped and its angle shifted by pi/2 modulo pi.
    """
    is_torch = isinstance(x, torch.Tensor)
    points = np.asarray(x.cpu() if is_torch else x, dtype=np.float32)  # cv2.minAreaRect accepts float32, not float64
    rboxes = []
    for pts in points:
        # NOTE: Use cv2.minAreaRect to get accurate xywhr,
        # especially some objects are cut off by augmentations in dataloader.
        (cx, cy), (w, h), angle = cv2.minAreaRect(pts.reshape(-1, 2))
        # convert angle to radian and normalize to [-pi/4, 3pi/4)
        theta = angle / 180 * np.pi
        if w < h:
            w, h = h, w
            theta += np.pi / 2
        while theta >= 3 * np.pi / 4:
            theta -= np.pi
        while theta < -np.pi / 4:
            theta += np.pi
        rboxes.append([cx, cy, w, h, theta])
    rboxes = np.asarray(rboxes).reshape(-1, 5)  # reshape keeps the (0, 5) shape on an empty input
    return torch.tensor(rboxes, device=x.device, dtype=x.dtype) if is_torch else rboxes


def xywhr2xyxyxyxy(x):
    """Convert batched Oriented Bounding Boxes (OBB) from [xywh, rotation] to [xy1, xy2, xy3, xy4] format.

    Args:
        x (np.ndarray | torch.Tensor): Boxes in [cx, cy, w, h, rotation] format with shape (N, 5) or (B, N, 5). Rotation
            is in radians and is neither range-checked nor normalized; the box is not canonicalized, so converting the
            (N, 4, 2) corners back with xyxyxyxy2xywhr returns the canonical form of the same rectangle rather than
            these values.

    Returns:
        (np.ndarray | torch.Tensor): Converted corner points with shape (N, 4, 2) or (B, N, 4, 2).
    """
    cos, sin, cat, stack = (
        (torch.cos, torch.sin, torch.cat, torch.stack)
        if isinstance(x, torch.Tensor)
        else (np.cos, np.sin, np.concatenate, np.stack)
    )

    ctr = x[..., :2]
    w, h, angle = (x[..., i : i + 1] for i in range(2, 5))
    cos_value, sin_value = cos(angle), sin(angle)
    w = w / 2
    vec1 = cat([w * cos_value, w * sin_value], -1)
    vec2 = cat([-h / 2 * sin_value, h / 2 * cos_value], -1)
    right, left = ctr + vec1, ctr - vec1
    return stack([right + vec2, right - vec2, left - vec2, left + vec2], -2)


def ltwh2xyxy(x):
    """Convert bounding box from [x1, y1, w, h] to [x1, y1, x2, y2] where xy1=top-left, xy2=bottom-right.

    Args:
        x (np.ndarray | torch.Tensor): Input bounding box coordinates.

    Returns:
        (np.ndarray | torch.Tensor): Bounding box coordinates in xyxy format.
    """
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[..., 2] = x[..., 2] + x[..., 0]  # x2
    y[..., 3] = x[..., 3] + x[..., 1]  # y2
    return y


def mirror_classes(names, classes=None):
    """Return the class ids of a mirrored image, where a "left hand" is a "right hand".

    Args:
        names (dict | list | None): Class names. Classes swap if their names differ only in left and right.
        classes (int | list[int], optional): Ids of the classes in use, all by default.

    Returns:
        (list[int] | None): Mirrored id of every class id, or None if no classes swap.
    """
    names = [str(n).lower() for n in (names.values() if isinstance(names, dict) else names or ())]
    ids = {n: i for i, n in enumerate(names) if classes is None or np.isin(i, classes)}
    mirror = {n: n.replace("left", "\0").replace("right", "left").replace("\0", "right") for n in ids}
    swap = {ids[n]: ids[m] for n, m in mirror.items() if m != n and m in ids}
    return [swap.get(i, i) for i in range(len(names))] if swap else None


def segments2boxes(segments):
    """Convert segment coordinates to bounding box labels in xywh format.

    Args:
        segments (list[np.ndarray]): List of segments, each an (N, 2) array of [x, y] points.

    Returns:
        (np.ndarray): Bounding box coordinates in xywh format with shape (N, 4).
    """
    boxes = []
    for s in segments:
        x, y = s.T  # segment xy
        boxes.append([x.min(), y.min(), x.max(), y.max()])  # xyxy
    return xyxy2xywh(np.array(boxes).reshape(-1, 4))  # xywh


def resample_segments(segments, n: int = 1000):
    """Resample closed segments to n points each using linear interpolation.

    Args:
        segments (list): List of (N, 2) arrays where N is the number of points in each segment, modified in place.
        n (int): Number of points to resample each segment to.

    Returns:
        (list): Resampled segments, each an (n, 2) array (segments already of length n are left unchanged).
    """
    grids = {}  # sample points per closed segment length, shared by all segments of that length
    for i, s in enumerate(segments):
        if len(s) == n:
            continue
        s = np.concatenate((s, s[0:1, :]), axis=0)
        if len(s) not in grids:
            x = np.linspace(0, len(s) - 1, n - len(s) if len(s) < n else n)
            xp = np.arange(len(s))
            grids[len(s)] = (np.insert(x, np.searchsorted(x, xp), xp) if len(s) < n else x), xp
        x, xp = grids[len(s)]
        segments[i] = (
            np.concatenate([np.interp(x, xp, s[:, i]) for i in range(2)], dtype=np.float32).reshape(2, -1).T
        )  # segment xy
    return segments


def crop_mask(masks: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    """Crop masks to bounding box regions, zeroing pixels outside each box in place.

    Args:
        masks (torch.Tensor): Masks with shape (N, H, W).
        boxes (torch.Tensor): Bounding box coordinates with shape (N, 4) in xyxy pixel format.

    Returns:
        (torch.Tensor): Cropped masks with shape (N, H, W).
    """
    if boxes.device != masks.device:
        boxes = boxes.to(masks.device)
    _, h, w = masks.shape
    x1, y1, x2, y2 = torch.chunk(boxes[:, :, None], 4, 1)  # each shape (n,1,1)
    r = torch.arange(w, device=masks.device, dtype=torch.float32)[None, None, :] + 0.5  # column centers (1,1,w)
    c = torch.arange(h, device=masks.device, dtype=torch.float32)[None, :, None] + 0.5  # row centers (1,h,1)
    # Apply the column and row masks separately and in place: the box region is separable, so this avoids ever
    # materializing the full (n, h, w) boolean grid the combined product would build, and has no per-mask Python loop.
    cols, rows = (r >= x1) * (r < x2), (c >= y1) * (c < y2)  # columns and rows inside the box
    if masks.device.type == "cpu" and masks.dtype in {torch.uint8, torch.bool}:  # byte AND is ~10x faster than * on CPU
        masks.view(torch.uint8).bitwise_and_(-cols.byte()).bitwise_and_(-rows.byte())
    else:
        masks *= cols
        masks *= rows
    return masks


def letterbox_span(shape1: tuple[int, int], shape0: tuple[int, int]) -> tuple[int, int, int, int]:
    """Return the (top, left, height, width) that an image of `shape0` spans once letterboxed into `shape1`.

    Args:
        shape1 (tuple[int, int]): Letterboxed (height, width).
        shape0 (tuple[int, int]): Original image (height, width).

    Returns:
        (tuple[int, int, int, int]): Top and left padding, then the height and width of the image content.
    """
    gain = min(shape1[0] / shape0[0], shape1[1] / shape0[1])
    h, w = max(round(shape0[0] * gain), 1), max(round(shape0[1] * gain), 1)
    return round((shape1[0] - h) / 2 - 0.1), round((shape1[1] - w) / 2 - 0.1), h, w


def process_mask(protos, masks_in, bboxes, shape, upsample: bool = False):
    """Generate binary instance masks from mask prototypes and coefficients, cropped to their bounding boxes.

    Args:
        protos (torch.Tensor): Mask prototypes with shape (mask_dim, mask_h, mask_w).
        masks_in (torch.Tensor): Mask coefficients with shape (N, mask_dim) where N is number of masks after NMS.
        bboxes (torch.Tensor): Bounding boxes in xyxy format at input image scale with shape (N, 4).
        shape (tuple): Input image size as (height, width).
        upsample (bool): Whether to upsample masks to the input image size.

    Returns:
        (torch.Tensor): A binary uint8 mask tensor of shape [n, h, w], where n is the number of masks after NMS. When
            upsample=True h and w match the input image size; otherwise they are the prototype mask resolution.
    """
    c, mh, mw = protos.shape  # CHW
    if masks_in.shape[0] == 0:  # no detections: F.interpolate below rejects an empty (N=0) batch
        return torch.zeros((0, *(shape if upsample else (mh, mw))), dtype=torch.uint8, device=masks_in.device)
    masks = (masks_in @ protos.float().view(c, -1)).view(-1, mh, mw)  # NHW

    if upsample:
        # Upsample then crop at image resolution; cropping first smears the bilinear edge outside the bbox (#24272)
        masks = F.interpolate(masks[None], shape, mode="bilinear")[0]  # NHW
    else:
        width_ratio = mw / shape[1]
        height_ratio = mh / shape[0]
        ratios = torch.tensor([[width_ratio, height_ratio, width_ratio, height_ratio]], device=bboxes.device)
        bboxes = bboxes * ratios  # scale boxes to prototype resolution
    # Binarize before cropping so crop_mask runs on uint8 instead of float32, as in process_mask_native
    return crop_mask(masks.gt_(0.0).byte(), bboxes)


def process_mask_native(protos, masks_in, bboxes, shape):
    """Generate binary instance masks upsampled to the target image shape with native (letterbox-aware) scaling.

    Args:
        protos (torch.Tensor): Mask prototypes with shape (mask_dim, mask_h, mask_w).
        masks_in (torch.Tensor): Mask coefficients with shape (N, mask_dim) where N is number of masks after NMS.
        bboxes (torch.Tensor): Bounding boxes in xyxy format at the target image scale with shape (N, 4).
        shape (tuple): Target image size as (height, width), typically the original image size.

    Returns:
        (torch.Tensor): Binary uint8 mask tensor with shape (N, H, W), where (H, W) is shape.
    """
    c, mh, mw = protos.shape  # CHW
    h, w = shape
    if masks_in.shape[0] == 0:  # no detections: return a well-formed empty mask stack
        return torch.zeros((0, h, w), dtype=torch.uint8, device=masks_in.device)
    coeffs = masks_in @ protos.float().view(c, -1)  # (N, mh*mw) prototype-resolution mask logits
    # Upsampling all N masks at once allocates an N*H*W float intermediate (~9 GB on a large image with many
    # detections), which OOMs the worker. Upsample in chunks bounded by a pixel budget, thresholding each chunk to
    # uint8 immediately so the float intermediate stays small, then crop the assembled uint8 stack.
    top, left, ch, cw = letterbox_span((4 * mh, 4 * mw), shape)  # the frame inside the model input
    f = 4 // math.gcd(4, top | left | (4 * mh - ch) | (4 * mw - cw))  # smallest upsample (1, 2 or 4) cropping it whole
    n, masks = max(1, 16_000_000 // (h * w + f * f * mh * mw)), coeffs.new_empty((len(coeffs), h, w), dtype=torch.uint8)
    for i, c in zip(range(0, len(masks), n), coeffs.view(1, -1, mh, mw).split(n, 1)):  # fill one preallocated stack
        c = scale_masks(F.interpolate(c, scale_factor=f, mode="bilinear") if f > 1 else c, shape)[0]
        torch.gt(c, 0, out=masks[i : i + n])  # threshold straight into uint8, no bool or float copy
    return crop_mask(masks, bboxes)


def process_mask_local(protos, masks_in, bboxes, shape):
    """Decode each instance mask inside its own bounding box instead of over the full frame.

    A mask is zero outside its box, so interpolating the prototype logits at box pixels only yields the masks of
    `process_mask_native` in time and memory proportional to the summed box areas rather than N * H * W.

    Args:
        protos (torch.Tensor): Mask prototypes with shape (mask_dim, mask_h, mask_w), at 1/4 of the model input size.
        masks_in (torch.Tensor): Mask coefficients with shape (N, mask_dim) where N is number of masks after NMS.
        bboxes (torch.Tensor): Bounding boxes in xyxy format at the target scale with shape (N, 4).
        shape (tuple): Target frame as (height, width): the model input size, or an image it was letterboxed from.

    Returns:
        rois (torch.Tensor): Int64 (N, 6) rows of x1, y1, x2, y2 box pixels in `shape`, then the mask's batch and row in
            `masks`.
        masks (list[torch.Tensor]): Uint8 batches of shape (n, h, w), each row holding one box's mask in its top-left
            (y2 - y1, x2 - x1) corner.
        keep (torch.Tensor): Bool (N,) flags, False for masks with no pixels.
    """
    c, mh, mw = protos.shape  # CHW
    h, w = shape
    dev = bboxes.device
    top, left, ch, cw = letterbox_span((4 * mh, 4 * mw), shape)  # the frame inside the model input
    e = math.gcd(4, top | left | (4 * mh - ch) | (4 * mw - cw)) / 2  # half the pixel process_mask_native upsamples to
    # Prototype coordinate of every frame column and row, as bilinear interpolation with align_corners=False samples
    # it, clamped as process_mask_native samples it: inside the frame by e and on the prototypes (ix + 1 clamps the end)
    fx = ((torch.arange(w, device=dev) + 0.5) * (cw / w) + left).clamp_(max(left + e, 2), left + cw - e) / 4 - 0.5
    fy = ((torch.arange(h, device=dev) + 0.5) * (ch / h) + top).clamp_(max(top + e, 2), top + ch - e) / 4 - 0.5
    ix, iy = fx.long(), fy.long()
    fx, fy = fx - ix, fy - iy  # interpolation weights
    x1, y1, x2, y2 = clip_boxes((bboxes.float() - 0.5).ceil().long(), shape).unbind(1)  # column centers inside box
    bw, bh = (x2 - x1).clamp_(min=0), (y2 - y1).clamp_(min=0)
    area = bw * bh
    order = area.argsort()  # similar boxes share a padded batch
    sizes = torch.stack((bh, bw, area), 1)[order].tolist()
    floor = 1 << (22 if bboxes.is_cuda else 16)  # padding is free below this many pixels; GPU time is per batch
    protos, keep, masks, i = protos.float().view(c, -1), area > 0, [], 0
    batch, row = torch.empty_like(area), torch.empty_like(area)
    while i < len(sizes):
        j, (H, W, total) = i + 1, sizes[i]
        while j < len(sizes):  # grow while the batch's interpolation fits the budget and wastes under half its pixels
            H2, W2, n = max(H, sizes[j][0]), max(W, sizes[j][1]), j + 1 - i
            if n * W2 * max(H2, mh) > 1 << 22 or n * H2 * W2 > max(2 * (total + sizes[j][2]), floor):
                break
            H, W, total, j = H2, W2, total + sizes[j][2], j + 1
        k = order[i:j]
        n = torch.arange(len(k), device=dev)[:, None]
        cols = (x1[k, None] + torch.arange(max(W, 1), device=dev)).clamp_(max=w - 1)
        rows = (y1[k, None] + torch.arange(max(H, 1), device=dev)).clamp_(max=h - 1)
        m = (masks_in[k] @ protos).view(-1, mh, mw).transpose(1, 2)  # logits (n, mw, mh): interpolate columns first
        m = torch.lerp(m[n, ix[cols]], m[n, (ix[cols] + 1).clamp_(max=mw - 1)], fx[cols][..., None])
        m = m.transpose(1, 2).contiguous()  # (n, mh, W), then rows
        m = torch.lerp(m[n, iy[rows]], m[n, (iy[rows] + 1).clamp_(max=mh - 1)], fy[rows][..., None]) > 0
        m &= (torch.arange(m.shape[2], device=dev) < bw[k, None])[:, None]  # zero the padding beside each box
        m &= (torch.arange(m.shape[1], device=dev) < bh[k, None])[:, :, None]
        keep[k] = m.flatten(1).any(1)
        batch[k], row[k] = len(masks), n[:, 0]
        masks.append(m.byte())
        i = j
    return torch.stack((x1, y1, x1 + bw, y1 + bh, batch, row), 1), masks, keep


def scale_masks(
    masks: torch.Tensor,
    shape: tuple[int, int],
    ratio_pad: tuple[tuple[float, float], tuple[float, float]] | None = None,
    padding: bool = True,
    mode: str = "bilinear",
) -> torch.Tensor:
    """Rescale segment masks to target shape.

    Args:
        masks (torch.Tensor): Masks with shape (N, C, H, W).
        shape (tuple[int, int]): Target height and width as (height, width).
        ratio_pad (tuple, optional): Ratio and padding values as ((ratio_h, ratio_w), (pad_w, pad_h)), the letterbox
            gains and its top-left padding.
        padding (bool): Whether masks are based on YOLO-style augmented images with padding.
        mode (str): Interpolation mode, e.g. 'bilinear' for logits or 'nearest' for integer class maps.

    Returns:
        (torch.Tensor): Rescaled float masks with shape (N, C, height, width), or the input unchanged if it already
            matches shape.
    """
    im1_h, im1_w = masks.shape[2:]
    im0_h, im0_w = shape[:2]
    if im1_h == im0_h and im1_w == im0_w:
        return masks
    if masks.shape[1] == 0:  # empty mask stack: F.interpolate rejects a 0-length channel dim
        return masks.new_zeros((*masks.shape[:2], im0_h, im0_w), dtype=torch.float32)

    if ratio_pad is None:  # calculate from im0_shape
        top, left, ch, cw = letterbox_span((im1_h, im1_w), (im0_h, im0_w))
    else:
        (gain_h, gain_w), (pad_w, pad_h) = ratio_pad
        top, left = round(pad_h - 0.1), round(pad_w - 0.1)
        ch, cw = max(round(im0_h * gain_h), 1), max(round(im0_w * gain_w), 1)
    if not padding:
        top = left = 0
    bottom, right = top + ch, left + cw  # content end
    if ratio_pad and not padding and abs(im0_h * gain_h - bottom) + abs(im0_w * gain_w - right) > 1e-3:  # mid-pixel
        sh, sw = im0_h * gain_h / im1_h, im0_w * gain_w / im1_w  # sample the exact content span instead of cropping
        masks = masks.float()
        theta = masks.new_tensor([[[sw, 0, sw - 1], [0, sh, sh - 1]]])
        grid = F.affine_grid(theta, (1, 1, im0_h, im0_w), align_corners=False).expand(len(masks), -1, -1, -1)
        return F.grid_sample(masks, grid, mode=mode, padding_mode="border", align_corners=False)
    masks = masks[..., top:bottom, left:right]
    if masks.shape[-2:] == (im0_h, im0_w):
        return masks.to(torch.float32, copy=True)
    masks = masks.float()
    if mode == "bilinear" and masks.is_cuda and not torch.is_grad_enabled():
        # CUDA bilinear forward is deterministic. F.interpolate decomposes it to provide a deterministic backward.
        return torch.ops.aten.upsample_bilinear2d(masks, (im0_h, im0_w), False)
    return F.interpolate(masks, (im0_h, im0_w), mode=mode)


def scale_coords(img1_shape, coords, img0_shape, ratio_pad=None, normalize: bool = False, padding: bool = True):
    """Rescale segment coordinates from img1_shape to img0_shape.

    Args:
        img1_shape (tuple): Source image shape as HWC or HW (supports both).
        coords (torch.Tensor): Coordinates to scale with shape (..., C), C >= 2, with x and y in the first two channels
            of the last dimension, e.g. (N, 2) segments or (N, K, 3) keypoints. Modified in place.
        img0_shape (tuple): Target image shape as HWC or HW (supports both).
        ratio_pad (tuple, optional): Ratio and padding values as ((ratio_h, ratio_w), (pad_w, pad_h)).
        normalize (bool): Whether to normalize coordinates to range [0, 1].
        padding (bool): Whether coordinates are based on YOLO-style augmented images with padding.

    Returns:
        (torch.Tensor): Scaled coordinates, clipped to img0_shape.
    """
    img0_h, img0_w = img0_shape[:2]  # supports both HWC or HW shapes
    if ratio_pad is None:  # calculate from img0_shape
        pad_y, pad_x, new_h, new_w = letterbox_span(img1_shape, img0_shape)
        gain_y, gain_x = new_h / img0_h, new_w / img0_w
        pad = pad_x, pad_y
    else:
        gain_y, gain_x = ratio_pad[0]
        pad = ratio_pad[1]

    x, y = coords[..., 0], coords[..., 1]
    if padding:
        x -= pad[0]
        y -= pad[1]
    x /= gain_x
    y /= gain_y
    clip_coords(coords, img0_shape)
    if normalize:
        x /= img0_w
        y /= img0_h
    return coords


def regularize_rboxes(rboxes):
    """Regularize rotated bounding boxes to range [0, pi/2).

    Args:
        rboxes (torch.Tensor): Input rotated boxes with shape (..., 5) in xywhr format.

    Returns:
        (torch.Tensor): Regularized rotated boxes with the same shape, with w and h swapped where needed.
    """
    x, y, w, h, t = rboxes.unbind(dim=-1)
    # Swap edge if t >= pi/2 while not being symmetrically opposite
    swap = t % math.pi >= math.pi / 2
    w_ = torch.where(swap, h, w)
    h_ = torch.where(swap, w, h)
    t = t % (math.pi / 2)
    return torch.stack([x, y, w_, h_, t], dim=-1)  # regularized boxes


def masks2segments(masks: np.ndarray | torch.Tensor, strategy: str = "all") -> list[np.ndarray]:
    """Convert masks to segments using contour detection.

    Args:
        masks (np.ndarray | torch.Tensor | list[np.ndarray]): Binary masks with shape (N, H, W), or N masks of any size.
        strategy (str): Segmentation strategy, either 'all' to merge all contours or 'largest' to keep the contour with
            the most points.

    Returns:
        (list[np.ndarray]): List of (K, 2) float32 segment point arrays, one per mask ((0, 2) if no contour).
    """
    from ultralytics.data.converter import merge_multi_segment

    masks = masks.byte().cpu().numpy() if isinstance(masks, torch.Tensor) else masks
    segments = []
    for x in masks:
        x = np.ascontiguousarray(x, dtype=np.uint8)
        c = cv2.findContours(x, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0] if x.size else ()
        if c:
            if strategy == "all":  # merge and concatenate all segments
                c = (
                    np.concatenate(merge_multi_segment([x.reshape(-1, 2) for x in c]))
                    if len(c) > 1
                    else c[0].reshape(-1, 2)
                )
            elif strategy == "largest":  # select largest segment
                c = np.array(c[np.array([len(x) for x in c]).argmax()]).reshape(-1, 2)
        else:
            c = np.zeros((0, 2))  # no segments found
        segments.append(c.astype("float32"))
    return segments


def convert_torch2numpy_batch(batch: torch.Tensor) -> np.ndarray:
    """Convert a batch of FP32 torch tensors to NumPy uint8 arrays, changing from BCHW to BHWC layout.

    Args:
        batch (torch.Tensor): Input tensor batch with shape (Batch, Channels, Height, Width) and dtype torch.float32.

    Returns:
        (np.ndarray): Output NumPy array batch with shape (Batch, Height, Width, Channels) and dtype uint8.
    """
    return (batch.permute(0, 2, 3, 1) * 255).clamp_(0, 255).byte().contiguous().cpu().numpy()  # copy only uint8


def image_id(stem: str) -> int | str:
    """Convert decimal filename stems to integer image IDs and preserve all other stems in prediction JSON."""
    return int(stem) if stem.isdecimal() else stem


def clean_str(s):
    """Clean a string by replacing special characters with '_' character.

    Args:
        s (str): A string needing special characters replaced.

    Returns:
        (str): A string with special characters replaced by an underscore _.
    """
    return re.sub(pattern="[|@#!¡·$€%&()=?¿^*;:,¨`><+]", repl="_", string=s)


def empty_like(x):
    """Return an empty torch.Tensor or np.ndarray with the same shape and dtype as the input."""
    return torch.empty_like(x, dtype=x.dtype) if isinstance(x, torch.Tensor) else np.empty_like(x, dtype=x.dtype)


_assignment_solver = None  # resolved once on first call: SciPy's C++ solver if already installed, else NumPy


def linear_sum_assignment(cost_matrix):
    """Solve the rectangular linear sum assignment problem (minimum-cost one-to-one matching).

    Uses `scipy.optimize.linear_sum_assignment` when SciPy is already installed (SciPy is optional and never
    auto-installed), otherwise falls back to `_linear_sum_assignment_numpy`, an equivalent pure-NumPy Jonker-Volgenant +
    shortest augmenting paths solver. For a rectangular matrix only `min(N, M)` entries are matched.

    Supports `+inf` as a forbidden assignment, raising `ValueError("cost matrix is infeasible")` when no finite
    assignment exists and `ValueError("matrix contains invalid numeric entries")` for `NaN` or `-inf`. Under exact ties
    the two backends may select different equal-cost assignments with identical total cost.

    Args:
        cost_matrix (np.ndarray | torch.Tensor): Cost matrix with shape (N, M); `+inf` forbids assignments.

    Returns:
        row_ind (np.ndarray): Row indices of the optimal assignment, sorted ascending, with length min(N, M).
        col_ind (np.ndarray): Column indices matched to each row in row_ind.

    Examples:
        >>> cost = np.array([[4, 1, 3], [2, 0, 5], [3, 2, 2]], dtype=float)
        >>> row_ind, col_ind = linear_sum_assignment(cost)
        >>> float(cost[row_ind, col_ind].sum())
        5.0
    """
    global _assignment_solver
    if _assignment_solver is None:  # resolve once on first call, never auto-installing SciPy
        try:
            from scipy.optimize import linear_sum_assignment as solver  # faster compiled C++ solver when installed

            _assignment_solver = solver
        except ImportError:
            _assignment_solver = _linear_sum_assignment_numpy
    return _assignment_solver(cost_matrix)


def _linear_sum_assignment_numpy(cost_matrix):
    """Solve the rectangular linear sum assignment problem in pure NumPy (Jonker-Volgenant SciPy-free solver).

    Args:
        cost_matrix (np.ndarray | torch.Tensor): Cost matrix with shape (N, M); `+inf` forbids assignments.

    Returns:
        row_ind (np.ndarray): Row indices of the optimal assignment, sorted ascending, with length min(N, M).
        col_ind (np.ndarray): Column indices matched to each row in row_ind.
    """
    a = np.asarray(cost_matrix)
    if a.ndim != 2:
        raise ValueError(f"expected a 2D array, got {a.ndim}D")
    n, m = a.shape
    if n == 0 or m == 0:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)
    transposed = n > m
    a = np.ascontiguousarray(a.T if transposed else a, dtype=np.float64)
    if transposed:
        n, m = m, n  # ensure rows <= columns

    # Phase 1: Greedy row match with zero-copy fast exit when every row claims a distinct column
    best_j = a.argmin(axis=1)
    ar = np.arange(1, n + 1, dtype=np.intp)
    row_min = a[ar - 1, best_j]
    if not np.isfinite(row_min).all():
        raise ValueError(
            "cost matrix is infeasible" if np.all(row_min > -np.inf) else "matrix contains invalid numeric entries"
        )
    p = np.zeros(m, dtype=np.intp)  # column -> matched row (1-indexed; 0 is free)
    p[best_j] = ar
    if np.count_nonzero(p) == n:
        if transposed:
            order = np.argsort(best_j, kind="stable")
            return best_j[order], (ar - 1)[order]
        return ar - 1, best_j

    # Reduce square matrices (row + column mins) to tighten duals before augmenting
    if n == m:
        a = a - row_min[:, None]
        col_min = a.min(axis=0)
        if np.any(col_min == np.inf):
            raise ValueError("cost matrix is infeasible")
        if col_min.any():
            a -= col_min
            best_j = a.argmin(axis=1)
            p.fill(0)
            p[best_j] = ar

    v = np.zeros(m, dtype=np.float64)  # column dual potentials
    unmatched = np.flatnonzero(p[best_j] != ar)

    # Vectorized reduction transfer: tighten duals on columns claimed by a single row
    if unmatched.size:
        ucols = np.flatnonzero(np.bincount(best_j, minlength=m) == 1)
        if ucols.size:
            urows = p[ucols] - 1
            sub = a[urows]
            ri = np.arange(len(urows))
            diag = sub[ri, ucols]
            sub[ri, ucols] = np.inf
            mu = sub.min(axis=1) - diag
            fin = np.isfinite(mu) & (mu > 0)
            if fin.any():
                v[ucols[fin]] -= mu[fin]

    # Phase 2: 1-pass capped Jonker-Volgenant augmenting row reduction
    rem = []
    for i in unmatched:
        r, steps = int(i), 0
        while True:
            rc = a[r] - v
            j1 = int(rc.argmin())
            u1 = rc[j1]
            if u1 == np.inf:
                raise ValueError("cost matrix is infeasible")
            if not p[j1]:
                p[j1] = r + 1
                break
            rc[j1] = np.inf
            j2 = int(rc.argmin())
            u2 = rc[j2]
            if u1 < u2:
                if steps >= 12 or not math.isfinite(nv := v[j1] - (u2 - u1)):
                    rem.append(r)
                    break
                v[j1] = nv
                p[j1], r, steps = r + 1, int(p[j1]) - 1, steps + 1
            elif not p[j2]:
                p[j2] = r + 1
                break
            elif (fh := ((p == 0) & (rc == u1)).nonzero()[0]).size:
                p[int(fh[0])] = r + 1
                break
            else:
                rem.append(r)
                break

    # Phase 3: Shortest augmenting paths (Dijkstra) for any remaining rows
    for i in rem:
        free = (p == 0).nonzero()[0]
        minv, cols, dist = a[i] - v, [], []
        for _ in range(n + 1):
            j0 = int(minv.argmin())
            delta = minv[j0]
            if not math.isfinite(delta):
                raise ValueError("cost matrix is infeasible")
            if not p[j0]:
                break
            if (not cols or delta == dist[-1]) and (fh := free[minv[free] == delta]).size:
                j0 = int(fh[0])
                break
            if not cols:
                vm, costs = v.copy(), [minv.copy()]  # vm: column potentials, -inf on visited columns
            cols.append(j0)
            dist.append(delta)
            vm[j0], minv[j0] = -np.inf, np.inf
            row = a[p[j0] - 1]
            cur = row - vm
            cur -= row[j0] - v[j0] - delta
            costs.append(cur)
            np.minimum(minv, cur, out=minv)
        if cols:
            v[cols] += np.subtract(dist, delta)
            while k := next(k for k, c in enumerate(costs) if c[j0] == delta):  # augment along the path
                p[j0], j0, delta = p[cols[k - 1]], cols[k - 1], dist[k - 1]
        p[j0] = i + 1

    cols = np.nonzero(p)[0]
    rows = p[cols] - 1
    if transposed:
        return cols, rows
    col_ind = np.empty(n, dtype=np.intp)
    col_ind[rows] = cols
    return ar - 1, col_ind
