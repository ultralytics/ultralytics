# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from collections import abc
from itertools import repeat
from numbers import Number

import cv2
import numpy as np

from .ops import (
    clip_boxes,
    ltwh2xywh,
    ltwh2xyxy,
    resample_segments,
    segment2box,
    xywh2ltwh,
    xywh2xyxy,
    xyxy2ltwh,
    xyxy2xywh,
)


def _ntuple(n):
    """Create a function that converts input to n-tuple by repeating singleton values."""

    def parse(x):
        """Parse input to return n-tuple by repeating singleton values n times."""
        return x if isinstance(x, abc.Iterable) else tuple(repeat(x, n))

    return parse


to_2tuple = _ntuple(2)
to_4tuple = _ntuple(4)

# `xyxy` means left top and right bottom
# `xywh` means center x, center y and width, height(YOLO format)
# `ltwh` means left top and width, height(COCO format)
_formats = ["xyxy", "xywh", "ltwh"]

__all__ = ("Bboxes", "Instances")  # tuple or list


class Bboxes:
    """A class for handling bounding boxes in multiple formats.

    The class supports various bounding box formats like 'xyxy', 'xywh', and 'ltwh' and provides methods for format
    conversion, scaling, and area calculation. Bounding box data should be provided as numpy arrays.

    Attributes:
        bboxes (np.ndarray): The bounding boxes stored in a 2D numpy array with shape (N, 4).
        format (str): The format of the bounding boxes ('xyxy', 'xywh', or 'ltwh').

    Methods:
        convert: Convert bounding box format from one type to another.
        areas: Calculate the area of bounding boxes.
        mul: Multiply bounding box coordinates by scale factor(s).
        add: Add offset to bounding box coordinates.
        concatenate: Concatenate multiple Bboxes objects.

    Examples:
        Create bounding boxes in YOLO format
        >>> bboxes = Bboxes(np.array([[100, 50, 150, 100]]), format="xywh")
        >>> bboxes.convert("xyxy")
        >>> print(bboxes.areas())
        [15000]

    Notes:
        This class does not handle normalization or denormalization of bounding boxes.
    """

    def __init__(self, bboxes: np.ndarray, format: str = "xyxy") -> None:
        """Initialize the Bboxes class with bounding box data in a specified format.

        Args:
            bboxes (np.ndarray): Array of bounding boxes with shape (N, 4) or (4,).
            format (str): Format of the bounding boxes, one of 'xyxy', 'xywh', or 'ltwh'.
        """
        assert format in _formats, f"Invalid bounding box format: {format}, format must be one of {_formats}"
        bboxes = bboxes[None, :] if bboxes.ndim == 1 else bboxes
        assert bboxes.ndim == 2
        assert bboxes.shape[1] == 4
        self.bboxes = bboxes
        self.format = format

    def convert(self, format: str) -> None:
        """Convert bounding box format from one type to another.

        Args:
            format (str): Target format for conversion, one of 'xyxy', 'xywh', or 'ltwh'.
        """
        assert format in _formats, f"Invalid bounding box format: {format}, format must be one of {_formats}"
        if self.format == format:
            return
        elif self.format == "xyxy":
            func = xyxy2xywh if format == "xywh" else xyxy2ltwh
        elif self.format == "xywh":
            func = xywh2xyxy if format == "xyxy" else xywh2ltwh
        else:
            func = ltwh2xyxy if format == "xyxy" else ltwh2xywh
        self.bboxes = func(self.bboxes)
        self.format = format

    def areas(self) -> np.ndarray:
        """Calculate the area of bounding boxes."""
        return (
            (self.bboxes[:, 2] - self.bboxes[:, 0]) * (self.bboxes[:, 3] - self.bboxes[:, 1])  # format xyxy
            if self.format == "xyxy"
            else self.bboxes[:, 3] * self.bboxes[:, 2]  # format xywh or ltwh
        )

    def mul(self, scale: float | tuple | list) -> None:
        """Multiply bounding box coordinates by scale factor(s).

        Args:
            scale (int | float | tuple | list): Scale factor(s) for four coordinates. If a single number, the same scale
                is applied to all coordinates.
        """
        if isinstance(scale, Number):
            scale = to_4tuple(scale)
        assert isinstance(scale, (tuple, list))
        assert len(scale) == 4
        for i, value in enumerate(scale):
            col = self.bboxes[:, i]
            col *= value

    def add(self, offset: float | tuple | list) -> None:
        """Add offset to bounding box coordinates.

        Args:
            offset (int | float | tuple | list): Offset(s) for four coordinates. If a single number, the same offset is
                applied to all coordinates.
        """
        if isinstance(offset, Number):
            offset = to_4tuple(offset)
        assert isinstance(offset, (tuple, list))
        assert len(offset) == 4
        for i, value in enumerate(offset):
            col = self.bboxes[:, i]
            col += value

    def __len__(self) -> int:
        """Return the number of bounding boxes."""
        return len(self.bboxes)

    @classmethod
    def concatenate(cls, boxes_list: list[Bboxes], axis: int = 0) -> Bboxes:
        """Concatenate a list of Bboxes objects into a single Bboxes object.

        Args:
            boxes_list (list[Bboxes]): A list of Bboxes objects to concatenate.
            axis (int, optional): The axis along which to concatenate the bounding boxes.

        Returns:
            (Bboxes): A new Bboxes object containing the concatenated bounding boxes, or the input object itself if the
                list has a single element.

        Notes:
            The input should be a list or tuple of Bboxes objects sharing the same format, which the result keeps.
        """
        assert isinstance(boxes_list, (list, tuple))
        if not boxes_list:
            return cls(np.empty((0, 4)))
        assert all(isinstance(box, Bboxes) for box in boxes_list)

        if len(boxes_list) == 1:
            return boxes_list[0]
        return cls(np.concatenate([b.bboxes for b in boxes_list], axis=axis), format=boxes_list[0].format)

    def __getitem__(self, index: int | np.ndarray | slice) -> Bboxes:
        """Retrieve a specific bounding box or a set of bounding boxes using indexing.

        Args:
            index (int | slice | np.ndarray): The index, slice, or boolean array to select the desired bounding boxes.

        Returns:
            (Bboxes): A new Bboxes object containing the selected bounding boxes.

        Notes:
            When using boolean indexing, make sure to provide a boolean array with the same length as the number of
            bounding boxes.
        """
        b = self.bboxes[index]
        if b.ndim == 1:
            b = b.reshape(1, -1)
        assert b.ndim == 2, f"Indexing on Bboxes with {index} failed to return a matrix!"
        return Bboxes(b, format=self.format)


class Instances:
    """Container for bounding boxes, segments, keypoints, and 3D data of detected objects in an image.

    This class provides a unified interface for handling different types of object annotations including bounding boxes,
    segmentation masks, keypoints, and stereo 3D detection data. It supports various operations like scaling,
    normalization, clipping, and format conversion.

    Attributes:
        _bboxes (Bboxes): Internal object for handling bounding box operations.
        keypoints (np.ndarray | None): Keypoints with shape (N, K, 3) in format (x, y, visible), e.g. K=17 for COCO.
        normalized (bool): Flag indicating whether the coordinates are normalized.
        segments (np.ndarray): Segments array with shape (N, M, 2) after resampling.
        right_bboxes (np.ndarray): Right camera bounding boxes for stereo with shape (N, 4), same format as bboxes.
        dimensions_3d (np.ndarray): 3D object dimensions with shape (N, 3) as [length, width, height].
        location_3d (np.ndarray): 3D object location with shape (N, 3) as [x, y, z].
        rotation_y (np.ndarray): Object yaw rotation angles with shape (N,).

    Methods:
        convert_bbox: Convert bounding box format.
        scale: Scale coordinates by given factors.
        denormalize: Convert normalized coordinates to absolute coordinates.
        normalize: Convert absolute coordinates to normalized coordinates.
        add_padding: Add padding to coordinates.
        flipud: Flip coordinates vertically.
        fliplr: Flip coordinates horizontally.
        clip: Clip coordinates to stay within image boundaries.
        remove_zero_area_boxes: Remove boxes with zero area.
        update: Update instance variables.
        concatenate: Concatenate multiple Instances objects.

    Examples:
        Create instances with bounding boxes and segments
        >>> instances = Instances(
        ...     bboxes=np.array([[10, 10, 30, 30], [20, 20, 40, 40]]),
        ...     segments=np.array([[[5, 5], [10, 10]], [[15, 15], [20, 20]]], dtype=np.float32),
        ...     keypoints=np.array([[[5, 5, 1], [10, 10, 1]], [[15, 15, 1], [20, 20, 1]]], dtype=np.float32),
        ...     bbox_format="xyxy",
        ...     normalized=False,
        ... )

        Create instances with stereo 3D data
        >>> instances = Instances(
        ...     bboxes=np.array([[0.5, 0.5, 0.1, 0.2]]),
        ...     right_bboxes=np.array([[0.45, 0.5, 0.1, 0.2]]),
        ...     dimensions_3d=np.array([[4.5, 1.8, 1.5]]),
        ...     location_3d=np.array([[5.0, 1.0, 20.0]]),
        ...     rotation_y=np.array([0.5]),
        ... )
    """

    def __init__(
        self,
        bboxes: np.ndarray,
        segments: np.ndarray | None = None,
        keypoints: np.ndarray | None = None,
        bbox_format: str = "xywh",
        normalized: bool = True,
        # Optional stereo 3D attributes
        right_bboxes: np.ndarray = None,
        dimensions_3d: np.ndarray = None,
        location_3d: np.ndarray = None,
        rotation_y: np.ndarray = None,
    ) -> None:
        """Initialize the Instances object with bounding boxes, segments, keypoints, and optional 3D data.

        Args:
            bboxes (np.ndarray): Bounding boxes with shape (N, 4).
            segments (np.ndarray, optional): Segment polygons with shape (N, M, 2), where M is the number of points.
            keypoints (np.ndarray, optional): Keypoints with shape (N, K, 3) in format (x, y, visible).
            bbox_format (str): Format of bboxes, one of 'xyxy', 'xywh', or 'ltwh'.
            normalized (bool): Whether the coordinates are normalized.
            right_bboxes (np.ndarray, optional): Right camera bboxes with shape (N, 4) for stereo detection.
            dimensions_3d (np.ndarray, optional): 3D dimensions with shape (N, 3) as [length, width, height].
            location_3d (np.ndarray, optional): 3D location with shape (N, 3) as [x, y, z].
            rotation_y (np.ndarray, optional): Yaw rotation angles with shape (N,).
        """
        self._bboxes = Bboxes(bboxes=bboxes, format=bbox_format)
        self.keypoints = keypoints
        self.normalized = normalized
        self.segments = segments if segments is not None else np.zeros((0, 0, 2), dtype=np.float32)
        # Stereo 3D attributes
        self.right_bboxes = right_bboxes
        self.dimensions_3d = dimensions_3d
        self.location_3d = location_3d
        self.rotation_y = rotation_y

    def convert_bbox(self, format: str) -> None:
        """Convert bounding box format.

        Args:
            format (str): Target format for conversion, one of 'xyxy', 'xywh', or 'ltwh'.
        """
        old_format = self._bboxes.format
        self._bboxes.convert(format=format)

        # Also convert right_bboxes if present (stereo 3D detection)
        if self.right_bboxes is not None and len(self.right_bboxes) > 0 and old_format != format:
            if old_format == "xyxy":
                func = xyxy2xywh if format == "xywh" else xyxy2ltwh
            elif old_format == "xywh":
                func = xywh2xyxy if format == "xyxy" else xywh2ltwh
            else:  # ltwh
                func = ltwh2xyxy if format == "xyxy" else ltwh2xywh
            self.right_bboxes = func(self.right_bboxes)

    @property
    def bbox_areas(self) -> np.ndarray:
        """Return the areas of the bounding boxes."""
        return self._bboxes.areas()

    def scale(self, scale_w: float, scale_h: float, bbox_only: bool = False):
        """Scale coordinates by given factors.

        Args:
            scale_w (float): Scale factor for width.
            scale_h (float): Scale factor for height.
            bbox_only (bool, optional): Whether to scale only bounding boxes.
        """
        self._bboxes.mul(scale=(scale_w, scale_h, scale_w, scale_h))
        if bbox_only:
            return
        if self.segments is not None and len(self.segments):
            self.segments[..., 0] *= scale_w
            self.segments[..., 1] *= scale_h
        if self.keypoints is not None:
            self.keypoints[..., 0] *= scale_w
            self.keypoints[..., 1] *= scale_h
        # Handle right_bboxes for stereo 3D detection
        if self.right_bboxes is not None and len(self.right_bboxes) > 0:
            self.right_bboxes[:, 0] *= scale_w
            self.right_bboxes[:, 1] *= scale_h
            self.right_bboxes[:, 2] *= scale_w
            self.right_bboxes[:, 3] *= scale_h

    def denormalize(self, w: int, h: int) -> None:
        """Convert normalized coordinates to absolute coordinates.

        Args:
            w (int): Image width.
            h (int): Image height.
        """
        if not self.normalized:
            return
        self._bboxes.mul(scale=(w, h, w, h))
        if self.segments is not None and len(self.segments):
            self.segments[..., 0] *= w
            self.segments[..., 1] *= h
        if self.keypoints is not None:
            self.keypoints[..., 0] *= w
            self.keypoints[..., 1] *= h
        # Handle right_bboxes for stereo 3D detection
        if self.right_bboxes is not None and len(self.right_bboxes) > 0:
            self.right_bboxes[:, 0] *= w
            self.right_bboxes[:, 1] *= h
            self.right_bboxes[:, 2] *= w
            self.right_bboxes[:, 3] *= h
        self.normalized = False

    def normalize(self, w: int, h: int) -> None:
        """Convert absolute coordinates to normalized coordinates.

        Args:
            w (int): Image width.
            h (int): Image height.
        """
        if self.normalized:
            return
        self._bboxes.mul(scale=(1 / w, 1 / h, 1 / w, 1 / h))
        if self.segments is not None and len(self.segments):
            self.segments[..., 0] /= w
            self.segments[..., 1] /= h
        if self.keypoints is not None:
            self.keypoints[..., 0] /= w
            self.keypoints[..., 1] /= h
        # Handle right_bboxes for stereo 3D detection
        if self.right_bboxes is not None and len(self.right_bboxes) > 0:
            self.right_bboxes[:, 0] /= w
            self.right_bboxes[:, 1] /= h
            self.right_bboxes[:, 2] /= w
            self.right_bboxes[:, 3] /= h
        self.normalized = True

    def add_padding(self, padw: int, padh: int) -> None:
        """Add padding to coordinates.

        Args:
            padw (int): Horizontal padding added to x coordinates.
            padh (int): Vertical padding added to y coordinates.
        """
        assert not self.normalized, "you should add padding with absolute coordinates."
        self._bboxes.add(offset=(padw, padh, padw, padh))
        if self.segments is not None and len(self.segments):
            self.segments[..., 0] += padw
            self.segments[..., 1] += padh
        if self.keypoints is not None:
            self.keypoints[..., 0] += padw
            self.keypoints[..., 1] += padh
        # Handle right_bboxes for stereo 3D detection
        # right_bboxes follow the same format as main bboxes (converted together)
        if self.right_bboxes is not None and len(self.right_bboxes) > 0:
            self.right_bboxes[:, 0] += padw
            self.right_bboxes[:, 1] += padh
            self.right_bboxes[:, 2] += padw
            self.right_bboxes[:, 3] += padh

    def __getitem__(self, index: int | np.ndarray | slice) -> Instances:
        """Retrieve a specific instance or a set of instances using indexing.

        Args:
            index (int | slice | np.ndarray): The index, slice, or boolean array to select the desired instances.

        Returns:
            (Instances): A new Instances object containing the selected boxes, segments, keypoints, and 3D data if
                present.
        """
        index = [index] if isinstance(index, (int, np.integer)) else index
        segments = self.segments[index] if self.segments is not None and len(self.segments) else self.segments
        keypoints = self.keypoints[index] if self.keypoints is not None else None
        bboxes = self.bboxes[index]
        bbox_format = self._bboxes.format
        # Handle 3D attributes
        right_bboxes = self.right_bboxes[index] if self.right_bboxes is not None else None
        dimensions_3d = self.dimensions_3d[index] if self.dimensions_3d is not None else None
        location_3d = self.location_3d[index] if self.location_3d is not None else None
        rotation_y = self.rotation_y[index] if self.rotation_y is not None else None
        return Instances(
            bboxes=bboxes,
            segments=segments,
            keypoints=keypoints,
            bbox_format=bbox_format,
            normalized=self.normalized,
            right_bboxes=right_bboxes,
            dimensions_3d=dimensions_3d,
            location_3d=location_3d,
            rotation_y=rotation_y,
        )

    def flipud(self, h: int) -> None:
        """Flip coordinates vertically.

        Args:
            h (int): Image height.
        """
        if self._bboxes.format == "xyxy":
            y1 = self.bboxes[:, 1].copy()
            y2 = self.bboxes[:, 3].copy()
            self.bboxes[:, 1] = h - y2
            self.bboxes[:, 3] = h - y1
        elif self._bboxes.format == "ltwh":
            self.bboxes[:, 1] = h - self.bboxes[:, 1] - self.bboxes[:, 3]
        else:
            self.bboxes[:, 1] = h - self.bboxes[:, 1]
        if self.segments is not None and len(self.segments):
            self.segments[..., 1] = h - self.segments[..., 1]
        if self.keypoints is not None:
            self.keypoints[..., 1] = h - self.keypoints[..., 1]
        # Handle right_bboxes for stereo 3D detection
        if self.right_bboxes is not None and len(self.right_bboxes) > 0:
            if self._bboxes.format == "xyxy":
                y1 = self.right_bboxes[:, 1].copy()
                y2 = self.right_bboxes[:, 3].copy()
                self.right_bboxes[:, 1] = h - y2
                self.right_bboxes[:, 3] = h - y1
            else:
                self.right_bboxes[:, 1] = h - self.right_bboxes[:, 1]

    def fliplr(self, w: int) -> None:
        """Flip coordinates horizontally.

        Args:
            w (int): Image width.
        """
        if self._bboxes.format == "xyxy":
            x1 = self.bboxes[:, 0].copy()
            x2 = self.bboxes[:, 2].copy()
            self.bboxes[:, 0] = w - x2
            self.bboxes[:, 2] = w - x1
        elif self._bboxes.format == "ltwh":
            self.bboxes[:, 0] = w - self.bboxes[:, 0] - self.bboxes[:, 2]
        else:
            self.bboxes[:, 0] = w - self.bboxes[:, 0]
        if self.segments is not None and len(self.segments):
            self.segments[..., 0] = w - self.segments[..., 0]
        if self.keypoints is not None:
            self.keypoints[..., 0] = w - self.keypoints[..., 0]
        # Handle right_bboxes for stereo 3D detection
        if self.right_bboxes is not None and len(self.right_bboxes) > 0:
            if self._bboxes.format == "xyxy":
                x1 = self.right_bboxes[:, 0].copy()
                x2 = self.right_bboxes[:, 2].copy()
                self.right_bboxes[:, 0] = w - x2
                self.right_bboxes[:, 2] = w - x1
            else:
                self.right_bboxes[:, 0] = w - self.right_bboxes[:, 0]
        # Mirror rotation_y (yaw angle) for stereo 3D detection
        if self.rotation_y is not None and len(self.rotation_y) > 0:
            self.rotation_y = np.arctan2(np.sin(-self.rotation_y), np.cos(-self.rotation_y))

    def clip(self, w: int, h: int, preserve_obb: bool = False) -> None:
        """Clip coordinates to stay within image boundaries.

        Keypoints outside the image get zero visibility before being clipped.

        Args:
            w (int): Image width.
            h (int): Image height.
            preserve_obb (bool): Preserve oriented-box direction while clipping segments: each segment extending outside
                the image is replaced by the rectangle, aligned with its original orientation, that bounds its visible
                part, and its box by the axis-aligned bounds of that visible part.
        """
        ori_format = self._bboxes.format
        self.convert_bbox(format="xyxy")
        if preserve_obb and len(self.segments):
            segment_mins, segment_maxs = self.segments.min(1), self.segments.max(1)
            inside = ((segment_mins >= 0) & (segment_maxs <= (w, h))).all(1)
            if not inside.all():
                canvas = np.array(((0, 0), (w, 0), (w, h), (0, h)), dtype=np.float32)
                bboxes, segments = self.bboxes.copy(), self.segments.copy()
                for i in np.flatnonzero(~inside):
                    segment = self.segments[i]
                    visible_area, visible = cv2.intersectConvexConvex(
                        cv2.convexHull(segment.astype(np.float32)), canvas
                    )
                    if visible is None or visible_area <= 0:
                        bboxes[i], segments[i] = 0, 0
                        continue
                    visible = visible.reshape(-1, 2)
                    bboxes[i] = np.array((*visible.min(0), *visible.max(0)), dtype=segment.dtype)

                    # Fit the visible polygon in the full box's coordinates so edge crops cannot change its angle.
                    (_, _), (box_w, box_h), angle = cv2.minAreaRect(segment.astype(np.float32))
                    if box_w < box_h:
                        angle += 90
                    angle = np.deg2rad(angle)
                    cos, sin = np.cos(angle), np.sin(angle)
                    basis = np.array(((cos, -sin), (sin, cos)), dtype=np.float32)
                    aligned = visible @ basis
                    (u1, v1), (u2, v2) = aligned.min(0), aligned.max(0)
                    corners = np.array(((u2, v2), (u2, v1), (u1, v1), (u1, v2)), dtype=np.float32)
                    segments[i] = resample_segments([corners @ basis.T], n=len(segment))[0]
                self.update(bboxes, segments)
        else:
            clip_boxes(self.bboxes, (h, w))
            self.segments[..., 0] = self.segments[..., 0].clip(0, w)
            self.segments[..., 1] = self.segments[..., 1].clip(0, h)
        if ori_format != "xyxy":
            self.convert_bbox(format=ori_format)
        if self.keypoints is not None:
            # Set out of bounds visibility to zero
            self.keypoints[..., 2][
                (self.keypoints[..., 0] < 0)
                | (self.keypoints[..., 0] > w)
                | (self.keypoints[..., 1] < 0)
                | (self.keypoints[..., 1] > h)
            ] = 0.0
            self.keypoints[..., 0] = self.keypoints[..., 0].clip(0, w)
            self.keypoints[..., 1] = self.keypoints[..., 1].clip(0, h)
        # right_bboxes are not clipped so truncated objects keep full projected box (width can be > 1)

    def crop(self, window: tuple[int, int, int, int], preserve_obb: bool = False) -> np.ndarray:
        """Crop pixel-space instances and return the mask retaining at least 10% of each original box area."""
        x1, y1, x2, y2 = window
        w, h = x2 - x1, y2 - y1
        areas = self.bbox_areas.copy()
        self.convert_bbox("xyxy")
        self.add_padding(-x1, -y1)
        if len(self.segments) and not preserve_obb:
            outside = ((self.segments < 0) | (self.segments > (w, h))).any((1, 2))
            for i in np.flatnonzero(outside):
                self.bboxes[i] = box = segment2box(self.segments[i], w, h)
                self.segments[i] = self.segments[i].clip(box[:2], box[2:])
        self.clip(w, h, preserve_obb=preserve_obb)
        return (self.bbox_areas > 0) & (self.bbox_areas >= areas * 0.1)

    def remove_zero_area_boxes(self) -> np.ndarray:
        """Remove zero-area boxes, i.e. after clipping some boxes may have zero width or height.

        Returns:
            (np.ndarray): Boolean array indicating which boxes were kept.
        """
        good = self.bbox_areas > 0
        if not all(good):
            self._bboxes = self._bboxes[good]
            if self.segments is not None and len(self.segments):
                self.segments = self.segments[good]
            if self.keypoints is not None:
                self.keypoints = self.keypoints[good]
            # Handle 3D attributes
            if self.right_bboxes is not None:
                self.right_bboxes = self.right_bboxes[good]
            if self.dimensions_3d is not None:
                self.dimensions_3d = self.dimensions_3d[good]
            if self.location_3d is not None:
                self.location_3d = self.location_3d[good]
            if self.rotation_y is not None:
                self.rotation_y = self.rotation_y[good]
        return good

    def update(
        self,
        bboxes: np.ndarray,
        segments: np.ndarray | None = None,
        keypoints: np.ndarray | None = None,
        right_bboxes: np.ndarray | None = None,
        dimensions_3d: np.ndarray | None = None,
        location_3d: np.ndarray | None = None,
        rotation_y: np.ndarray | None = None,
    ):
        """Update instance variables.

        Args:
            bboxes (np.ndarray): New bounding boxes.
            segments (np.ndarray, optional): New segments.
            keypoints (np.ndarray, optional): New keypoints.
            right_bboxes (np.ndarray, optional): New right camera bounding boxes for stereo.
            dimensions_3d (np.ndarray, optional): New 3D dimensions.
            location_3d (np.ndarray, optional): New 3D locations.
            rotation_y (np.ndarray, optional): New yaw rotation angles.
        """
        self._bboxes = Bboxes(bboxes, format=self._bboxes.format)
        if segments is not None:
            self.segments = segments
        if keypoints is not None:
            self.keypoints = keypoints
        if right_bboxes is not None:
            self.right_bboxes = right_bboxes
        if dimensions_3d is not None:
            self.dimensions_3d = dimensions_3d
        if location_3d is not None:
            self.location_3d = location_3d
        if rotation_y is not None:
            self.rotation_y = rotation_y

    def __len__(self) -> int:
        """Return the number of instances."""
        return len(self.bboxes)

    @classmethod
    def concatenate(cls, instances_list: list[Instances], axis: int = 0) -> Instances:
        """Concatenate a list of Instances objects into a single Instances object.

        Args:
            instances_list (list[Instances]): A list of Instances objects to concatenate.
            axis (int, optional): The axis along which the arrays will be concatenated.

        Returns:
            (Instances): A new Instances object containing the concatenated bounding boxes, segments, keypoints, and 3D
                data if present.

        Notes:
            The `Instances` objects in the list should have the same properties, such as the format of the bounding
            boxes, whether keypoints are present, and if the coordinates are normalized.
        """
        assert isinstance(instances_list, (list, tuple))
        if not instances_list:
            return cls(np.empty((0, 4)))
        assert all(isinstance(instance, Instances) for instance in instances_list)

        if len(instances_list) == 1:
            return instances_list[0]

        use_keypoint = instances_list[0].keypoints is not None
        use_segments = instances_list[0].segments is not None
        bbox_format = instances_list[0]._bboxes.format
        normalized = instances_list[0].normalized

        cat_boxes = np.concatenate([ins.bboxes for ins in instances_list], axis=axis)

        # Handle segments (can be None)
        if use_segments:
            seg_len = [b.segments.shape[1] if b.segments is not None and len(b.segments) else 0 for b in instances_list]
            if len(frozenset(seg_len)) > 1:  # resample segments if there's different length
                max_len = max(seg_len)
                cat_segments = np.concatenate(
                    [
                        resample_segments(list(b.segments), max_len)
                        if b.segments is not None and len(b.segments)
                        else np.zeros((0, max_len, 2), dtype=np.float32)  # re-generating empty segments
                        for b in instances_list
                    ],
                    axis=axis,
                )
            else:
                cat_segments = np.concatenate([b.segments for b in instances_list if b.segments is not None], axis=axis)
        else:
            cat_segments = None
        cat_keypoints = np.concatenate([b.keypoints for b in instances_list], axis=axis) if use_keypoint else None

        # Handle 3D attributes
        use_right_bboxes = instances_list[0].right_bboxes is not None
        use_dimensions_3d = instances_list[0].dimensions_3d is not None
        use_location_3d = instances_list[0].location_3d is not None
        use_rotation_y = instances_list[0].rotation_y is not None

        cat_right_bboxes = (
            np.concatenate([b.right_bboxes for b in instances_list], axis=axis) if use_right_bboxes else None
        )
        cat_dimensions_3d = (
            np.concatenate([b.dimensions_3d for b in instances_list], axis=axis) if use_dimensions_3d else None
        )
        cat_location_3d = (
            np.concatenate([b.location_3d for b in instances_list], axis=axis) if use_location_3d else None
        )
        cat_rotation_y = np.concatenate([b.rotation_y for b in instances_list], axis=axis) if use_rotation_y else None

        return cls(
            cat_boxes,
            cat_segments,
            cat_keypoints,
            bbox_format,
            normalized,
            right_bboxes=cat_right_bboxes,
            dimensions_3d=cat_dimensions_3d,
            location_3d=cat_location_3d,
            rotation_y=cat_rotation_y,
        )

    @property
    def bboxes(self) -> np.ndarray:
        """Return bounding boxes."""
        return self._bboxes.bboxes

    def __repr__(self) -> str:
        """Return a string representation of the Instances object."""
        # Map private to public names and include direct attributes
        attr_map = {"_bboxes": "bboxes"}
        parts = []
        for key, value in self.__dict__.items():
            name = attr_map.get(key, key)
            if name == "bboxes":
                value = self.bboxes  # Use the property
            if value is not None:
                parts.append(f"{name}={value!r}")
        return "Instances({})".format("\n".join(parts))
