# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""
Ultralytics Results, Boxes, Masks, SemanticMask, DepthMap, Probs, Keypoints, and OBB classes for inference results.

Usage: See https://docs.ultralytics.com/modes/predict
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Callable
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ultralytics.utils import LOGGER, DataExportMixin, SimpleClass, ops
from ultralytics.utils.plotting import FONT, Annotator, colors, save_one_box


def _index(data, idx):
    """Keep torch masks boolean when indexing NumPy arrays, which read a one-element tensor as an integer."""
    return data[idx.cpu().numpy() if isinstance(data, np.ndarray) and isinstance(idx, torch.Tensor) else idx]


class BaseTensor(SimpleClass):
    """Base tensor class with additional methods for easy manipulation and device handling.

    This class provides a foundation for tensor-like objects with device management capabilities, supporting both
    PyTorch tensors and NumPy arrays. It includes methods for moving data between devices and converting between tensor
    types.

    Attributes:
        data (torch.Tensor | np.ndarray): Prediction data such as bounding boxes, masks, or keypoints.
        orig_shape (tuple[int, int]): Original shape of the image, typically in the format (height, width).

    Methods:
        cpu: Return a copy of the tensor stored in CPU memory.
        numpy: Return a copy of the tensor as a numpy array.
        cuda: Move the tensor to GPU memory, returning a new instance if necessary.
        to: Return a copy of the tensor with the specified device and dtype.

    Examples:
        >>> import torch
        >>> data = torch.tensor([[1, 2, 3], [4, 5, 6]])
        >>> orig_shape = (720, 1280)
        >>> base_tensor = BaseTensor(data, orig_shape)
        >>> cpu_tensor = base_tensor.cpu()
        >>> numpy_array = base_tensor.numpy()
        >>> gpu_tensor = base_tensor.cuda()
    """

    def __init__(self, data: torch.Tensor | np.ndarray, orig_shape: tuple[int, int]) -> None:
        """Initialize BaseTensor with prediction data and the original shape of the image.

        Args:
            data (torch.Tensor | np.ndarray): Prediction data such as bounding boxes, masks, or keypoints.
            orig_shape (tuple[int, int]): Original shape of the image in (height, width) format.
        """
        assert isinstance(data, (torch.Tensor, np.ndarray)), "data must be torch.Tensor or np.ndarray"
        self.data = data
        self.orig_shape = orig_shape

    @property
    def shape(self) -> tuple[int, ...]:
        """Return the shape of the underlying data tensor.

        Returns:
            (tuple[int, ...]): The shape of the data tensor.

        Examples:
            >>> data = torch.rand(100, 4)
            >>> base_tensor = BaseTensor(data, orig_shape=(720, 1280))
            >>> print(base_tensor.shape)
            torch.Size([100, 4])
        """
        return self.data.shape

    def _convert(self, fn):
        """Return a copy of this object with `fn` applied to its data."""
        return self.__class__(fn(self.data), self.orig_shape)

    def cpu(self):
        """Return a copy of the tensor stored in CPU memory.

        Returns:
            (BaseTensor): A new BaseTensor object with the data tensor moved to CPU memory.

        Examples:
            >>> data = torch.tensor([[1, 2, 3], [4, 5, 6]]).cuda()
            >>> base_tensor = BaseTensor(data, orig_shape=(720, 1280))
            >>> cpu_tensor = base_tensor.cpu()
            >>> isinstance(cpu_tensor, BaseTensor)
            True
            >>> cpu_tensor.data.device
            device(type='cpu')
        """
        return self._convert(lambda x: x if isinstance(x, np.ndarray) else x.cpu())

    def numpy(self):
        """Return a copy of this object with its data converted to a NumPy array.

        Returns:
            (BaseTensor): A new instance with `data` as a NumPy array.

        Examples:
            >>> data = torch.tensor([[1, 2, 3], [4, 5, 6]])
            >>> orig_shape = (720, 1280)
            >>> base_tensor = BaseTensor(data, orig_shape)
            >>> numpy_tensor = base_tensor.numpy()
            >>> print(type(numpy_tensor.data))
            <class 'numpy.ndarray'>
        """
        return self._convert(lambda x: x if isinstance(x, np.ndarray) else x.cpu().numpy())

    def cuda(self):
        """Move the tensor to GPU memory.

        Returns:
            (BaseTensor): A new BaseTensor instance with the data moved to GPU memory.

        Examples:
            >>> import torch
            >>> from ultralytics.engine.results import BaseTensor
            >>> data = torch.tensor([[1, 2, 3], [4, 5, 6]])
            >>> base_tensor = BaseTensor(data, orig_shape=(720, 1280))
            >>> gpu_tensor = base_tensor.cuda()
            >>> print(gpu_tensor.data.device)
            cuda:0
        """
        return self._convert(lambda x: torch.as_tensor(x).cuda())

    def to(self, *args, **kwargs):
        """Return a copy of the tensor with the specified device and dtype.

        Args:
            *args (Any): Variable length argument list to be passed to torch.Tensor.to().
            **kwargs (Any): Arbitrary keyword arguments to be passed to torch.Tensor.to().

        Returns:
            (BaseTensor): A new BaseTensor instance with the data moved to the specified device and/or dtype.

        Examples:
            >>> base_tensor = BaseTensor(torch.randn(3, 4), orig_shape=(480, 640))
            >>> cuda_tensor = base_tensor.to("cuda")
            >>> float16_tensor = base_tensor.to(dtype=torch.float16)
        """
        return self._convert(lambda x: torch.as_tensor(x).to(*args, **kwargs))

    def __len__(self) -> int:
        """Return the length of the underlying data tensor.

        Returns:
            (int): The number of elements in the first dimension of the data tensor.

        Examples:
            >>> data = torch.tensor([[1, 2, 3], [4, 5, 6]])
            >>> base_tensor = BaseTensor(data, orig_shape=(720, 1280))
            >>> len(base_tensor)
            2
        """
        return len(self.data)

    def __getitem__(self, idx):
        """Return a new BaseTensor instance containing the specified indexed elements of the data tensor.

        Args:
            idx (int | list[int] | torch.Tensor): Index or indices to select from the data tensor.

        Returns:
            (BaseTensor): A new BaseTensor instance containing the indexed data.

        Examples:
            >>> data = torch.tensor([[1, 2, 3], [4, 5, 6]])
            >>> base_tensor = BaseTensor(data, orig_shape=(720, 1280))
            >>> result = base_tensor[0]  # Select the first row
            >>> print(result.data)
            tensor([1, 2, 3])
        """
        return self.__class__(_index(self.data, idx), self.orig_shape)


class _DenseResultTensor(BaseTensor):
    """A BaseTensor representing zero or one dense per-image result, immune to row-wise indexing."""

    def __len__(self) -> int:
        """Return 1 if the map holds data, 0 if a prior indexing emptied it."""
        return int(self.data.shape[0] > 0)

    def __getitem__(self, idx):
        """Return the intact map for any index selecting the one result, or an emptied map for an empty selection."""
        empty = np.size(_index(np.arange(len(self)), idx)) == 0  # bounds-check against the logical length
        return self.__class__(self.data[:0] if empty else self.data, self.orig_shape)


class SemanticMask(_DenseResultTensor):
    """Semantic segmentation class map for one image."""


class DepthMap(_DenseResultTensor):
    """Per-pixel depth map (meters) for one image, shape (H, W)."""


class Results(SimpleClass, DataExportMixin):
    """A class for storing and manipulating inference results.

    This class provides comprehensive functionality for handling inference results from various Ultralytics models,
    including detection, instance segmentation, semantic segmentation, depth estimation, classification, pose
    estimation, and oriented bounding box detection. It supports visualization, data export, and various coordinate
    transformations.

    Attributes:
        orig_img (np.ndarray): The original image as a numpy array.
        orig_shape (tuple[int, int]): Original image shape in (height, width) format.
        boxes (Boxes | None): Detected bounding boxes.
        masks (Masks | None): Segmentation masks.
        probs (Probs | None): Classification probabilities.
        keypoints (Keypoints | None): Detected keypoints.
        obb (OBB | None): Oriented bounding boxes.
        texts (list[dict] | None): Per-word OCR records with text, confidence, polygon, line, and detection index.
        blocks (list[dict] | None): Reading-order document blocks, parsed from the page on first access.
        semantic_mask (SemanticMask | None): Semantic segmentation class map.
        depth (DepthMap | None): Per-pixel depth map.
        speed (dict): Dictionary containing inference speed information.
        names (dict): Dictionary mapping class indices to class names.
        colors (list[tuple] | None): Model class colors as RGB tuples indexed by class id, overriding the palette.
        path (str): Path to the input image file.
        save_dir (str | None): Directory to save results.

    Methods:
        update: Update the Results object with new detection data.
        cpu: Return a copy of the Results object with all tensors moved to CPU memory.
        numpy: Convert all tensors in the Results object to numpy arrays.
        cuda: Move all tensors in the Results object to GPU memory.
        to: Move all tensors to the specified device and dtype.
        new: Create a new Results object with the same image, path, names, and speed attributes.
        plot: Plot detection results on an input BGR image.
        show: Display the image with annotated inference results.
        save: Save annotated inference results image to file.
        verbose: Return a log string for each task in the results.
        save_txt: Save detection results to a text file.
        save_crop: Save cropped detection images to specified directory.
        summary: Convert inference results to a summarized dictionary.
        to_df: Return detection results as a built-in table.
        to_json: Convert detection results to JSON format.
        to_csv: Convert detection results to a CSV format.
        to_markdown: Convert document blocks, or plain OCR lines, to Markdown.

    Examples:
        >>> results = model("path/to/image.jpg")
        >>> result = results[0]  # Get the first result
        >>> boxes = result.boxes  # Get the boxes for the first result
        >>> masks = result.masks  # Get the masks for the first result
        >>> for result in results:
        ...     result.plot()  # Plot detection results
    """

    def __init__(
        self,
        orig_img: np.ndarray,
        path: str,
        names: dict[int, str],
        boxes: torch.Tensor | None = None,
        masks: torch.Tensor | None = None,
        probs: torch.Tensor | None = None,
        keypoints: torch.Tensor | None = None,
        obb: torch.Tensor | None = None,
        boxes3d: list | None = None,
        speed: dict[str, float] | None = None,
        semantic_mask: torch.Tensor | None = None,
        depth: torch.Tensor | None = None,
        texts: list[dict[str, Any]] | None = None,
        blocks: Callable[[], list[dict[str, Any]]] | None = None,
    ) -> None:
        """Initialize the Results class for storing and manipulating inference results.

        Args:
            orig_img (np.ndarray): The original image as a numpy array.
            path (str): The path to the image file.
            names (dict): A dictionary of class names.
            boxes (torch.Tensor | None): A 2D tensor of bounding box coordinates for each detection.
            masks (torch.Tensor | None): A 3D tensor of detection masks, where each mask is a binary image.
            probs (torch.Tensor | None): A 1D tensor of probabilities of each class for classification task.
            keypoints (torch.Tensor | None): A 3D tensor of keypoints for each detection with shape (N, K, 2) or (N, K,
                3).
            obb (torch.Tensor | None): A 2D tensor of oriented bounding box coordinates for each detection.
            speed (dict | None): A dictionary containing preprocess, inference, and postprocess speeds (ms/image).
            semantic_mask (torch.Tensor | None): A 2D tensor of class IDs for semantic segmentation results.
            boxes3d (list | None): A list of Box3D objects for 3D detection results (stereo 3D detection), which will be
                wrapped in a Boxes3D object.
            depth (torch.Tensor | None): A 2D float tensor of per-pixel depth values (H, W).
            texts (list[dict[str, Any]] | None): Ordered OCR word records with text, confidence, line, and polygon.
            blocks (Callable | None): Function that parses the page into document blocks when they are first needed.

        Notes:
            For the default pose model, keypoint indices for human body pose estimation are:
            0: Nose, 1: Left Eye, 2: Right Eye, 3: Left Ear, 4: Right Ear
            5: Left Shoulder, 6: Right Shoulder, 7: Left Elbow, 8: Right Elbow
            9: Left Wrist, 10: Right Wrist, 11: Left Hip, 12: Right Hip
            13: Left Knee, 14: Right Knee, 15: Left Ankle, 16: Right Ankle
        """
        self.orig_img = orig_img
        self.orig_shape = orig_img.shape[:2]
        self.boxes = Boxes(boxes, self.orig_shape) if boxes is not None else None  # native size boxes
        self.masks = Masks(masks, self.orig_shape) if masks is not None else None  # native size or imgsz masks
        self.probs = Probs(probs) if probs is not None else None
        self.keypoints = Keypoints(keypoints, self.orig_shape) if keypoints is not None else None
        self.obb = OBB(obb, self.orig_shape) if obb is not None else None
        self.semantic_mask = SemanticMask(semantic_mask, self.orig_shape) if semantic_mask is not None else None
        self.depth = DepthMap(depth, self.orig_shape) if depth is not None else None
        self.texts = texts
        self._blocks = blocks
        self.speed = speed if speed is not None else {"preprocess": None, "inference": None, "postprocess": None}
        self.names = names
        self.colors = None
        self.path = path
        self.save_dir = None
        self._keys = "boxes", "masks", "probs", "keypoints", "obb", "semantic_mask", "boxes3d", "depth"
        # 3D boxes for stereo 3D detection
        self.boxes3d: Boxes3D | None = Boxes3D(boxes3d, self.orig_shape) if boxes3d is not None else None

    @property
    def boxes3d_numpy(self) -> np.ndarray:
        """Get boxes3d as numpy array [N, 9] (x, y, z, l, w, h, orientation, cls, conf).

        Returns:
            (np.ndarray): Array of shape (N, 9) containing 3D box data, or empty array if no boxes.
        """
        if self.boxes3d is None or len(self.boxes3d) == 0:
            return np.empty((0, 9), dtype=np.float32)

        data = []
        for box in self.boxes3d:
            x, y, z = box.center_3d
            length, w, h = box.dimensions
            data.append([x, y, z, length, w, h, box.orientation, float(box.class_id), box.confidence])
        return np.array(data, dtype=np.float32)

    @property
    def boxes3d_tensor(self) -> torch.Tensor:
        """Get boxes3d as tensor [N, 9] (x, y, z, l, w, h, orientation, cls, conf).

        Returns:
            (torch.Tensor): Tensor of shape (N, 9) containing 3D box data, or empty tensor if no boxes.
        """
        return torch.from_numpy(self.boxes3d_numpy)

    @classmethod
    def merge_tiles(
        cls, results: list, windows: list[tuple], orig_img: np.ndarray, iou: float, agnostic: bool, max_det: int
    ):
        """Restore one source image from tile results using the shared task-output merge."""
        predictions = []
        rotated = results[0].obb is not None
        for result in results:
            pred = {
                k: getattr(v, "local", None) or v.data for k in result._keys if (v := getattr(result, k)) is not None
            }
            if hasattr(result, "feats"):
                pred["feats"] = result.feats
            boxes = pred.pop("obb" if rotated else "boxes", None)
            if boxes is not None:
                n = 5 if rotated else 4
                pred.update(bboxes=boxes[:, :n], conf=boxes[:, n], cls=boxes[:, n + 1])
            predictions.append(pred)
        pred = ops.merge_tiles(predictions, windows, orig_img.shape[:2], iou, agnostic, max_det)
        if "bboxes" in pred:
            pred["obb" if rotated else "boxes"] = torch.cat(
                (pred.pop("bboxes"), pred.pop("conf")[:, None], pred.pop("cls")[:, None]), 1
            )
        feats = pred.pop("feats", None)
        result = cls(orig_img, path=results[0].path, names=results[0].names, **pred)
        if feats is not None:
            result.feats = feats
        if hasattr(results[0], "_loose"):
            alternatives, thresholds = zip(*(r._loose for r in results))
            result._loose = (
                cls.merge_tiles(alternatives, windows, orig_img, thresholds[0], agnostic, max_det),
                thresholds[0],
            )
        return result

    def __getitem__(self, idx):
        """Return a Results object for a specific index of inference results.

        Args:
            idx (int | slice): Index or slice to retrieve from the Results object.

        Returns:
            (Results): A new Results object containing the specified subset of inference results.

        Examples:
            >>> results = model("path/to/image.jpg")  # Perform inference
            >>> single_result = results[0]  # Get the first result
            >>> subset_results = results[1:4]  # Get a slice of results
        """
        return self._apply("__getitem__", idx)

    def __len__(self) -> int:
        """Return the number of results in the Results object.

        Returns:
            (int): The number of results, determined by the length of the first non-empty attribute in (boxes, masks,
                probs, keypoints, obb, semantic_mask, or depth). Empty Results objects return 0.

        Examples:
            >>> results = Results(orig_img, path, names, boxes=torch.rand(5, 6))
            >>> len(results)
            5
        """
        for k in self._keys:
            v = getattr(self, k)
            if v is not None:
                return len(v)
        return 0

    def update(
        self,
        boxes: torch.Tensor | None = None,
        masks: torch.Tensor | None = None,
        probs: torch.Tensor | None = None,
        obb: torch.Tensor | None = None,
        keypoints: torch.Tensor | None = None,
        semantic_mask: torch.Tensor | None = None,
        depth: torch.Tensor | None = None,
    ):
        """Update the Results object with new detection data.

        This method allows updating the boxes, masks, keypoints, probabilities, oriented bounding boxes (OBB), semantic
        masks, and depth maps of the Results object. It ensures that boxes are clipped to the original image shape.

        Args:
            boxes (torch.Tensor | None): A tensor of shape (N, 6) containing bounding box coordinates and confidence
                scores. The format is (x1, y1, x2, y2, conf, class).
            masks (torch.Tensor | None): A tensor of shape (N, H, W) containing segmentation masks.
            probs (torch.Tensor | None): A tensor of shape (num_classes,) containing class probabilities.
            obb (torch.Tensor | None): A tensor of shape (N, 7) or (N, 8) containing oriented bounding box coordinates.
            keypoints (torch.Tensor | None): A tensor of shape (N, K, 3) containing keypoints, where K=17 for persons.
            semantic_mask (torch.Tensor | None): A tensor of shape (H, W) containing class IDs for semantic
                segmentation.
            depth (torch.Tensor | None): A tensor of shape (H, W) containing per-pixel depth values.

        Examples:
            >>> results = model("image.jpg")
            >>> new_boxes = torch.tensor([[100, 100, 200, 200, 0.9, 0]])
            >>> results[0].update(boxes=new_boxes)
        """
        if boxes is not None:
            self.boxes = Boxes(ops.clip_boxes(boxes, self.orig_shape), self.orig_shape)
        if masks is not None:
            self.masks = Masks(masks, self.orig_shape)
        if probs is not None:
            self.probs = Probs(probs)
        if obb is not None:
            self.obb = OBB(obb, self.orig_shape)
        if keypoints is not None:
            self.keypoints = Keypoints(keypoints, self.orig_shape)
        if semantic_mask is not None:
            self.semantic_mask = SemanticMask(semantic_mask, self.orig_shape)
        if depth is not None:
            self.depth = DepthMap(depth, self.orig_shape)

    def _apply(self, fn: str, *args, **kwargs):
        """Apply a function to all non-empty attributes and return a new Results object with modified attributes.

        This method is internally called by methods like .to(), .cuda(), .cpu(), etc.

        Args:
            fn (str): The name of the function to apply.
            *args (Any): Variable length argument list to pass to the function.
            **kwargs (Any): Arbitrary keyword arguments to pass to the function.

        Returns:
            (Results): A new Results object with attributes modified by the applied function.

        Examples:
            >>> results = model("path/to/image.jpg")
            >>> for result in results:
            ...     result_cuda = result.cuda()
            ...     result_cpu = result.cpu()
        """
        r = self.new()
        if self.texts is not None:
            if fn == "__getitem__" and self.obb is not None:
                remap = {int(old): i for i, old in enumerate(np.atleast_1d(_index(np.arange(len(self.obb)), args[0])))}
                r.texts = [
                    {**t, "detection_index": remap[t["detection_index"]]}
                    for t in self.texts
                    if t["detection_index"] in remap
                ]
            elif fn != "__getitem__":
                r.texts = self.texts
        if fn != "__getitem__":
            r._blocks = self._blocks
        for k in self._keys:
            v = getattr(self, k)
            if v is None:
                continue
            setattr(r, k, getattr(v, fn)(*args, **kwargs))
        return r

    def cpu(self):
        """Return a copy of the Results object with all its tensors moved to CPU memory.

        This method creates a new Results object with all tensor attributes (boxes, masks, probs, keypoints, obb,
        semantic_mask, depth) transferred to CPU memory. It's useful for moving data from GPU to CPU for further
        processing or saving.

        Returns:
            (Results): A new Results object with all tensor attributes on CPU memory.

        Examples:
            >>> results = model("path/to/image.jpg")  # Perform inference
            >>> cpu_result = results[0].cpu()  # Move the first result to CPU
            >>> print(cpu_result.boxes.data.device)  # Output: cpu
        """
        return self._apply("cpu")

    def numpy(self):
        """Convert all tensors in the Results object to numpy arrays.

        Returns:
            (Results): A new Results object with all tensors converted to numpy arrays.

        Examples:
            >>> results = model("path/to/image.jpg")
            >>> numpy_result = results[0].numpy()
            >>> type(numpy_result.boxes.data)
            <class 'numpy.ndarray'>

        Notes:
            This method creates a new Results object, leaving the original unchanged. It's useful for
            interoperability with numpy-based libraries or when CPU-based operations are required.
        """
        return self._apply("numpy")

    def cuda(self):
        """Move all tensors in the Results object to GPU memory.

        Returns:
            (Results): A new Results object with all tensors moved to CUDA device.

        Examples:
            >>> results = model("path/to/image.jpg")
            >>> cuda_results = results[0].cuda()  # Move first result to GPU
            >>> for result in results:
            ...     result_cuda = result.cuda()  # Move each result to GPU
        """
        return self._apply("cuda")

    def to(self, *args, **kwargs):
        """Move all tensors in the Results object to the specified device and dtype.

        Args:
            *args (Any): Variable length argument list to be passed to torch.Tensor.to().
            **kwargs (Any): Arbitrary keyword arguments to be passed to torch.Tensor.to().

        Returns:
            (Results): A new Results object with all tensors moved to the specified device and dtype.

        Examples:
            >>> results = model("path/to/image.jpg")
            >>> result_cuda = results[0].to("cuda")  # Move first result to GPU
            >>> result_cpu = results[0].to("cpu")  # Move first result to CPU
            >>> result_half = results[0].to(dtype=torch.float16)  # Convert first result to half precision
        """
        return self._apply("to", *args, **kwargs)

    def new(self):
        """Create a new Results object with the same image, path, names, speed, and save directory attributes.

        Returns:
            (Results): A new Results object with copied attributes from the original instance.

        Examples:
            >>> results = model("path/to/image.jpg")
            >>> new_result = results[0].new()
        """
        result = Results(orig_img=self.orig_img, path=self.path, names=self.names, speed=self.speed)
        result.save_dir, result.colors = self.save_dir, self.colors
        return result

    def plot(
        self,
        conf: bool = True,
        line_width: int | None = None,
        font_size: float | None = None,
        font: str = FONT,
        pil: bool = False,
        img: np.ndarray | torch.Tensor | None = None,
        kpt_radius: int = 5,
        kpt_line: bool = True,
        labels: bool = True,
        boxes: bool = True,
        masks: bool = True,
        boxes3d: bool = True,
        probs: bool = True,
        show: bool = False,
        save: bool = False,
        filename: str | None = None,
        color_mode: str = "class",
        txt_color: tuple[int, int, int] = (255, 255, 255),
    ) -> np.ndarray:
        """Plot detection results on an input BGR image.

        Args:
            conf (bool): Whether to plot detection confidence scores.
            line_width (int | None): Line width of bounding boxes. If None, scaled to image size.
            font_size (float | None): Font size for text. If None, scaled to image size.
            font (str): Font to use for text.
            pil (bool): Whether to return the image as a PIL Image.
            img (np.ndarray | torch.Tensor | None): Image to plot on. Tensor images must be contiguous HWC BGR uint8. If
                None, uses the original image.
            kpt_radius (int): Radius of drawn keypoints.
            kpt_line (bool): Whether to draw lines connecting keypoints.
            labels (bool): Whether to plot labels of bounding boxes.
            boxes (bool): Whether to plot bounding boxes.
            masks (bool): Whether to plot masks.
            boxes3d (bool): Whether to plot 3D bounding boxes, when the result carries them.
            probs (bool): Whether to plot classification probabilities.
            show (bool): Whether to display the annotated image.
            save (bool): Whether to save the annotated image.
            filename (str | None): Filename to save image if save is True.
            color_mode (str): Specify the color mode, e.g., 'instance' or 'class'.
            txt_color (tuple[int, int, int]): Text color in BGR format for classification output.

        Returns:
            (np.ndarray | PIL.Image.Image): Annotated image as a NumPy array (BGR) or PIL image (RGB) if `pil=True`.

        Examples:
            >>> results = model("image.jpg")
            >>> for result in results:
            ...     im = result.plot(pil=True)
            ...     im.show()
        """
        assert color_mode in {"instance", "class"}, f"Expected color_mode='instance' or 'class', not {color_mode}."
        if img is None and isinstance(self.orig_img, torch.Tensor):
            img = (self.orig_img[0].detach().permute(1, 2, 0).contiguous() * 255).byte().cpu().numpy()

        names = self.names
        is_obb = self.obb is not None
        pred_boxes, show_boxes = self.obb if is_obb else self.boxes, boxes
        pred_masks, show_masks = self.masks, masks
        pred_probs, show_probs = self.probs, probs
        pred_boxes3d = self.boxes3d
        if pred_boxes is not None and (show_boxes or (pred_masks and show_masks)):
            pred_boxes = pred_boxes.cpu()  # one host transfer avoids per-box GPU syncs in the color and label loops
        img = self.orig_img if img is None else img
        annotator = Annotator(
            img.clone() if isinstance(img, torch.Tensor) else img.copy(),
            line_width,
            font_size,
            font,
            pil or (pred_probs is not None and show_probs),  # Classify tasks default to pil=True
            example="".join(t["text"] for t in self.texts) if self.texts else names,
        )

        # Plot Segment results
        if pred_masks and show_masks:
            pred_mask_data = (  # box-local masks blend inside their boxes
                list(pred_masks.crops(annotator.im.shape[:2]))
                if hasattr(pred_masks, "local")
                else torch.as_tensor(pred_masks.data)  # as_tensor converts a numpy() result
            )
            idx = (
                pred_boxes.id
                if pred_boxes and pred_boxes.is_track and color_mode == "instance"
                else pred_boxes.cls
                if pred_boxes and color_mode == "class"
                else reversed(range(len(pred_masks)))
            )
            custom = self.colors if pred_boxes and color_mode == "class" else None
            annotator.masks(pred_mask_data, colors=[colors(x, True, custom) for x in idx])

        ids = pred_boxes.id.tolist()[::-1] if pred_boxes and pred_boxes.is_track else None  # drawn newest first

        # Plot OCR results
        if self.texts is not None and show_boxes:
            for t in self.texts:
                label = (
                    (f"{t['text']} {t['confidence']:.2f}" if conf else t["text"])
                    if labels
                    else (f"{t['confidence']:.2f}" if conf else None)
                )
                annotator.box_label(t["polygon"], label, color=(0, 255, 0), txt_color=(0, 0, 0))
        # Plot Detect results
        elif pred_boxes is not None and show_boxes:
            coords = (pred_boxes.xyxyxyxy if is_obb else pred_boxes.xyxy).tolist()[::-1]
            classes, confs = pred_boxes.cls.tolist()[::-1], pred_boxes.conf.tolist()[::-1]
            for i, box in enumerate(coords):
                c, d_conf, id = int(classes[i]), confs[i], int(ids[i]) if ids is not None else None
                name = ("" if id is None else f"id:{id} ") + names[c]
                label = (f"{name} {d_conf:.2f}" if conf else name) if labels else (f"{d_conf:.2f}" if conf else None)
                color = colors(c, True, self.colors) if color_mode == "class" else colors(i if id is None else id, True)
                annotator.box_label(box, label, color=color)

        # Plot Boxes3D results (3D wireframe on image)
        if pred_boxes3d is not None and boxes3d:
            _calib = getattr(self, "_calib", None)
            if _calib is not None:
                # Local import: the stereo-3D renderer lives under models/yolo/s3d/, and engine/ must not
                # import models/ at module scope. Only reached when an s3d predictor has attached `_calib`,
                # so non-s3d results never pay for it.
                from ultralytics.models.yolo.s3d.plotting import plot_boxes3d

                img_np = np.asarray(annotator.im)
                canvas = plot_boxes3d(img_np, list(pred_boxes3d), _calib)
                if isinstance(annotator.im, np.ndarray):
                    annotator.im = canvas
                else:
                    import cv2

                    annotator.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))

        # Plot Classify results
        if pred_probs is not None and show_probs:
            text = "\n".join(
                f"{names[j] if names else j} {c:.2f}" for j, c in zip(pred_probs.top5, pred_probs.top5conf.tolist())
            )
            x = round(self.orig_shape[0] * 0.03)
            annotator.text([x, x], text, txt_color=txt_color, box_color=(64, 64, 64, 128))  # RGBA box

        # Plot Semantic Segmentation results
        if self.semantic_mask and show_masks:
            sem_mask = self.semantic_mask.data
            if isinstance(sem_mask, torch.Tensor):
                sem_mask = sem_mask.cpu().numpy()
            sem_mask = np.where(sem_mask == 1, 0, 255) if len(names) == 1 else sem_mask
            annotator.semantic_mask(sem_mask, alpha=0.5, custom=self.colors)

        # Plot Depth results — blend colorized depth heatmap over the image
        if self.depth and show_masks:
            d = self.depth.data
            d = d.cpu().numpy() if hasattr(d, "cpu") else np.asarray(d)
            annotator.depth_map(d)

        # Plot Pose results
        if self.keypoints is not None:
            for i, k in enumerate(reversed(self.keypoints.cpu().numpy().data)):  # one host transfer, no per-kpt syncs
                annotator.kpts(
                    k,
                    radius=kpt_radius,
                    kpt_line=kpt_line,
                    kpt_color=colors(ids[i] if ids else i, True) if color_mode == "instance" else None,
                )

        # Show results
        if show:
            annotator.show(self.path)

        # Save results
        if save:
            annotator.save(filename or f"results_{Path(self.path or 'image').stem}.jpg")

        return annotator.result(pil)

    def show(self, *args, **kwargs):
        """Display the image with annotated inference results.

        This method plots the detection results on the original image and displays it. It's a convenient way to
        visualize the model's predictions directly.

        Args:
            *args (Any): Variable length argument list to be passed to the `plot()` method.
            **kwargs (Any): Arbitrary keyword arguments to be passed to the `plot()` method.

        Examples:
            >>> results = model("path/to/image.jpg")
            >>> results[0].show()  # Display the first result
            >>> for result in results:
            ...     result.show()  # Display all results
        """
        self.plot(*args, show=True, **kwargs)

    def save(self, filename: str | None = None, *args, **kwargs) -> str:
        """Save annotated inference results image to file.

        This method plots the detection results on the original image and saves the annotated image to a file. It
        utilizes the `plot` method to generate the annotated image and then saves it to the specified filename.

        Args:
            filename (str | None): The filename to save the annotated image. If None, a default filename is generated
                based on the original image path.
            *args (Any): Variable length argument list to be passed to the `plot` method.
            **kwargs (Any): Arbitrary keyword arguments to be passed to the `plot` method.

        Returns:
            (str): The filename where the image was saved.

        Examples:
            >>> results = model("path/to/image.jpg")
            >>> for result in results:
            ...     result.save("annotated_image.jpg")
            >>> # Or with custom plot arguments
            >>> for result in results:
            ...     result.save("annotated_image.jpg", conf=False, line_width=2)
            >>> # Directory will be created automatically if it does not exist
            >>> result.save("path/to/annotated_image.jpg")
        """
        filename = filename or f"results_{Path(self.path or 'image').stem}.jpg"
        self.plot(*args, save=True, filename=filename, **kwargs)
        return filename

    def verbose(self) -> str:
        """Return a log string for each task in the results, detailing detection and classification outcomes.

        This method generates a human-readable string summarizing the detection and classification results. It includes
        the number of detections for each class and the top probabilities for classification tasks.

        Returns:
            (str): A formatted string containing a summary of the results. For detection tasks, it includes the number
                of detections per class. For classification tasks, it includes the top 5 class probabilities.

        Examples:
            >>> results = model("path/to/image.jpg")
            >>> for result in results:
            ...     print(result.verbose())
            2 persons, 1 car, 3 traffic lights,
            dog 0.92, cat 0.78, horse 0.64,

        Notes:
            - If there are no detections, the method returns "(no detections), " for detection tasks.
            - For classification tasks, it returns the top 5 class probabilities and their corresponding class names.
            - The returned string is comma-separated and ends with a comma and a space.
        """
        boxes = self.obb if self.obb is not None else self.boxes
        if len(self) == 0:
            return "" if self.probs is not None else "(no detections), "
        if self.probs is not None:
            return f"{', '.join(f'{self.names[j]} {c:.2f}' for j, c in zip(self.probs.top5, self.probs.top5conf.tolist()))}, "
        if boxes:
            counts = torch.as_tensor(boxes.cpu().cls, dtype=torch.int64).bincount()  # count on host, no GPU kernels
            return "".join(f"{n} {self.names[i]}{'s' * (n > 1)}, " for i, n in enumerate(counts.tolist()) if n > 0)
        if self.boxes3d is not None and len(self.boxes3d) > 0:
            from collections import Counter

            counts = Counter(box.class_id for box in self.boxes3d)
            return "".join(f"{n} {self.names[i]}{'s' * (n > 1)}, " for i, n in sorted(counts.items()) if n > 0)
        if self.depth is not None:
            d = self.depth.data.reshape(-1)
            for _ in range(2):
                if not len(d):
                    break
                lo, hi = (
                    torch.stack((d.min(), d.max())).tolist()
                    if isinstance(d, torch.Tensor)
                    else (float(d.min()), float(d.max()))
                )
                if lo > 0 and hi > 0:
                    return f"depth {lo:.2f}-{hi:.2f}m, "
                if hi <= 0:
                    break
                d = d[d > 0]
            return "depth (no valid pixels), "
        return ""

    def save_txt(self, txt_file: str | Path, save_conf: bool = False) -> str:
        """Save detection results to a text file.

        Args:
            txt_file (str | Path): Path to the output text file.
            save_conf (bool): Whether to include confidence scores in the output.

        Returns:
            (str): Path to the saved text file.

        Examples:
            >>> from ultralytics import YOLO
            >>> model = YOLO("yolo26n.pt")
            >>> results = model("path/to/image.jpg")
            >>> for result in results:
            ...     result.save_txt("output.txt")

        Notes:
            - The file will contain one line per detection or classification with the following structure:
              - For detections: `class x_center y_center width height [confidence] [track_id]`
              - For classifications: `confidence class_name`
              - For masks and keypoints, the specific formats will vary accordingly.
            - A detection whose mask contour has fewer than 3 points is omitted, since a shorter row is not a
              polygon, and no file is written when no line remains.
            - The function will create the output directory if it does not exist.
            - If save_conf is False, the confidence scores will be excluded from the output.
            - Existing contents of the file will not be overwritten; new results will be appended.
            - This method does not support Semantic Segmentation or Depth tasks.
        """
        if self.semantic_mask is not None or self.depth is not None:
            task = "Semantic Segmentation" if self.semantic_mask is not None else "Depth"
            LOGGER.warning(f"{task} task does not support `save_txt`.")
            return str(txt_file)
        is_obb = self.obb is not None
        boxes = self.obb if is_obb else self.boxes
        probs = self.probs
        kpts = self.keypoints
        texts = []
        if probs is not None:
            # Classify
            texts.extend(f"{c:.2f} {self.names[j]}" for j, c in zip(probs.top5, probs.top5conf.tolist()))
        elif boxes:
            # Detect/segment/pose
            boxes = boxes.cpu()  # one host transfer avoids per-box GPU syncs in the loop below
            if kpts is not None:
                kpts = kpts.cpu()
                keypoints = kpts.xyn
                if kpts.has_visible:
                    keypoints = torch.cat((torch.as_tensor(keypoints), torch.as_tensor(kpts.conf)[..., None]), 2)
                keypoints = keypoints.reshape(len(kpts), -1).tolist()
            segments = self.masks.xyn if self.masks else None
            rows = segments or (boxes.xyxyxyxyn if is_obb else boxes.xywhn).reshape(len(boxes), -1).tolist()
            classes, confs = boxes.cls.tolist(), boxes.conf.tolist() if save_conf else None
            ids = boxes.id.tolist() if boxes.is_track else None
            tail = " %d" if ids is not None else ""
            for j, row in enumerate(rows):
                if segments:
                    if len(row) < 3:  # fewer than 3 points is not a polygon, and writes a row no loader accepts
                        continue
                    row = row.reshape(-1).tolist()
                if kpts is not None:
                    row = row + keypoints[j]
                if confs is not None:
                    row.append(confs[j])
                line = (classes[j], *row, ids[j]) if ids is not None else (classes[j], *row)
                texts.append(("%d" + " %g" * len(row) + tail) % line)

        if texts:
            Path(txt_file).parent.mkdir(parents=True, exist_ok=True)  # make directory
            with open(txt_file, "a", encoding="utf-8") as f:
                f.writelines(text + "\n" for text in texts)

        return str(txt_file)

    def save_crop(self, save_dir: str | Path, file_name: str | Path = Path("im.jpg")):
        """Save cropped detection images to specified directory.

        This method saves cropped images of detected objects to a specified directory. Each crop is saved in a
        subdirectory named after the object's class, with the filename based on the input file_name.

        Args:
            save_dir (str | Path): Directory path where cropped images will be saved.
            file_name (str | Path): Base filename for the saved cropped images.

        Examples:
            >>> results = model("path/to/image.jpg")
            >>> for result in results:
            ...     result.save_crop(save_dir="path/to/crops", file_name="detection")

        Notes:
            - This method does not support Semantic Segmentation, Depth, or Classify tasks.
            - Crops are saved as 'save_dir/class_name/file_name.jpg'.
            - OBB crops follow the box rotation and fill areas outside the source image with black.
            - The method will create necessary subdirectories if they don't exist.
            - The original image is not modified.
        """
        for attr, task in (
            (self.probs, "Classify"),
            (self.semantic_mask, "Semantic Segmentation"),
            (self.depth, "Depth"),
        ):
            if attr is not None:
                LOGGER.warning(f"{task} task does not support `save_crop`.")
                return
        from ultralytics.data.utils import IMG_FORMATS, PDF_FORMATS, VID_FORMATS  # scope for faster import

        name = Path(file_name)
        if name.suffix[1:].lower() in IMG_FORMATS | VID_FORMATS | PDF_FORMATS:  # keep other dotted names whole
            name = name.with_suffix("")
        boxes = self.obb if self.obb is not None else self.boxes
        for d in boxes.cpu() if boxes is not None else []:  # one host transfer avoids per-box GPU syncs
            save_one_box(
                d.xyxyxyxy if self.obb is not None else d.xyxy,
                self.orig_img,
                file=Path(save_dir) / self.names[int(d.cls.item())] / f"{name}.jpg",
                BGR=True,
            )

    def summary(self, normalize: bool = False, decimals: int = 5) -> list[dict[str, Any]]:
        """Convert inference results to a summarized dictionary with optional normalization for box coordinates.

        This method creates a list of detection dictionaries, each containing information about a single detection or
        classification result. For classification tasks, it returns the top 5 classes and their
        confidences. For detection tasks, it includes class information, bounding box coordinates, and
        optionally mask segments and keypoints. For semantic segmentation, it returns the per-class pixel ratio. Depth
        estimation, and any result with neither boxes nor oriented boxes, returns an empty list.

        Args:
            normalize (bool): Whether to normalize bounding box coordinates by image dimensions.
            decimals (int): Number of decimal places to round the output values to.

        Returns:
            (list[dict[str, Any]]): A list of dictionaries, each containing summarized information for a single
                detection or classification result. The structure of each dictionary varies based on the task type
                (classification or detection) and available information (boxes, masks, keypoints).

        Examples:
            >>> results = model("image.jpg")
            >>> for result in results:
            ...     summary = result.summary()
            ...     print(summary)
        """
        # Create list of detection dictionaries
        results = []
        if self.texts is not None:
            h, w = self.orig_shape if normalize else (1, 1)
            return [
                {
                    "text": t["text"],
                    "line": t["line"],
                    "confidence": round(t["confidence"], decimals),
                    "detection_confidence": round(t["detection_confidence"], decimals),
                    "polygon": [[round(x / w, decimals), round(y / h, decimals)] for x, y in t["polygon"]],
                }
                for t in self.texts
            ]
        if self.probs is not None:
            # Return top 5 classification results
            for class_id, conf in zip(self.probs.top5, self.probs.top5conf.tolist()):
                class_id = int(class_id)
                results.append(
                    {
                        "name": self.names[class_id],
                        "class": class_id,
                        "confidence": round(conf, decimals),
                    }
                )
            return results

        if self.semantic_mask is not None:
            # Return per-class pixel coverage for semantic segmentation
            mask = self.semantic_mask.data
            if isinstance(mask, torch.Tensor):
                mask = mask.cpu().numpy()
            unique, counts = np.unique(mask, return_counts=True)
            total = mask.size
            for class_id, count in zip(unique.tolist(), counts.tolist()):
                if len(self.names) == 1:
                    if class_id != 1:  # skip binary background and ignore label
                        continue
                    class_id = 0
                elif class_id not in self.names:  # skip ignore label (e.g., 255)
                    continue
                results.append(
                    {
                        "name": self.names[class_id],
                        "class": class_id,
                        "pixel_ratio": round(count / total, decimals),
                    }
                )
            return results

        is_obb = self.obb is not None
        data = self.obb if is_obb else self.boxes
        if not data:  # depth maps and results without boxes have no per-instance rows
            return results
        data = data.cpu()  # one host transfer, then Python lists so the loop below builds no per-row objects
        coords = (data.xyxyxyxy if is_obb else data.xyxy).reshape(len(data), -1, 2).tolist()
        classes, confs = data.cls.tolist(), data.conf.tolist()
        ids = data.id.tolist() if data.is_track else None
        kpts = self.keypoints
        if kpts is not None:
            kpts = kpts.numpy().data  # (N, K, 2 or 3)
        h, w = self.orig_shape if normalize else (1, 1)
        for i, box in enumerate(coords):
            class_id, conf = int(classes[i]), round(confs[i], decimals)
            xy = {}
            for j, b in enumerate(box):
                xy[f"x{j + 1}"] = round(b[0] / w, decimals)
                xy[f"y{j + 1}"] = round(b[1] / h, decimals)
            result = {"name": self.names[class_id], "class": class_id, "confidence": conf, "box": xy}
            if ids is not None:
                result["track_id"] = int(ids[i])  # track ID
            if self.masks:
                result["segments"] = {
                    "x": (self.masks.xy[i][:, 0] / w).astype(float).round(decimals).tolist(),
                    "y": (self.masks.xy[i][:, 1] / h).astype(float).round(decimals).tolist(),
                }
            if kpts is not None:
                k = kpts[i]
                result["keypoints"] = {
                    "x": (k[:, 0] / w).astype(float).round(decimals).tolist(),
                    "y": (k[:, 1] / h).astype(float).round(decimals).tolist(),
                }
                if k.shape[-1] == 3:
                    result["keypoints"]["visible"] = k[:, 2].astype(float).round(decimals).tolist()
            results.append(result)

        return results

    def __getattr__(self, attr: str) -> Any:
        """Parse `blocks` on first access; unlike a property, this keeps `print(results)` from running the parser."""
        if attr != "blocks":
            return super().__getattr__(attr)
        if callable(self._blocks):
            self._blocks = self._blocks()
        return self._blocks

    def __getstate__(self) -> dict[str, Any]:
        """Return the picklable state, with document blocks parsed."""
        return {**self.__dict__, "_blocks": self.blocks}

    def to_markdown(self, headers_footers: bool = True) -> str:
        """Return document blocks as Markdown, or plain OCR lines for models without document heads.

        Args:
            headers_footers (bool): Include `page_header` and `page_footer` blocks in the rendered Markdown.

        Returns:
            (str): Rendered Markdown string.
        """
        from ultralytics.models.yolo.document import blocks_to_markdown, lines_to_text

        return (
            lines_to_text(self.texts or []) if self.blocks is None else blocks_to_markdown(self.blocks, headers_footers)
        )


class Boxes(BaseTensor):
    """A class for managing and manipulating detection boxes.

    This class provides comprehensive functionality for handling detection boxes, including their coordinates,
    confidence scores, class labels, and optional tracking IDs. It supports various box formats and offers methods for
    easy manipulation and conversion between different coordinate systems.

    Attributes:
        data (torch.Tensor | np.ndarray): The raw tensor containing detection boxes and associated data.
        orig_shape (tuple[int, int]): The original image dimensions (height, width).
        is_track (bool): Indicates whether tracking IDs are included in the box data.
        xyxy (torch.Tensor | np.ndarray): Boxes in [x1, y1, x2, y2] format.
        conf (torch.Tensor | np.ndarray): Confidence scores for each box.
        cls (torch.Tensor | np.ndarray): Class labels for each box.
        id (torch.Tensor | None): Tracking IDs for each box (if available).
        xywh (torch.Tensor | np.ndarray): Boxes in [x, y, width, height] format.
        xyxyn (torch.Tensor | np.ndarray): Normalized [x1, y1, x2, y2] boxes relative to orig_shape.
        xywhn (torch.Tensor | np.ndarray): Normalized [x, y, width, height] boxes relative to orig_shape.

    Methods:
        cpu: Return a copy of the object with all tensors on CPU memory.
        numpy: Return a copy of the object with all tensors as numpy arrays.
        cuda: Return a copy of the object with all tensors on GPU memory.
        to: Return a copy of the object with tensors on specified device and dtype.

    Examples:
        >>> import torch
        >>> boxes_data = torch.tensor([[100, 50, 150, 100, 0.9, 0], [200, 150, 300, 250, 0.8, 1]])
        >>> orig_shape = (480, 640)  # height, width
        >>> boxes = Boxes(boxes_data, orig_shape)
        >>> print(boxes.xyxy)
        >>> print(boxes.conf)
        >>> print(boxes.cls)
        >>> print(boxes.xywhn)
    """

    def __init__(self, boxes: torch.Tensor | np.ndarray, orig_shape: tuple[int, int]) -> None:
        """Initialize the Boxes class with detection box data and the original image shape.

        This class manages detection boxes, providing easy access and manipulation of box coordinates, confidence
        scores, class identifiers, and optional tracking IDs. It supports multiple formats for box coordinates,
        including both absolute and normalized forms.

        Args:
            boxes (torch.Tensor | np.ndarray): A tensor or numpy array with detection boxes of shape (num_boxes, 6) or
                (num_boxes, 7). Columns should contain [x1, y1, x2, y2, (optional) track_id, confidence, class].
            orig_shape (tuple[int, int]): The original image shape as (height, width). Used for normalization.
        """
        if boxes.ndim == 1:
            boxes = boxes[None, :]
        n = boxes.shape[-1]
        assert n in {6, 7}, f"expected 6 or 7 values but got {n}"  # xyxy, track_id, conf, cls
        super().__init__(boxes, orig_shape)
        self.is_track = n == 7
        self.orig_shape = orig_shape

    @property
    def xyxy(self) -> torch.Tensor | np.ndarray:
        """Return bounding boxes in [x1, y1, x2, y2] format.

        Returns:
            (torch.Tensor | np.ndarray): A tensor or numpy array of shape (n, 4) containing bounding box coordinates in
                [x1, y1, x2, y2] format, where n is the number of boxes.

        Examples:
            >>> results = model("image.jpg")
            >>> boxes = results[0].boxes
            >>> xyxy = boxes.xyxy
            >>> print(xyxy)
        """
        return self.data[:, :4]

    @property
    def conf(self) -> torch.Tensor | np.ndarray:
        """Return the confidence scores for each detection box.

        Returns:
            (torch.Tensor | np.ndarray): A 1D tensor or array containing confidence scores for each detection, with
                shape (N,) where N is the number of detections.

        Examples:
            >>> boxes = Boxes(torch.tensor([[10, 20, 30, 40, 0.9, 0]]), orig_shape=(100, 100))
            >>> conf_scores = boxes.conf
            >>> print(conf_scores)
            tensor([0.9000])
        """
        return self.data[:, -2]

    @property
    def cls(self) -> torch.Tensor | np.ndarray:
        """Return the class ID tensor representing category predictions for each bounding box.

        Returns:
            (torch.Tensor | np.ndarray): A tensor or numpy array containing the class IDs for each detection box. The
                shape is (N,), where N is the number of boxes.

        Examples:
            >>> results = model("image.jpg")
            >>> boxes = results[0].boxes
            >>> class_ids = boxes.cls
            >>> print(class_ids)  # tensor([0., 2., 1.])
        """
        return self.data[:, -1]

    @property
    def id(self) -> torch.Tensor | np.ndarray | None:
        """Return the tracking IDs for each detection box if available.

        Returns:
            (torch.Tensor | np.ndarray | None): A tensor or array containing tracking IDs for each box if tracking is
                enabled, otherwise None. Shape is (N,) where N is the number of boxes.

        Examples:
            >>> results = model.track("path/to/video.mp4")
            >>> for result in results:
            ...     boxes = result.boxes
            ...     if boxes.is_track:
            ...         track_ids = boxes.id
            ...         print(f"Tracking IDs: {track_ids}")
            ...     else:
            ...         print("Tracking is not enabled for these boxes.")

        Notes:
            - This property is only available when tracking is enabled (i.e., when `is_track` is True).
            - The tracking IDs are typically used to associate detections across multiple frames in video analysis.
        """
        return self.data[:, -3] if self.is_track else None

    @cached_property
    def xywh(self) -> torch.Tensor | np.ndarray:
        """Convert bounding boxes from [x1, y1, x2, y2] format to [x, y, width, height] format.

        Returns:
            (torch.Tensor | np.ndarray): Boxes in [x_center, y_center, width, height] format, where x_center, y_center
                are the coordinates of the center point of the bounding box, width, height are the dimensions of the
                bounding box and the shape of the returned tensor is (N, 4), where N is the number of boxes.

        Examples:
            >>> boxes = Boxes(
            ...     torch.tensor([[100, 50, 150, 100, 0.9, 0], [200, 150, 300, 250, 0.8, 1]]), orig_shape=(480, 640)
            ... )
            >>> xywh = boxes.xywh
        """
        return ops.xyxy2xywh(self.xyxy)

    @cached_property
    def xyxyn(self) -> torch.Tensor | np.ndarray:
        """Return normalized bounding box coordinates relative to the original image size.

        This property calculates and returns the bounding box coordinates in [x1, y1, x2, y2] format, normalized to the
        range [0, 1] based on the original image dimensions.

        Returns:
            (torch.Tensor | np.ndarray): Normalized bounding box coordinates with shape (N, 4), where N is the number of
                boxes. Each row contains [x1, y1, x2, y2] values normalized to [0, 1].

        Examples:
            >>> boxes = Boxes(torch.tensor([[100, 50, 300, 400, 0.9, 0]]), orig_shape=(480, 640))
            >>> normalized = boxes.xyxyn
            >>> print(normalized)
            tensor([[0.1562, 0.1042, 0.4688, 0.8333]])
        """
        xyxy = self.xyxy.clone() if isinstance(self.xyxy, torch.Tensor) else np.copy(self.xyxy)
        xyxy[..., 0:4:2] /= self.orig_shape[1]
        xyxy[..., 1:4:2] /= self.orig_shape[0]
        return xyxy

    @cached_property
    def xywhn(self) -> torch.Tensor | np.ndarray:
        """Return normalized bounding boxes in [x, y, width, height] format.

        This property calculates and returns the normalized bounding box coordinates in the format [x_center, y_center,
        width, height], where all values are relative to the original image dimensions.

        Returns:
            (torch.Tensor | np.ndarray): Normalized bounding boxes with shape (N, 4), where N is the number of boxes.
                Each row contains [x_center, y_center, width, height] values normalized to [0, 1] based on the original
                image dimensions.

        Examples:
            >>> boxes = Boxes(torch.tensor([[100, 50, 150, 100, 0.9, 0]]), orig_shape=(480, 640))
            >>> normalized = boxes.xywhn
            >>> print(normalized)
            tensor([[0.1953, 0.1562, 0.0781, 0.1042]])
        """
        xywh = ops.xyxy2xywh(self.xyxy)
        xywh[..., 0:4:2] /= self.orig_shape[1]
        xywh[..., 1:4:2] /= self.orig_shape[0]
        return xywh


class Masks(BaseTensor):
    """A class for storing and manipulating detection masks.

    This class extends BaseTensor and provides functionality for handling segmentation masks, including methods for
    converting between pixel and normalized coordinates.

    Attributes:
        data (torch.Tensor | np.ndarray): The raw tensor or array containing mask data.
        orig_shape (tuple[int, int]): Original image shape in (height, width) format.
        xy (list[np.ndarray]): A list of segments in pixel coordinates.
        xyn (list[np.ndarray]): A list of normalized segments.

    Methods:
        cpu: Return a copy of the Masks object with the mask tensor on CPU memory.
        numpy: Return a copy of the Masks object with the mask tensor as a numpy array.
        cuda: Return a copy of the Masks object with the mask tensor on GPU memory.
        to: Return a copy of the Masks object with the mask tensor on specified device and dtype.

    Examples:
        >>> masks_data = torch.rand(1, 160, 160)
        >>> orig_shape = (720, 1280)
        >>> masks = Masks(masks_data, orig_shape)
        >>> pixel_coords = masks.xy
        >>> normalized_coords = masks.xyn
    """

    def __init__(self, masks: torch.Tensor | np.ndarray, orig_shape: tuple[int, int]) -> None:
        """Initialize the Masks class with detection mask data and the original image shape.

        Args:
            masks (torch.Tensor | np.ndarray | tuple): Detection masks with shape (num_masks, height, width), or the
                box-local (rois, masks, shape) of `ops.process_mask_local` with `shape` the (height, width) they span.
            orig_shape (tuple[int, int]): The original image shape as (height, width). Used for normalization.
        """
        if isinstance(masks, tuple):  # stay box-local until `data` is read
            self.local, self.orig_shape = masks, orig_shape
            return
        if masks.ndim == 2:
            masks = masks[None, :]
        super().__init__(masks, orig_shape)

    @property
    def shape(self) -> tuple[int, ...]:
        """Return the (num_masks, height, width) shape without pasting box-local masks into their frame."""
        return torch.Size((len(self), *self.local[2])) if hasattr(self, "local") else super().shape

    @cached_property
    def data(self) -> torch.Tensor | np.ndarray:
        """Return the dense (num_masks, height, width) masks, pasting box-local masks into their frame on first use."""
        rois, masks, shape = self.local
        size, m = (len(rois), *shape), masks[0]
        data = np.zeros(size, m.dtype) if isinstance(m, np.ndarray) else m.new_zeros(size)  # the masks' converted dtype
        for d, ((x1, y1, x2, y2), m) in zip(data, self.crops()):
            d[y1:y2, x1:x2] = m
        return data

    def _convert(self, fn):
        """Return a copy of the masks with `fn` applied to their data, keeping box-local masks box-local."""
        if not hasattr(self, "local"):
            return super()._convert(fn)
        rois, masks, shape = self.local
        masks = [fn(m) for m in masks]  # box pixels stay int64 through `to(dtype)`, on the masks' device
        rois = fn(rois) if isinstance(masks[0], np.ndarray) else torch.as_tensor(rois, device=masks[0].device)
        return Masks((rois, masks, shape), self.orig_shape)

    def crops(self, shape: tuple[int, int] | None = None):
        """Yield each mask as its (x1, y1, x2, y2) box and the (y2 - y1, x2 - x1) mask inside it, dense masks whole.

        Args:
            shape (tuple[int, int], optional): (height, width) of the image the masks' frame was letterboxed from. Masks
                are resized to it as `ops.scale_masks` resizes them, inside their boxes.
        """
        if hasattr(self, "local"):
            rois, masks, _ = self.local
            crops = (((x1, y1, x2, y2), masks[b][r, : y2 - y1, : x2 - x1]) for x1, y1, x2, y2, b, r in rois.tolist())
        else:
            crops = (((0, 0, *m.shape[::-1]), m) for m in self.data)
        if shape is None or tuple(shape) == tuple(self.shape[1:]):
            yield from crops
            return
        top, left, ch, cw = ops.letterbox_span(self.shape[1:], shape)
        lo, hi, frac = [], [], []  # mask pixels and weight bilinear interpolation samples per image column, then row
        for n, c, pad in ((shape[1], cw, left), (shape[0], ch, top)):
            f = ((torch.arange(n) + 0.5) * (c / n) - 0.5).clamp_(0, c - 1)
            lo.append(f.long() + pad)
            hi.append((f.long() + 1).clamp_(max=c - 1) + pad)
            frac.append(f - f.long())
        edges = [i.tolist() for i in (*hi, *lo)]  # the first image column and row sampling a box, then the last
        for (x1, y1, x2, y2), m in crops:
            m = torch.nn.functional.pad(torch.as_tensor(m)[None].float(), (1, 1, 1, 1))[0]  # zero outside the box
            if lo[0].device != m.device:
                lo, hi, frac = ([i.to(m.device) for i in x] for x in (lo, hi, frac))
            X1, Y1, X2, Y2 = (bisect_left(e, v) for e, v in zip(edges, (x1, y1, x2, y2)))
            if X1 >= X2 or Y1 >= Y2:  # no image pixel samples the box, and MPS cannot index with an empty tensor
                yield (X1, Y1, X1, Y1), m.new_zeros((0, 0), dtype=torch.bool)
                continue
            X, Y = slice(X1, X2), slice(Y1, Y2)  # image pixels that sample the box
            m = torch.lerp(m[:, lo[0][X] - x1 + 1], m[:, hi[0][X] - x1 + 1], frac[0][X])
            m = torch.lerp(m[lo[1][Y] - y1 + 1], m[hi[1][Y] - y1 + 1], frac[1][Y, None])
            yield (X1, Y1, X2, Y2), m > 0.5

    def __str__(self) -> str:
        """Return a description of the masks, without pasting box-local masks into their frame."""
        if not hasattr(self, "local") or "data" in self.__dict__:
            return super().__str__()
        return f"{self.__module__}.Masks object with {len(self)} box-local masks of shape {tuple(self.shape)}"

    def __len__(self) -> int:
        """Return the number of masks."""
        return len(self.local[0]) if hasattr(self, "local") else super().__len__()

    def __getitem__(self, idx):
        """Return a new Masks instance with the indexed masks, keeping box-local masks box-local."""
        if not hasattr(self, "local"):
            return super().__getitem__(idx)
        rois, masks, shape = self.local
        return Masks((_index(rois, idx).reshape(-1, 6), masks, shape), self.orig_shape)

    def _segments(self) -> tuple[list[np.ndarray], tuple[int, int]]:
        """Return each mask's outline in mask pixels with the (height, width) of the frame the masks span."""
        crops = list(self.numpy().crops())  # numpy() moves each batch of masks once
        segments = ops.masks2segments([m for _, m in crops])
        return [s + np.float32(box[:2]) for s, (box, _) in zip(segments, crops)], self.shape[1:]

    @cached_property
    def xyn(self) -> list[np.ndarray]:
        """Return normalized xy-coordinates of the segmentation masks.

        This property calculates and caches the normalized xy-coordinates of the segmentation masks. The coordinates are
        normalized relative to the original image shape.

        Returns:
            (list[np.ndarray]): A list of numpy arrays, where each array contains the normalized xy-coordinates of a
                single segmentation mask. Each array has shape (N, 2), where N is the number of points in the
                mask contour.

        Examples:
            >>> results = model("image.jpg")
            >>> masks = results[0].masks
            >>> normalized_coords = masks.xyn
            >>> print(normalized_coords[0])  # Normalized coordinates of the first mask
        """
        segments, shape = self._segments()
        return [ops.scale_coords(shape, x, self.orig_shape, normalize=True) for x in segments]

    @cached_property
    def xy(self) -> list[np.ndarray]:
        """Return the [x, y] pixel coordinates for each segment in the mask tensor.

        This property calculates and returns a list of pixel coordinates for each segmentation mask in the Masks object.
        The coordinates are scaled to match the original image dimensions.

        Returns:
            (list[np.ndarray]): A list of numpy arrays, where each array contains the [x, y] pixel coordinates for a
                single segmentation mask. Each array has shape (N, 2), where N is the number of points in the segment.

        Examples:
            >>> results = model("image.jpg")
            >>> masks = results[0].masks
            >>> xy_coords = masks.xy
            >>> print(len(xy_coords))  # Number of masks
            >>> print(xy_coords[0].shape)  # Shape of first mask's coordinates
        """
        segments, shape = self._segments()
        return [ops.scale_coords(shape, x, self.orig_shape, normalize=False) for x in segments]


class Keypoints(BaseTensor):
    """A class for storing and manipulating detection keypoints.

    This class encapsulates functionality for handling keypoint data, including coordinate manipulation, normalization,
    and confidence values. It supports keypoint detection results with optional visibility information.

    Attributes:
        data (torch.Tensor): The raw tensor containing keypoint data.
        orig_shape (tuple[int, int]): The original image dimensions (height, width).
        has_visible (bool): Indicates whether visibility information is available for keypoints.
        xy (torch.Tensor): Keypoint coordinates in [x, y] format.
        xyn (torch.Tensor): Normalized keypoint coordinates in [x, y] format, relative to orig_shape.
        conf (torch.Tensor | None): Confidence values for each keypoint, if available.

    Methods:
        cpu: Return a copy of the keypoints tensor on CPU memory.
        numpy: Return a copy of the keypoints tensor as a numpy array.
        cuda: Return a copy of the keypoints tensor on GPU memory.
        to: Return a copy of the keypoints tensor with specified device and dtype.

    Examples:
        >>> import torch
        >>> from ultralytics.engine.results import Keypoints
        >>> keypoints_data = torch.rand(1, 17, 3)  # 1 detection, 17 keypoints, (x, y, conf)
        >>> orig_shape = (480, 640)  # Original image shape (height, width)
        >>> keypoints = Keypoints(keypoints_data, orig_shape)
        >>> print(keypoints.xy.shape)  # Access xy coordinates
        >>> print(keypoints.conf)  # Access confidence values
        >>> keypoints_cpu = keypoints.cpu()  # Move keypoints to CPU
    """

    def __init__(self, keypoints: torch.Tensor | np.ndarray, orig_shape: tuple[int, int]) -> None:
        """Initialize the Keypoints object with detection keypoints and original image dimensions.

        This method processes the input keypoints tensor, handling both 2D and 3D formats.

        Args:
            keypoints (torch.Tensor | np.ndarray): A tensor or array containing keypoint data. Shape can be either:
                - (num_objects, num_keypoints, 2) for x, y coordinates only
                - (num_objects, num_keypoints, 3) for x, y coordinates and confidence scores
            orig_shape (tuple[int, int]): The original image dimensions (height, width).
        """
        if keypoints.ndim == 2:
            keypoints = keypoints[None, :]
        super().__init__(keypoints, orig_shape)
        self.has_visible = self.data.shape[-1] == 3

    @cached_property
    def xy(self) -> torch.Tensor | np.ndarray:
        """Return x, y coordinates of keypoints.

        Returns:
            (torch.Tensor | np.ndarray): A tensor or array containing the x, y coordinates of keypoints with shape (N,
                K, 2), where N is the number of detections and K is the number of keypoints per detection.

        Examples:
            >>> results = model("image.jpg")
            >>> keypoints = results[0].keypoints
            >>> xy = keypoints.xy
            >>> print(xy.shape)  # (N, K, 2)
            >>> print(xy[0])  # x, y coordinates of keypoints for first detection

        Notes:
            - The returned coordinates are in pixel units relative to the original image dimensions.
            - This property is cached after first access to improve performance on repeated access.
        """
        return self.data[..., :2]

    @cached_property
    def xyn(self) -> torch.Tensor | np.ndarray:
        """Return normalized coordinates (x, y) of keypoints relative to the original image size.

        Returns:
            (torch.Tensor | np.ndarray): A tensor or array of shape (N, K, 2) containing normalized keypoint
                coordinates, where N is the number of instances, K is the number of keypoints, and the last dimension
                contains [x, y] values in the range [0, 1].

        Examples:
            >>> keypoints = Keypoints(torch.rand(1, 17, 2), orig_shape=(480, 640))
            >>> normalized_kpts = keypoints.xyn
            >>> print(normalized_kpts.shape)
            torch.Size([1, 17, 2])
        """
        xy = self.xy.clone() if isinstance(self.xy, torch.Tensor) else np.copy(self.xy)
        xy[..., 0] /= self.orig_shape[1]
        xy[..., 1] /= self.orig_shape[0]
        return xy

    @cached_property
    def conf(self) -> torch.Tensor | np.ndarray | None:
        """Return confidence values for each keypoint.

        Returns:
            (torch.Tensor | np.ndarray | None): A tensor or array containing confidence scores for each keypoint if
                available, otherwise None. Shape is (num_detections, num_keypoints).

        Examples:
            >>> keypoints = Keypoints(torch.rand(1, 17, 3), orig_shape=(640, 640))  # 1 detection, 17 keypoints
            >>> conf = keypoints.conf
            >>> print(conf.shape)  # torch.Size([1, 17])
        """
        return self.data[..., 2] if self.has_visible else None


class Probs(BaseTensor):
    """A class for storing and manipulating classification probabilities.

    This class extends BaseTensor and provides methods for accessing and manipulating classification probabilities,
    including top-1 and top-5 predictions.

    Attributes:
        data (torch.Tensor | np.ndarray): The raw tensor or array containing classification probabilities.
        orig_shape (tuple[int, int] | None): The original image shape as (height, width). Not used in this class.
        top1 (int): Index of the class with the highest probability.
        top5 (list[int]): Indices of the top 5 classes by probability.
        top1conf (torch.Tensor | np.ndarray): Confidence score of the top 1 class.
        top5conf (torch.Tensor | np.ndarray): Confidence scores of the top 5 classes.

    Methods:
        cpu: Return a copy of the probabilities tensor on CPU memory.
        numpy: Return a copy of the probabilities tensor as a numpy array.
        cuda: Return a copy of the probabilities tensor on GPU memory.
        to: Return a copy of the probabilities tensor with specified device and dtype.

    Examples:
        >>> probs = torch.tensor([0.1, 0.3, 0.6])
        >>> p = Probs(probs)
        >>> print(p.top1)
        2
        >>> print(p.top5)
        [2, 1, 0]
        >>> print(p.top1conf)
        tensor(0.6000)
        >>> print(p.top5conf)
        tensor([0.6000, 0.3000, 0.1000])
    """

    def __init__(self, probs: torch.Tensor | np.ndarray, orig_shape: tuple[int, int] | None = None) -> None:
        """Initialize the Probs class with classification probabilities.

        This class stores and manages classification probabilities, providing easy access to top predictions and their
        confidences.

        Args:
            probs (torch.Tensor | np.ndarray): A 1D tensor or array of classification probabilities.
            orig_shape (tuple[int, int] | None): The original image shape as (height, width). Not used in this class but
                kept for consistency with other result classes.
        """
        super().__init__(probs, orig_shape)

    @cached_property
    def top1(self) -> int:
        """Return the index of the class with the highest probability.

        Returns:
            (int): Index of the class with the highest probability.

        Examples:
            >>> probs = Probs(torch.tensor([0.1, 0.3, 0.6]))
            >>> probs.top1
            2
        """
        return int(self.data.argmax())

    @cached_property
    def top5(self) -> list[int]:
        """Return the indices of the top 5 class probabilities.

        Returns:
            (list[int]): A list containing the indices of the top 5 class probabilities, sorted in descending order.

        Examples:
            >>> probs = Probs(torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5]))
            >>> print(probs.top5)
            [4, 3, 2, 1, 0]
        """
        return (-self.data).argsort(0)[:5].tolist()  # this way works with both torch and numpy.

    @cached_property
    def top1conf(self) -> torch.Tensor | np.ndarray:
        """Return the confidence score of the highest probability class.

        This property retrieves the confidence score (probability) of the class with the highest predicted probability
        from the classification results.

        Returns:
            (torch.Tensor | np.ndarray): A tensor containing the confidence score of the top 1 class.

        Examples:
            >>> results = model("image.jpg")  # classify an image
            >>> probs = results[0].probs  # get classification probabilities
            >>> top1_confidence = probs.top1conf  # get confidence of top 1 class
            >>> print(f"Top 1 class confidence: {top1_confidence.item():.4f}")
        """
        return self.data[self.top1]

    @cached_property
    def top5conf(self) -> torch.Tensor | np.ndarray:
        """Return confidence scores for the top 5 classification predictions.

        This property retrieves the confidence scores corresponding to the top 5 class probabilities predicted by the
        model. It provides a quick way to access the most likely class predictions along with their associated
        confidence levels.

        Returns:
            (torch.Tensor | np.ndarray): A tensor or array containing the confidence scores for the top 5 predicted
                classes, sorted in descending order of probability.

        Examples:
            >>> results = model("image.jpg")
            >>> probs = results[0].probs
            >>> top5_conf = probs.top5conf
            >>> print(top5_conf)  # Prints confidence scores for top 5 classes
        """
        return self.data[self.top5]


class OBB(BaseTensor):
    """A class for storing and manipulating Oriented Bounding Boxes (OBB).

    This class provides functionality to handle oriented bounding boxes, including conversion between different formats,
    normalization, and access to various properties of the boxes. It supports both tracking and non-tracking scenarios.

    Attributes:
        data (torch.Tensor): The raw OBB tensor containing box coordinates and associated data.
        orig_shape (tuple[int, int]): Original image size as (height, width).
        is_track (bool): Indicates whether tracking IDs are included in the box data.
        xywhr (torch.Tensor | np.ndarray): Boxes in [x_center, y_center, width, height, rotation] format.
        conf (torch.Tensor | np.ndarray): Confidence scores for each box.
        cls (torch.Tensor | np.ndarray): Class labels for each box.
        id (torch.Tensor | np.ndarray): Tracking IDs for each box, if available.
        xyxyxyxy (torch.Tensor | np.ndarray): Boxes in 8-point [x1, y1, x2, y2, x3, y3, x4, y4] format.
        xyxyxyxyn (torch.Tensor | np.ndarray): Normalized 8-point coordinates relative to orig_shape.
        xyxy (torch.Tensor | np.ndarray): Axis-aligned bounding boxes in [x1, y1, x2, y2] format.

    Methods:
        cpu: Return a copy of the OBB object with all tensors on CPU memory.
        numpy: Return a copy of the OBB object with all tensors as numpy arrays.
        cuda: Return a copy of the OBB object with all tensors on GPU memory.
        to: Return a copy of the OBB object with tensors on specified device and dtype.

    Examples:
        >>> boxes = torch.tensor([[100, 50, 150, 100, 0.5, 0.9, 0]])  # xywhr (rotation in radians), conf, cls
        >>> obb = OBB(boxes, orig_shape=(480, 640))
        >>> print(obb.xyxyxyxy)
        >>> print(obb.conf)
        >>> print(obb.cls)
    """

    def __init__(self, boxes: torch.Tensor | np.ndarray, orig_shape: tuple[int, int]) -> None:
        """Initialize an OBB (Oriented Bounding Box) instance with oriented bounding box data and original image shape.

        This class stores and manipulates Oriented Bounding Boxes (OBB) for object detection tasks. It provides various
        properties and methods to access and transform the OBB data.

        Args:
            boxes (torch.Tensor | np.ndarray): A tensor or numpy array containing the detection boxes, with shape
                (num_boxes, 7) or (num_boxes, 8). The last two columns contain confidence and class values. If present,
                the third last column contains track IDs, and the fifth column contains rotation.
            orig_shape (tuple[int, int]): Original image size, in the format (height, width).

        Raises:
            AssertionError: If the number of values per box is not 7 or 8.
        """
        if boxes.ndim == 1:
            boxes = boxes[None, :]
        n = boxes.shape[-1]
        assert n in {7, 8}, f"expected 7 or 8 values but got {n}"  # xywh, rotation, track_id, conf, cls
        super().__init__(boxes, orig_shape)
        self.is_track = n == 8
        self.orig_shape = orig_shape

    @property
    def xywhr(self) -> torch.Tensor | np.ndarray:
        """Return boxes in [x_center, y_center, width, height, rotation] format.

        Returns:
            (torch.Tensor | np.ndarray): A tensor or numpy array containing the oriented bounding boxes with format
                [x_center, y_center, width, height, rotation]. The shape is (N, 5) where N is the number of boxes.

        Examples:
            >>> results = model("image.jpg")
            >>> obb = results[0].obb
            >>> xywhr = obb.xywhr
            >>> print(xywhr.shape)
            torch.Size([3, 5])

        Notes:
            Predictions are not canonicalized to the long-edge convention that training labels use, so width may be
            smaller than height with the rotation measured from the short edge. Use `xyxyxyxy` when only the geometry
            matters, or `ops.xyxyxyxy2xywhr(obb.xyxyxyxy)` for the canonical form.
        """
        return self.data[:, :5]

    @property
    def conf(self) -> torch.Tensor | np.ndarray:
        """Return the confidence scores for Oriented Bounding Boxes (OBBs).

        This property retrieves the confidence values associated with each OBB detection. The confidence score
        represents the model's certainty in the detection.

        Returns:
            (torch.Tensor | np.ndarray): A tensor or numpy array of shape (N,) containing confidence scores for N
                detections, where each score is in the range [0, 1].

        Examples:
            >>> results = model("image.jpg")
            >>> obb_result = results[0].obb
            >>> confidence_scores = obb_result.conf
            >>> print(confidence_scores)
        """
        return self.data[:, -2]

    @property
    def cls(self) -> torch.Tensor | np.ndarray:
        """Return the class values of the oriented bounding boxes.

        Returns:
            (torch.Tensor | np.ndarray): A tensor or numpy array containing the class values for each oriented bounding
                box. The shape is (N,), where N is the number of boxes.

        Examples:
            >>> results = model("image.jpg")
            >>> result = results[0]
            >>> obb = result.obb
            >>> class_values = obb.cls
            >>> print(class_values)
        """
        return self.data[:, -1]

    @property
    def id(self) -> torch.Tensor | np.ndarray | None:
        """Return the tracking IDs of the oriented bounding boxes (if available).

        Returns:
            (torch.Tensor | np.ndarray | None): A tensor or numpy array containing the tracking IDs for each oriented
                bounding box. Returns None if tracking IDs are not available.

        Examples:
            >>> results = model.track("path/to/video.mp4")  # Run inference with tracking
            >>> for result in results:
            ...     if result.obb is not None:
            ...         track_ids = result.obb.id
            ...         if track_ids is not None:
            ...             print(f"Tracking IDs: {track_ids}")
        """
        return self.data[:, -3] if self.is_track else None

    @cached_property
    def xyxyxyxy(self) -> torch.Tensor | np.ndarray:
        """Convert OBB format to 8-point (xyxyxyxy) coordinate format for rotated bounding boxes.

        Returns:
            (torch.Tensor | np.ndarray): Rotated bounding boxes in xyxyxyxy format with shape (N, 4, 2), where N is the
                number of boxes. The 4 points (x, y) are wound counter-clockwise as rendered, starting from the corner
                at +w/2, +h/2 in the box frame, so which image corner comes first follows the rotation.

        Examples:
            >>> obb = OBB(torch.tensor([[100, 100, 50, 30, 0.5, 0.9, 0]]), orig_shape=(640, 640))
            >>> xyxyxyxy = obb.xyxyxyxy
            >>> print(xyxyxyxy.shape)
            torch.Size([1, 4, 2])
        """
        return ops.xywhr2xyxyxyxy(self.xywhr)

    @cached_property
    def xyxyxyxyn(self) -> torch.Tensor | np.ndarray:
        """Convert rotated bounding boxes to normalized xyxyxyxy format.

        Returns:
            (torch.Tensor | np.ndarray): Normalized rotated bounding boxes in xyxyxyxy format with shape (N, 4, 2),
                where N is the number of boxes. Each box is represented by 4 points (x, y), normalized relative to the
                original image dimensions.

        Examples:
            >>> obb = OBB(torch.rand(10, 7), orig_shape=(640, 480))  # 10 random OBBs
            >>> normalized_boxes = obb.xyxyxyxyn
            >>> print(normalized_boxes.shape)
            torch.Size([10, 4, 2])
        """
        xyxyxyxyn = self.xyxyxyxy.clone() if isinstance(self.xyxyxyxy, torch.Tensor) else np.copy(self.xyxyxyxy)
        xyxyxyxyn[..., 0] /= self.orig_shape[1]
        xyxyxyxyn[..., 1] /= self.orig_shape[0]
        return xyxyxyxyn

    @cached_property
    def xyxy(self) -> torch.Tensor | np.ndarray:
        """Convert oriented bounding boxes (OBB) to axis-aligned bounding boxes in xyxy format.

        This property calculates the minimal enclosing rectangle for each oriented bounding box and returns it in xyxy
        format (x1, y1, x2, y2). This is useful for operations that require axis-aligned bounding boxes, such as IoU
        calculation with non-rotated boxes.

        Returns:
            (torch.Tensor | np.ndarray): Axis-aligned bounding boxes in xyxy format with shape (N, 4), where N is the
                number of boxes. Each row contains [x1, y1, x2, y2] coordinates.

        Examples:
            >>> import torch
            >>> from ultralytics import YOLO
            >>> model = YOLO("yolo26n-obb.pt")
            >>> results = model("path/to/image.jpg")
            >>> for result in results:
            ...     obb = result.obb
            ...     if obb is not None:
            ...         xyxy_boxes = obb.xyxy
            ...         print(xyxy_boxes.shape)  # (N, 4)

        Notes:
            - This method approximates the OBB by its minimal enclosing rectangle.
            - The returned format is compatible with standard object detection metrics and visualization tools.
            - The property uses caching to improve performance for repeated access.
        """
        c = self.xyxyxyxy
        if isinstance(c, torch.Tensor):
            return torch.cat((c.amin(1), c.amax(1)), -1) if len(c) else c.new_zeros(0, 4)  # PyTorch<1.9 safe
        return np.concatenate((c.min(1), c.max(1)), -1)


class Boxes3D(SimpleClass):
    """3D bounding box container for stereo 3D detection results.

    Stores a list of Box3D dataclass objects (not tensors). The cpu/numpy/cuda/to methods are no-ops returning shallow
    copies, for API compatibility with Results._apply().

    Attributes:
        data (list[Box3D]): List of 3D bounding box objects.
        orig_shape (tuple[int, int]): Original image dimensions (height, width).
    """

    def __init__(self, boxes: list, orig_shape: tuple[int, int]) -> None:
        """Initialize Boxes3D with a list of Box3D objects and original image shape."""
        if not isinstance(boxes, list):
            raise TypeError(f"boxes must be a list, got {type(boxes)}")
        self.data = boxes
        self.orig_shape = orig_shape

    def __len__(self) -> int:
        """Return the number of 3D bounding boxes."""
        return len(self.data)

    def __getitem__(self, idx):
        """Return a Box3D object (int index) or new Boxes3D (slice)."""
        result = self.data[idx]
        if isinstance(result, list):
            return Boxes3D(result, self.orig_shape)
        return result

    def __iter__(self):
        """Iterate over Box3D objects."""
        return iter(self.data)

    def tolist(self) -> list:
        """Return the list of Box3D objects."""
        return self.data

    def _aggregate(self, attr, shape=(0,)):
        """Aggregate a numeric attribute from all boxes into a numpy array."""
        if not self.data:
            return np.empty(shape, dtype=np.float32)
        return np.array([getattr(box, attr) for box in self.data], dtype=np.float32)

    def _aggregate_optional(self, attr):
        """Aggregate an optional attribute, filtering None values."""
        if not self.data:
            return np.empty((0,), dtype=np.float32)
        vals = [getattr(box, attr) for box in self.data if getattr(box, attr) is not None]
        return np.array(vals, dtype=np.float32) if vals else np.empty((0,), dtype=np.float32)

    @property
    def center_3d(self) -> np.ndarray:
        """3D center positions [N, 3]."""
        return self._aggregate("center_3d", shape=(0, 3))

    @property
    def dimensions(self) -> np.ndarray:
        """Object dimensions [N, 3]."""
        return self._aggregate("dimensions", shape=(0, 3))

    @property
    def orientation(self) -> np.ndarray:
        """Orientation angles [N]."""
        return self._aggregate("orientation")

    @property
    def class_label(self) -> list:
        """Class names for all boxes."""
        return [box.class_label for box in self.data]

    @property
    def class_id(self) -> np.ndarray:
        """Class IDs [N]."""
        if not self.data:
            return np.empty((0,), dtype=np.float32)
        return np.array([float(box.class_id) for box in self.data], dtype=np.float32)

    @property
    def confidence(self) -> np.ndarray:
        """Confidence scores [N]."""
        return self._aggregate("confidence")

    @property
    def truncated(self) -> np.ndarray:
        """Truncation levels [N], filtering None values."""
        return self._aggregate_optional("truncated")

    @property
    def occluded(self) -> np.ndarray:
        """Occlusion levels [N], filtering None values."""
        return self._aggregate_optional("occluded")

    # Device-transfer no-ops for API compatibility with Results._apply()
    def cpu(self):
        """Return a shallow copy (no-op, data is not on GPU)."""
        return self.__class__(self.data.copy(), self.orig_shape)

    def numpy(self):
        """Return a shallow copy (no-op, data is already Python objects)."""
        return self.__class__(self.data.copy(), self.orig_shape)

    def cuda(self):
        """Return a shallow copy (no-op, data is not a tensor)."""
        return self.__class__(self.data.copy(), self.orig_shape)

    def to(self, *args, **kwargs):
        """Return a shallow copy (no-op, data is not a tensor)."""
        return self.__class__(self.data.copy(), self.orig_shape)
