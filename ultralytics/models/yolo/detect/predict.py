# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from functools import lru_cache, reduce
from math import gcd

import torch
import torch.nn.functional as F

from ultralytics.engine.predictor import BasePredictor
from ultralytics.engine.results import OBB, Boxes, Results
from ultralytics.utils import nms, ops


@lru_cache(maxsize=32)
def _spatial_grid_parameters(
    device: torch.device, shape: torch.Size, orig_shape: tuple[int, int], fh: int, fw: int
) -> tuple:
    """Cache per-shape grid constants for native appearance sampling during inference."""
    h, w = shape
    oh, ow = orig_shape
    top, left, height, width = ops.letterbox_span(shape, orig_shape)
    parameters = torch.tensor(
        (
            (0.25, 0.25),
            (0.75, 0.25),
            (0.25, 0.75),
            (0.75, 0.75),
            (2 * width / (w * ow), 2 * height / (h * oh)),
            (2 * left / w - 1, 2 * top / h - 1),
            (1 / fw - 1, 1 / fh - 1),
            (1 - 1 / fw, 1 - 1 / fh),
        ),
        dtype=torch.float32,
        device=device,
    )
    return parameters[:4], parameters[4], parameters[5], parameters[6], parameters[7]


class DetectionPredictor(BasePredictor):
    """A class extending the BasePredictor class for prediction based on a detection model.

    This predictor specializes in object detection tasks, processing model outputs into meaningful detection results
    with bounding boxes and class predictions.

    Attributes:
        args (namespace): Configuration arguments for the predictor.
        model (nn.Module): The detection model used for inference.
        batch (list): Batch of images and metadata for processing.

    Methods:
        postprocess: Process raw model predictions into detection results.
        construct_results: Build Results objects from processed predictions.
        construct_result: Create a single Result object from a prediction.
        get_obj_feats: Extract object features from the feature maps.

    Examples:
        >>> from ultralytics.utils import ASSETS
        >>> from ultralytics.models.yolo.detect import DetectionPredictor
        >>> args = dict(model="yolo26n.pt", source=ASSETS)
        >>> predictor = DetectionPredictor(overrides=args)
        >>> predictor.predict_cli()
    """

    def postprocess(self, preds, img, orig_imgs, **kwargs):
        """Post-process predictions and return a list of Results objects.

        This method applies non-maximum suppression to raw model predictions and prepares them for visualization and
        further analysis.

        Args:
            preds (torch.Tensor): Raw predictions from the model.
            img (torch.Tensor): Processed input image tensor in model input format.
            orig_imgs (torch.Tensor | list): Original input images before preprocessing.
            **kwargs (Any): Additional keyword arguments. An optional `iou` overrides `self.args.iou` for NMS, and the
                remaining arguments (e.g. `protos`) are forwarded to `construct_results`.

        Returns:
            (list[Results]): List of Results objects containing the post-processed predictions.

        Examples:
            >>> predictor = DetectionPredictor(overrides=dict(model="yolo26n.pt"))
            >>> results = predictor("path/to/image.jpg")
            >>> processed_results = predictor.postprocess(preds, img, orig_imgs)
        """
        feats = getattr(self, "_feats", None)
        spatial = isinstance(feats, torch.Tensor)
        save_feats = feats is not None and not spatial
        confidence, classes = self.args.conf, self.args.classes
        candidates = None
        trackers = getattr(self, "trackers", ()) if self.args.mode == "track" and self.args.task == "detect" else ()
        if trackers and hasattr(tracker := trackers[0], "recovery_floor"):
            # The tracker reads its scene from every class and applies `classes` itself, unless NMS is class-agnostic or
            # tiles are merged under one max_det.
            if not (self.args.agnostic_nms or self.args.tile):
                classes, candidates = None, []
            # Keep the scene statistics independent of the confidence required to start or report a track.
            confidence = min(confidence, tracker.recovery_floor)
        iou = kwargs.pop("iou", self.args.iou)
        preds = nms.non_max_suppression(
            preds,
            confidence,
            iou,
            classes,
            self.args.agnostic_nms,
            max_det=self.args.max_det if classes is self.args.classes else 1 << 30,
            nc=0 if self.args.task == "detect" else len(self.model.names),
            end2end=getattr(self.model, "end2end", False),
            rotated=self.args.task == "obb",
            return_idxs=save_feats,
            candidates=candidates,
        )
        if classes is not self.args.classes and max(map(len, preds)) > self.args.max_det:  # cap as filtered NMS does
            for i, p in enumerate(preds):
                m = (p[:, 5:6] == p.new_tensor(self.args.classes)).any(1)
                preds[i] = p[~m | (m.cumsum(0) <= self.args.max_det)]

        orig_imgs = self._orig_images(orig_imgs)

        if save_feats:
            obj_feats = self.get_obj_feats(self._feats, preds[1])
            preds = preds[0]

        results = self.construct_results(preds, img, orig_imgs, **kwargs)

        if candidates:
            for r, raw in zip(results, candidates):
                if len(r) and (iou > 0.5 or len(r) < len(raw)):
                    r._candidates = raw, img.shape[-2:]
        if spatial:  # Consume this batch before tile merging.
            self._feats = None
            obj_feats = [
                self._spatial_features(fmap, r.obb if r.obb is not None else r.boxes, img.shape[-2:])
                for fmap, r in zip(feats, results)
            ]
        if spatial or save_feats:
            for r, f in zip(results, obj_feats):
                if save_feats and (keep := vars(r).pop("_mask_keep", None)) is not None:
                    f = f[keep]
                r.feats = f

        return results

    @staticmethod
    def _sample_grid(
        fmap: torch.Tensor, boxes: Boxes | OBB, shape: torch.Size, points: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Sample a feature map at box-relative points with border clamping across all devices."""
        c, fh, fw = fmap.shape
        quarters, scale, offset, lo, hi = _spatial_grid_parameters(fmap.device, shape, boxes.orig_shape, fh, fw)
        pts = quarters if points is None else points
        if isinstance(boxes, OBB):
            corners = boxes.xyxyxyxy.float()
            xy = (
                corners[:, :1]
                + (corners[:, 1:2] - corners[:, :1]) * pts[:, :1]
                + (corners[:, 3:4] - corners[:, :1]) * pts[:, 1:]
            )
        else:
            xyxy = boxes.xyxy.float()
            xy = torch.lerp(xyxy[:, None, :2], xyxy[:, None, 2:], pts)
        # Clamp to feature-cell centers for border sampling on all devices, including MPS.
        grid = torch.minimum(torch.maximum(xy * scale + offset, lo), hi)
        if fmap.device.type == "cpu":  # CPU grid_sample requires float32 on older PyTorch versions.
            fmap = fmap.float()
        # Split wide CUDA feature maps across the batch axis so grid_sample parallelizes across SMs.
        g = c // 4 if fmap.device.type == "cuda" and c >= 64 and c % 4 == 0 else 1
        samples = F.grid_sample(
            fmap.reshape(g, c // g, fh, fw), grid[None].to(fmap.dtype).expand(g, -1, -1, -1), align_corners=False
        )
        return samples.reshape(c, len(boxes), len(pts)).float()

    @staticmethod
    def _spatial_features(fmap: torch.Tensor, boxes: Boxes | OBB, shape: torch.Size) -> torch.Tensor:
        """Sample four quadrant centers on the finest detection map and pool each point's normalized channels."""
        c = fmap.shape[0]
        if not len(boxes):
            return fmap.new_empty((0, 64 if c % 16 == 0 else 4 * c), dtype=torch.float32)
        pts = F.normalize(DetectionPredictor._sample_grid(fmap, boxes, shape), dim=0)
        if c % 16 == 0:
            return pts.reshape(16, c // 16, len(boxes), 4).mean(1).permute(1, 2, 0).reshape(len(boxes), 64)
        return pts.permute(1, 2, 0).flatten(1)

    @staticmethod
    def get_obj_feats(feat_maps, idxs):
        """Extract per-object features from the feature maps.

        Args:
            feat_maps (list[torch.Tensor]): Feature maps with shape (B, C, H, W) from the model's detection levels.
            idxs (list[torch.Tensor]): Indices of the kept detections for each image, as returned by NMS.

        Returns:
            (list[torch.Tensor]): Object feature tensors for each image, including empty tensors without detections.
        """
        s = reduce(gcd, (x.shape[1] for x in feat_maps))  # longest vector length that divides all channels
        obj_feats = torch.cat(
            [x.permute(0, 2, 3, 1).reshape(x.shape[0], -1, s, x.shape[1] // s).mean(dim=-1) for x in feat_maps], dim=1
        )  # mean reduce all vectors to same length
        return [feats[idx] for feats, idx in zip(obj_feats, idxs)]  # for each img in batch

    def construct_results(self, preds, img, orig_imgs):
        """Construct a list of Results objects from model predictions.

        Args:
            preds (list[torch.Tensor]): List of predicted bounding boxes and scores for each image.
            img (torch.Tensor): Batch of preprocessed images used for inference.
            orig_imgs (list[np.ndarray]): List of original images before preprocessing.

        Returns:
            (list[Results]): List of Results objects containing detection information for each image.
        """
        return [
            self.construct_result(pred, img, orig_img, img_path)
            for pred, orig_img, img_path in zip(preds, orig_imgs, self.batch[0])
        ]

    def construct_result(self, pred, img, orig_img, img_path):
        """Construct a single Results object from one image prediction.

        Args:
            pred (torch.Tensor): Predicted boxes and scores with shape (N, 6) where N is the number of detections.
            img (torch.Tensor): Preprocessed image tensor used for inference.
            orig_img (np.ndarray): Original image before preprocessing.
            img_path (str): Path to the original image file.

        Returns:
            (Results): Results object containing the original image, image path, class names, and scaled bounding boxes.
        """
        ops.scale_boxes(img.shape[2:], pred[:, :4], orig_img.shape)
        return Results(orig_img, path=img_path, names=self.model.names, boxes=pred[:, :6])
