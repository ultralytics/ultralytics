# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Shared ReID encoder used by BoT-SORT, Deep OC-SORT, and TrackTrack.

* `.pt` YOLO checkpoints — loaded via `YOLO()`; embeddings are pulled from the second-to-last
layer through the predictor's `embed=[...]` argument (works with classification and ReID
backbones).
* Compatible exported models (`.torchscript`, `.onnx`, `.engine`, OpenVINO model directories, …) —
loaded via `AutoBackend`; the model is expected to output the embedding tensor directly.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch

from ultralytics.nn.autobackend import AutoBackend
from ultralytics.utils.torch_utils import smart_inference_mode

REID_ASSETS = frozenset(f"yolo26{k}-reid.onnx" for k in "nsmlx")


class ReID:
    """ReID encoder. Routes `.pt` to the YOLO predictor path; everything else to `AutoBackend`."""

    @smart_inference_mode(False)
    def __init__(self, model: str, imgsz: int = 224, device: str | torch.device | None = None, fp16: bool = False):
        """Initialize encoder for re-identification.

        Args:
            model (str): Path to a ReID model. `.pt` runs through the YOLO predictor (embed-layer extraction); other
                extensions go through `AutoBackend`.
            imgsz (int): Square crop size on the AutoBackend path when the input shape is dynamic or unavailable. Static
                ONNX height and width override it, including rectangular inputs. A static height also sets the fallback
                width when width is dynamic; a static width overrides only the width.
            device (str | torch.device | None): Inference device; defaults to CUDA if available.
            fp16 (bool): Request half precision on the AutoBackend path when the backend supports it. Ignored for `.pt`
                models; models exported with FP16 inputs run in half precision regardless.
        """
        self.imgsz = (imgsz, imgsz)
        self.batch_size = None
        self.device = (
            torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.is_pt = str(model).endswith(".pt")

        if self.is_pt:
            from ultralytics import YOLO

            self.model = YOLO(model)
            # Set up the embedding predictor that __call__ reuses for crops.
            self.model.embed(np.zeros((32, 32, 3), dtype=np.uint8), device=self.device, verbose=False, save=False)
            self.fp16 = False
        else:
            from pathlib import Path

            if Path(str(model)).name in REID_ASSETS:
                from ultralytics.utils.downloads import attempt_download_asset

                model = attempt_download_asset(str(model))
            self.model = AutoBackend(str(model), device=self.device, fp16=fp16, verbose=False)
            self.fp16 = self.model.fp16

            # Get model's input size for a fixed batch and crop size or detect dynamic batch and crop sizes.
            session = getattr(self.model, "session", None)
            shape = session.get_inputs()[0].shape if session is not None else ()
            if len(shape) == 4:
                if isinstance(shape[0], int) and shape[0] > 0:
                    self.batch_size = shape[0]
                if isinstance(shape[2], int) and shape[2] > 0:
                    self.imgsz = (shape[2], shape[2])
                if isinstance(shape[3], int) and shape[3] > 0:
                    self.imgsz = (self.imgsz[0], shape[3])

    @staticmethod
    def _crop_detections(img: np.ndarray, dets: np.ndarray) -> list[np.ndarray]:
        """Crop detection regions from image, matching `save_one_box(gain=1.02, pad=10)`.

        Args:
            img (np.ndarray): BGR image.
            dets (np.ndarray): Detections in xywh format (first 4 columns used).

        Returns:
            (list[np.ndarray]): Cropped BGR image patches, converted to RGB by both inference paths.
        """
        h, w = img.shape[:2]
        b = np.asarray(dets[:, :4], dtype=np.float32)
        hw = (b[:, 2] * 1.02 + 10.0) * 0.5
        hh = (b[:, 3] * 1.02 + 10.0) * 0.5
        x1 = np.clip(b[:, 0] - hw, 0, w).astype(np.int64)
        y1 = np.clip(b[:, 1] - hh, 0, h).astype(np.int64)
        x2 = np.clip(b[:, 0] + hw, 0, w).astype(np.int64)
        y2 = np.clip(b[:, 1] + hh, 0, h).astype(np.int64)
        return [img[int(y1i) : int(y2i), int(x1i) : int(x2i)] for x1i, y1i, x2i, y2i in zip(x1, y1, x2, y2)]

    def _crops_to_tensor(self, crops: list[np.ndarray]) -> torch.Tensor:
        """Stack a list of valid image crops into a normalized BCHW float tensor at self.imgsz."""
        ih, iw = self.imgsz
        arr = np.empty((len(crops), ih, iw, 3), dtype=np.uint8)
        for i, c in enumerate(crops):
            if c.ndim == 2 or c.shape[2] == 1:
                c = cv2.cvtColor(c, cv2.COLOR_GRAY2BGR)
            elif c.shape[2] == 2:
                c = np.dstack((c, np.zeros_like(c[..., :1])))
            elif c.shape[2] > 3:
                c = c[..., :3]
            arr[i] = cv2.resize(c, (iw, ih), dst=arr[i], interpolation=cv2.INTER_LINEAR)
        batch = torch.from_numpy(arr).to(self.device).permute(0, 3, 1, 2).flip(1)
        return (
            batch.to(dtype=torch.half if self.fp16 else torch.float32, memory_format=torch.contiguous_format)
            .contiguous()
            .div_(255.0)
        )

    @torch.no_grad()
    def __call__(self, img: np.ndarray, dets: np.ndarray) -> list[np.ndarray | None]:
        """Extract embeddings for detected objects.

        Args:
            img (np.ndarray): BGR image containing the detections.
            dets (np.ndarray): Detections in xywh format (first 4 columns used).

        Returns:
            (list[np.ndarray | None]): One embedding per detection, or None where the crop is empty.
        """
        crops = self._crop_detections(img, dets)
        valid = [bool(c.size) for c in crops]
        valid_crops = [crop for crop, keep in zip(crops, valid) if keep]
        if not valid_crops:
            return [None] * len(crops)

        if self.is_pt:
            feats = self.model.predictor(valid_crops)
            if len(feats) != len(valid_crops) and feats[0].shape[0] == len(valid_crops):
                feats = feats[0]  # batched prediction with non-PyTorch backend
        else:
            batch = self._crops_to_tensor(valid_crops)
            bs, n = self.batch_size, batch.shape[0]
            if bs is None or n == bs:
                feats = self.model(batch)
            else:  # fixed-batch model (e.g. static ONNX): run in chunks of bs, padding the last partial chunk
                outs = []
                for s in range(0, n, bs):
                    chunk = batch[s : s + bs]
                    if chunk.shape[0] < bs:
                        chunk = torch.cat([chunk, chunk[-1:].expand(bs - chunk.shape[0], *chunk.shape[1:])], 0)
                    outs.append(self.model(chunk).clone())  # IO binding reuses output buffers
                feats = torch.cat(outs, 0)[:n]

        valid_feats = iter(feats.cpu().numpy() if isinstance(feats, torch.Tensor) else (f.cpu().numpy() for f in feats))
        return [next(valid_feats) if keep else None for keep in valid]


def build_encoder(with_reid: bool, model: str | None, device: str | torch.device | None = None):
    """Return a ReID encoder, the native-features pass-through, or None.

    Args:
        with_reid (bool): Whether ReID is enabled at all.
        model (str | None): `"auto"` returns a callable that converts pre-extracted backbone features to numpy arrays;
            any other value loads a `ReID` model from that path. Ignored when `with_reid` is False.
        device (str | torch.device | None): Inference device for the ReID model; defaults to CUDA if available.

    Returns:
        (Callable | None): A `(img, dets) -> list[np.ndarray | None]` encoder, or None when ReID is disabled.
    """
    if not with_reid:
        return None
    if model == "auto":

        def _auto_encoder(feats, _dets):
            if isinstance(feats, np.ndarray):
                return list(feats)
            return list(feats.cpu().numpy()) if isinstance(feats, torch.Tensor) else [f.cpu().numpy() for f in feats]

        return _auto_encoder
    return ReID(model, device=device)


def smooth_feature(
    feat: np.ndarray, smooth: np.ndarray | None, alpha: float
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """L2-normalize `feat` and blend it into `smooth` via exponential moving average.

    Args:
        feat (np.ndarray): New (un-normalized) appearance feature.
        smooth (np.ndarray | None): Current smoothed feature, or None on the first update.
        alpha (float): EMA weight on the existing `smooth` (``1.0`` keeps it unchanged).

    Returns:
        curr (np.ndarray | None): The normalized float32 feature, or None when `feat` has zero norm.
        smooth (np.ndarray | None): The updated, normalized float32 feature.
    """
    feat = np.asarray(feat, dtype=np.float32)  # the stored state is float32 whatever dtype the ReID backend returned
    norm = np.linalg.norm(feat)
    if norm < 1e-12:  # zero-norm feature has no appearance info; signal the caller to keep its current features
        return None, smooth
    feat = feat / norm
    if smooth is None:
        return feat, feat.copy()
    smooth = alpha * smooth + (1 - alpha) * feat
    return feat, smooth / np.linalg.norm(smooth)
