# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import os
import threading
import uuid
import warnings
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import torch
from PIL import Image

from ultralytics.data.loaders import LoadPilAndNumpy
from ultralytics.nn.backends.base import BaseBackend
from ultralytics.solutions.solutions import BaseSolution, SolutionAnnotator, SolutionResults
from ultralytics.utils import checks, ops
from ultralytics.utils.checks import check_python, check_requirements, check_tensorrt, rocm_is_available
from ultralytics.utils.downloads import attempt_download_asset
from ultralytics.utils.plotting import _obb_crops
from ultralytics.utils.torch_utils import select_device


class TextRecognizer:
    """Read BGR line crops in width-sorted batches with PP-OCRv6 on ONNX Runtime, OpenVINO or TensorRT.

    Examples:
        >>> recognize = TextRecognizer()
        >>> text, confidence = recognize([crop])[0]
        >>> recognize = TextRecognizer(device=0, engine=True)  # FP16 TensorRT on NVIDIA GPUs
    """

    MODEL = "PP-OCRv6_medium_rec.onnx"
    input_size = (3200, 48)  # maximum width and fixed height of a recognition batch

    def __init__(self, model: str = MODEL, device: str | int | None = None, engine: bool | Literal["openvino"] = False):
        """Load the recognizer on the NVIDIA GPU `device` when available, else on CPU, with its embedded character set.

        Use `engine="openvino"` to read the ONNX model directly on CPU. With `engine=True` on an NVIDIA GPU
        it runs as an FP16 TensorRT engine, built once per TensorRT version and GPU
        architecture and cached next to the ONNX model. A `.engine` `model` loads that engine as is.
        """
        if engine == "openvino" or (device is None and not torch.cuda.is_available()):
            device = "cpu"
        device = select_device(device, verbose=False)
        cuda = getattr(device, "type", "cpu") == "cuda" and not rocm_is_available()  # others, AMD too, read on CPU
        model = str(attempt_download_asset(model))
        if model.endswith(".engine") and not cuda:
            raise ValueError(f"TensorRT engine '{model}' needs an NVIDIA CUDA device, not device={device}.")
        self.session = None
        if engine == "openvino":
            from ultralytics.nn.backends.openvino import OpenVINOBackend

            self.backend = OpenVINOBackend(model, device)
        elif cuda and (engine or model.endswith(".engine")):
            self.backend = self.load_engine(model, device)
        else:
            if cuda:  # CUDA passes results to torch via DLPack, available from ONNX Runtime 1.26
                check_python("3.11")
                builds = (checks.ONNXRUNTIME_CUDA, "onnxruntime-gpu", "onnxruntime-windowsml")
                check_requirements([tuple(f"{b}{',' * ('<' in b)}>=1.26.0" for b in builds)])
            else:  # PP-OCRv6 uses ONNX opset 17
                check_requirements([tuple(f"{b}>=1.12.0" for b in checks.ONNXRUNTIME_BUILDS)])
            from ultralytics.nn.backends.onnx import ONNXBackend

            # Heuristic cuDNN algorithms: the default exhaustive search re-benchmarks every new width and batch
            options = {"cudnn_conv_algo_search": "HEURISTIC"}
            self.backend = ONNXBackend(model, device if cuda else torch.device("cpu"), cuda_options=options)
            # Concurrent reads with per-call IO bindings; character probabilities stay on the recognizer's device
            self.session = self.backend.session
            self.output = self.backend.output_names[0], self.backend.device.type, self.backend.device.index or 0
        self.lock = nullcontext() if self.session else threading.Lock()  # OpenVINO and TensorRT reuse output buffers
        # Shorter batches save CPU work on PP-OCRv6. CUDA benefits from reusing the standard input shape.
        self.min_width = 192 if not cuda and Path(model).name == self.MODEL else 320
        alphabet = self.backend.metadata["character"]
        self.characters = ["", *alphabet.split("\n"), " "]  # CTC alphabet: blank, the model's characters, then space

    @staticmethod
    def load_engine(model: str, device: torch.device):
        """Load the TensorRT engine for ONNX `model` on `device`, building it on first use for this TensorRT and GPU."""
        check_tensorrt()
        import tensorrt as trt

        from ultralytics.nn.backends.tensorrt import TensorRTBackend

        sm = "".join(map(str, torch.cuda.get_device_capability(device)))
        f = Path(model).with_name(f"{Path(model).stem}-trt{trt.__version__}-sm{sm}.engine")
        f = Path(model) if model.endswith(".engine") else f
        if not f.exists():  # dynamic batches of up to 8 words, 48 px high and up to 3200 px wide
            check_requirements(["onnx>=1.12.0,<2.0.0", "onnxconverter-common"])
            import onnx
            from onnxconverter_common import float16

            from ultralytics.utils.export.engine import onnx2engine

            tmp = f.with_suffix(f".{uuid.uuid4().hex}.tmp")  # concurrent builders, even in other containers
            # FP16 weights, which TensorRT builds as typed: the same reads ~40% faster than FP32, with no ModelOpt
            onnx_model, fp16 = onnx.load(model), tmp.with_suffix(".onnx")
            try:
                with warnings.catch_warnings():  # one warning per tiny weight clamped to the FP16 range
                    warnings.simplefilter("ignore")
                    onnx.save(float16.convert_float_to_float16(onnx_model, keep_io_types=True), fp16)
                metadata = {p.key: p.value for p in onnx_model.metadata_props}
                onnx2engine(str(fp16), tmp, dynamic=True, shape=(8, 3, 48, 1600), metadata=metadata)
            finally:
                fp16.unlink(missing_ok=True)
            os.replace(tmp, f)
        return TensorRTBackend(f, device)

    def __call__(self, crops: list[np.ndarray], batch: int = 8) -> list[tuple[str, float]]:
        """Read crops 48 px high, right-padded to the batch width, returning text and confidence.

        Width-sorted batches of 8 keep padding close to each line's own width: batches of 32 merged words on a dense
        page.
        """
        max_width, height = self.input_size
        tall = dict.fromkeys(i for i, crop in enumerate(crops) if crop.shape[0] >= 1.5 * crop.shape[1])
        reads, group = [("", 0.0)] * len(crops), range(len(crops))
        io = self.session and self.session.io_binding()
        for upright in False, True:  # tall crops sideways, then upright where that read one character or none
            lines = {}
            for i in group:
                crop = cv2.rotate(crops[i], cv2.ROTATE_90_COUNTERCLOCKWISE) if i in tall and not upright else crops[i]
                width = min(max_width, max(1, round(height * crop.shape[1] / crop.shape[0])))
                lines[i] = crop, width
            order = sorted(lines, key=lambda i: lines[i][1])
            for start in range(0, len(order), batch):
                indices = order[start : start + batch]
                x = np.zeros((len(indices), 3, height, max(self.min_width, lines[indices[-1]][1])), np.float32)
                for j, i in enumerate(indices):
                    crop, width = lines[i]
                    if crop.shape[:2] != (height, width):
                        crop = cv2.resize(crop, (width, height))
                    x[j, :, :, :width] = crop.transpose(2, 0, 1) / 127.5 - 1
                with self.lock:  # OpenVINO and TensorRT reuse a single request or execution context
                    if io is not None:
                        io.bind_cpu_input("x", x)
                        io.bind_output(*self.output)
                        self.session.run_with_iobinding(io)
                        value = io.get_outputs()[0]
                        probs = torch.from_dlpack(value) if self.backend.device.type == "cuda" else value.numpy()
                    elif self.backend.device.type == "cpu":
                        probs = self.backend(torch.from_numpy(x), share_outputs=True)[0]
                    else:
                        with torch.cuda.device(self.backend.device):  # from any thread, on the engine's GPU
                            probs = self.backend(torch.from_numpy(x).to(self.backend.device))[0]
                    if self.backend.device.type == "cuda":
                        best = probs.max(-1)
                        scores, ids = best.values.cpu().numpy(), best.indices.cpu().numpy()
                    else:  # CPU argmax over the 18k-character alphabet
                        ids = probs.argmax(-1)
                        scores = np.take_along_axis(probs, ids[..., None], -1)[..., 0]
                keep = ids != 0  # CTC: drop blanks and repeats
                keep[:, 1:] &= ids[:, 1:] != ids[:, :-1]
                for i, score, chars, valid in zip(indices, scores, ids, keep):
                    if valid.any():  # an empty upright read keeps the sideways one
                        reads[i] = "".join(self.characters[c] for c in chars[valid]), float(score[valid].mean())
            group = [i for i in tall if len(reads[i][0]) <= 1]  # a narrow upright I reads as one character sideways
        return reads


class OCR(BaseSolution):
    """Detect words with a YOLO text detector, then read and order them at any page rotation.

    Examples:
        >>> ocr = OCR()
        >>> result = ocr(im0)
        >>> print(result.texts)
    """

    class _Profile(ops.Profile, threading.local):
        """Keep both timers on the calling thread while detection and recognition overlap across pages."""

    def __init__(self, **kwargs: Any) -> None:
        """Initialize OCR with a YOLO text detector and the PP-OCRv6 recognizer or a custom crop-recognition callable."""
        kwargs["tracker"] = None
        model = kwargs.setdefault("model", "yolo26m-text.pt")
        kwargs.setdefault("imgsz", 1600 if Path(str(model)).name == "yolo26m-text.pt" else 1280)
        super().__init__(**kwargs)
        detector = self.model.model
        meta = (
            BaseBackend.read_metadata(detector) if isinstance(detector, (str, Path)) else getattr(detector, "yaml", {})
        )
        channels = int(meta.get("channels", 3))
        self.input_channels = {1: 3, 2: 4}.get(channels, channels)  # keep color for reading with a grayscale detector
        self._detect_lock = threading.Lock()
        recognizer = self.CFG["recognizer"]
        if isinstance(recognizer, str):  # PaddleOCR model name, e.g. 'korean_PP-OCRv5_mobile_rec'
            if recognizer in {"paddleocr", "openvino", "tensorrt"}:
                engine = "openvino" if recognizer == "openvino" else recognizer == "tensorrt"
                self.recognize = TextRecognizer(device=self.CFG["device"], engine=engine)
            else:
                self.recognize = TextRecognizer(f"{recognizer}.onnx", self.CFG["device"])
        elif isinstance(recognizer, TextRecognizer):
            self.recognize = recognizer
        elif callable(recognizer):
            self.recognize = lambda crops: [(text, float(confidence)) for text, confidence in map(recognizer, crops)]
        else:
            raise TypeError("recognizer must be a backend or PaddleOCR model name, or a callable reading a BGR crop.")

    @staticmethod
    def lines(polygons: np.ndarray) -> list[list[int]]:
        """Group words by approximate baseline, splitting lines at gaps wider than 1.25 text heights."""
        if not len(polygons):
            return []
        xs, ys = np.asarray(polygons).transpose(2, 0, 1)
        left, right = xs.min(1), xs.max(1)
        heights = np.ptp(ys, axis=1)
        baselines = ys.mean(1) + 0.25 * heights  # leave room for descenders below the baseline
        bands = []  # [mean baseline, max height, indices] per band
        for i in np.lexsort((left, baselines)).tolist():
            y, h = float(baselines[i]), float(heights[i])
            if bands and abs(y - bands[-1][0]) <= max(min(h, bands[-1][1]), 1.0) * 0.55:
                band = bands[-1]
                band[0] = (band[0] * len(band[2]) + y) / (len(band[2]) + 1)
                band[1] = max(band[1], h)
                band[2].append(i)
            else:
                bands.append([y, h, [i]])
        lines = []
        for _, h, indices in sorted(bands, key=lambda band: band[0]):
            indices.sort(key=left.__getitem__)
            lines.append(indices[:1])
            for i in indices[1:]:
                if left[i] - right[lines[-1][-1]] > 1.25 * h:
                    lines.append([i])
                else:
                    lines[-1].append(i)
        return lines

    @staticmethod
    def read_words(
        im0: np.ndarray, polygons: np.ndarray, recognize: Callable[[list[np.ndarray]], list[tuple[str, float]]]
    ) -> list[dict[str, Any]]:
        """Read word polygons (N, 4, 2) one by one at any page rotation, returning the words in reading order.

        The page's text direction (mod 180°) is the words' long-side angle weighted by elongation; words under 2:1 abstain
        (single characters are taller than wide), so a page of only those stays unrotated. When a sideways vote weighs
        at most 30% of the total long-side length, voters must also span at least twice the median short side, as an
        upright narrow glyph such as `1` votes sideways too. Rotate the coordinates for reading order and crop words
        directly from the original image to avoid resampling small print twice. Of that turn and its
        opposite, the one whose 8 widest words `recognize` reads more confidently wins, as upside-down text reads as
        low-confidence noise. Each word keeps its `detection_index` and `polygon` and gains its `line` number; words that
        read as nothing are dropped.
        """
        if not len(polygons):
            return []
        boxes = ops.xyxyxyxy2xywhr(polygons)
        _, _, w, h, angle = boxes.T  # w is the long side
        weight = np.where(w >= 2 * h, w - h, 0)
        if (weight * np.cos(2 * angle)).sum() < 0 and weight.sum() <= 0.3 * w.sum():
            weight *= w >= 2 * np.median(h)
        angle = 0.5 * np.arctan2((weight * np.sin(2 * angle)).sum(), (weight * np.cos(2 * angle)).sum())
        cos, sin = np.cos(angle), np.sin(angle)
        rotation = np.array([[cos, -sin], [sin, cos]])
        boxes[:, 2:4] += 0.3 * h[:, None]  # 15% of text height on each side, even for long words
        rects = ops.xywhr2xyxyxyxy(boxes)
        im0 = np.ascontiguousarray(im0)  # otherwise OpenCV copies a channel-reversed page for every crop
        size = recognize.input_size if isinstance(recognize, TextRecognizer) else None
        turns = []
        for sign in (1, -1):
            indices, crops = _obb_crops(im0, rects, sign * rotation[:, 0], widest=8, size=size)
            turns.append((sign, dict(zip(indices, recognize(crops)))))
        sign, reads = max(turns, key=lambda t: sum(c for _, c in t[1].values()))
        rest = [i for i in range(len(rects)) if i not in reads]
        reads.update(zip(rest, recognize(_obb_crops(im0, rects[rest], sign * rotation[:, 0], size=size))))
        return [
            {
                "text": reads[i][0],
                "confidence": reads[i][1],
                "detection_index": i,
                "line": k,
                "polygon": polygons[i].tolist(),
            }
            for k, line in enumerate(OCR.lines(polygons @ (sign * rotation)))
            for i in line
            if reads.get(i, ("",))[0]
        ]

    def process(
        self,
        im0: np.ndarray | Image.Image | str | Path,
        *,
        imgsz: int | tuple[int, int] | None = None,
        conf: float | None = None,
        iou: float | None = None,
        max_det: int | None = None,
    ) -> SolutionResults:
        """Read a BGR array, PIL image or local image file. Detector overrides apply only to this image."""
        if not isinstance(im0, np.ndarray):
            im0 = LoadPilAndNumpy._single_check(im0, self.input_channels)
        imgsz = self.CFG["imgsz"] if imgsz is None else imgsz
        if isinstance(imgsz, int):  # never upscale smaller images
            imgsz = min(imgsz, -(-max(im0.shape[:2]) // 32) * 32)
        with self._detect_lock:  # extract_tracks replaces these attributes on the next page, even during recognition
            self.extract_tracks(im0, imgsz=imgsz, conf=conf, iou=iou, max_det=max_det)
            boxes, confs, tracks = self.boxes, self.confs, self.tracks
        im0 = LoadPilAndNumpy._single_check(im0)  # three-channel BGR to read and draw, whatever the detector took
        outlines = tracks.masks.xy if tracks.masks is not None else None
        if outlines is not None:  # segmentation: each mask's minimum-area rectangle
            polygons = np.array([ops.xywhr2xyxyxyxy(ops.xyxyxyxy2xywhr(p[None]))[0] for p in outlines])
        elif len(boxes) and boxes.ndim == 3:  # OBB corners
            polygons = boxes.numpy()
        else:  # xyxy boxes
            polygons = np.asarray(boxes, np.float32).reshape(-1, 4)[:, [0, 1, 2, 1, 2, 3, 0, 3]].reshape(-1, 4, 2)
        texts = [
            {
                **word,
                "detection_confidence": confs[word["detection_index"]],
                **({"polygon": outlines[word["detection_index"]].tolist()} if outlines is not None else {}),
            }
            for word in self.read_words(im0, polygons.astype(np.float32), self.recognize)
        ]
        plot_im = im0.copy()
        if self.CFG["show_boxes"] and texts:
            annotator = SolutionAnnotator(
                plot_im, self.line_width, max(self.line_width * 6, 12), example="".join(t["text"] for t in texts)
            )
            for t in texts:
                label = self.adjust_box_label(t["text"], t["confidence"])
                annotator.box_label(t["polygon"], label, color=(0, 255, 0), txt_color=(0, 0, 0))
            plot_im = annotator.result()
        result = SolutionResults(plot_im=plot_im, texts=texts, detection_speed=tracks.speed)
        self.display_output(result.plot_im)
        return result
