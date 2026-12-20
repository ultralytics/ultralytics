# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import math
import os
import re
import threading
import uuid
import warnings
import zipfile
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from ultralytics import YOLO
from ultralytics.data.loaders import LoadPilAndNumpy
from ultralytics.nn.backends.base import BaseBackend
from ultralytics.nn.tasks import OBBModel
from ultralytics.solutions.solutions import BaseSolution, SolutionAnnotator, SolutionResults
from ultralytics.utils import callbacks, checks, ops
from ultralytics.utils.checks import check_python, check_requirements, check_tensorrt, rocm_is_available
from ultralytics.utils.downloads import attempt_download_asset
from ultralytics.utils.patches import torch_load
from ultralytics.utils.plotting import _obb_crops
from ultralytics.utils.torch_utils import TORCH_2_0, select_device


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

    class _DetailStem(nn.Module):
        """Fused stride-1 high-resolution detail stem capturing P0 features for crop-free OCR."""

        i, f, type = 0, -1, "stem"

        def __init__(self, c0: int, c1: int):
            super().__init__()
            self.orig = nn.Conv2d(3, c1, 3, 2, 1)
            self.p0_conv = nn.Conv2d(3, c0, 3, 1, 1)
            self.p0_r1 = nn.Conv2d(c0, c0, 3, 1, 1)
            self.p0_r2 = nn.Conv2d(c0, c0, 3, 1, 1)
            self.to_p1 = nn.Conv2d(c0, c1, 3, 2, 1)
            self.p0: torch.Tensor | None = None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            p0_raw = F.silu(self.p0_conv(x))
            self.p0 = F.silu(p0_raw + self.p0_r2(F.silu(self.p0_r1(p0_raw))))
            return F.silu(self.orig(x)) + self.to_p1(p0_raw)

    class _Stage(nn.Module):
        """Depthwise-separable inverted residual block with optional squeeze-excite gating."""

        def __init__(self, a: int, b: int, fc_mid: int, se_mid: int = 0, step: int = 1):
            super().__init__()
            self.local = nn.Conv2d(a, a, 3, (step, 1), 1, groups=a)
            self.gate = (
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(1),
                    nn.Conv2d(a, se_mid, 1),
                    nn.ReLU(),
                    nn.Conv2d(se_mid, a, 1),
                    nn.Hardsigmoid(),
                )
                if se_mid
                else None
            )
            self.fc = nn.Sequential(nn.Conv2d(a, fc_mid, 1), nn.GELU(), nn.Conv2d(fc_mid, b, 1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.local(x)
            if self.gate is not None:
                x = x * self.gate(x)
            y = self.fc(x)
            return y + x if y.shape[1] == x.shape[1] else y

    class _Attend(nn.Module):
        """Pre-norm multi-head self-attention block for CTC sequence modeling."""

        def __init__(self, d: int, d_ff: int, nh: int):
            super().__init__()
            self.nh, self.hd = nh, d // nh
            self.qkv = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3 * d))
            self.proj = nn.Linear(d, d)
            self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d_ff), nn.SiLU(), nn.Linear(d_ff, d))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            q, k, v = self.qkv(x).reshape(x.shape[0], -1, 3, self.nh, self.hd).permute(2, 0, 3, 1, 4).unbind()
            if hasattr(F, "scaled_dot_product_attention"):
                attn = F.scaled_dot_product_attention(q, k, v)
            else:
                attn = (q @ k.transpose(-2, -1) * (self.hd**-0.5)).softmax(-1) @ v
            x = x + self.proj(attn.transpose(1, 2).flatten(2))
            return x + self.ff(x)

    class _Head(nn.Module):
        """Size-agnostic crop-free CTC recognition head reading aligned (P0, P2) features."""

        def __init__(self, sd: dict[str, torch.Tensor], attn_heads: int | None = None):
            super().__init__()
            c0, c1, c2 = (
                sd["p0_proj.0.weight"].shape[1],
                sd["p0_proj.0.weight"].shape[0],
                sd["p0_proj.2.weight"].shape[0],
            )
            p2c, fm, s0 = sd["p2_bias"].shape[1], sd["fine.0.weight"].shape[0], sd["spatial.0.weight"].shape[0]
            d, d_in = sd["project.weight"].shape[:2]
            d_ff = sd["temporal.0.ff.1.weight"].shape[0]
            nh = attn_heads or (d // 24 if d % 24 == 0 else max(1, d // 32))
            if d % nh:
                raise ValueError(f"Attention width {d} is not divisible by {nh} heads.")
            n_attn = sum(1 for k in sd if k.startswith("temporal.") and k.endswith(".proj.weight"))
            specs = []
            i = 4
            while f"spatial.{i}.local.weight" in sd:
                a, b = sd[f"spatial.{i}.local.weight"].shape[0], sd[f"spatial.{i}.fc.2.weight"].shape[0]
                fc_mid = sd[f"spatial.{i}.fc.0.weight"].shape[0]
                se_mid = sd[f"spatial.{i}.gate.1.weight"].shape[0] if f"spatial.{i}.gate.1.weight" in sd else 0
                specs.append((a, b, fc_mid, se_mid))
                i += 1
            stride2 = set([idx for idx, (a, b, _, _) in enumerate(specs) if a != b][-2:])
            stages = [
                OCR._Stage(a, b, fc_mid, se_mid, 2 if idx in stride2 else 1)
                for idx, (a, b, fc_mid, se_mid) in enumerate(specs)
            ]
            self.p0_proj = nn.Sequential(nn.Conv2d(c0, c1, 3, 2, 1), nn.SiLU(inplace=True), nn.Conv2d(c1, c2, 3, 1, 1))
            self.register_buffer("p2_bias", torch.zeros(1, p2c, 1, 1))
            self.fine = nn.Sequential(nn.Conv2d(c2, fm, 2), nn.ReLU(), nn.Conv2d(fm, c2, 2), nn.ReLU())
            self.spatial = nn.Sequential(
                nn.Conv2d(2 * c2, s0, 3, 2, 1),
                nn.ReLU(),
                nn.Conv2d(s0, p2c, 1),
                nn.ReLU(),
                *stages,
                nn.AvgPool2d((3, 2)),
            )
            self.skip = nn.Conv2d(d_in, d, 1)
            self.project = nn.Conv2d(d_in, d, 1)
            self.context = nn.Conv2d(d, d, (1, 7), padding=(0, 3), groups=d)
            self.temporal = nn.Sequential(*(OCR._Attend(d, d_ff, nh) for _ in range(n_attn)), nn.LayerNorm(d, eps=1e-6))
            self.out = nn.Linear(d, sd["out.weight"].shape[0])

        def forward(self, f0: torch.Tensor, f2: torch.Tensor, v1: torch.Tensor, v2: torch.Tensor):
            s = F.relu(self.p0_proj(f0)) * v1
            fine = self.fine[3](self.fine[2](F.pad(self.fine[1](self.fine[0](F.pad(s, (0, 1, 0, 1)))), (0, 1, 0, 1))))
            x = self.spatial[4:](
                self.spatial[:4](torch.cat((F.max_pool2d(F.pad(s, (0, 1, 0, 1)), 2, 1), fine), 1))
                + (f2 + self.p2_bias) * v2
            )
            y = F.silu(self.project(x))
            seq = self.temporal((y + F.silu(self.context(y))).squeeze(2).transpose(1, 2)) + F.silu(
                self.skip(x)
            ).squeeze(2).transpose(1, 2)
            probs, ids = self.out(seq).softmax(-1).max(-1)
            toks = torch.cat((ids[:, :1], torch.where(ids[:, 1:] != ids[:, :-1], ids[:, 1:], ids.new_zeros(()))), 1)
            mask = toks != 0
            return toks, (probs * mask).sum(1) / mask.sum(1).clamp(min=1)

    _LTR_RUN = re.compile(r"[0-9\u0660-\u0669\u06F0-\u06F9A-Za-z.,:/+%-]+")

    def __init__(self, **kwargs: Any) -> None:
        """Initialize OCR with a YOLO text detector and PP-OCRv6, or a unified crop-free `yolo26*-ocr.pt` model."""
        kwargs["tracker"] = None
        explicit_prec = any(k in kwargs for k in ("quantize", "half", "int8"))
        model = kwargs.setdefault("model", "yolo26m-text.pt")
        self._vocab = None
        if isinstance(model, (str, Path)):
            m = str(checks.check_model_file_from_stem(str(model).strip()))
            if m.lower().endswith(".pt") and not m.lower().startswith(checks.REMOTE_FILE_PREFIXES):
                path = attempt_download_asset(m)
                is_native = False
                if zipfile.is_zipfile(path):
                    try:
                        with zipfile.ZipFile(path) as zf:
                            is_native = any(
                                (n == "data.pkl" or n.endswith("/data.pkl")) and b"yolo26-ocr-v1" in zf.read(n)
                                for n in zf.namelist()
                            )
                    except zipfile.BadZipFile:
                        is_native = False
                if is_native:
                    if kwargs.get("recognizer", "paddleocr") not in (None, "paddleocr"):
                        raise ValueError(
                            "Unified crop-free OCR checkpoints use their built-in head; omit `recognizer`."
                        )
                    ckpt = torch_load(path, map_location="cpu")
                    det = OBBModel(ckpt["yaml"], nc=1, verbose=False).float().eval()
                    det.fuse(verbose=False)
                    det.load_state_dict(ckpt["detector"], strict=False)
                    ds = ckpt["detail_stem"]
                    det.model[0] = self._DetailStem(ds["p0_conv.weight"].shape[0], ds["orig.weight"].shape[0]).eval()
                    det.model[0].load_state_dict(ds)
                    p2_w = ckpt["p2_lin"].float()
                    det.model[2]._ocr_p2 = nn.Conv2d(p2_w.shape[1], p2_w.shape[0], 1, bias=False).eval()
                    det.model[2]._ocr_p2.weight.data.copy_(p2_w)
                    det.model[2]._p2 = None
                    det.model[2].register_forward_hook(lambda mod, _, out: setattr(mod, "_p2", mod._ocr_p2(out)))
                    det._ocr_head = self._Head(ckpt["head"], ckpt.get("attn_heads")).float().eval()
                    det._ocr_head.load_state_dict(ckpt["head"])
                    det.names, det.ckpt_max_det = {0: "text"}, 2048
                    yolo = YOLO.__new__(YOLO)
                    nn.Module.__init__(yolo)
                    yolo.callbacks = callbacks.get_default_callbacks()
                    yolo.predictor = yolo.trainer = yolo.metrics = yolo.cfg = None
                    yolo.model, yolo.ckpt, yolo.task, yolo.ckpt_path, yolo.model_name = (
                        det,
                        {},
                        "obb",
                        str(path),
                        str(path),
                    )
                    yolo.overrides = {"model": str(path), "task": "obb"}
                    del yolo.training
                    self.model, self._vocab = yolo, list(ckpt["vocab"])
                    kwargs.setdefault("imgsz", int(ckpt.get("imgsz", 1600)))
        kwargs.setdefault("imgsz", 1600 if Path(str(model)).name == "yolo26m-text.pt" else 1280)
        super().__init__(**kwargs)
        self._detect_lock = threading.Lock()
        if self._vocab is not None:
            self.input_channels = 3
            if not explicit_prec and select_device(self.CFG["device"], verbose=False).type == "cuda":
                self.CFG["quantize"] = self.track_add_args["quantize"] = 16
            return
        detector = self.model.model
        meta = (
            BaseBackend.read_metadata(detector) if isinstance(detector, (str, Path)) else getattr(detector, "yaml", {})
        )
        channels = int(meta.get("channels", 3))
        self.input_channels = {1: 3, 2: 4}.get(channels, channels)  # keep color for reading with a grayscale detector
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
    def _page_angle(boxes: np.ndarray) -> float:
        """Estimate dominant text-line angle (mod 180 deg) from (N, 5) xywhr boxes weighted by elongation."""
        _, _, w, h, angle = boxes.T  # w is the long side
        weight = np.where(w >= 2 * h, w - h, 0)
        if (weight * np.cos(2 * angle)).sum() < 0 and weight.sum() <= 0.3 * w.sum():
            weight *= w >= 2 * np.median(h)
        return float(0.5 * np.arctan2((weight * np.sin(2 * angle)).sum(), (weight * np.cos(2 * angle)).sum()))

    @torch.no_grad()
    def _read_features(
        self,
        im0_shape: tuple[int, int],
        polygons: np.ndarray,
        p0: torch.Tensor,
        p2: torch.Tensor,
        head: nn.Module,
    ) -> list[dict[str, Any]]:
        """Read oriented word polygons directly from shared (P0, P2) features without cropping raw pixels."""
        if not len(polygons):
            return []
        boxes = ops.xyxyxyxy2xywhr(polygons)
        angle = self._page_angle(boxes)
        py, px, new_h, new_w = ops.letterbox_span(p0.shape[-2:], im0_shape)
        gx, gy = new_w / im0_shape[1], new_h / im0_shape[0]
        b = boxes.copy()
        b[:, 0], b[:, 1], b[:, 2], b[:, 3] = b[:, 0] * gx + px, b[:, 1] * gy + py, b[:, 2] * gx, b[:, 3] * gy
        turns = np.floor((angle - b[:, 4]) / (math.pi / 2) + 0.5)
        flip = (turns % 2) > 0
        pad = 0.30 * np.minimum(b[:, 2], b[:, 3])
        crops = torch.as_tensor(
            np.stack(
                (
                    b[:, 0],
                    b[:, 1],
                    np.where(flip, b[:, 3], b[:, 2]) + pad,
                    np.where(flip, b[:, 2], b[:, 3]) + pad,
                    b[:, 4] + turns * (math.pi / 2),
                ),
                1,
            ),
            device=p0.device,
            dtype=torch.float32,
        )

        def sample(feat: torch.Tensor, rois: torch.Tensor, out_h: int, out_w: int, stride: int, aw: torch.Tensor):
            x, y, w, h, t = rois.T[:, :, None, None].unbind(0)
            dx = w * ((torch.arange(out_w, device=x.device, dtype=x.dtype) + 0.5) / out_w - 0.5)
            dy = h * ((torch.arange(out_h, device=x.device, dtype=x.dtype)[:, None] + 0.5) / out_h - 0.5)
            pts = torch.stack((x + dx * t.cos() - dy * t.sin(), y + dx * t.sin() + dy * t.cos()), -1)
            grid = ((pts / stride + 0.5) * (2.0 / pts.new_tensor([feat.shape[-1], feat.shape[-2]])) - 1.0).to(
                feat.dtype
            )
            out = F.grid_sample(feat, grid.reshape(1, -1, out_w, 2), align_corners=False)
            mask = (torch.arange(out_w, device=feat.device)[None, None, None, :] * stride) >= aw[:, None, None, None]
            return out.reshape(feat.shape[1], -1, out_h, out_w).transpose(0, 1).contiguous().masked_fill_(
                mask, 0.0
            ), mask

        vocab, n_vocab = self._vocab, len(self._vocab)
        hw_bf16 = (
            p0.device.type == "cpu"
            and TORCH_2_0
            and (
                getattr(torch.cpu, "_is_amx_tile_supported", lambda: False)()
                or getattr(torch.cpu, "_is_avx512_bf16_supported", lambda: False)()
            )
        )
        ctx = torch.autocast("cpu", dtype=torch.bfloat16) if hw_bf16 else nullcontext()

        def decode_crops(cr: torch.Tensor) -> tuple[list[str], list[float]]:
            width = (48 * cr[:, 2] / cr[:, 3].clamp(min=1.0)).round().long().clamp(1, 3200)
            groups: dict[int, list[int]] = {}
            for i, wi in enumerate(width.tolist()):
                groups.setdefault(max(192, math.ceil(wi / 64) * 64), []).append(i)
            words, scores, batches, cap = [""] * len(cr), cr.new_zeros(len(cr)), [], (16384 if p0.is_cuda else 4096)
            for bw, ix in groups.items():
                step = max(1, min(64, cap // bw))
                for s in range(0, len(ix), step):
                    chunk = ix[s : s + step]
                    ids = width.new_tensor(chunk)
                    aw = width[ids]
                    cx, cy, cw, ch, ct = cr[ids].T.unbind()
                    span = cw * (bw / aw)
                    off = (span - cw) * 0.5
                    rois = torch.stack((cx + ct.cos() * off, cy + ct.sin() * off, span, ch, ct), 1)
                    f0, _ = sample(p0, rois, 48, bw, 1, aw)
                    f2, m2 = sample(p2, rois, 12, bw // 4, 4, aw)
                    v1 = (
                        (torch.arange(bw // 2, device=aw.device)[None, :] < ((aw + 1) // 2)[:, None])
                        .unsqueeze(1)
                        .unsqueeze(2)
                        .to(f0.dtype)
                    )
                    with ctx:
                        seq, sc = head(f0, f2, v1, (~m2).to(f2.dtype))
                    scores[ids] = sc.float()
                    batches.append((chunk, seq))
            for chunk, seq in batches:
                for idx, row in zip(chunk, seq.cpu().tolist()):
                    words[idx] = "".join(vocab[c] for c in row if 0 < c < n_vocab)
            return words, scores.cpu().tolist()

        top = torch.topk(crops[:, 2], min(8, len(crops))).indices
        top_words, top_scores = decode_crops(crops.index_select(0, top))
        if sum(top_scores) < 0.84 * len(top_scores):
            opp = crops.index_select(0, top).clone()
            opp[:, 4] += math.pi
            opp_words, opp_scores = decode_crops(opp)
            if sum(opp_scores) > sum(top_scores):
                angle += math.pi
                crops[:, 4] += math.pi
                top_words, top_scores = opp_words, opp_scores
        words, scores_list = [""] * len(crops), [0.0] * len(crops)
        top_list = top.cpu().tolist()
        for idx, word, score in zip(top_list, top_words, top_scores):
            words[idx], scores_list[idx] = word, score
        top_set = set(top_list)
        rest = [i for i in range(len(crops)) if i not in top_set]
        if rest:
            r_words, r_scores = decode_crops(crops.index_select(0, top.new_tensor(rest)))
            for idx, word, score in zip(rest, r_words, r_scores):
                words[idx], scores_list[idx] = word, score
        rot = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        return [
            {
                "text": (
                    self._LTR_RUN.sub(lambda m: m.group(0)[::-1], words[i][::-1])
                    if any(0x0600 <= ord(c) <= 0x06FF for c in words[i])
                    else words[i]
                ),
                "confidence": scores_list[i],
                "detection_index": i,
                "line": k,
                "polygon": polygons[i].tolist(),
            }
            for k, line in enumerate(OCR.lines(polygons @ rot))
            for i in (reversed(line) if any(0x0600 <= ord(c) <= 0x06FF for j in line for c in words[j]) else line)
            if words[i]
        ]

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
        angle = OCR._page_angle(boxes)
        cos, sin = np.cos(angle), np.sin(angle)
        rotation = np.array([[cos, -sin], [sin, cos]])
        boxes[:, 2:4] += 0.3 * boxes[:, 3:4]  # 15% of text height on each side, even for long words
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
            try:
                self.extract_tracks(im0, imgsz=imgsz, conf=conf, iou=iou, max_det=max_det)
                boxes, confs, tracks = self.boxes, self.confs, self.tracks
                if self._vocab is not None:
                    det = self.model.predictor.model.model
                    p0, p2, head = det.model[0].p0, det.model[2]._p2, det._ocr_head
            finally:
                if self._vocab is not None and getattr(self.model.predictor, "model", None) is not None:
                    det = self.model.predictor.model.model
                    det.model[0].p0 = det.model[2]._p2 = None
        im0 = LoadPilAndNumpy._single_check(im0)  # three-channel BGR to read and draw, whatever the detector took
        outlines = tracks.masks.xy if tracks.masks is not None else None
        if outlines is not None:  # segmentation: each mask's minimum-area rectangle
            polygons = np.array([ops.xywhr2xyxyxyxy(ops.xyxyxyxy2xywhr(p[None]))[0] for p in outlines])
        elif len(boxes) and boxes.ndim == 3:  # OBB corners
            polygons = boxes.numpy()
        else:  # xyxy boxes
            polygons = np.asarray(boxes, np.float32).reshape(-1, 4)[:, [0, 1, 2, 1, 2, 3, 0, 3]].reshape(-1, 4, 2)
        words = (
            self._read_features(im0.shape[:2], polygons.astype(np.float32), p0, p2, head)
            if self._vocab is not None
            else self.read_words(im0, polygons.astype(np.float32), self.recognize)
        )
        texts = [
            {
                **word,
                "detection_confidence": confs[word["detection_index"]],
                **({"polygon": outlines[word["detection_index"]].tolist()} if outlines is not None else {}),
            }
            for word in words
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
