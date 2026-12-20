# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import math
import os
import re
import threading
import time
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

from ultralytics.data.augment import LetterBox
from ultralytics.data.loaders import LoadPilAndNumpy
from ultralytics.nn.backends.base import BaseBackend
from ultralytics.nn.tasks import OBBModel
from ultralytics.solutions.solutions import BaseSolution, SolutionAnnotator, SolutionResults
from ultralytics.utils import checks, nms, ops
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

    class _Native:
        """Single-checkpoint crop-free YOLO26-OCR engine (9 scripts, 21.5k tokens, PyTorch FP16/BF16 or OpenVINO INT8)."""

        names = {0: "text"}
        _LTR_RUN = re.compile(r"[0-9\u0660-\u0669\u06F0-\u06F9A-Za-z.,:/+%-]+")

        class _DetailStem(nn.Module):
            """Fused stride-1 high-resolution detail stem outputting (p1, p0)."""

            def __init__(self):
                super().__init__()
                self.orig = nn.Conv2d(3, 64, 3, 2, 1)
                self.p0_conv = nn.Conv2d(3, 16, 3, 1, 1)
                self.p0_r1 = nn.Conv2d(16, 16, 3, 1, 1)
                self.p0_r2 = nn.Conv2d(16, 16, 3, 1, 1)
                self.to_p1 = nn.Conv2d(16, 64, 3, 2, 1)

            def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                p0_raw = F.silu(self.p0_conv(x))
                p0 = F.silu(p0_raw + self.p0_r2(F.silu(self.p0_r1(p0_raw))))
                return F.silu(self.orig(x)) + self.to_p1(p0_raw), p0

        class _Backbone(nn.Module):
            """Single-backbone YOLO26m detector fused with DetailStem and pre-projected 128ch P2 features."""

            def __init__(self, det: OBBModel, stem: nn.Module, p2_lin: torch.Tensor):
                super().__init__()
                self.det = det
                self.stem = stem
                self.p2_lin = nn.Conv2d(256, 128, 1, bias=False)
                self.p2_lin.weight.data.copy_(p2_lin)

            def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                y = []
                cur, p0 = self.stem(x)
                y.append(cur if 0 in self.det.save else None)
                p2 = cur
                for i in range(1, len(self.det.model)):
                    m = self.det.model[i]
                    if m.f != -1:
                        cur = y[m.f] if isinstance(m.f, int) else [cur if j == -1 else y[j] for j in m.f]
                    cur = m(cur)
                    if i == 2:
                        p2 = self.p2_lin(cur)
                    y.append(cur if m.i in self.det.save else None)
                return (cur[0] if isinstance(cur, (tuple, list)) else cur), p0, p2

        class _Stage(nn.Module):
            """Depthwise-separable inverted residual block with optional squeeze-excite gating."""

            def __init__(self, a: int, b: int, se: bool = False, step: int = 1):
                super().__init__()
                self.local = nn.Conv2d(a, a, 3, (step, 1), 1, groups=a)
                self.gate = (
                    nn.Sequential(
                        nn.AdaptiveAvgPool2d(1),
                        nn.Conv2d(a, a // 4, 1),
                        nn.ReLU(),
                        nn.Conv2d(a // 4, a, 1),
                        nn.Hardsigmoid(),
                    )
                    if se
                    else None
                )
                self.fc = nn.Sequential(nn.Conv2d(a, 2 * a, 1), nn.GELU(), nn.Conv2d(2 * a, b, 1))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                x = self.local(x)
                if self.gate is not None:
                    x = x * self.gate(x)
                y = self.fc(x)
                return y + x if self.fc[2].out_channels == self.local.out_channels else y

        class _Attend(nn.Module):
            """Pre-norm multi-head self-attention sequence block."""

            def __init__(self):
                super().__init__()
                self.qkv = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, 576))
                self.proj = nn.Linear(192, 192)
                self.ff = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, 768), nn.SiLU(), nn.Linear(768, 192))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                q, k, v = self.qkv(x).reshape(x.shape[0], -1, 3, 8, 24).permute(2, 0, 3, 1, 4).unbind()
                if hasattr(F, "scaled_dot_product_attention"):
                    attn = F.scaled_dot_product_attention(q, k, v)
                else:
                    attn = (q @ k.transpose(-2, -1) * (24**-0.5)).softmax(-1) @ v
                x = x + self.proj(attn.transpose(1, 2).flatten(2))
                return x + self.ff(x)

        class _Head(nn.Module):
            """Crop-free shared-feature CTC recognition head decoding from aligned (p0, p2_128) features."""

            def __init__(self, classes: int, stage_cls: type[nn.Module], attend_cls: type[nn.Module]):
                super().__init__()
                self.p0_proj = nn.Sequential(
                    nn.Conv2d(16, 32, 3, 2, 1), nn.SiLU(inplace=True), nn.Conv2d(32, 64, 3, 1, 1)
                )
                self.register_buffer("p2_bias", torch.zeros(1, 128, 1, 1))
                self.fine = nn.Sequential(nn.Conv2d(64, 32, 2), nn.ReLU(), nn.Conv2d(32, 64, 2), nn.ReLU())
                self.spatial = nn.Sequential(
                    nn.Conv2d(128, 64, 3, 2, 1),
                    nn.ReLU(),
                    nn.Conv2d(64, 128, 1),
                    nn.ReLU(),
                    stage_cls(128, 128, True),
                    stage_cls(128, 256),
                    stage_cls(256, 256),
                    stage_cls(256, 256, True),
                    stage_cls(256, 512, False, 2),
                    *(stage_cls(512, 512, i % 2 == 0) for i in range(6)),
                    stage_cls(512, 768, False, 2),
                    stage_cls(768, 768, True),
                    stage_cls(768, 768),
                    nn.AvgPool2d((3, 2)),
                )
                self.skip = nn.Conv2d(768, 192, 1)
                self.project = nn.Conv2d(768, 192, 1)
                self.context = nn.Conv2d(192, 192, (1, 7), padding=(0, 3), groups=192)
                self.temporal = nn.Sequential(attend_cls(), attend_cls(), nn.LayerNorm(192, eps=1e-6))
                self.out = nn.Linear(192, classes)

            def forward(self, f0: torch.Tensor, f2: torch.Tensor, v1: torch.Tensor, v2: torch.Tensor):
                s_stem = F.relu(self.p0_proj(f0)) * v1
                fine = self.fine[3](
                    self.fine[2](F.pad(self.fine[1](self.fine[0](F.pad(s_stem, (0, 1, 0, 1)))), (0, 1, 0, 1)))
                )
                s_cat = torch.cat((F.max_pool2d(F.pad(s_stem, (0, 1, 0, 1)), 2, 1), fine), 1)
                s_sp4 = self.spatial[:4](s_cat) + (f2 + self.p2_bias) * v2
                s_x = self.spatial[4:](s_sp4)
                s_y = F.silu(self.project(s_x))
                s_y = s_y + F.silu(self.context(s_y))
                s_seq = self.temporal(s_y.squeeze(2).transpose(1, 2)) + F.silu(self.skip(s_x)).squeeze(2).transpose(
                    1, 2
                )
                probs, ids = self.out(s_seq).softmax(-1).max(-1)
                seq = torch.cat((ids[:, :1], torch.where(ids[:, 1:] != ids[:, :-1], ids[:, 1:], ids.new_zeros(()))), 1)
                mask = seq != 0
                return seq, (probs * mask).sum(1) / mask.sum(1).clamp(min=1)

        def __init__(self, ckpt: dict[str, Any], device: str | int | None = None, recognizer: Any = "paddleocr"):
            if recognizer not in {None, "paddleocr", "openvino"}:
                raise ValueError(
                    f"Unsupported recognizer={recognizer!r} for unified crop-free OCR model; "
                    "omit recognizer for PyTorch FP16/BF16 or pass recognizer='openvino' for CPU VNNI INT8."
                )
            self.vocab: list[str] = list(ckpt["vocab"])
            self.imgsz: int = int(ckpt.get("imgsz", 1600))
            use_ov = recognizer == "openvino"
            self.device = select_device("cpu" if use_ov else device, verbose=False)

            det = OBBModel(ckpt["yaml"], nc=1, verbose=False).float().eval()
            det.fuse(verbose=False)
            det.model[-1].dynamic = det.model[-1].export = True
            det.load_state_dict(ckpt["detector"], strict=False)
            stem = self._DetailStem().float().eval()
            stem.load_state_dict(ckpt["detail_stem"])
            self.backbone = self._Backbone(det, stem, ckpt["p2_lin"].float()).eval()
            self.head = self._Head(len(self.vocab), self._Stage, self._Attend).float().eval()
            self.head.load_state_dict(ckpt["head"])
            self.ov_det = self.ov_head = None
            self._lock = threading.Lock()

            if use_ov:
                check_requirements("openvino>=2024.0.0")
                import openvino as ov
                from openvino import opset13 as opset

                core = ov.Core()
                cfg = {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "bf16"}
                with torch.no_grad():
                    ov_d = ov.convert_model(
                        self.backbone,
                        example_input=torch.randn(1, 3, 640, 640),
                        input=[("x", ov.PartialShape([1, 3, -1, -1]))],
                    )
                    ov_h = ov.convert_model(
                        self.head,
                        example_input=(
                            torch.randn(2, 16, 48, 256),
                            torch.randn(2, 128, 12, 64),
                            torch.ones(2, 1, 1, 128),
                            torch.ones(2, 1, 1, 64),
                        ),
                        input=[
                            ("f0", ov.PartialShape([-1, 16, 48, -1])),
                            ("f2", ov.PartialShape([-1, 128, 12, -1])),
                            ("v1", ov.PartialShape([-1, 1, 1, -1])),
                            ("v2", ov.PartialShape([-1, 1, 1, -1])),
                        ],
                    )
                if q_bounds := ckpt.get("q_bounds"):
                    mods = dict(self.head.named_modules())
                    w_map = {k: mods[k].weight.detach().numpy() for k in q_bounds}
                    used = set()
                    for op in ov_h.get_ordered_ops():
                        if op.get_type_name() != "Convolution":
                            continue
                        wn = op.input(1).get_source_output().get_node()
                        if wn.get_type_name() != "Constant":
                            continue
                        wa = wn.get_data()
                        if wa.ndim != 4 or wa.shape[2:] != (1, 1):
                            continue
                        bk = next(
                            (
                                k
                                for k in q_bounds
                                if k not in used and w_map[k].shape == wa.shape and np.allclose(w_map[k], wa, atol=1e-5)
                            ),
                            None,
                        )
                        if bk is None:
                            continue
                        used.add(bk)
                        lo, hi = np.array(q_bounds[bk][0], np.float32), np.array(q_bounds[bk][1], np.float32)
                        a_fq = opset.fake_quantize(
                            op.input(0).get_source_output(),
                            opset.constant(lo),
                            opset.constant(hi),
                            opset.constant(lo),
                            opset.constant(hi),
                            256,
                        )
                        w_abs = np.maximum(np.max(np.abs(wa), axis=(1, 2, 3), keepdims=True), 1e-6).astype(np.float32)
                        w_fq = opset.fake_quantize(
                            op.input(1).get_source_output(),
                            opset.constant(-w_abs),
                            opset.constant(w_abs),
                            opset.constant(-w_abs),
                            opset.constant(w_abs),
                            255,
                        )
                        op.input(0).replace_source_output(a_fq.output(0))
                        op.input(1).replace_source_output(w_fq.output(0))
                self.ov_det = core.compile_model(ov_d, "CPU", cfg)
                self.ov_head = core.compile_model(ov_h, "CPU", cfg)
                self.backbone = self.head = None
            else:
                dtype = torch.float16 if self.device.type == "cuda" else torch.float32
                self.backbone = self.backbone.to(device=self.device, dtype=dtype)
                self.head = self.head.to(device=self.device, dtype=dtype)

        @classmethod
        def _arabic_bidi(cls, text: str) -> str:
            """Reorder visual left-to-right Arabic CTC output into logical reading order keeping LTR runs intact."""
            if not any(0x0600 <= ord(c) <= 0x06FF for c in text):
                return text
            return cls._LTR_RUN.sub(lambda m: m.group(0)[::-1], text[::-1])

        @staticmethod
        def _sample(
            feat: torch.Tensor, rois: torch.Tensor, out_h: int, out_w: int, stride: int, actual_w: torch.Tensor
        ):
            x, y, w, h, t = rois.T[:, :, None, None].unbind(0)
            dx = w * ((torch.arange(out_w, device=x.device, dtype=x.dtype) + 0.5) / out_w - 0.5)
            dy = h * ((torch.arange(out_h, device=x.device, dtype=x.dtype)[:, None] + 0.5) / out_h - 0.5)
            pts = torch.stack((x + dx * t.cos() - dy * t.sin(), y + dx * t.sin() + dy * t.cos()), -1)
            k = pts.new_tensor([feat.shape[-1], feat.shape[-2]])
            sample = ((pts / stride + 0.5) * (2.0 / k) - 1.0).to(feat.dtype)
            out = F.grid_sample(feat, sample.reshape(1, -1, out_w, 2), align_corners=False)
            crops = out.reshape(feat.shape[1], -1, out_h, out_w).transpose(0, 1).contiguous()
            mask = (torch.arange(out_w, device=feat.device)[None, None, None, :] * stride) >= actual_w[
                :, None, None, None
            ]
            return crops.masked_fill_(mask, 0.0), mask

        @staticmethod
        def _upright(rects: torch.Tensor, padding: float = 0.30) -> tuple[torch.Tensor, torch.Tensor]:
            angle, w, h = rects[:, 4], rects[:, 2], rects[:, 3]
            major = torch.where(h > w, angle + math.pi / 2, angle)
            long_s, short_s = torch.maximum(w, h), torch.minimum(w, h)
            weights = torch.where(long_s >= 2 * short_s, long_s - short_s, angle.new_zeros(()))
            c, s = (2 * major).cos(), (2 * major).sin()
            side = ((weights * c).sum() < 0) & (weights.sum() <= 0.3 * long_s.sum())
            weights = weights * (~side | (long_s >= 2 * short_s.median()))
            page = 0.5 * torch.atan2((weights * s).sum(), (weights * c).sum())
            turns = torch.floor((page - angle) / (math.pi / 2) + 0.5)
            flip = turns.remainder(2) > 0
            pad = padding * short_s
            return (
                torch.stack(
                    (
                        rects[:, 0],
                        rects[:, 1],
                        torch.where(flip, h, w) + pad,
                        torch.where(flip, w, h) + pad,
                        angle + turns * (math.pi / 2),
                    ),
                    1,
                ),
                page,
            )

        @torch.no_grad()
        def __call__(
            self,
            im0: np.ndarray,
            imgsz: int | tuple[int, int],
            conf: float | None = None,
            iou: float | None = None,
            max_det: int | None = None,
            classes: list[int] | None = None,
        ):
            t0 = time.perf_counter()
            conf = 0.25 if conf is None else conf
            iou = 0.7 if iou is None else iou
            max_det = 2048 if max_det is None else max_det
            shape = (imgsz, imgsz) if isinstance(imgsz, int) else tuple(imgsz)
            lb = LetterBox(shape, auto=True, stride=32)(image=im0)
            rgb = np.ascontiguousarray(lb[:, :, ::-1].transpose(2, 0, 1))[None]
            ctx = (
                torch.autocast("cpu", dtype=torch.bfloat16)
                if (self.device.type == "cpu" and TORCH_2_0)
                else nullcontext()
            )
            t1 = time.perf_counter()
            if self.ov_det is not None:
                with self._lock:
                    o = self.ov_det([rgb.astype(np.float32) * (1.0 / 255.0)])
                    pred, p0, p2 = (
                        torch.from_numpy(o[0].copy()),
                        torch.from_numpy(o[1].copy()),
                        torch.from_numpy(o[2].copy()),
                    )
            else:
                dtype = torch.float16 if self.device.type == "cuda" else torch.float32
                x = torch.from_numpy(rgb).to(self.device, dtype=dtype).mul_(1.0 / 255.0)
                with ctx:
                    pred, p0, p2 = self.backbone(x)
                pred = pred.float()
                if self.device.type == "cpu":
                    p0, p2 = p0.float(), p2.float()
            t2 = time.perf_counter()

            dets = nms.non_max_suppression(pred, conf, iou, classes=classes, nc=1, rotated=True, max_det=max_det)[0]
            if not len(dets):
                return (
                    [],
                    torch.empty((0, 4, 2)),
                    [],
                    {
                        "preprocess": (t1 - t0) * 1e3,
                        "inference": (t2 - t1) * 1e3,
                        "postprocess": (time.perf_counter() - t2) * 1e3,
                    },
                )
            real = dets[:, [0, 1, 2, 3, 6]].clone()
            real[:, :4] = ops.scale_boxes(lb.shape[:2], real[:, :4], im0.shape[:2], xywh=True)
            rects = dets[:, [0, 1, 2, 3, 6]]

            def read_crops(cr: torch.Tensor) -> tuple[list[str], torch.Tensor]:
                width = (48 * cr[:, 2] / cr[:, 3].clamp(min=1.0)).round().long().clamp(1, 3200)
                groups: dict[int, list[int]] = {}
                for i, wi in enumerate(width.tolist()):
                    groups.setdefault(max(192, math.ceil(wi / 64) * 64), []).append(i)
                words = [""] * len(cr)
                scores = cr.new_zeros(len(cr))
                cap = 16384 if p0.is_cuda else 4096
                n_vocab = len(self.vocab)
                batches = []
                for b, ix in groups.items():
                    step = max(1, min(64, cap // b))
                    for s in range(0, len(ix), step):
                        chunk = ix[s : s + step]
                        ids = width.new_tensor(chunk)
                        aw = width[ids]
                        cx, cy, cw, ch, ct = cr[ids].T.unbind()
                        span = cw * (b / aw)
                        off = (span - cw) * 0.5
                        rois = torch.stack((cx + ct.cos() * off, cy + ct.sin() * off, span, ch, ct), 1)
                        f0, _ = self._sample(p0, rois, 48, b, 1, aw)
                        f2, m2 = self._sample(p2, rois, 12, b // 4, 4, aw)
                        v1 = (
                            (torch.arange(b // 2, device=aw.device)[None, :] < ((aw + 1) // 2)[:, None])
                            .unsqueeze(1)
                            .unsqueeze(2)
                            .to(f0.dtype)
                        )
                        v2 = (~m2).to(f2.dtype)
                        if self.ov_head is not None:
                            with self._lock:
                                ho = self.ov_head([f0.numpy(), f2.numpy(), v1.float().numpy(), v2.float().numpy()])
                                seq, sc = torch.from_numpy(ho[0].copy()), torch.from_numpy(ho[1].copy())
                        else:
                            with ctx:
                                seq, sc = self.head(f0, f2, v1, v2)
                        scores[ids] = sc.float()
                        batches.append((chunk, seq))
                for chunk, seq in batches:
                    for idx, row in zip(chunk, seq.cpu().tolist()):
                        words[idx] = "".join(self.vocab[c] for c in row if 0 < c < n_vocab)
                return words, scores

            crops, page = self._upright(rects)
            words, scores = read_crops(crops)
            top = torch.topk(crops[:, 2], min(8, len(crops))).indices
            if float(scores[top].mean()) < 0.84:
                opp = crops.index_select(0, top).clone()
                opp[:, 4] += math.pi
                if read_crops(opp)[1].sum() > scores[top].sum():
                    page = page + math.pi
                    crops[:, 4] += math.pi
                    words, scores = read_crops(crops)

            poly = ops.xywhr2xyxyxyxy(real.cpu().numpy())
            theta = float(page.item())
            rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
            confs = dets[:, 4].cpu().tolist()
            scores_list = scores.cpu().tolist()
            texts = [
                {
                    "text": self._arabic_bidi(words[i]),
                    "confidence": scores_list[i],
                    "detection_confidence": confs[i],
                    "detection_index": i,
                    "line": k,
                    "polygon": poly[i].tolist(),
                }
                for k, line in enumerate(OCR.lines(poly @ rot))
                for i in (reversed(line) if any(0x0600 <= ord(c) <= 0x06FF for j in line for c in words[j]) else line)
                if words[i]
            ]
            t3 = time.perf_counter()
            speed = {"preprocess": (t1 - t0) * 1e3, "inference": (t2 - t1) * 1e3, "postprocess": (t3 - t2) * 1e3}
            return texts, torch.from_numpy(poly), confs, speed

    def __init__(self, **kwargs: Any) -> None:
        """Initialize OCR with a YOLO text detector and PP-OCRv6, or a unified crop-free `yolo26-ocr.pt` model."""
        kwargs["tracker"] = None
        model = kwargs.setdefault("model", "yolo26m-text.pt")
        self._native = None
        if isinstance(model, (str, Path)) and Path(model).suffix == ".pt":
            path = attempt_download_asset(model)
            if zipfile.is_zipfile(path):
                with zipfile.ZipFile(path) as zf:
                    is_native = any(
                        n.endswith("/data.pkl") and b"yolo26-ocr-v1" in zf.read(n)[:4096] for n in zf.namelist()
                    )
                if is_native:
                    ckpt = torch_load(path, map_location="cpu")
                    self.model = self._native = self._Native(
                        ckpt, kwargs.get("device"), kwargs.get("recognizer", "paddleocr")
                    )
                    kwargs.setdefault("imgsz", self._native.imgsz)
        kwargs.setdefault("imgsz", 1600 if Path(str(model)).name == "yolo26m-text.pt" else 1280)
        super().__init__(**kwargs)
        if self._native is not None:
            self.input_channels = 3
            return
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
        if self._native is not None:
            im0 = LoadPilAndNumpy._single_check(im0)
            texts, self.boxes, self.confs, speed = self._native(
                im0,
                imgsz=imgsz,
                conf=self.CFG["conf"] if conf is None else conf,
                iou=self.CFG["iou"] if iou is None else iou,
                max_det=self.CFG["max_det"] if max_det is None else max_det,
                classes=self.classes,
            )
            self.clss = [0] * len(self.boxes)
            self.profilers[0].dt = (speed["preprocess"] + speed["inference"]) * 1e-3
        else:
            with (
                self._detect_lock
            ):  # extract_tracks replaces these attributes on the next page, even during recognition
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
            speed = tracks.speed
        plot_im = im0.copy()
        if self.CFG["show_boxes"] and texts:
            annotator = SolutionAnnotator(
                plot_im, self.line_width, max(self.line_width * 6, 12), example="".join(t["text"] for t in texts)
            )
            for t in texts:
                label = self.adjust_box_label(t["text"], t["confidence"])
                annotator.box_label(t["polygon"], label, color=(0, 255, 0), txt_color=(0, 0, 0))
            plot_im = annotator.result()
        result = SolutionResults(plot_im=plot_im, texts=texts, detection_speed=speed)
        self.display_output(result.plot_im)
        return result
