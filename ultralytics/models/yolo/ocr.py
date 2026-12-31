# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import re
import unicodedata
import uuid
import zlib
from collections import Counter
from contextlib import ExitStack, closing
from copy import deepcopy
from functools import lru_cache, partial
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ultralytics import __version__
from ultralytics.cfg import QUANTIZE_ALIASES
from ultralytics.data.augment import LetterBox
from ultralytics.engine.predictor import BasePredictor
from ultralytics.engine.results import Results
from ultralytics.nn.backends.base import BaseBackend
from ultralytics.nn.tasks import OBBModel
from ultralytics.utils import DEFAULT_CFG, DEFAULT_CFG_DICT, LOGGER, WINDOWS, YAML, nms, ops
from ultralytics.utils.checks import check_requirements
from ultralytics.utils.metrics import bbox_ioa
from ultralytics.utils.torch_utils import TORCH_2_0, select_device, smart_inference_mode


def _is_rtl(text: str) -> bool:
    """Return True if text contains Arabic-script RTL characters."""
    return any(0x0600 <= ord(c) <= 0x06FF for c in text)


def _hw_bf16_cpu() -> bool:
    """Return True when the host CPU has hardware BF16 instructions (Intel AMX or AVX-512 BF16)."""
    return (
        not WINDOWS
        and TORCH_2_0
        and (
            getattr(torch.cpu, "_is_amx_tile_supported", lambda: False)()
            or getattr(torch.cpu, "_is_avx512_bf16_supported", lambda: False)()
        )
    )


def _pdf_tounicode(pdf_path: str) -> dict[str, dict[int, str] | None]:
    """Parse cross-byte `beginbfrange` ToUnicode CMap blocks that PDFium rejects, keyed by PDF font name."""
    try:
        raw_pdf = Path(pdf_path).read_bytes()
    except OSError:
        return {}
    if b"/ToUnicode" not in raw_pdf and b"/ObjStm" not in raw_pdf:
        return {}

    def decode_stream(hdr: bytes, data: bytes) -> bytes | None:
        if fm := re.search(rb"/Filter\s*(?:\[([^\]]+)\]|/([^\s/<>\[\]()]+))", hdr):
            flts = re.findall(rb"/([^\s/<>\[\]()]+)", fm.group(1)) if fm.group(1) else [fm.group(2)]
            if flts != [b"FlateDecode"] or b"/Predictor" in hdr:
                return None
            try:
                return zlib.decompress(data)
            except zlib.error:
                return None
        return data

    def to_str(h: bytes, off: int = 0) -> str | None:
        h = (b"0" if len(h) % 2 else b"") + h
        n = max(2, len(h) // 2)
        try:
            return None if n % 2 else (int(h, 16) + off).to_bytes(n, "big").decode("utf-16-be")
        except (OverflowError, UnicodeDecodeError):
            return None

    br_re = re.compile(rb"<<|>>")

    def enclosing(blob: bytes, start: int, end: int) -> bytes:
        d, a = 0, -1
        for m in reversed(list(br_re.finditer(blob, 0, start))):
            if (d := d + (1 if m.group(0) == b">>" else -1)) < 0:
                a = m.start()
                break
        d = 0
        for m in br_re.finditer(blob, end) if a >= 0 else ():
            if (d := d + (1 if m.group(0) == b"<<" else -1)) < 0:
                return blob[a : m.end()]
        return b""

    dicts, streams, pos = {}, {}, 0
    obj_re = re.compile(rb"(?:^|(?<=[\r\n])|(?<=endobj))[ \t]*(\d+)\s+\d+\s+obj\b")
    end_re = re.compile(rb">>\s*stream(?:\r\n|\n)|\bendobj\b")
    len_re = re.compile(rb"/Length\s+(\d+)\b(?!\s+\d+\s+R)")
    while (m := obj_re.search(raw_pdf, pos)) and (sm := end_re.search(raw_pdf, m.end())):
        oid = int(m.group(1))
        if sm.group(0).startswith(b"endobj"):
            dicts[oid], pos = raw_pdf[m.end() : sm.start()], sm.end()
            continue
        hdr, s0 = raw_pdf[m.end() : sm.start() + 2], sm.end()
        if lm := len_re.search(hdr):
            s1 = min(len(raw_pdf), s0 + int(lm.group(1)))
            pos = nxt + 6 if (nxt := raw_pdf.find(b"endobj", s1)) >= 0 else s1
        elif (s1 := raw_pdf.find(b"endstream", s0)) >= 0:
            pos = s1 + 9
        else:
            break
        streams[oid] = (hdr, s0, s1)
        if (
            b"/ObjStm" in hdr
            and (fm := re.search(rb"/First\s+(\d+)\b(?!\s+\d+\s+R)", hdr))
            and (chunk := decode_stream(hdr, raw_pdf[s0:s1]))
        ):
            first = int(fm.group(1))
            pairs = re.findall(rb"(\d+)\s+(\d+)", chunk[:first])
            for k, (sub, off) in enumerate(pairs):
                o0, o1 = first + int(off), first + int(pairs[k + 1][1]) if k + 1 < len(pairs) else len(chunk)
                if o0 < o1 <= len(chunk):
                    dicts[int(sub)] = chunk[o0:o1]

    cmaps: dict[int, dict[int, str]] = {}
    by_font: dict[str, dict[int, str] | None] = {}
    name_re, hex_name = re.compile(rb"/BaseFont\s*/([^\s/<>\[\]()]+)"), re.compile(rb"#([0-9a-fA-F]{2})")
    entry_re = re.compile(rb"<([0-9a-fA-F]+)>\s*<([0-9a-fA-F]+)>\s*(?:<([0-9a-fA-F]+)>|\[([^\]]+)\])")
    for blob in dicts.values():
        if b"/ToUnicode" not in blob:
            continue
        for tm in re.finditer(rb"/ToUnicode\s+(\d+)\s+\d+\s+R", blob):
            if (tu_id := int(tm.group(1))) not in streams:
                continue
            if tu_id not in cmaps:
                hdr, s0, s1 = streams[tu_id]
                mapping: dict[int, str] = {}
                if (raw := decode_stream(hdr, raw_pdf[s0:s1])) is not None:
                    raw = re.sub(rb"%[^\r\n]*", b"", raw)
                    for block in re.findall(rb"beginbfrange\s*(.*?)\s*endbfrange", raw, re.DOTALL):
                        entries = [
                            (int(e.group(1), 16), int(e.group(2), 16), e.group(3), e.group(4))
                            for e in entry_re.finditer(block)
                        ]
                        if not any(lo <= hi and (lo >> 8) != (hi >> 8) for lo, hi, _, _ in entries):
                            continue
                        for lo, hi, h3, arr in entries:
                            if hi < lo or hi - lo > 4096:
                                continue
                            vals = (
                                (to_str(h3, off) for off in range(hi - lo + 1))
                                if h3
                                else (to_str(t) for t in re.findall(rb"<([0-9a-fA-F]+)>", arr)[: hi - lo + 1])
                            )
                            for off, s in enumerate(vals):
                                if s is not None:
                                    mapping[lo + off] = s
                cmaps[tu_id] = mapping
            cmap = cmaps[tu_id] or None
            fdict = enclosing(blob, tm.start(), tm.end())
            raw_names = name_re.findall(fdict)
            if dm := re.search(rb"/DescendantFonts\s*(?:\[\s*(\d+)\s+\d+\s+R|(\d+)\s+\d+\s+R)", fdict):
                dobj = dicts.get(int(dm.group(1) or dm.group(2)), b"")
                if dm.group(2) and (rm := re.search(rb"(\d+)\s+\d+\s+R", dobj)):
                    dobj = dicts.get(int(rm.group(1)), b"")
                raw_names += name_re.findall(dobj)
            names = [hex_name.sub(lambda h: bytes([int(h.group(1), 16)]), n).decode("latin1") for n in raw_names]
            for k in {n for raw_n in names for n in (raw_n, raw_n.split("+", 1)[-1])}:
                by_font[k] = cmap if k not in by_font or by_font[k] is cmap else None
    return by_font


class _DetailStem(nn.Module):
    """Fused stride-1 high-resolution detail stem capturing P0 features for crop-free OCR."""

    def __init__(self, c0: int, c1: int):
        super().__init__()
        self.orig = nn.Conv2d(3, c1, 3, 2, 1)
        self.p0_conv = nn.Conv2d(3, c0, 3, 1, 1)
        self.p0_r1 = nn.Conv2d(c0, c0, 3, 1, 1)
        self.p0_r2 = nn.Conv2d(c0, c0, 3, 1, 1)
        self.to_p1 = nn.Conv2d(c0, c1, 3, 2, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        p0_raw = F.silu(self.p0_conv(x))
        p0 = F.silu(p0_raw + self.p0_r2(F.silu(self.p0_r1(p0_raw))))
        return F.silu(self.orig(x)) + self.to_p1(p0_raw), p0


class _DetNet(nn.Module):
    """Single-backbone OBB detector returning raw predictions plus shared (P0, P2) features."""

    def __init__(self, det: OBBModel, stem: nn.Module, p2_w: torch.Tensor):
        super().__init__()
        self.det, self.stem, self.route = det, stem, tuple(det.save)
        self.p2_lin = nn.Conv2d(p2_w.shape[1], p2_w.shape[0], 1, bias=False)
        self.p2_lin.weight.data.copy_(p2_w)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x, p0 = self.stem(x)
        y: list[torch.Tensor | None] = [x if 0 in self.route else None]
        p2 = x
        for i in range(1, len(self.det.model)):
            m = self.det.model[i]
            x = m(x if m.f == -1 else y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f])
            if i == 2:
                p2 = self.p2_lin(x)
            y.append(x if i in self.route else None)
        return (x[0] if isinstance(x, (tuple, list)) else x), p0, p2

    def tap(self, imgs: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the (P2, P3, P4) backbone features of uint8 RGB `(B, H, W, 3)` images for the document heads."""
        w, s, m = self.p2_lin.weight, self.stem, self.det.model
        x = torch.from_numpy(np.ascontiguousarray(imgs.transpose(0, 3, 1, 2))).to(w.device, w.dtype) * (1.0 / 255.0)
        p2 = m[2](m[1](F.silu(s.orig(x)) + s.to_p1(F.silu(s.p0_conv(x)))))
        p3 = m[4](m[3](p2))
        return p2, p3, m[6](m[5](p3))


class _Stage(nn.Module):
    """Depthwise-separable inverted residual block with optional squeeze-excite gating."""

    def __init__(self, a: int, b: int, fc_mid: int, se_mid: int = 0, step: int = 1):
        super().__init__()
        self.local = nn.Conv2d(a, a, 3, (step, 1), 1, groups=a)
        self.gate = (
            nn.Sequential(
                nn.AdaptiveAvgPool2d(1), nn.Conv2d(a, se_mid, 1), nn.ReLU(), nn.Conv2d(se_mid, a, 1), nn.Hardsigmoid()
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
        if (
            hasattr(F, "scaled_dot_product_attention")
            and not torch.jit.is_tracing()
            and not torch.onnx.is_in_onnx_export()
        ):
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
        specs, i = [], 4
        while f"spatial.{i}.local.weight" in sd:
            specs.append(
                (
                    sd[f"spatial.{i}.local.weight"].shape[0],
                    sd[f"spatial.{i}.fc.2.weight"].shape[0],
                    sd[f"spatial.{i}.fc.0.weight"].shape[0],
                    sd[f"spatial.{i}.gate.1.weight"].shape[0] if f"spatial.{i}.gate.1.weight" in sd else 0,
                )
            )
            i += 1
        stride2 = set([idx for idx, (a, b, _, _) in enumerate(specs) if a != b][-2:])
        stages = [_Stage(a, b, fm_, se_, 2 if idx in stride2 else 1) for idx, (a, b, fm_, se_) in enumerate(specs)]
        self.c0, self.p2c = c0, p2c
        self.p0_proj = nn.Sequential(nn.Conv2d(c0, c1, 3, 2, 1), nn.SiLU(inplace=True), nn.Conv2d(c1, c2, 3, 1, 1))
        self.register_buffer("p2_bias", torch.zeros(1, p2c, 1, 1))
        self.fine = nn.Sequential(nn.Conv2d(c2, fm, 2), nn.ReLU(), nn.Conv2d(fm, c2, 2), nn.ReLU())
        self.spatial = nn.Sequential(
            nn.Conv2d(2 * c2, s0, 3, 2, 1), nn.ReLU(), nn.Conv2d(s0, p2c, 1), nn.ReLU(), *stages, nn.AvgPool2d((3, 2))
        )
        self.skip = nn.Conv2d(d_in, d, 1)
        self.project = nn.Conv2d(d_in, d, 1)
        self.context = nn.Conv2d(d, d, (1, 7), padding=(0, 3), groups=d)
        self.temporal = nn.Sequential(*(_Attend(d, d_ff, nh) for _ in range(n_attn)), nn.LayerNorm(d, eps=1e-6))
        self.out = nn.Linear(d, sd["out.weight"].shape[0])

    def forward(
        self, f0: torch.Tensor, f2: torch.Tensor, v1: torch.Tensor, v2: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s = F.relu(self.p0_proj(f0)) * v1
        fine = self.fine[3](self.fine[2](F.pad(self.fine[1](self.fine[0](F.pad(s, (0, 1, 0, 1)))), (0, 1, 0, 1))))
        x = self.spatial[4:](
            self.spatial[:4](torch.cat((F.max_pool2d(F.pad(s, (0, 1, 0, 1)), 2, 1), fine), 1))
            + (f2 + self.p2_bias) * v2
        )
        y = F.silu(self.project(x))
        seq = self.temporal((y + F.silu(self.context(y))).squeeze(2).transpose(1, 2)) + F.silu(self.skip(x)).squeeze(
            2
        ).transpose(1, 2)
        probs, ids = self.out(seq).softmax(-1).max(-1)
        toks = torch.cat(
            (ids[:, :1], torch.where(ids[:, 1:] != ids[:, :-1], ids[:, 1:], torch.zeros_like(ids[:, 1:]))), 1
        )
        mask = (toks != 0).to(probs.dtype)
        return toks.int(), ((probs * mask).sum(1) / mask.sum(1).clamp(min=1.0)).float()


class OCRModel(nn.Module):
    """Unified crop-free YOLO26-OCR model loaded directly by `YOLO('yolo26m-ocr.pt')`."""

    task = "ocr"
    names = {0: "text"}
    channels = 3

    def __init__(self, ckpt: dict[str, Any], pt_path: str, device: torch.device | None = None):
        """Initialize OCRModel from a `yolo26-ocr-v1` checkpoint dictionary."""
        super().__init__()
        det = OBBModel(ckpt["yaml"], nc=1, verbose=False).float().eval()
        det.fuse(verbose=False)
        det.model[0] = nn.Identity()
        det.load_state_dict(ckpt["detector"], strict=True)
        det.model[-1].dynamic = True
        ds = ckpt["detail_stem"]
        stem = _DetailStem(ds["p0_conv.weight"].shape[0], ds["orig.weight"].shape[0]).eval()
        stem.load_state_dict(ds)
        self.det = _DetNet(det, stem, ckpt["p2_lin"].float()).eval()
        self.head = _Head(ckpt["head"], ckpt.get("attn_heads")).float().eval()
        self.head.load_state_dict(ckpt["head"])
        self.document, self.parser = ckpt.get("document"), None  # document heads are built on first use
        self.vocab, self.yaml, self.pt_path = list(ckpt["vocab"]), ckpt["yaml"], pt_path
        self.stride = torch.tensor([32.0])
        self.args = {**DEFAULT_CFG_DICT, "task": "ocr", "imgsz": int(ckpt.get("imgsz", 1920))}
        self.eval()
        if device is not None:
            self.to(device)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run single-backbone detection and shared (P0, P2) feature extraction."""
        return self.det(x)

    def state_dict_ckpt(self) -> dict[str, Any]:
        """Return native `yolo26-ocr-v1` weight tensors in FP16 CPU format for `Model.save()`."""

        def _half(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            return {
                k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()).contiguous()
                for k, v in sd.items()
            }

        return {
            "task": "ocr",
            "format": "yolo26-ocr-v1",
            "imgsz": int(self.args.get("imgsz", 1920)),
            "attn_heads": self.head.temporal[0].nh,
            "yaml": self.yaml,
            "vocab": list(self.vocab),
            "detector": _half(self.det.det.state_dict()),
            "detail_stem": _half(self.det.stem.state_dict()),
            "p2_lin": self.det.p2_lin.weight.detach().cpu().half().contiguous(),
            "head": _half(self.head.state_dict()),
            **({"document": self.document} if self.document else {}),
        }

    @smart_inference_mode(False)
    def parse(self, img: np.ndarray, texts: list[dict[str, Any]], imgsz: int) -> list[dict[str, Any]]:
        """Parse a BGR page and its OCR words into reading-order document blocks."""
        if not texts and (img == img[0, 0]).all():
            return []
        if self.parser is None:
            from ultralytics.models.yolo.document import DocumentParser

            w = self.det.p2_lin.weight
            self.parser = DocumentParser(self.document).to(w.device, w.dtype)
        return self.parser.parse(img, texts, self.det, imgsz)

    def export(
        self,
        format: str = "openvino",
        output: str | Path | None = None,
        imgsz: int | list[int] | tuple[int, int] | None = None,
        workspace: float | None = 4.0,
        device: str | int | None = None,
        **kwargs: Any,
    ) -> Path:
        """Export this `.pt` OCR model to a presaved OpenVINO directory or single-file TensorRT `.engine`."""
        fmt = format.lower().strip()
        if bad := {
            k: v
            for k, v in kwargs.items()
            if k != "model"
            and not (k == "mode" and v == "export")
            and not (k == "quantize" and QUANTIZE_ALIASES.get(str(v).lower(), v) in {None, 16})
            and not (k == "optimize" and isinstance(v, bool) and fmt in {"engine", "tensorrt"})
            and (k not in DEFAULT_CFG_DICT or v != DEFAULT_CFG_DICT[k])
        }:
            raise ValueError(f"Unsupported OCR export arguments: {bad}")
        src_path = Path(self.pt_path)
        raw_imgsz = imgsz or self.args.get("imgsz", 1920)
        sz = max(int(x) for x in raw_imgsz) if isinstance(raw_imgsz, (list, tuple)) else int(raw_imgsz)
        base_meta = {
            "task": "ocr",
            "format": "yolo26-ocr-v1",
            "imgsz": [sz, sz],
            "names": {0: "text"},
            "vocab": self.vocab,
            "version": __version__,
        }
        c0, p2c = self.head.c0, self.head.p2c

        def _parts(dev: Any, dtype: torch.dtype, det_sz: int, head_b: int):
            det_m = deepcopy(self.det).to(device=dev, dtype=dtype).eval()
            det_m.det.model[-1].dynamic = det_m.det.model[-1].export = True
            head_m = deepcopy(self.head).to(device=dev, dtype=dtype).eval()
            det_ex = torch.randn(1, 3, det_sz, det_sz, device=dev, dtype=dtype)
            head_ex = (
                torch.randn(head_b, c0, 48, 256, device=dev, dtype=dtype),
                torch.randn(head_b, p2c, 12, 64, device=dev, dtype=dtype),
                torch.ones(head_b, 1, 1, 128, device=dev, dtype=dtype),
                torch.ones(head_b, 1, 1, 64, device=dev, dtype=dtype),
            )
            return det_m, head_m, det_ex, head_ex

        if fmt == "openvino":
            check_requirements("openvino>=2024.0.0")
            from ultralytics.utils.export.openvino import torch2openvino

            out_dir = Path(output) if output else src_path.with_name(f"{src_path.stem}_openvino_model")
            det_m, head_m, det_ex, head_ex = _parts("cpu", torch.float32, 640, 2)
            with torch.no_grad():
                torch2openvino(det_m, det_ex, output_dir=out_dir / "det.xml", dynamic=[[1, 3, -1, -1]], quantize=16)
                torch2openvino(
                    head_m,
                    head_ex,
                    output_dir=out_dir / "head.xml",
                    dynamic=[[-1, c0, 48, -1], [-1, p2c, 12, -1], [-1, 1, 1, -1], [-1, 1, 1, -1]],
                    quantize=16,
                )
            YAML.save(out_dir / "metadata.yaml", base_meta)
            LOGGER.info(f"Exported OpenVINO OCR checkpoint to '{out_dir}'")
            return out_dir

        if fmt in {"engine", "tensorrt"}:
            dev = select_device(
                device if device is not None else (0 if torch.cuda.is_available() else "cpu"), verbose=False
            )
            if dev.type != "cuda":
                raise ValueError(f"TensorRT export requires a CUDA device, got device={dev}.")
            check_requirements("onnx>=1.12.0,<2.0.0")
            from ultralytics.utils.export.engine import onnx2engine, torch2onnx

            out_path = Path(output) if output else src_path.with_suffix(".engine")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            tag = uuid.uuid4().hex
            tmps = [
                out_path.with_name(f".{tag}{s}") for s in ("_det.onnx", "_head.onnx", "_det.eng", "_head.eng", ".tmp")
            ]
            det_onnx, head_onnx, det_eng, head_eng, tmp_eng = tmps
            head_in = ["f0", "f2", "v1", "v2"]
            head_dyn = {
                **{n: {0: "b", 3: f"w{i}"} for i, n in enumerate(head_in)},
                "output0": {0: "b", 1: "t"},
                "output1": {0: "b"},
            }
            head_prof = {
                n: ((1, c, h, 64 // d), (16, c, h, 256 // d), (64, c, h, 3200 // d))
                for n, c, h, d in (("f0", c0, 48, 1), ("f2", p2c, 12, 4), ("v1", 1, 1, 2), ("v2", 1, 1, 4))
            }
            try:
                with torch.no_grad(), torch.cuda.device(dev):
                    det_m, head_m, det_ex, head_ex = _parts(dev, torch.float16, 1280, 4)
                    torch2onnx(
                        det_m,
                        det_ex,
                        det_onnx,
                        opset=17,
                        input_names=["images"],
                        output_names=["output0", "output1", "output2"],
                        dynamic={
                            "images": {2: "h", 3: "w"},
                            "output0": {2: "n"},
                            "output1": {2: "h", 3: "w"},
                            "output2": {2: "h4", 3: "w4"},
                        },
                    )
                    optimize = bool(kwargs.get("optimize", False))
                    onnx2engine(
                        str(det_onnx),
                        det_eng,
                        workspace=workspace,
                        quantize=16,
                        profiles={"images": ((1, 3, 32, 32), (1, 3, 1280, 1920), (1, 3, 2048, 2048))},
                        optimize=optimize,
                    )
                    torch2onnx(
                        head_m,
                        head_ex,
                        head_onnx,
                        opset=17,
                        input_names=head_in,
                        output_names=["output0", "output1"],
                        dynamic=head_dyn,
                    )
                    onnx2engine(
                        str(head_onnx),
                        head_eng,
                        workspace=workspace,
                        quantize=16,
                        profiles=head_prof,
                        optimize=optimize,
                    )
                    det_b, head_b = det_eng.read_bytes(), head_eng.read_bytes()
                    meta_b = json.dumps({**base_meta, "det_bytes": len(det_b)}, ensure_ascii=False).encode("utf-8")
                    tmp_eng.write_bytes(len(meta_b).to_bytes(4, "little") + meta_b + det_b + head_b)
                    os.replace(tmp_eng, out_path)
            finally:
                for f in tmps:
                    f.unlink(missing_ok=True)
            LOGGER.info(f"Exported TensorRT OCR engine to '{out_path}' ({out_path.stat().st_size / 1e6:.1f} MB)")
            return out_path

        raise ValueError(f"Unsupported OCR export format '{format}'. Choose 'openvino' or 'engine'.")


class _OCRRuntime(BaseBackend):
    """Unified inference backend for PyTorch `.pt`, presaved OpenVINO dir, and presaved TensorRT `.engine` OCR."""

    def __init__(self, model: OCRModel | str | Path, device: str | int | None = None, quantize: Any = None):
        self._quantize = quantize
        self._dev_arg = device
        self.prefetch = False
        super().__init__(model, device if isinstance(device, torch.device) else torch.device("cpu"))
        self.names, self.task, self.dynamic = {0: "text"}, "ocr", True

    def load_model(self, weight: OCRModel | str | Path) -> None:
        if isinstance(weight, (str, Path)) and Path(weight).suffix.lower() == ".pt":
            from ultralytics.nn.tasks import load_checkpoint

            loaded = load_checkpoint(weight)[0]
            if isinstance(loaded, OCRModel):
                weight = loaded
        if isinstance(weight, OCRModel):
            self.format = "pt"
            self.device = select_device(self._dev_arg, verbose=False)
            self.fp16 = (
                self._quantize == 16 or (self._quantize is None and self.device.type == "cuda")
            ) and self.device.type != "cpu"
            m = deepcopy(weight).to(device=self.device, dtype=torch.float16 if self.fp16 else torch.float32).eval()
            self.model, self.vocab, self._det_run = m, m.vocab, m.det
            if self.device.type == "cpu" and _hw_bf16_cpu():
                self._head_run = lambda *ts: torch.autocast("cpu", dtype=torch.bfloat16)(m.head)(*ts)
            else:
                self._head_run = m.head
            return

        path = Path(str(weight))
        if path.is_dir() or path.suffix.lower() == ".xml":
            d = path if path.is_dir() else path.parent
            det_xml, head_xml, meta_p = d / "det.xml", d / "head.xml", d / "metadata.yaml"
            if not (det_xml.exists() and head_xml.exists() and meta_p.exists()):
                raise FileNotFoundError(f"Expected det.xml, head.xml, and metadata.yaml in OpenVINO OCR dir '{d}'.")
            from ultralytics.nn.backends.openvino import OpenVINOBackend

            bf16 = _hw_bf16_cpu()
            det_ov = OpenVINOBackend(det_xml, self._dev_arg or "CPU", bf16=bf16)
            head_ov = OpenVINOBackend(head_xml, self._dev_arg or "CPU", bf16=bf16)
            self.apply_metadata(det_ov.metadata)
            self.format, self.vocab, self.device, self.fp16, self.prefetch = (
                "openvino",
                list(self.metadata["vocab"]),
                det_ov.device,
                False,
                det_ov.prefetch,
            )
            self._det_run = lambda *ts: tuple(torch.from_numpy(v) for v in det_ov.forward(*ts))
            self._head_run = lambda *ts: tuple(torch.from_numpy(v) for v in head_ov.forward(*ts))
            return

        if path.suffix.lower() == ".engine":
            self.device = select_device(self._dev_arg, verbose=False)
            if self.device.type != "cuda":
                raise ValueError(f"TensorRT OCR engine '{path}' requires a CUDA device, got device={self.device}.")
            offset, meta = self.engine_header(path)
            if not offset or meta.get("format") != "yolo26-ocr-v1":
                raise ValueError(f"'{path}' is not a valid YOLO26-OCR TensorRT engine.")
            from ultralytics.nn.backends.tensorrt import TensorRTBackend

            data = path.read_bytes()
            det_end = offset + int(meta["det_bytes"])
            det_trt = TensorRTBackend(data[offset:det_end], self.device)
            head_trt = TensorRTBackend(data[det_end:], self.device)
            self.apply_metadata(meta)
            self.format, self.vocab, self.fp16 = "engine", list(meta["vocab"]), det_trt.fp16
            self._det_run = lambda *ts: tuple(det_trt.forward(*ts))
            self._head_run = lambda *ts: tuple(head_trt.forward(*ts))
            return

        raise ValueError(f"Unsupported YOLO26-OCR model format: '{path}'. Use '.pt', OpenVINO dir, or '.engine'.")

    def warmup(self, im: torch.Tensor | None = None) -> None:
        """Warm up runtime once on GPU."""
        if self.device.type != "cpu" and im is not None:
            self._det_run(im[:1])

    def forward(self, im: torch.Tensor, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run detection and shared (P0, P2) feature extraction."""
        if self.format != "pt" and len(im) > 1:
            return tuple(
                torch.cat(xs, 0)
                for xs in zip(*([t.clone() for t in self._det_run(im[k : k + 1])] for k in range(len(im))))
            )
        return self._det_run(im)


class OCRPredictor(BasePredictor):
    """Predictor for unified crop-free YOLO26-OCR models returning `Results` with `obb` and `texts`."""

    _LTR_RUN = re.compile(r"[0-9\u0660-\u0669\u06F0-\u06F9A-Za-z.,:/+%-]+")
    _CROP_PAD = 128  # white margin around hybrid PDF raster crops to prevent edge fragmentation
    default_conf = 0.18
    default_iou = 0.45
    default_max_det = 2048

    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks: dict | None = None):
        """Initialize OCRPredictor with task='ocr'."""
        super().__init__(cfg, overrides, _callbacks)
        self.args.task = "ocr"
        self._pdf_meta: dict[str, tuple] = {}
        self._crop_cache: dict[tuple[int, int, bytes], list[dict[str, Any]]] = {}
        self._cmap_cache: dict[str, dict[str, dict[int, str] | None]] = {}

    def setup_model(self, model, verbose: bool = True):
        """Initialize PyTorch, OpenVINO, or TensorRT OCR runtime."""
        self.model = _OCRRuntime(model or self.args.model, device=self.args.device, quantize=self.args.quantize)
        self.device = self.model.device
        if self.device.type == "cpu" and self.model.format == "openvino":
            torch.set_num_threads(min(2, torch.get_num_threads()))

    def setup_source(self, source, stride: int | None = None):
        """Attach PDF text-layer extraction hook on LoadImagesAndVideos sources for hybrid PDF OCR."""
        super().setup_source(source, stride)
        self._pdf_meta.clear()
        self._crop_cache.clear()
        self._cmap_cache.clear()
        if hasattr(self.dataset, "pdf_hook"):
            self.dataset.pdf_hook = self._on_pdf_page

    def _on_pdf_page(self, page_path: str, page, width: int, height: int) -> None:
        """Extract word-level digital text and embedded raster image regions from an open PDFium page."""
        import pypdfium2 as pdfium
        import pypdfium2.raw as pdfium_c

        with ExitStack() as stack:
            text_page = page
            for i in range(pdfium_c.FPDFPage_GetAnnotCount(page)):
                annot = pdfium_c.FPDFPage_GetAnnot(page, i)
                subtype = pdfium_c.FPDFAnnot_GetSubtype(annot)
                pdfium_c.FPDFPage_CloseAnnot(annot)
                if subtype != pdfium_c.FPDF_ANNOT_LINK:
                    with closing(page.get_textpage()) as raw_tp:
                        has_text = bool(raw_tp.get_text_bounded().strip())
                    if has_text:
                        tmp = stack.enter_context(closing(pdfium.PdfDocument.new()))
                        # Copy page so inherited /MediaBox and /Resources are explicit before flattening
                        tmp.import_pages(page.parent, [self.dataset.pdf_page])
                        with closing(tmp[0]) as flat:
                            for j in range(pdfium_c.FPDFPage_GetAnnotCount(flat)):
                                a = pdfium_c.FPDFPage_GetAnnot(flat, j)
                                flags = pdfium_c.FPDFAnnot_GetFlags(a)
                                new = (
                                    (flags | pdfium_c.FPDF_ANNOT_FLAG_HIDDEN)
                                    if flags & pdfium_c.FPDF_ANNOT_FLAG_NOVIEW
                                    else flags
                                ) & ~pdfium_c.FPDF_ANNOT_FLAG_INVISIBLE
                                if new != flags:
                                    pdfium_c.FPDFAnnot_SetFlags(a, new)
                                pdfium_c.FPDFPage_CloseAnnot(a)
                            ok = (
                                pdfium_c.FPDFPage_Flatten(flat, pdfium_c.FLAT_NORMALDISPLAY) == pdfium_c.FLATTEN_SUCCESS
                            )
                        if ok:
                            text_page = stack.enter_context(closing(tmp[0]))
                    break

            cx1, cy1, cx2, cy2 = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int()

            def to_px(left: float, bottom: float, right: float, top: float) -> tuple[float, float, float, float]:
                pdfium_c.FPDF_PageToDevice(page.raw, 0, 0, width, height, 0, left, top, cx1, cy1)
                pdfium_c.FPDF_PageToDevice(page.raw, 0, 0, width, height, 0, right, bottom, cx2, cy2)
                return (
                    float(max(0, min(cx1.value, cx2.value))),
                    float(max(0, min(cy1.value, cy2.value))),
                    float(min(width, max(cx1.value, cx2.value))),
                    float(min(height, max(cy1.value, cy2.value))),
                )

            words: list[tuple[str, list[list[float]], int]] = []
            rot_rad = math.radians(text_page.get_rotation())
            angles: Counter[int] = Counter()
            bad = ctrl = 0
            cmaps: dict[str, dict[int, str] | None] | None = None
            font_buf, font_flags = ctypes.create_string_buffer(256), ctypes.c_int()
            with closing(text_page.get_textpage()) as tp:
                cur_chars: list[str] = []
                cur_box: list[float] | None = None
                prev_box: tuple[float, float, float, float] | None = None
                run = -1  # PDFium text line, so columns stay apart; raster words count lines from 0
                box, ox, oy = pdfium_c.FS_RECTF(), ctypes.c_double(), ctypes.c_double()

                def flush():
                    nonlocal cur_box, prev_box
                    if cur_chars and cur_box is not None:
                        x1, y1, x2, y2 = cur_box
                        if x2 > x1 and y2 > y1:
                            words.append(("".join(cur_chars), [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], run))
                    cur_chars.clear()
                    cur_box = prev_box = None

                for idx in range(n_chars := tp.count_chars()):
                    code = pdfium_c.FPDFText_GetUnicode(tp.raw, idx)
                    map_err = pdfium_c.FPDFText_HasUnicodeMapError(tp.raw, idx) == 1
                    ch = ""
                    if map_err:
                        if cmaps is None:
                            pdf_path = (
                                self.dataset.files[self.dataset.count] if getattr(self.dataset, "files", None) else ""
                            )
                            if pdf_path not in self._cmap_cache:
                                self._cmap_cache[pdf_path] = _pdf_tounicode(pdf_path) if pdf_path else {}
                            cmaps = self._cmap_cache[pdf_path]
                        if cmaps and pdfium_c.FPDFText_GetFontInfo(
                            tp.raw, idx, font_buf, 256, ctypes.byref(font_flags)
                        ):
                            fname = font_buf.value.decode("latin1", "replace")
                            if (cmap := cmaps.get(fname)) and (rep := cmap.get(code)):
                                if any(c == "\ufffd" or (ord(c) < 32 and c not in "\t\n\v\f\r") for c in rep):
                                    code = 0xFFFD
                                else:
                                    ch, map_err = rep, False
                    is_ctrl = not ch and (code == 0xFFFD or (code < 32 and code not in {2, 9, 10, 11, 12, 13}))
                    ctrl += is_ctrl
                    bad += is_ctrl or map_err
                    if not ch:
                        if code == 2:
                            code = 45 if pdfium_c.FPDFText_IsHyphen(tp.raw, idx) == 1 else 0
                        ch = "" if not code or 0xD800 <= code <= 0xDFFF else chr(code)
                    if not ch or ch.isspace():
                        flush()
                        run -= ch in {"\n", "\r"}
                        continue
                    # Use font height so dashes and short punctuation stay on their text line
                    if not pdfium_c.FPDFText_GetLooseCharBox(tp.raw, idx, box):
                        continue
                    left, bottom, right, top = box.left, box.bottom, box.right, box.top
                    c_ang = pdfium_c.FPDFText_GetCharAngle(tp.raw, idx)
                    ux, uy = (0.0, 1.0) if not c_ang else (math.sin(c_ang), math.cos(c_ang))
                    if min(abs(ux), abs(uy)) < 0.01 and pdfium_c.FPDFText_GetCharOrigin(tp.raw, idx, ox, oy):
                        horiz = abs(uy) >= abs(ux)
                        lo, hi, o, pos = (bottom, top, oy.value, uy > 0) if horiz else (left, right, ox.value, ux > 0)
                        if hi > lo and (o - lo if pos else hi - o) > 0.45 * (hi - lo):
                            t0, t1 = tp.get_charbox(idx)[horiz::2]
                            if t1 > t0:  # trim fake math-font descent; keep tight box for top-origin glyphs (√, ∑, ∫)
                                cut = (4 * o - (hi if pos else lo)) / 3
                                a, b = (t0, t1) if (t0 < cut if pos else t1 > cut) else (cut, hi) if pos else (lo, cut)
                                left, bottom, right, top = (left, a, right, b) if horiz else (a, bottom, b, top)
                    x1, y1, x2, y2 = to_px(left, bottom, right, top)
                    if x2 <= x1 and y2 <= y1:
                        continue
                    ang = rot_rad + c_ang
                    angles[round(math.degrees(ang)) % 360] += 1
                    if prev_box is not None:
                        px1, py1, px2, py2 = prev_box
                        ch_s = max(px2 - px1, py2 - py1, x2 - x1, y2 - y1, 1.0)
                        vert = bool(ang) and abs(math.sin(ang)) > abs(math.cos(ang))
                        dx, dy = max(0.0, x1 - px2, px1 - x2), max(0.0, y1 - py2, py1 - y2)
                        if (dx > 0.35 * ch_s or dy > 0.6 * ch_s) if vert else (dy > 0.35 * ch_s or dx > 0.6 * ch_s):
                            flush()
                    cur_chars.append(ch)
                    prev_box = (x1, y1, x2, y2)
                    cur_box = (
                        [x1, y1, x2, y2]
                        if cur_box is None
                        else [min(cur_box[0], x1), min(cur_box[1], y1), max(cur_box[2], x2), max(cur_box[3], y2)]
                    )
                flush()

            if bad > 0.2 * n_chars or ctrl > 0.01 * n_chars:
                words.clear()  # corrupted ToUnicode CMap; fall back to neural OCR
            pdf_angle = math.radians(angles.most_common(1)[0][0]) if angles else 0.0
            objs = list(text_page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE, pdfium_c.FPDF_PAGEOBJ_FORM]))
            wrap = (
                max(
                    (i for i, o in enumerate(objs) if o.level == 0 and o.type == pdfium_c.FPDF_PAGEOBJ_FORM), default=-1
                )
                if pdfium_c.FPDFPage_CountObjects(text_page) > pdfium_c.FPDFPage_CountObjects(page)
                else -1
            )
            img_boxes, top_form = [], None
            for i, obj in enumerate(objs):
                if i == wrap:
                    top_form = None
                    continue
                level = obj.level - (wrap >= 0 and i > wrap)
                if level == 0:
                    top_form = obj if obj.type == pdfium_c.FPDF_PAGEOBJ_FORM else None
                    target = obj if obj.type == pdfium_c.FPDF_PAGEOBJ_IMAGE else None
                elif obj.type == pdfium_c.FPDF_PAGEOBJ_IMAGE and top_form is not None:
                    target, top_form = top_form, None
                else:
                    continue
                if target is not None:
                    x1, y1, x2, y2 = to_px(*target.get_bounds())
                    if x2 - x1 >= 20 and y2 - y1 >= 20:
                        while hit := [
                            i
                            for i, b in enumerate(img_boxes)
                            if b[0] <= x2 + 1 and x1 <= b[2] + 1 and b[1] <= y2 + 1 and y1 <= b[3] + 1
                        ]:
                            for b in [img_boxes.pop(i) for i in reversed(hit)]:
                                x1, y1, x2, y2 = min(x1, b[0]), min(y1, b[1]), max(x2, b[2]), max(y2, b[3])
                        img_boxes.append((x1, y1, x2, y2))
        pad2 = 2 * self._CROP_PAD
        crop_only = sum((b[2] - b[0] + pad2) * (b[3] - b[1] + pad2) for b in img_boxes) < 0.5 * width * height
        self._pdf_meta[page_path] = (words, img_boxes, pdf_angle, crop_only)

    def inference(self, im: torch.Tensor, *args, **kwargs):
        """Skip full-page neural inference for digital, crop-only hybrid, and blank PDF pages."""
        self._pdf_batch = [self._pdf_meta.pop(p, None) for p in self.batch[0]]
        if all(
            m is not None and ((m[0] and m[3]) or (not m[0] and (im0 == im0[0, 0]).all()))
            for m, im0 in zip(self._pdf_batch, self.batch[1])
        ):
            return None
        return super().inference(im, *args, **kwargs)

    def pre_transform(self, im: list[np.ndarray]) -> list[np.ndarray]:
        """Letterbox images without upscaling smaller inputs."""
        lb = LetterBox(self.imgsz, auto=len({x.shape for x in im}) == 1 and self.args.rect, scaleup=False, stride=32)
        return [lb(image=x) for x in im]

    @staticmethod
    def lines(polygons: np.ndarray, rtl: np.ndarray | None = None, runs: list | None = None) -> list[list[int]]:
        """Group words by approximate baseline, splitting at gaps over 1.25 text heights, or 0.5 where `runs` differ."""
        if not len(polygons):
            return []
        xs, ys = np.asarray(polygons).transpose(2, 0, 1)
        left, right, heights = xs.min(1), xs.max(1), np.ptp(ys, axis=1)
        baselines = ys.mean(1) + 0.25 * heights  # leave room for descenders below the baseline
        bands = []
        for i in np.lexsort((left, baselines)).tolist():
            y, h = float(baselines[i]), float(heights[i])
            if bands and abs(y - bands[-1][0]) <= max(min(h, bands[-1][1]), 1.0) * 0.55:
                band = bands[-1]
                band[0] = (band[0] * len(band[2]) + y) / (len(band[2]) + 1)
                band[1] = max(band[1], h)
                band[2].append(i)
            else:
                bands.append([y, h, [i]])
        out = []
        for _, h, indices in sorted(bands, key=lambda b: b[0]):
            indices.sort(key=left.__getitem__)
            segs = [indices[:1]]
            for p, i in zip(indices, indices[1:]):
                if left[i] - right[p] > (1.25 if runs is None or runs[i] == runs[p] else 0.5) * h:
                    segs.append([i])
                else:
                    segs[-1].append(i)
            out.extend(
                [s[::-1] if any(rtl[i] for i in s) else s for s in segs[::-1]]
                if rtl is not None and any(rtl[i] for i in indices)
                else segs
            )
        return out

    @torch.no_grad()
    def _read_features(
        self, boxes_lb: np.ndarray, polygons: np.ndarray, confs: list[float], p0: torch.Tensor, p2: torch.Tensor
    ) -> list[dict[str, Any]]:
        """Read oriented word detections directly from shared (P0, P2) features without cropping raw pixels."""
        if not len(polygons):
            return []
        _, _, w, h, a = boxes_lb.T
        weight = np.where(w >= 2 * h, w - h, 0)
        if (weight * np.cos(2 * a)).sum() < 0 and weight.sum() <= 0.3 * w.sum():
            weight *= w >= 2 * np.median(h)
        angle = float(0.5 * np.arctan2((weight * np.sin(2 * a)).sum(), (weight * np.cos(2 * a)).sum()))
        turns = np.floor((angle - boxes_lb[:, 4]) / (math.pi / 2) + 0.5)
        flip = (turns % 2) > 0
        pad = 0.30 * np.minimum(boxes_lb[:, 2], boxes_lb[:, 3])
        crops = torch.as_tensor(
            np.stack(
                (
                    boxes_lb[:, 0],
                    boxes_lb[:, 1],
                    np.where(flip, boxes_lb[:, 3], boxes_lb[:, 2]) + pad,
                    np.where(flip, boxes_lb[:, 2], boxes_lb[:, 3]) + pad,
                    boxes_lb[:, 4] + turns * (math.pi / 2),
                ),
                1,
            ),
            device=p0.device,
            dtype=torch.float32,
        )

        def sample(feat: torch.Tensor, rois: torch.Tensor, out_h: int, out_w: int, stride: int, aw: torch.Tensor):
            x, y, rw, rh, t = rois.T[:, :, None, None].unbind(0)
            dx = rw * ((torch.arange(out_w, device=x.device, dtype=x.dtype) + 0.5) / out_w - 0.5)
            dy = rh * ((torch.arange(out_h, device=x.device, dtype=x.dtype)[:, None] + 0.5) / out_h - 0.5)
            pts = torch.stack((x + dx * t.cos() - dy * t.sin(), y + dx * t.sin() + dy * t.cos()), -1)
            grid = ((pts / stride + 0.5) * (2.0 / pts.new_tensor([feat.shape[-1], feat.shape[-2]])) - 1.0).to(
                feat.dtype
            )
            out = F.grid_sample(feat, grid.reshape(1, -1, out_w, 2), align_corners=False)
            mask = (torch.arange(out_w, device=feat.device)[None, None, None, :] * stride) >= aw[:, None, None, None]
            return out.reshape(feat.shape[1], -1, out_h, out_w).transpose(0, 1).contiguous().masked_fill_(
                mask, 0.0
            ), mask

        vocab, n_vocab = self.model.vocab, len(self.model.vocab)

        def decode_crops(cr: torch.Tensor) -> tuple[list[str], list[float]]:
            width = (48 * cr[:, 2] / cr[:, 3].clamp(min=1.0)).round().long().clamp(1, 3200)
            groups: dict[int, list[int]] = {}
            for i, wi in enumerate(width.tolist()):
                bw = (
                    next((b for b in (192, 320, 512, 768, 1024) if wi <= b), math.ceil(wi / 64) * 64)
                    if p0.is_cuda
                    else max(192, math.ceil(wi / 64) * 64)
                )
                groups.setdefault(bw, []).append(i)
            words, scores, batches, cap = [""] * len(cr), cr.new_zeros(len(cr)), [], (32768 if p0.is_cuda else 4096)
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
                    v1 = (torch.arange(bw // 2, device=aw.device)[None, :] < ((aw + 1) // 2)[:, None]).to(f0.dtype)[
                        :, None, None
                    ]
                    seq, sc = self.model._head_run(f0, f2, v1, (~m2).to(f2.dtype))
                    scores[ids] = sc.to(device=scores.device, dtype=torch.float32)
                    batches.append((chunk, seq.clone()))
            for chunk, seq in batches:
                for idx, row in zip(chunk, seq.cpu().tolist()):
                    words[idx] = "".join(vocab[c] for c in row if 0 < c < n_vocab)
            return words, scores.cpu().tolist()

        words, scores_list = decode_crops(crops)
        top = torch.topk(crops[:, 2], min(8, len(crops))).indices.tolist()
        if (top_sum := sum(scores_list[i] for i in top)) < 0.84 * len(top):
            opp = crops[top].clone()
            opp[:, 4] += math.pi
            if sum(decode_crops(opp)[1]) > top_sum:
                angle += math.pi
                crops[:, 4] += math.pi
                words, scores_list = decode_crops(crops)
        kept_idx = [i for i in range(len(words)) if words[i] and scores_list[i] >= 0.6]
        items = [
            {
                "text": self._LTR_RUN.sub(lambda m: m.group(0)[::-1], words[i][::-1])
                if _is_rtl(words[i])
                else words[i],
                "confidence": scores_list[i],
                "detection_confidence": confs[i],
                "detection_index": i,
                "polygon": polygons[i].tolist(),
            }
            for i in kept_idx
        ]
        polys_k = polygons[kept_idx] if kept_idx else polygons[:0]
        if len(items) > 1:
            x0, y0 = polys_k[:, :, 0].min(1), polys_k[:, :, 1].min(1)
            x1, y1 = polys_k[:, :, 0].max(1), polys_k[:, :, 1].max(1)
            areas = np.maximum(
                np.linalg.norm(polys_k[:, 1] - polys_k[:, 0], axis=1)
                * np.linalg.norm(polys_k[:, 2] - polys_k[:, 1], axis=1),
                1.0,
            )
            cleans = [
                re.sub(r"\W+", "", unicodedata.normalize("NFKC", it["text"]).casefold()) or it["text"].strip()
                for it in items
            ]
            keep = np.ones(len(items), dtype=bool)
            order = np.lexsort(([-it["confidence"] for it in items], -areas))
            for pos, i in enumerate(order):
                if not keep[i]:
                    continue
                rem = order[pos + 1 :]
                rem = rem[keep[rem]]
                if not len(rem):
                    break
                inter = np.maximum(0.0, np.minimum(x1[i], x1[rem]) - np.maximum(x0[i], x0[rem])) * np.maximum(
                    0.0, np.minimum(y1[i], y1[rem]) - np.maximum(y0[i], y0[rem])
                )
                for j in rem[inter >= 0.65 * areas[rem]]:
                    ov = cv2.intersectConvexConvex(polys_k[i], polys_k[j])[0] / areas[j]
                    if ov >= 0.88 or (ov >= 0.65 and cleans[j] and cleans[j] in cleans[i]):
                        keep[j] = False
            items, polys_k = [it for it, k in zip(items, keep) if k], polys_k[keep]
        return self._order_texts(items, polys_k, angle)

    @classmethod
    def _order_texts(
        cls, items: list[dict[str, Any]], polygons: np.ndarray, angle: float = 0.0, runs: list | None = None
    ) -> list[dict[str, Any]]:
        """Order word records into reading-order lines, reversing RTL lines containing Arabic script."""
        if not items:
            return []
        rot = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        rtl = np.array([_is_rtl(it["text"]) for it in items], dtype=bool)
        return [
            {**items[i], "line": k}
            for k, line in enumerate(cls.lines(polygons @ rot if angle else polygons, rtl, runs))
            for i in line
        ]

    def _nms(self, raw_pred: torch.Tensor) -> list[torch.Tensor]:
        """Apply rotated NMS to raw OCR detector output."""
        a = self.args
        return nms.non_max_suppression(
            raw_pred.float(), a.conf, a.iou, a.classes, a.agnostic_nms, max_det=a.max_det, nc=1, rotated=True
        )

    def _decode(
        self, pred: torch.Tensor, p0: torch.Tensor, p2: torch.Tensor, im_hw: tuple[int, int], orig_img: np.ndarray
    ) -> tuple[torch.Tensor, list[dict[str, Any]]]:
        """Scale rotated detections to `orig_img` coordinates and read their text from `(p0, p2)`."""
        if not len(pred):
            return torch.empty((0, 7), device=self.device), []
        rboxes = torch.cat([pred[:, :4], pred[:, -1:]], dim=-1)
        boxes_lb = ops.xyxyxyxy2xywhr(ops.xywhr2xyxyxyxy(rboxes.cpu().numpy()))
        rboxes_orig = rboxes.clone()
        r = min(im_hw[0] / orig_img.shape[0], im_hw[1] / orig_img.shape[1], 1.0)
        nh, nw = max(round(orig_img.shape[0] * r), 1), max(round(orig_img.shape[1] * r), 1)
        ratio_pad = (
            (nh / orig_img.shape[0], nw / orig_img.shape[1]),
            (round((im_hw[1] - nw) / 2 - 0.1), round((im_hw[0] - nh) / 2 - 0.1)),
        )
        rboxes_orig[:, :4] = ops.scale_boxes(im_hw, rboxes_orig[:, :4], orig_img.shape, ratio_pad=ratio_pad, xywh=True)
        obb = torch.cat([rboxes_orig, pred[:, 4:6]], dim=-1)
        polygons = ops.xywhr2xyxyxyxy(rboxes_orig.cpu().numpy()).astype(np.float32)
        return obb, self._read_features(boxes_lb, polygons, pred[:, 4].cpu().tolist(), p0, p2)

    def _ocr_crops(self, orig_img: np.ndarray, boxes: list[tuple[float, float, float, float]]) -> list[dict[str, Any]]:
        """Run cached OCR on merged raster image crops of a hybrid PDF page."""
        pad, texts, line_off = self._CROP_PAD, [], 0
        for box in boxes:
            ix1, iy1, ix2, iy2 = map(int, box)
            crop = orig_img[iy1:iy2, ix1:ix2]
            if (crop == crop[0, 0]).all():
                continue
            key = (crop.shape[0], crop.shape[1], hashlib.blake2b(crop.tobytes(), digest_size=16).digest())
            if (words := self._crop_cache.get(key)) is None:
                padded = cv2.copyMakeBorder(crop, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                im = self.preprocess([padded])
                raw_pred, cp0, cp2 = self.model(im)
                words = self._decode(self._nms(raw_pred)[0], cp0, cp2, im.shape[2:], padded)[1]
                if len(self._crop_cache) >= 256:
                    self._crop_cache.pop(next(iter(self._crop_cache)))
                self._crop_cache[key] = words
            if words:
                ox, oy = ix1 - pad, iy1 - pad
                texts.extend(
                    {**d, "line": d["line"] + line_off, "polygon": [[px + ox, py + oy] for px, py in d["polygon"]]}
                    for d in words
                )
                line_off += max(d["line"] for d in words) + 1
        return texts

    def postprocess(self, preds, img, orig_imgs):
        """Apply rotated NMS, read oriented words (or PDF text + raster OCR), and return Results with `.texts`."""
        orig_imgs = self._orig_images(orig_imgs)
        pdf_batch = getattr(self, "_pdf_batch", None)
        self._pdf_batch = None
        if not pdf_batch or len(pdf_batch) != len(orig_imgs):
            pdf_batch = [None] * len(orig_imgs)
        empty = torch.empty((0, 7), device=self.device)
        if preds is not None:
            raw_pred, p0, p2 = preds
            dets = self._nms(raw_pred)
        else:
            dets, p0, p2 = [empty for _ in orig_imgs], None, None

        parse = (
            self.model.model.parse if self.model.format == "pt" and self.model.model.document and TORCH_2_0 else None
        )
        results = []
        for i, (pred, orig_img, img_path, pdf_info) in enumerate(zip(dets, orig_imgs, self.batch[0], pdf_batch)):
            pdf_words, img_boxes, pdf_angle, crop_only = pdf_info if pdf_info is not None else ([], [], 0.0, False)
            if pdf_words and crop_only:
                obb, texts = empty, self._ocr_crops(orig_img, img_boxes)
            elif p0 is not None:
                obb, texts = self._decode(pred, p0[i : i + 1], p2[i : i + 1], img.shape[2:], orig_img)
            else:
                obb, texts = empty, []

            if pdf_words:  # pure digital PDF or hybrid PDF (digital text layer + neural OCR inside raster boxes)
                kept = []
                if texts:
                    pdf_boxes = np.array([(p[0][0], p[0][1], p[2][0], p[2][1]) for _, p, _ in pdf_words], np.float32)
                    ocr_polys = np.array([w["polygon"] for w in texts], np.float32)
                    ocr_boxes = np.concatenate([ocr_polys.min(1), ocr_polys.max(1)], 1)
                    side = [np.minimum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]) for b in (pdf_boxes, ocr_boxes)]
                    covered = (bbox_ioa(pdf_boxes, ocr_boxes) * (side[0][:, None] <= 3 * side[1])).sum(0) >= 0.5
                    for w, poly, cov in zip(texts, ocr_polys, covered):
                        cx, cy = poly.mean(0).tolist()
                        if not cov and (
                            crop_only or any(x1 <= cx <= x2 and y1 <= cy <= y2 for x1, y1, x2, y2 in img_boxes)
                        ):
                            kept.append(w)
                merged = [
                    {"text": txt, "confidence": 1.0, "detection_confidence": 1.0, "detection_index": j, "polygon": poly}
                    for j, (txt, poly, _) in enumerate(pdf_words)
                ] + [{**w, "detection_index": len(pdf_words) + j} for j, w in enumerate(kept)]
                polys = np.array([m["polygon"] for m in merged], dtype=np.float32)
                runs = [run for *_, run in pdf_words] + [w["line"] for w in kept]
                texts = self._order_texts(merged, polys, pdf_angle, runs)
                xywhr = torch.as_tensor(ops.xyxyxyxy2xywhr(polys), device=self.device, dtype=torch.float32)
                dconfs = torch.tensor(
                    [[m["detection_confidence"], 0.0] for m in merged], device=self.device, dtype=torch.float32
                )
                obb = torch.cat([xywhr, dconfs], dim=-1)

            blocks = lru_cache(1)(partial(parse, orig_img, texts, max(self.imgsz))) if parse else None
            results.append(
                Results(orig_img, path=img_path, names=self.model.names, obb=obb, texts=texts, blocks=blocks)
            )
        return results
