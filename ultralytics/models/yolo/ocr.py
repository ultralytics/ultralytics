# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import json
import math
import os
import re
import threading
import unicodedata
import uuid
from copy import deepcopy
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ultralytics import __version__
from ultralytics.data.augment import LetterBox
from ultralytics.engine.results import Results
from ultralytics.models.yolo.obb.predict import OBBPredictor
from ultralytics.nn.backends.base import BaseBackend
from ultralytics.nn.tasks import OBBModel
from ultralytics.utils import ARM64, DEFAULT_CFG, DEFAULT_CFG_DICT, LINUX, LOGGER, WINDOWS, YAML, cpu_threads, nms, ops
from ultralytics.utils.checks import check_requirements, check_tensorrt, check_version
from ultralytics.utils.torch_utils import TORCH_2_0, TORCH_2_5, select_device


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
        self.det, self.stem = det, stem
        self.route = tuple(det.save)
        self.p2_lin = nn.Conv2d(p2_w.shape[1], p2_w.shape[0], 1, bias=False)
        self.p2_lin.weight.data.copy_(p2_w)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        y: list[torch.Tensor | None] = []
        x, p0 = self.stem(x)
        y.append(x if 0 in self.route else None)
        p2 = x
        for i in range(1, len(self.det.model)):
            m = self.det.model[i]
            inp = x if m.f == -1 else y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(inp)
            if i == 2:
                p2 = self.p2_lin(x)
            y.append(x if i in self.route else None)
        pred = x[0] if isinstance(x, (tuple, list)) else x
        return pred, p0, p2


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
            _Stage(a, b, fc_mid, se_mid, 2 if idx in stride2 else 1) for idx, (a, b, fc_mid, se_mid) in enumerate(specs)
        ]
        self.c0, self.p2c = c0, p2c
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


class _TRTRunner:
    """Minimal dynamic-shape TensorRT 10+ execution wrapper with zero-copy GPU buffers and dedicated CUDA stream."""

    def __init__(self, blob: bytes, device: torch.device):
        import tensorrt as trt

        from ultralytics.utils.export.engine import get_tensorrt_logger

        self.device = device
        dmap = {
            trt.float32: torch.float32,
            trt.float16: torch.float16,
            trt.int32: torch.int32,
            trt.int64: torch.int64,
            trt.bool: torch.bool,
        }
        with torch.cuda.device(device):
            self.engine = trt.Runtime(get_tensorrt_logger()).deserialize_cuda_engine(blob)
            if self.engine is None:
                raise RuntimeError("Failed to deserialize TensorRT engine; rebuild on this GPU and TensorRT.")
            self.context = self.engine.create_execution_context()
            self.stream = torch.cuda.Stream(device)
        self.inputs: list[str] = []
        self.outputs: list[str] = []
        self.dtypes: dict[str, torch.dtype] = {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            self.dtypes[name] = dmap[self.engine.get_tensor_dtype(name)]
            (self.inputs if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT else self.outputs).append(name)

    def __call__(self, *args: torch.Tensor) -> list[torch.Tensor]:
        with torch.cuda.device(self.device):
            cur = torch.cuda.current_stream(self.device)
            self.stream.wait_stream(cur)
            with torch.cuda.stream(self.stream):
                kept = []
                for name, t in zip(self.inputs, args):
                    t = t.to(device=self.device, dtype=self.dtypes[name]).contiguous()
                    kept.append(t)
                    if not self.context.set_input_shape(name, tuple(t.shape)):
                        raise ValueError(f"Input shape {tuple(t.shape)} for '{name}' exceeds TensorRT profile.")
                    self.context.set_tensor_address(name, t.data_ptr())
                outs = []
                for name in self.outputs:
                    buf = torch.empty(
                        tuple(self.context.get_tensor_shape(name)), dtype=self.dtypes[name], device=self.device
                    )
                    buf.record_stream(cur)
                    self.context.set_tensor_address(name, buf.data_ptr())
                    outs.append(buf)
                if not self.context.execute_async_v3(self.stream.cuda_stream):
                    raise RuntimeError("TensorRT inference execution failed.")
            cur.wait_stream(self.stream)
            return outs


def _hw_bf16_cpu() -> bool:
    """Return True when the host CPU has hardware BF16 instructions (Intel AMX or AVX-512 BF16)."""
    return TORCH_2_0 and (
        getattr(torch.cpu, "_is_amx_tile_supported", lambda: False)()
        or getattr(torch.cpu, "_is_avx512_bf16_supported", lambda: False)()
    )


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
        det.load_state_dict(ckpt["detector"], strict=False)
        det.model[0] = nn.Identity()
        det.model[-1].dynamic = True
        ds = ckpt["detail_stem"]
        stem = _DetailStem(ds["p0_conv.weight"].shape[0], ds["orig.weight"].shape[0]).eval()
        stem.load_state_dict(ds)
        self.det = _DetNet(det, stem, ckpt["p2_lin"].float()).eval()
        self.head = _Head(ckpt["head"], ckpt.get("attn_heads")).float().eval()
        self.head.load_state_dict(ckpt["head"])
        self.vocab = list(ckpt["vocab"])
        self.yaml = ckpt["yaml"]
        self.pt_path = pt_path
        self.stride = torch.tensor([32.0])
        self.ckpt_max_det = 2048
        imgsz = int(ckpt.get("imgsz", 1920))
        self.args = {**DEFAULT_CFG_DICT, "task": "ocr", "imgsz": imgsz, "max_det": 2048}
        self.eval()
        if device is not None:
            self.to(device)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run single-backbone detection and shared (P0, P2) feature extraction."""
        return self.det(x)

    def export(
        self,
        format: str = "openvino",
        output: str | Path | None = None,
        workspace: float = 4.0,
        device: str | int | None = None,
        **kwargs: Any,
    ) -> Path:
        """Export this `.pt` OCR model to a presaved OpenVINO directory or single-file TensorRT `.engine`."""
        fmt = format.lower().strip()
        src_path = Path(self.pt_path)
        raw_imgsz = kwargs.get("imgsz") or self.args.get("imgsz", 1920)
        imgsz = max(int(x) for x in raw_imgsz) if isinstance(raw_imgsz, (list, tuple)) else int(raw_imgsz)
        workspace = 4.0 if workspace is None else workspace
        if fmt == "openvino":
            check_requirements("openvino>=2024.0.0")
            import openvino as ov

            out_dir = Path(output) if output else src_path.with_name(f"{src_path.stem}_openvino_model")
            out_dir.mkdir(parents=True, exist_ok=True)
            det_cpu = deepcopy(self.det).to("cpu", torch.float32).eval()
            head_cpu = deepcopy(self.head).to("cpu", torch.float32).eval()
            det_cpu.det.model[-1].dynamic = det_cpu.det.model[-1].export = True
            with torch.no_grad():
                ts_det = torch.jit.trace(det_cpu, torch.randn(1, 3, 640, 640), strict=False, check_trace=False)
                ov.save_model(
                    ov.convert_model(ts_det, input=[ov.PartialShape([1, 3, -1, -1])]),
                    str(out_dir / "det.xml"),
                    compress_to_fp16=True,
                )
                ex = (
                    torch.randn(2, head_cpu.c0, 48, 256),
                    torch.randn(2, head_cpu.p2c, 12, 64),
                    torch.ones(2, 1, 1, 128),
                    torch.ones(2, 1, 1, 64),
                )
                ts_head = torch.jit.trace(head_cpu, ex, strict=False, check_trace=False)
                ov.save_model(
                    ov.convert_model(
                        ts_head,
                        input=[
                            ov.PartialShape([-1, head_cpu.c0, 48, -1]),
                            ov.PartialShape([-1, head_cpu.p2c, 12, -1]),
                            ov.PartialShape([-1, 1, 1, -1]),
                            ov.PartialShape([-1, 1, 1, -1]),
                        ],
                    ),
                    str(out_dir / "head.xml"),
                    compress_to_fp16=True,
                )
            YAML.save(
                out_dir / "metadata.yaml",
                {
                    "task": "ocr",
                    "format": "yolo26-ocr-v1",
                    "imgsz": [imgsz, imgsz],
                    "names": {0: "text"},
                    "vocab": self.vocab,
                    "version": __version__,
                },
            )
            LOGGER.info(f"Exported OpenVINO OCR checkpoint to '{out_dir}'")
            return out_dir

        if fmt in {"engine", "tensorrt"}:
            dev = select_device(
                device if device is not None else (0 if torch.cuda.is_available() else "cpu"), verbose=False
            )
            if dev.type != "cuda":
                raise ValueError(f"TensorRT export requires a CUDA device, got device={dev}.")
            check_tensorrt()
            check_requirements("onnx>=1.12.0,<2.0.0")
            import tensorrt as trt

            from ultralytics.utils.export.engine import get_tensorrt_logger

            check_version(trt.__version__, ">=10.0.0", hard=True)
            out_path = Path(output) if output else src_path.with_suffix(".engine")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            tag = uuid.uuid4().hex
            det_onnx = out_path.with_name(f".{tag}_det.onnx")
            head_onnx = out_path.with_name(f".{tag}_head.onnx")
            tmp_eng = out_path.with_name(f".{tag}.engine.tmp")
            exp_kw = {"opset_version": 17, **({"dynamo": False} if TORCH_2_5 else {})}

            def _build(mod, sample, onnx_p, in_names, out_names, dyn, profiles) -> bytes:
                torch.onnx.export(
                    mod, sample, str(onnx_p), input_names=in_names, output_names=out_names, dynamic_axes=dyn, **exp_kw
                )
                logger = get_tensorrt_logger()
                builder = trt.Builder(logger)
                config = builder.create_builder_config()
                config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace * (1 << 30)))
                net = builder.create_network(0)
                parser = trt.OnnxParser(net, logger)
                if not parser.parse_from_file(str(onnx_p)):
                    raise RuntimeError(
                        f"TensorRT ONNX parse failed: {[str(parser.get_error(i)) for i in range(parser.num_errors)]}"
                    )
                prof = builder.create_optimization_profile()
                for name, (mn, opt, mx) in profiles.items():
                    prof.set_shape(name, mn, opt, mx)
                config.add_optimization_profile(prof)
                blob = builder.build_serialized_network(net, config)
                if blob is None:
                    raise RuntimeError(f"TensorRT build failed for '{onnx_p}'.")
                return bytes(blob)

            try:
                with torch.no_grad(), torch.cuda.device(dev):
                    det_fp16 = deepcopy(self.det).to(device=dev, dtype=torch.float16).eval()
                    head_fp16 = deepcopy(self.head).to(device=dev, dtype=torch.float16).eval()
                    det_fp16.det.model[-1].dynamic = det_fp16.det.model[-1].export = True
                    c0, p2c = head_fp16.c0, head_fp16.p2c
                    det_b = _build(
                        det_fp16,
                        torch.randn(1, 3, 1280, 1280, device=dev, dtype=torch.float16),
                        det_onnx,
                        ["images"],
                        ["pred", "p0", "p2"],
                        {
                            "images": {2: "h", 3: "w"},
                            "pred": {2: "n"},
                            "p0": {2: "h", 3: "w"},
                            "p2": {2: "h4", 3: "w4"},
                        },
                        {"images": ((1, 3, 32, 32), (1, 3, 1280, 1920), (1, 3, 2048, 2048))},
                    )
                    head_b = _build(
                        head_fp16,
                        (
                            torch.randn(4, c0, 48, 256, device=dev, dtype=torch.float16),
                            torch.randn(4, p2c, 12, 64, device=dev, dtype=torch.float16),
                            torch.ones(4, 1, 1, 128, device=dev, dtype=torch.float16),
                            torch.ones(4, 1, 1, 64, device=dev, dtype=torch.float16),
                        ),
                        head_onnx,
                        ["f0", "f2", "v1", "v2"],
                        ["tokens", "scores"],
                        {
                            "f0": {0: "b", 3: "w"},
                            "f2": {0: "b", 3: "w4"},
                            "v1": {0: "b", 3: "w2"},
                            "v2": {0: "b", 3: "w4"},
                            "tokens": {0: "b", 1: "t"},
                            "scores": {0: "b"},
                        },
                        {
                            "f0": ((1, c0, 48, 64), (16, c0, 48, 256), (64, c0, 48, 3200)),
                            "f2": ((1, p2c, 12, 16), (16, p2c, 12, 64), (64, p2c, 12, 800)),
                            "v1": ((1, 1, 1, 32), (16, 1, 1, 128), (64, 1, 1, 1600)),
                            "v2": ((1, 1, 1, 16), (16, 1, 1, 64), (64, 1, 1, 800)),
                        },
                    )
                    meta_b = json.dumps(
                        {
                            "task": "ocr",
                            "format": "yolo26-ocr-v1",
                            "imgsz": [imgsz, imgsz],
                            "names": {0: "text"},
                            "det_bytes": len(det_b),
                            "trt": trt.__version__,
                            "sm": "".join(map(str, torch.cuda.get_device_capability(dev))),
                            "vocab": self.vocab,
                            "version": __version__,
                        },
                        ensure_ascii=False,
                    ).encode("utf-8")
                    tmp_eng.write_bytes(len(meta_b).to_bytes(4, "little") + meta_b + det_b + head_b)
                    os.replace(tmp_eng, out_path)
            finally:
                for f in (det_onnx, head_onnx, tmp_eng):
                    f.unlink(missing_ok=True)
            LOGGER.info(f"Exported TensorRT OCR engine to '{out_path}' ({out_path.stat().st_size / 1e6:.1f} MB)")
            return out_path

        raise ValueError(f"Unsupported OCR export format '{format}'. Choose 'openvino' or 'engine'.")


class _OCRRuntime:
    """Unified inference backend for PyTorch `.pt`, presaved OpenVINO dir, and presaved TensorRT `.engine` OCR."""

    names = {0: "text"}
    stride = 32
    channels = 3
    dynamic = True
    end2end = False
    base_model = False

    def __init__(self, model: OCRModel | str | Path, device: str | int | None = None, quantize: Any = None):
        self._lock = threading.Lock()
        self.prefetch = False
        self.model: Any = None

        if isinstance(model, OCRModel):
            self.format = "pt"
            self.device = select_device(device, verbose=False)
            self.fp16 = (
                quantize == 16 or (quantize is None and self.device.type == "cuda")
            ) and self.device.type != "cpu"
            dtype = torch.float16 if self.fp16 else torch.float32
            m = deepcopy(model).to(device=self.device, dtype=dtype).eval()
            self.model, self.vocab = m, m.vocab
            self._det_run = m.det
            if self.device.type == "cpu" and _hw_bf16_cpu():

                def _head_bf16(*ts: torch.Tensor):
                    with torch.autocast("cpu", dtype=torch.bfloat16):
                        return m.head(*ts)

                self._head_run = _head_bf16
            else:
                self._head_run = m.head
            return

        path = Path(str(model))
        suf = path.suffix.lower()
        if path.is_dir() or suf == ".xml":
            d = path if path.is_dir() else path.parent
            det_xml, head_xml, meta_p = d / "det.xml", d / "head.xml", d / "metadata.yaml"
            if not (det_xml.exists() and head_xml.exists() and meta_p.exists()):
                raise FileNotFoundError(f"Expected det.xml, head.xml, and metadata.yaml in OpenVINO OCR dir '{d}'.")
            check_requirements("openvino>=2024.0.0")
            import openvino as ov

            meta = YAML.load(meta_p)
            self.vocab = list(meta["vocab"])
            if WINDOWS:
                os.environ.setdefault("ONEDNN_MAX_CPU_ISA", "AVX512_CORE_FP16")
            core = ov.Core()
            name, _, idx = str(device or "CPU").upper().partition(":")
            dev_name = {"CPU": "CPU", "XPU": f"GPU.{idx}" if idx else "GPU", "NPU": "NPU"}.get(name, "CPU")
            if not any(
                dev_name in {x, f"{x}.0"} or x.startswith(f"{dev_name}.") for x in [*core.available_devices, "AUTO"]
            ):
                dev_name = "CPU"
            cfg: dict[str, Any] = {"PERFORMANCE_HINT": "LATENCY"}
            if WINDOWS or (ARM64 and dev_name == "CPU"):
                cfg["INFERENCE_PRECISION_HINT"] = ov.Type.f32
            elif dev_name == "CPU" and _hw_bf16_cpu():
                cfg["INFERENCE_PRECISION_HINT"] = ov.Type.bf16
            c_det = core.compile_model(core.read_model(str(det_xml)), dev_name, cfg)
            if LINUX and dev_name == "CPU":
                native = c_det.get_property("INFERENCE_NUM_THREADS")
                if (threads := cpu_threads(native)) < native:
                    cfg["INFERENCE_NUM_THREADS"] = threads
                    c_det = core.compile_model(core.read_model(str(det_xml)), dev_name, cfg)
            c_head = core.compile_model(core.read_model(str(head_xml)), dev_name, cfg)
            self.format, self.device, self.fp16, self.prefetch = (
                "openvino",
                torch.device("cpu"),
                False,
                dev_name == "CPU",
            )

            def _ov(cm):
                def _run(*ts: torch.Tensor):
                    with self._lock:
                        return tuple(torch.from_numpy(v.copy()) for v in cm([t.numpy() for t in ts]).values())

                return _run

            self._det_run, self._head_run = _ov(c_det), _ov(c_head)
            return

        if suf == ".engine":
            self.device = select_device(device, verbose=False)
            if self.device.type != "cuda":
                raise ValueError(f"TensorRT OCR engine '{path}' requires a CUDA device, got device={self.device}.")
            check_tensorrt()
            import tensorrt as trt

            check_version(trt.__version__, ">=10.0.0", hard=True)
            offset, meta = BaseBackend.engine_header(path)
            if not offset or meta.get("format") != "yolo26-ocr-v1":
                raise ValueError(f"'{path}' is not a valid YOLO26-OCR TensorRT engine.")
            data = path.read_bytes()
            det_end = offset + int(meta["det_bytes"])
            det_trt = _TRTRunner(data[offset:det_end], self.device)
            head_trt = _TRTRunner(data[det_end:], self.device)
            self.format, self.vocab = "engine", list(meta["vocab"])
            self.fp16 = det_trt.dtypes[det_trt.inputs[0]] == torch.float16

            def _trt(r):
                def _run(*ts: torch.Tensor):
                    with self._lock:
                        return tuple(r(*ts))

                return _run

            self._det_run, self._head_run = _trt(det_trt), _trt(head_trt)
            return

        raise ValueError(f"Unsupported YOLO26-OCR model format: '{path}'. Use '.pt', OpenVINO dir, or '.engine'.")

    def eval(self):
        """Return self for BasePredictor compatibility."""
        return self

    def warmup(self, im: torch.Tensor | None = None, imgsz: tuple[int, ...] = (1, 3, 640, 640)) -> None:
        """Warm up runtime once on GPU."""
        if self.device.type != "cpu" and im is not None:
            self._det_run(im[:1])

    def __call__(self, im: torch.Tensor, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run detection and shared (P0, P2) feature extraction."""
        if self.format != "pt" and len(im) > 1:
            return tuple(torch.cat(xs, 0) for xs in zip(*(self._det_run(im[k : k + 1]) for k in range(len(im)))))
        return self._det_run(im)

    def read_head(
        self, f0: torch.Tensor, f2: torch.Tensor, v1: torch.Tensor, v2: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run crop-free CTC recognition head on sampled (P0, P2) features."""
        return self._head_run(f0, f2, v1, v2)


class OCRPredictor(OBBPredictor):
    """Predictor for unified crop-free YOLO26-OCR models returning `Results` with `obb` and `texts`."""

    _LTR_RUN = re.compile(r"[0-9\u0660-\u0669\u06F0-\u06F9A-Za-z.,:/+%-]+")
    default_conf = 0.18
    default_iou = 0.45
    default_max_det = 2048

    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks: dict | None = None):
        """Initialize OCRPredictor with task='ocr'."""
        super().__init__(cfg, overrides, _callbacks)
        self.args.task = "ocr"

    def setup_model(self, model, verbose: bool = True):
        """Initialize PyTorch, OpenVINO, or TensorRT OCR runtime."""
        self.model = _OCRRuntime(model or self.args.model, device=self.args.device, quantize=self.args.quantize)
        self.device = self.model.device
        if self.device.type == "cpu" and self.model.format == "openvino":
            torch.set_num_threads(min(2, torch.get_num_threads()))

    def setup_source(self, source, stride: int | None = None):
        """Enable PDF digital text-layer extraction on LoadImagesAndVideos sources for hybrid PDF OCR."""
        super().setup_source(source, stride)
        if hasattr(self.dataset, "pdf_text"):
            self.dataset.pdf_text = True

    def inference(self, im: torch.Tensor, *args, **kwargs):
        """Skip neural inference for pure digital PDF pages that have embedded text and no raster images."""
        pdf_meta = getattr(self.dataset, "pdf_meta", None)
        self._pdf_batch = [pdf_meta.pop(p, None) if pdf_meta else None for p in self.batch[0]]
        if all(m is not None and m[0] and not m[1] for m in self._pdf_batch):
            return None
        return super().inference(im, *args, **kwargs)

    def pre_transform(self, im: list[np.ndarray]) -> list[np.ndarray]:
        """Letterbox images without upscaling smaller inputs."""
        same = len({x.shape for x in im}) == 1
        lb = LetterBox(self.imgsz, auto=same and self.args.rect, scaleup=False, stride=32)
        return [lb(image=x) for x in im]

    @staticmethod
    def lines(polygons: np.ndarray, rtl: np.ndarray | None = None) -> list[list[int]]:
        """Group words by approximate baseline, splitting lines at gaps wider than 1.25 text heights."""
        if not len(polygons):
            return []
        xs, ys = np.asarray(polygons).transpose(2, 0, 1)
        left, right = xs.min(1), xs.max(1)
        heights = np.ptp(ys, axis=1)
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
        for _, h, indices in sorted(bands, key=lambda band: band[0]):
            indices.sort(key=left.__getitem__)
            segs = [indices[:1]]
            for i in indices[1:]:
                if left[i] - right[segs[-1][-1]] > 1.25 * h:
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

        vocab, n_vocab = self.model.vocab, len(self.model.vocab)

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
                    seq, sc = self.model.read_head(f0, f2, v1, (~m2).to(f2.dtype))
                    scores[ids] = sc.to(device=scores.device, dtype=torch.float32)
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
        kept_idx = [i for i in range(len(words)) if words[i] and scores_list[i] >= 0.6]
        items = [
            {
                "text": (
                    self._LTR_RUN.sub(lambda m: m.group(0)[::-1], words[i][::-1])
                    if any(0x0600 <= ord(c) <= 0x06FF for c in words[i])
                    else words[i]
                ),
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
            texts_n = [unicodedata.normalize("NFKC", it["text"]).strip().casefold() for it in items]
            cleans = [re.sub(r"\W+", "", t) for t in texts_n]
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
                ti, ci = texts_n[i], cleans[i]
                for j in rem[inter >= 0.65 * areas[rem]]:
                    ov = cv2.intersectConvexConvex(polys_k[i], polys_k[j])[0] / areas[j]
                    if ov >= 0.88 or (
                        ov >= 0.65 and ((texts_n[j] and texts_n[j] in ti) or (cleans[j] and cleans[j] in ci))
                    ):
                        keep[j] = False
            items, polys_k = [it for it, k in zip(items, keep) if k], polys_k[keep]
        return self._order_texts(items, polys_k, angle)

    @classmethod
    def _order_texts(
        cls, items: list[dict[str, Any]], polygons: np.ndarray, angle: float = 0.0
    ) -> list[dict[str, Any]]:
        """Order word records into reading-order lines, reversing RTL lines containing Arabic script."""
        if not items:
            return []
        rot = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        rtl = np.array([any(0x0600 <= ord(c) <= 0x06FF for c in it["text"]) for it in items], dtype=bool)
        return [
            {**items[i], "line": k}
            for k, line in enumerate(cls.lines(polygons @ rot if angle else polygons, rtl=rtl))
            for i in line
            if items[i]["text"]
        ]

    def postprocess(self, preds, img, orig_imgs):
        """Apply rotated NMS, read oriented words (or PDF text + raster OCR), and return Results with `.texts`."""
        if not isinstance(orig_imgs, list):
            orig_imgs = ops.convert_torch2numpy_batch(orig_imgs)[..., ::-1]
        pdf_batch = getattr(self, "_pdf_batch", None)
        self._pdf_batch = None
        if not pdf_batch or len(pdf_batch) != len(orig_imgs):
            pdf_batch = [None] * len(orig_imgs)
        if preds is not None:
            raw_pred, p0, p2 = preds
            dets = nms.non_max_suppression(
                raw_pred.float(),
                self.args.conf,
                self.args.iou,
                self.args.classes,
                self.args.agnostic_nms,
                max_det=self.args.max_det,
                nc=1,
                rotated=True,
            )
        else:
            dets = [img.new_empty((0, 7)) for _ in orig_imgs]
            p0 = p2 = None
        results = []
        for i, (pred, orig_img, img_path, pdf_info) in enumerate(zip(dets, orig_imgs, self.batch[0], pdf_batch)):
            pdf_words, img_boxes = pdf_info if pdf_info is not None else ([], [])
            if pdf_words and not img_boxes:
                polys = np.array([poly for _, poly in pdf_words], dtype=np.float32)
                items = [
                    {
                        "text": txt,
                        "confidence": 1.0,
                        "detection_confidence": 1.0,
                        "detection_index": j,
                        "polygon": poly,
                    }
                    for j, (txt, poly) in enumerate(pdf_words)
                ]
                texts = self._order_texts(items, polys)
                xywhr = torch.as_tensor(ops.xyxyxyxy2xywhr(polys), device=self.device, dtype=torch.float32)
                obb = torch.cat(
                    [
                        xywhr,
                        torch.ones((len(xywhr), 1), device=self.device, dtype=torch.float32),
                        torch.zeros((len(xywhr), 1), device=self.device, dtype=torch.float32),
                    ],
                    dim=-1,
                )
                results.append(Results(orig_img, path=img_path, names=self.model.names, obb=obb, texts=texts))
                continue

            rboxes = torch.cat([pred[:, :4], pred[:, -1:]], dim=-1)
            if len(pred) and p0 is not None:
                boxes_lb = ops.xyxyxyxy2xywhr(ops.xywhr2xyxyxyxy(rboxes.cpu().numpy()))
                rboxes_orig = rboxes.clone()
                r = min(img.shape[2] / orig_img.shape[0], img.shape[3] / orig_img.shape[1], 1.0)
                nh, nw = max(round(orig_img.shape[0] * r), 1), max(round(orig_img.shape[1] * r), 1)
                ratio_pad = (
                    (nh / orig_img.shape[0], nw / orig_img.shape[1]),
                    (round((img.shape[3] - nw) / 2 - 0.1), round((img.shape[2] - nh) / 2 - 0.1)),
                )
                rboxes_orig[:, :4] = ops.scale_boxes(
                    img.shape[2:], rboxes_orig[:, :4], orig_img.shape, ratio_pad=ratio_pad, xywh=True
                )
                obb = torch.cat([rboxes_orig, pred[:, 4:6]], dim=-1)
                polygons = ops.xywhr2xyxyxyxy(rboxes_orig.cpu().numpy()).astype(np.float32)
                texts = self._read_features(boxes_lb, polygons, pred[:, 4].cpu().tolist(), p0[i : i + 1], p2[i : i + 1])
            else:
                obb = torch.cat([rboxes, pred[:, 4:6]], dim=-1)
                texts = []

            if pdf_words and img_boxes:  # hybrid PDF: digital text layer + neural OCR only inside raster image regions
                pdf_rects = [(p[0][0], p[0][1], p[2][0], p[2][1]) for _, p in pdf_words]
                kept = []
                for w in texts:
                    pts = np.asarray(w["polygon"], dtype=np.float32)
                    cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
                    if any(x1 <= cx <= x2 and y1 <= cy <= y2 for x1, y1, x2, y2 in img_boxes) and not any(
                        x1 <= cx <= x2 and y1 <= cy <= y2 for x1, y1, x2, y2 in pdf_rects
                    ):
                        kept.append(w)
                merged = [
                    {
                        "text": txt,
                        "confidence": 1.0,
                        "detection_confidence": 1.0,
                        "detection_index": j,
                        "polygon": poly,
                    }
                    for j, (txt, poly) in enumerate(pdf_words)
                ] + [{**w, "detection_index": len(pdf_words) + j} for j, w in enumerate(kept)]
                polys = np.array([m["polygon"] for m in merged], dtype=np.float32)
                texts = self._order_texts(merged, polys)
                xywhr = torch.as_tensor(ops.xyxyxyxy2xywhr(polys), device=self.device, dtype=torch.float32)
                dconfs = torch.tensor(
                    [[m["detection_confidence"], 0.0] for m in merged], device=self.device, dtype=torch.float32
                )
                obb = torch.cat([xywhr, dconfs], dim=-1)

            results.append(Results(orig_img, path=img_path, names=self.model.names, obb=obb, texts=texts))
        return results
