# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""GPU ``RandomHSV`` + ``RandomFlip`` + ``Format``: the last step of the GPU pipeline, one pass over the batch.

``apply`` turns the augmented uint8 BGR batch and its packed boxes into the batch the trainer consumes::

    {"img": float32 (B, 3, H, W) RGB in [0, 1], "cls": float32 (N, 1), "bboxes": float32 (N, 4) normalized xywh,
     "batch_idx": float32 (N,)}

Pixels run in one Triton kernel that reads each pixel once: OpenCV's uint8 HSV round trip with ``RandomHSV``'s lookup
tables, the per-image flips, ``Format``'s BGR -> RGB swap and the float32 ``x / 255`` the trainer would compute.
Exactness notes (OpenCV uint8 HSV):

- BGR -> HSV is integer arithmetic with OpenCV's ``sdiv``/``hdiv`` tables (``shift = 12``).
- HSV -> BGR is float32 with a fused multiply-add in the ``1 - s * f`` terms and a truncating store. The kernel is
  compiled with ``enable_fp_fusion=False`` so no other multiply-add is contracted; OpenCV's two FMAs are explicit.

Boxes follow the CPU float32 order: ``xyxy -> xywh``, ``y = H - y`` / ``x = W - x`` for flips, then ``/ W`` and ``/ H``.
Invalid boxes are dropped with one boolean compaction (the pipeline's only host sync), grouped by image in input order.
A pure torch version with identical math serves CPU tensors.
"""

from __future__ import annotations

import numpy as np
import torch

from .contract import Boxes, PhotometricParams, to_device
from .perspective import HAS_TRITON

if HAS_TRITON:
    import triton
    import triton.language as tl

_SHIFT = 12
# OpenCV hsv2rgb sector table: (b, g, r) indices into tab = [v, v(1-s), v(1-s f), v(1-s(1-f))] per sector 0..5
_SECTOR_DATA = ((1, 3, 0), (1, 0, 2), (3, 0, 1), (0, 2, 1), (0, 1, 3), (2, 1, 0))
_PACKED = tuple(sum(_SECTOR_DATA[s][c] << (2 * s) for s in range(6)) for c in range(3))  # 2 bits per sector
_F32_6_180 = float(np.float32(6.0 / 180.0))
_F32_1_255 = float(np.float32(1.0 / 255.0))
_TABLES: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _tables(device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """OpenCV's ``sdiv`` and ``hdiv`` int32 tables and the float32 ``i / 255`` table, cached per device."""
    key = str(device)
    if key not in _TABLES:
        i = torch.arange(1, 256, dtype=torch.float64)
        sdiv = torch.zeros(256, dtype=torch.int32)
        hdiv = torch.zeros(256, dtype=torch.int32)
        sdiv[1:] = torch.round((255 << _SHIFT) / i).to(torch.int32)  # cvRound: half to even
        hdiv[1:] = torch.round((180 << _SHIFT) / (6.0 * i)).to(torch.int32)
        f32 = torch.arange(256, device=device).float() / 255  # the trainer's img.float() / 255 on this device
        _TABLES[key] = (sdiv.to(device), hdiv.to(device), f32)
    return _TABLES[key]


def sample_params(n: int, hyp, gen: np.random.Generator) -> PhotometricParams:
    """Draw ``RandomHSV`` gains, ``RandomFlip`` decisions and ``Format`` channel swaps for ``n`` images on the host."""
    gains = gen.uniform(-1.0, 1.0, (n, 3)) * np.array([hyp.hsv_h, hyp.hsv_s, hyp.hsv_v], dtype=np.float64)
    ud, lr, rgb = gen.random((3, n))
    return PhotometricParams(
        gains=torch.from_numpy(gains),
        lr=torch.from_numpy(lr < hyp.fliplr),
        ud=torch.from_numpy(ud < hyp.flipud),
        rgb=torch.from_numpy(rgb > hyp.bgr),
    )


def hsv_luts(gains: torch.Tensor) -> torch.Tensor:
    """Return (n, 3, 256) uint8 (hue, saturation, value) lookup tables exactly as ``RandomHSV`` builds them."""
    x = np.arange(0, 256, dtype=np.float64)
    luts = np.empty((len(gains), 3, 256), dtype=np.uint8)
    for i, r in enumerate(gains.numpy()):
        luts[i, 0] = ((x + r[0] * 180) % 180).astype(np.uint8)
        luts[i, 1] = np.clip(x * (r[1] + 1), 0, 255).astype(np.uint8)
        luts[i, 2] = np.clip(x * (r[2] + 1), 0, 255).astype(np.uint8)
        luts[i, 1, 0] = 0
    return torch.from_numpy(luts)


# Triton kernel --------------------------------------------------------------------------------------------------------

if HAS_TRITON:

    @triton.jit
    def _pick(i, t0, t1, t2, t3):
        return tl.where(i == 0, t0, tl.where(i == 1, t1, tl.where(i == 2, t2, t3)))

    @triton.jit
    def _photometric_kernel(
        src_ptr,
        dst_ptr,
        lut_ptr,
        flags_ptr,
        sdiv_ptr,
        hdiv_ptr,
        f32_ptr,
        H,
        W,
        d_b,
        d_c,
        d_y,
        d_x,
        DO_HSV: tl.constexpr,
        BLOCK: tl.constexpr,
        PACK_B: tl.constexpr,
        PACK_G: tl.constexpr,
        PACK_R: tl.constexpr,
        C6_180: tl.constexpr,
        C1_255: tl.constexpr,
    ):
        """One program = BLOCK output pixels of one image; flags[b]: bit0 lr flip, bit1 ud flip, bit2 BGR -> RGB."""
        b = tl.program_id(1).to(tl.int64)
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < H * W
        y = offs // W
        x = offs - y * W
        flags = tl.load(flags_ptr + b)
        sx = tl.where((flags & 1) != 0, W - 1 - x, x)
        sy = tl.where((flags & 2) != 0, H - 1 - y, y)
        src = src_ptr + b * 3 * H * W + sy * W + sx
        bl = tl.load(src, mask=mask, other=0).to(tl.int32)  # BGR, as the CPU pipeline holds it
        g = tl.load(src + H * W, mask=mask, other=0).to(tl.int32)
        r = tl.load(src + 2 * H * W, mask=mask, other=0).to(tl.int32)
        if DO_HSV:
            # OpenCV BGR2HSV (uint8, hrange 180), integer arithmetic
            v = tl.maximum(tl.maximum(bl, g), r)
            diff = v - tl.minimum(tl.minimum(bl, g), r)
            s = (diff * tl.load(sdiv_ptr + v) + (1 << 11)) >> 12
            h = tl.where(v == r, g - bl, tl.where(v == g, bl - r + 2 * diff, r - g + 4 * diff))
            h = (h * tl.load(hdiv_ptr + diff) + (1 << 11)) >> 12
            h = tl.where(h < 0, h + 180, h)
            lut = lut_ptr + b * 768
            h = tl.load(lut + h, mask=mask, other=0).to(tl.int32)
            s = tl.load(lut + 256 + s, mask=mask, other=0).to(tl.int32)
            v = tl.load(lut + 512 + v, mask=mask, other=0).to(tl.int32)
            # OpenCV HSV2BGR (uint8): float32, FMA in the (1 - s * f) terms, truncating store
            hf = h.to(tl.float32) * C6_180
            sec = tl.floor(hf)
            fr = hf - sec
            sec_i = sec.to(tl.int32)
            sec_i = tl.where(sec_i >= 6, sec_i - 6, sec_i)
            sf = s.to(tl.float32) * C1_255
            vf = v.to(tl.float32) * C1_255
            t1 = vf * (1.0 - sf)
            t2 = vf * tl.fma(-sf, fr, 1.0)
            t3 = vf * tl.fma(-sf, 1.0 - fr, 1.0)
            ob = _pick((PACK_B >> (2 * sec_i)) & 3, vf, t1, t2, t3)
            og = _pick((PACK_G >> (2 * sec_i)) & 3, vf, t1, t2, t3)
            orr = _pick((PACK_R >> (2 * sec_i)) & 3, vf, t1, t2, t3)
            bl = tl.minimum(tl.maximum(tl.floor(ob * 255.0), 0.0), 255.0).to(tl.int32)
            g = tl.minimum(tl.maximum(tl.floor(og * 255.0), 0.0), 255.0).to(tl.int32)
            r = tl.minimum(tl.maximum(tl.floor(orr * 255.0), 0.0), 255.0).to(tl.int32)
        rgb = (flags & 4) != 0
        dst = dst_ptr + b * d_b + y * d_y + x * d_x
        tl.store(dst, tl.load(f32_ptr + tl.where(rgb, r, bl), mask=mask, other=0.0), mask=mask)
        tl.store(dst + d_c, tl.load(f32_ptr + g, mask=mask, other=0.0), mask=mask)
        tl.store(dst + 2 * d_c, tl.load(f32_ptr + tl.where(rgb, bl, r), mask=mask, other=0.0), mask=mask)


# Torch reference ------------------------------------------------------------------------------------------------------


def _fma32(a, b, c):
    """float32 fused multiply-add emulated in float64 (the product of two float32 values is exact in float64)."""
    return (a.to(torch.float64) * b.to(torch.float64) + c).to(torch.float32)


def random_hsv_torch(img: torch.Tensor, luts: torch.Tensor) -> torch.Tensor:
    """Pure torch ``RandomHSV`` of a uint8 BGR (B, 3, H, W) batch with (B, 3, 256) lookup tables (any device)."""
    dev, f32 = img.device, torch.float32
    sdiv, hdiv, _ = _tables(dev)
    b, g, r = img.to(torch.int32).unbind(1)
    v = torch.maximum(torch.maximum(b, g), r)
    diff = v - torch.minimum(torch.minimum(b, g), r)
    s = (diff * sdiv[v.long()] + (1 << (_SHIFT - 1))) >> _SHIFT
    h = torch.where(v == r, g - b, torch.where(v == g, b - r + 2 * diff, r - g + 4 * diff))
    h = (h * hdiv[diff.long()] + (1 << (_SHIFT - 1))) >> _SHIFT
    h = torch.where(h < 0, h + 180, h)
    luts = luts.to(dev).long()
    bi = torch.arange(img.shape[0], device=dev).view(-1, 1, 1)
    h, s, v = luts[bi, 0, h.long()], luts[bi, 1, s.long()], luts[bi, 2, v.long()]
    hf = h.to(f32) * torch.tensor(_F32_6_180, dtype=f32, device=dev)
    sector = torch.floor(hf)
    fr = hf - sector
    sector = torch.remainder(sector, 6).long()
    sf = s.to(f32) * torch.tensor(_F32_1_255, dtype=f32, device=dev)
    vf = v.to(f32) * torch.tensor(_F32_1_255, dtype=f32, device=dev)
    one = torch.tensor(1.0, dtype=f32, device=dev)
    tab = torch.stack((vf, vf * (one - sf), vf * _fma32(-sf, fr, 1.0), vf * _fma32(-sf, one - fr, 1.0)), 0)
    idx = torch.tensor(_SECTOR_DATA, device=dev)[sector]
    out = [torch.gather(tab, 0, idx[..., c].unsqueeze(0)).squeeze(0) for c in range(3)]
    out = [torch.floor(x * torch.tensor(255.0, dtype=f32, device=dev)).clamp(0, 255).to(torch.uint8) for x in out]
    return torch.stack(out, 1)


def _photometric_torch(img, luts, params: PhotometricParams, out: torch.Tensor) -> torch.Tensor:
    """Torch version of the kernel (CPU tensors and machines without Triton)."""
    x = random_hsv_torch(img, luts) if luts is not None else img
    for flag, dim in ((params.lr, 3), (params.ud, 2), (params.rgb, 1)):
        m = flag.to(img.device).view(-1, 1, 1, 1)
        x = torch.where(m, x.flip(dim), x)
    out.copy_(_tables(img.device)[2][x.long()])
    return out


# Stage API ------------------------------------------------------------------------------------------------------------


def apply(img: torch.Tensor, boxes: Boxes, params: PhotometricParams) -> dict:
    """``RandomHSV`` + ``RandomFlip`` (vertical, then horizontal) + ``Format`` of a batch.

    Args:
        img (torch.Tensor): uint8 (B, 3, H, W) BGR.
        boxes (Boxes): Output-frame boxes on ``img``'s device.
        params (PhotometricParams): Per-image parameters (host tensors).

    Returns:
        (dict): ``img`` float32 RGB ``x / 255``, ``cls`` (N, 1), ``bboxes`` (N, 4) normalized xywh and ``batch_idx``
            (N,), boxes grouped by image in input order.
    """
    img = img.contiguous()
    B, _, H, W = img.shape
    dev = img.device
    out = torch.empty(img.shape, dtype=torch.float32, device=dev)
    do_hsv = bool(params.gains.any())  # RandomHSV is a no-op when every gain is 0
    luts = to_device(hsv_luts(params.gains), dev) if do_hsv else None
    if B and HAS_TRITON and img.is_cuda:
        sdiv, hdiv, f32 = _tables(dev)
        flags = params.lr.int() | params.ud.int() << 1 | params.rgb.int() << 2
        with torch.cuda.device(dev):
            _photometric_kernel[(triton.cdiv(H * W, 1024), B)](
                img,
                out,
                sdiv if luts is None else luts,  # placeholder pointer when HSV is off
                to_device(flags, dev),
                sdiv,
                hdiv,
                f32,
                H,
                W,
                *out.stride(),
                DO_HSV=luts is not None,
                BLOCK=1024,
                PACK_B=_PACKED[0],
                PACK_G=_PACKED[1],
                PACK_R=_PACKED[2],
                C6_180=_F32_6_180,
                C1_255=_F32_1_255,
                num_warps=4,
                enable_fp_fusion=False,
            )
    elif B:
        _photometric_torch(img, luts, params, out)

    owner = boxes.owner
    x1, y1, x2, y2 = boxes.xyxy.unbind(1)
    xc, yc, bw, bh = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1  # ops.xyxy2xywh
    yc = torch.where(to_device(params.ud, dev)[owner], H - yc, yc)  # Instances.flipud
    xc = torch.where(to_device(params.lr, dev)[owner], W - xc, xc)  # Instances.fliplr
    # Format divides; a device tensor divisor keeps it a true division (a Python scalar makes CUDA use the reciprocal)
    wt = torch.full((), float(W), dtype=torch.float32, device=dev)
    ht = torch.full((), float(H), dtype=torch.float32, device=dev)
    xywhn = torch.stack((xc / wt, yc / ht, bw / wt, bh / ht), 1)
    idx = torch.nonzero(boxes.valid).view(-1)  # the one host sync
    idx = idx[torch.sort(owner[idx], stable=True).indices]
    return {"img": out, "cls": boxes.cls[idx].view(-1, 1), "bboxes": xywhn[idx], "batch_idx": owner[idx].float()}
