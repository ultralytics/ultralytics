# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""GPU ``RandomPerspective``, bit-exact with OpenCV 4.x ``cv2.warpPerspective`` / ``cv2.warpAffine``.

Image: a re-implementation of ``cv2.warpPerspective(img, M, dsize, borderValue=114)`` (INTER_LINEAR, BORDER_CONSTANT)
as OpenCV 4.x computes it, not an approximation through ``grid_sample``:

1. ``M`` is inverted on the host in float64 with OpenCV's own formula (``cv::invert``, 3x3 direct case).
2. For every output pixel the source coordinate is computed in float64 in OpenCV's operation order (including its
   64-pixel column blocks) and rounded half-to-even to 1/32 pixel (``INTER_BITS = 5``).
3. The four neighbors are blended with integer weights ``(32 - ax) * (32 - ay)`` etc. (they sum to 1024) and the sum
   is rounded half up: ``(acc + 512) >> 10``. Neighbors outside the source read 114.

This is integer arithmetic on uint8. On CUDA it runs as one Triton kernel per call (FMA contraction disabled so the
float64 coordinates round like OpenCV's); a pure torch version with identical math serves CPU tensors. ``affine=True``
reproduces ``cv2.warpAffine`` instead (``RandomPerspective`` uses it when ``perspective == 0``).

``warp_mosaic`` samples the virtual ``2 * imgsz`` mosaic canvas straight from the ring tiles, so the canvas is never
allocated; ``warp`` warps whole images (the close-mosaic phase). Source images sit in the top-left corner of equally
sized slots; per-tile and per-row ``(h, w)`` tables give their real size.

Boxes: corner transform ``[x, y, 1] @ M.T`` and homogeneous divide in float32, axis-aligned hull, clip to the output,
then the projection-plane check and ``box_candidates`` AND-ed into ``Boxes.valid``.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import torch

from .contract import FILL, Boxes, MosaicParams, PerspectiveParams, to_device

try:  # Triton ships with the Linux CUDA builds of torch; elsewhere the torch path runs
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

INTER_BITS = 5  # OpenCV quantizes source coordinates to 1/32 px
INTER_TAB = 1 << INTER_BITS
_INT_MIN, _INT_MAX = -2147483648.0, 2147483647.0


# Parameters -----------------------------------------------------------------------------------------------------------


def draw_bounds(hyp) -> tuple[np.ndarray, np.ndarray]:
    """Return the bounds of the eight draws ``(px, py, a, s, shx, shy, tx, ty)`` of ``RandomPerspective``."""
    p, d, sh, t = (float(getattr(hyp, k)) for k in ("perspective", "degrees", "shear", "translate"))
    s = hyp.scale
    s_lo, s_hi = (float(s[0]), float(s[1])) if isinstance(s, (tuple, list)) else (1 - float(s), 1 + float(s))
    return np.array([-p, -p, -d, s_lo, -sh, -sh, 0.5 - t, 0.5 - t]), np.array([p, p, d, s_hi, sh, sh, 0.5 + t, 0.5 + t])


def build_matrix(draws, src_hw: tuple[int, int], out_hw: tuple[int, int]) -> np.ndarray:
    """Return the 3x3 float32 ``M = T @ S @ R @ P @ C`` exactly as ``RandomPerspective._compute_affine_matrix``."""
    px, py, a, s, shx, shy, tx, ty = (float(x) for x in draws)
    C = np.eye(3, dtype=np.float32)
    C[0, 2] = -src_hw[1] / 2
    C[1, 2] = -src_hw[0] / 2
    P = np.eye(3, dtype=np.float32)
    P[2, 0] = px
    P[2, 1] = py
    R = np.eye(3, dtype=np.float32)
    R[:2] = cv2.getRotationMatrix2D(angle=a, center=(0, 0), scale=s)
    S = np.eye(3, dtype=np.float32)
    S[0, 1] = math.tan(shx * math.pi / 180)
    S[1, 0] = math.tan(shy * math.pi / 180)
    T = np.eye(3, dtype=np.float32)
    T[0, 2] = tx * out_hw[1]
    T[1, 2] = ty * out_hw[0]
    return T @ S @ R @ P @ C


def sample_params(src_hw, out_hw: tuple[int, int], hyp, gen: np.random.Generator) -> PerspectiveParams:
    """Draw ``RandomPerspective`` matrices for V images.

    Args:
        src_hw (array-like): (V, 2) source ``(h, w)`` per image: the ``2 * imgsz`` canvas, or the loaded image after
            close_mosaic.
        out_hw (tuple[int, int]): Output ``(h, w)``, ``(imgsz, imgsz)`` in both phases.
        hyp (SimpleNamespace): Hyperparameters ``degrees``, ``translate``, ``scale``, ``shear``, ``perspective``.
        gen (np.random.Generator): The rank's host generator.

    Returns:
        (PerspectiveParams): Host tensors.
    """
    src_hw = np.asarray(src_hw, np.int64).reshape(-1, 2)
    lo, hi = draw_bounds(hyp)
    draws = lo + (hi - lo) * gen.random((len(src_hw), 8))  # random.uniform(a, b) = a + (b - a) * random()
    M = [build_matrix(d, hw, out_hw) for d, hw in zip(draws, src_hw)]
    M = np.stack(M) if M else np.zeros((0, 3, 3), np.float32)
    return PerspectiveParams(M=torch.from_numpy(M), scale=torch.from_numpy(draws[:, 3].astype(np.float32)))


def inverse_maps(M: np.ndarray, affine: bool) -> np.ndarray:
    """Return (V, 9) float64 inverse maps as ``cv2.warpPerspective`` (``cv::invert``) or ``cv2.warpAffine`` compute
    them; for ``affine`` the last row is [0, 0, 1].
    """
    m = np.asarray(M, np.float64).reshape(-1, 3, 3)
    out = np.zeros((len(m), 9), np.float64)
    for i, a in enumerate(m):
        if affine:  # cv::warpAffine inline inversion of M[:2]
            d = a[0, 0] * a[1, 1] - a[0, 1] * a[1, 0]
            d = 1.0 / d if d != 0 else 0.0
            a11, a22 = a[1, 1] * d, a[0, 0] * d
            a12, a21 = a[0, 1] * -d, a[1, 0] * -d
            b1 = -a11 * a[0, 2] - a12 * a[1, 2]
            b2 = -a21 * a[0, 2] - a22 * a[1, 2]
            out[i] = (a11, a12, b1, a21, a22, b2, 0.0, 0.0, 1.0)
            continue
        d = (
            a[0, 0] * (a[1, 1] * a[2, 2] - a[1, 2] * a[2, 1])
            - a[0, 1] * (a[1, 0] * a[2, 2] - a[1, 2] * a[2, 0])
            + a[0, 2] * (a[1, 0] * a[2, 1] - a[1, 1] * a[2, 0])
        )
        if d == 0:
            continue  # cv::invert leaves a singular matrix zero-filled
        d = 1.0 / d
        out[i] = (
            (a[1, 1] * a[2, 2] - a[1, 2] * a[2, 1]) * d,
            (a[0, 2] * a[2, 1] - a[0, 1] * a[2, 2]) * d,
            (a[0, 1] * a[1, 2] - a[0, 2] * a[1, 1]) * d,
            (a[1, 2] * a[2, 0] - a[1, 0] * a[2, 2]) * d,
            (a[0, 0] * a[2, 2] - a[0, 2] * a[2, 0]) * d,
            (a[0, 2] * a[1, 0] - a[0, 0] * a[1, 2]) * d,
            (a[1, 0] * a[2, 1] - a[1, 1] * a[2, 0]) * d,
            (a[0, 1] * a[2, 0] - a[0, 0] * a[2, 1]) * d,
            (a[0, 0] * a[1, 1] - a[0, 1] * a[1, 0]) * d,
        )
    return out


def _block_w(ho: int, wo: int) -> int:
    """Column block width of ``cv::warpPerspective`` (BLOCK_SZ = 32): 64 for outputs of at least 16 x 64 pixels."""
    return min(32 * 32 // min(32 // 2, ho), wo)


# Pixels: torch reference ----------------------------------------------------------------------------------------------


def _quantized_coords(minv, out_hw: tuple[int, int], affine: bool, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Integer source coordinates (in 1/32 px) of every output pixel, in OpenCV's order of operations."""
    ho, wo = out_hw
    m = [float(x) for x in minv]
    f64 = torch.float64
    xs = torch.arange(wo, device=device)
    y = torch.arange(ho, device=device, dtype=f64).view(ho, 1)
    if affine:  # cv::WarpAffineInvoker, AB_BITS = 10, round_delta = 16
        x = xs.to(f64).view(1, wo)
        x0 = torch.round(((m[1] * y + m[2]) * 1024).clamp(_INT_MIN, _INT_MAX)).long() + 16
        y0 = torch.round(((m[4] * y + m[5]) * 1024).clamp(_INT_MIN, _INT_MAX)).long() + 16
        ix = (x0 + torch.round((m[0] * x * 1024).clamp(_INT_MIN, _INT_MAX)).long()) >> 5
        iy = (y0 + torch.round((m[3] * x * 1024).clamp(_INT_MIN, _INT_MAX)).long()) >> 5
        return ix, iy
    # cv::WarpPerspectiveInvoker: X0 = M0 * xb + M1 * y + M2 per 64-column block, then X = X0 + M0 * x1
    bw = _block_w(ho, wo)
    xb = ((xs // bw) * bw).to(f64).view(1, wo)
    x1 = xs.to(f64).view(1, wo) - xb
    big_x = ((m[0] * xb + m[1] * y) + m[2]) + m[0] * x1
    big_y = ((m[3] * xb + m[4] * y) + m[5]) + m[3] * x1
    w = ((m[6] * xb + m[7] * y) + m[8]) + m[6] * x1
    w = torch.where(w != 0, INTER_TAB / w, torch.zeros_like(w))
    ix = torch.round((big_x * w).clamp(_INT_MIN, _INT_MAX)).long()
    iy = torch.round((big_y * w).clamp(_INT_MIN, _INT_MAX)).long()
    return ix, iy


def _warp_torch(src, minv, out_hw, affine, rows, hw, mosaic=None) -> torch.Tensor:
    """Pure torch warp, one image at a time; ``mosaic = (slots, centers, canvas)`` samples ring tiles."""
    v = minv.shape[0]
    c, hs, ws = src.shape[1:]
    out = torch.empty((v, c, *out_hw), dtype=torch.uint8, device=src.device)
    flat = src.reshape(src.shape[0], c, hs * ws)
    for i in range(v):
        ix, iy = _quantized_coords(minv[i], out_hw, affine, src.device)
        sx, sy, ax, ay = ix >> INTER_BITS, iy >> INTER_BITS, ix & (INTER_TAB - 1), iy & (INTER_TAB - 1)
        acc = torch.full((c, *out_hw), 512, dtype=torch.int32, device=src.device)
        for dy, dx, wgt in (
            (0, 0, (32 - ax) * (32 - ay)),
            (0, 1, ax * (32 - ay)),
            (1, 0, (32 - ax) * ay),
            (1, 1, ax * ay),
        ):
            xx, yy = sx + dx, sy + dy
            if mosaic is None:
                th, tw = (int(x) for x in hw[i])
                tx, ty, row = xx, yy, torch.full_like(xx, int(rows[i]))
                inb = (xx >= 0) & (xx < tw) & (yy >= 0) & (yy < th)
            else:
                slots, centers, canvas = mosaic
                yc, xc = int(centers[i][0]), int(centers[i][1])
                right, bottom = xx >= xc, yy >= yc
                k = right.long() + 2 * bottom.long()
                tile_hw = torch.as_tensor(np.asarray(hw[i], np.int64), device=src.device)[k]  # (..., 2)
                th, tw = tile_hw[..., 0], tile_hw[..., 1]
                tx = xx - torch.where(right, xc, xc - tw)
                ty = yy - torch.where(bottom, yc, yc - th)
                inb = (xx >= 0) & (xx < canvas) & (yy >= 0) & (yy < canvas)
                inb &= (tx >= 0) & (tx < tw) & (ty >= 0) & (ty < th)
                row = torch.as_tensor(np.asarray(slots[i], np.int64), device=src.device)[k]
            idx = (ty.clamp(0, hs - 1) * ws + tx.clamp(0, ws - 1)).reshape(-1)
            vals = flat[row.reshape(-1), :, idx].T.reshape(c, *out_hw).to(torch.int32)
            vals = torch.where(inb.unsqueeze(0), vals, FILL)
            acc += vals * wgt.to(torch.int32).unsqueeze(0)
        out[i] = (acc >> 10).to(torch.uint8)
    return out


# Pixels: Triton kernel ------------------------------------------------------------------------------------------------

if HAS_TRITON:

    @triton.jit
    def _neighbor(xx, yy, v, slots_ptr, hw_ptr, yc, xc, row, rh, rw, hs, ws, canvas, valid, FUSED: tl.constexpr):
        """Flat pixel offset (without channel) and in-bounds mask of source neighbor (xx, yy)."""
        if FUSED:
            right = xx >= xc
            bottom = yy >= yc
            k = right.to(tl.int32) + 2 * bottom.to(tl.int32)
            th = tl.load(hw_ptr + (v * 4 + k) * 2, mask=valid, other=0).to(tl.int32)
            tw = tl.load(hw_ptr + (v * 4 + k) * 2 + 1, mask=valid, other=0).to(tl.int32)
            tx = xx - tl.where(right, xc, xc - tw)
            ty = yy - tl.where(bottom, yc, yc - th)
            inb = (xx >= 0) & (xx < canvas) & (yy >= 0) & (yy < canvas) & (tx >= 0) & (tx < tw) & (ty >= 0) & (ty < th)
            slot = tl.load(slots_ptr + v * 4 + k, mask=valid & inb, other=0).to(tl.int64)
            off = slot * 3 * hs * ws + ty.to(tl.int64) * ws + tx
        else:
            inb = (xx >= 0) & (xx < rw) & (yy >= 0) & (yy < rh)
            off = row * 3 * hs * ws + yy.to(tl.int64) * ws + xx
        return off, inb & valid

    @triton.jit
    def _warp_kernel(
        src_ptr,
        out_ptr,
        minv_ptr,
        rows_ptr,
        slots_ptr,
        ctr_ptr,
        hw_ptr,
        hs,
        ws,
        ho,
        wo,
        bw,
        canvas,
        AFFINE: tl.constexpr,
        FUSED: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """One program = BLOCK output pixels of virtual sample ``program_id(1)``, all three channels."""
        pid = tl.program_id(0)
        v = tl.program_id(1).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        npix = ho * wo
        valid = offs < npix
        oy = offs // wo
        ox = offs - oy * wo
        yf = oy.to(tl.float64)
        mp = minv_ptr + v * 9
        m0 = tl.load(mp + 0)
        m1 = tl.load(mp + 1)
        m2 = tl.load(mp + 2)
        m3 = tl.load(mp + 3)
        m4 = tl.load(mp + 4)
        m5 = tl.load(mp + 5)
        if AFFINE:
            xf = ox.to(tl.float64)
            x0 = libdevice.rint(tl.minimum(tl.maximum((m1 * yf + m2) * 1024.0, -2147483648.0), 2147483647.0))
            y0 = libdevice.rint(tl.minimum(tl.maximum((m4 * yf + m5) * 1024.0, -2147483648.0), 2147483647.0))
            ad = libdevice.rint(tl.minimum(tl.maximum(m0 * xf * 1024.0, -2147483648.0), 2147483647.0))
            bd = libdevice.rint(tl.minimum(tl.maximum(m3 * xf * 1024.0, -2147483648.0), 2147483647.0))
            ix = (x0.to(tl.int32) + 16 + ad.to(tl.int32)) >> 5
            iy = (y0.to(tl.int32) + 16 + bd.to(tl.int32)) >> 5
        else:
            m6 = tl.load(mp + 6)
            m7 = tl.load(mp + 7)
            m8 = tl.load(mp + 8)
            xbi = (ox // bw) * bw
            xb = xbi.to(tl.float64)
            x1 = (ox - xbi).to(tl.float64)
            bx = ((m0 * xb + m1 * yf) + m2) + m0 * x1
            by = ((m3 * xb + m4 * yf) + m5) + m3 * x1
            w = ((m6 * xb + m7 * yf) + m8) + m6 * x1
            w = tl.where(w != 0.0, 32.0 / w, 0.0)
            ix = libdevice.rint(tl.minimum(tl.maximum(bx * w, -2147483648.0), 2147483647.0)).to(tl.int32)
            iy = libdevice.rint(tl.minimum(tl.maximum(by * w, -2147483648.0), 2147483647.0)).to(tl.int32)
        sx = ix >> 5
        sy = iy >> 5
        ax = ix & 31
        ay = iy & 31
        row = v
        yc = (v * 0).to(tl.int32)
        xc = (v * 0).to(tl.int32)
        rh = (v * 0).to(tl.int32)
        rw = (v * 0).to(tl.int32)
        if FUSED:
            yc = tl.load(ctr_ptr + v * 2).to(tl.int32)
            xc = tl.load(ctr_ptr + v * 2 + 1).to(tl.int32)
        else:
            row = tl.load(rows_ptr + v).to(tl.int64)
            rh = tl.load(hw_ptr + v * 2).to(tl.int32)
            rw = tl.load(hw_ptr + v * 2 + 1).to(tl.int32)
        o00, k00 = _neighbor(sx, sy, v, slots_ptr, hw_ptr, yc, xc, row, rh, rw, hs, ws, canvas, valid, FUSED)
        o01, k01 = _neighbor(sx + 1, sy, v, slots_ptr, hw_ptr, yc, xc, row, rh, rw, hs, ws, canvas, valid, FUSED)
        o10, k10 = _neighbor(sx, sy + 1, v, slots_ptr, hw_ptr, yc, xc, row, rh, rw, hs, ws, canvas, valid, FUSED)
        o11, k11 = _neighbor(sx + 1, sy + 1, v, slots_ptr, hw_ptr, yc, xc, row, rh, rw, hs, ws, canvas, valid, FUSED)
        w00 = (32 - ax) * (32 - ay)
        w01 = ax * (32 - ay)
        w10 = (32 - ax) * ay
        w11 = ax * ay
        plane = hs * ws
        out_base = out_ptr + v * 3 * npix + offs
        for c in tl.static_range(3):
            acc = tl.load(src_ptr + o00 + c * plane, mask=k00, other=114).to(tl.int32) * w00
            acc += tl.load(src_ptr + o01 + c * plane, mask=k01, other=114).to(tl.int32) * w01
            acc += tl.load(src_ptr + o10 + c * plane, mask=k10, other=114).to(tl.int32) * w10
            acc += tl.load(src_ptr + o11 + c * plane, mask=k11, other=114).to(tl.int32) * w11
            tl.store(out_base + c * npix, ((acc + 512) >> 10).to(tl.uint8), mask=valid)


def _warp_triton(src, minv, out_hw, affine, hw, rows=None, slots=None, centers=None, canvas=0) -> torch.Tensor:
    """Launch ``_warp_kernel`` for all virtual samples at once."""
    dev = src.device
    v = len(minv)
    ho, wo = out_hw
    out = torch.empty((v, 3, ho, wo), dtype=torch.uint8, device=dev)
    if v == 0:
        return out
    minv = to_device(minv, dev)
    hw = to_device(np.ascontiguousarray(hw, np.int64), dev)
    dummy = minv  # placeholder for the pointer arguments the other branch reads
    block = 1024
    with torch.cuda.device(dev):
        _warp_kernel[(triton.cdiv(ho * wo, block), v)](
            src,
            out,
            minv,
            dummy if rows is None else to_device(rows, dev),
            dummy if slots is None else to_device(slots, dev),
            dummy if centers is None else to_device(centers, dev),
            hw,
            src.shape[2],
            src.shape[3],
            ho,
            wo,
            _block_w(ho, wo),
            canvas,
            AFFINE=bool(affine),
            FUSED=slots is not None,
            BLOCK=block,
            num_warps=8,
            enable_fp_fusion=False,  # round the float64 coordinates like OpenCV: no mul+add -> fma contraction
        )
    return out


# Pixels: public -------------------------------------------------------------------------------------------------------


def _check_src(src: torch.Tensor) -> torch.Tensor:
    if src.dtype != torch.uint8 or src.dim() != 4 or src.shape[1] != 3:
        raise ValueError(f"expected uint8 (N, 3, H, W) images, got {src.dtype} {tuple(src.shape)}")
    return src.contiguous()


def warp(src: torch.Tensor, params: PerspectiveParams, out_hw, rows, hw, affine: bool = False) -> torch.Tensor:
    """Warp images exactly like OpenCV: output ``i`` is ``src[rows[i]]`` (an ``hw[i]`` image) warped with ``M[i]``.

    Args:
        src (torch.Tensor): uint8 (K, 3, H, W) source slots; images sit in their top-left corner.
        params (PerspectiveParams): Matrices built for the ``hw`` source sizes.
        out_hw (tuple[int, int]): Output ``(h, w)``.
        rows (array-like): (V,) source slot of each output.
        hw (array-like): (V, 2) ``(h, w)`` of each source image.
        affine (bool): Reproduce ``cv2.warpAffine`` (``perspective == 0``) instead of ``cv2.warpPerspective``.

    Returns:
        (torch.Tensor): uint8 (V, 3, *out_hw).
    """
    src = _check_src(src)
    minv = inverse_maps(params.M.numpy(), affine)
    rows, hw = np.asarray(rows, np.int64).reshape(-1), np.asarray(hw, np.int64).reshape(-1, 2)
    if HAS_TRITON and src.is_cuda:
        return _warp_triton(src, minv, out_hw, affine, hw, rows=rows)
    return _warp_torch(src, minv, out_hw, affine, rows, hw)


def warp_mosaic(
    src: torch.Tensor, mparams: MosaicParams, params: PerspectiveParams, imgsz: int, affine: bool = False
) -> torch.Tensor:
    """Warp the virtual ``2 * imgsz`` mosaic canvases of ``mparams`` to ``(imgsz, imgsz)`` without building them.

    Bit-identical to ``Mosaic`` followed by ``RandomPerspective`` on the CPU.

    Args:
        src (torch.Tensor): uint8 (K, 3, H, W) ring slots.
        mparams (MosaicParams): Mosaic layout.
        params (PerspectiveParams): Matrices built for the ``(2 * imgsz, 2 * imgsz)`` canvas.
        imgsz (int): Training image size.
        affine (bool): ``cv2.warpAffine`` semantics (``perspective == 0``).

    Returns:
        (torch.Tensor): uint8 (V, 3, imgsz, imgsz).
    """
    src = _check_src(src)
    minv = inverse_maps(params.M.numpy(), affine)
    slots, centers, hw = (
        np.ascontiguousarray(x.numpy(), np.int64) for x in (mparams.slots, mparams.center, mparams.hw)
    )
    if HAS_TRITON and src.is_cuda:
        return _warp_triton(src, minv, (imgsz, imgsz), affine, hw, slots=slots, centers=centers, canvas=2 * imgsz)
    return _warp_torch(src, minv, (imgsz, imgsz), affine, None, hw, mosaic=(slots, centers, 2 * imgsz))


# Boxes ----------------------------------------------------------------------------------------------------------------


def boxes_from_labels(labels: list, hw) -> Boxes:
    """Absolute ``xyxy`` boxes of whole images (close-mosaic phase), ``owner`` = position in ``labels``.

    Args:
        labels (list): Per image ``(cls (k,), bboxes (k, 4) normalized xywh)`` on the host.
        hw (array-like): (V, 2) ``(h, w)`` of each image.

    Returns:
        (Boxes): Host tensors, ``RandomPerspective``'s ``convert_bbox("xyxy")`` + ``denormalize``, all valid.
    """
    counts = torch.tensor([len(c) for c, _ in labels], dtype=torch.int64)
    if not counts.sum():
        z = torch.zeros(0)
        return Boxes(z.view(0, 4), z, z.long(), z.bool())
    cls = torch.from_numpy(np.concatenate([c for c, _ in labels]))
    cx, cy, bw, bh = torch.from_numpy(np.concatenate([b for _, b in labels])).unbind(1)
    hw = torch.as_tensor(np.asarray(hw, np.float32)).repeat_interleave(counts, 0)
    h, w = hw[:, 0], hw[:, 1]
    hbw, hbh = bw / 2, bh / 2
    xyxy = torch.stack([(cx - hbw) * w, (cy - hbh) * h, (cx + hbw) * w, (cy + hbh) * h], 1)
    owner = torch.arange(len(labels)).repeat_interleave(counts)
    return Boxes(xyxy=xyxy, cls=cls, owner=owner, valid=torch.ones_like(cls, dtype=torch.bool))


def box_candidates(box1: torch.Tensor, box2: torch.Tensor, wh_thr=2, ar_thr=100, area_thr=0.1, eps=1e-16):
    """``RandomPerspective.box_candidates`` on (N, 4) xyxy float32 tensors."""
    w1, h1 = box1[:, 2] - box1[:, 0], box1[:, 3] - box1[:, 1]
    w2, h2 = box2[:, 2] - box2[:, 0], box2[:, 3] - box2[:, 1]
    ar = torch.maximum(w2 / (h2 + eps), h2 / (w2 + eps))
    return (w2 > wh_thr) & (h2 > wh_thr) & (w2 * h2 / (w1 * h1 + eps) > area_thr) & (ar < ar_thr)


def transform_boxes(boxes: Boxes, params: PerspectiveParams, out_hw, affine: bool = False) -> Boxes:
    """``RandomPerspective.apply_instances`` for detection boxes in the source frame (float32, no compaction).

    Args:
        boxes (Boxes): Source-frame boxes; ``owner`` indexes ``params``.
        params (PerspectiveParams): The matrices the images were warped with.
        out_hw (tuple[int, int]): Output ``(h, w)``.
        affine (bool): Skip the homogeneous divide (``perspective == 0``).

    Returns:
        (Boxes): Output-frame boxes; objects crossing the projection plane and ``box_candidates`` rejects are invalid.
    """
    xyxy = boxes.xyxy
    if not len(xyxy):
        return boxes
    m = params.M.to(xyxy.device)[boxes.owner]  # (N, 3, 3)
    x1, y1, x2, y2 = xyxy.unbind(1)
    xs = torch.stack([x1, x2, x1, x2], 1)  # corners x1y1, x2y2, x1y2, x2y1 (the CPU order)
    ys = torch.stack([y1, y2, y2, y1], 1)
    px = m[:, 0, 0:1] * xs + m[:, 0, 1:2] * ys + m[:, 0, 2:3]
    py = m[:, 1, 0:1] * xs + m[:, 1, 1:2] * ys + m[:, 1, 2:3]
    keep = boxes.valid
    if not affine:
        pz = m[:, 2, 0:1] * xs + m[:, 2, 1:2] * ys + m[:, 2, 2:3]
        keep = keep & (pz.amin(1) * pz.amax(1) > 0)  # drop objects crossing the projection plane
        px, py = px / pz, py / pz
    ho, wo = out_hw
    new = torch.stack(
        [px.amin(1).clamp(0, wo), py.amin(1).clamp(0, ho), px.amax(1).clamp(0, wo), py.amax(1).clamp(0, ho)], 1
    )
    keep = keep & box_candidates(xyxy * params.scale.to(xyxy.device)[boxes.owner, None], new)
    return Boxes(xyxy=new, cls=boxes.cls, owner=boxes.owner, valid=keep)
