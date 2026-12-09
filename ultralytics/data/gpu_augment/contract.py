# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Shared data contract of the GPU training augmentation stages.

Conventions every stage follows:

- Images are ``torch.uint8``, NCHW, **BGR** (the channel order of the CPU pipeline until ``Format``), on the rank's
  device. Each stage returns exactly the uint8 values the CPU pipeline holds at that point with OpenCV 4.x (warp
  round-half-up, MixUp truncation, HSV truncation). The final step swaps to RGB as ``Format`` does; the trainer then
  normalizes.
- Boxes travel as one packed ``Boxes`` struct: ``xyxy`` absolute pixels in the frame of the current stage's output
  image, ``cls``, ``owner`` (row of the image a box belongs to) and ``valid``. Stages update ``xyxy`` and AND into
  ``valid``; compaction (boolean indexing, one host sync) happens once at the end. Box order: per mosaic tile 0..3, then
  the MixUp partner's boxes (the CPU order).
- Matrices are 3x3 float32 forward maps built exactly as ``RandomPerspective`` builds them; the sampling grid uses the
  inverse in float64. The same matrix maps pixels and box corners.
- Every stage runs with autocast disabled: box math in float32, grid math in float64, MixUp blend in float64.
- Parameters are drawn on the host with a per-rank ``np.random.Generator`` (never the global CUDA RNG) and moved with
  ``non_blocking=True``. No host syncs inside stages.

Shapes: ``B`` main images per rank batch, ``Mx`` MixUp partners, ``V = B + Mx`` virtual samples (mains + partners),
``N`` boxes.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

FILL = 114  # border and canvas fill value (Mosaic canvas, RandomPerspective borderValue)


def to_device(x, device: torch.device | str, dtype: torch.dtype | None = None) -> torch.Tensor:
    """Move a small host array or tensor to ``device`` without a host sync (pinned staging, non-blocking copy)."""
    t = torch.as_tensor(x, dtype=dtype)
    device = torch.device(device)
    if t.device == device:
        return t
    if device.type == "cuda" and t.device.type == "cpu":
        return t.pin_memory().to(device, non_blocking=True)
    return t.to(device)


@dataclass
class Boxes:
    """Packed boxes of a batch of images.

    Attributes:
        xyxy (torch.Tensor): float32 (N, 4) absolute pixels in the frame of the current stage's output image.
        cls (torch.Tensor): float32 (N,) class ids.
        owner (torch.Tensor): int64 (N,) row of the image each box belongs to.
        valid (torch.Tensor): bool (N,) False once a stage dropped the box (zero area, ``box_candidates``).
    """

    xyxy: torch.Tensor
    cls: torch.Tensor
    owner: torch.Tensor
    valid: torch.Tensor


@dataclass
class MosaicParams:
    """Mosaic4 parameters per virtual sample.

    Attributes:
        slots (torch.Tensor): int64 (V, 4) ring slots ``[main, p1, p2, p3]`` in tile order 0..3.
        center (torch.Tensor): int64 (V, 2) mosaic center ``(yc, xc)`` in ``[imgsz / 2, 3 * imgsz / 2)``.
        hw (torch.Tensor): int64 (V, 4, 2) ``(h, w)`` of each tile image.
    """

    slots: torch.Tensor
    center: torch.Tensor
    hw: torch.Tensor


@dataclass
class PerspectiveParams:
    """RandomPerspective parameters per virtual sample.

    Attributes:
        M (torch.Tensor): float32 (V, 3, 3) forward matrix, built as ``RandomPerspective`` builds it.
        scale (torch.Tensor): float32 (V,) sampled scale, used by the ``box_candidates`` filter.
    """

    M: torch.Tensor
    scale: torch.Tensor


@dataclass
class MixupParams:
    """MixUp parameters per partner.

    Attributes:
        owner (torch.Tensor): int64 (Mx,) main row each partner is blended into.
        r (torch.Tensor): float64 (Mx,) blend ratio ~ Beta(32, 32); ``img = uint8(main * r + partner * (1 - r))``.
    """

    owner: torch.Tensor
    r: torch.Tensor


@dataclass
class PhotometricParams:
    """RandomHSV, RandomFlip and Format parameters per main image.

    Attributes:
        gains (torch.Tensor): float64 (B, 3) ``U(-1, 1) * [hgain, sgain, vgain]``.
        lr (torch.Tensor): bool (B,) horizontal flip ~ Bernoulli(fliplr).
        ud (torch.Tensor): bool (B,) vertical flip ~ Bernoulli(flipud).
        rgb (torch.Tensor): bool (B,) ``Format`` BGR -> RGB swap, False with probability ``bgr``.
    """

    gains: torch.Tensor
    lr: torch.Tensor
    ud: torch.Tensor
    rgb: torch.Tensor
