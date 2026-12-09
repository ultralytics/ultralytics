# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""GPU ``MixUp``: ``img = (img * r + img2 * (1 - r)).astype(uint8)``, the main image's boxes first.

The CPU blend is float64 ``a * r + b * (1 - r)`` truncated to uint8, so for a given ``r`` its result depends only on
the pixel pair ``(a, b)``. Per partner the 65,536 possible results are computed with the same float64 operations
(separate multiply and add kernels, so no fused multiply-add changes a rounding), then the image is blended by a table
lookup. That keeps the per-pixel work integer-only and avoids float64 image temporaries.
"""

from __future__ import annotations

import numpy as np
import torch

from .contract import Boxes, MixupParams, to_device
from .perspective import HAS_TRITON

if HAS_TRITON:
    import triton
    import triton.language as tl


def sample_params(owner: torch.Tensor, gen: np.random.Generator) -> MixupParams:
    """Draw blend ratios ``r ~ Beta(32, 32)`` for the main rows ``owner`` that take a MixUp partner.

    Which samples mix, and with which partner image, the dataset decides in the DataLoader workers; this draws ``r``.
    """
    return MixupParams(owner=owner, r=torch.from_numpy(gen.beta(32.0, 32.0, size=len(owner))))


def blend_luts(r: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Return (Mx, 65536) uint8 tables: entry ``a * 256 + b`` = ``uint8(a * r + b * (1 - r))`` in float64."""
    r = to_device(r, device, torch.float64).view(-1, 1, 1)
    a = torch.arange(256, dtype=torch.float64, device=device).view(1, 256, 1)
    ar = a * r  # separate kernels: each product rounded once, like numpy
    bs = a.view(1, 1, 256) * (1.0 - r)
    return (ar + bs).to(torch.uint8).view(-1, 65536)  # truncation == numpy astype(uint8) for 0 <= x < 256


if HAS_TRITON:

    @triton.jit
    def _mixup_kernel(img_ptr, part_ptr, lut_ptr, owner_ptr, n, BLOCK: tl.constexpr):
        k = tl.program_id(1).to(tl.int64)
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        row = tl.load(owner_ptr + k)
        a = tl.load(img_ptr + row * n + offs, mask=mask, other=0).to(tl.int32)
        b = tl.load(part_ptr + k * n + offs, mask=mask, other=0).to(tl.int32)
        tl.store(img_ptr + row * n + offs, tl.load(lut_ptr + k * 65536 + a * 256 + b, mask=mask, other=0), mask=mask)


def apply(img: torch.Tensor, boxes: Boxes, partner: torch.Tensor, partner_boxes: Boxes, params: MixupParams):
    """Blend ``partner[k]`` into ``img[owner[k]]`` in place and append the partner boxes to their main image.

    Args:
        img (torch.Tensor): uint8 (B, 3, H, W) contiguous main images; blended in place.
        boxes (Boxes): Main-image boxes, ``owner`` in ``[0, B)``.
        partner (torch.Tensor): uint8 (Mx, 3, H, W) finished partner images.
        partner_boxes (Boxes): Partner boxes, ``owner`` in ``[0, Mx)`` (partner row).
        params (MixupParams): Main row and ratio per partner (``owner`` distinct).

    Returns:
        img (torch.Tensor): The blended images.
        boxes (Boxes): Main boxes followed by the partner boxes, so after the final stable regroup each image lists its
            own boxes first, as ``Instances.concatenate`` does.
    """
    dev = img.device
    owner = to_device(params.owner, dev)
    luts = blend_luts(params.r, dev)
    if HAS_TRITON and img.is_cuda:
        n = img[0].numel()
        with torch.cuda.device(dev):
            _mixup_kernel[(triton.cdiv(n, 2048), len(owner))](img, partner.contiguous(), luts, owner, n, BLOCK=2048)
    else:
        idx = img[owner].long() * 256 + partner.long()
        img[owner] = torch.stack([luts[k][idx[k]] for k in range(len(owner))])
    merged = Boxes(
        xyxy=torch.cat((boxes.xyxy, partner_boxes.xyxy)),
        cls=torch.cat((boxes.cls, partner_boxes.cls)),
        owner=torch.cat((boxes.owner, owner[partner_boxes.owner])),
        valid=torch.cat((boxes.valid, partner_boxes.valid)),
    )
    return img, merged
