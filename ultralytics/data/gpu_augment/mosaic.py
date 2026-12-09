# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""GPU Mosaic4 (``Mosaic`` with ``n=4``) and the ring buffer of decoded images it draws its partners from.

The pixels of the mosaic are never assembled: ``perspective.warp_mosaic`` samples the virtual ``2 * imgsz`` canvas
straight from the ring. This module draws the layout and does the label math (``Mosaic._update_labels`` and
``_cat_labels``: normalized xywh -> xyxy, denormalize, tile offset, clip to the canvas, zero-area boxes marked
invalid) in float32 in the same operation order as the CPU code.
"""

from __future__ import annotations

import numpy as np
import torch

from .contract import Boxes, MosaicParams


class RingBuffer:
    """Decoded images of one rank, the GPU counterpart of ``BaseDataset.buffer``.

    ``BaseDataset.load_image`` appends every freshly loaded image to ``dataset.buffer`` and keeps at most
    ``max_buffer_length - 1`` of them; ``Mosaic.get_indexes`` draws the three partners uniformly with replacement from
    that buffer, the just-loaded main image included. Here all images of a batch (mains, then MixUp partners) are pushed
    before the batch's mosaics draw, and partners come from the last ``window`` pushes. Differences from the CPU, all
    statistically neutral: one ring per rank instead of one buffer per DataLoader worker, and a whole batch enters the
    ring before any of its mosaics draws.

    Images live on the GPU in ``(n, 3, imgsz, imgsz)`` slots, smaller images in the top-left corner; labels stay on the
    host, where the box math runs. Use the ring from one CUDA stream: a push overwrites slots that earlier kernels on
    that stream may still read, which stream order makes safe.

    Attributes:
        window (int): Partner pool size, ``max(max_buffer_length - 1, 1)`` like the CPU buffer.
        n (int): Physical slots, enough for the pool and for every image of one batch.
        images (torch.Tensor): uint8 (n, 3, imgsz, imgsz) BGR images.
        hw (list[tuple[int, int]]): ``(h, w)`` of the image in each slot.
        labels (list[tuple[np.ndarray, np.ndarray]]): ``(cls (k,), bboxes (k, 4) normalized xywh)`` per slot.
        count (int): Images pushed so far.
    """

    def __init__(self, capacity: int, batch: int, imgsz: int, device: torch.device):
        """Allocate an empty ring.

        Args:
            capacity (int): ``BaseDataset.max_buffer_length`` of the training dataset.
            batch (int): Per-rank batch size; a batch pushes at most ``2 * batch`` images (mains and MixUp partners).
            imgsz (int): Training image size, the size of every slot.
            device (torch.device): Device of the image storage.
        """
        self.window = max(capacity - 1, 1)
        self.n = max(self.window, 2 * batch)
        self.images = torch.empty((self.n, 3, imgsz, imgsz), dtype=torch.uint8, device=device)
        self.hw = [(0, 0)] * self.n
        self.labels = [(np.zeros(0, np.float32), np.zeros((0, 4), np.float32))] * self.n
        self.count = 0

    def push(self, img: torch.Tensor, cls: np.ndarray, bboxes: np.ndarray) -> int:
        """Store one image with its labels and return its slot.

        Args:
            img (torch.Tensor): uint8 (h, w, 3) BGR image on the ring's device, as ``load_image`` returns it.
            cls (np.ndarray): (k,) or (k, 1) class ids.
            bboxes (np.ndarray): (k, 4) normalized xywh boxes.

        Returns:
            (int): The slot the image was written to.
        """
        h, w = img.shape[:2]
        slot = self.count % self.n
        self.images[slot, :, :h, :w].copy_(img.permute(2, 0, 1))
        self.hw[slot] = (h, w)
        self.labels[slot] = (np.asarray(cls, np.float32).reshape(-1), np.asarray(bboxes, np.float32).reshape(-1, 4))
        self.count += 1
        return slot

    def partners(self, v: int, gen: np.random.Generator) -> np.ndarray:
        """Draw ``(v, 3)`` partner slots uniformly with replacement from the last ``window`` pushes."""
        k = min(self.count, self.window)
        return (self.count - 1 - gen.integers(0, k, size=(v, 3))) % self.n


def sample_params(ring: RingBuffer, main_slots: list[int], imgsz: int, gen: np.random.Generator) -> MosaicParams:
    """Draw partners and centers for the mosaics of the images in ``main_slots`` (already pushed to ``ring``).

    The center is ``int(random.uniform(imgsz / 2, 3 * imgsz / 2))`` per axis, as ``Mosaic.get_params`` draws it.

    Args:
        ring (RingBuffer): The rank's ring buffer.
        main_slots (list[int]): (V,) ring slot of each virtual sample's main image (tile 0).
        imgsz (int): Training image size; the canvas is ``2 * imgsz``.
        gen (np.random.Generator): The rank's host generator.

    Returns:
        (MosaicParams): Host int64 tensors.
    """
    main = np.asarray(main_slots, np.int64)
    slots = np.concatenate([main[:, None], ring.partners(len(main), gen)], 1)
    b = imgsz // 2  # Mosaic.border = -imgsz // 2
    center = gen.uniform(b, 2 * imgsz - b, (len(main), 2)).astype(np.int64)  # (yc, xc), int() truncation
    hw = np.array([[ring.hw[s] for s in row] for row in slots], np.int64).reshape(-1, 4, 2)
    return MosaicParams(slots=torch.from_numpy(slots), center=torch.from_numpy(center), hw=torch.from_numpy(hw))


def tile_pads(params: MosaicParams) -> np.ndarray:
    """Return (V, 4, 2) int64 ``(padw, padh)`` of tiles 0..3: ``canvas[y, x] = tile[y - padh, x - padw]``."""
    yc, xc = params.center[:, 0:1].numpy(), params.center[:, 1:2].numpy()
    h, w = params.hw[..., 0].numpy(), params.hw[..., 1].numpy()
    padw = np.concatenate([xc - w[:, 0:1], xc, xc - w[:, 2:3], xc], 1)
    padh = np.concatenate([yc - h[:, 0:1], yc - h[:, 1:2], yc, yc], 1)
    return np.stack([padw, padh], -1)


def boxes(labels: list, params: MosaicParams, imgsz: int) -> Boxes:
    """Canvas-frame boxes of V mosaics, in tile order 0..3 per sample, ``owner`` = virtual-sample row.

    Args:
        labels (list): ``labels[slot] = (cls (k,), bboxes (k, 4) normalized xywh)`` on the host.
        params (MosaicParams): Mosaic parameters.
        imgsz (int): Training image size; boxes are clipped to the ``2 * imgsz`` canvas.

    Returns:
        (Boxes): Host tensors; ``valid`` is False for boxes whose clipped area is zero.
    """
    slots = params.slots.reshape(-1).tolist()
    parts = [labels[s] for s in slots]
    counts = torch.tensor([len(c) for c, _ in parts], dtype=torch.int64)
    if not counts.sum():
        z = torch.zeros(0)
        return Boxes(z.view(0, 4), z, z.long(), z.bool())
    cls = torch.from_numpy(np.concatenate([c for c, _ in parts]))
    xywh = torch.from_numpy(np.concatenate([b for _, b in parts]))
    owner = torch.arange(len(slots)).div(4, rounding_mode="floor").repeat_interleave(counts)
    hw = params.hw.reshape(-1, 2).float().repeat_interleave(counts, 0)  # exact: sizes < 2^24
    pad = torch.from_numpy(tile_pads(params).reshape(-1, 2)).float().repeat_interleave(counts, 0)
    h, w = hw[:, 0], hw[:, 1]
    cx, cy, bw, bh = xywh.unbind(1)
    hbw, hbh = bw / 2, bh / 2
    # ops.xywh2xyxy, Instances.denormalize(w, h), Instances.add_padding(padw, padh), clip, remove_zero_area_boxes
    xyxy = torch.stack([(cx - hbw) * w, (cy - hbh) * h, (cx + hbw) * w, (cy + hbh) * h], 1) + pad.repeat(1, 2)
    xyxy = xyxy.clamp(0, 2 * imgsz)
    valid = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1]) > 0
    return Boxes(xyxy=xyxy, cls=cls, owner=owner, valid=valid)
