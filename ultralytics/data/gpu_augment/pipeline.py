# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""GPU training augmentation for detection (``gpu_aug=True``): dataset, pipeline and the loader that overlaps them.

``GPUAugDataset`` loads images and labels in the DataLoader workers exactly as ``YOLODataset`` does and applies no
transform. ``GPUAugment`` turns one such raw batch into the standard training batch with the augmentation of the CPU
``v8_transforms`` path, stage by stage bit-exact with OpenCV 4.x for given random parameters (OpenCV 5 interpolates its
warps in float32, which the GPU warp matches to within one level on average):

    mosaic phase:        ring push -> Mosaic4 + RandomPerspective (one fused warp) -> MixUp -> RandomHSV + RandomFlip
                         + Format (one fused pass)
    close_mosaic phase:  ring push -> RandomPerspective -> MixUp -> RandomHSV + RandomFlip + Format

``GPUAugLoader`` wraps the training ``InfiniteDataLoader``: a producer thread augments batch i+1 on a side CUDA stream
while the trainer runs batch i, so augmentation costs neither DataLoader worker CPU time nor training-loop time.
"""

from __future__ import annotations

import queue
import random
import threading
from typing import Any

import numpy as np
import torch

from ultralytics.data.augment import Compose
from ultralytics.data.dataset import YOLODataset
from ultralytics.utils import LOGGER, IterableSimpleNamespace
from ultralytics.utils.torch_utils import TORCH_2_0

from . import mixup, mosaic, perspective, photometric
from .contract import Boxes, to_device


def check_gpu_aug_args(args: IterableSimpleNamespace, device: torch.device) -> None:
    """Raise if the training arguments ask for augmentation the GPU pipeline does not reproduce.

    The GPU pipeline implements the detection ``v8_transforms`` path: Mosaic4 (``mosaic`` 0 or 1), RandomPerspective,
    MixUp, RandomHSV, RandomFlip and Format. Anything else would silently train with different augmentation than the CPU
    path, so it is refused instead.

    Args:
        args (IterableSimpleNamespace): Training arguments.
        device (torch.device): Training device of this rank.
    """
    problems = [] if device.type == "cuda" else [f"device='{device}' (CUDA only)"]
    if not TORCH_2_0:
        problems.append(f"torch=={torch.__version__} (2.0 or newer)")
    if args.task != "detect":
        problems.append(f"task='{args.task}' (detect only)")
    if args.mosaic not in {0.0, 1.0}:
        problems.append(f"mosaic={args.mosaic} (0.0 or 1.0 only)")
    problems += [f"{k}={getattr(args, k)} (0.0 only)" for k in ("cutmix", "copy_paste") if getattr(args, k)]
    if args.rect:
        problems.append("rect=True")
    if args.cache is True or str(args.cache).lower() == "ram":  # Mosaic then draws partners from the whole dataset
        problems.append(f"cache={args.cache!r} (mosaic partners come from recently loaded images; use 'disk' or False)")
    if getattr(args, "augmentations", None):
        problems.append("custom Albumentations augmentations")
    if problems:
        raise ValueError(f"gpu_aug=True does not support {', '.join(problems)}; use gpu_aug=False for these settings.")
    if getattr(args, "augmentations", None) is None:
        try:  # the CPU pipeline adds Blur, MedianBlur, ToGray and CLAHE (p=0.01 each) when albumentations is installed
            import albumentations  # noqa: F401

            LOGGER.warning("gpu_aug=True does not apply the default Albumentations transforms of the CPU pipeline.")
        except ImportError:
            pass


class GPUAugDataset(YOLODataset):
    """Training dataset of the GPU augmentation pipeline: loaded images and raw labels, no transforms.

    Images are loaded, resized and cached exactly as ``YOLODataset`` does it (``get_image_and_label``). The one random
    decision that needs another file stays in the worker: whether a sample gets a MixUp partner and which one, drawn
    like ``BaseMixTransform`` (``random.uniform(0, 1) > p`` skips, otherwise ``random.randint(0, len(dataset) - 1)``).

    Attributes:
        mosaic (bool): Whether batches go through Mosaic, False after ``close_mosaic``.
        mixup (float): Probability that a sample gets a MixUp partner, 0 after ``close_mosaic``.
        ring_capacity (int): ``max_buffer_length`` of the CPU pipeline, the size of the GPU partner pool.
    """

    def __init__(self, *args, **kwargs):
        """Initialize like ``YOLODataset``; only 3-channel detection datasets are supported."""
        super().__init__(*args, **kwargs)
        if self.use_segments or self.use_keypoints or self.use_obb or self.channels != 3:
            raise ValueError("gpu_aug=True supports 3-channel detection datasets only.")
        self.ring_capacity = self.max_buffer_length
        self.max_buffer_length = 0  # mosaic partners come from the GPU ring, so workers keep no image buffer

    def build_transforms(self, hyp: IterableSimpleNamespace | None = None) -> Compose:
        """Record the mosaic and MixUp settings; the GPU applies every transform (called again by ``close_mosaic``)."""
        self.mosaic = bool(hyp.mosaic) and not self.rect
        self.mixup = hyp.mixup if not self.rect else 0.0
        return Compose([])

    def _sample(self, index: int) -> dict[str, Any]:
        """Return the loaded BGR HWC image and normalized xywh labels of one dataset index."""
        label = self.get_image_and_label(index)
        instances = label["instances"]
        instances.convert_bbox("xywh")
        return {
            "img": torch.from_numpy(label["img"]),
            "cls": label["cls"].reshape(-1),
            "bboxes": instances.bboxes,
            "im_file": label["im_file"],
            "ori_shape": label["ori_shape"],
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Return one sample and its MixUp partner sample (or None)."""
        sample = self._sample(index)
        sample["mix"] = self._sample(random.randint(0, len(self) - 1)) if random.uniform(0, 1) <= self.mixup else None
        sample["mosaic"] = self.mosaic
        return sample

    @staticmethod
    def collate_fn(batch: list[dict]) -> dict[str, Any]:
        """Collate samples into lists; MixUp partners are listed after the mains with ``mix_owner`` their main row."""
        mixes = [(i, b["mix"]) for i, b in enumerate(batch) if b["mix"] is not None]
        items = batch + [m for _, m in mixes]
        return {
            "img": [b["img"] for b in items],
            "cls": [b["cls"] for b in items],
            "bboxes": [b["bboxes"] for b in items],
            "mix_owner": torch.tensor([i for i, _ in mixes], dtype=torch.int64),
            "mosaic": batch[0]["mosaic"],
            "im_file": tuple(b["im_file"] for b in batch),
            "ori_shape": tuple(b["ori_shape"] for b in batch),
        }


def _select(b: Boxes, rows: torch.Tensor, offset: int, device: torch.device) -> Boxes:
    """Move the boxes of ``rows`` to ``device`` with their owner shifted by ``-offset``."""
    return Boxes(*(to_device(x, device) for x in (b.xyxy[rows], b.cls[rows], b.owner[rows] - offset, b.valid[rows])))


class GPUAugment:
    """Detection training augmentation on the GPU, one instance per rank.

    Pixels run in three kernels per batch: the warp of all virtual samples (sampling the mosaic canvas straight from the
    ring), the MixUp blend, and HSV + flip + Format. Box math runs on the host, where the labels are, and the boxes move
    to the device in one copy before MixUp. Random parameters come from a per-rank host generator.

    Attributes:
        hyp (IterableSimpleNamespace): Augmentation hyperparameters (training arguments).
        imgsz (int): Training image size.
        device (torch.device): The rank's CUDA device.
        gen (np.random.Generator): Per-rank host generator all parameters are drawn from.
        ring (mosaic.RingBuffer): Recently loaded images, the mosaic partner pool.
        affine (bool): ``perspective == 0``, where ``RandomPerspective`` warps with ``cv2.warpAffine``.

    Examples:
        >>> aug = GPUAugment(trainer.args, 640, torch.device("cuda", 0), ring_capacity=128, batch=16)
        >>> batch = aug(raw_batch)  # img, cls, bboxes, batch_idx, im_file, ori_shape, resized_shape
    """

    def __init__(
        self,
        hyp: IterableSimpleNamespace,
        imgsz: int,
        device: torch.device,
        ring_capacity: int,
        batch: int,
        seed: int = 0,
        rank: int = 0,
    ):
        """Initialize the pipeline of one rank.

        Args:
            hyp (IterableSimpleNamespace): Augmentation hyperparameters (training arguments).
            imgsz (int): Training image size.
            device (torch.device): Device of this rank.
            ring_capacity (int): ``max_buffer_length`` of the training dataset.
            batch (int): Per-rank batch size.
            seed (int): Training seed, combined with ``rank`` for the host generator.
            rank (int): DDP rank (-1 for single-device training).
        """
        self.hyp = hyp
        self.imgsz = imgsz
        self.device = device
        self.gen = np.random.default_rng([seed, max(rank, 0)])
        self.ring = mosaic.RingBuffer(ring_capacity, batch, imgsz, device)
        self.affine = not hyp.perspective

    @torch.no_grad()
    def __call__(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Augment one ``GPUAugDataset`` batch on the current CUDA stream and return the training batch."""
        with torch.autocast(self.device.type, enabled=False):
            s, hyp, gen, ring = self.imgsz, self.hyp, self.gen, self.ring
            nb, mix_owner = len(batch["im_file"]), batch["mix_owner"]
            slots = [
                ring.push(im.to(self.device, non_blocking=True), c, b)
                for im, c, b in zip(batch["img"], batch["cls"], batch["bboxes"])
            ]  # mains, then MixUp partners
            if batch["mosaic"]:
                mp = mosaic.sample_params(ring, slots, s, gen)
                pp = perspective.sample_params([(2 * s, 2 * s)] * len(slots), (s, s), hyp, gen)
                img = perspective.warp_mosaic(ring.images, mp, pp, s, self.affine)
                boxes = mosaic.boxes(ring.labels, mp, s)
            else:
                hw = [ring.hw[i] for i in slots]
                pp = perspective.sample_params(hw, (s, s), hyp, gen)
                img = perspective.warp(ring.images, pp, (s, s), slots, hw, self.affine)
                boxes = perspective.boxes_from_labels([ring.labels[i] for i in slots], hw)
            boxes = perspective.transform_boxes(boxes, pp, (s, s), self.affine)
            is_main = boxes.owner < nb
            main_boxes = _select(boxes, is_main, 0, self.device)
            if len(mix_owner):
                partner_boxes = _select(boxes, ~is_main, nb, self.device)
                mp = mixup.sample_params(mix_owner, gen)
                img, main_boxes = mixup.apply(img[:nb], main_boxes, img[nb:], partner_boxes, mp)
            out = photometric.apply(img[:nb], main_boxes, photometric.sample_params(nb, hyp, gen))
        out.update(im_file=batch["im_file"], ori_shape=batch["ori_shape"], resized_shape=((s, s),) * nb)
        return out


class _Failure:
    """Exception carried from the producer thread to the consumer."""

    def __init__(self, exc: BaseException):
        self.exc = exc


class _Producer:
    """Thread that augments ``n`` batches from ``it`` with ``produce`` and queues the results."""

    def __init__(self, it, n: int, produce, device: torch.device, depth: int):
        self.q: queue.Queue = queue.Queue(maxsize=depth)
        self.stop = threading.Event()
        self.it, self.n, self.produce, self.device = it, n, produce, device
        self.thread = threading.Thread(target=self._run, name="gpu_aug_producer", daemon=True)
        self.thread.start()

    def _put(self, item) -> bool:
        while not self.stop.is_set():
            try:
                self.q.put(item, timeout=0.1)
                return True
            except queue.Full:
                pass
        return False

    def _run(self) -> None:
        try:
            torch.cuda.set_device(self.device)
            for _ in range(self.n):
                if self.stop.is_set() or not self._put(self.produce(next(self.it))):
                    return
        except BaseException as e:  # surface every failure (including StopIteration) in the training thread
            self._put(_Failure(e))

    def get(self):
        """Return the next ``(batch, event)``; re-raise a producer exception in the caller."""
        while True:
            try:
                item = self.q.get(timeout=1.0)
            except queue.Empty:
                if not self.thread.is_alive() and self.q.empty():
                    raise RuntimeError("gpu_aug producer thread stopped without producing the next batch")
                continue
            if isinstance(item, _Failure):
                raise item.exc
            return item

    def close(self) -> None:
        """Stop the thread and drop queued batches."""
        self.stop.set()
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        self.thread.join(timeout=60)


class GPUAugLoader:
    """Training loader that yields GPU-augmented batches, produced one step ahead on a side CUDA stream.

    Wraps the ``InfiniteDataLoader`` of a ``GPUAugDataset`` and forwards every other attribute (``dataset``,
    ``sampler``, ``num_workers``, ...) to it, so the trainer treats it like the CPU loader. Each epoch augments its
    first batch on the calling thread, then starts a producer thread for the rest: batch i+1 is augmented on a side
    stream while the trainer runs batch i. The consumer's stream waits on a CUDA event recorded after each batch, and
    ``record_stream`` keeps the caching allocator from reusing handed-over memory or the ring buffer early.

    Attributes:
        loader (InfiniteDataLoader): The raw-batch loader.
        aug (GPUAugment): The rank's augmentation pipeline.
        depth (int): Producer queue depth.
    """

    def __init__(self, loader, aug: GPUAugment, depth: int = 2):
        """Wrap ``loader`` with ``aug``."""
        self.loader = loader
        self.aug = aug
        self.depth = depth
        self.side = torch.cuda.Stream(aug.device)
        self.side.wait_stream(torch.cuda.current_stream(aug.device))  # the ring was allocated on the current stream
        aug.ring.images.record_stream(self.side)  # freeing it in close() waits for queued side-stream work
        self._producer: _Producer | None = None

    def __len__(self) -> int:
        """Return the number of batches per epoch."""
        return len(self.loader)

    def __getattr__(self, name: str):
        """Forward unknown attributes (dataset, sampler, num_workers, batch_size, ...) to the wrapped loader."""
        if name in {"loader", "aug", "_producer"}:
            raise AttributeError(name)
        return getattr(self.loader, name)

    def reset(self) -> None:
        """Stop the producer and reset the wrapped loader (new workers, e.g. after ``close_mosaic``)."""
        self._stop()
        self.loader.reset()

    def close(self) -> None:
        """Stop the producer, shut down the wrapped loader's workers and release the GPU ring buffer."""
        self._stop()
        self.loader.close()
        self.aug = None  # an OOM retry builds a new loader right after close(): free this ring first

    def _stop(self) -> None:
        if self._producer is not None:
            self._producer.close()
            self._producer = None

    def _produce(self, raw: dict[str, Any]) -> tuple[dict[str, Any], torch.cuda.Event]:
        """Augment ``raw`` on the side stream; return the batch and the event that marks it ready."""
        consumer = torch.cuda.default_stream(self.aug.device)  # the trainer runs on the default stream
        with torch.cuda.stream(self.side):
            out = self.aug(raw)
            for v in out.values():
                if isinstance(v, torch.Tensor):
                    v.record_stream(consumer)
            ev = torch.cuda.Event()
            ev.record(self.side)
        return out, ev

    def __iter__(self):
        """Yield ``len(self)`` augmented batches; the consumer's current stream waits for each one."""
        self._stop()
        n = len(self.loader)
        it = iter(self.loader)
        try:
            for i in range(n):
                if i == 0:
                    out, ev = self._produce(next(it))
                    if n > 1:
                        self._producer = _Producer(it, n - 1, self._produce, self.aug.device, self.depth)
                else:
                    out, ev = self._producer.get()
                torch.cuda.current_stream(self.aug.device).wait_event(ev)
                yield out
        finally:
            self._stop()
