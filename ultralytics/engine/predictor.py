# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""
Run prediction on images, videos, directories, globs, YouTube, webcam, streams, etc.

Usage - sources:
    $ yolo predict model=yolo26n.pt source=0                               # webcam
                                           img.jpg                         # image
                                           vid.mp4                         # video
                                           screen                          # screenshot
                                           path/                           # directory
                                           list.txt                        # list of images
                                           list.streams                    # list of streams
                                           'path/*.jpg'                    # glob
                                           'https://youtu.be/LNwODJXcvt4'  # YouTube
                                           'rtsp://example.com/media.mp4'  # RTSP, RTMP, HTTP, TCP stream

Usage - formats:
    $ yolo predict model=yolo26n.pt                 # PyTorch
                         yolo26n.torchscript        # TorchScript
                         yolo26n.pt2                # ExportedProgram
                         yolo26n.onnx               # ONNX Runtime or OpenCV DNN with dnn=True
                         yolo26n_openvino_model     # OpenVINO
                         yolo26n.engine             # TensorRT
                         yolo26n.mlpackage          # CoreML (macOS-only)
                         yolo26n.aimodel            # Apple Core AI
                         yolo26n_saved_model        # TensorFlow SavedModel
                         yolo26n.pb                 # TensorFlow GraphDef
                         yolo26n_edgetpu.tflite     # TensorFlow Edge TPU
                         yolo26n.tflite             # LiteRT
                         yolo26n_nxp.tflite         # NXP
                         yolo26n_paddle_model       # PaddlePaddle
                         yolo26n.mnn                # MNN
                         yolo26n_ncnn_model         # NCNN
                         yolo26n_imx_model          # Sony IMX
                         yolo26n_rknn_model         # Rockchip RKNN
                         yolo26n_executorch_model   # PyTorch ExecuTorch
                         yolo26n_axelera_model      # Axelera AI
                         yolo26n_deepx_model        # DEEPX
                         yolo26n_qnn.onnx           # Qualcomm QNN
                         yolo26n_hailo_model        # Hailo
                         yolo26n_ascend_model       # Huawei Ascend
                         yolo26n_xilinx_model       # AMD Xilinx
                         yolo26n_stedgeai.onnx      # ST Edge AI
                         yolo26n_axera_model        # AXERA
"""

from __future__ import annotations

import math
import os
import platform
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from copy import copy, deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import torch

from ultralytics.cfg import get_cfg, get_save_dir
from ultralytics.data import load_inference_source
from ultralytics.data.augment import LetterBox
from ultralytics.data.loaders import LoadImagesAndVideos
from ultralytics.nn.autobackend import AutoBackend
from ultralytics.utils import (
    DEFAULT_CFG,
    LOGGER,
    MACOS,
    PREDICT_IOU,
    PREDICT_MAX_DET,
    WINDOWS,
    callbacks,
    colorstr,
    ops,
)
from ultralytics.utils.checks import check_imgsz, check_imshow
from ultralytics.utils.plotting import class_activation_map
from ultralytics.utils.torch_utils import attempt_compile, smart_inference_mode

STREAM_WARNING = """
Inference results will accumulate in RAM unless `stream=True` is passed, which can cause out-of-memory errors for large
sources or long-running streams and videos. See https://docs.ultralytics.com/modes/predict for help.

Example:
    results = model(source=..., stream=True)  # generator of Results objects
    for r in results:
        boxes = r.boxes  # Boxes object for bbox outputs
        masks = r.masks  # Masks object for segment masks outputs
        probs = r.probs  # Class probabilities for classification outputs
"""


def _prefetch(iterator):
    """Yield items while loading the next one on a worker thread."""
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(next, iterator)
        while True:
            try:
                item = future.result()
            except StopIteration:
                return
            future = executor.submit(next, iterator)
            yield item


@lru_cache(maxsize=1)
def _mps_rgb():
    """Build the single-image MPS kernel once and use PyTorch's exact uint8 normalization values."""
    shader = torch.mps.compile_shader("""
        #include <metal_stdlib>
        using namespace metal;
        kernel void rgb(device const uchar *bgr, device const float *values, device float *out,
                        uint i [[thread_position_in_grid]], uint n [[threads_per_grid]]) {
            out[i] = values[bgr[3 * i + 2]];
            out[n + i] = values[bgr[3 * i + 1]];
            out[2 * n + i] = values[bgr[3 * i]];
        }
    """)
    values = torch.arange(256, device="mps", dtype=torch.uint8)
    return shader.rgb, torch.div(values, 255, out=torch.empty(256, device="mps", dtype=torch.float32))


class BasePredictor:
    """A base class for creating predictors.

    This class provides the foundation for prediction functionality, handling model setup, inference, and result
    processing across various input sources.

    Attributes:
        args (SimpleNamespace): Configuration for the predictor.
        save_dir (Path): Directory to save results.
        done_warmup (bool): Whether the model has been warmed up.
        model (torch.nn.Module): Model used for prediction.
        data (str | Path | None): Copy of args.data, the dataset YAML AutoBackend falls back to for class names.
        imgsz (list[int]): Checked inference image size (height, width).
        device (torch.device): Device used for prediction.
        dataset (Dataset): Dataset used for prediction.
        vid_writer (dict[Path, cv2.VideoWriter]): Dictionary of {save_path: video_writer} for saving video output.
        plotted_img (np.ndarray): Last plotted image.
        source_type (SimpleNamespace): Type of input source.
        seen (int): Number of images processed.
        speed (dict[str, float] | None): Per-image preprocess, inference and postprocess times in ms, once run.
        pixels (int | None): Mean per-image inference area in pixels, once a run completes.
        windows (list[str]): List of window names for visualization.
        batch (tuple): Current batch data.
        results (list[Any]): Current batch results.
        transforms (Callable): Image transforms for classification.
        callbacks (dict[str, list[Callable]]): Callback functions for different events.
        txt_path (Path): Path to save text results.
        _lock (threading.Lock): Lock for thread-safe inference.
        scale_fill (bool): Whether pre_transform stretches images to imgsz instead of letterboxing them.
        default_conf (float): Confidence threshold used when the `conf` argument is unset.
        default_iou (float): NMS IoU threshold used when the `iou` argument is unset.
        default_max_det (int): Maximum detections per image used when the `max_det` argument is unset.

    Methods:
        preprocess: Prepare input image before inference.
        inference: Run inference on a given image.
        postprocess: Process raw predictions into structured results.
        predict_cli: Run prediction for command line interface.
        setup_source: Set up input source and inference mode.
        stream_inference: Stream inference on input source.
        setup_model: Initialize and configure the model.
        write_results: Write inference results to files.
        save_predicted_images: Save prediction visualizations.
        show: Display results in a window.
        run_callbacks: Execute registered callbacks for an event.
        add_callback: Register a new callback function.
    """

    task: str | None = None
    scale_fill = False
    default_conf = 0.25
    default_iou = PREDICT_IOU
    default_max_det = PREDICT_MAX_DET

    def __init__(
        self,
        cfg=DEFAULT_CFG,
        overrides: dict[str, Any] | None = None,
        _callbacks: dict | None = None,
    ):
        """Initialize the BasePredictor class.

        Args:
            cfg (str | Path | dict | SimpleNamespace): Path to a configuration file or a configuration dictionary.
            overrides (dict, optional): Configuration overrides.
            _callbacks (dict, optional): Dictionary of callback functions.
        """
        self.args = get_cfg(cfg, overrides)
        if self.task:
            self.args.task = self.task
        self.args.mode = "track" if self.args.mode == "track" else "predict"  # keep track mode so tracker callbacks run
        self.save_dir = get_save_dir(self.args)
        if self.args.conf is None:
            self.args.conf = self.default_conf
        if self.args.iou is None:
            self.args.iou = self.default_iou
        self.done_warmup = False
        if self.args.show:
            self.args.show = check_imshow(warn=True)

        # Usable if setup is done
        self.model = None
        self.data = self.args.data
        self.imgsz = None
        self.device = None
        self.dataset = None
        self.vid_writer, self._writer, self._writing = {}, None, None  # writers by save path, loop's encoder
        self.plotted_img = None
        self.source_type = None
        self.seen = 0
        self.speed = None  # per-image speeds, set once a run completes
        self.pixels = None  # mean per-image inference area, set once a run completes
        self.windows = []
        self.screen = None  # cached screen resolution (width, height) for show=True scaling
        self.batch = None
        self.results = None
        self.transforms = None
        self.callbacks = _callbacks or callbacks.get_default_callbacks()
        self.txt_path = None
        self._lock = threading.Lock()  # for automatic thread-safe inference
        callbacks.add_integration_callbacks(self)

    def _normalize_batch(self, im: torch.Tensor, non_blocking: bool = False) -> torch.Tensor:
        """Convert a BHWC uint8 batch to the normalized BCHW RGB batch the model expects, on its device."""
        im = im.to(self.device, non_blocking=non_blocking).permute(0, 3, 1, 2)  # transfer uint8, reorder on device
        dtype = torch.half if self.model.fp16 else torch.float
        if self.device.type in {"cuda", "mps"}:  # flip the strided view, then one kernel writes the dense fp16/32 batch
            if (
                self.device.type == "mps"
                and dtype == torch.float
                and im.dtype == torch.uint8
                and im.shape[:2] == (1, 3)
                and im.is_contiguous(memory_format=torch.channels_last)
                and im.storage_offset() == 0
                and 0 < im.numel() < 2**32
                and hasattr(torch.mps, "compile_shader")
            ):
                kernel, values = _mps_rgb()
                out = torch.empty(im.shape, dtype=dtype, device=self.device)
                kernel(im, values, out, threads=im.numel() // 3)
                return out
            im = im.flip(1) if im.shape[1] == 3 else im  # BGR to RGB
            return torch.div(im, 255, out=torch.empty(im.shape, dtype=dtype, device=self.device))
        im = im.contiguous()  # dense first for a faster flip on CPU
        if im.shape[1] == 3:
            im = im.flip(1)  # BGR to RGB
        return im.to(dtype).div_(255)  # uint8 to fp16/32, 0 - 255 to 0.0 - 1.0

    def preprocess(self, im: torch.Tensor | list[np.ndarray]) -> torch.Tensor:
        """Prepare input image before inference.

        Args:
            im (torch.Tensor | list[np.ndarray]): Images of shape (N, 3, H, W) for tensor, already RGB and normalized to
                0.0-1.0, or [(H, W, 3) x N] for list of BGR uint8 arrays. See
                ultralytics.data.loaders.LoadTensor._single_check for tensor input requirements.

        Returns:
            (torch.Tensor): Preprocessed image tensor of shape (N, 3, H, W).
        """
        if not isinstance(im, torch.Tensor):
            if self.device.type == "cuda" and len(im) == 1 and (out := self._preprocess_cuda_single(im[0])) is not None:
                return out
            im = self.pre_transform(im)
            # For a single image, add a batch dimension without the copy required by np.stack().
            im = torch.from_numpy(im[0]).unsqueeze(0) if len(im) == 1 else torch.from_numpy(np.stack(im))
            im = self._normalize_batch(im)
        else:
            im = im.to(self.device, torch.float16 if self.model.fp16 else torch.float32)  # already 0-1, MPS no fp64
        return im

    def _preprocess_tiles(self, im0s: list[np.ndarray], batch, windows: list, last: bool, cache: dict) -> torch.Tensor:
        """Preprocess one tile batch, cropping exact-size tiles on device from source images uploaded once."""
        images, needed = batch[1], {i for i, _ in windows}
        for i in cache.keys() - needed:  # sources with no tiles left
            del cache[i]
        if (
            type(self).preprocess is not BasePredictor.preprocess
            or type(self).pre_transform is not BasePredictor.pre_transform
            or {x.shape[:2] for x in im0s} != {tuple(self.imgsz)}  # tiles that need letterboxing
            or sum(images[i].nbytes for i in needed) > 16 * sum(x.nbytes for x in im0s)  # below these tiles' inference
            or any(min(images[i].strides) < 0 for i in needed)
        ):
            return self.preprocess(im0s)
        for i in needed - cache.keys():
            cache[i] = torch.from_numpy(images[i]).to(self.device)
        im = self._normalize_batch(torch.stack([cache[i][y1:y2, x1:x2] for i, (x1, y1, x2, y2) in windows]))
        if last:  # release the sources before inference
            cache.clear()
        return im

    def inference(self, im: torch.Tensor, *args, **kwargs):
        """Run inference on a given image using the specified model and arguments."""
        embed = self.args.embed or (getattr(self, "_embed", None) if self.args.mode == "track" else None)
        skip = self.source_type.tensor or self.args.augment or self.args.embed  # unsupported with activation maps
        if self.args.visualize and getattr(self.model, "base_model", True) and not skip:
            return class_activation_map(
                self.model,
                im,
                self.batch[0],
                self.save_dir,
                *args,
                conf=self.args.conf,
                classes=self.args.classes,
                embed=embed,
                **kwargs,
            )
        return self.model(im, *args, augment=self.args.augment, embed=embed, **kwargs)

    def _letterbox(self, same_shapes: bool) -> LetterBox:
        """Create the LetterBox transform configured for this predictor and batch."""
        return LetterBox(
            self.imgsz,
            auto=same_shapes
            and self.args.rect
            and not self.scale_fill
            and (self.model.format == "pt" or getattr(self.model, "dynamic", False)),
            scale_fill=self.scale_fill,
            stride=self.model.stride,
        )

    def _preprocess_cuda_single(self, x: np.ndarray) -> torch.Tensor | None:
        """Letterbox one BGR uint8 frame directly into an event-guarded pinned buffer and upload to CUDA."""
        if type(self).pre_transform is not BasePredictor.pre_transform or "pre_transform" in self.__dict__:
            return None
        if not isinstance(x, np.ndarray) or not x.size or x.shape[2:] != (3,) or x.dtype != np.uint8:
            return None
        lb = self._letterbox(True)
        p = lb.get_params({"img": x})
        h0, w0, (nw, nh) = x.shape[0], x.shape[1], p["new_unpad"]
        top, bottom, left, right = p["top"], p["bottom"], p["left"], p["right"]
        key = (self.device, nh + top + bottom, nw + left + right, top, left, nh, nw)
        if (c := getattr(self, "_pin_cache", None)) is not None:
            c[3].synchronize()
        if c is None or c[0] != key:
            pin = torch.empty((1, *key[1:3], 3), dtype=torch.uint8, pin_memory=True).fill_(lb.padding_value)
            c = self._pin_cache = (key, pin, pin[0].numpy(), torch.cuda.Event())
        dst = c[2][top : top + nh, left : left + nw]
        # Banded downscale stays bit-exact with cv2.resize only when h0 / nh is dyadic (nh // g is a power of 2).
        g = math.gcd(h0, nh) if h0 > nh else 1
        k = min(4, g, os.cpu_count() or 1) if g > 1 and not ((nh // g) & (nh // g - 1)) else 1
        if (w0, h0) == (nw, nh):
            dst[:] = x
        elif k > 1:
            if (pool := getattr(self, "_resize_pool", None)) is None:
                self._resize_pool = pool = ThreadPoolExecutor(max_workers=3)
            cuts, sh, du = [(g * i) // k for i in range(k + 1)], h0 // g, nh // g
            bands = [(x[a * sh : b * sh], (nw, (b - a) * du), dst[a * du : b * du]) for a, b in zip(cuts, cuts[1:])]
            futs = [pool.submit(cv2.resize, *b, interpolation=lb.interpolation) for b in bands[1:]]
            cv2.resize(*bands[0], interpolation=lb.interpolation)
            for f in futs:
                f.result()
        else:
            cv2.resize(x, (nw, nh), dst, interpolation=lb.interpolation)
        out = self._normalize_batch(c[1], non_blocking=True)
        c[3].record(torch.cuda.current_stream(self.device))
        return out

    def pre_transform(self, im: list[np.ndarray]) -> list[np.ndarray]:
        """Pre-transform input image before inference.

        Args:
            im (list[np.ndarray]): List of images with shape [(H, W, 3) x N].

        Returns:
            (list[np.ndarray]): List of transformed images.
        """
        letterbox = self._letterbox(len({x.shape for x in im}) == 1)
        size = tuple(self.imgsz)
        return [x if x.shape[:2] == size and min(x.strides) >= 0 else letterbox(image=x) for x in im]

    def postprocess(self, preds, img, orig_imgs):
        """Post-process predictions for an image and return them."""
        return preds

    def __call__(self, source=None, model=None, stream: bool = False, *args, **kwargs):
        """Perform inference on an image or stream.

        Args:
            source (str | Path | list[str] | list[Path] | list[np.ndarray] | np.ndarray | torch.Tensor, optional):
                Source for inference.
            model (str | Path | torch.nn.Module, optional): Model for inference.
            stream (bool): Whether to stream the inference results. If True, returns a generator.
            *args (Any): Additional arguments for the inference method.
            **kwargs (Any): Additional keyword arguments for the inference method.

        Returns:
            (list[ultralytics.engine.results.Results] | generator): Results objects or generator of Results objects.
        """
        self.stream = stream
        if stream:
            return self.stream_inference(source, model, *args, **kwargs)
        else:
            return list(self.stream_inference(source, model, *args, **kwargs))  # merge list of Results into one

    def predict_cli(self, source=None, model=None, cfg=None):
        """Run prediction for the Command Line Interface (CLI).

        This function is designed to run predictions using the CLI. It sets up the source and model, then processes the
        inputs in a streaming manner. This method ensures that no outputs accumulate in memory by consuming the
        generator without storing results.

        Args:
            source (str | Path | list[str] | list[Path] | list[np.ndarray] | np.ndarray | torch.Tensor, optional):
                Source for inference.
            model (str | Path | torch.nn.Module, optional): Model for inference.
            cfg (SimpleNamespace, optional): Arguments for this run, applied under the inference lock.

        Notes:
            Do not modify this function or remove the generator. The generator ensures that no outputs are
            accumulated in memory, which is critical for preventing memory issues during long-running predictions.
        """
        gen = self.stream_inference(source, model, cfg=cfg)
        for _ in gen:  # sourcery skip: remove-empty-nested-block, noqa
            pass

    def setup_source(self, source, stride: int | None = None):
        """Set up source and inference mode.

        Args:
            source (str | Path | list[str] | list[Path] | list[np.ndarray] | np.ndarray | torch.Tensor): Source for
                inference.
            stride (int, optional): Model stride for image size checking.
        """
        if hasattr(self.model, "imgsz") and not getattr(self.model, "dynamic", False):
            self.args.imgsz = self.model.imgsz  # every run reuses imgsz from export metadata, not just the first
        self.imgsz = check_imgsz(self.args.imgsz, stride=stride or self.model.stride, min_dim=2)  # check image size
        self.dataset = load_inference_source(
            source=source,
            batch=self.args.batch,
            vid_stride=self.args.vid_stride,
            buffer=self.args.stream_buffer,
            channels=getattr(self.model, "channels", 3),
        )
        self.source_type = self.dataset.source_type
        if (
            self.source_type.stream
            or self.source_type.screenshot
            or len(self.dataset) > 1000  # many images
            or any(getattr(self.dataset, "video_flag", [False]))
        ) and not getattr(self, "stream", True):  # long sequence
            LOGGER.warning(STREAM_WARNING)
        self.vid_writer = {}

    def _batches(self, batches):
        """Run source callbacks before expanding each loaded batch into native tiles."""
        for self.batch, self.dataset in batches:
            self.run_callbacks("on_predict_batch_start")
            yield from self._batch_tiles(self.batch, self.dataset)

    def _batch_tiles(self, batch, dataset):
        """Expand one loaded source batch into bounded tiles, retaining the original batch metadata."""
        from ultralytics.data.loaders import tile_batches

        if not self.args.tile:
            yield batch, dataset, None
            return
        size = self.imgsz if self.args.tile is True else self.args.tile
        paths, images, info = batch
        cache = {}  # uint8 source images on device, shared by the tile batches that crop them
        for crops, windows, last in tile_batches(images, size, self.args.batch, self.args.tile_overlap):
            yield (
                ([paths[i] for i, _ in windows], crops, [info[i] for i, _ in windows]),
                dataset,
                (batch, windows, last, cache),
            )

    def finalize_results(self, results: list) -> list:
        """Apply source-level postprocessing after restoring any tiles to the original image."""
        return results

    @smart_inference_mode()
    def stream_inference(self, source=None, model=None, *args, cfg=None, **kwargs):
        """Stream inference on input source and save results to file.

        Args:
            source (str | Path | list[str] | list[Path] | list[np.ndarray] | np.ndarray | torch.Tensor, optional):
                Source for inference.
            model (str | Path | torch.nn.Module, optional): Model for inference.
            *args (Any): Additional arguments for the inference method.
            cfg (SimpleNamespace, optional): Arguments for this run, applied under the inference lock.
            **kwargs (Any): Additional keyword arguments for the inference method.

        Yields:
            (ultralytics.engine.results.Results | torch.Tensor): Results objects, or embedding tensors when `embed` is
                set.
        """
        with self._lock:  # for thread-safe inference
            if cfg is not None:  # this call's args and save_dir, set under the lock so concurrent calls keep their own
                keys = ("project", "name", "save_dir", "exist_ok")  # args that set save_dir
                if any(getattr(cfg, k, None) != getattr(self.args, k, None) for k in keys):
                    self.save_dir = get_save_dir(cfg)
                self.args = cfg
            if self.args.verbose:
                LOGGER.info("")
            if self.args.conf is None:
                self.args.conf = self.default_conf
            if self.args.iou is None:  # Model.predict resets a reused predictor's args to the defaults
                self.args.iou = self.default_iou
            if self.model is None:
                self.setup_model(model)
            if self.args.max_det is None:
                saved = getattr(self.model.model, "ckpt_max_det", None) if self.model.format == "pt" else None
                self.args.max_det = max(self.default_max_det, saved or 0)
            if not getattr(self.model, "base_model", True) and (
                unsupported := [k for k in ("augment", "embed", "visualize") if getattr(self.args, k)]
            ):
                LOGGER.warning(f"{unsupported} not supported by this model (format='{self.model.format}'), ignoring.")
                self.args.augment, self.args.embed, self.args.visualize = False, None, False

            if self.model.format == "pt" and self.model.end2end:
                # Class filtering needs candidates before max_det truncation.
                self.model.model.set_head_attr(max_det=max(self.args.max_det, 300), agnostic_nms=self.args.agnostic_nms)
            # Setup source every time predict is called
            self.setup_source(source if source is not None else self.args.source)

            # Check if save_dir/ label file exists
            if self.args.save or self.args.save_txt or self.args.save_frames:
                (self.save_dir / "labels" if self.args.save_txt else self.save_dir).mkdir(parents=True, exist_ok=True)

            self.seen, self.speed, self.pixels, self.windows, self.batch, self._bases = 0, None, None, [], None, set()
            self._sources = {}  # output base of each video path, stream slot, or batch image
            self._writer, self._writing = ThreadPoolExecutor(max_workers=1), None
            px = 0  # inference pixels summed per image, so a mixed-shape source averages rather than reports its last
            profilers = (
                ops.Profile(device=self.device),
                ops.Profile(device=self.device),
                ops.Profile(device=self.device),
            )
            dataset = self.dataset
            batches = ((batch, dataset) for batch in dataset)
            if (  # overlap loading with inference; each batch carries a snapshot of the loader's mode, frame and fps
                (self.device.type == "cuda" or getattr(self.model, "prefetch", False))
                and isinstance(dataset, LoadImagesAndVideos)
                and not any(getattr(dataset, "pdf_flag", ()))  # PDFium requires serial calls on the calling thread
                and (dataset.nf > dataset.ni or len(dataset) > 1)
            ):
                batches = _prefetch((batch, copy(dataset)) for batch in dataset)
            try:
                if self.args.tile and (
                    self.source_type.tensor or self.args.embed or self.args.visualize or self.args.task == "ocr"
                ):
                    raise ValueError("tile requires image/video sources without embed, visualize, or task='ocr'.")
                self.run_callbacks("on_predict_start")
                tile_results, tile_windows = [], []
                for batch, snapshot, tile_context in self._batches(batches):
                    self.batch, self.dataset = batch, snapshot
                    if not tile_results:
                        start_times = [p.t for p in profilers]
                        pixels = 0
                    paths, im0s, s = self.batch

                    # Preprocess
                    with profilers[0]:
                        im = self._preprocess_tiles(im0s, *tile_context) if tile_context else self.preprocess(im0s)

                    if not self.done_warmup:
                        self.model.warmup(im=im)
                        self.done_warmup = True

                    # Inference
                    with profilers[1]:
                        preds = self.inference(im, *args, **kwargs)
                        if self.args.embed and not isinstance(self.args.embed, int):  # an int keeps the predictions
                            yield from [preds] if isinstance(preds, torch.Tensor) else preds  # yield embed tensors
                            continue

                    # Postprocess
                    pixels += im.shape[0] * im.shape[2] * im.shape[3]
                    with profilers[2]:
                        self.results = self.postprocess(preds, im, im0s)
                        if tile_context is not None:
                            from ultralytics.engine.results import Results

                            original, windows, last, _ = tile_context
                            tile_results.extend(self.results)
                            tile_windows.extend(windows)
                            if not last:
                                continue
                            self.batch = original
                            paths, im0s, s = original
                            groups = [([], []) for _ in im0s]
                            for result, (i, window) in zip(tile_results, tile_windows):
                                groups[i][0].append(result)
                                groups[i][1].append(window)
                            self.results = [
                                Results.merge_tiles(
                                    r, w, image, self.args.iou, self.args.agnostic_nms, self.args.max_det
                                )
                                for (r, w), image in zip(groups, im0s)
                            ]
                            tile_results.clear()
                            tile_windows.clear()
                        self.results = self.finalize_results(self.results)
                    self.run_callbacks("on_predict_postprocess_end")

                    # Visualize, save, write results
                    n = len(im0s)
                    try:
                        for i in range(n):
                            self.seen += 1
                            px += pixels / n
                            self.results[i].speed = {
                                k: (p.t - t) * 1e3 / n
                                for k, p, t in zip(("preprocess", "inference", "postprocess"), profilers, start_times)
                            }
                            self.results[i].colors = getattr(self.model, "colors", None)  # model class colors
                            if (
                                self.args.verbose
                                or self.args.save
                                or self.args.save_txt
                                or self.args.save_crop
                                or self.args.save_frames
                                or self.args.show
                            ):
                                s[i] += self.write_results(i, Path(paths[i]), im, s)
                    except StopIteration:
                        break

                    # Print batch results
                    if self.args.verbose:
                        LOGGER.info("\n".join(s))

                    self.run_callbacks("on_predict_batch_end")
                    yield from self.results
            finally:  # also runs when a stream=True consumer abandons the generator or an error aborts the loop
                self._writer.shutdown()  # finish the last frame before releasing its video writer
                for v in self.vid_writer.values():
                    v.release()
                batches.close()  # stop the prefetch worker before releasing the capture it reads
                if hasattr(dataset, "close"):  # stop LoadStreams threads and release source captures
                    dataset.close()
                if self._writing:
                    self._writing.result()  # surface a failed final video write, also when the consumer stops early

            # Final results, under the lock: seen is reset by every run, so reading it outside could divide this run's
            # profilers by a concurrent run's count. px and profilers are locals and are already private to this run.
            if seen := self.seen:
                t = tuple(x.t / seen * 1e3 for x in profilers)  # speeds per image
                self.speed = dict(zip(("preprocess", "inference", "postprocess"), t))
                self.pixels = round(px / seen)  # mean area, pairing with speeds that are themselves per-image means
                if self.args.verbose:
                    LOGGER.info(
                        f"Speed: %.1fms preprocess, %.1fms inference, %.1fms postprocess per image at shape "
                        f"{(min(self.args.batch if self.args.tile else dataset.bs, seen), *im.shape[1:])}" % t
                    )

            if self.args.show:
                cv2.destroyAllWindows()  # close any open windows

            if self.args.save or self.args.save_txt or self.args.save_crop or self.args.save_frames:
                nl = len(list(self.save_dir.glob("labels/*.txt")))  # number of labels
                s = f"\n{nl} label{'s' * (nl > 1)} saved to {self.save_dir / 'labels'}" if self.args.save_txt else ""
                LOGGER.info(f"Results saved to {colorstr('bold', self.save_dir)}{s}")
        self.run_callbacks("on_predict_end")  # outside the lock, so a callback can predict with this model

    @smart_inference_mode(False)
    def setup_model(self, model, verbose: bool = True):
        """Initialize YOLO model with given parameters and set it to evaluation mode.

        Args:
            model (str | Path | torch.nn.Module): Model to load or use.
            verbose (bool): Whether to print verbose output.
        """
        model = deepcopy(model)
        self.model = AutoBackend(
            model=model or self.args.model,
            device=self.args.device,
            dnn=self.args.dnn,
            data=self.args.data,
            fp16=self.args.quantize == 16,
            channels_last=self.args.channels_last,
            fuse=True,
            verbose=verbose,
            end2end=self.args.nms is False,
        )

        self.device = self.model.device  # update device
        if self.device.type == "cpu" and self.model.format in {"onnx", "openvino"}:
            torch.set_num_threads(min(2, torch.get_num_threads()))  # pre/postprocess only; idle OpenMP threads spin
        self.model.eval()
        self.model = attempt_compile(self.model, device=self.device, mode=self.args.compile)

    def write_results(self, i: int, p: Path, im: torch.Tensor, s: list[str]) -> str:
        """Write inference results to a file or directory.

        Args:
            i (int): Index of the current image in the batch.
            p (Path): Path to the current image.
            im (torch.Tensor): Preprocessed image tensor.
            s (list[str]): List of result strings.

        Returns:
            (str): String with result information.
        """
        string = ""  # print string
        if len(im.shape) == 3:
            im = im[None]  # expand for batch dim
        if self.source_type.stream or self.source_type.from_img or self.source_type.tensor:  # batch_size >= 1
            string += f"{i}: "
            frame = self.dataset.count
        elif self.source_type.screenshot:
            frame = self.dataset.frame
        else:
            match = re.search(r"frame (\d+)/", s[i])
            frame = int(match[1]) if match else None  # None if frame undetermined

        key = p if self.dataset.mode == "video" else i  # a video keeps one base across its frames, a stream per slot
        # A repeated video file starts at frame 1 and needs its own output base so it does not overwrite an earlier pass
        if self.dataset.mode == "image" or key not in self._sources or (key == p and frame == 1):
            base, k = p.stem, 1
            # same-stem sources (bus.jpg + bus.png, a/clip.mp4 + b/clip.mp4) get -2, -3..., as does a video whose
            # <base>_<frame> labels would overwrite an earlier image's (clip_1.jpg + clip.mp4; images load first)
            while base.casefold() in self._bases or (
                key == p and any(re.fullmatch(rf"{re.escape(base.casefold())}_[1-9]\d*", b) for b in self._bases)
            ):
                k += 1
                base = f"{p.stem}-{k}"
            self._bases.add(base.casefold())
            self._sources[key] = base
        base = self._sources[key]
        self.txt_path = self.save_dir / "labels" / (base + ("" if self.dataset.mode == "image" else f"_{frame}"))
        string += "{:g}x{:g} ".format(*im.shape[2:])
        result = self.results[i]
        result.save_dir = self.save_dir.__str__()  # used in other locations
        string += f"{result.verbose()}{result.speed['inference']:.1f}ms"

        # Add predictions to image
        if self.args.save or self.args.save_frames or self.args.show:
            self.plotted_img = result.plot(
                line_width=self.args.line_width,
                boxes=self.args.show_boxes,
                conf=self.args.show_conf,
                labels=self.args.show_labels,
            )

        # Save results
        if self.args.save_txt:
            Path(f"{self.txt_path}.txt").unlink(missing_ok=True)  # replace, not append to, a previous run's labels
            result.save_txt(f"{self.txt_path}.txt", save_conf=self.args.save_conf)
        if self.args.save_crop:
            result.save_crop(save_dir=self.save_dir / "crops", file_name=f"{self.txt_path.name}.jpg")
        if self.args.show:
            self.show(str(p))
        if self.args.save or self.args.save_frames:
            self.save_predicted_images(self.save_dir / (base + p.suffix), frame, i)

        return string

    def save_predicted_images(self, save_path: Path, frame: int | None = 0, i: int = 0):
        """Save video predictions as mp4/avi, video frames as jpg with `save_frames`, or images as jpg.

        Args:
            save_path (Path): Path to save the results.
            frame (int | None): Frame number for video mode.
            i (int): Index of the current image in the batch, selecting its stream FPS.
        """
        im = self.plotted_img

        # Save videos and streams
        if self.dataset.mode in {"stream", "video"}:
            if self.args.save_frames:  # independent of save, which controls the video file
                frames_path = self.save_dir / f"{save_path.stem}_frames"  # save frames to a separate directory
                frames_path.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(frames_path / f"{save_path.stem}_{frame}.jpg"), im)
            if self.args.save:  # save video, encoding on a thread (OpenCV releases the GIL) during the next frame
                if self._writing:
                    self._writing.result()  # finish the previous frame before releasing or reusing its writer
                if save_path not in self.vid_writer:  # new video
                    while self.dataset.mode == "video" and self.vid_writer:  # sequential files, concurrent streams
                        self.vid_writer.popitem()[1].release()
                    fps = self.dataset.fps[i] if self.source_type.stream else self.dataset.fps
                    suffix, fourcc = (".mp4", "avc1") if MACOS else (".avi", "WMV2") if WINDOWS else (".avi", "MJPG")
                    self.vid_writer[save_path] = cv2.VideoWriter(
                        filename=str(Path(save_path).with_suffix(suffix)),
                        fourcc=cv2.VideoWriter_fourcc(*fourcc),
                        fps=fps / self.args.vid_stride if fps > 0 else 1,  # preserve positive rates, including <1 FPS
                        frameSize=(im.shape[1], im.shape[0]),  # (width, height)
                    )
                write = self.vid_writer[save_path].write  # copy for the thread (callbacks draw); no future when inline
                self._writing = self._writer.submit(write, im.copy()) if self._writer else write(im) and None

        # Save images
        else:
            cv2.imwrite(str(save_path.with_suffix(".jpg")), im)  # save to JPG for best support

    def show(self, p: str = ""):
        """Display an image in a window."""
        im = self.plotted_img
        if platform.system() in {"Linux", "Windows"} and p not in self.windows:  # macOS scales natively
            self.windows.append(p)
            name = p.encode("unicode_escape").decode()  # match patched cv2.imshow window name
            cv2.namedWindow(name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)  # allow window resize and scaling
            h, w = im.shape[:2]
            try:  # size window to fit screen once on creation if image larger than screen resolution
                if self.screen is None:
                    root = __import__("tkinter").Tk()
                    root.withdraw()  # hide the empty Tk window
                    self.screen = 0.9 * root.winfo_screenwidth(), 0.9 * root.winfo_screenheight()  # 0.9 taskbar margin
                    root.destroy()
                r = min(self.screen[0] / w, self.screen[1] / h, 1.0)
                cv2.resizeWindow(name, max(1, int(w * r)), max(1, int(h * r)))  # (width, height)
            except Exception:
                cv2.resizeWindow(name, w, h)
        cv2.imshow(p, im)
        if cv2.waitKey(300 if self.dataset.mode == "image" else 1) & 0xFF == ord("q"):  # 300ms if image; else 1ms
            raise StopIteration

    def run_callbacks(self, event: str):
        """Run all registered callbacks for a specific event."""
        for callback in self.callbacks.get(event, []):
            callback(self)

    def add_callback(self, event: str, func: Callable):
        """Add a callback function for a specific event."""
        self.callbacks[event].append(func)
