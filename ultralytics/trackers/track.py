# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from concurrent.futures import ThreadPoolExecutor
from copy import copy
from functools import lru_cache, partial

import numpy as np
import torch

from ultralytics.cfg import TASKS, TRACK_TASKS
from ultralytics.engine.results import Boxes
from ultralytics.utils import MACOS, MACOS_VERSION, YAML, IterableSimpleNamespace
from ultralytics.utils.checks import check_version, check_yaml
from ultralytics.utils.ops import clip_boxes
from ultralytics.utils.torch_utils import TORCH_2_1

from .bot_sort import BOTSORT
from .byte_tracker import BYTETracker
from .deep_oc_sort import DeepOCSORT
from .fast_tracker import FASTTracker
from .oc_sort import OCSORT
from .track_tracker import TRACKTRACK
from .ultralytics_tracker import _GRID_X, _GRID_Y, UltralyticsTracker

_MPS_GRID_SAMPLE = TORCH_2_1 and MACOS and check_version(MACOS_VERSION, "13.2")


@lru_cache(maxsize=8)
def _mask_points(device: torch.device) -> torch.Tensor:
    """Return cached 12x6 box-relative sampling points derived from UltralyticsTracker's color grid."""
    pts = np.stack(np.broadcast_arrays(_GRID_X, _GRID_Y.T), -1).reshape(-1, 2)
    return torch.tensor(pts, dtype=torch.float32, device=device)


def _pose_weights(boxes: Boxes, kpts):
    """Project visible keypoint centroid-to-joint rays onto the 12x6 color sampling grid."""
    k = torch.as_tensor(kpts, dtype=torch.float32)[..., :3]
    xyxy = torch.as_tensor(boxes.xyxy, device=k.device, dtype=torch.float32)
    wh, ok, zero = (xyxy[:, 2:] - xyxy[:, :2]).clamp(min=1.0)[:, None], torch.isfinite(k).all(-1), k.new_zeros(1)
    kxy = torch.where(ok[..., None], (k[..., :2] - xyxy[:, None, :2]) / wh, zero)
    kv = torch.where(ok, k[..., 2], zero)
    vis = kv > 0.35
    w = kv * vis
    c = (kxy * w[..., None]).sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp(min=1e-6)[..., None]
    ab, d = kxy - c, _mask_points(k.device)[None, None] - c[:, :, None]
    ab2 = (ab * ab).sum(-1, keepdim=True).clamp(min=1e-6)[:, :, None]
    r = d - ((d * ab[:, :, None]).sum(-1, keepdim=True) / ab2).clamp(0.0, 1.0) * ab[:, :, None]
    out = (w[:, :, None] * torch.exp(-0.5 * (r[..., 0] ** 2 / 0.0196 + r[..., 1] ** 2 / 0.0064))).max(1)[0]
    return torch.where(vis.sum(1, keepdim=True) >= 2, out, k.new_ones(1))


# A mapping of tracker types to corresponding tracker classes
TRACKER_MAP = {
    "ultralytics-tracker": UltralyticsTracker,
    "bytetrack": BYTETracker,
    "botsort": BOTSORT,
    "tracktrack": TRACKTRACK,
    "fasttrack": FASTTracker,
    "ocsort": OCSORT,
    "deepocsort": DeepOCSORT,
}


def on_predict_start(predictor: object, persist: bool = False) -> None:
    """Initialize trackers for object tracking during prediction.

    Args:
        predictor (ultralytics.engine.predictor.BasePredictor): The predictor object to initialize trackers for.
        persist (bool, optional): Whether to reuse existing trackers if they are already attached.

    Raises:
        ValueError: If the predictor's task does not support tracking.
        AssertionError: If the tracker config specifies an unsupported `tracker_type`.

    Examples:
        Initialize trackers for a predictor object
        >>> predictor = SomePredictorClass()
        >>> on_predict_start(predictor, persist=True)
    """
    predictor._feats = None
    predictor._prepared_tracker_motion = None
    if predictor.args.mode != "track":
        return
    if (task := predictor.args.task) in TASKS and task not in TRACK_TASKS:  # unknown third-party tasks are left alone
        raise ValueError(f"❌ Task '{task}' doesn't support 'mode=track', valid tasks are {', '.join(TRACK_TASKS)}")

    needed = predictor.dataset.bs if predictor.dataset.mode == "stream" else 1  # non-stream reuses one tracker
    if persist and len(getattr(predictor, "trackers", ())) >= needed:
        return

    tracker = check_yaml(predictor.args.tracker)
    cfg = IterableSimpleNamespace(**YAML.load(tracker))
    cfg.device = predictor.device  # run any ReID encoder on the predictor's device
    if cfg.tracker_type not in TRACKER_MAP:
        raise AssertionError(f"Only {sorted(TRACKER_MAP)} are supported for now, but got '{cfg.tracker_type}'")

    if hasattr(predictor, "_hook"):
        predictor._hook.remove()
        predictor._tracker_pool = None
    if hasattr(predictor, "_orig_postprocess"):  # restore any raw-preds wrapper left by a prior TRACKTRACK run
        predictor.postprocess = predictor._orig_postprocess
        del predictor._orig_postprocess
    spatial = cfg.tracker_type == "ultralytics-tracker"
    predictor._embed = None  # Detect feature maps for `BasePredictor.inference` to request from the model
    if (
        (spatial or cfg.tracker_type in {"botsort", "tracktrack", "deepocsort"})
        and getattr(cfg, "with_reid", False)
        and (spatial or getattr(cfg, "model", "auto") == "auto")
    ):
        from ultralytics.nn.modules.head import Detect

        head = getattr(predictor.model.model, "model", [None])[-1] if predictor.model.format == "pt" else None
        if isinstance(head, Detect) and (spatial or not (head.end2end or hasattr(head, "lrpc"))):
            predictor._embed = 1 if spatial else head.nl  # the finest Detect map, or every level
        elif spatial:  # exports bake `embed` in
            predictor._embed = predictor.model.metadata.get("args", {}).get("embed")
        if spatial and predictor.device.type == "mps" and not _MPS_GRID_SAMPLE:
            predictor._embed = None  # Older MPS runtimes lack device bilinear grid sampling.
        if not predictor._embed:
            if not spatial:
                cfg.model = "yolo26n-cls.pt"
        else:

            def hook(module, input, output):
                if predictor.args.mode == "track" and module.feats:
                    predictor._feats = module.feats[0] if spatial else module.feats
                    if job := getattr(predictor, "_camera_job", None):
                        # Model kernels can continue while the CPU prepares the motion prior.
                        predictor._camera_job = None
                        image, camera, future = job
                        # Prepare motion prior while the GPU is busy; on CPU-bound models let GMC finish asynchronously.
                        dt = motion_prior = None
                        if not torch.cuda.current_stream(predictor.device).query():
                            dt = _frame_dt(predictor.dataset, 0)
                            motion_prior = predictor.trackers[0]._prepare_motion(future.result(), dt)
                        predictor._prepared_tracker_motion = (image, future, camera, dt, motion_prior)

            predictor._hook = predictor.model.register_forward_hook(hook)
            if spatial and predictor.device.type == "cuda":
                predictor._tracker_pool = ThreadPoolExecutor(max_workers=1)

    trackers = getattr(predictor, "trackers", []) if persist else []  # persist keeps the state of existing slots
    tracker_cls = TRACKER_MAP[cfg.tracker_type]
    predictor.trackers = trackers + [tracker_cls(args=cfg) for _ in range(needed - len(trackers))]
    predictor.vid_path = [None] * predictor.dataset.bs  # used to reset the tracker when switching videos
    if hasattr(tracker_cls, "setup_predictor"):
        tracker_cls.setup_predictor(predictor)


def on_predict_batch_start(predictor: object, persist: bool = False) -> None:
    """Start the camera estimate for a single CUDA video frame, on a worker thread while the CPU limits latency."""
    pool = getattr(predictor, "_tracker_pool", None)
    predictor._camera_job = None
    if pool is None or predictor.args.mode != "track" or predictor.args.tile or predictor.args.compile:
        return
    paths, images, _ = predictor.batch
    if isinstance(images, list) and len(images) == 1 and (persist or predictor.vid_path[0] == paths[0]):
        camera = copy(predictor.trackers[0].camera)
        future = pool.submit(camera._apply_retained_sparseoptflow, images[0])
        predictor._camera_job = (images[0], camera, future)


def _frame_dt(dataset, i):
    """Return the time between processed frames for one source."""
    fps = getattr(dataset, "fps", 30)
    fps = fps[i] if isinstance(fps, (list, tuple)) else fps
    steps = getattr(dataset, "frame_steps", None)
    stride = steps[i] if steps is not None else getattr(dataset, "vid_stride", 1)
    return (1 if dataset.mode == "image" else stride) / (fps if fps and 0 < fps < 1000 else 30)


def on_predict_postprocess_end(predictor: object, persist: bool = False) -> None:
    """Postprocess detected boxes and update with object tracking.

    Args:
        predictor (object): The predictor object containing the predictions.
        persist (bool, optional): Whether to keep tracker state when the source video changes. If False, the tracker is
            reset whenever a new video path is encountered.

    Examples:
        Postprocess predictions and update with tracking
        >>> predictor = YourPredictorClass()
        >>> on_predict_postprocess_end(predictor, persist=True)
    """
    if predictor.args.mode != "track":
        return
    prepared_camera = getattr(predictor, "_prepared_tracker_motion", None)
    predictor._prepared_tracker_motion = None
    is_obb = predictor.args.task in {"obb", "ocr"}
    is_stream = predictor.dataset.mode == "stream"

    tracker_cls = type(predictor.trackers[0])
    dets_del_list = (
        tracker_cls.compute_frame_extras(predictor) if hasattr(tracker_cls, "compute_frame_extras") else None
    )

    for i, result in enumerate(predictor.results):
        tracker = predictor.trackers[i if is_stream else 0]
        vid_path = result.path
        if not persist and predictor.vid_path[i if is_stream else 0] != vid_path:
            tracker.reset()
            predictor.vid_path[i if is_stream else 0] = vid_path

        src = result.obb if is_obb else result.boxes
        mp = vars(result).pop("_mask_proto", None)
        is_ultralytics = isinstance(tracker, UltralyticsTracker)
        if is_ultralytics and not persist and predictor.dataset.mode == "image":
            # Independent images have no track history. Keep every requested detection, including weaker ones.
            keep = src.conf > predictor.args.conf
            if predictor.args.classes is not None:
                keep &= (src.cls[:, None] == src.cls.new_tensor(predictor.args.classes)).any(1)
            predictor.results[i] = result[keep]
            continue
        feats = getattr(result, "feats", None)
        kpts = (
            result.keypoints.data
            if is_ultralytics and tracker.args.with_reid and result.keypoints is not None
            else None
        )
        if kpts is not None and not (
            len(src) and len(kpts) == len(src) and kpts.ndim == 3 and min(kpts.shape[1:3]) >= 3
        ):
            kpts = None
        mw = None
        if is_ultralytics and tracker.args.with_reid:
            if mp is not None and len(mp[1]) == len(src) and (mp[0].device.type != "mps" or _MPS_GRID_SAMPLE):
                proto, coeffs, shape = mp
                samples = predictor._sample_grid(proto, src.to(proto.device), shape, _mask_points(proto.device))
                mw = torch.sigmoid(torch.einsum("cnk,nc->nk", samples, coeffs.float()))
            elif kpts is not None:
                mw = _pose_weights(src, kpts)
        ultralytics_boxes = is_ultralytics and not is_obb
        if (
            ultralytics_boxes
            and isinstance(feats, torch.Tensor)
            and feats.device.type in {"cuda", "mps"}
            and isinstance(src.data, torch.Tensor)
            and feats.device == src.data.device
            and src.data.dtype == feats.dtype == torch.float32
            and (mw is None or mw.device == feats.device)
            and (
                kpts is None
                or (isinstance(kpts, torch.Tensor) and kpts.device == feats.device and kpts.dtype == torch.float32)
            )
        ):
            # One device transfer for observations, appearance features, and optional mask/pose tensors.
            w, fw, mww = src.data.shape[1], feats.shape[1], mw.shape[1] if mw is not None else 0
            parts = [src.data, feats] + ([mw] if mw is not None else [])
            if kpts is not None:
                kshape = kpts.shape[1:]
                parts.append(kpts.reshape(len(src), -1))
            packed = torch.cat(parts, 1).cpu().numpy()
            observations, feats = Boxes(packed[:, :w], src.orig_shape), packed[:, w : w + fw]
            mw = packed[:, w + fw : w + fw + mww] if mww else None
            if kpts is not None:
                kpts = packed[:, w + fw + mww :].reshape(-1, *kshape)
        else:
            observations = src.cpu().numpy()
        kwargs = {"feats": feats}
        if dets_del_list is not None:
            kwargs["dets_del"] = dets_del_list[i]
        if is_ultralytics:
            kwargs["dt"] = _frame_dt(predictor.dataset, i)
            kwargs["classes"] = predictor.args.classes
            kwargs["conf_thresh"] = predictor.args.conf
            kwargs["mask_weights"] = mw
            kwargs["keypoints"] = kpts
            if (raw := vars(result).pop("_candidates", None)) is not None:
                kwargs["candidates"] = (*raw, predictor.args.iou, predictor.args.max_det)
            if prepared_camera is not None and prepared_camera[0] is result.orig_img:
                kwargs["camera_warp"] = prepared_camera[1].result()
                if kwargs["dt"] == prepared_camera[3]:
                    kwargs["motion_prior"] = prepared_camera[4]
        tracks = tracker.update(observations, result.orig_img, **kwargs)
        if "camera_warp" in kwargs:
            tracker.camera = prepared_camera[2]
        if len(tracks) == 0:
            if is_ultralytics or any(not t.is_activated for t in tracker.tracked_stracks):
                predictor.results[i] = result[:0]
            continue
        if ultralytics_boxes and all(key == "boxes" or getattr(result, key) is None for key in result._keys):
            tracked = result.new()
        else:
            tracked = result[tracks[:, -1].astype(int)]
        if ultralytics_boxes:
            boxes = clip_boxes(tracks[:, :-1], src.orig_shape)
            tracked.boxes = Boxes(torch.as_tensor(boxes, device=src.data.device), src.orig_shape)
        else:
            update_args = {"obb" if is_obb else "boxes": torch.as_tensor(tracks[:, :-1], device=src.data.device)}
            tracked.update(**update_args)
        predictor.results[i] = tracked


def register_tracker(model: object, persist: bool) -> None:
    """Register or refresh the tracking callbacks on the model for object tracking during prediction.

    Any earlier registration is replaced in place, so repeat calls neither stack callbacks nor keep a stale `persist`.

    Args:
        model (object): The model to register tracking callbacks on, exposing a `callbacks` event mapping.
        persist (bool): Whether to persist the trackers if they already exist.

    Examples:
        Register tracking callbacks to a YOLO model
        >>> from ultralytics import YOLO
        >>> model = YOLO("yolo26n.pt")
        >>> register_tracker(model, persist=True)
    """
    for event, fn in (
        ("on_predict_start", on_predict_start),
        ("on_predict_batch_start", on_predict_batch_start),
        ("on_predict_postprocess_end", on_predict_postprocess_end),
    ):
        callbacks = model.callbacks[event]
        i = next((i for i, cb in enumerate(callbacks) if getattr(cb, "func", None) is fn), None)
        if i is None:
            model.add_callback(event, partial(fn, persist=persist))
        else:
            callbacks[i] = partial(fn, persist=persist)
