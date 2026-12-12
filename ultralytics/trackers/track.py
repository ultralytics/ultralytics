# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from concurrent.futures import ThreadPoolExecutor
from copy import copy
from functools import partial

import torch

from ultralytics.cfg import TASKS
from ultralytics.engine.results import Boxes
from ultralytics.utils import MACOS_VERSION, YAML, IterableSimpleNamespace
from ultralytics.utils.checks import check_version, check_yaml
from ultralytics.utils.ops import clip_boxes
from ultralytics.utils.torch_utils import TORCH_2_1

from .bot_sort import BOTSORT
from .byte_tracker import BYTETracker
from .deep_oc_sort import DeepOCSORT
from .fast_tracker import FASTTracker
from .oc_sort import OCSORT
from .track_tracker import TRACKTRACK
from .ultralytics_tracker import UltralyticsTracker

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
    trackable = ("detect", "segment", "pose", "obb")  # tasks whose results carry boxes, in canonical order
    if (task := predictor.args.task) in TASKS and task not in trackable:  # unknown third-party tasks are left alone
        raise ValueError(f"❌ Task '{task}' doesn't support 'mode=track', valid tasks are {', '.join(trackable)}")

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
        and cfg.with_reid
        and (spatial or getattr(cfg, "model", "auto") == "auto")
    ):
        from ultralytics.nn.modules.head import Detect

        head = getattr(predictor.model.model, "model", [None])[-1] if predictor.model.format == "pt" else None
        if isinstance(head, Detect) and (spatial or not (head.end2end or hasattr(head, "lrpc"))):
            predictor._embed = 1 if spatial else head.nl  # the finest Detect map, or every level
        elif spatial:  # exports bake `embed` in
            predictor._embed = predictor.model.metadata.get("args", {}).get("embed")
        if spatial and predictor.device.type == "mps" and not (TORCH_2_1 and check_version(MACOS_VERSION, "13.2")):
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
                        # Overlap the next estimate with preprocessing only while the GPU waits for the CPU.
                        predictor._cpu_bound = torch.cuda.current_stream(predictor.device).query()
                        warp = future.result() if future else camera._apply_retained_sparseoptflow(image)
                        dt = _frame_dt(predictor, 0)
                        motion_prior = predictor.trackers[0]._prepare_motion(warp, dt)
                        predictor._prepared_tracker_motion = (image, warp, camera, dt, motion_prior)

            predictor._hook = predictor.model.register_forward_hook(hook)
            if spatial and predictor.device.type == "cuda":
                predictor._tracker_pool = ThreadPoolExecutor(max_workers=1)
                predictor._cpu_bound = True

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
        future = pool.submit(camera._apply_retained_sparseoptflow, images[0]) if predictor._cpu_bound else None
        predictor._camera_job = (images[0], camera, future)


def _frame_dt(predictor, i):
    """Return the time between processed frames for one source."""
    dataset = predictor.dataset
    frame_rate = getattr(predictor.trackers[0].args, "frame_rate", 30)  # custom YAMLs may not set it
    if dataset.mode == "image":  # images have no timing and `vid_stride` does not skip them
        return 1 / frame_rate
    fps = getattr(dataset, "fps", None)
    fps = fps[i] if isinstance(fps, (list, tuple)) else fps
    steps = getattr(dataset, "frame_steps", None)
    stride = steps[i] if steps is not None else getattr(dataset, "vid_stride", 1)
    return stride / (fps if fps and 0 < fps < 1000 else frame_rate)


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
    is_obb = predictor.args.task == "obb"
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
        feats = getattr(result, "feats", None)
        is_ultralytics = isinstance(tracker, UltralyticsTracker)
        ultralytics_boxes = is_ultralytics and not is_obb
        if (
            ultralytics_boxes
            and isinstance(feats, torch.Tensor)
            and feats.is_cuda
            and isinstance(src.data, torch.Tensor)
            and feats.device == src.data.device
            and src.data.dtype == feats.dtype == torch.float32
        ):
            # One device transfer for the observations and their appearance features.
            width = src.data.shape[1]
            packed = torch.cat((src.data, feats), 1).cpu().numpy()
            observations = Boxes(packed[:, :width], src.orig_shape)
            feats = packed[:, width:]
        else:
            observations = src.cpu().numpy()
        kwargs = {"feats": feats}
        if dets_del_list is not None:
            kwargs["dets_del"] = dets_del_list[i]
        if is_ultralytics:
            kwargs["dt"] = _frame_dt(predictor, i)
            kwargs["classes"] = predictor.args.classes
            if prepared_camera is not None and prepared_camera[0] is result.orig_img:
                kwargs["camera_warp"] = prepared_camera[1]
                if kwargs["dt"] == prepared_camera[3]:
                    kwargs["motion_prior"] = prepared_camera[4]
        tracks = tracker.update(observations, result.orig_img, **kwargs)
        if "camera_warp" in kwargs:
            tracker.camera = prepared_camera[2]
        if len(tracks) == 0:
            if is_ultralytics:
                # Preserve detections when independent images cannot accumulate confirmation history.
                still = not persist and predictor.dataset.mode == "image"
                keep = src.conf > predictor.args.conf
                if predictor.args.classes is not None:
                    keep &= (src.cls[:, None] == src.cls.new_tensor(predictor.args.classes)).any(1)
                predictor.results[i] = result[keep] if still else result[:0]
            elif any(not t.is_activated for t in tracker.tracked_stracks):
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
