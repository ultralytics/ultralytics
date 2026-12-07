# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

import math
from functools import partial

import torch

from ultralytics.cfg import TASKS
from ultralytics.utils import YAML, IterableSimpleNamespace
from ultralytics.utils.checks import check_yaml

from .bot_sort import BOTSORT
from .byte_tracker import BYTETracker
from .deep_oc_sort import DeepOCSORT
from .fast_tracker import FASTTracker
from .oc_sort import OCSORT
from .track_tracker import TRACKTRACK
from .ut1 import UltralyticsTracker1

# A mapping of tracker types to corresponding tracker classes
TRACKER_MAP = {
    "ut1": UltralyticsTracker1,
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
    if hasattr(predictor, "_orig_postprocess"):  # restore any raw-preds wrapper left by a prior TRACKTRACK run
        predictor.postprocess = predictor._orig_postprocess
        del predictor._orig_postprocess
    if (
        cfg.tracker_type in {"ut1", "botsort", "tracktrack", "deepocsort"}
        and cfg.with_reid
        and (cfg.tracker_type == "ut1" or getattr(cfg, "model", "auto") == "auto")
    ):
        from ultralytics.nn.modules.head import Detect

        head = (
            getattr(predictor.model.model, "model", [None])[-1]
            if isinstance(predictor.model.model, torch.nn.Module)
            else None
        )
        spatial = cfg.tracker_type == "ut1"
        if not isinstance(head, Detect) or (not spatial and (head.end2end or hasattr(head, "lrpc"))):
            if spatial:
                raise ValueError("UT1 native ReID requires a PyTorch YOLO detection head with pyramid features.")
            cfg.model = "yolo26n-cls.pt"
        else:
            level = int(head.stride.argmin()) if spatial else None

            def pre_hook(module, input):
                if predictor.args.mode == "track":
                    if level is None:
                        predictor._feats = input[0][: module.nl]  # forward mutates the head inputs
                    elif predictor._feats is None:  # augmented inference starts with the unmodified input
                        predictor._feats = input[0][level]

            predictor._hook = head.register_forward_pre_hook(pre_hook)

    trackers = getattr(predictor, "trackers", []) if persist else []  # persist keeps the state of existing slots
    predictor.trackers = trackers + [TRACKER_MAP[cfg.tracker_type](args=cfg) for _ in range(needed - len(trackers))]
    predictor.vid_path = [None] * predictor.dataset.bs  # used to reset the tracker when switching videos

    tracker_cls = TRACKER_MAP[cfg.tracker_type]
    if hasattr(tracker_cls, "setup_predictor"):
        tracker_cls.setup_predictor(predictor)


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

        det = (src := result.obb if is_obb else result.boxes).cpu().numpy()
        kwargs = {"feats": getattr(result, "feats", None)}
        if dets_del_list is not None:
            kwargs["dets_del"] = dets_del_list[i]
        if isinstance(tracker, UltralyticsTracker1):
            fps = getattr(predictor.dataset, "fps", 30)
            fps = fps[i] if isinstance(fps, (list, tuple)) else fps
            kwargs["dt"] = getattr(predictor.dataset, "vid_stride", 1) / (
                fps if fps and math.isfinite(fps) and fps > 0 else 30
            )
        tracks = tracker.update(det, result.orig_img, **kwargs)
        if len(tracks) == 0:
            if isinstance(tracker, UltralyticsTracker1) or any(
                not t.is_activated for t in tracker.tracked_stracks
            ):  # hide new tracks until confirmed
                predictor.results[i] = result[:0]
            continue
        idx = tracks[:, -1].astype(int)
        predictor.results[i] = result[idx]

        update_args = {"obb" if is_obb else "boxes": torch.as_tensor(tracks[:, :-1], device=src.data.device)}
        predictor.results[i].update(**update_args)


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
        ("on_predict_postprocess_end", on_predict_postprocess_end),
    ):
        callbacks = model.callbacks[event]
        i = next((i for i, cb in enumerate(callbacks) if getattr(cb, "func", None) is fn), None)
        if i is None:
            model.add_callback(event, partial(fn, persist=persist))
        else:
            callbacks[i] = partial(fn, persist=persist)
