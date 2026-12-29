---
title: YOLO Multi-Object Tracking in Video
comments: true
description: Track objects with YOLO26 and the default Ultralytics Tracker, with native ReID, Python and CLI examples, and six alternative trackers.
keywords: multi-object tracking, Ultralytics Tracker, Ultralytics YOLO, video analytics, real-time tracking, object detection, TrackTrack, BoT-SORT, ByteTrack, ReID
---

# Multi-Object Tracking with Ultralytics YOLO

[Tracking](https://academy.ultralytics.com/courses/yolo-in-production/tracking-with-bytetrack-and-botsort) associates objects across video frames. Use `result.boxes.id` to follow a track, `result.boxes.cls` for its class, and `result.boxes.xyxy` for its position. If you only need independent detections, use [Predict](predict.md).

## Quick Start

Run the default [Ultralytics Tracker](https://arxiv.org/abs/2612.14102) on a short clip or [track instance masks in Colab](https://colab.research.google.com/github/ultralytics/ultralytics/blob/main/examples/object_tracking.ipynb). Both examples save a video with boxes and track IDs. Open the output directory printed at the end of the run to see how each ID follows an object.

=== "Python"

    ```python
    from ultralytics import YOLO

    # Load YOLO26 Nano
    model = YOLO("yolo26n.pt")

    # Save a video with track IDs
    video = "https://ultralytics.com/assets/solutions_ci_demo.mp4"
    model.track(video, save=True)
    ```

=== "CLI"

    ```bash
    yolo track model=yolo26n.pt source=https://ultralytics.com/assets/solutions_ci_demo.mp4
    ```

Use a detection, instance segmentation, pose, or OBB checkpoint from the [YOLO26 collection](https://platform.ultralytics.com/ultralytics/yolo26), or use `best.pt` from a [cloud training run](../platform/train/cloud-training.md) or local run. The [YOLO27 task matrix](../models/yolo27.md#supported-tasks-and-modes) lists planned checkpoints.

For long videos or live cameras, [iterate over results](#switching-trackers) with `stream=True` to avoid holding every frame in memory. For oriented boxes, read `result.obb.id`. To compare [association algorithms](#supported-trackers), keep the same video and weights and [switch trackers](#switching-trackers) with `tracker=bytetrack.yaml`.

<img width="1024" src="https://cdn.ul.run/i/f30f62b4f5592a70ec688ae46cce61b1.avif" alt="YOLO multi-object tracking with trajectory paths">

!!! tip "Trackers: OC-SORT, Deep OC-SORT, FastTracker, TrackTrack"

    Starting with `ultralytics` 8.4.63, [OC-SORT](#oc-sort), [Deep OC-SORT](#deep-oc-sort), [FastTracker](#fasttracker), and [TrackTrack](#tracktrack) are available alongside BoT-SORT and ByteTrack.

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/qQkzKISt5GE"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> How to Run Multi-Object Tracking with Ultralytics YOLO26 | BoT-SORT & ByteTrack | VisionAI 🚀
</p>

## Real-world Applications

|                                                                Transportation                                                                 |                                                                    Retail                                                                    |                                                                Aquaculture                                                                 |
| :-------------------------------------------------------------------------------------------------------------------------------------------: | :------------------------------------------------------------------------------------------------------------------------------------------: | :----------------------------------------------------------------------------------------------------------------------------------------: |
| <video src="https://cdn.ul.run/v/23923522c5d2fe7beae4e98fac7c776e.mp4" autoplay loop muted playsinline aria-label="Vehicle Tracking"></video> | <video src="https://cdn.ul.run/v/e2cf6c60f0339f5d0811ebbdd54f7e7d.mp4" autoplay loop muted playsinline aria-label="People Tracking"></video> | <video src="https://cdn.ul.run/v/521b31f0fc1442078a66ff9068cacea3.mp4" autoplay loop muted playsinline aria-label="Fish Tracking"></video> |
|                                                               Vehicle Tracking                                                                |                                                               People Tracking                                                                |                                                               Fish Tracking                                                                |

## Supported Trackers

Ultralytics YOLO supports the following trackers. Enable one by passing its YAML config file to the `tracker` argument.

| Tracker                                         | Config file                | Motion model               | Appearance / ReID      | Camera motion compensation  | Occlusion handling                              |
| ----------------------------------------------- | -------------------------- | -------------------------- | ---------------------- | --------------------------- | ----------------------------------------------- |
| **[Ultralytics Tracker](#ultralytics-tracker)** | `ultralytics-tracker.yaml` | Damped-velocity Kalman     | Native P3 + HSV color  | Sparse optical flow         | Motion and appearance uncertainty               |
| **[BoT-SORT](#bot-sort)**                       | `botsort.yaml`             | Linear Kalman              | Optional (`with_reid`) | Configurable (`gmc_method`) | Track buffer + ReID rebinding                   |
| **[ByteTrack](#bytetrack)**                     | `bytetrack.yaml`           | Linear Kalman              | None                   | No                          | Two-stage low-conf rescue                       |
| **[OC-SORT](#oc-sort)**                         | `ocsort.yaml`              | Observation-centric Kalman | None                   | No                          | ORU, OCM, OCR re-update from last observation   |
| **[Deep OC-SORT](#deep-oc-sort)**               | `deepocsort.yaml`          | Observation-centric Kalman | Optional (`with_reid`) | Configurable (`gmc_method`) | OC-SORT + optional adaptive appearance EMA      |
| **[FastTracker](#fasttracker)**                 | `fasttrack.yaml`           | Linear Kalman + rollback   | None                   | No                          | Kalman rollback + bbox enlargement on occlusion |
| **[TrackTrack](#tracktrack)**                   | `tracktrack.yaml`          | Linear Kalman (NSA)        | Optional (`with_reid`) | Configurable (`gmc_method`) | Iterative multi-cue association + TAI           |

### Which Tracker Should I Use?

Ultralytics Tracker (`ultralytics-tracker.yaml`) is the default. To choose another tracker for a specific workload:

1. **Need the fastest, simplest baseline?** → **ByteTrack** (no ReID, no camera-motion compensation, minimum overhead).
2. **Handheld, drone, or moving-camera footage?** → **BoT-SORT** (adds camera-motion compensation and optional ReID).
3. **Non-linear motion (sports, dancing, abrupt turns) and no ReID?** → **OC-SORT** (observation-centric corrections without appearance cost).
4. **Crowded moving-camera scenes where ID swaps are the main problem?** → **Deep OC-SORT** or **TrackTrack** (both support optional appearance matching; TrackTrack also adds multi-cue association and duplicate-ID suppression).
5. **Frequent partial overlap in real-time, no ReID budget?** → **FastTracker** (occlusion-aware ByteTrack variant with Kalman rollback).

## Switching Trackers

Pass a configuration filename to `tracker=`. Both examples switch to ByteTrack. The Python loop prints the IDs of active tracks. When a frame has no assigned IDs, `boxes.is_track` is false and `boxes.id` is `None`.

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n.pt")
        video = "https://ultralytics.com/assets/solutions_ci_demo.mp4"

        # Stream one frame at a time and print only assigned IDs
        for result in model.track(video, tracker="bytetrack.yaml", stream=True):
            if result.boxes.is_track:
                print(result.boxes.id.int().tolist())
        ```

    === "CLI"

        ```bash
        yolo track model=yolo26n.pt source=https://ultralytics.com/assets/solutions_ci_demo.mp4 tracker=bytetrack.yaml
        ```

## Configuration

### Tracking Arguments

Tracking configuration shares [inference arguments](predict.md#inference-arguments) with Predict mode, such as `conf`, `iou`, and `show`.

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n.pt")
        model.track("video.mp4", conf=0.1, iou=0.5, show=True)
        ```

    === "CLI"

        ```bash
        yolo track model=yolo26n.pt source=video.mp4 conf=0.1 iou=0.5 show
        ```

### Custom Tracker Configuration

To use a modified tracker configuration, copy a tracker config file (for example, as `custom_tracker.yaml`) from [ultralytics/cfg/trackers](https://github.com/ultralytics/ultralytics/tree/main/ultralytics/cfg/trackers) and modify any settings except `tracker_type`.

For Ultralytics Tracker, lower `new_track_thresh` from `0.55` to `0.30` if objects are consistently detected at low confidence but never get an ID. This lowers the score needed to start and confirm a track. Keep `conf` and `track_low_thresh` below the scores you want to track. Lower thresholds can increase false positives and ID switches.

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n.pt")
        model.track("video.mp4", tracker="custom_tracker.yaml", save=True)
        ```

    === "CLI"

        ```bash
        yolo track model=yolo26n.pt source=video.mp4 tracker=custom_tracker.yaml
        ```

### Shared Tracker Arguments

The following parameters are common to most tracker YAML files; not every parameter appears in every config:

!!! warning "Tracker Threshold Information"

    For trackers that use `track_high_thresh`, detections at or above it enter the first association stage. Trackers with two-stage matching can use lower-confidence detections to recover existing tracks. Ultralytics Tracker calibrates detection scores and applies its own confirmation rules.

| Parameter           | Valid Values or Ranges                                                                           | Description                                                                                                                                                                                                                                                 |
| ------------------- | ------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `tracker_type`      | `ultralytics-tracker`, `botsort`, `bytetrack`, `ocsort`, `deepocsort`, `fasttrack`, `tracktrack` | Specifies the tracker type.                                                                                                                                                                                                                                 |
| `track_high_thresh` | `0.0-1.0`                                                                                        | Threshold for the first association. Affects how confidently a detection is matched to an existing track.                                                                                                                                                   |
| `track_low_thresh`  | `0.0-1.0`                                                                                        | Lower bound for low-confidence recovery detections. OC-SORT and Deep OC-SORT use these only when `use_byte: True`; TrackTrack includes them in its penalized association pool.                                                                              |
| `new_track_thresh`  | `0.0-1.0`                                                                                        | Threshold to initialize a new track if the detection does not match any existing tracks.                                                                                                                                                                    |
| `track_buffer`      | `>=0`                                                                                            | Frames lost tracks are kept alive before removal. Higher value means more tolerance for occlusion.                                                                                                                                                          |
| `match_thresh`      | `0.0-1.0`                                                                                        | Threshold for matching tracks. Higher values make matching more lenient.                                                                                                                                                                                    |
| `fuse_score`        | `True`, `False`                                                                                  | Whether to fuse confidence scores with IoU distances before matching.                                                                                                                                                                                       |
| `gmc_method`        | `sparseOptFlow`, `orb`, `sift`, `ecc`, `none`                                                    | Global motion compensation method. Helps account for camera movement.                                                                                                                                                                                       |
| `proximity_thresh`  | `0.0-1.0`                                                                                        | Minimum IoU required for a valid ReID match. Ensures spatial closeness before using appearance cues.                                                                                                                                                        |
| `appearance_thresh` | `0.0-1.0`                                                                                        | Minimum normalized appearance similarity required for ReID.                                                                                                                                                                                                 |
| `with_reid`         | `True`, `False`                                                                                  | Enable appearance-based matching. Supported by Ultralytics Tracker, BoT-SORT, Deep OC-SORT, and TrackTrack.                                                                                                                                                 |
| `model`             | `auto` or compatible ReID model path                                                             | ReID model. `auto` uses native YOLO backbone features when available; otherwise falls back to `yolo26n-cls.pt`. A custom encoder can be a `.pt` checkpoint or an exported model such as `.torchscript`, `.onnx`, `.engine`, or an OpenVINO model directory. |

#### Tracker-specific Arguments

Each algorithm exposes additional knobs on top of the shared parameters. See the per-tracker sections below for descriptions and tuning advice, or refer directly to the config files:

- [`ultralytics-tracker.yaml`](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/trackers/ultralytics-tracker.yaml)
- [`botsort.yaml`](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/trackers/botsort.yaml)
- [`bytetrack.yaml`](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/trackers/bytetrack.yaml)
- [`ocsort.yaml`](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/trackers/ocsort.yaml)
- [`deepocsort.yaml`](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/trackers/deepocsort.yaml)
- [`fasttrack.yaml`](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/trackers/fasttrack.yaml)
- [`tracktrack.yaml`](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/trackers/tracktrack.yaml)

### Enabling Re-Identification (ReID)

[ReID](https://www.ultralytics.com/glossary/object-re-identification-re-id) is enabled by default for Ultralytics Tracker using native YOLO features, image HSV color appearance, and pose keypoint cues. For BoT-SORT, Deep OC-SORT, and TrackTrack, enable it with `with_reid: True` in the tracker config file.

**ReID model options for BoT-SORT, Deep OC-SORT, and TrackTrack:**

- **`model: auto`** — Uses native YOLO detector features, adding minimal overhead. Ideal when you need some ReID without a large performance hit. Falls back to `yolo26n-cls.pt` if the detector does not expose compatible features.
- **Custom ReID model** — Point `model:` at a `.pt` checkpoint or a compatible exported embedding model, such as `.torchscript`, `.onnx`, `.engine`, or an OpenVINO model directory. Exported models are loaded through `AutoBackend` and must output an embedding tensor directly.

Ready-to-use ONNX encoders are published for every model size. Set `model:` to one of these names and the file is downloaded automatically the first time the tracker runs (the same way YOLO weights are fetched) — no manual export or download step required:

```yaml
# In your tracker config (e.g. tracktrack.yaml)
with_reid: True
model: yolo26n-reid.onnx # downloaded on first use; swap n→s/m/l/x for a larger encoder
```

| Model                                                                                                 | size<br><sup>(pixels)</sup> | params<br><sup>(M)</sup> | FLOPs<br><sup>(B)</sup> |
| ----------------------------------------------------------------------------------------------------- | --------------------------- | ------------------------ | ----------------------- |
| [YOLO26n-reid.onnx](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-reid.onnx) | 448                         | 2.8                      | 2.0                     |
| [YOLO26s-reid.onnx](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s-reid.onnx) | 448                         | 7.5                      | 6.6                     |
| [YOLO26m-reid.onnx](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26m-reid.onnx) | 448                         | 12.4                     | 20.1                    |
| [YOLO26l-reid.onnx](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26l-reid.onnx) | 448                         | 15.3                     | 25.2                    |
| [YOLO26x-reid.onnx](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26x-reid.onnx) | 448                         | 32.7                     | 55.9                    |

!!! note "ReID is tracking-only"

    Only ONNX ReID encoders for the tracker appearance branch are currently available. ReID `train`, `val`, and `predict` modes, as well as dedicated ReID export recipes, are still under development.

For better performance with a separate classification model, export it to a faster backend like TensorRT:

!!! example "Exporting a ReID model to TensorRT"

    ```python
    from torch import nn

    from ultralytics import YOLO

    # Load the classification model
    model = YOLO("yolo26n-cls.pt")

    # Add average pooling layer
    head = model.model.model[-1]
    pool = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(start_dim=1))
    pool.f, pool.i = head.f, head.i
    model.model.model[-1] = pool

    # Export to TensorRT
    model.export(format="engine", quantize=16, dynamic=True, batch=32)
    ```

Once exported, point to the TensorRT model path in your tracker config.

## Tracker Details

The sections below describe each tracker's design, specific parameters, and tuning tips.

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/ZsxHIN2PoiY"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> Which Object Tracker Performs Better? | Speed, FPS & ID Stability | Ultralytics YOLO26 📊
</p>

### BoT-SORT

[BoT-SORT](https://github.com/NirAharon/BoT-SORT) (Aharon et al., 2022) extends ByteTrack with camera-motion compensation and optional ReID:

- **Camera Motion Compensation (CMC):** an affine warp estimated each frame (sparse optical flow by default; ORB / ECC also available) is applied to Kalman states before IoU matching.
- **Optional ReID:** appearance embeddings can be fused into the cost matrix. Disabled by default; enable with `with_reid: True`.

**Best for:** general-purpose tracking, especially moving cameras. Add ReID only when look-alike crowds cause ID swaps.

**BoT-SORT-specific arguments:**

| Parameter           | Valid Values or Ranges                        | Description                                                                                                    |
| ------------------- | --------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| `gmc_method`        | `sparseOptFlow`, `orb`, `sift`, `ecc`, `none` | Camera-motion-compensation backend. `sparseOptFlow` is the default. `none` disables CMC.                       |
| `with_reid`         | `True`, `False`                               | Enable appearance-based matching. Off by default.                                                              |
| `model`             | `auto` or compatible ReID model path          | `auto` uses native YOLO features when available; custom models can be `.pt` checkpoints or compatible exports. |
| `proximity_thresh`  | `0.0-1.0`                                     | Minimum IoU before appearance features are considered.                                                         |
| `appearance_thresh` | `0.0-1.0`                                     | Minimum normalized appearance similarity required for a ReID match. Raise to make matching stricter.           |

**Tuning tips:**

- **Static camera:** set `gmc_method: none` to save a few ms/frame.
- **Heavy camera motion:** keep `sparseOptFlow`; `ecc` is more accurate but slower.
- **Look-alike crowds:** turn on `with_reid: True` and raise `appearance_thresh` (e.g. `0.85+`).

### ByteTrack

[ByteTrack](https://github.com/FoundationVision/ByteTrack) (Zhang et al., ECCV 2022) is the lightweight baseline. It uses linear Kalman + IoU with a two-stage association:

- **Stage 1:** match high-score detections against active tracks.
- **Stage 2:** retry unmatched tracks against low-score detections to recover through brief partial occlusion.

There is no appearance model and no camera-motion compensation.

**Best for:** static or near-static cameras where detector cost dominates and you want minimum tracker overhead.

**ByteTrack-specific arguments:** None beyond the [shared tracker arguments](#shared-tracker-arguments).

**Tuning tips:**

- **Noisy detector:** lower `track_low_thresh` so the second stage has more candidates.
- **High-recall detector:** raise `track_high_thresh` to reduce fragmented IDs.
- **Frequent ID flicker:** raise `track_buffer` so briefly-missed tracks survive.

### OC-SORT

[OC-SORT](https://arxiv.org/abs/2203.14360) (Cao et al., CVPR 2023) is an observation-centric extension of SORT. It keeps SORT's lightweight design (no appearance features) and adds three corrections:

- **Observation-Centric Re-update (ORU):** replays a virtual trajectory between the last observation and the current detection, re-running the Kalman update to repair drifted velocity.
- **Observation-Centric Momentum (OCM):** penalizes detections moving in the wrong direction via a velocity-consistency term.
- **Observation-Centric Recovery (OCR):** re-checks unmatched detections against recently lost tracks using their last observation rather than the predicted state.

**Best for:** non-linear motion without the cost of a ReID model.

**OC-SORT-specific arguments:**

| Parameter  | Valid Values or Ranges | Description                                                                                    |
| ---------- | ---------------------- | ---------------------------------------------------------------------------------------------- |
| `delta_t`  | `>=1`                  | Temporal window (frames) for velocity-direction computation in OCM. Larger values smooth more. |
| `inertia`  | `0.0-1.0`              | Weight of the velocity-consistency cost. Higher values penalize sudden direction changes.      |
| `use_byte` | `True`, `False`        | Enable a ByteTrack-style second association pass over low-confidence detections.               |

**Tuning tips:**

- **Non-linear motion:** raise `inertia` (e.g. `0.3-0.4`).
- **Sparse detections:** enable `use_byte: True`.
- **Long occlusions:** raise `track_buffer` so OCR has more lost tracks to rebind.

With OBB models, OCR uses the Kalman-predicted oriented box because an oriented last-observation history is not retained.

### Deep OC-SORT

[Deep OC-SORT](https://arxiv.org/abs/2302.11813) augments OC-SORT with appearance information and camera-motion compensation:

- **Appearance matching:** cosine embedding distance is gated by overlap and fused with motion cost.
- **Dynamic appearance EMA:** track embeddings update with an [exponential moving average (EMA)](https://www.ultralytics.com/glossary/exponential-moving-average-ema) whose smoothing factor adapts to detection confidence.
- **Camera Motion Compensation:** Kalman states are warped frame-to-frame via sparse optical flow, ORB, or ECC.

**Best for:** crowded or moving-camera scenes where ID swaps between visually different but spatially close objects are common.

**Deep OC-SORT-specific arguments:**

| Parameter           | Valid Values or Ranges                        | Description                                                                                                    |
| ------------------- | --------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| `with_reid`         | `True`, `False`                               | Enable appearance-based matching. Off by default.                                                              |
| `model`             | `auto` or compatible ReID model path          | `auto` uses native YOLO features when available; custom models can be `.pt` checkpoints or compatible exports. |
| `proximity_thresh`  | `0.0-1.0`                                     | Minimum IoU before appearance features are considered.                                                         |
| `appearance_thresh` | `0.0-1.0`                                     | Minimum normalized appearance similarity required for a ReID match.                                            |
| `alpha_fixed_emb`   | `0.0-1.0`                                     | Base EMA factor for track-embedding updates. Higher values preserve the older embedding longer.                |
| `gmc_method`        | `sparseOptFlow`, `orb`, `sift`, `ecc`, `none` | Global motion compensation method.                                                                             |
| `delta_t`           | `>=1`                                         | Temporal window (frames) for velocity-direction computation in OCM (inherited from OC-SORT).                   |
| `inertia`           | `0.0-1.0`                                     | Weight of the velocity-consistency cost (inherited from OC-SORT).                                              |
| `use_byte`          | `True`, `False`                               | Enable a ByteTrack-style second association over low-confidence detections (inherited from OC-SORT).           |

**Tuning tips:**

- **Identity swaps in crowds:** raise `appearance_thresh` (e.g. `0.92-0.95`) and raise `alpha_fixed_emb` so embeddings adapt more slowly.
- **Moving camera:** set `gmc_method: sparseOptFlow` (Deep OC-SORT defaults to `none`).
- **Lower latency:** keep `with_reid: False` (default) for motion + CMC only; enable ReID only when ID swaps dominate errors.

### FastTracker

[FastTracker](https://arxiv.org/abs/2508.14370) is an occlusion-aware ByteTrack variant with no appearance model:

- **Occlusion detection:** flags tracks occluded when coverage by other active tracks exceeds `occ_cover_thresh`.
- **Kalman rollback on occlusion:** rolls the Kalman state back to a pre-occlusion frame using ring-buffered history.
- **Motion dampening and search expansion:** velocity is dampened and the predicted bbox is enlarged while occluded.
- **Init-IoU suppression:** prevents new tracks from spawning on top of active tracks.

**Best for:** real-time detection-only pipelines with frequent target-on-target overlap (crowds, queues, sports).

**FastTracker-specific arguments:**

| Parameter                   | Valid Values or Ranges | Description                                                                                               |
| --------------------------- | ---------------------- | --------------------------------------------------------------------------------------------------------- |
| `reset_velocity_offset_occ` | `>=0`                  | History frames back to restore Kalman velocity on occlusion onset.                                        |
| `reset_pos_offset_occ`      | `>=0`                  | History frames back to restore Kalman position on occlusion onset.                                        |
| `enlarge_bbox_occ`          | `>=1.0`                | Height scaling applied to the predicted bbox while occluded (width scales via XYAH aspect ratio).         |
| `dampen_motion_occ`         | `0.0-1.0`              | Velocity multiplier while occluded. Lower values make the track "slow down" through occlusion.            |
| `active_occ_to_lost_thresh` | `>=1`                  | Max consecutive occluded frames before an active track is moved to lost.                                  |
| `occ_cover_thresh`          | `0.0-1.0`              | Fraction of a track's area covered by another active track to declare occlusion.                          |
| `occ_reappear_window`       | `>=0`                  | Frames a recently-occluded lost track stays preferentially re-findable.                                   |
| `init_iou_suppress`         | `0.0-1.0`              | Suppress new-track initialization if its IoU with any active track exceeds this. Set to `1.0` to disable. |

**Tuning tips:**

- **Frequent partial occlusions:** lower `occ_cover_thresh` (e.g. `0.5-0.6`).
- **Duplicate IDs around overlap:** lower `init_iou_suppress` (e.g. `0.5`).
- **Long occlusions:** raise `occ_reappear_window` and `track_buffer` together.
- **Fast-moving targets:** raise `dampen_motion_occ` (closer to `1.0`); raise `enlarge_bbox_occ` only when a wider search region improves recovery.

### Ultralytics Tracker

On compatible PyTorch YOLO models, and on models [exported with `embed=1`](export.md#feature-map-outputs), [Ultralytics Tracker](https://arxiv.org/abs/2612.14102) combines quadrant features from the detector's finest feature map with lightweight 3-strip HSV color histograms sampled from the image for axis-aligned boxes (segmentation models weight the sampled pixels by each instance's mask prototypes except with tiled inference; pose models with three or more confidence-scored keypoints weight sampled pixels along centroid-to-keypoint rays and add a short-horizon keypoint similarity cue for ambiguous same-class matches; OBB models use ProbIoU geometry and native detector features). Scene-whitened color matching activates once a frame contains at least two trusted detections. It updates appearance statistics online and grows motion and appearance uncertainty during a gap. Detection scores and established tracks continuously influence the confidence required to confirm tracks in the current scene.

Ultralytics Tracker matches observations to existing tracks before starting new ones. A strong detection can get an ID on its first frame. Weaker detections need consistent evidence over time. Lost identities expire after ten seconds by default. Independent still images return detections without IDs. For a live track, `tracker.estimate(track_id, time)` also exposes box and appearance estimates during a gap, including marginal variances. It can interpolate the most recently closed gap after observations resume.

Video and stream inputs use the reported frame rate and source frame spacing, including frames skipped by the live stream buffer. Inputs without usable timing metadata use 30 FPS. Image folders process every image regardless of `vid_stride`. Backends without native features still use image color appearance when an image is provided. Set `with_reid: False` to use motion-only tracking.

Set `new_track_thresh` to adjust the confidence needed to start a track and `max_age` to change how long to retain a lost ID in seconds. A box must score above `conf` and at least `track_low_thresh` to start a track or appear in the output. For detection models, lower-scoring boxes can still help estimate scene clutter and update existing tracks. Observations below `track_low_thresh` update motion only.

A track prefers detections of its own class but can continue with another class, so an object whose detected class flickers, for example between car and truck, usually keeps its ID. Each ID reports one class at a time: the class of its most confident detection so far, or the newly detected class once the object has been detected as another class for two seconds without its own class in between. The reported class can therefore differ from the class detected in the current frame. If an object disappears while another class strongly overlaps it, such as a bicycle behind its rider, the second object can take over the ID and is reported with the first object's class for up to about two seconds. Tools that count each ID once then do not count the second object separately. With class-aware NMS, one object can keep a box and an ID for each class; set `agnostic_nms=True` to keep only the most confident box.

When two objects overlap, non-maximum suppression (NMS) can remove one of their boxes. For axis-aligned detection with class-aware NMS, the tracker can recover a recently seen ID from a suppressed box that matches the predicted track better than its neighbor. This requires access to boxes before NMS and is disabled for tiled inference. Recovered boxes cannot start new tracks.

For a model dedicated to a NumPy or PIL frame loop, set the rate of the frames you pass to `model.track()` with an [`on_predict_start` callback](../usage/callbacks.md). For example, if you pass every fifth frame from a 30 FPS camera, register `model.add_callback("on_predict_start", lambda p: setattr(p.dataset, "fps", 6))` once before the loop.

!!! quote "Citation"

    === "BibTeX"

        ```bibtex
        @misc{jocher2026ultralyticstracker,
          title = {Ultralytics Tracker: Online Multi-Object Tracking with Detector-Native Appearance and Motion Uncertainty},
          author = {Glenn Jocher and Jing Qiu and Fatih Cagatay Akyon and Muhammet Esat Kalfaoglu and Mengyu Liu and Bowei Hou and Onuralp Sezer},
          year = {2026},
          eprint = {2612.14102},
          archivePrefix = {arXiv},
          primaryClass = {cs.CV},
          doi = {10.48550/arXiv.2612.14102},
          url = {https://arxiv.org/abs/2612.14102},
        }
        ```

### TrackTrack

[TrackTrack](https://openaccess.thecvf.com/content/CVPR2025/papers/Shim_Focusing_on_Tracks_for_Online_Multi-Object_Tracking_CVPR_2025_paper.pdf) (Shim et al., CVPR 2025) reasons from each track's perspective with multi-cue iterative association:

- **Track-Perspective-Based Association (TPA):** combines HMIoU, optional cosine ReID distance, confidence-projection distance, and corner-angle distance. Assignment is solved iteratively with a relaxing threshold.
- **Track-Aware Initialization (TAI):** suppresses duplicate spawns before a new ID is created.

**Best for:** crowded scenes with frequent occlusion where duplicate IDs are a problem.

**TrackTrack-specific arguments:**

| Parameter        | Valid Values or Ranges                        | Description                                                                                                    |
| ---------------- | --------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| `iou_weight`     | `0.0-1.0`                                     | Weight of HMIoU distance when ReID is enabled; otherwise HMIoU is used directly.                               |
| `reid_weight`    | `0.0-1.0`                                     | Weight of cosine ReID distance when ReID is enabled; otherwise it is ignored.                                  |
| `conf_weight`    | `0.0-1.0`                                     | Weight of confidence-projection distance.                                                                      |
| `angle_weight`   | `0.0-1.0`                                     | Weight of corner-angle distance.                                                                               |
| `penalty_p`      | `0.0-1.0`                                     | Cost penalty for low-confidence detections.                                                                    |
| `penalty_q`      | `0.0-1.0`                                     | Cost penalty for detections recovered by secondary NMS.                                                        |
| `reduce_step`    | `0.0-1.0`                                     | Match-threshold tightening step per iteration.                                                                 |
| `tai_thr`        | `0.0-1.0`                                     | IoU threshold for Track-Aware Initialization NMS.                                                              |
| `min_track_len`  | `>=0`                                         | Minimum history length before a new track is confirmed.                                                        |
| `lost_match_thr` | `0.0-1.0`                                     | Looser cost gate for relaxed lost-rebind pass; `0` disables it.                                                |
| `with_reid`      | `True`, `False`                               | Enable cosine-ReID appearance matching (uses native YOLO features). Off by default.                            |
| `model`          | `auto` or compatible ReID model path          | `auto` uses native YOLO features when available; custom models can be `.pt` checkpoints or compatible exports. |
| `gmc_method`     | `sparseOptFlow`, `orb`, `sift`, `ecc`, `none` | Global motion compensation method.                                                                             |

**Tuning tips:**

- **Crowded pedestrians:** lower `tai_thr` (e.g. `0.45`) to suppress more duplicate spawns; raise `track_buffer` for longer occlusions.
- **Fast camera motion:** keep `gmc_method: sparseOptFlow` enabled.
- **Small/fast objects:** raise `angle_weight` slightly and lower `min_track_len`.
- **Enable ReID only when needed:** it adds inference cost; for short occlusions, the default multi-cue cost is usually sufficient.

With Segment and Pose models, TrackTrack skips loose-NMS detection recovery so masks and keypoints remain aligned with their detections.

## Python Examples

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/hPXsZ_fVz6M"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> How to Build Interactive Object Tracking with Ultralytics YOLO26: Build it in Minutes | Python!
</p>

### Persisting Tracks Loop

When reading individual frames with [OpenCV](https://www.ultralytics.com/glossary/opencv), pass `persist=True` so the tracker carries IDs from one frame to the next. Use a separate model instance for each independent stream. When you pass the whole video to `model.track()`, it handles this for you.

!!! example "Track consecutive frames with BoT-SORT"

    ```python
    import cv2

    from ultralytics import YOLO

    model = YOLO("yolo26n.pt")
    cap = cv2.VideoCapture("video.mp4")

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break

        # Reuse tracks from the previous frame
        result = model.track(frame, persist=True, tracker="botsort.yaml")[0]
        cv2.imshow("Tracking", result.plot())
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    ```

### Plotting Tracks Over Time

Store the last 30 observed box centers for each track ID. As each object moves, draw a line through its recent positions. Press **Q** to close the window.

!!! example "Draw a trail for each object"

    ```python
    from collections import defaultdict, deque

    import cv2
    import numpy as np

    from ultralytics import YOLO

    model = YOLO("yolo26n.pt")
    trails = defaultdict(lambda: deque(maxlen=30))  # Keep the last 30 centers per ID

    for result in model.track("video.mp4", stream=True):
        frame = result.plot()
        boxes = result.boxes
        if boxes.is_track:
            for track_id, center in zip(boxes.id.int().tolist(), boxes.xywh[:, :2].int().tolist()):
                trail = trails[track_id]
                trail.append(center)
                cv2.polylines(frame, [np.array(trail, dtype=np.int32)], False, (255, 255, 255), 2)

        cv2.imshow("Object trails", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cv2.destroyAllWindows()
    ```

### Multithreaded Tracking

Load a model inside each worker so the two videos have independent trackers. This example saves each annotated video and counts distinct track IDs per source. An object that leaves and returns can receive a new ID, so this count can exceed the number of unique objects.

!!! example "Track two videos in parallel"

    ```python
    from concurrent.futures import ThreadPoolExecutor

    from ultralytics import YOLO


    def track_video(source, weights):
        model = YOLO(weights)  # Each video gets its own tracker
        seen = set()
        for result in model.track(source, stream=True, save=True):
            if result.boxes.is_track:
                seen.update(result.boxes.id.int().tolist())
        return source, len(seen)


    sources = ["entrance.mp4", "exit.mp4"]
    models = ["yolo26n.pt", "yolo26n-seg.pt"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for source, count in pool.map(track_video, sources, models):
            print(f"{source} assigned {count} track IDs")
    ```

## Contribute New Trackers

If you have implemented or adapted a [multi-object tracking](https://www.ultralytics.com/glossary/multi-object-tracking-mot) algorithm for Ultralytics YOLO, consider [contributing](../help/contributing.md) it to [ultralytics/trackers](https://github.com/ultralytics/ultralytics/tree/main/ultralytics/trackers) with a matching config in [ultralytics/cfg/trackers](https://github.com/ultralytics/ultralytics/tree/main/ultralytics/cfg/trackers). Contributions expand the tracking options available to the whole community.

## FAQ

### What is Multi-Object Tracking and how does Ultralytics YOLO support it?

Multi-object tracking links detections across frames so you can follow each object by its ID. [Ultralytics Tracker](#ultralytics-tracker) runs by default. Choose a [different tracker](#supported-trackers) by passing its YAML file to `model.track()`.

### Can I store the tracker inside a YOLO model file?

No. Standard Ultralytics `.pt` files store the YOLO model weights, while the tracker is created at inference time by [`model.track()`](../reference/engine/model.md#ultralytics.engine.model.Model.track). Track IDs depend on tracker state across consecutive frames, so a single standalone image can return detections such as boxes, classes, and confidences, but it cannot produce meaningful persistent tracking IDs by itself.

For deployment, package the detector and tracker together in your application and call `model.track()` frame by frame with `persist=True` when frames come from the same video stream. Use separate model or tracker instances for unrelated streams so state does not carry over between videos.

### How do I configure a custom tracker for Ultralytics YOLO?

Copy the [tracker YAML](#custom-tracker-configuration), leave `tracker_type` unchanged, and pass the new file to `model.track("video.mp4", tracker="custom_tracker.yaml")`.

### How can I run object tracking on multiple video streams simultaneously?

Give each stream its own model and tracker so IDs stay independent. The [multithreaded example](#multithreaded-tracking) processes two videos at once and reports a separate count for each.

### What are the real-world applications of multi-object tracking with Ultralytics YOLO?

Multi-object tracking with Ultralytics YOLO has numerous applications, including:

- **Transportation:** Vehicle tracking for traffic management and [autonomous driving](https://www.ultralytics.com/blog/ai-in-self-driving-cars).
- **Retail:** People tracking for in-store analytics and security.
- **Aquaculture:** Fish tracking for monitoring aquatic environments.
- **Sports Analytics:** Tracking players and equipment for performance analysis.
- **Security Systems:** [Monitoring suspicious activities](https://www.ultralytics.com/blog/security-alarm-system-projects-with-ultralytics-yolov8) and creating [security alarms](../guides/security-alarm-system.md).

These applications benefit from Ultralytics YOLO's ability to process high-frame-rate videos in real time with high [accuracy](https://www.ultralytics.com/glossary/accuracy).

### How can I visualize object tracks over multiple video frames with Ultralytics YOLO?

Group box centers by `result.boxes.id` and draw each path with `cv2.polylines()`. The [object trails example](#plotting-tracks-over-time) uses a fixed-length queue so older points drop off as each object moves.

### What license do I need to use Ultralytics YOLO tracking in a commercial product?

If you build a closed-source product that uses Ultralytics YOLO to track objects across video frames, such as vehicles for traffic management or people for [in-store analytics](#real-world-applications), you need an Ultralytics Enterprise License. This applies unless you hold rights to use Ultralytics YOLO under a separate agreement with Ultralytics or one of its authorized licensees. The AGPL-3.0 route means open-sourcing your entire project under AGPL-3.0. The [license checker for tracking applications](https://www.ultralytics.com/license#license-qualification-survey) recommends a license for your use case in a few questions.
