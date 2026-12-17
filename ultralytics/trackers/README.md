<a href="https://www.ultralytics.com" target="_blank"><img src="https://raw.githubusercontent.com/ultralytics/assets/main/logo/Ultralytics_Logotype_Original.svg" width="320" alt="Ultralytics logo"></a>

# Multi-Object Tracking with Ultralytics YOLO

[Tracking](https://docs.ultralytics.com/modes/track) associates objects across video frames. Use `result.boxes.id` to follow a track, `result.boxes.cls` for its class, and `result.boxes.xyxy` for its position. For independent detections, use [Predict](https://docs.ultralytics.com/modes/predict).

## Quick Start

Run the default [Ultralytics Tracker](https://arxiv.org/abs/2612.14102) on a short clip or [track instance masks in Colab](https://colab.research.google.com/github/ultralytics/ultralytics/blob/main/examples/object_tracking.ipynb). Both examples below save a video with boxes and track IDs in the output directory printed at the end of the run.

```python
from ultralytics import YOLO

# Load YOLO26 Nano
model = YOLO("yolo26n.pt")

# Save a video with track IDs
video = "https://ultralytics.com/assets/solutions_ci_demo.mp4"
model.track(video, save=True)
```

```bash
yolo track model=yolo26n.pt source=https://ultralytics.com/assets/solutions_ci_demo.mp4
```

Use a [YOLO26](https://platform.ultralytics.com/ultralytics/yolo26) detection, instance segmentation, pose, or OBB checkpoint, or your own `best.pt`. For oriented boxes, read `result.obb.id`.

<img width="1024" src="https://user-images.githubusercontent.com/26833433/243418637-1d6250fd-1515-4c10-a844-a32818ae6d46.png" alt="Ultralytics YOLO trackers visualization">

[Watch the YOLO26 tracking tutorial](https://www.youtube.com/watch?v=qQkzKISt5GE) or see tracking in action with [vehicles](https://cdn.ul.run/v/23923522c5d2fe7beae4e98fac7c776e.mp4), [people](https://cdn.ul.run/v/e2cf6c60f0339f5d0811ebbdd54f7e7d.mp4), and [fish](https://cdn.ul.run/v/521b31f0fc1442078a66ff9068cacea3.mp4).

[![Watch the video](https://img.youtube.com/vi/hHyHmOtmEgs/maxresdefault.jpg)](https://www.youtube.com/watch?v=hHyHmOtmEgs)

## Supported Trackers

| Tracker                                                                                 | Config file                                                            | Motion model               | Appearance / ReID      | Camera motion compensation  | Occlusion handling                              |
| --------------------------------------------------------------------------------------- | ---------------------------------------------------------------------- | -------------------------- | ---------------------- | --------------------------- | ----------------------------------------------- |
| **[Ultralytics Tracker](https://docs.ultralytics.com/modes/track#ultralytics-tracker)** | [`ultralytics-tracker.yaml`](../cfg/trackers/ultralytics-tracker.yaml) | Damped-velocity Kalman     | Native four-point P3   | Sparse optical flow         | Motion and appearance uncertainty               |
| **[BoT-SORT](https://docs.ultralytics.com/modes/track#bot-sort)**                       | [`botsort.yaml`](../cfg/trackers/botsort.yaml)                         | Linear Kalman              | Optional (`with_reid`) | Configurable (`gmc_method`) | Track buffer + ReID rebinding                   |
| **[ByteTrack](https://docs.ultralytics.com/modes/track#bytetrack)**                     | [`bytetrack.yaml`](../cfg/trackers/bytetrack.yaml)                     | Linear Kalman              | None                   | No                          | Two-stage low-conf rescue                       |
| **[OC-SORT](https://docs.ultralytics.com/modes/track#oc-sort)**                         | [`ocsort.yaml`](../cfg/trackers/ocsort.yaml)                           | Observation-centric Kalman | None                   | No                          | ORU, OCM, OCR re-update from last observation   |
| **[Deep OC-SORT](https://docs.ultralytics.com/modes/track#deep-oc-sort)**               | [`deepocsort.yaml`](../cfg/trackers/deepocsort.yaml)                   | Observation-centric Kalman | Optional (`with_reid`) | Configurable (`gmc_method`) | OC-SORT + optional adaptive appearance EMA      |
| **[FastTracker](https://docs.ultralytics.com/modes/track#fasttracker)**                 | [`fasttrack.yaml`](../cfg/trackers/fasttrack.yaml)                     | Linear Kalman + rollback   | None                   | No                          | Kalman rollback + bbox enlargement on occlusion |
| **[TrackTrack](https://docs.ultralytics.com/modes/track#tracktrack)**                   | [`tracktrack.yaml`](../cfg/trackers/tracktrack.yaml)                   | Linear Kalman (NSA)        | Optional (`with_reid`) | Configurable (`gmc_method`) | Iterative multi-cue association + TAI           |

[Compare tracker speed and ID stability](https://www.youtube.com/watch?v=ZsxHIN2PoiY) and see [which tracker to use](https://docs.ultralytics.com/modes/track#which-tracker-should-i-use) for moving cameras, crowded scenes, or frequent occlusions.

## Switching Trackers

Pass the YAML filename to `tracker`. These examples switch to ByteTrack. For long videos or live cameras, use `stream=True` to process one frame at a time. When a frame has no assigned IDs, `boxes.is_track` is false and `boxes.id` is `None`.

```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
video = "https://ultralytics.com/assets/solutions_ci_demo.mp4"

# Stream one frame at a time and print only assigned IDs
for result in model.track(video, tracker="bytetrack.yaml", stream=True):
    if result.boxes.is_track:
        print(result.boxes.id.int().tolist())
```

```bash
yolo track model=yolo26n.pt source=https://ultralytics.com/assets/solutions_ci_demo.mp4 tracker=bytetrack.yaml
```

## Configuration

Tracking shares [inference arguments](https://docs.ultralytics.com/modes/predict#inference-arguments) with Predict mode, including `conf`, `iou`, and `show`. The default tracking confidence threshold is 0.1.

```bash
yolo track model=yolo26n.pt source=video.mp4 conf=0.1 iou=0.5 show
```

Copy a [tracker configuration](../cfg/trackers) to `custom_tracker.yaml`, keep `tracker_type` unchanged, and adjust the other settings.

```bash
yolo track model=yolo26n.pt source=video.mp4 tracker=custom_tracker.yaml
```

With [Ultralytics Tracker](https://docs.ultralytics.com/modes/track#ultralytics-tracker), try lowering `new_track_thresh` from `0.55` to `0.30` if low-confidence detections consistently fail to get an ID. Keep `conf` and `track_low_thresh` below the scores you want to track. Lower thresholds can increase false positives and ID switches. Use `max_age` to set how long to retain a lost ID in seconds.

## Python Examples

When passing consecutive OpenCV frames to `model.track()`, use `persist=True` to carry IDs between frames. Give each independent stream its own model instance.

- [Persist tracks between individual OpenCV frames](https://docs.ultralytics.com/modes/track#persisting-tracks-loop)
- [Draw a trail for each object](https://docs.ultralytics.com/modes/track#plotting-tracks-over-time)
- [Track multiple videos in parallel](https://docs.ultralytics.com/modes/track#multithreaded-tracking)
- [Build an interactive tracking UI](https://www.youtube.com/watch?v=hPXsZ_fVz6M)

## Contribute New Trackers

[Contribute](https://docs.ultralytics.com/help/contributing) the tracker implementation to `ultralytics/trackers` and its matching YAML file to [ultralytics/cfg/trackers](../cfg/trackers).
