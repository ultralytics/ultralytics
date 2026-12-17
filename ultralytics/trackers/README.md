<a href="https://www.ultralytics.com" target="_blank"><img src="https://raw.githubusercontent.com/ultralytics/assets/main/logo/Ultralytics_Logotype_Original.svg" width="320" alt="Ultralytics logo"></a>

# Multi-Object Tracking with Ultralytics YOLO

<img width="1024" src="https://user-images.githubusercontent.com/26833433/243418637-1d6250fd-1515-4c10-a844-a32818ae6d46.png" alt="Ultralytics YOLO trackers visualization">

[Object tracking](https://www.ultralytics.com/glossary/object-tracking), a key aspect of [video analytics](https://en.wikipedia.org/wiki/Video_content_analysis), involves identifying the location and class of objects within video frames and assigning a unique ID to each detected object as it moves. This capability enables a wide range of applications, from surveillance and security systems to [real-time](https://www.ultralytics.com/glossary/real-time-inference) sports analysis and autonomous vehicle navigation. Learn more about tracking on our [tracking documentation page](https://docs.ultralytics.com/modes/track).

## 🎯 Why Choose Ultralytics YOLO for Object Tracking?

Ultralytics YOLO trackers provide output consistent with standard [object detection](https://docs.ultralytics.com/tasks/detect) but add persistent object IDs. This simplifies the process of tracking objects in video streams and performing subsequent analyses. Here’s why Ultralytics YOLO is an excellent choice for your object tracking needs:

- **Efficiency:** Process video streams in real-time without sacrificing accuracy.
- **Flexibility:** Supports multiple robust tracking algorithms and configurations.
- **Ease of Use:** Offers straightforward [Python API](https://docs.ultralytics.com/usage/python) and [CLI](https://docs.ultralytics.com/usage/cli) options for rapid integration and deployment.
- **Customizability:** Easily integrates with [custom-trained YOLO models](https://docs.ultralytics.com/modes/train), enabling deployment in specialized, domain-specific applications.

**Watch:** Object Detection and Tracking with Ultralytics YOLO26.

[![Watch the video](https://img.youtube.com/vi/hHyHmOtmEgs/maxresdefault.jpg)](https://www.youtube.com/watch?v=hHyHmOtmEgs)

## ✨ Features at a Glance

Ultralytics YOLO extends its powerful object detection features to deliver robust and versatile object tracking:

- **Real-Time Tracking:** Seamlessly track objects in high-frame-rate videos.
- **Multiple Tracker Support:** Choose from a selection of established tracking algorithms.
- **Customizable Tracker Configurations:** Adapt the tracking algorithm to specific requirements by adjusting various parameters.

## 🛠️ Available Trackers

Ultralytics YOLO supports the following tracking algorithms. Enable them by passing the relevant YAML configuration file, such as `tracker=bytetrack.yaml`:

- **BoT-SORT:** Use [`botsort.yaml`](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/trackers/botsort.yaml) to enable this tracker. Based on the [BoT-SORT paper](https://arxiv.org/abs/2206.14651) and its official [code implementation](https://github.com/NirAharon/BoT-SORT).
- **ByteTrack:** Use [`bytetrack.yaml`](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/trackers/bytetrack.yaml) to enable this tracker. Based on the [ByteTrack paper](https://arxiv.org/abs/2110.06864) and its official [code implementation](https://github.com/FoundationVision/ByteTrack).
- **OC-SORT:** Use [`ocsort.yaml`](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/trackers/ocsort.yaml) to enable this tracker. Based on the [OC-SORT paper](https://arxiv.org/abs/2203.14360) (observation-centric SORT with ORU/OCM/OCR).
- **Deep OC-SORT:** Use [`deepocsort.yaml`](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/trackers/deepocsort.yaml) to enable this tracker. Based on the [Deep OC-SORT paper](https://arxiv.org/abs/2302.11813), adding optional adaptive ReID appearance fusion (`with_reid`) and camera motion compensation (`gmc_method`) on top of OC-SORT; both are off by default.
- **FastTracker:** Use [`fasttrack.yaml`](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/trackers/fasttrack.yaml) to enable this tracker. Based on the [FastTracker paper](https://arxiv.org/abs/2508.14370): occlusion-aware ByteTrack variant with Kalman rollback and init-IoU suppression.
- **TrackTrack:** Use [`tracktrack.yaml`](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/trackers/tracktrack.yaml) to enable this tracker. Based on the [TrackTrack paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Shim_Focusing_on_Tracks_for_Online_Multi-Object_Tracking_CVPR_2025_paper.pdf) (CVPR 2025) — multi-cue iterative association with Track-Aware Initialization.
- **[Ultralytics Tracker](https://arxiv.org/abs/2612.14102):** [`ultralytics-tracker.yaml`](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/trackers/ultralytics-tracker.yaml) is the default tracker. It models motion and four-point YOLO appearance covariance online.

## ⚙️ Usage

Run [Ultralytics YOLO26n](https://docs.ultralytics.com/models/yolo26) on a short clip. Both examples save the video with a box and track ID for each tracked object.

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

Use a [Detect](https://docs.ultralytics.com/tasks/detect), [Segment](https://docs.ultralytics.com/tasks/segment), [Pose](https://docs.ultralytics.com/tasks/pose), or [OBB](https://docs.ultralytics.com/tasks/obb) model, or replace `yolo26n.pt` with your own `best.pt`. To [switch trackers](https://docs.ultralytics.com/modes/track#switching-trackers), pass `tracker="bytetrack.yaml"` to `model.track()` or add `tracker=bytetrack.yaml` to the CLI command.

## 🔧 Configuration

### Tracking Arguments

Tracking shares [Predict arguments](https://docs.ultralytics.com/modes/predict) such as `conf`, `iou`, and `show`. The default tracking confidence threshold is 0.1 so low-confidence detections can help maintain tracks.

```bash
yolo track model=yolo26n.pt source=video.mp4 conf=0.1 iou=0.5 show
```

### Tracker Selection

Copy a [tracker configuration](https://github.com/ultralytics/ultralytics/tree/main/ultralytics/cfg/trackers) to `custom_tracker.yaml`, keep `tracker_type` unchanged, and adjust the other settings.

```bash
yolo track model=yolo26n.pt source=video.mp4 tracker=custom_tracker.yaml
```

## 🐍 Python Examples

For long files and live streams, consume results one frame at a time. Frames without assigned IDs have `boxes.id = None`.

```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
for result in model.track("video.mp4", stream=True):
    if result.boxes.is_track:
        print(result.boxes.id.int().tolist())
```

- [Persist tracks between individual OpenCV frames](https://docs.ultralytics.com/modes/track#persisting-tracks-loop)
- [Draw a trail for each object](https://docs.ultralytics.com/modes/track#plotting-tracks-over-time)
- [Track multiple videos in parallel](https://docs.ultralytics.com/modes/track#multithreaded-tracking)

## 🤝 Contribute New Trackers

Are you experienced in multi-object tracking and have implemented or adapted an algorithm with Ultralytics YOLO? We encourage you to contribute to our Trackers section in [ultralytics/cfg/trackers](https://github.com/ultralytics/ultralytics/tree/main/ultralytics/cfg/trackers)! Your contributions can help expand the tracking solutions available within the Ultralytics [ecosystem](https://docs.ultralytics.com).

To contribute, please review our [Contributing Guide](https://docs.ultralytics.com/help/contributing) for instructions on submitting a [Pull Request (PR)](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/proposing-changes-to-your-work-with-pull-requests/about-pull-requests) 🛠️. We look forward to your contributions!

Let's work together to enhance the tracking capabilities of Ultralytics YOLO and provide more powerful tools for the [computer vision](https://www.ultralytics.com/glossary/computer-vision-cv) and [deep learning](https://www.ultralytics.com/glossary/deep-learning-dl) community 🙏!
