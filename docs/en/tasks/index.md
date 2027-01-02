---
title: YOLO26 Computer Vision Tasks, Weights and Prediction Outputs
comments: true
description: Compare seven YOLO26 tasks, choose the right pretrained weights, and read boxes, masks, keypoints, class scores, or depth maps in Python.
keywords: Ultralytics YOLO26, detection, segmentation, semantic segmentation, depth estimation, classification, pose estimation, oriented object detection, computer vision, AI framework
---

# Ultralytics YOLO26 Computer Vision Tasks

A [computer vision](https://www.ultralytics.com/glossary/computer-vision-cv) task defines what a model predicts. YOLO26 supports seven tasks. Separate [YOLO26-OCR models](../guides/ocr.md) read text and parse full documents into tables, formulas, and Markdown. Choose the output your application needs before you start labeling images.

[![Seven YOLO26 outputs showing a leaf class, boxes around vehicles, individual car masks, a street class map, body keypoints, rotated ship boxes, and a depth map](https://cdn.ul.run/i/98464f843127c4a94cde36f375be35c2.avif)](https://cdn.ul.run/i/98464f843127c4a94cde36f375be35c2.avif)

## Choose a model

Open the illustration to zoom in or compare the [seven outputs in Academy](https://academy.ultralytics.com/courses/computer-vision-foundations/vision-tasks). Start with a nano checkpoint and [compare larger sizes](../models/yolo26.md#performance-metrics) on your own data.

| Task                    | Weights            | Field on `result` |
| ----------------------- | ------------------ | ----------------- |
| [Detect](detect.md)     | `yolo26n.pt`       | `boxes`           |
| [Segment](segment.md)   | `yolo26n-seg.pt`   | `masks`           |
| [Semantic](semantic.md) | `yolo26n-sem.pt`   | `semantic_mask`   |
| [Depth](depth.md)       | `yolo26n-depth.pt` | `depth`           |
| [Classify](classify.md) | `yolo26n-cls.pt`   | `probs`           |
| [Pose](pose.md)         | `yolo26n-pose.pt`  | `keypoints`       |
| [OBB](obb.md)           | `yolo26n-obb.pt`   | `obb`             |

Pose and [instance segmentation](https://www.ultralytics.com/glossary/instance-segmentation) also return `result.boxes`. Use the same index to pair a person's box with their [keypoints](https://www.ultralytics.com/glossary/keypoints) or an object's box with its mask.

<p align="center">
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/3Z0_Fxhm030"
    title="Ultralytics YOLO tasks tutorial" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> YOLO26 for detection, instance and semantic segmentation, depth estimation, classification, pose estimation, and oriented bounding boxes.
</p>

## Run all seven tasks

After [installing Ultralytics](../quickstart.md), try the same street scene with each model. The first run downloads seven checkpoints. To try a subset, keep only the corresponding suffixes or filenames.

=== "Python"

    ```python
    from ultralytics import YOLO

    image = "https://ultralytics.com/images/bus.jpg"
    for suffix in ("", "-seg", "-sem", "-depth", "-cls", "-pose", "-obb"):
        model = YOLO(f"yolo26n{suffix}.pt")
        result = model(image, verbose=False)[0]
        result.save(filename=f"{model.task}.jpg")
    ```

=== "CLI"

    Run this loop in Bash.

    ```bash
    for model in yolo26n.pt yolo26n-seg.pt yolo26n-sem.pt yolo26n-depth.pt yolo26n-cls.pt yolo26n-pose.pt yolo26n-obb.pt; do
      yolo predict model="$model" source=https://ultralytics.com/images/bus.jpg
    done
    ```

Python saves one image per task in the current directory. The CLI prints the output directory for each run. To process the predictions directly, see the [Results API](../modes/predict.md#results-by-task).

## Read the results

On the sample photo, the nano models illustrate how a change of task changes the answer. Predictions can vary by checkpoint and settings.

### Detection

[Detection](https://www.ultralytics.com/glossary/object-detection) finds four people and one bus. Each row of `result.boxes.xyxy` gives the top-left and bottom-right corners of a [bounding box](https://www.ultralytics.com/glossary/bounding-box) in pixels.

### Instance segmentation

[Instance segmentation](https://www.ultralytics.com/glossary/instance-segmentation) returns five masks, one per detection. Use these to measure each vehicle's outline.

### Semantic segmentation

[Semantic segmentation](https://www.ultralytics.com/glossary/semantic-segmentation) returns a single 1080 × 810 (height × width) class map. Use it to measure how much of the scene is road, for example in an [autonomous driving](https://www.ultralytics.com/glossary/autonomous-vehicles) dataset.

### Depth estimation

[Depth estimation](https://www.ultralytics.com/glossary/depth-estimation) returns a 1080 × 810 (height × width) map of estimated distances in meters. Read `result.depth.data[y, x]` for a pixel. The saved image uses color to visualize the distances.

### Classification

[Classification](https://www.ultralytics.com/glossary/image-classification) ranks `minibus` first for the whole photo. To classify each vehicle separately, crop its detection box before running the classifier.

### Pose estimation

[Pose estimation](https://www.ultralytics.com/glossary/pose-estimation) finds four people with 17 [keypoints](pose.md#keypoint-index-map) each. Use the wrist and elbow positions to measure arm movement across frames.

### OBB

[Oriented detection](obb.md) finds no objects in this street photo with the aerial checkpoint. Try the [boats example](obb.md#predict) to see how rotated boxes fit ships moored at different angles.

## Choose a label format

Match your [dataset](../datasets/index.md) to the output you need. For example, [tracking](../modes/track.md) can help you count each passing vehicle once. To check whether a parked car crosses a bay marking, use its outline. A rectangular box may include part of the next space.

| Training labels                                   | Example decision                                                                                                                                                                                                                                                                                                                                               |
| ------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [Detection boxes](../datasets/detect/index.md)    | Locate a person in a [camera feed](https://www.ultralytics.com/blog/shattering-the-surveillance-status-quo-with-vision-ai) or a vehicle in a [road scene](https://www.ultralytics.com/solutions/computer-vision-in-automotive).                                                                                                                                |
| [Instance polygons](../datasets/segment/index.md) | Separate touching [fruit](https://www.ultralytics.com/blog/from-farm-to-table-how-ai-drives-innovation-in-agriculture) or [manufactured parts](https://www.ultralytics.com/blog/improving-manufacturing-with-computer-vision) to measure each item.                                                                                                            |
| [Semantic masks](../datasets/semantic/index.md)   | Label all pixels of the same tissue type in a [medical image](https://www.ultralytics.com/blog/ai-and-radiology-a-new-era-of-precision-and-efficiency).                                                                                                                                                                                                        |
| [Paired depth maps](../datasets/depth/index.md)   | Estimate the distance to the nearest visible surface at a pixel.                                                                                                                                                                                                                                                                                               |
| [Class folders](../datasets/classify/index.md)    | Identify the species in a cropped [animal image](https://www.ultralytics.com/blog/monitoring-animal-behavior-using-ultralytics-yolov8). To give an image [several labels](../datasets/classify/index.md#multi-label-datasets), use label files instead of folders.                                                                                             |
| [Ordered keypoints](../datasets/pose/index.md)    | Measure [exercise form](https://www.ultralytics.com/blog/ai-in-our-day-to-day-health-and-fitness) or [sports technique](https://www.ultralytics.com/blog/exploring-the-applications-of-computer-vision-in-sports). Use hand landmarks for [gestures](https://www.ultralytics.com/blog/vision-ai-enables-touch-free-gesture-recognition-technology).            |
| [Rotated box corners](../datasets/obb/index.md)   | Fit angled ships in [satellite images](https://www.ultralytics.com/blog/using-computer-vision-to-analyze-satellite-imagery), text in [scanned documents](https://www.ultralytics.com/blog/using-ultralytics-yolo11-for-smart-document-analysis) or packages on a [conveyor](https://www.ultralytics.com/blog/yolo11-enhancing-efficiency-conveyor-automation). |

## [Stereo 3D Detection](s3d.md)

Stereo 3D detection estimates full 3D bounding boxes — including depth, dimensions, and orientation — from calibrated stereo image pairs. By leveraging the disparity between left and right camera views, YOLO26 recovers the spatial geometry of objects in the scene without requiring LiDAR. This task is essential for autonomous driving and robotics applications where precise 3D spatial understanding is needed. Models are available in n/s/m/l/x sizes and are evaluated using the KITTI R40 protocol.

[Stereo 3D Detection Examples](s3d.md){ .md-button }

## What's Next

[Train](../modes/train.md) with a checkpoint that matches your labels. The [YOLO27 task matrix](../models/yolo27.md#supported-tasks-and-modes) describes planned support for unreleased models.

## FAQ

### Is tracking a YOLO task?

[Tracking](../modes/track.md) is a mode. It associates predictions across frames so you can follow the same object through a video. Use a detection, instance segmentation, pose, or OBB model.

### Can I switch from boxes to masks by changing a prediction argument?

Load a segmentation checkpoint such as `yolo26n-seg.pt`. A detection checkpoint has no mask head. To train on custom objects, prepare [polygon labels](../datasets/segment/index.md) for each instance.

### Why is a result field empty?

Check the task in the [weights table](#choose-a-model). A classifier returns class probabilities for the whole image, so `result.boxes` is `None`. A segmentation model can also return `result.masks=None` when it finds no objects.

### Do all YOLO26 tasks use the same license?

Yes. The [same licensing options](../index.md#yolo-licenses-how-is-ultralytics-yolo-licensed) apply to all seven tasks. Code and trained models are AGPL-3.0 by default. Keeping a project that uses the model closed source requires an [Ultralytics Enterprise License](https://www.ultralytics.com/license), unless a separate agreement with Ultralytics or an authorized licensee grants you those rights. Check your use case with the [license checker](https://www.ultralytics.com/license#license-qualification-survey).
