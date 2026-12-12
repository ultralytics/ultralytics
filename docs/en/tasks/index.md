---
title: YOLO26 Tasks, Model Weights and Prediction Outputs
comments: true
description: Compare seven YOLO26 tasks, choose the right pretrained weights, and read boxes, masks, keypoints, class scores, or depth maps in Python.
keywords: Ultralytics YOLO26, detection, segmentation, semantic segmentation, depth estimation, classification, pose estimation, oriented object detection, computer vision, AI framework
---

# YOLO26 Tasks

A **task** defines what a model predicts. YOLO26 supports seven tasks. Choose the output your application needs before you start labeling images.

![Seven YOLO26 outputs showing a leaf class, boxes around vehicles, individual car masks, a street class map, body keypoints, rotated ship boxes, and a depth map](https://cdn.ul.run/i/47c0f7d8d7c867c6e6ff55384de2f8f6.avif)

## Choose a model

Compare the [seven outputs in Academy](https://academy.ultralytics.com/courses/computer-vision-foundations/vision-tasks). Start with a nano checkpoint and [compare larger sizes](../models/yolo26.md#performance-metrics) on your own data.

| Task                                 | Weights            | Python result          |
| ------------------------------------ | ------------------ | ---------------------- |
| [Detection](detect.md)               | `yolo26n.pt`       | `result.boxes`         |
| [Instance segmentation](segment.md)  | `yolo26n-seg.pt`   | `result.masks`         |
| [Semantic segmentation](semantic.md) | `yolo26n-sem.pt`   | `result.semantic_mask` |
| [Depth estimation](depth.md)         | `yolo26n-depth.pt` | `result.depth`         |
| [Classification](classify.md)        | `yolo26n-cls.pt`   | `result.probs`         |
| [Pose estimation](pose.md)           | `yolo26n-pose.pt`  | `result.keypoints`     |
| [Oriented boxes (OBB)](obb.md)       | `yolo26n-obb.pt`   | `result.obb`           |

Pose and instance segmentation also return `result.boxes`. Use the same index to pair a person's box with their keypoints or an object's box with its mask.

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

=== "CLI (Bash)"

    ```bash
    for model in yolo26n.pt yolo26n-seg.pt yolo26n-sem.pt yolo26n-depth.pt yolo26n-cls.pt yolo26n-pose.pt yolo26n-obb.pt; do
      yolo predict model="$model" source=https://ultralytics.com/images/bus.jpg
    done
    ```

Python saves one image per task in the current directory. The CLI prints the output directory for each run. To process the predictions directly, see the [Results API](../modes/predict.md#results-by-task).

## Read the results

On the sample photo, the nano models illustrate how a change of task changes the answer. Predictions can vary by checkpoint and settings.

- **Detection** finds four people and one bus. Each row of `result.boxes.xyxy` gives the top-left and bottom-right corners in pixels.
- **Instance segmentation** returns five masks, one per detection. Use these to measure each vehicle's outline.
- **Semantic segmentation** returns a single 1080 × 810 class map. Use it to measure how much of the scene is road.
- **Depth estimation** returns a 1080 × 810 map of estimated distances in meters. Read `result.depth.data[y, x]` for a pixel. The saved image uses color to visualize the distances.
- **Classification** ranks `minibus` first for the whole photo. To classify each vehicle separately, crop its detection box before running the classifier.
- **Pose estimation** finds four people with 17 keypoints each. Use the wrist and elbow positions to measure arm movement across frames.
- **Oriented detection** finds no objects in this street photo with the aerial checkpoint. Try the [boats example](obb.md#predict) to see how rotated boxes fit ships moored at different angles.

## Choose a label format

For a project that counts vehicles, start with [box labels](../datasets/detect/index.md) and add [tracking](../modes/track.md) to avoid counting the same vehicle in every frame. For parking occupancy, a box may cover parts of adjacent spaces. Use [instance polygons](../datasets/segment/index.md) when the overlap with each space matters.

For other tasks, use [pixel masks](../datasets/semantic/index.md), [paired depth maps](../datasets/depth/index.md), [class folders](../datasets/classify/index.md), [ordered keypoints](../datasets/pose/index.md), or [rotated corners](../datasets/obb/index.md).

<p align="center">
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/3Z0_Fxhm030"
    title="Ultralytics YOLO tasks tutorial" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <strong>Watch</strong> YOLO26 tasks and their outputs
</p>

## FAQ

### Is tracking a YOLO task?

[Tracking](../modes/track.md) is a mode. It associates predictions across frames so you can follow the same object through a video. Use a detection, instance segmentation, pose, or OBB model.

### Can I switch from boxes to masks by changing a prediction argument?

Load a segmentation checkpoint such as `yolo26n-seg.pt`. A detection checkpoint has no mask head. To train on custom objects, prepare [polygon labels](../datasets/segment/index.md) for each instance.

### Why is a result field empty?

Check the task in the [weights table](#choose-a-model). A classifier returns class probabilities for the whole image, so `result.boxes` is `None`. A segmentation model can also return `result.masks=None` when it finds no objects.

### Do all YOLO26 tasks use the same license?

Yes. Review the [YOLO licensing options](../index.md#yolo-licenses-how-is-ultralytics-yolo-licensed) or use the [license checker](https://www.ultralytics.com/license#license-qualification-survey) for your project.
