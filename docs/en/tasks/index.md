---
title: YOLO26 Tasks, Model Weights and Prediction Outputs
comments: true
description: Compare seven YOLO26 tasks, choose the right pretrained weights, and read boxes, masks, keypoints, class scores, or depth maps in Python.
keywords: Ultralytics YOLO26, detection, segmentation, semantic segmentation, depth estimation, classification, pose estimation, oriented object detection, computer vision, AI framework
---

# YOLO26 Tasks

Choose a **task** by what you need from an image. For example, a traffic counter needs the location of each vehicle. A parking app that measures how much space each vehicle occupies needs its outline.

| [Object detection](detect.md)                                                                                                                                  | [Instance segmentation](segment.md)                                                                                                                                               |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| <img src="https://cdn.ul.run/t/e0d2cbeb1a1421b134a38986df7ee7c9_256.webp" width="256" height="144" alt="Boxes around cars and pedestrians at an intersection"> | <img src="https://cdn.ul.run/t/cf52e30c0986666e4e850b17e0514a54_256.webp" width="256" height="144" alt="Separate colored masks tracing cars and pedestrians at the intersection"> |
| One box per object                                                                                                                                             | One mask per object                                                                                                                                                               |

## Choose a model

Each YOLO26 checkpoint is trained for one task. The nano models below are a starting point. [Compare model sizes](../models/yolo26.md#performance-metrics) once you know which output you need.

| Task                                 | Weights            | Python result          |
| ------------------------------------ | ------------------ | ---------------------- |
| [Detection](detect.md)               | `yolo26n.pt`       | `result.boxes`         |
| [Instance segmentation](segment.md)  | `yolo26n-seg.pt`   | `result.masks`         |
| [Semantic segmentation](semantic.md) | `yolo26n-sem.pt`   | `result.semantic_mask` |
| [Classification](classify.md)        | `yolo26n-cls.pt`   | `result.probs`         |
| [Pose estimation](pose.md)           | `yolo26n-pose.pt`  | `result.keypoints`     |
| [Oriented boxes (OBB)](obb.md)       | `yolo26n-obb.pt`   | `result.obb`           |
| [Depth estimation](depth.md)         | `yolo26n-depth.pt` | `result.depth`         |

## Try two tasks on the same image

After [installing Ultralytics](../quickstart.md), run both models on the bus photo. Open the saved images to compare the boxes with the outlines. Both examples use [Predict mode](../modes/predict.md).

=== "Python"

    ```python
    from ultralytics import YOLO

    image = "https://ultralytics.com/images/bus.jpg"
    detection = YOLO("yolo26n.pt")(image)[0]
    segmentation = YOLO("yolo26n-seg.pt")(image)[0]

    detection.save(filename="boxes.jpg")
    segmentation.save(filename="masks.jpg")
    ```

=== "CLI"

    ```bash
    yolo predict model=yolo26n.pt source=https://ultralytics.com/images/bus.jpg
    yolo predict model=yolo26n-seg.pt source=https://ultralytics.com/images/bus.jpg
    ```

The CLI prints a separate output directory for each run. In Python, read pixel coordinates from `detection.boxes.xyxy` and polygons from `segmentation.masks.xy` when masks are present. See [Results](../modes/predict.md#results-by-task) for the full API.

## Which output do you need?

- **One answer for the whole image.** Use [classification](classify.md) to label a leaf as healthy or diseased. Use [detection](detect.md) to locate several leaves in a photo.
- **A label for every pixel.** Use [semantic segmentation](semantic.md) to measure the area covered by cars. Use [instance segmentation](segment.md) to measure each car separately.
- **Position or orientation.** Use [pose estimation](pose.md) for landmarks such as wrists and elbows. Use [oriented boxes](obb.md) for rotated objects such as ships in aerial photos.
- **Distance from the camera.** Use [depth estimation](depth.md) for a map of estimated distances in meters.

[Explore vision tasks in Academy](https://academy.ultralytics.com/courses/computer-vision-foundations/vision-tasks) or [choose a dataset format](../datasets/index.md) to train on your own images.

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
