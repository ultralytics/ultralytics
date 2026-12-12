---
title: YOLO Object Detection & Segmentation
comments: true
description: Official Ultralytics YOLO docs to install, train, validate, predict, export, and track YOLO26 models for detection, segmentation, depth, classification, pose, and OBB.
keywords: Ultralytics, YOLO, YOLO26, YOLO11, object detection, image segmentation, deep learning, computer vision, AI, machine learning, documentation, tutorial
---

<div align="center">
<a href="https://www.ultralytics.com/vlm" target="_blank"><img width="100%" src="https://raw.githubusercontent.com/ultralytics/assets/main/yolov8/banner-yolov8.png" alt="Ultralytics VLM banner"></a>
</div>

# Ultralytics YOLO Docs

Use [Ultralytics YOLO](https://www.ultralytics.com) to detect, segment, classify, and track objects, estimate depth and pose, or predict oriented bounding boxes. Start with [YOLO26](models/yolo26.md) for a new project or explore [YOLO11](models/yolo11.md) and [other models](models/index.md).

See [licensing options](#yolo-licenses-how-is-ultralytics-yolo-licensed) for open-source and commercial projects.

## Get Started in Two Commands

```bash
# Install the ultralytics package from PyPI
pip install ultralytics

# Detect objects in an image with a pretrained YOLO26 model
yolo predict model=yolo26n.pt source='https://github.com/ultralytics/assets/releases/download/v0.0.0/bus.jpg'
```

The model weights and the example image download automatically, and the annotated result is saved to the directory the command prints, `runs/detect/predict` on a first run.

See the [Quickstart](quickstart.md) guide for every installation method and your first prediction.

## What Do You Want to Do?

<div class="grid cards" markdown>

- [Choose a model](models/index.md)

    Compare model families by task, accuracy, and inference speed.

- [Predict on images or video](modes/predict.md)

    Run a pretrained model and read its boxes, masks, or keypoints.

- [Prepare a dataset](datasets/index.md)

    Check annotation formats and organize training and validation splits.

- [Train a custom model](modes/train.md)

    Fine-tune pretrained weights on your own labeled dataset.

- [Validate a model](modes/val.md)

    Measure accuracy on held-out images and inspect per-class results.

- [Track objects](modes/track.md)

    Follow individual objects across video frames with persistent IDs.

- [Build a vision application](solutions/index.md)

    Count objects, measure queues, or generate heatmaps from video.

- [Export and deploy](modes/export.md)

    Convert a trained model to ONNX, TensorRT, OpenVINO, or another runtime.

- [Use Ultralytics Platform](platform/index.md)

    Annotate images, train on cloud GPUs, and deploy a model from your browser.

- [Explore the Python API](reference/index.md)

    Look up classes, method signatures, and examples in the package reference.

- [Install Agent Skills](integrations/agent-skills.md)

    Give your coding assistant YOLO examples, training guidance, and troubleshooting steps.

- [Connect an assistant with MCP](platform/mcp.md)

    Let an assistant inspect your datasets and compare runs with the permissions you grant.

</div>

## New in YOLO

Explore [scene text recognition](guides/ocr.md), [monocular depth estimation](tasks/depth.md), and [high-resolution tiling](guides/high-resolution-tiling.md). The [YOLO27 preview](models/yolo27.md) covers preliminary benchmarks for the upcoming release.

## How These Docs Are Organized

A YOLO command follows `yolo [TASK] MODE ARGS`. In `yolo detect train model=yolo26n.pt data=coco8.yaml epochs=10`, the [task](tasks/index.md) is object detection, the [mode](modes/index.md) is training, and the [arguments](usage/cfg.md) select the weights, dataset, and number of epochs.

For complete examples, see the [Guides](guides/index.md). Browse [Integrations](integrations/index.md) for hardware and software support, or use [Ultralytics Inference](inference/index.md) to run exported models without Python.

## YOLO Licenses: How is Ultralytics YOLO licensed?

<div class="grid cards" markdown>

- [AGPL-3.0 License](https://github.com/ultralytics/ultralytics/blob/main/LICENSE)

    Use Ultralytics YOLO under the AGPL-3.0 terms, including releasing your complete project source code under the same license.

- [Enterprise License](https://www.ultralytics.com/license?utm_source=docs.ultralytics.com&utm_medium=referral&utm_content=license_banner)

    Keep your project closed source when integrating YOLO into products, internal tools, or hosted services.

</div>

Use the [license checker](https://www.ultralytics.com/license#license-qualification-survey) to review which terms apply to your project.

## FAQ

### What is Ultralytics YOLO and how does it improve object detection?

Ultralytics YOLO is a family of real-time You Only Look Once (YOLO) models for object detection and image segmentation. The latest released model, [YOLO26](models/yolo26.md), builds on previous versions by introducing optional NMS-free end-to-end inference and optimized edge deployment. YOLO supports various [vision AI tasks](tasks/index.md) such as [detection](tasks/detect.md), [instance segmentation](tasks/segment.md), [semantic segmentation](tasks/semantic.md), [depth estimation](tasks/depth.md), [classification](tasks/classify.md), [pose estimation](tasks/pose.md), and [oriented bounding boxes](tasks/obb.md), and can [track](modes/track.md) detected objects across video frames. Its efficient architecture balances speed and accuracy, making it suitable for applications from edge devices to cloud APIs.

### How can I get started with YOLO installation and setup?

Getting started with YOLO is quick and straightforward. Install the Ultralytics package from [pip](https://pypi.org/project/ultralytics/) with `pip install ultralytics`, then run your first prediction with `yolo predict model=yolo26n.pt` — the model weights download automatically. For comprehensive instructions covering conda, Docker, and installation from source, visit the [Quickstart](quickstart.md) page.

### How can I train a custom YOLO model on my dataset?

Training a custom YOLO model on your dataset involves three steps:

1. Prepare your annotated dataset and describe it in a dataset YAML file.
2. Load a pretrained model, for example `YOLO("yolo26n.pt")` in Python.
3. Start training with `model.train(data="path/to/dataset.yaml", epochs=100, imgsz=640)`, or from the command line with `yolo detect train data=path/to/dataset.yaml epochs=100 imgsz=640`.

For a detailed walkthrough, check out our [Train a Model](modes/train.md) guide, which includes examples and tips for optimizing your training process.

### How can Ultralytics YOLO be used for real-time object tracking?

Ultralytics YOLO supports efficient and customizable multi-object tracking. Call `YOLO("yolo26n.pt").track(source="path/to/video.mp4")` in Python, or run `yolo track source=path/to/video.mp4` from the command line — both work with video files, live streams, and webcam input. For a detailed guide on setting up and running object tracking, check our [Track Mode](modes/track.md) documentation, which explains the configuration and practical applications in real-time scenarios.
