---
title: YOLO Object Detection & Segmentation
comments: true
description: Official Ultralytics YOLO docs to install, train, validate, predict, export, and track YOLO26 models for detection, segmentation, depth, classification, pose, and OBB.
keywords: Ultralytics, YOLO, YOLO26, YOLO11, object detection, image segmentation, deep learning, computer vision, AI, machine learning, documentation, tutorial
---

# Ultralytics YOLO Docs

Use [Ultralytics YOLO](https://www.ultralytics.com) for object detection, instance and [semantic segmentation](tasks/semantic.md), depth estimation, [classification](tasks/classify.md), [pose estimation](tasks/pose.md), and [oriented bounding boxes](tasks/obb.md). Use [Track mode](modes/track.md) to follow objects across video frames. Start with [YOLO26](models/yolo26.md) for a new project or explore [YOLO11](models/yolo11.md) and [other models](models/index.md).

Compare [licensing options](#yolo-licenses-how-is-ultralytics-yolo-licensed) or [request an Enterprise License](https://www.ultralytics.com/license?utm_source=docs.ultralytics.com&utm_medium=referral&utm_content=license_inline_link) for a closed-source project.

## Get Started in Two Commands

```bash
# Install the ultralytics package from PyPI
pip install ultralytics

# Detect objects in an image with a pretrained YOLO26 model
yolo predict model=yolo26n.pt source='https://ultralytics.com/images/bus.jpg'
```

The model weights and the example image download automatically, and the annotated result is saved to the directory the command prints, `runs/detect/predict` on a first run.

[Run the example in Colab](https://colab.research.google.com/github/ultralytics/ultralytics/blob/main/examples/tutorial.ipynb), see [Quickstart](quickstart.md) for installation options, or [train your first model in Academy](https://academy.ultralytics.com/courses/train-your-first-yolo).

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

<div class="grid cards" markdown>

- [Ultralytics VLM](https://www.ultralytics.com/vlm)

    Describe the objects you want to detect in plain language.

- [Ultralytics YOLO-OCR](guides/ocr.md)

    Read scene text across 9 global scripts and parse full documents into tables, formulas, and Markdown with unified crop-free YOLO26-OCR.

- [Monocular depth estimation](tasks/depth.md)

    Estimate the distance to each visible surface from one image.

- [High-resolution tiling](guides/high-resolution-tiling.md)

    Detect small objects by processing large images in overlapping tiles.

</div>

!!! info "YOLO27 preview"

    [Explore preliminary YOLO27 benchmarks](models/yolo27.md). Weights are not yet available. Use [YOLO26](models/yolo26.md) for the examples in these docs.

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

Use the [license checker](https://www.ultralytics.com/license?utm_source=docs.ultralytics.com&utm_medium=referral&utm_content=license_checker#license-qualification-survey) to review which terms apply to your project.

## FAQ

### Which YOLO model should I start with?

Start with `yolo26n.pt` from the [YOLO26 collection](https://platform.ultralytics.com/ultralytics/yolo26) for a detection baseline. Compare [model sizes](models/yolo26.md#performance-metrics), then [benchmark](modes/benchmark.md) on your own images and hardware. [YOLO27](models/yolo27.md) is a preview.

### What is Ultralytics YOLO and how does it improve object detection?

YOLO stands for “You Only Look Once.” A [YOLO26 detector](tasks/detect.md) returns a box, class, and confidence score for each detection in one pass. If you need the outline of each object, choose [instance segmentation](tasks/segment.md). For other outputs, [compare tasks](tasks/index.md).

### How can I get started with YOLO installation and setup?

Run the [two commands above](#get-started-in-two-commands) in a Python environment. Open the saved image in the directory printed by the CLI. For conda, Docker, GPU setup, or Python examples, see [Quickstart](quickstart.md).

### How can I train a custom YOLO model on my dataset?

For detection, [label your images](datasets/detect/index.md), split them into training and validation sets, and list the paths and class names in `data.yaml`. Run `yolo train model=yolo26n.pt data=data.yaml epochs=100`. Use the resulting [best.pt checkpoint](modes/train.md#where-training-results-are-saved) for predictions.

### How can Ultralytics YOLO be used for real-time object tracking?

Run `yolo track model=yolo26n.pt source=0 show=True` for a webcam, or replace `0` with a video path. [Track mode](modes/track.md) uses [Ultralytics Tracker](https://arxiv.org/abs/2612.14102) by default to assign IDs across frames. For independent detections on each frame, use [Predict](modes/predict.md).
