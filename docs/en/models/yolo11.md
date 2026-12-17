---
title: "YOLO11 Models, Benchmarks and Usage Examples"
comments: true
description: Ultralytics YOLO11 is a real-time vision model for detection, segmentation, classification, pose and OBB. See its features, benchmarks and usage examples.
keywords: YOLO11, real-time object detection, YOLO series, Ultralytics, computer vision, instance segmentation, pose estimation, oriented bounding boxes, YOLO11 vs YOLOv8
---

# Ultralytics YOLO11

Use `yolo11n.pt` for a first detection run. [Choose task-specific weights](#supported-tasks-and-modes), [compare model sizes](#performance-metrics), or [run the Python and CLI examples](#usage-examples).

## Overview

YOLO11 was released by Ultralytics on September 27, 2024, improving [accuracy](https://www.ultralytics.com/glossary/accuracy), speed, and efficiency over previous versions. Building on earlier YOLO releases, YOLO11 introduces improvements in architecture and training methods, making it a versatile choice for a wide range of [computer vision](https://www.ultralytics.com/glossary/computer-vision-cv) tasks. [YOLO26](yolo26.md), the latest Ultralytics model, adds end-to-end NMS-free inference and optimized edge deployment.

On the RTX PRO 6000, YOLO11n takes 0.399 ms per image at 39.5 COCO mAP. YOLO26n gains 1.4 mAP points at 0.447 ms. On the CPU, YOLO26n takes 5.49 ms compared with 8.66 ms for YOLO11n.

![YOLO11 and YOLO26 COCO mAP versus GPU latency](https://raw.githubusercontent.com/ultralytics/assets/1eee8e7f7a72cf8f2c90b85014b60e999fa62a8a/yolo/performance-comparison.png)

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/-JXwa-WlkU8"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> How to Use Ultralytics YOLO11 for Object Detection and Tracking | How to Benchmark | YOLO11 RELEASED
</p>

!!! tip "Try on Ultralytics Platform"

    Explore and run YOLO11 models directly on [Ultralytics Platform](https://platform.ultralytics.com/ultralytics/yolo11).

<platform-predict src="https://platform.ultralytics.com/ultralytics/yolo11/yolo11n"></platform-predict>

## Key Features

- **Enhanced Feature Extraction:** YOLO11 employs an improved [backbone](https://www.ultralytics.com/glossary/backbone) and neck architecture, which enhances [feature extraction](https://www.ultralytics.com/glossary/feature-extraction) capabilities for more precise object detection and complex task performance.
- **Optimized for Efficiency and Speed:** YOLO11 introduces refined architectural designs and optimized training pipelines, delivering faster processing speeds while balancing accuracy and performance.
- **Greater Accuracy with Fewer Parameters:** With advancements in model design, YOLO11m achieves a higher [mean Average Precision](https://www.ultralytics.com/glossary/mean-average-precision-map) (mAP) on the COCO dataset while using 22% fewer parameters than YOLOv8m, making it computationally efficient without compromising accuracy.
- **Adaptability Across Environments:** YOLO11 can be deployed across various environments, including [edge devices](https://www.ultralytics.com/glossary/edge-ai), cloud platforms, and systems supporting NVIDIA GPUs.
- **Broad Range of Supported Tasks:** YOLO11 supports object detection, instance segmentation, image classification, pose estimation, and oriented object detection (OBB).

## Supported Tasks and Modes

YOLO11 builds on the model range established by earlier Ultralytics YOLO releases, with support for the following computer vision tasks:

| Model       | Filenames                                                                                 | Task                                         | Training | Validation | Inference | Export |
| ----------- | ----------------------------------------------------------------------------------------- | -------------------------------------------- | -------- | ---------- | --------- | ------ |
| YOLO11      | `yolo11n.pt` `yolo11s.pt` `yolo11m.pt` `yolo11l.pt` `yolo11x.pt`                          | [Detection](../tasks/detect.md)              | ✅       | ✅         | ✅        | ✅     |
| YOLO11-seg  | `yolo11n-seg.pt` `yolo11s-seg.pt` `yolo11m-seg.pt` `yolo11l-seg.pt` `yolo11x-seg.pt`      | [Instance Segmentation](../tasks/segment.md) | ✅       | ✅         | ✅        | ✅     |
| YOLO11-cls  | `yolo11n-cls.pt` `yolo11s-cls.pt` `yolo11m-cls.pt` `yolo11l-cls.pt` `yolo11x-cls.pt`      | [Classification](../tasks/classify.md)       | ✅       | ✅         | ✅        | ✅     |
| YOLO11-pose | `yolo11n-pose.pt` `yolo11s-pose.pt` `yolo11m-pose.pt` `yolo11l-pose.pt` `yolo11x-pose.pt` | [Pose/Keypoints](../tasks/pose.md)           | ✅       | ✅         | ✅        | ✅     |
| YOLO11-obb  | `yolo11n-obb.pt` `yolo11s-obb.pt` `yolo11m-obb.pt` `yolo11l-obb.pt` `yolo11x-obb.pt`      | [Oriented Detection](../tasks/obb.md)        | ✅       | ✅         | ✅        | ✅     |

This table provides an overview of the YOLO11 model variants, their tasks, and their compatibility with the Training, Validation, Inference, and Export modes.

## Performance Metrics

Batch-one inference latency excludes preprocessing and external postprocessing. We used ONNX Runtime 1.32 FP32 on eight AMD EPYC 9655 cores and TensorRT 11.5 FP16 on an NVIDIA RTX PRO 6000.

<canvas id="modelComparisonChart" width="1024" height="400" active-models='["YOLO11"]'></canvas>

!!! tip "Performance"

    === "Detection (COCO)"

        See [Detection Docs](../tasks/detect.md) for usage examples with these models trained on [COCO](../datasets/detect/coco.md), which include 80 pretrained classes.

        | Model                                                                  | size<br><sup>(pixels)</sup> | mAP<sup>val</sup><sub>50-95</sub> | CPU latency<br><sup>(ms)</sup> | GPU latency<br><sup>(ms)</sup> | params<br><sup>(M)</sup> | FLOPs<br><sup>(B)</sup> |
        | ---------------------------------------------------------------------- | --------------------------- | --------------------------------- | ------------------------------------------ | ------------------------------------------------- | ------------------------ | ----------------------- |
        | [YOLO11n](https://platform.ultralytics.com/ultralytics/yolo11/yolo11n) | 640                         | 39.5                              | **8.66 ± 0.33**                            | **0.399 ± 0.001**                                 | **2.6**                  | **6.5**                 |
        | [YOLO11s](https://platform.ultralytics.com/ultralytics/yolo11/yolo11s) | 640                         | 47.0                              | 19.01 ± 0.10                               | 0.523 ± 0.002                                     | 9.4                      | 21.6                    |
        | [YOLO11m](https://platform.ultralytics.com/ultralytics/yolo11/yolo11m) | 640                         | 51.5                              | 48.47 ± 1.59                               | 0.898 ± 0.006                                     | 20.1                     | 68.1                    |
        | [YOLO11l](https://platform.ultralytics.com/ultralytics/yolo11/yolo11l) | 640                         | 53.4                              | 60.03 ± 1.83                               | 1.269 ± 0.009                                     | 25.3                     | 87.2                    |
        | [YOLO11x](https://platform.ultralytics.com/ultralytics/yolo11/yolo11x) | 640                         | **54.7**                          | 127.95 ± 1.28                              | 1.854 ± 0.025                                     | 56.9                     | 195.3                   |

    === "Segmentation (COCO)"

        See [Segmentation Docs](../tasks/segment.md) for usage examples with these models trained on [COCO](../datasets/segment/coco.md), which include 80 pretrained classes.

        | Model                                                                          | size<br><sup>(pixels)</sup> | mAP<sup>box</sup><sub>50-95</sub> | mAP<sup>mask</sup><sub>50-95</sub> | CPU latency<br><sup>(ms)</sup> | GPU latency<br><sup>(ms)</sup> | params<br><sup>(M)</sup> | FLOPs<br><sup>(B)</sup> |
        | ------------------------------------------------------------------------------ | --------------------------- | --------------------------------- | ---------------------------------- | ------------------------------------------ | ------------------------------------------------- | ------------------------ | ----------------------- |
        | [YOLO11n-seg](https://platform.ultralytics.com/ultralytics/yolo11/yolo11n-seg) | 640                         | 38.9                              | 32.0                               | **12.16 ± 0.41**                           | **0.435 ± 0.002**                                 | **2.9**                  | **9.8**                 |
        | [YOLO11s-seg](https://platform.ultralytics.com/ultralytics/yolo11/yolo11s-seg) | 640                         | 46.6                              | 37.8                               | 26.79 ± 0.86                               | 0.558 ± 0.004                                     | 10.1                     | 33.1                    |
        | [YOLO11m-seg](https://platform.ultralytics.com/ultralytics/yolo11/yolo11m-seg) | 640                         | 51.5                              | 41.5                               | 79.33 ± 0.15                               | 1.086 ± 0.002                                     | 22.4                     | 113.3                   |
        | [YOLO11l-seg](https://platform.ultralytics.com/ultralytics/yolo11/yolo11l-seg) | 640                         | 53.4                              | 42.9                               | 91.00 ± 0.21                               | 1.471 ± 0.015                                     | 27.6                     | 132.4                   |
        | [YOLO11x-seg](https://platform.ultralytics.com/ultralytics/yolo11/yolo11x-seg) | 640                         | **54.7**                          | **43.8**                           | 189.46 ± 0.73                              | 2.232 ± 0.023                                     | 62.1                     | 296.7                   |

    === "Classification (ImageNet)"

        See [Classification Docs](../tasks/classify.md) for usage examples with these models trained on [ImageNet](../datasets/classify/imagenet.md), which include 1000 pretrained classes.

        | Model                                                                          | size<br><sup>(pixels)</sup> | acc<br><sup>top1</sup> | acc<br><sup>top5</sup> | CPU latency<br><sup>(ms)</sup> | GPU latency<br><sup>(ms)</sup> | params<br><sup>(M)</sup> | FLOPs<br><sup>(B) at 224</sup> |
        | ------------------------------------------------------------------------------ | --------------------------- | ---------------------- | ---------------------- | ------------------------------------------ | ------------------------------------------------- | ------------------------ | ------------------------------ |
        | [YOLO11n-cls](https://platform.ultralytics.com/ultralytics/yolo11/yolo11n-cls) | 224                         | 70.0                   | 89.4                   | **0.51 ± 0.00**                            | **0.168 ± 0.000**                                 | **2.8**                  | **0.4**                        |
        | [YOLO11s-cls](https://platform.ultralytics.com/ultralytics/yolo11/yolo11s-cls) | 224                         | 75.4                   | 92.7                   | 1.28 ± 0.02                                | 0.196 ± 0.000                                     | 6.7                      | 1.5                            |
        | [YOLO11m-cls](https://platform.ultralytics.com/ultralytics/yolo11/yolo11m-cls) | 224                         | 77.3                   | 93.9                   | 3.31 ± 0.07                                | 0.260 ± 0.000                                     | 11.6                     | 4.8                            |
        | [YOLO11l-cls](https://platform.ultralytics.com/ultralytics/yolo11/yolo11l-cls) | 224                         | 78.3                   | 94.3                   | 4.40 ± 0.11                                | 0.402 ± 0.000                                     | 14.1                     | 6.0                            |
        | [YOLO11x-cls](https://platform.ultralytics.com/ultralytics/yolo11/yolo11x-cls) | 224                         | **79.5**               | **94.9**               | 9.33 ± 0.33                                | 0.503 ± 0.001                                     | 29.6                     | 13.5                           |

    === "Pose (COCO)"

        See [Pose Estimation Docs](../tasks/pose.md) for usage examples with these models trained on [COCO](../datasets/pose/coco.md), which include 1 pretrained class, 'person'.

        | Model                                                                            | size<br><sup>(pixels)</sup> | mAP<sup>pose</sup><sub>50-95</sub> | mAP<sup>pose</sup><sub>50</sub> | CPU latency<br><sup>(ms)</sup> | GPU latency<br><sup>(ms)</sup> | params<br><sup>(M)</sup> | FLOPs<br><sup>(B)</sup> |
        | -------------------------------------------------------------------------------- | --------------------------- | ---------------------------------- | ------------------------------- | ------------------------------------------ | ------------------------------------------------- | ------------------------ | ----------------------- |
        | [YOLO11n-pose](https://platform.ultralytics.com/ultralytics/yolo11/yolo11n-pose) | 640                         | 50.0                               | 81.0                            | **9.93 ± 0.04**                            | **0.406 ± 0.001**                                 | **2.9**                  | **7.5**                 |
        | [YOLO11s-pose](https://platform.ultralytics.com/ultralytics/yolo11/yolo11s-pose) | 640                         | 58.9                               | 86.3                            | 20.24 ± 0.09                               | 0.521 ± 0.003                                     | 9.9                      | 23.2                    |
        | [YOLO11m-pose](https://platform.ultralytics.com/ultralytics/yolo11/yolo11m-pose) | 640                         | 64.9                               | 89.4                            | 51.82 ± 0.15                               | 0.944 ± 0.008                                     | 20.9                     | 71.5                    |
        | [YOLO11l-pose](https://platform.ultralytics.com/ultralytics/yolo11/yolo11l-pose) | 640                         | 66.1                               | 89.9                            | 61.48 ± 2.06                               | 1.306 ± 0.008                                     | 26.1                     | 90.6                    |
        | [YOLO11x-pose](https://platform.ultralytics.com/ultralytics/yolo11/yolo11x-pose) | 640                         | **69.5**                           | **91.1**                        | 133.27 ± 0.64                              | 1.936 ± 0.015                                     | 58.8                     | 203.1                   |

    === "OBB (DOTAv1)"

        See [Oriented Detection Docs](../tasks/obb.md) for usage examples with these models trained on [DOTAv1](../datasets/obb/dota-v2.md#dota-v10), which include 15 pretrained classes.

        | Model                                                                          | size<br><sup>(pixels)</sup> | mAP<sup>test</sup><sub>50</sub> | CPU latency<br><sup>(ms)</sup> | GPU latency<br><sup>(ms)</sup> | params<br><sup>(M)</sup> | FLOPs<br><sup>(B)</sup> |
        | ------------------------------------------------------------------------------ | --------------------------- | ------------------------------- | ------------------------------------------ | ------------------------------------------------- | ------------------------ | ----------------------- |
        | [YOLO11n-obb](https://platform.ultralytics.com/ultralytics/yolo11/yolo11n-obb) | 1024                        | 78.4                            | **23.46 ± 0.16**                           | **0.490 ± 0.001**                                 | **2.7**                  | **17.2**                |
        | [YOLO11s-obb](https://platform.ultralytics.com/ultralytics/yolo11/yolo11s-obb) | 1024                        | 79.5                            | 56.15 ± 1.65                               | 0.796 ± 0.001                                     | 9.7                      | 57.9                    |
        | [YOLO11m-obb](https://platform.ultralytics.com/ultralytics/yolo11/yolo11m-obb) | 1024                        | 80.9                            | 147.73 ± 0.40                              | 1.488 ± 0.016                                     | 20.9                     | 183.6                   |
        | [YOLO11l-obb](https://platform.ultralytics.com/ultralytics/yolo11/yolo11l-obb) | 1024                        | 81.0                            | 181.41 ± 0.29                              | 2.039 ± 0.028                                     | 26.1                     | 232.8                   |
        | [YOLO11x-obb](https://platform.ultralytics.com/ultralytics/yolo11/yolo11x-obb) | 1024                        | **81.3**                        | 381.05 ± 1.63                              | 3.446 ± 0.004                                     | 58.8                     | 521.5                   |

## Usage Examples

This section provides simple YOLO11 [training](../modes/train.md) and [inference](../modes/predict.md) examples.

The example below trains a YOLO11 [Detect](../tasks/detect.md) model for [object detection](https://www.ultralytics.com/glossary/object-detection) on the [COCO8](https://platform.ultralytics.com/ultralytics/datasets/coco8) example dataset.

!!! example

    === "Python"

        [PyTorch](https://www.ultralytics.com/glossary/pytorch) pretrained `*.pt` models as well as configuration `*.yaml` files can be passed to the `YOLO()` class to create a model instance in Python:

        ```python
        from ultralytics import YOLO

        # Load a COCO-pretrained YOLO11n model
        model = YOLO("yolo11n.pt")

        # Train the model on the COCO8 example dataset for 100 epochs
        results = model.train(data="coco8.yaml", epochs=100, imgsz=640)

        # Run inference with the YOLO11n model on the 'bus.jpg' image
        results = model("https://ultralytics.com/images/bus.jpg")
        ```

    === "CLI"

        CLI commands are available to directly run the models:

        ```bash
        # Load a COCO-pretrained YOLO11n model and train it on the COCO8 example dataset for 100 epochs
        yolo train model=yolo11n.pt data=coco8.yaml epochs=100 imgsz=640

        # Load a COCO-pretrained YOLO11n model and run inference on the 'bus.jpg' image
        yolo predict model=yolo11n.pt source=https://ultralytics.com/images/bus.jpg
        ```

## Citations and Acknowledgments

!!! tip "Ultralytics YOLO11 Publication"

    Ultralytics has not published a formal research paper for YOLO11 due to the rapidly evolving nature of the models. We focus on advancing the technology and making it easier to use, rather than producing static documentation. For the most up-to-date information on YOLO architecture, features, and usage, please refer to our [GitHub repository](https://github.com/ultralytics/ultralytics) and [documentation](../index.md).

If you use YOLO11 or any other software from this repository in your work, please cite it using the following format:

!!! quote "Citation"

    === "BibTeX"

        ```bibtex
        @software{yolo11_ultralytics,
          author = {Glenn Jocher and Jing Qiu},
          title = {Ultralytics YOLO11},
          version = {11.0.0},
          year = {2024},
          url = {https://github.com/ultralytics/ultralytics},
          orcid = {0000-0001-5950-6979, 0000-0003-3783-7069},
          license = {AGPL-3.0}
        }
        ```

Please note that the DOI is pending and will be added to the citation once it is available. YOLO11 models are provided under [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) and [Enterprise](https://www.ultralytics.com/license) licenses.

## FAQ

### Which YOLO11 weights should I use for segmentation?

Load `yolo11n-seg.pt` for [instance segmentation](../tasks/segment.md). The detection checkpoint `yolo11n.pt` returns boxes. See [supported tasks and modes](#supported-tasks-and-modes) for other sizes.

### What are the key improvements in Ultralytics YOLO11 compared to YOLOv8?

Ultralytics YOLO11 introduces [several advancements over YOLOv8](https://www.ultralytics.com/blog/comparing-ultralytics-yolo11-vs-previous-yolo-models). Key improvements include:

- **Enhanced Feature Extraction:** YOLO11 employs an improved backbone and neck architecture, enhancing feature extraction capabilities for more precise object detection.
- **Optimized Efficiency and Speed:** Refined architectural designs and optimized training pipelines deliver faster processing speeds while maintaining a balance between accuracy and performance.
- **Greater Accuracy with Fewer Parameters:** YOLO11m achieves higher mean Average Precision (mAP) on the COCO dataset with 22% fewer parameters than YOLOv8m, making it computationally efficient without compromising accuracy.
- **Adaptability Across Environments:** YOLO11 can be deployed across various environments, including edge devices, cloud platforms, and systems supporting NVIDIA GPUs.
- **Broad Range of Supported Tasks:** YOLO11 supports diverse computer vision tasks such as object detection, [instance segmentation](https://www.ultralytics.com/glossary/instance-segmentation), image classification, pose estimation, and oriented object detection (OBB).

### How do I train a YOLO11 model for object detection?

Training a YOLO11 model for object detection can be done using Python or CLI commands. Below are examples for both methods:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a COCO-pretrained YOLO11n model
        model = YOLO("yolo11n.pt")

        # Train the model on the COCO8 example dataset for 100 epochs
        results = model.train(data="coco8.yaml", epochs=100, imgsz=640)
        ```

    === "CLI"

        ```bash
        # Load a COCO-pretrained YOLO11n model and train it on the COCO8 example dataset for 100 epochs
        yolo train model=yolo11n.pt data=coco8.yaml epochs=100 imgsz=640
        ```

For more detailed instructions, refer to the [Train](../modes/train.md) documentation.

### What tasks can YOLO11 models perform?

YOLO11 models are versatile and support a wide range of computer vision tasks, including:

- **Object Detection:** Identifying and locating objects within an image.
- **Instance Segmentation:** Detecting objects and delineating their boundaries.
- **[Image Classification](https://www.ultralytics.com/glossary/image-classification):** Categorizing images into predefined classes.
- **Pose Estimation:** Detecting and tracking keypoints on human bodies.
- **Oriented Object Detection (OBB):** Detecting objects with rotation for higher precision.

For more information on each task, see the [Detection](../tasks/detect.md), [Instance Segmentation](../tasks/segment.md), [Classification](../tasks/classify.md), [Pose Estimation](../tasks/pose.md), and [Oriented Detection](../tasks/obb.md) documentation.

### How does YOLO11 achieve greater accuracy with fewer parameters?

YOLO11 achieves greater accuracy with fewer parameters through advancements in model design and optimization techniques. The improved architecture allows for efficient feature extraction and processing, resulting in higher mean Average Precision (mAP) on datasets like COCO while using 22% fewer parameters than YOLOv8m. This makes YOLO11 computationally efficient without compromising on accuracy, making it suitable for deployment on resource-constrained devices.

### Can YOLO11 be deployed on edge devices?

Yes. YOLO11's efficient architecture makes it suitable for [deployment](../modes/export.md) on edge devices, cloud platforms, and systems supporting NVIDIA GPUs, so it can be used in diverse applications, from real-time detection on mobile devices to complex segmentation tasks in cloud environments.

### What license does YOLO11 use?

YOLO11 is released under AGPL-3.0, which is also the default for models you train with YOLO11, including when you start from the [pretrained YOLO11 checkpoints](#usage-examples). If you use YOLO11 in a project you keep closed-source, you need an Ultralytics Enterprise License. This applies unless you hold rights to use Ultralytics YOLO under a separate agreement with Ultralytics or one of its authorized licensees. The AGPL-3.0 route means open-sourcing your entire project under AGPL-3.0. The [license checker for YOLO11 projects](https://www.ultralytics.com/license#license-qualification-survey) recommends a license for your use case in a few questions. For a full walkthrough of internal tools, SaaS and embedded use, read [Is YOLO free for commercial use?](https://www.ultralytics.com/blog/is-yolo-free-for-commercial-use).
