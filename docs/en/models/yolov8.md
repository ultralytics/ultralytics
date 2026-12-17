---
title: "YOLOv8 Models, Benchmarks and Usage Examples"
comments: true
description: "Ultralytics YOLOv8 for detection, segmentation, classification, pose, and OBB: anchor-free head, pretrained weights, COCO benchmarks, and usage."
keywords: YOLOv8, real-time object detection, YOLO series, Ultralytics, computer vision, instance segmentation, pose estimation, machine learning, deep learning
---

# Explore Ultralytics YOLOv8

Use `yolov8n.pt` for a first detection run. [Choose task-specific weights](#supported-tasks-and-modes), [compare model sizes](#performance-metrics), or [run the Python and CLI examples](#yolov8-usage-examples).

## Overview

YOLOv8 was released by Ultralytics on January 10, 2023, offering improved accuracy and speed over previous YOLO versions. Building upon those versions, YOLOv8 introduced new features and optimizations that made it a strong choice for [object detection](https://www.ultralytics.com/glossary/object-detection) and other vision tasks across a wide range of applications. For new projects, Ultralytics recommends [YOLO26](yolo26.md).

The left plot compares COCO mAP with parameter count. The right plot shows GPU inference latency. At 640 px, YOLOv8n reaches 37.3 mAP in 0.328 ms per image and YOLOv8x reaches 53.9 mAP in 1.744 ms.

![YOLOv8 COCO mAP versus parameter count and GPU latency](https://raw.githubusercontent.com/ultralytics/assets/1eee8e7f7a72cf8f2c90b85014b60e999fa62a8a/docs/yolov8-comparison-plots.avif)

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/Na0HvJ4hkk0"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> Ultralytics YOLOv8 Model Overview
</p>

!!! tip "Try on Ultralytics Platform"

    Explore and run YOLOv8 models directly on [Ultralytics Platform](https://platform.ultralytics.com/ultralytics/yolov8).

<platform-predict src="https://platform.ultralytics.com/ultralytics/yolov8/yolov8n"></platform-predict>

## Key Features of YOLOv8

- **Advanced Backbone and Neck Architectures:** YOLOv8 employs state-of-the-art [backbone](https://www.ultralytics.com/glossary/backbone) and neck architectures, resulting in improved [feature extraction](https://www.ultralytics.com/glossary/feature-extraction) and object detection performance.
- **Anchor-free Split Ultralytics Head:** YOLOv8 adopts an [anchor-free](https://www.ultralytics.com/glossary/anchor-free-detectors) split Ultralytics head, which contributes to better accuracy and a more efficient detection process compared to anchor-based approaches.
- **Optimized Accuracy-Speed Tradeoff:** With a focus on maintaining an optimal balance between accuracy and speed, YOLOv8 is suitable for real-time object detection tasks in diverse application areas.
- **Variety of Pretrained Models:** YOLOv8 offers a range of pretrained models to cater to various tasks and performance requirements, making it easier to find the right model for your specific use case.

## Supported Tasks and Modes

The YOLOv8 series offers a diverse range of models, each specialized for specific tasks in [computer vision](https://www.ultralytics.com/glossary/computer-vision-cv). These models are designed to cater to various requirements, from object detection to more complex tasks like [instance segmentation](https://www.ultralytics.com/glossary/instance-segmentation), classification, pose/keypoints detection, and oriented object detection.

Each variant of the YOLOv8 series is optimized for its respective task. All variants support the [Training](../modes/train.md), [Validation](../modes/val.md), [Inference](../modes/predict.md), and [Export](../modes/export.md) modes, covering every stage from development to deployment.

| Model       | Filenames                                                                                                      | Task                                         | Training | Validation | Inference | Export |
| ----------- | -------------------------------------------------------------------------------------------------------------- | -------------------------------------------- | -------- | ---------- | --------- | ------ |
| YOLOv8      | `yolov8n.pt` `yolov8s.pt` `yolov8m.pt` `yolov8l.pt` `yolov8x.pt`                                               | [Detection](../tasks/detect.md)              | ✅       | ✅         | ✅        | ✅     |
| YOLOv8-seg  | `yolov8n-seg.pt` `yolov8s-seg.pt` `yolov8m-seg.pt` `yolov8l-seg.pt` `yolov8x-seg.pt`                           | [Instance Segmentation](../tasks/segment.md) | ✅       | ✅         | ✅        | ✅     |
| YOLOv8-cls  | `yolov8n-cls.pt` `yolov8s-cls.pt` `yolov8m-cls.pt` `yolov8l-cls.pt` `yolov8x-cls.pt`                           | [Classification](../tasks/classify.md)       | ✅       | ✅         | ✅        | ✅     |
| YOLOv8-pose | `yolov8n-pose.pt` `yolov8s-pose.pt` `yolov8m-pose.pt` `yolov8l-pose.pt` `yolov8x-pose.pt` `yolov8x-pose-p6.pt` | [Pose/Keypoints](../tasks/pose.md)           | ✅       | ✅         | ✅        | ✅     |
| YOLOv8-obb  | `yolov8n-obb.pt` `yolov8s-obb.pt` `yolov8m-obb.pt` `yolov8l-obb.pt` `yolov8x-obb.pt`                           | [Oriented Detection](../tasks/obb.md)        | ✅       | ✅         | ✅        | ✅     |

This table summarizes the YOLOv8 model variants, the task each one performs, and their support for the Training, Validation, Inference, and Export modes.

## Performance Metrics

Batch-one inference latency excludes preprocessing and external postprocessing. We used ONNX Runtime 1.32 FP32 on eight AMD EPYC 9655 cores and TensorRT 11.5 FP16 on an NVIDIA RTX PRO 6000.

<canvas id="modelComparisonChart" width="1024" height="400" active-models='["YOLOv8"]'></canvas>

!!! tip "Performance"

    === "Detection (COCO)"

        See [Detection Docs](../tasks/detect.md) for usage examples with these models trained on [COCO](../datasets/detect/coco.md), which include 80 pretrained classes.

        | Model                                                                  | size<br><sup>(pixels)</sup> | mAP<sup>val</sup><sub>50-95</sub> | CPU latency<br><sup>(ms)</sup> | GPU latency<br><sup>(ms)</sup> | params<br><sup>(M)</sup> | FLOPs<br><sup>(B)</sup> |
        | ---------------------------------------------------------------------- | --------------------------- | --------------------------------- | ------------------------------------------ | ------------------------------------------------- | ------------------------ | ----------------------- |
        | [YOLOv8n](https://platform.ultralytics.com/ultralytics/yolov8/yolov8n) | 640                         | 37.3                              | **9.54**                                   | **0.328**                                         | **3.2**                  | **8.7**                 |
        | [YOLOv8s](https://platform.ultralytics.com/ultralytics/yolov8/yolov8s) | 640                         | 44.9                              | 20.86                                      | 0.492                                             | 11.2                     | 28.6                    |
        | [YOLOv8m](https://platform.ultralytics.com/ultralytics/yolov8/yolov8m) | 640                         | 50.2                              | 52.42                                      | 0.836                                             | 25.9                     | 78.9                    |
        | [YOLOv8l](https://platform.ultralytics.com/ultralytics/yolov8/yolov8l) | 640                         | 52.9                              | 101.19                                     | 1.295                                             | 43.7                     | 165.1                   |
        | [YOLOv8x](https://platform.ultralytics.com/ultralytics/yolov8/yolov8x) | 640                         | **53.9**                          | 164.01                                     | 1.744                                             | 68.2                     | 257.8                   |

    === "Detection (Open Images V7)"

        See [Detection Docs](../tasks/detect.md) for usage examples with these models trained on [Open Images V7](../datasets/detect/open-images-v7.md), which include 600 pretrained classes.

        | Model                                                                                     | size<br><sup>(pixels)</sup> | mAP<sup>val</sup><sub>50-95</sub> | CPU latency<br><sup>(ms)</sup> | GPU latency<br><sup>(ms)</sup> | params<br><sup>(M)</sup> | FLOPs<br><sup>(B)</sup> |
        | ----------------------------------------------------------------------------------------- | --------------------------- | --------------------------------- | ------------------------------------------ | ------------------------------------------------- | ------------------------ | ----------------------- |
        | [YOLOv8n](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n-oiv7.pt) | 640                         | 18.4                              | **13.31**                                  | **0.383**                                         | **3.5**                  | **10.4**                |
        | [YOLOv8s](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8s-oiv7.pt) | 640                         | 27.7                              | 22.75                                      | 0.525                                             | 11.4                     | 29.7                    |
        | [YOLOv8m](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8m-oiv7.pt) | 640                         | 33.6                              | 56.37                                      | 0.909                                             | 26.2                     | 80.6                    |
        | [YOLOv8l](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8l-oiv7.pt) | 640                         | 34.9                              | 106.58                                     | 1.405                                             | 44.1                     | 167.4                   |
        | [YOLOv8x](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8x-oiv7.pt) | 640                         | **36.3**                          | 166.90                                     | 1.790                                             | 68.7                     | 260.6                   |

    === "Segmentation (COCO)"

        See [Segmentation Docs](../tasks/segment.md) for usage examples with these models trained on [COCO](../datasets/segment/coco.md), which include 80 pretrained classes.

        | Model                                                                          | size<br><sup>(pixels)</sup> | mAP<sup>box</sup><sub>50-95</sub> | mAP<sup>mask</sup><sub>50-95</sub> | CPU latency<br><sup>(ms)</sup> | GPU latency<br><sup>(ms)</sup> | params<br><sup>(M)</sup> | FLOPs<br><sup>(B)</sup> |
        | ------------------------------------------------------------------------------ | --------------------------- | --------------------------------- | ---------------------------------- | ------------------------------------------ | ------------------------------------------------- | ------------------------ | ----------------------- |
        | [YOLOv8n-seg](https://platform.ultralytics.com/ultralytics/yolov8/yolov8n-seg) | 640                         | 36.7                              | 30.5                               | **12.58**                                  | **0.359**                                         | **3.4**                  | **12.0**                |
        | [YOLOv8s-seg](https://platform.ultralytics.com/ultralytics/yolov8/yolov8s-seg) | 640                         | 44.6                              | 36.8                               | 29.36                                      | 0.579                                             | 11.8                     | 40.1                    |
        | [YOLOv8m-seg](https://platform.ultralytics.com/ultralytics/yolov8/yolov8m-seg) | 640                         | 49.9                              | 40.8                               | 69.19                                      | 0.984                                             | 27.3                     | 104.5                   |
        | [YOLOv8l-seg](https://platform.ultralytics.com/ultralytics/yolov8/yolov8l-seg) | 640                         | 52.3                              | 42.6                               | 130.40                                     | 1.557                                             | 46.0                     | 210.4                   |
        | [YOLOv8x-seg](https://platform.ultralytics.com/ultralytics/yolov8/yolov8x-seg) | 640                         | **53.4**                          | **43.4**                           | 204.40                                     | 2.048                                             | 71.8                     | 328.4                   |

    === "Classification (ImageNet)"

        See [Classification Docs](../tasks/classify.md) for usage examples with these models trained on [ImageNet](../datasets/classify/imagenet.md), which include 1000 pretrained classes.

        | Model                                                                          | size<br><sup>(pixels)</sup> | acc<br><sup>top1</sup> | acc<br><sup>top5</sup> | CPU latency<br><sup>(ms)</sup> | GPU latency<br><sup>(ms)</sup> | params<br><sup>(M)</sup> | FLOPs<br><sup>(B) at 224</sup> |
        | ------------------------------------------------------------------------------ | --------------------------- | ---------------------- | ---------------------- | ------------------------------------------ | ------------------------------------------------- | ------------------------ | ------------------------------ |
        | [YOLOv8n-cls](https://platform.ultralytics.com/ultralytics/yolov8/yolov8n-cls) | 224                         | 69.0                   | 88.3                   | **0.46**                                   | **0.125**                                         | **2.7**                  | **0.4**                        |
        | [YOLOv8s-cls](https://platform.ultralytics.com/ultralytics/yolov8/yolov8s-cls) | 224                         | 73.8                   | 91.7                   | 1.17                                       | 0.151                                             | 6.4                      | 1.5                            |
        | [YOLOv8m-cls](https://platform.ultralytics.com/ultralytics/yolov8/yolov8m-cls) | 224                         | 76.8                   | 93.5                   | 4.34                                       | 0.271                                             | 17.0                     | 5.1                            |
        | [YOLOv8l-cls](https://platform.ultralytics.com/ultralytics/yolov8/yolov8l-cls) | 224                         | 76.8                   | 93.5                   | 8.69                                       | 0.417                                             | 37.5                     | 12.1                           |
        | [YOLOv8x-cls](https://platform.ultralytics.com/ultralytics/yolov8/yolov8x-cls) | 224                         | **79.0**               | **94.6**               | 14.32                                      | 0.505                                             | 57.4                     | 18.8                           |

    === "Pose (COCO)"

        See [Pose Estimation Docs](../tasks/pose.md) for usage examples with these models trained on [COCO](../datasets/pose/coco.md), which include 1 pretrained class, 'person'.

        | Model                                                                                                | size<br><sup>(pixels)</sup> | mAP<sup>pose</sup><sub>50-95</sub> | mAP<sup>pose</sup><sub>50</sub> | CPU latency<br><sup>(ms)</sup> | GPU latency<br><sup>(ms)</sup> | params<br><sup>(M)</sup> | FLOPs<br><sup>(B)</sup> |
        | ---------------------------------------------------------------------------------------------------- | --------------------------- | ---------------------------------- | ------------------------------- | ------------------------------------------ | ------------------------------------------------- | ------------------------ | ----------------------- |
        | [YOLOv8n-pose](https://platform.ultralytics.com/ultralytics/yolov8/yolov8n-pose)                     | 640                         | 50.4                               | 80.1                            | **9.93**                                   | **0.351**                                         | **3.3**                  | **9.2**                 |
        | [YOLOv8s-pose](https://platform.ultralytics.com/ultralytics/yolov8/yolov8s-pose)                     | 640                         | 60.0                               | 86.2                            | 22.70                                      | 0.524                                             | 11.6                     | 30.2                    |
        | [YOLOv8m-pose](https://platform.ultralytics.com/ultralytics/yolov8/yolov8m-pose)                     | 640                         | 65.0                               | 88.8                            | 54.72                                      | 0.874                                             | 26.4                     | 81.0                    |
        | [YOLOv8l-pose](https://platform.ultralytics.com/ultralytics/yolov8/yolov8l-pose)                     | 640                         | 67.6                               | 90.0                            | 104.33                                     | 1.318                                             | 44.5                     | 168.5                   |
        | [YOLOv8x-pose](https://platform.ultralytics.com/ultralytics/yolov8/yolov8x-pose)                     | 640                         | 69.2                               | 90.2                            | 166.15                                     | 1.823                                             | 69.5                     | 263.2                   |
        | [YOLOv8x-pose-p6](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8x-pose-p6.pt) | 1280                        | **71.6**                           | **91.2**                        | 741.56                                     | 5.194                                             | 99.1                     | 1066.4                  |

    === "OBB (DOTAv1)"

        See [Oriented Detection Docs](../tasks/obb.md) for usage examples with these models trained on [DOTAv1](../datasets/obb/dota-v2.md#dota-v10), which include 15 pretrained classes.

        | Model                                                                          | size<br><sup>(pixels)</sup> | mAP<sup>test</sup><sub>50</sub> | CPU latency<br><sup>(ms)</sup> | GPU latency<br><sup>(ms)</sup> | params<br><sup>(M)</sup> | FLOPs<br><sup>(B)</sup> |
        | ------------------------------------------------------------------------------ | --------------------------- | ------------------------------- | ------------------------------------------ | ------------------------------------------------- | ------------------------ | ----------------------- |
        | [YOLOv8n-obb](https://platform.ultralytics.com/ultralytics/yolov8/yolov8n-obb) | 1024                        | 78.0                            | **25.18**                                  | **0.425**                                         | **3.1**                  | **21.4**                |
        | [YOLOv8s-obb](https://platform.ultralytics.com/ultralytics/yolov8/yolov8s-obb) | 1024                        | 79.5                            | 62.15                                      | 0.716                                             | 11.4                     | 75.4                    |
        | [YOLOv8m-obb](https://platform.ultralytics.com/ultralytics/yolov8/yolov8m-obb) | 1024                        | 80.5                            | 147.59                                     | 1.481                                             | 26.4                     | 207.0                   |
        | [YOLOv8l-obb](https://platform.ultralytics.com/ultralytics/yolov8/yolov8l-obb) | 1024                        | 80.7                            | 278.37                                     | 2.323                                             | 44.5                     | 431.5                   |
        | [YOLOv8x-obb](https://platform.ultralytics.com/ultralytics/yolov8/yolov8x-obb) | 1024                        | **81.36**                       | 454.01                                     | 3.335                                             | 69.5                     | 673.8                   |

## YOLOv8 Usage Examples

This example provides simple YOLOv8 [training](../modes/train.md) and [inference](../modes/predict.md) examples.

Note the below example is for YOLOv8 [Detect](../tasks/detect.md) models for object detection. For additional supported tasks see the [Segment](../tasks/segment.md), [Classify](../tasks/classify.md), [Pose](../tasks/pose.md), and [OBB](../tasks/obb.md) docs.

!!! example

    === "Python"

        [PyTorch](https://www.ultralytics.com/glossary/pytorch) pretrained `*.pt` models as well as configuration `*.yaml` files can be passed to the `YOLO()` class to create a model instance in Python:

        ```python
        from ultralytics import YOLO

        # Load a COCO-pretrained YOLOv8n model
        model = YOLO("yolov8n.pt")

        # Display model information (optional)
        model.info()

        # Train the model on the COCO8 example dataset for 100 epochs
        results = model.train(data="coco8.yaml", epochs=100, imgsz=640)

        # Run inference with the YOLOv8n model on the 'bus.jpg' image
        results = model("https://ultralytics.com/images/bus.jpg")
        ```

    === "CLI"

        CLI commands are available to directly run the models:

        ```bash
        # Load a COCO-pretrained YOLOv8n model and train it on the COCO8 example dataset for 100 epochs
        yolo train model=yolov8n.pt data=coco8.yaml epochs=100 imgsz=640

        # Load a COCO-pretrained YOLOv8n model and run inference on the 'bus.jpg' image
        yolo predict model=yolov8n.pt source=https://ultralytics.com/images/bus.jpg
        ```

## Citations and Acknowledgments

!!! tip "Ultralytics YOLOv8 Publication"

    Ultralytics has not published a formal research paper for YOLOv8 due to the rapidly evolving nature of the models. We focus on advancing the technology and making it easier to use, rather than producing static documentation. For the most up-to-date information on YOLO architecture, features, and usage, please refer to our [GitHub repository](https://github.com/ultralytics/ultralytics) and [documentation](../index.md).

If you use the YOLOv8 model or any other software from this repository in your work, please cite it using the following format:

!!! quote "Citation"

    === "BibTeX"

        ```bibtex
        @software{yolov8_ultralytics,
          author = {Glenn Jocher and Ayush Chaurasia and Jing Qiu},
          title = {Ultralytics YOLOv8},
          version = {8.0.0},
          year = {2023},
          url = {https://github.com/ultralytics/ultralytics},
          orcid = {0000-0001-5950-6979, 0000-0002-7603-6750, 0000-0003-3783-7069},
          license = {AGPL-3.0}
        }
        ```

YOLOv8 models are provided under [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) and [Enterprise](https://www.ultralytics.com/license) licenses.

## FAQ

### Which YOLOv8 weights should I use for segmentation?

Load `yolov8n-seg.pt` for [instance segmentation](../tasks/segment.md). The detection checkpoint `yolov8n.pt` returns boxes. See [supported tasks and modes](#supported-tasks-and-modes) for other sizes.

### What is YOLOv8 and how does it differ from previous YOLO versions?

YOLOv8 is designed to improve real-time object detection performance. Unlike earlier versions, YOLOv8 incorporates an **anchor-free split Ultralytics head** and [state-of-the-art backbone and neck architectures](#key-features-of-yolov8), and offers an optimized [accuracy](https://www.ultralytics.com/glossary/accuracy)-speed tradeoff for diverse applications.

### How can I use YOLOv8 for different computer vision tasks?

YOLOv8 supports a wide range of computer vision [tasks](#supported-tasks-and-modes), including object detection, instance segmentation, classification, pose/keypoints detection, and oriented object detection. Each model variant is optimized for its specific task and supports the [Training](../modes/train.md), [Validation](../modes/val.md), [Inference](../modes/predict.md), and [Export](../modes/export.md) modes.

### What are the performance metrics for YOLOv8 models?

YOLOv8 models achieved state-of-the-art performance on several benchmark datasets at release. For instance, the YOLOv8n model achieves a [mean Average Precision (mAP)](https://www.ultralytics.com/glossary/mean-average-precision-map) of 37.3 on the COCO dataset and a speed of 0.328 ms on RTX PRO 6000 with TensorRT 11.5 FP16. Detailed performance metrics for each model variant across different tasks and datasets can be found in the [Performance Metrics](#performance-metrics) section.

### How do I train a YOLOv8 model?

You can train a YOLOv8 model with either Python or the CLI. Below are examples for training a COCO-pretrained YOLOv8n model on the [COCO8](https://platform.ultralytics.com/ultralytics/datasets/coco8) dataset for 100 [epochs](https://www.ultralytics.com/glossary/epoch):

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a COCO-pretrained YOLOv8n model
        model = YOLO("yolov8n.pt")

        # Train the model on the COCO8 example dataset for 100 epochs
        results = model.train(data="coco8.yaml", epochs=100, imgsz=640)
        ```

    === "CLI"

        ```bash
        yolo train model=yolov8n.pt data=coco8.yaml epochs=100 imgsz=640
        ```

For further details, visit the [Training](../modes/train.md) documentation.

### Can I benchmark YOLOv8 models for performance?

Yes, YOLOv8 models can be [benchmarked](../modes/benchmark.md) for speed and accuracy across export formats such as PyTorch, ONNX, and TensorRT. Below are example commands for benchmarking using Python and CLI:

!!! example

    === "Python"

        ```python
        from ultralytics.utils.benchmarks import benchmark

        # Benchmark on GPU
        benchmark(model="yolov8n.pt", data="coco8.yaml", imgsz=640, device=0)
        ```

    === "CLI"

        ```bash
        yolo benchmark model=yolov8n.pt data='coco8.yaml' imgsz=640 device=0
        ```

For additional information, check the [Performance Metrics](#performance-metrics) section.

### What license does YOLOv8 use?

YOLOv8 is released under AGPL-3.0, and models you train from the [pretrained YOLOv8 checkpoints](#yolov8-usage-examples) are AGPL-3.0 by default. If your project uses YOLOv8 and you plan to keep it closed-source, you need an Ultralytics Enterprise License. This applies unless you hold rights to use Ultralytics YOLO under a separate agreement with Ultralytics or one of its authorized licensees. The AGPL-3.0 route means open-sourcing your entire project under AGPL-3.0. The [license checker for YOLOv8 projects](https://www.ultralytics.com/license#license-qualification-survey) recommends a license for your use case in a few questions.
