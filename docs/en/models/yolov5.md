---
comments: true
description: Ultralytics YOLOv5u adds the anchor-free, objectness-free YOLOv8 split head to YOLOv5. See COCO benchmarks, pretrained weights, and usage examples.
keywords: YOLOv5, YOLOv5u, object detection, Ultralytics, anchor-free, pretrained models, accuracy, speed, real-time detection
---

# Ultralytics YOLOv5

## Overview

YOLOv5u is an updated version of Ultralytics YOLOv5 for [object detection](https://www.ultralytics.com/glossary/object-detection). Built on the architecture of the [YOLOv5](https://github.com/ultralytics/yolov5) model developed by Ultralytics, YOLOv5u integrates the [anchor-free](https://www.ultralytics.com/glossary/anchor-free-detectors), objectness-free split head first introduced in the [YOLOv8](yolov8.md) models. This change improves the accuracy-speed tradeoff, making YOLOv5u an efficient option for both research and practical applications.

![YOLOv5 object detection model architecture and performance](https://cdn.ul.run/i/76b943ef63f00f48350f0afddcbd15f9.avif)

!!! warning "Models trained with the original YOLOv5 repo are not compatible with the Ultralytics library"

    Ultralytics provides an [anchor-free variant of the YOLOv5 model](#performance-metrics). Models trained with the [ultralytics/yolov5](https://github.com/ultralytics/yolov5) repo cannot be loaded with the [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) library. To use YOLOv5 here, train a new model from an Ultralytics YOLOv5u checkpoint (e.g. `yolov5su.pt`).

!!! tip "Try on Ultralytics Platform"

    Explore and run YOLOv5 models directly on [Ultralytics Platform](https://platform.ultralytics.com/ultralytics/yolov5).

<platform-predict src="https://platform.ultralytics.com/ultralytics/yolov5/yolov5nu"></platform-predict>

## Key Features

- **Anchor-free Split Ultralytics Head:** Traditional object detection models rely on predefined [anchor boxes](https://www.ultralytics.com/glossary/anchor-boxes) to predict object locations. YOLOv5u instead uses an anchor-free split Ultralytics head, which provides a more flexible detection mechanism and improves performance across diverse scenarios.

- **Optimized Accuracy-Speed Tradeoff:** YOLOv5u balances speed and accuracy, delivering real-time detections with competitive accuracy. This is valuable for applications that demand fast responses, such as [autonomous vehicles](https://www.ultralytics.com/glossary/autonomous-vehicles), [robotics](https://www.ultralytics.com/glossary/robotics), and real-time video analytics.

- **Variety of Pretrained Models:** YOLOv5u provides COCO-pretrained models in five sizes (n, s, m, l, x) at 640 input resolution, plus P6 variants for 1280 input, so you can choose the speed-accuracy point that fits your hardware and fine-tune it on your own data.

## Supported Tasks and Modes

The YOLOv5u models, with various pretrained weights, support [object detection](../tasks/detect.md) and every mode needed from development to deployment.

| Model Type | Pretrained Weights                                                                                                          | Task                                   | Training | Validation | Inference | Export |
| ---------- | --------------------------------------------------------------------------------------------------------------------------- | -------------------------------------- | -------- | ---------- | --------- | ------ |
| YOLOv5u    | `yolov5nu`, `yolov5su`, `yolov5mu`, `yolov5lu`, `yolov5xu`, `yolov5n6u`, `yolov5s6u`, `yolov5m6u`, `yolov5l6u`, `yolov5x6u` | [Object Detection](../tasks/detect.md) | ✅       | ✅         | ✅        | ✅     |

This table summarizes the YOLOv5u model variants and their support for the Training, Validation, Inference, and Export modes.

## Performance Metrics

Batch-one inference latency excludes preprocessing and external postprocessing. We used ONNX Runtime 1.32 FP32 on eight AMD EPYC 9655 cores and TensorRT 11.5 FP16 on an NVIDIA RTX PRO 6000.

<canvas id="modelComparisonChart" width="1024" height="400" active-models='["YOLOv5"]'></canvas>

!!! tip "Performance"

    === "Detection (COCO)"

        See [Detection Docs](../tasks/detect.md) for usage examples with these models trained on [COCO](../datasets/detect/coco.md), which include 80 pretrained classes.

        | Model                                                                                       | YAML                                                                                                           | size<br><sup>(pixels)</sup> | mAP<sup>val</sup><sub>50-95</sub> | Speed<br><sup>EPYC 9655 ONNX<br>(ms)</sup> | Speed<br><sup>RTX PRO 6000 TensorRT<br>(ms)</sup> | params<br><sup>(M)</sup> | FLOPs<br><sup>(B)</sup> |
        | ------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- | --------------------------- | --------------------------------- | ------------------------------------------ | ------------------------------------------------- | ------------------------ | ----------------------- |
        | [yolov5nu.pt](https://platform.ultralytics.com/ultralytics/yolov5/yolov5nu)                 | [yolov5n.yaml](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/v5/yolov5.yaml)     | 640                         | 34.3                              | **8.40**                                   | **0.341**                                         | **2.6**                  | **7.7**                 |
        | [yolov5su.pt](https://platform.ultralytics.com/ultralytics/yolov5/yolov5su)                 | [yolov5s.yaml](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/v5/yolov5.yaml)     | 640                         | 43.0                              | 17.60                                      | 0.472                                             | 9.1                      | 24.0                    |
        | [yolov5mu.pt](https://platform.ultralytics.com/ultralytics/yolov5/yolov5mu)                 | [yolov5m.yaml](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/v5/yolov5.yaml)     | 640                         | 49.0                              | 40.55                                      | 0.791                                             | 25.1                     | 64.2                    |
        | [yolov5lu.pt](https://platform.ultralytics.com/ultralytics/yolov5/yolov5lu)                 | [yolov5l.yaml](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/v5/yolov5.yaml)     | 640                         | 52.2                              | 77.21                                      | 1.298                                             | 53.2                     | 135.0                   |
        | [yolov5xu.pt](https://platform.ultralytics.com/ultralytics/yolov5/yolov5xu)                 | [yolov5x.yaml](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/v5/yolov5.yaml)     | 640                         | **53.2**                          | 146.97                                     | 1.905                                             | 97.2                     | 246.4                   |
        |                                                                                             |                                                                                                                |                             |                                   |                                            |                                                   |                          |                         |
        | [yolov5n6u.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov5n6u.pt) | [yolov5n6.yaml](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/v5/yolov5-p6.yaml) | 1280                        | 42.1                              | **36.91**                                  | **0.665**                                         | **4.3**                  | **31.3**                |
        | [yolov5s6u.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov5s6u.pt) | [yolov5s6.yaml](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/v5/yolov5-p6.yaml) | 1280                        | 48.6                              | 82.16                                      | 1.048                                             | 15.3                     | 97.6                    |
        | [yolov5m6u.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov5m6u.pt) | [yolov5m6.yaml](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/v5/yolov5-p6.yaml) | 1280                        | 53.6                              | 182.26                                     | 1.900                                             | 41.2                     | 261.3                   |
        | [yolov5l6u.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov5l6u.pt) | [yolov5l6.yaml](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/v5/yolov5-p6.yaml) | 1280                        | 55.7                              | 351.14                                     | 3.115                                             | 86.1                     | 549.4                   |
        | [yolov5x6u.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov5x6u.pt) | [yolov5x6.yaml](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/v5/yolov5-p6.yaml) | 1280                        | **56.8**                          | 654.96                                     | 5.202                                             | 155.5                    | 1002.8                  |

## Usage Examples

This example provides simple YOLOv5 [training](../modes/train.md) and [inference](../modes/predict.md) examples.

!!! example

    === "Python"

        [PyTorch](https://www.ultralytics.com/glossary/pytorch) pretrained `*.pt` models as well as configuration `*.yaml` files can be passed to the `YOLO()` class to create a model instance in Python:

        ```python
        from ultralytics import YOLO

        # Load a COCO-pretrained YOLOv5nu model
        model = YOLO("yolov5nu.pt")

        # Display model information (optional)
        model.info()

        # Train the model on the COCO8 example dataset for 100 epochs
        results = model.train(data="coco8.yaml", epochs=100, imgsz=640)

        # Run inference with the YOLOv5nu model on the 'bus.jpg' image
        results = model("path/to/bus.jpg")
        ```

    === "CLI"

        CLI commands are available to directly run the models:

        ```bash
        # Load a COCO-pretrained YOLOv5nu model and train it on the COCO8 example dataset for 100 epochs
        yolo train model=yolov5nu.pt data=coco8.yaml epochs=100 imgsz=640

        # Load a COCO-pretrained YOLOv5nu model and run inference on the 'bus.jpg' image
        yolo predict model=yolov5nu.pt source=path/to/bus.jpg
        ```

## Citations and Acknowledgments

!!! tip "Ultralytics YOLOv5 Publication"

    Ultralytics has not published a formal research paper for YOLOv5 due to the rapidly evolving nature of the models. We focus on advancing the technology and making it easier to use, rather than producing static documentation. For the most up-to-date information on YOLO architecture, features, and usage, please refer to our [GitHub repository](https://github.com/ultralytics/ultralytics) and [documentation](../index.md).

If you use YOLOv5 or YOLOv5u in your research, please cite the Ultralytics YOLOv5 repository as follows:

!!! quote "Citation"

    === "BibTeX"

        ```bibtex
        @software{yolov5,
          title = {Ultralytics YOLOv5},
          author = {Glenn Jocher},
          year = {2020},
          version = {7.0},
          license = {AGPL-3.0},
          url = {https://github.com/ultralytics/yolov5},
          doi = {10.5281/zenodo.3908559},
          orcid = {0000-0001-5950-6979}
        }
        ```

Please note that YOLOv5 models are provided under [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) and [Enterprise](https://www.ultralytics.com/license) licenses.

## FAQ

### What is Ultralytics YOLOv5u and how does it differ from YOLOv5?

Ultralytics YOLOv5u is an [updated version of YOLOv5](#overview), integrating the anchor-free, objectness-free split head that enhances the [accuracy](https://www.ultralytics.com/glossary/accuracy)-speed tradeoff for real-time object detection tasks. Unlike the traditional YOLOv5, YOLOv5u adopts an anchor-free detection mechanism, making it more flexible and adaptive in diverse scenarios.

### How does the anchor-free Ultralytics head improve object detection performance in YOLOv5u?

The anchor-free Ultralytics head in YOLOv5u improves object detection performance by eliminating the dependency on predefined anchor boxes. This results in a more flexible and adaptive detection mechanism that can handle various object sizes and shapes with greater efficiency. This enhancement directly contributes to a balanced tradeoff between accuracy and speed, making YOLOv5u suitable for real-time applications. Learn more about its architecture in the [Key Features](#key-features) section.

### Can I use pretrained YOLOv5u models for different tasks and modes?

Yes. [Pretrained YOLOv5u models](#supported-tasks-and-modes) support [object detection](../tasks/detect.md) in the [Training](../modes/train.md), [Validation](../modes/val.md), [Inference](../modes/predict.md), and [Export](../modes/export.md) modes.

### How do the performance metrics of YOLOv5u models compare on different platforms?

The performance metrics of YOLOv5u models vary depending on the platform and hardware used. For example, the YOLOv5nu model achieves 34.3 [mAP](https://www.ultralytics.com/glossary/mean-average-precision-map) on the COCO dataset with a speed of 8.40 ms on EPYC 9655 (ONNX) and 0.341 ms on RTX PRO 6000 (TensorRT). Detailed metrics for every YOLOv5u model, including CPU and GPU latency, are in the [Performance Metrics](#performance-metrics) section.

### How can I train a YOLOv5u model using the Ultralytics Python API?

You can train a YOLOv5u model by loading a pretrained model and running the training command with your dataset. Here's a quick example:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a COCO-pretrained YOLOv5nu model
        model = YOLO("yolov5nu.pt")

        # Display model information (optional)
        model.info()

        # Train the model on the COCO8 example dataset for 100 epochs
        results = model.train(data="coco8.yaml", epochs=100, imgsz=640)
        ```

    === "CLI"

        ```bash
        # Load a COCO-pretrained YOLOv5nu model and train it on the COCO8 example dataset for 100 epochs
        yolo train model=yolov5nu.pt data=coco8.yaml epochs=100 imgsz=640
        ```

For more detailed instructions, visit the [Usage Examples](#usage-examples) section.

### What license does YOLOv5 use?

Ultralytics makes YOLOv5u available under AGPL-3.0. If you use the [YOLOv5u variant shown here](#usage-examples) in a product you keep closed-source, you need an Ultralytics Enterprise License. This applies unless you hold rights to use Ultralytics YOLO under a separate agreement with Ultralytics or one of its authorized licensees. The AGPL-3.0 route means open-sourcing your entire project under AGPL-3.0. The original [YOLOv5 repository](https://github.com/ultralytics/yolov5) is also AGPL-3.0 (GPL-3.0 before April 2023), with the same Enterprise License option. Use the [license checker for YOLOv5 projects](https://www.ultralytics.com/license#license-qualification-survey) for a recommendation on your use case.
