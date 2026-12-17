---
title: YOLOv10 NMS-Free Object Detection
comments: true
description: YOLOv10 from Tsinghua University brings NMS-free, real-time object detection via consistent dual assignments. See variants, COCO benchmarks, and usage.
keywords: YOLOv10, real-time object detection, NMS-free, deep learning, Tsinghua University, Ultralytics, machine learning, neural networks, performance optimization
---

# YOLOv10: Real-Time End-to-End Object Detection

YOLOv10, released in May 2024 and built on the [Ultralytics](https://www.ultralytics.com) [Python package](https://pypi.org/project/ultralytics/) by researchers at [Tsinghua University](https://www.tsinghua.edu.cn/en/), introduces a new approach to real-time object detection, addressing both the post-processing and model architecture deficiencies found in previous YOLO versions. By eliminating [non-maximum suppression (NMS)](https://www.ultralytics.com/glossary/non-maximum-suppression-nms) and optimizing various model components, YOLOv10 achieved strong performance with significantly reduced computational overhead at its time of release. Its NMS-free end-to-end design pioneered an approach that has been further developed in [YOLO26](yolo26.md).

![YOLOv10 consistent dual assignment for NMS-free training](https://cdn.ul.run/i/30223d6c475e7321eef4a313322d6d3a.avif)

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/_gRqR-miFPE"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> How to Train YOLOv10 on SKU-110k Dataset using Ultralytics | Retail Dataset
</p>

## Overview

Real-time [object detection](https://www.ultralytics.com/glossary/object-detection) aims to accurately predict object categories and positions in images with low latency. The YOLO series has been at the forefront of this research due to its balance between performance and efficiency. However, reliance on NMS and architectural inefficiencies have hindered optimal performance. YOLOv10 addresses these issues by introducing [consistent dual assignments](https://arxiv.org/abs/2405.14458) for NMS-free training and a holistic efficiency-accuracy driven model design strategy.

### Architecture

The architecture of YOLOv10 builds upon the strengths of previous YOLO models while introducing several key innovations. The model architecture consists of the following components:

1. **[Backbone](https://www.ultralytics.com/glossary/backbone)**: Responsible for [feature extraction](https://www.ultralytics.com/glossary/feature-extraction), the backbone in YOLOv10 uses an enhanced version of CSPNet (Cross Stage Partial Network) to improve gradient flow and reduce computational redundancy.
2. **Neck**: The neck is designed to aggregate features from different scales and passes them to the head. It includes PAN (Path Aggregation Network) layers for effective multiscale feature fusion.
3. **One-to-Many Head**: Generates multiple predictions per object during training to provide rich supervisory signals and improve learning accuracy.
4. **One-to-One Head**: Generates a single best prediction per object during inference to eliminate the need for NMS, thereby reducing latency and improving efficiency.

## Key Features

1. **NMS-Free Training**: Utilizes consistent dual assignments to eliminate the need for NMS, reducing [inference latency](https://www.ultralytics.com/glossary/inference-latency).
2. **Holistic Model Design**: Comprehensive optimization of various components from both efficiency and accuracy perspectives, including lightweight classification heads, spatial-channel decoupled downsampling, and rank-guided block design.
3. **Enhanced Model Capabilities**: Incorporates large-kernel [convolutions](https://www.ultralytics.com/glossary/convolution) and partial [self-attention](https://www.ultralytics.com/glossary/self-attention) modules to improve performance without significant computational cost.

## Model Variants

YOLOv10 comes in various model scales to cater to different application needs:

- **YOLOv10n**: Nano version for extremely resource-constrained environments.
- **YOLOv10s**: Small version balancing speed and accuracy.
- **YOLOv10m**: Medium version for general-purpose use.
- **YOLOv10b**: Balanced version with increased width for higher accuracy.
- **YOLOv10l**: Large version for higher accuracy at the cost of increased computational resources.
- **YOLOv10x**: Extra-large version for maximum accuracy and performance.

## Performance

<canvas id="modelComparisonChart" width="1024" height="400" active-models='["YOLOv10"]'></canvas>

At release, YOLOv10 outperformed previous YOLO versions and other state-of-the-art models in accuracy and efficiency. For example, YOLOv10s is 1.8x faster than [RT-DETR-R18](../models/rtdetr.md) with similar AP on the COCO dataset, and YOLOv10b has 46% less latency and 25% fewer parameters than [YOLOv9-C](../models/yolov9.md) with the same performance.

!!! tip "Performance"

    === "Detection (COCO)"

        Batch-one inference latency excludes preprocessing and external postprocessing. We used ONNX Runtime 1.32 FP32 on eight AMD EPYC 9655 cores and TensorRT 11.5 FP16 on an NVIDIA RTX PRO 6000. YOLOv10 uses its NMS-free head (`nms=False`).

        | Model         | Input Size | AP<sup>val</sup><sub>50-95</sub> | FLOPs (G) | EPYC 9655 ONNX (ms) | RTX PRO 6000 TensorRT (ms) |
        | ------------- | ---------- | -------------------------------- | --------- | ------------------: | -------------------------: |
        | [YOLOv10n][1] | 640        | 38.5                             | **6.7**   |                9.08 |                      0.433 |
        | [YOLOv10s][2] | 640        | 46.3                             | 21.6      |               17.32 |                      0.575 |
        | [YOLOv10m][3] | 640        | 51.1                             | 59.1      |               41.81 |                      0.952 |
        | [YOLOv10b][4] | 640        | 52.5                             | 92.0      |               64.40 |                      1.089 |
        | [YOLOv10l][5] | 640        | 53.2                             | 120.3     |               83.23 |                      1.303 |
        | [YOLOv10x][6] | 640        | **54.4**                         | 160.4     |              119.55 |                      1.705 |

## Methodology

### Consistent Dual Assignments for NMS-Free Training

YOLOv10 employs dual label assignments, combining one-to-many and one-to-one strategies during training to ensure rich supervision and efficient end-to-end deployment. Ultralytics prediction and validation default to the one-to-many head with NMS; set `nms=False` to select the [NMS-free head](../guides/end2end-detection.md). The consistent matching metric aligns the supervision between both strategies, enhancing the quality of predictions during [inference](../modes/predict.md).

### Holistic Efficiency-Accuracy Driven Model Design

#### Efficiency Enhancements

1. **Lightweight Classification Head**: Reduces the computational overhead of the classification head by using depth-wise separable convolutions.
2. **Spatial-Channel Decoupled Downsampling**: Decouples spatial reduction and channel modulation to minimize information loss and computational cost.
3. **Rank-Guided Block Design**: Adapts block design based on intrinsic stage redundancy, ensuring optimal parameter utilization.

#### Accuracy Enhancements

1. **Large-Kernel Convolution**: Enlarges the [receptive field](https://www.ultralytics.com/glossary/receptive-field) to enhance feature extraction capability.
2. **Partial Self-Attention (PSA)**: Incorporates self-attention modules to improve global representation learning with minimal overhead.

## Experiments and Results

YOLOv10 was evaluated on standard benchmarks such as [COCO](../datasets/detect/coco.md). At release, every variant improved the latency-accuracy trade-off compared to previous YOLO versions and other contemporary detectors.

## Comparisons

![YOLOv10 comparison with SOTA object detectors](https://cdn.ul.run/i/bf98c493b4881b21073e757a1199c54f.avif)

The original paper reports the following results under its own timing protocol.

- YOLOv10s / x are 1.8× / 1.3× faster than RT-DETR-R18 / R101 with similar accuracy
- YOLOv10b has 25% fewer parameters and 46% lower latency than YOLOv9-C at same accuracy
- YOLOv10l / x outperform [YOLOv8l / x](../models/yolov8.md) by 0.3 AP / 0.5 AP with 1.8× / 2.3× fewer parameters

!!! tip "Performance"

    === "Detection (COCO)"

        Accuracy and model complexity come from the [YOLOv10 paper](https://arxiv.org/pdf/2405.14458). Batch-one inference latency excludes preprocessing and external postprocessing. We used ONNX Runtime 1.32 FP32 on eight AMD EPYC 9655 cores and TensorRT 11.5 FP16 on an NVIDIA RTX PRO 6000.

        | Model             | Params<br><sup>(M)</sup> | FLOPs<br><sup>(G)</sup> | mAP<sup>val</sup><sub>50-95</sub> | EPYC 9655 ONNX (ms) | RTX PRO 6000 TensorRT (ms) |
        | ----------------- | ------------------------ | ----------------------- | --------------------------------- | ------------------: | -------------------------: |
        | YOLOv6-3.0-N      | 4.7                      | 11.4                    | 37.0                              |                6.94 |                      0.285 |
        | Gold-YOLO-N       | 5.6                      | 12.1                    | **39.6**                          |                8.04 |                      0.377 |
        | YOLOv8n           | 3.2                      | 8.7                     | 37.3                              |                9.54 |                      0.328 |
        | **[YOLOv10n][1]** | **2.3**                  | **6.7**                 | 38.5                              |                9.08 |                      0.433 |
        |                   |                          |                         |                                   |                     |                            |
        | YOLOv6-3.0-S      | 18.5                     | 45.3                    | 44.3                              |               24.38 |                      0.466 |
        | Gold-YOLO-S       | 21.5                     | 46.0                    | 45.4                              |               26.66 |                      0.607 |
        | YOLOv8s           | 11.2                     | 28.6                    | 44.9                              |               20.86 |                      0.492 |
        | **[YOLOv10s][2]** | **7.2**                  | **21.6**                | **46.3**                          |               17.32 |                      0.575 |
        |                   |                          |                         |                                   |                     |                            |
        | RT-DETR-R18       | 20.0                     | 60.0                    | 46.5                              |               45.50 |                      0.829 |
        | YOLOv6-3.0-M      | 34.9                     | 85.8                    | 49.1                              |               50.50 |                      0.844 |
        | Gold-YOLO-M       | 41.3                     | 87.5                    | 49.8                              |               54.61 |                      0.974 |
        | YOLOv8m           | 25.9                     | 78.9                    | 50.6                              |               52.42 |                      0.836 |
        | **[YOLOv10m][3]** | **15.4**                 | **59.1**                | **51.1**                          |               41.81 |                      0.952 |
        |                   |                          |                         |                                   |                     |                            |
        | YOLOv6-3.0-L      | 59.6                     | 150.7                   | 51.8                              |               88.72 |                      1.565 |
        | Gold-YOLO-L       | 75.1                     | 151.7                   | 51.8                              |               94.64 |                      1.757 |
        | YOLOv8l           | 43.7                     | 165.2                   | 52.9                              |              101.19 |                      1.295 |
        | RT-DETR-R50       | 42.0                     | 136.0                   | 53.1                              |               97.04 |                      1.476 |
        | **[YOLOv10l][5]** | **24.4**                 | **120.3**               | **53.2**                          |               83.23 |                      1.303 |
        |                   |                          |                         |                                   |                     |                            |
        | YOLOv8x           | 68.2                     | 257.8                   | 53.9                              |              164.01 |                      1.744 |
        | RT-DETR-R101      | 76.0                     | 259.0                   | 54.3                              |              163.30 |                      2.097 |
        | **[YOLOv10x][6]** | **29.5**                 | **160.4**               | **54.4**                          |              119.55 |                      1.705 |

        [1]: https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt
        [2]: https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10s.pt
        [3]: https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10m.pt
        [4]: https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10b.pt
        [5]: https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10l.pt
        [6]: https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10x.pt

_Params and FLOPs values are for the fused model after `model.fuse()`, which merges Conv and BatchNorm layers and removes the auxiliary one-to-many detection head. Pretrained checkpoints retain the full training architecture and may show higher counts._

## Usage Examples

Models can also be trained on cloud GPUs through [Ultralytics Platform](https://platform.ultralytics.com). To predict on new images with YOLOv10:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a pretrained YOLOv10n model
        model = YOLO("yolov10n.pt")

        # Perform object detection on an image
        results = model("image.jpg")

        # Display the results
        results[0].show()
        ```

    === "CLI"

        ```bash
        # Load a COCO-pretrained YOLOv10n model and run inference on the 'bus.jpg' image
        yolo detect predict model=yolov10n.pt source=path/to/bus.jpg
        ```

For training YOLOv10 on a custom dataset:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load YOLOv10n model from scratch
        model = YOLO("yolov10n.yaml")

        # Train the model
        model.train(data="coco8.yaml", epochs=100, imgsz=640)
        ```

    === "CLI"

        ```bash
        # Build a YOLOv10n model from scratch and train it on the COCO8 example dataset for 100 epochs
        yolo train model=yolov10n.yaml data=coco8.yaml epochs=100 imgsz=640

        # Build a YOLOv10n model from scratch and run inference on the 'bus.jpg' image
        yolo predict model=yolov10n.yaml source=path/to/bus.jpg
        ```

## Supported Tasks and Modes

The YOLOv10 model series offers a range of models, each optimized for [object detection](../tasks/detect.md). The variants cover a range of computational budgets and accuracy requirements.

| Model   | Filenames                                                                           | Tasks                                  | Training | Validation | Inference | Export |
| ------- | ----------------------------------------------------------------------------------- | -------------------------------------- | -------- | ---------- | --------- | ------ |
| YOLOv10 | `yolov10n.pt` `yolov10s.pt` `yolov10m.pt` `yolov10b.pt` `yolov10l.pt` `yolov10x.pt` | [Object Detection](../tasks/detect.md) | ✅       | ✅         | ✅        | ✅     |

## Exporting YOLOv10

Due to the new operations introduced with YOLOv10, not all export formats provided by Ultralytics are currently supported. The following table lists the formats that Ultralytics has successfully converted for YOLOv10. [Pull requests](../help/contributing.md) that add export support for additional formats are welcome.

| Export Format                                     | Export Support | Exported Model Inference | Notes                                                                                  |
| ------------------------------------------------- | -------------- | ------------------------ | -------------------------------------------------------------------------------------- |
| [TorchScript](../integrations/torchscript.md)     | ✅             | ✅                       | Standard [PyTorch](https://www.ultralytics.com/glossary/pytorch) model format.         |
| [ONNX](../integrations/onnx.md)                   | ✅             | ✅                       | Widely supported for deployment.                                                       |
| [OpenVINO](../integrations/openvino.md)           | ✅             | ✅                       | Optimized for Intel hardware.                                                          |
| [TensorRT](../integrations/tensorrt.md)           | ✅             | ✅                       | Optimized for NVIDIA GPUs.                                                             |
| [CoreML](../integrations/coreml.md)               | ✅             | ✅                       | Limited to Apple devices.                                                              |
| [TF SavedModel](../integrations/tf-savedmodel.md) | ✅             | ✅                       | [TensorFlow](https://www.ultralytics.com/glossary/tensorflow)'s standard model format. |
| [TF GraphDef](../integrations/tf-graphdef.md)     | ✅             | ✅                       | Legacy TensorFlow format.                                                              |
| [TF Edge TPU](../integrations/edge-tpu.md)        | ✅             | ✅                       | Specific to Google's Edge TPU devices.                                                 |
| [LiteRT](../integrations/litert.md)               | ✅             | ✅                       | Optimized for mobile, embedded, and browser (LiteRT.js).                               |
| [PaddlePaddle](../integrations/paddlepaddle.md)   | ✅             | ✅                       | Popular in China; less global support.                                                 |
| [NCNN](../integrations/ncnn.md)                   | ✅             | ✅                       | Optimized for mobile and embedded devices.                                             |

## Conclusion

At its release, YOLOv10 advanced real-time object detection by removing NMS post-processing and redesigning model components for both efficiency and accuracy. Its NMS-free approach pioneered end-to-end object detection in the YOLO family. [YOLO26](yolo26.md), the latest Ultralytics model, builds on this with improved performance and [NMS-free inference](https://www.ultralytics.com/blog/why-ultralytics-yolo26-removes-nms-and-how-that-changes-deployment).

## Citations and Acknowledgments

We would like to acknowledge the YOLOv10 authors from [Tsinghua University](https://www.tsinghua.edu.cn/en/) for their extensive research and significant contributions to the [Ultralytics](https://www.ultralytics.com) framework:

!!! quote "Citation"

    === "BibTeX"

        ```bibtex
        @inproceedings{wang2024yolov10,
          title={YOLOv10: Real-Time End-to-End Object Detection},
          author={Wang, Ao and Chen, Hui and Liu, Lihao and Chen, Kai and Lin, Zijia and Han, Jungong and Ding, Guiguang},
          booktitle={Advances in Neural Information Processing Systems},
          doi = {10.52202/079017-3429},
          url = {https://proceedings.neurips.cc/paper_files/paper/2024/file/c34ddd05eb089991f06f3c5dc36836e0-Paper-Conference.pdf},
          volume={37},
          pages={107984--108011},
          year={2024}
        }
        ```

For detailed implementation, architectural innovations, and experimental results, please refer to the YOLOv10 [research paper](https://arxiv.org/pdf/2405.14458) and [GitHub repository](https://github.com/THU-MIG/yolov10) by the Tsinghua University team.

## FAQ

### What is YOLOv10 and how does it differ from previous YOLO versions?

YOLOv10, developed by researchers at [Tsinghua University](https://www.tsinghua.edu.cn/en/), introduces several [key innovations](#overview) to real-time object detection. It eliminates the need for non-maximum suppression (NMS) by employing consistent dual assignments during training, and optimizes model components to reduce computational overhead.

### How can I get started with running inference using YOLOv10?

Run inference with the Ultralytics Python API or the [command line interface (CLI)](../usage/cli.md). Below are examples of predicting on new images with YOLOv10:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load the pretrained YOLOv10n model
        model = YOLO("yolov10n.pt")
        results = model("image.jpg")
        results[0].show()
        ```

    === "CLI"

        ```bash
        yolo detect predict model=yolov10n.pt source=path/to/image.jpg
        ```

For more usage examples, visit our [Usage Examples](#usage-examples) section.

### Which model variants does YOLOv10 offer and what are their use cases?

YOLOv10 offers several model variants to cater to different use cases:

- **YOLOv10n**: Suitable for extremely resource-constrained environments
- **YOLOv10s**: Balances speed and accuracy
- **YOLOv10m**: General-purpose use
- **YOLOv10b**: Higher accuracy with increased width
- **YOLOv10l**: High accuracy at the cost of computational resources
- **YOLOv10x**: Maximum accuracy and performance

Each variant is designed for different computational needs and accuracy requirements, making them versatile for a variety of applications. Explore the [Model Variants](#model-variants) section for more information.

### How does the NMS-free approach in YOLOv10 improve performance?

YOLOv10 trains with consistent dual assignments so that its one-to-one head produces a single best prediction per object, which removes the need for non-maximum suppression (NMS) at inference. Ultralytics prediction and validation default to the one-to-many head with NMS; set `nms=False` to select the NMS-free head and drop the NMS pass. For a detailed explanation, see the [Consistent Dual Assignments for NMS-Free Training](#consistent-dual-assignments-for-nms-free-training) section.

### Where can I find the export options for YOLOv10 models?

YOLOv10 supports several export formats, including TorchScript, ONNX, OpenVINO, and TensorRT. However, not all export formats provided by Ultralytics are currently supported for YOLOv10 due to its new operations. For details on the supported formats and instructions on exporting, visit the [Exporting YOLOv10](#exporting-yolov10) section.

### What are the performance benchmarks for YOLOv10 models?

At release, YOLOv10 outperformed previous YOLO versions and other state-of-the-art models in both accuracy and efficiency. For example, YOLOv10s is 1.8x faster than RT-DETR-R18 with a similar AP on the COCO dataset. YOLOv10b shows 46% less latency and 25% fewer parameters than YOLOv9-C with the same performance. Detailed benchmarks can be found in the [Comparisons](#comparisons) section.
