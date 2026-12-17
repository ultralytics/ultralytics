---
title: "Ultralytics YOLO Models and Supported Tasks"
comments: true
description: Explore the models supported by Ultralytics, from YOLO26 back to YOLOv3 plus SAM, RT-DETR, YOLO-World and YOLOE, with the tasks, modes and use cases of each.
keywords: Ultralytics, supported models, YOLO27, YOLO26, YOLO12, YOLO11, YOLOv10, YOLOv9, YOLOv8, YOLOv7, YOLOv6, YOLOv5, YOLOv4, YOLOv3, SAM3.1, SAM3, SAM2, SAM, MobileSAM, FastSAM, YOLO-NAS, RT-DETR, YOLO-World, YOLOE, object detection, image segmentation, semantic segmentation, depth estimation, classification, pose estimation, multi-object tracking
---

# Models Supported by Ultralytics

Choose a model by [task](../tasks/index.md), then compare latency and accuracy on your hardware.

<div class="grid cards" markdown>

- [YOLO26](yolo26.md)

    Start here for new projects across all seven tasks.

- [YOLO11](yolo11.md)

    Find weights and benchmarks for existing YOLO11 projects.

- [YOLOv8](yolov8.md)

    Match an older training run to its original architecture.

- [YOLO27 preview](yolo27.md)

    Review planned features and preliminary results. Weights are unavailable.

</div>

Each point represents one detector size. Higher points have better COCO mAP, and points farther left have lower GPU latency. [Compare models](../compare/index.md) to see CPU timings and individual results.

![COCO mAP versus GPU latency for YOLO26 and other detectors](https://raw.githubusercontent.com/ultralytics/assets/03e1deddede25a524cfe41d6c4b00a535dabbc30/docs/Ultralytics-YOLO26-Benchmark.jpg)

## Featured Models

For specialized workflows, try [SAM 3](sam-3.md) for promptable masks, [YOLOE](yoloe.md) or [YOLO-World](yolo-world.md) for open-vocabulary detection, or [RT-DETR](rtdetr.md) for a transformer detector.

!!! info "YOLO27 — Coming Soon"

    [YOLO27](yolo27.md) is undergoing final R&D for an anticipated launch in early 2027, with no set launch date. Preview its architecture, seven planned tasks, and preliminary benchmarks. Model weights and package support are not yet available; use YOLO26 for current projects.

The table lists released models and architecture references with their tasks, supported [train, val, predict and export](../modes/index.md) modes, and recommended use cases. [Track](../modes/track.md) is not listed separately: it runs on top of predict for Detect, Segment, Pose and OBB models, while SAM 2 and SAM 3 track through their own video predictors. [Benchmark](../modes/benchmark.md) is not listed either, because it wraps export and val across formats rather than adding support of its own.

| Model                           | Tasks                                                                                                                                                                                                          | Modes                       | Choose it for                                                                                                                                                                                    |
| ------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **[YOLO26](yolo26.md) 🚀 NEW**  | [Detect](../tasks/detect.md), [Segment](../tasks/segment.md), [Semantic](../tasks/semantic.md), [Depth](../tasks/depth.md), [Classify](../tasks/classify.md), [Pose](../tasks/pose.md), [OBB](../tasks/obb.md) | Train, Val, Predict, Export | New projects: optional NMS-free inference, edge-optimized deployment, and the widest task coverage                                                                                               |
| **[YOLO12](yolo12.md)**         | Detect, Segment, Classify, Pose, OBB                                                                                                                                                                           | Train, Val, Predict, Export | Benchmarking the attention-centric community release; pretrained weights cover detection only                                                                                                    |
| **[YOLO11](yolo11.md)**         | Detect, Segment, Classify, Pose, OBB                                                                                                                                                                           | Train, Val, Predict, Export | Stable production workloads, with pretrained checkpoints for every task it supports                                                                                                              |
| **[YOLOv10](yolov10.md)**       | Detect                                                                                                                                                                                                         | Train, Val, Predict, Export | NMS-free detection research from Tsinghua University                                                                                                                                             |
| **[YOLOv9](yolov9.md)**         | Detect, Segment                                                                                                                                                                                                | Train, Val, Predict, Export | Programmable Gradient Information (PGI), implemented on the Ultralytics [YOLOv5](yolov5.md) codebase                                                                                             |
| **[YOLOv8](yolov8.md)**         | Detect, Segment, Classify, Pose, OBB                                                                                                                                                                           | Train, Val, Predict, Export | Existing YOLOv8 pipelines and established third-party integrations                                                                                                                               |
| **[YOLOv7](yolov7.md)**         | Detect                                                                                                                                                                                                         | Predict                     | Running an upstream-trained YOLOv7 export: the package predicts from a compatible ONNX or TensorRT model, never from the native checkpoint                                                       |
| **[YOLOv6](yolov6.md)**         | Detect                                                                                                                                                                                                         | Train, Val, Predict, Export | Training [Meituan](https://www.meituan.com/)'s architecture from its YAML; Ultralytics hosts no YOLOv6 `.pt` checkpoints                                                                         |
| **[YOLOv5](yolov5.md)**         | Detect                                                                                                                                                                                                         | Train, Val, Predict, Export | Legacy Ultralytics projects; current releases load the updated YOLOv5u checkpoints                                                                                                               |
| **[YOLOv4](yolov4.md)**         | None                                                                                                                                                                                                           | None                        | Architecture reference only: Alexey Bochkovskiy's Darknet-native model is not supported by the package                                                                                           |
| **[YOLOv3](yolov3.md)**         | Detect                                                                                                                                                                                                         | Train, Val, Predict, Export | Legacy projects on Joseph Redmon's original architecture; current releases load the updated YOLOv3u checkpoints                                                                                  |
| **[SAM 3](sam-3.md) 🚀 NEW**    | Segment                                                                                                                                                                                                        | Predict                     | Meta's promptable concept segmentation in images and video, from text or image exemplars; `sam3.pt` and SAM 3.1 `sam3.1_multiplex.pt` (images) require access approval on Hugging Face           |
| **[SAM 2](sam-2.md)**           | Segment                                                                                                                                                                                                        | Predict                     | Meta's promptable segmentation, tracking objects across video frames                                                                                                                             |
| **[SAM](sam.md)**               | Segment                                                                                                                                                                                                        | Predict                     | Meta's original promptable segmentation, including auto-annotation                                                                                                                               |
| **[MobileSAM](mobile-sam.md)**  | Segment                                                                                                                                                                                                        | Predict                     | Promptable segmentation on mobile and other resource-constrained devices (Kyung Hee University)                                                                                                  |
| **[FastSAM](fast-sam.md)**      | Segment                                                                                                                                                                                                        | Val, Predict, Export        | CNN-based promptable segmentation when SAM latency is the bottleneck (Chinese Academy of Sciences)                                                                                               |
| **[YOLO-NAS](yolo-nas.md)**     | Detect                                                                                                                                                                                                         | Val, Predict, Export        | Deci's [NAS](https://www.ultralytics.com/glossary/neural-architecture-search-nas)-optimized detectors, kept for inference and export; Deci no longer maintains them after the NVIDIA acquisition |
| **[RT-DETR](rtdetr.md)**        | Detect                                                                                                                                                                                                         | Train, Val, Predict, Export | Baidu's real-time DETR detector: a convolutional backbone with a hybrid [transformer](https://www.ultralytics.com/glossary/transformer) encoder                                                  |
| **[YOLO-World](yolo-world.md)** | Detect                                                                                                                                                                                                         | Train, Val, Predict, Export | Open-vocabulary detection from text prompts (Tencent AI Lab); export requires the `-worldv2` checkpoints                                                                                         |
| **[YOLOE](yoloe.md)**           | Detect, Segment                                                                                                                                                                                                | Train, Val, Predict, Export | Open-vocabulary detection and segmentation with text, visual, or prompt-free inference                                                                                                           |

!!! tip "Large Language Models"

    Ultralytics also ships [LLM](llm.md), an OpenAI-compatible interface to large language and [vision language models](https://www.ultralytics.com/glossary/vision-language-model-vlm) for text and image understanding. It has no tasks or modes of its own, so it is not in the table above, but it pairs with any YOLO pipeline and runs against OpenAI and other cloud providers or a fully local on-prem server.

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/MWq1UxqTClU?si=nHAW-lYDzrz68jR0"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> Run Ultralytics YOLO models in just a few lines of code.
</p>

## Getting Started: Usage Examples

The examples below show simple YOLO [training](../modes/train.md) and [inference](../modes/predict.md).

The example below uses the COCO-pretrained [YOLO26n](https://platform.ultralytics.com/ultralytics/yolo26/yolo26n) model for [object detection](https://www.ultralytics.com/glossary/object-detection) and trains it on the [COCO8](https://platform.ultralytics.com/ultralytics/datasets/coco8) example dataset. The same API applies to the Segment, Semantic, Depth, Classify, Pose and OBB tasks listed above.

!!! example

    === "Python"

        [PyTorch](https://www.ultralytics.com/glossary/pytorch) pretrained `*.pt` models can be passed to the `YOLO()`, `SAM()`, `NAS()` and `RTDETR()` classes to create a model instance in Python (`YOLO()` and `RTDETR()` also accept `*.yaml` configuration files):

        ```python
        from ultralytics import YOLO

        # Load a COCO-pretrained YOLO26n model
        model = YOLO("yolo26n.pt")

        # Display model information (optional)
        model.info()

        # Train the model on the COCO8 example dataset for 100 epochs
        results = model.train(data="coco8.yaml", epochs=100, imgsz=640)

        # Run inference with the YOLO26n model on the 'bus.jpg' image
        results = model("path/to/bus.jpg")
        ```

    === "CLI"

        CLI commands are available to directly run the models:

        ```bash
        # Load a COCO-pretrained YOLO26n model and train it on the COCO8 example dataset for 100 epochs
        yolo train model=yolo26n.pt data=coco8.yaml epochs=100 imgsz=640

        # Load a COCO-pretrained YOLO26n model and run inference on the 'bus.jpg' image
        yolo predict model=yolo26n.pt source=path/to/bus.jpg
        ```

## Contributing New Models

Ultralytics welcomes new model contributions. To add a model:

1. **Fork the Repository**: Start by forking the [Ultralytics GitHub repository](https://github.com/ultralytics/ultralytics).

2. **Clone Your Fork**: Clone your fork to your local machine and create a new branch to work on.

3. **Implement Your Model**: Add your model following the coding standards and guidelines provided in our [Contributing Guide](../help/contributing.md).

4. **Test Thoroughly**: Test your model both in isolation and as part of the full pipeline.

5. **Create a Pull Request**: Once you're satisfied with your model, create a pull request to the main repository for review.

6. **Code Review & Merging**: After review, if your model meets our criteria, it will be merged into the main repository.

## FAQ

### What is the latest Ultralytics YOLO model?

The latest released Ultralytics YOLO model is [YOLO26](yolo26.md), released in January 2026. YOLO26 features optional NMS-free end-to-end inference, optimized edge deployment, and supports detection, instance segmentation, semantic segmentation, depth estimation, classification, pose estimation, and OBB, plus open-vocabulary versions. For stable production workloads, both YOLO26 and [YOLO11](yolo11.md) are [recommended choices](https://www.ultralytics.com/blog/ultralytics-yolo26-vs-yolo11-vs-yolov8-which-one-should-you-use).

[YOLO27](yolo27.md) is the upcoming family, currently in final R&D. It is not yet available and has no set launch date.

### How can I train a YOLO model on custom data?

Train a YOLO model on custom data with a few lines of Python or a single CLI command:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a YOLO model
        model = YOLO("yolo26n.pt")  # or any other YOLO model

        # Train the model on custom dataset
        results = model.train(data="custom_data.yaml", epochs=100, imgsz=640)
        ```

    === "CLI"

        ```bash
        yolo train model=yolo26n.pt data='custom_data.yaml' epochs=100 imgsz=640
        ```

For more detailed instructions, visit the [Train](../modes/train.md) documentation page.

### Which YOLO versions are supported by Ultralytics?

Ultralytics natively supports YOLOv3, YOLOv5, YOLOv6, YOLOv8, YOLOv9, YOLOv10, YOLO11, YOLO12, and YOLO26, along with the SAM family (SAM 3, SAM 2, SAM, MobileSAM and FastSAM), YOLO-NAS, RT-DETR, YOLO-World, and YOLOE. The package publishes no weights or YAMLs for YOLOv4 or YOLOv7: YOLOv4 is documented as an architecture reference only, while YOLOv7 runs as an exported ONNX or TensorRT model. See [Featured Models](#featured-models) for the tasks and modes available for each.

### Why should I use Ultralytics Platform for machine learning projects?

[Ultralytics Platform](../platform/index.md) is a no-code, end-to-end environment for annotating datasets and training, deploying, and managing YOLO [machine learning](https://www.ultralytics.com/glossary/machine-learning-ml) models. It offers [cloud training](../platform/train/cloud-training.md), dataset management, and an interface that suits both beginners and experienced developers.

### What types of tasks can Ultralytics YOLO models perform?

Ultralytics YOLO models can perform [tasks](../tasks/index.md) including object detection, instance segmentation, semantic segmentation, depth estimation, classification, pose estimation, and oriented object detection (OBB). The latest model, YOLO26, supports all seven tasks plus open-vocabulary detection.

### Which license applies to Ultralytics YOLO models?

Ultralytics makes [YOLOv5u](yolov5.md), [YOLOv8](yolov8.md), [YOLO11](yolo11.md) and [YOLO26](yolo26.md) available under AGPL-3.0. If you choose one of these AGPL-3.0 models for a project you plan to keep closed-source, you need an Ultralytics Enterprise License. This applies unless you hold rights to use Ultralytics YOLO under a separate agreement with Ultralytics or one of its authorized licensees. The AGPL-3.0 route means open-sourcing your entire project under AGPL-3.0. The [license checker for Ultralytics YOLO models](https://www.ultralytics.com/license#license-qualification-survey) recommends a license for your use case in a few questions. For a full walkthrough of internal tools, SaaS and embedded use, read [Is YOLO free for commercial use?](https://www.ultralytics.com/blog/is-yolo-free-for-commercial-use).
