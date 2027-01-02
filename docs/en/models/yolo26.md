---
title: "YOLO26 Models, Benchmarks and Usage Examples"
comments: true
description: Ultralytics YOLO26 is a real-time model family with optional NMS-free inference for detection, segmentation, depth, classification, pose and OBB.
keywords: YOLO26, Ultralytics YOLO, object detection, end-to-end NMS-free, YOLOE-26, open-vocabulary detection, computer vision, MuSGD, semantic segmentation, depth estimation, edge AI, real-time inference
---

# Ultralytics YOLO26

Start with `yolo26n.pt` for detection. [Choose weights by task](#supported-tasks-and-modes), [compare benchmarks](#performance-metrics), or [try open-vocabulary detection](yoloe.md).

## Overview

[Ultralytics](https://www.ultralytics.com) YOLO26 is a unified family of real-time vision models described in the [Ultralytics YOLO26 paper](https://arxiv.org/abs/2606.03748). It introduces native [end-to-end inference](../guides/end2end-detection.md), a lighter detection head, an updated training recipe, and task-specific heads for detection, segmentation, classification, pose estimation, and oriented detection.

On RTX PRO 6000, YOLO26 reaches **40.9–57.5 COCO mAP** at **0.447–1.859 ms** with the default head (excluding NMS) and **40.1–56.9 mAP** at **0.511–1.937 ms** with the NMS-free head. YOLO26n has **37% lower CPU latency** than YOLO11n on 8 EPYC 9655 cores.

See the [unreleased YOLO27 preview](yolo27.md) for planned architecture, tasks, and preliminary benchmarks.

!!! example "Quickstart"

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n.pt")  # load a pretrained YOLO26n model
        results = model("https://ultralytics.com/images/bus.jpg")  # run inference
        ```

    === "CLI"

        ```bash
        yolo predict model=yolo26n.pt source=https://ultralytics.com/images/bus.jpg
        ```

![YOLO26 accuracy vs CPU latency on AMD EPYC 9655](https://raw.githubusercontent.com/ultralytics/assets/58d157eb23a8b0e12a5935a401e595f64be84f84/yolo/performance-cpu.png)

![YOLO26 accuracy vs GPU latency on NVIDIA RTX PRO 6000](https://raw.githubusercontent.com/ultralytics/assets/58d157eb23a8b0e12a5935a401e595f64be84f84/docs/Ultralytics-YOLO26-Benchmark.jpg)

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/7lZa3Yi2kbo"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> How to Train a YOLO26 model on Your Custom Dataset in <a href="https://colab.research.google.com/github/ultralytics/ultralytics/blob/main/examples/tutorial.ipynb" target="_blank">Google Colab</a>.
</p>

!!! tip "Try on Ultralytics Platform"

    Explore and run YOLO26 models directly on [Ultralytics Platform](https://platform.ultralytics.com/ultralytics/yolo26).

<platform-predict src="https://platform.ultralytics.com/ultralytics/yolo26/yolo26n"></platform-predict>

The YOLO26 model family is built around four design areas:

- **Native end-to-end inference:** The optional one-to-one detection head produces predictions without [non-maximum suppression (NMS)](https://www.ultralytics.com/glossary/non-maximum-suppression-nms), simplifying deployment and reducing post-processing.
- **Lighter box regression:** YOLO26 removes Distribution Focal Loss (DFL), reducing detection-head complexity while preserving an unconstrained regression range.
- **Training recipe updates:** The [training pipeline](https://www.ultralytics.com/blog/how-ultralytics-yolo26-trains-smarter-with-progloss-stal-and-musgd) combines **MuSGD** (a hybrid Muon + SGD optimizer), **Progressive Loss**, and **STAL** (Small-Target-Aware Label Assignment) to improve optimization, shift supervision toward the inference-time head, and maintain positive label coverage for small objects. The full hyperparameters behind the released checkpoints are documented in the [YOLO26 Training Recipe guide](../guides/yolo26-training-recipe.md).
- **Task-specific heads and losses:** YOLO26 adds targeted designs for instance segmentation, semantic segmentation variants, pose estimation, and oriented detection while keeping a single model pipeline across tasks.

Together, these updates improve the accuracy-latency tradeoff across model scales and deployment targets.

## Key Features

- **DFL-Free Regression**
  YOLO26 removes Distribution Focal Loss (DFL), reducing detection-head complexity and simplifying export.

- **End-to-End NMS-Free Inference**
  YOLO26 supports **native end-to-end** inference with `nms=False`, producing predictions without a separate NMS pass. The default one-to-many path uses NMS for accuracy.

- **Progressive Loss + STAL**
  Progressive Loss shifts training emphasis toward the inference-time head, while STAL improves positive label coverage for small objects.

- **MuSGD Optimizer**
  A hybrid optimizer that combines [SGD](https://docs.pytorch.org/docs/stable/generated/torch.optim.SGD.html) with [Muon](https://arxiv.org/abs/2502.16982), adapting optimization ideas from large language model training to computer vision.

- **Efficient Deployment**
  The simplified head and optional NMS-free path reduce inference overhead across export targets and hardware profiles, including the paper's reported CPU ONNX speedup for YOLO26n versus YOLO11n.

- **Instance Segmentation Enhancements**
  Introduces semantic segmentation loss to improve model convergence and an upgraded proto module that uses multi-scale information for better mask quality. The paper reports gains over YOLO11 of up to +2.5 box AP and +3.7 mask AP on COCO instance segmentation.

- **Precision Pose Estimation**
  Integrates [Residual Log-Likelihood Estimation](https://arxiv.org/abs/2107.11291) (RLE) for more accurate keypoint localization and optimizes the decoding process for increased inference speed. The paper reports up to +7.2 AP over YOLO11 on COCO pose estimation.

- **Refined OBB Decoding**
  Introduces a specialized angle loss to improve detection accuracy for square-shaped objects and optimizes OBB decoding to resolve boundary discontinuity issues. The paper reports up to +3.4 mAP over YOLO11 on DOTA-v1.0 oriented detection.

![COCO mAP versus GPU latency for NMS-free detectors](https://raw.githubusercontent.com/ultralytics/assets/58d157eb23a8b0e12a5935a401e595f64be84f84/docs/Ultralytics-YOLO26-Benchmark-E2E.jpg)

## Supported Tasks and Modes

YOLO26 supports the standard Ultralytics task set across five model scales:

| Model        | Filenames                                                                                      | Task                                          | Training | Validation | Inference | Export |
| ------------ | ---------------------------------------------------------------------------------------------- | --------------------------------------------- | -------- | ---------- | --------- | ------ |
| YOLO26       | `yolo26n.pt` `yolo26s.pt` `yolo26m.pt` `yolo26l.pt` `yolo26x.pt`                               | [Detection](../tasks/detect.md)               | ✅       | ✅         | ✅        | ✅     |
| YOLO26-seg   | `yolo26n-seg.pt` `yolo26s-seg.pt` `yolo26m-seg.pt` `yolo26l-seg.pt` `yolo26x-seg.pt`           | [Instance Segmentation](../tasks/segment.md)  | ✅       | ✅         | ✅        | ✅     |
| YOLO26-sem   | `yolo26n-sem.pt` `yolo26s-sem.pt` `yolo26m-sem.pt` `yolo26l-sem.pt` `yolo26x-sem.pt`           | [Semantic Segmentation](../tasks/semantic.md) | ✅       | ✅         | ✅        | ✅     |
| YOLO26-depth | `yolo26n-depth.pt` `yolo26s-depth.pt` `yolo26m-depth.pt` `yolo26l-depth.pt` `yolo26x-depth.pt` | [Depth Estimation](../tasks/depth.md)         | ✅       | ✅         | ✅        | ✅     |
| YOLO26-cls   | `yolo26n-cls.pt` `yolo26s-cls.pt` `yolo26m-cls.pt` `yolo26l-cls.pt` `yolo26x-cls.pt`           | [Classification](../tasks/classify.md)        | ✅       | ✅         | ✅        | ✅     |
| YOLO26-pose  | `yolo26n-pose.pt` `yolo26s-pose.pt` `yolo26m-pose.pt` `yolo26l-pose.pt` `yolo26x-pose.pt`      | [Pose/Keypoints](../tasks/pose.md)            | ✅       | ✅         | ✅        | ✅     |
| YOLO26-obb   | `yolo26n-obb.pt` `yolo26s-obb.pt` `yolo26m-obb.pt` `yolo26l-obb.pt` `yolo26x-obb.pt`           | [Oriented Detection](../tasks/obb.md)         | ✅       | ✅         | ✅        | ✅     |

This unified framework covers real-time detection, instance segmentation, semantic segmentation, monocular depth estimation, classification, pose estimation, and oriented object detection with training, validation, inference, and export support. To read text in photos or parse full documents into tables, formulas, and Markdown, use the [YOLO26-OCR models](../guides/ocr.md), which support inference and export only.

!!! note "Architecture-only variants"

    [`yolo26-p2.yaml`](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/26/yolo26-p2.yaml) and [`yolo26-p6.yaml`](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/26/yolo26-p6.yaml) add a P2 (small-object) or P6 (large-input) detection head and are shipped as YAML architectures only. No scale-specific `yolo26*-p2.pt` or `yolo26*-p6.pt` weights are released. Instantiate a scaled config from YAML (for example, `YOLO("yolo26n-p6.yaml")`) and train or fine-tune it as needed; [Train a YOLO26 P2 Model from Pretrained Weights](../guides/model-yaml-config.md#train-a-yolo26-p2-model-from-pretrained-weights) shows how to start from `yolo26n.pt` and check that the P2 output is there.

## Performance Metrics

<benchmark-chart models="YOLO26"></benchmark-chart>

!!! tip "Performance"

    === "Detection (COCO)"

        See [Detection Docs](../tasks/detect.md) for usage examples with these models trained on [COCO](../datasets/detect/coco.md), which include 80 pretrained classes.

        --8<-- "docs/macros/yolo-det-perf.md"

    === "Segmentation (COCO)"

        See [Segmentation Docs](../tasks/segment.md) for usage examples with these models trained on [COCO](../datasets/segment/coco.md), which include 80 pretrained classes.

        --8<-- "docs/macros/yolo-seg-perf.md"

    === "Semantic Segmentation (Cityscapes)"

        See [Semantic Segmentation Docs](../tasks/semantic.md) for usage examples with these models trained on [Cityscapes](../datasets/semantic/cityscapes.md), which include 19 pretrained classes.

        --8<-- "docs/macros/yolo-semantic-perf.md"

    === "Depth Estimation (NYU Depth V2)"

        See [Depth Estimation Docs](../tasks/depth.md) for usage examples with these models pretrained on a broad multi-dataset mix and evaluated on [NYU Depth V2](../datasets/depth/nyu-depth-v2.md).

        --8<-- "docs/macros/yolo-depth-perf.md"

    === "Classification (ImageNet)"

        See [Classification Docs](../tasks/classify.md) for usage examples with these models trained on [ImageNet](../datasets/classify/imagenet.md), which include 1000 pretrained classes.

        --8<-- "docs/macros/yolo-cls-perf.md"

    === "Pose (COCO)"

        See [Pose Estimation Docs](../tasks/pose.md) for usage examples with these models trained on [COCO](../datasets/pose/coco.md), which include 1 pretrained class, 'person'.

        --8<-- "docs/macros/yolo-pose-perf.md"

    === "OBB (DOTAv1)"

        See [Oriented Detection Docs](../tasks/obb.md) for usage examples with these models trained on [DOTAv1](../datasets/obb/dota-v2.md#dota-v10), which include 15 pretrained classes.

        --8<-- "docs/macros/yolo-obb-perf.md"

Latency is the average time per image. The ± value shows how much it varies between runs (one standard deviation, 1σ). We timed one image at a time after warmup, excluding preprocessing and external postprocessing such as NMS. CPU tests use ONNX Runtime 1.32 FP32 on eight AMD EPYC 9655 cores. GPU tests use TensorRT 11.5 FP16 on an NVIDIA RTX PRO 6000. Each static input shape uses 30 warmup runs followed by 100 CPU or 1,500 GPU runs. We discard outliers beyond two standard deviations over five CPU or three GPU passes. The software stack uses Ultralytics 8.4.244, Python 3.14.10, PyTorch 2.16, CUDA 13.5 and ONNX 1.21.

The OBB scores are multiscale results on the DOTAv1 test set from the NMS-free head (`nms=False`), scored by the [DOTA evaluation server](https://captain-whu.github.io/DOTA/evaluation.html).

_Params and FLOPs values are for the fused model after Conv/BatchNorm folding and removal of the unused detection branch. Latency uses the default head unless marked NMS-free (`nms=False`). Pretrained checkpoints retain the full training architecture and may show higher counts._

## Usage Examples

This section provides simple YOLO26 [training](../modes/train.md) and [inference](../modes/predict.md) examples.

The example below trains a YOLO26 [Detect](../tasks/detect.md) model for [object detection](https://www.ultralytics.com/glossary/object-detection) on the [COCO8](https://platform.ultralytics.com/ultralytics/datasets/coco8) example dataset.

!!! example

    === "Python"

        [PyTorch](https://www.ultralytics.com/glossary/pytorch) pretrained `*.pt` models as well as configuration `*.yaml` files can be passed to the `YOLO()` class to create a model instance in Python:

        ```python
        from ultralytics import YOLO

        # Load a COCO-pretrained YOLO26n model
        model = YOLO("yolo26n.pt")

        # Run inference with the YOLO26n model on the 'bus.jpg' image
        results = model("https://ultralytics.com/images/bus.jpg")

        # Train the model on the COCO8 example dataset for 100 epochs
        results = model.train(data="coco8.yaml", epochs=100, imgsz=640)
        ```

    === "CLI"

        CLI commands are available to directly run the models:

        ```bash
        # Load a COCO-pretrained YOLO26n model and run inference on the 'bus.jpg' image
        yolo predict model=yolo26n.pt source=https://ultralytics.com/images/bus.jpg

        # Load a COCO-pretrained YOLO26n model and train it on the COCO8 example dataset for 100 epochs
        yolo train model=yolo26n.pt data=coco8.yaml epochs=100 imgsz=640
        ```

!!! note "Dual-Head Architecture"

    YOLO26 detection models use a **dual-head architecture** that provides flexibility for different deployment scenarios:

    - **One-to-Many Head (Default)**: Generates traditional YOLO outputs requiring NMS post-processing, outputting `(N, nc + 4, 8400)` where `nc` is the number of classes. This head typically achieves slightly higher accuracy at the cost of additional processing.
    - **One-to-One Head (`nms=False`)**: Produces end-to-end predictions without NMS, outputting `(N, 1000, 6)` with a maximum of 1000 detections per image. This head is optimized for fast inference and simplified deployment.

    You can switch between heads during export, prediction, or validation:

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n.pt")

        # Use one-to-many head (default, Ultralytics applies NMS)
        results = model.predict("image.jpg")  # inference
        metrics = model.val(data="coco.yaml")  # validation
        model.export(format="onnx")  # export

        # Opt into the NMS-free one-to-one head
        results = model.predict("image.jpg", nms=False)  # inference
        metrics = model.val(data="coco.yaml", nms=False)  # validation
        model.export(format="onnx", nms=False)  # export
        ```

    === "CLI"

        ```bash
        # Use one-to-many head (default, Ultralytics applies NMS)
        yolo predict model=yolo26n.pt source=image.jpg
        yolo val model=yolo26n.pt data=coco.yaml
        yolo export model=yolo26n.pt format=onnx

        # Opt into the NMS-free one-to-one head
        yolo predict model=yolo26n.pt source=image.jpg nms=False
        yolo val model=yolo26n.pt data=coco.yaml nms=False
        yolo export model=yolo26n.pt format=onnx nms=False
        ```

    Prediction and validation default to the one-to-many head for accuracy. Use `nms=False` for NMS-free inference, or `nms=True` to embed NMS in a supported export. Both heads are trained regardless of this choice. See the [End-to-End Detection guide](../guides/end2end-detection.md) for output formats and export compatibility.

## YOLOE-26: Open-Vocabulary Detection and Segmentation

YOLO26 also powers YOLOE-26, an open-vocabulary variant that detects and segments object categories from **text prompts**, **visual prompts**, or a **prompt-free mode** instead of a fixed class list learned at training time. YOLOE-26 keeps YOLO26's optional NMS-free end-to-end (e2e) head, so open-vocabulary inference stays fast enough for dynamic environments where target categories change over time. YOLOE-26x reaches **40.6 AP** on [LVIS](../datasets/detect/lvis.md) minival under text prompting, **38.5 AP** under visual prompting and **31.1 AP** prompt-free — the paper's Non-E2E figures, which its end-to-end head trails by 1.1, 2.3 and 1.2 AP.

See the **[YOLOE documentation](yoloe.md)** for per-scale performance tables, prompt-free variants, and full usage examples.

## Citations and Acknowledgments

For a complete technical description of the YOLO26 architecture, training recipe, task heads, and YOLOE-26 open-vocabulary extension, read [Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models](https://arxiv.org/abs/2606.03748). If you use YOLO26 in your research, please cite:

!!! quote "Citation"

    === "BibTeX"

        ```bibtex
        @misc{jocher2026ultralyticsyolo26unifiedrealtime,
          title = {Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models},
          author = {Glenn Jocher and Jing Qiu and Mengyu Liu and Shuai Lyu and Fatih Cagatay Akyon and Muhammet Esat Kalfaoglu},
          year = {2026},
          eprint = {2606.03748},
          archivePrefix = {arXiv},
          primaryClass = {cs.CV},
          doi = {10.48550/arXiv.2606.03748},
          url = {https://arxiv.org/abs/2606.03748},
        }
        ```

YOLO26 code, models, and documentation are available in the [Ultralytics GitHub repository](https://github.com/ultralytics/ultralytics) and [Ultralytics Docs](../index.md) under [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) and [Enterprise](https://www.ultralytics.com/license) licenses.

## FAQ

### Which YOLO26 weights should I use for segmentation?

Load `yolo26n-seg.pt` for [instance segmentation](../tasks/segment.md). The detection checkpoint `yolo26n.pt` returns boxes. See [supported tasks and modes](#supported-tasks-and-modes) for other sizes.

### What are the key improvements in YOLO26?

- **DFL-free regression**: Simplifies the detection head and export path
- **End-to-end NMS-free inference**: Supports NMS-free inference with `nms=False`
- **Progressive Loss + STAL**: Improves training alignment and small-object label coverage
- **MuSGD optimizer**: Combines SGD with Muon-inspired optimization for stable training
- **Task-specific heads and losses**: Improves segmentation, pose, and oriented detection support

### What tasks does YOLO26 support?

YOLO26 is a **unified model family**, providing end-to-end support for multiple computer vision tasks:

- [Object Detection](../tasks/detect.md)
- [Instance Segmentation](../tasks/segment.md)
- [Semantic Segmentation](../tasks/semantic.md)
- [Monocular Depth Estimation](../tasks/depth.md)
- [Image Classification](../tasks/classify.md)
- [Pose Estimation](../tasks/pose.md)
- [Oriented Object Detection (OBB)](../tasks/obb.md)

Each size variant (n, s, m, l, x) supports all tasks, plus open-vocabulary versions via [YOLOE-26](yoloe.md).

### Why is YOLO26 efficient for deployment?

YOLO26 improves deployment efficiency with:

- Optional native end-to-end inference without NMS (`nms=False`)
- DFL-free regression and a lighter detection head
- Fused-model export that removes training-only auxiliary components
- 37% lower CPU latency for YOLO26n than YOLO11n on AMD EPYC 9655
- Flexible export formats including TensorRT, ONNX, CoreML, LiteRT, and OpenVINO
- [Quantization-aware training](../guides/quantization-aware-training.md) with `quantize=8` to preserve accuracy in INT8 ONNX and TensorRT exports

### How do I get started with YOLO26?

YOLO26 models are available for download through the `ultralytics` package. Install or update the package and load a model:

```python
from ultralytics import YOLO

# Load a pretrained YOLO26 nano model
model = YOLO("yolo26n.pt")

# Run inference on an image
results = model("image.jpg")
```

See the [Usage Examples](#usage-examples) section for training, validation, and export instructions.

### What license does YOLO26 use?

YOLO26 code and models are available under AGPL-3.0 and the Ultralytics Enterprise License, and YOLO26 models you train on your own dataset are AGPL-3.0 by default. If you use YOLO26 in a closed-source product or a private internal tool, including as an [exported model](../modes/export.md), you need an Ultralytics Enterprise License. This applies unless you hold rights to use Ultralytics YOLO under a separate agreement with Ultralytics or one of its authorized licensees. The AGPL-3.0 route means open-sourcing your entire project under AGPL-3.0. Use the [license checker for YOLO26 projects](https://www.ultralytics.com/license#license-qualification-survey) to get a recommendation, or [request an Enterprise License](https://www.ultralytics.com/license#license-form). For a full walkthrough of internal tools, SaaS and embedded use, read [Is YOLO free for commercial use?](https://www.ultralytics.com/blog/is-yolo-free-for-commercial-use).
