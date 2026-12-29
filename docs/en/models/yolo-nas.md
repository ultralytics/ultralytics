---
title: YOLO-NAS Object Detection
comments: true
description: YOLO-NAS is Deci AI's object detector designed with Neural Architecture Search. Ultralytics 8.4.265 is the last version that runs it. See how, and what to use instead.
keywords: YOLO-NAS, Deci AI, object detection, deep learning, Neural Architecture Search, Ultralytics, Python API, YOLO model, SuperGradients, pretrained models, quantization, AutoNAC
---

# YOLO-NAS

!!! info "YOLO-NAS support ended with Ultralytics 8.4.265"

    NVIDIA acquired [Deci](https://www.linkedin.com/company/deciai/), the creator of YOLO-NAS, in 2024, and the `super-gradients` package that the models need has had no release since April 2024. Newer `ultralytics` versions no longer include YOLO-NAS.

    - **Starting a new project?** Use [YOLO26](yolo26.md). It is [more accurate and faster](#pretrained-models) than YOLO-NAS at every size, and you can train it on your own data.
    - **Still running YOLO-NAS?** [Install Ultralytics 8.4.265](#run-yolo-nas-with-an-older-version) in a Python 3.10 environment.
    - **Using an exported model?** ONNX and TorchScript files exported with 8.4.265 also run in newer versions, with `YOLO("yolo_nas_s.onnx")`.

## Overview

Developed by Deci AI, YOLO-NAS is an [object detection](https://www.ultralytics.com/glossary/object-detection) model produced by [Neural Architecture Search](https://www.ultralytics.com/glossary/neural-architecture-search-nas) and designed to address limitations of earlier YOLO models. It improves [quantization](https://www.ultralytics.com/glossary/model-quantization) support and [accuracy](https://www.ultralytics.com/glossary/accuracy)-latency trade-offs.

![YOLO-NAS model accuracy comparison on COCO benchmark](https://cdn.ul.run/i/cbd2b1eab2314cd7b7107a5bbdcc829b.avif) **Overview of YOLO-NAS.** YOLO-NAS uses quantization-aware blocks and selective quantization to preserve accuracy after quantization. When converted to its INT8 quantized version, the model loses little accuracy, an improvement over earlier YOLO models.

### Key Features

- **Quantization-Friendly Basic Block:** YOLO-NAS introduces a new basic block that is friendly to quantization, addressing one of the significant limitations of previous YOLO models.
- **Advanced Training and Quantization:** YOLO-NAS uses advanced training schemes and [post-training quantization](https://www.ultralytics.com/blog/pruning-and-quantization-in-computer-vision-a-quick-guide) to improve performance.
- **AutoNAC Optimization and Pre-training:** YOLO-NAS uses AutoNAC optimization and is pretrained on datasets such as [COCO](../datasets/detect/coco.md), [Objects365](../datasets/detect/objects365.md), and [Roboflow 100](../datasets/detect/roboflow-100.md). This pre-training makes it well suited for downstream object detection tasks in production.

## Pretrained Models

YOLO-NAS comes in three sizes, each with a different balance of speed and accuracy:

!!! tip "Performance"

    === "Detection (COCO)"

        | Model            | Published mAP<sub>50-95</sub> | GPU latency (ms) |
        | ---------------- | ----------------------------- | ---------------- |
        | YOLO-NAS S       | 47.5                          | 0.725            |
        | YOLO-NAS M       | 51.55                         | 1.065            |
        | YOLO-NAS L       | **52.22**                     | 1.473            |
        | YOLO-NAS S INT-8 | 47.03                         | 0.735            |
        | YOLO-NAS M INT-8 | 51.0                          | 1.065            |
        | YOLO-NAS L INT-8 | 52.1                          | 1.293            |

The accuracy column and the figure above show published results. We measured batch-one TensorRT 11.5 latency on an RTX PRO 6000 with LibreYOLO checkpoints at 640 px. FP16 is the default. We calibrated INT8 on 512 COCO val2017 images and did not revalidate accuracy for these engines.

[YOLO26](yolo26.md) is more accurate and faster at every size. On the same GPU, YOLO26s reaches 48.6 mAP<sub>50-95</sub> at 0.592 ms, against 47.5 at 0.725 ms for YOLO-NAS S, and YOLO26m reaches 53.1 at 0.924 ms, against 52.22 at 1.473 ms for YOLO-NAS L.

## Run YOLO-NAS with an Older Version

YOLO-NAS models need the last supported `ultralytics` version and the `super-gradients` package, in a Python 3.10 environment:

```bash
pip install ultralytics==8.4.265 super-gradients "setuptools<81"
```

!!! example

    This example runs [validation](../modes/val.md) on the [COCO8](https://platform.ultralytics.com/ultralytics/datasets/coco8) dataset and [inference](../modes/predict.md) on an image. [Export](../modes/export.md) works too. Training was never supported.

    === "Python"

        [PyTorch](https://www.ultralytics.com/glossary/pytorch) pretrained `*.pt` model files can be passed to the `NAS()` class to create a model instance in Python:

        ```python
        from ultralytics import NAS

        # Load a COCO-pretrained YOLO-NAS-s model
        model = NAS("yolo_nas_s.pt")

        # Display model information (optional)
        model.info()

        # Validate the model on the COCO8 example dataset
        results = model.val(data="coco8.yaml")

        # Run inference with the YOLO-NAS-s model on the 'bus.jpg' image
        results = model("path/to/bus.jpg")
        ```

    === "CLI"

        CLI commands are available to directly run the models:

        ```bash
        # Load a COCO-pretrained YOLO-NAS-s model and validate its performance on the COCO8 example dataset
        yolo val model=yolo_nas_s.pt data=coco8.yaml

        # Load a COCO-pretrained YOLO-NAS-s model and run inference on the 'bus.jpg' image
        yolo predict model=yolo_nas_s.pt source=path/to/bus.jpg
        ```

## Supported Tasks and Modes

The three variants, Small (s), Medium (m), and Large (l), cater to different computational and performance needs:

- **YOLO-NAS-s**: Optimized for environments where computational resources are limited but efficiency is key.
- **YOLO-NAS-m**: Offers a balanced approach, suitable for general-purpose object detection with higher accuracy.
- **YOLO-NAS-l**: Tailored for scenarios requiring the highest accuracy, where computational resources are less of a constraint.

The table links the pretrained weights and lists the tasks and modes that `ultralytics` 8.4.265 supports.

| Model Type | Pretrained Weights                                                                            | Tasks Supported                        | Training | Validation | Inference | Export |
| ---------- | --------------------------------------------------------------------------------------------- | -------------------------------------- | -------- | ---------- | --------- | ------ |
| YOLO-NAS-s | [yolo_nas_s.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo_nas_s.pt) | [Object Detection](../tasks/detect.md) | ❌       | ✅         | ✅        | ✅     |
| YOLO-NAS-m | [yolo_nas_m.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo_nas_m.pt) | [Object Detection](../tasks/detect.md) | ❌       | ✅         | ✅        | ✅     |
| YOLO-NAS-l | [yolo_nas_l.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo_nas_l.pt) | [Object Detection](../tasks/detect.md) | ❌       | ✅         | ✅        | ✅     |

## Citations and Acknowledgments

If you use YOLO-NAS in your research or development work, please cite SuperGradients:

!!! quote "Citation"

    === "BibTeX"

        ```bibtex
        @misc{supergradients,
              doi = {10.5281/ZENODO.7789328},
              url = {https://zenodo.org/records/7789328},
              author = {Aharon,  Shay and {Louis-Dupont} and {Ofri Masad} and Yurkova,  Kate and {Lotem Fridman} and {Lkdci} and Khvedchenya,  Eugene and Rubin,  Ran and Bagrov,  Natan and Tymchenko,  Borys and Keren,  Tomer and Zhilko,  Alexander and {Eran-Deci}},
              title = {Super-Gradients},
              publisher = {GitHub},
              journal = {GitHub repository},
              year = {2021},
        }
        ```

We express our gratitude to Deci AI's [SuperGradients](https://github.com/Deci-AI/super-gradients/) team for their efforts in creating and maintaining this valuable resource for the [computer vision](https://www.ultralytics.com/glossary/computer-vision-cv) community.

## FAQ

### Is YOLO-NAS still supported by Ultralytics?

No. `ultralytics` 8.4.265 is the last version with the `NAS` class. In newer versions `from ultralytics import NAS` fails. Existing projects can [stay on 8.4.265](#run-yolo-nas-with-an-older-version), and the pretrained weights remain available for download in the [table above](#supported-tasks-and-modes).

### What should I use instead of YOLO-NAS?

Use [YOLO26](yolo26.md). It is [more accurate and faster](#pretrained-models) than YOLO-NAS at every size, and it also supports [training](../modes/train.md), which YOLO-NAS never did in the `ultralytics` package. Replace `NAS("yolo_nas_s.pt")` with `YOLO("yolo26s.pt")`; the `predict`, `val` and `export` calls stay the same.

### What is YOLO-NAS and how does it improve over previous YOLO models?

YOLO-NAS, developed by Deci AI, is an object detection model designed with Neural Architecture Search (NAS). It introduced [quantization-friendly basic blocks and advanced training schemes](#key-features), so its accuracy drops little when it is converted to INT8. To measure how quantization affects your application, compare accuracy and latency on the same validation images and target device.
