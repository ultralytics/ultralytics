---
comments: true
description: Export Ultralytics YOLO detection, segmentation, semantic segmentation, depth, classification, pose, and OBB models to Hailo HEF for INT8 inference on Hailo-8, 8L, 10H, and 15.
keywords: Hailo export, Hailo HEF, export YOLO to Hailo, YOLO Hailo, Hailo-8, Hailo-8L, Hailo-10H, Hailo-15H, Hailo-15L, Raspberry Pi AI HAT+, Raspberry Pi AI HAT+ 2, Hailo Dataflow Compiler, Hailo DFC, HailoRT, Hailo AI accelerator, edge AI, embedded AI, computer vision, object detection, instance segmentation, pose estimation, oriented bounding box, image classification, monocular depth estimation, model quantization, INT8 quantization, Ultralytics YOLO, YOLO26, YOLO11, YOLOv8
---

# Hailo Export for Ultralytics YOLO Models

[Hailo](https://hailo.ai/) AI accelerators, [neural processing units (NPUs)](https://www.ultralytics.com/glossary/neural-processing-unit-npu) such as the Hailo-8L and Hailo-8 on the Raspberry Pi [AI HAT+](https://www.raspberrypi.com/documentation/accessories/ai-hat-plus.html) and the Hailo-10H on the AI HAT+ 2, run models compiled into the Hailo Executable Format (HEF) by the Hailo Dataflow Compiler (DFC). Exporting an [Ultralytics YOLO26](../models/yolo26.md) model with `format="hailo"` quantizes it to INT8 and compiles it into a `yolo26n_hailo_model/` directory that holds `yolo26n.hef` and `metadata.yaml`. The export runs on an x86-64 Linux computer with the DFC installed and needs no Hailo hardware.

!!! note "Compare newer edge accelerators"

    For new hardware deployments, also evaluate [DEEPX](deepx.md), [Axelera](axelera.md), and [Rockchip](rockchip-rknn.md). DEEPX is the stronger starting point for higher YOLO performance and better performance per watt, while Axelera targets higher-throughput deployments. Rockchip is also widely used across affordable SBCs and embedded systems.

## At a Glance

| Property          | Details                                                                                                                                                                           |
| ----------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `format` argument | `hailo`                                                                                                                                                                           |
| Output            | `yolo26n_hailo_model/`, a directory with `yolo26n.hef` and [`metadata.yaml`](#output-format)                                                                                      |
| Runs on           | Hailo-8, Hailo-8L, Hailo-10H, Hailo-15H, and Hailo-15L accelerators, such as the Raspberry Pi AI HAT+ (Hailo-8L or Hailo-8) and AI HAT+ 2 (Hailo-10H), with HailoRT on the device |
| Runtime           | [HailoRT](#run-inference-on-hailo-hardware) with the `hailo_platform` Python package on the device                                                                                |
| Precision         | INT8 only, calibrated on images from `data`. YOLO26n is 11.1 MB for Hailo-8L and 3.2 to 4.5 MB for Hailo-10H and Hailo-15                                                         |
| Export host       | Linux x86-64 with Python 3.10 to 3.12 and the Hailo Dataflow Compiler: 3.x for Hailo-8 and Hailo-8L, 5.x for Hailo-10H and Hailo-15. The export needs no Hailo device             |

!!! tip "Export in Ultralytics Platform"

    [Ultralytics Platform](https://platform.ultralytics.com) provides managed Hailo export, so no local Hailo account or DFC installation is required.

## Quickstart

Install the Ultralytics package and the Hailo Dataflow Compiler in one virtual environment on an x86-64 Linux computer. The DFC is a Python wheel that you download from the [Hailo Developer Zone](https://hailo.ai/developer-zone/) after a free registration: version 3.x for Hailo-8 and Hailo-8L, version 5.x for Hailo-10H and Hailo-15. Install Ultralytics and the DFC wheel that matches the accelerator you deploy on:

```bash
python3 -m venv hailo-env && source hailo-env/bin/activate
pip install torch==2.9.1 torchvision==0.24.1 ultralytics
pip install hailo_dataflow_compiler-3.34.0-py3-none-linux_x86_64.whl # Hailo-8/8L; for Hailo-10H/15 install the 5.x wheel instead
```

Installing the DFC wheel replaces some packages that Ultralytics installed: `numpy` with 1.26.4 and `typing-extensions` with 4.12.2 (DFC 3.34.0) or 4.13.0 (DFC 5.5.0); DFC 5.5.0 also pins PyTorch 2.9.1 and torchvision 0.24.1, which the install above already uses. It adds `scipy` 1.12.0, `protobuf` 3.20.3, `onnxruntime` 1.18.0, `keras` 3.5.0, `onnx` 1.16.0 or 1.17.0, and TensorFlow 2.18.0 or 2.19.1. pip then reports that the installed `opencv-python` requires `numpy>=2`, which did not stop any export for this page. The first export installs `onnxslim` and its dependency `colorama` and changes none of these versions.

| Requirement      | Version                                                                                                                                                                                                                                                                                                                                                                        |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Python           | 3.10 to 3.12. DFC 3.34.0 pins `jax` 0.5.3 and DFC 5.5.0 pins PyTorch 2.9.1, which require Python 3.10 or newer, and both pin `scipy` 1.12.0, which has no packages for Python 3.13. Exports for this page ran with Python 3.10 and 3.12; on 3.11 both DFC versions were installed and imported, but no export ran                                                              |
| Memory           | 16 GB of RAM required and 32 GB recommended, by the system check of the DFC. Not measured for this page                                                                                                                                                                                                                                                                        |
| Operating system | Linux x86-64; the DFC has no packages for macOS, Windows, or ARM64 Linux                                                                                                                                                                                                                                                                                                       |
| PyTorch          | 2.9.1, the version that DFC 5.5.0 pins; with DFC 3.34.0 on Python 3.11 and 3.12, PyTorch 2.15.0 does not import, see [Limitations](#limitations-and-troubleshooting). Exports ran with 2.9.1 and, on Python 3.10, 2.14.1; one export also ran with 2.15.0 on Python 3.12 after `pip install "typing-extensions>=4.13"`, which breaks the `typing-extensions` pin of DFC 3.34.0 |
| DFC              | 3.34.0 (Hailo-8, Hailo-8L) and 5.5.0 (Hailo-10H, Hailo-15) were run for this page                                                                                                                                                                                                                                                                                              |

For other installation methods, see the [installation guide](../quickstart.md). Then export an Ultralytics YOLO26 model to a Hailo HEF:

!!! example "Export"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a YOLO26 model
        model = YOLO("yolo26n.pt")

        # Export the model to a Hailo-8L HEF with INT8 quantization
        model.export(format="hailo", name="hailo8l")  # creates 'yolo26n_hailo_model/'
        ```

    === "CLI"

        ```bash
        # Export a YOLO26n PyTorch model to a Hailo-8L HEF with INT8 quantization
        yolo export model=yolo26n.pt format=hailo name=hailo8l # creates 'yolo26n_hailo_model/'
        ```

On the CPU of a shared AMD EPYC 9655 server, with its GPUs hidden and a load average of 56 to 104 including the export itself, two exports of YOLO26n each took 643 to 654 s (about 11 minutes) with `name="hailo8l"` and DFC 3.34.0, and 912 to 914 s (about 15 minutes) with `name="hailo10h"` and DFC 5.5.0; the DFC optimization and compilation take almost all of it.

Copy the Ultralytics YOLO26 `yolo26n_hailo_model/` directory to the device with the Hailo accelerator. Predict and Validate run only there, with [HailoRT](#run-inference-on-hailo-hardware), and were not run on a Hailo device for this page. Run Ultralytics YOLO26 inference on that device:

!!! example "Predict"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load the exported Hailo model on the device with the Hailo accelerator
        model = YOLO("yolo26n_hailo_model")

        # Run inference
        results = model("https://ultralytics.com/images/bus.jpg")
        ```

    === "CLI"

        ```bash
        # Run inference with the exported Hailo model on the device with the Hailo accelerator
        yolo predict model=yolo26n_hailo_model source='https://ultralytics.com/images/bus.jpg'
        ```

Validate the Ultralytics YOLO26 Hailo model on the same device:

!!! example "Validate"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load the exported Hailo model on the device with the Hailo accelerator
        model = YOLO("yolo26n_hailo_model")

        # Validate accuracy on the COCO8 dataset
        metrics = model.val(data="coco8.yaml")
        ```

    === "CLI"

        ```bash
        # Validate the exported Hailo model on the device with the Hailo accelerator
        yolo val model=yolo26n_hailo_model data=coco8.yaml
        ```

## Supported Tasks

Hailo export supports all seven Ultralytics tasks, but not every task for every model family. Each ✅ was exported with DFC 3.34.0 for `name="hailo8l"`, and each ❌ fails with the message in [Limitations and Troubleshooting](#limitations-and-troubleshooting):

| Task                                          | YOLO26                | YOLO11               | YOLOv8               |
| --------------------------------------------- | --------------------- | -------------------- | -------------------- |
| [Detection](../tasks/detect.md)               | ✅ `yolo26n.pt`       | ✅ `yolo11n.pt`      | ✅ `yolov8n.pt`      |
| [Segmentation](../tasks/segment.md)           | ❌                    | ✅ `yolo11n-seg.pt`  | ✅ `yolov8n-seg.pt`  |
| [Semantic segmentation](../tasks/semantic.md) | ✅ `yolo26n-sem.pt`   | —                    | —                    |
| [Depth estimation](../tasks/depth.md)         | ✅ `yolo26n-depth.pt` | —                    | —                    |
| [Classification](../tasks/classify.md)        | ✅ `yolo26n-cls.pt`   | ✅ `yolo11n-cls.pt`  | ✅ `yolov8n-cls.pt`  |
| [Pose](../tasks/pose.md)                      | ❌                    | ✅ `yolo11n-pose.pt` | ✅ `yolov8n-pose.pt` |
| [OBB](../tasks/obb.md)                        | ❌                    | ✅ `yolo11n-obb.pt`  | ✅ `yolov8n-obb.pt`  |

By the export code, custom-trained models of these families export the same way, with their class names and number of classes read from the checkpoint; none was exported for this page. [YOLOv10](../models/yolov10.md), [YOLO-World](../models/yolo-world.md), [YOLOE](../models/yoloe.md), and [RT-DETR](../models/rtdetr.md) models are rejected before the compilation. Every ✅ model was also exported with DFC 5.5.0 for `name="hailo10h"`; for Hailo-8, Hailo-15H, and Hailo-15L only the YOLO26n detection model was exported for this page. Semantic segmentation and depth estimation have no YOLO11 or YOLOv8 checkpoints (—).

## Export Arguments

| Argument   | Type                      | Default         | Description                                                                                                                                                                                                                                                                                                                                                                         |
| ---------- | ------------------------- | --------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `format`   | `str`                     | `'hailo'`       | Target format for the exported model, defining compatibility with various deployment environments.                                                                                                                                                                                                                                                                                  |
| `name`     | `str`                     | `'hailo8l'`     | Target Hailo accelerator: `hailo8`, `hailo8l`, `hailo10h`, `hailo15h`, or `hailo15l`, case-insensitive. The HEF runs only on the accelerator it was compiled for, and the DFC version must match it, see [Target Accelerator](#target-accelerator).                                                                                                                                 |
| `imgsz`    | `int` or `tuple`          | checkpoint size | Image size of the model input, fixed in the HEF. When not passed, the export uses the size the checkpoint was trained at. The official YOLO26 checkpoints use `640` for detect models and for semantic models pretrained on ADE20K, `1024` for semantic models pretrained on Cityscapes, `768` for depth, and `224` for classify; the YOLO11 and YOLOv8 OBB checkpoints use `1024`. |
| `quantize` | `int` or `str`            | `None`          | Precision. Unset and `8` build INT8, the only precision, see [Precision](#precision).                                                                                                                                                                                                                                                                                               |
| `data`     | `str`                     | `None`          | Dataset YAML with the calibration images; classification instead takes a dataset directory or a built-in dataset name. If omitted, Ultralytics uses the default calibration dataset of the task, see [Export a Hailo HEF Model](#export-a-hailo-hef-model).                                                                                                                         |
| `fraction` | `float`, `int`, or `list` | `1.0`           | Subset of the calibration (`val`) images as a ratio or image count; in a `[train, val, test]` list only the `val` entry applies.                                                                                                                                                                                                                                                    |
| `nms`      | `bool`, optional          | `None`          | YOLO26 detection: raw one-to-many output (`None`, default) or the NMS-free one-to-one head (`False`). `True` is not available, see [Output Format](#output-format).                                                                                                                                                                                                                 |
| `conf`     | `float`                   | `None`          | Score threshold that YOLOv8 and YOLO11 detection exports compile into the HailoRT NMS; uses `0.25` when unset. Other models ignore it.                                                                                                                                                                                                                                              |
| `iou`      | `float`                   | `0.5`           | IoU threshold of the same HailoRT NMS.                                                                                                                                                                                                                                                                                                                                              |
| `simplify` | `bool`                    | `True`          | Simplifies the intermediate ONNX graph with `onnxslim`.                                                                                                                                                                                                                                                                                                                             |
| `device`   | `str`                     | `None`          | Device that traces the intermediate ONNX graph, `cpu` by default. The DFC chooses its own device through TensorFlow, whatever `device` is, see [Limitations and Troubleshooting](#limitations-and-troubleshooting).                                                                                                                                                                 |

For the arguments shared by all formats, see the [Export mode documentation](../modes/export.md).

### Target Accelerator

| `name`              | Accelerator | DFC                       | YOLO26n HEF (MB) |
| ------------------- | ----------- | ------------------------- | ---------------- |
| `hailo8`            | Hailo-8     | 3.x, exported with 3.34.0 | 7.7              |
| `hailo8l` (default) | Hailo-8L    | 3.x, exported with 3.34.0 | 11.1             |
| `hailo10h`          | Hailo-10H   | 5.x, exported with 5.5.0  | 4.3–4.5          |
| `hailo15h`          | Hailo-15H   | 5.x, exported with 5.5.0  | 4.5              |
| `hailo15l`          | Hailo-15L   | 5.x, exported with 5.5.0  | 3.2              |

### Precision

The DFC [quantizes](https://www.ultralytics.com/glossary/model-quantization) every model to 8-bit weights and activations; for YOLO26 detection and depth models, Ultralytics keeps the output layers in 16-bit precision (`a16_w16`). There is no FP32 or FP16 export:

| `quantize`   | Result                                                                                       |
| ------------ | -------------------------------------------------------------------------------------------- |
| unset or `8` | INT8 HEF.                                                                                    |
| `16`         | Fails with `quantize=16 (FP16) is not supported; format='hailo' supports quantize=8 (INT8).` |
| `32`         | Fails with `quantize=32 (FP32) is not supported; format='hailo' supports quantize=8 (INT8).` |
| `'w8a16'`    | Fails with `quantize='w8a16' is not supported; format='hailo' supports quantize=8 (INT8).`   |

### Export a Hailo HEF Model

Hailo export is INT8 only and always calibrates. Ultralytics compiles with the Hailo Model Zoo recipe: DFC optimization level 4 without compression and AdaRound over the full calibration set (`model_optimization_flavor(optimization_level=4, compression_level=0)` and `post_quantization_optimization(adaround, policy=enabled, batch_size=1, dataset_size=...)` in the model script of the export), on the calibration images of `data`. AdaRound learns rounding from the calibration images, so Hailo recommends at least 1,024 diverse ones. Without `data`, it uses the default calibration dataset of the task:

| Task     | Default `data`                                                                          |
| -------- | --------------------------------------------------------------------------------------- |
| detect   | [`coco128.yaml`](https://platform.ultralytics.com/ultralytics/datasets/coco128)         |
| segment  | `coco128-seg.yaml`                                                                      |
| semantic | [`cityscapes8.yaml`](https://platform.ultralytics.com/ultralytics/datasets/cityscapes8) |
| depth    | [`depth8.yaml`](https://platform.ultralytics.com/ultralytics/datasets/depth8)           |
| classify | `imagenet100`                                                                           |
| pose     | `coco8-pose.yaml`                                                                       |
| obb      | `dota128.yaml`                                                                          |

The export reads the images of the `val` split of `data`, letterboxes them to `imgsz` as validation does (classification resizes and center-crops them), and passes the same images to every DFC step. With the default `coco128.yaml`, the Ultralytics Hailo export logs:

```text
Hailo: collecting INT8 calibration images from 'data=coco128.yaml'
WARNING ⚠️ Hailo: optimization will use 128 calibration images. Hailo recommends at least 1,024 representative images for best accuracy. Pass data="path/to/dataset.yaml". See https://docs.ultralytics.com/integrations/hailo#export-a-hailo-hef-model
```

DFC 3.34.0 then computed its activation statistics on 64 of those images (`Using dataset with 64 entries for calibration`) and fine-tuned on all of them (`Using dataset with 128 entries for finetune`). For detection, the export sets the range of the class score layers itself (`quantization_param(..., force_range_out=...)`), so calibration images without a custom model's classes do not cap its scores. The other layers still take their ranges from these images, so for an Ultralytics YOLO26 model you deploy, pass a dataset of images from the deployment scene:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n.pt")

        # Calibrate on the val images of a dataset YAML; replace coco128.yaml with your own dataset
        model.export(format="hailo", name="hailo8l", data="coco128.yaml")  # creates 'yolo26n_hailo_model/'
        ```

    === "CLI"

        ```bash
        # Calibrate on the val images of a dataset YAML; replace coco128.yaml with your own dataset
        yolo export model=yolo26n.pt format=hailo name=hailo8l data=coco128.yaml # creates 'yolo26n_hailo_model/'
        ```

With `fraction=0.25`, the export calibrated and fine-tuned on 32 of the 128 `val` images of `coco128.yaml` (`Using dataset with 32 entries for finetune`). More images help only when they represent the deployment domain; out-of-domain images can reduce quantized accuracy and increase optimization time.

The dense depth head is especially sensitive to the calibration domain: earlier versions of this page found that calibrating a depth model with unrelated detection images flattens the predicted map. In the DFC emulator for this page, YOLO26n-depth kept 66.2% of the PyTorch δ<sub>1</sub> with the 4 images of `depth8.yaml` and 98.3% with 795 NYU Depth V2 images, see [Benchmarks](#benchmarks). If the INT8 HEF loses accuracy relative to the PyTorch model, first improve the calibration data before changing model or runtime settings.

### Accuracy Expectations by Model Family

The measurements in this subsection were made on a Hailo-8L device by earlier versions of this page, with DFC 3.33 and HailoRT 4.23, and were not repeated for this page; the INT8 accuracy that this page measured in the DFC emulator on the full validation sets is in [Benchmarks](#benchmarks).

Measured on a Hailo-8L with in-domain calibration (COCO128, 128 images), INT8 HEF exports retain the following share of their PyTorch [mAP<sub>50</sub>](https://www.ultralytics.com/glossary/mean-average-precision-map) under the same evaluation protocol:

| Model   | mAP<sub>50</sub> retention | Notes                                                    |
| :------ | :------------------------- | :------------------------------------------------------- |
| YOLOv8n | ~100%                      | DFL head with HailoRT NMS                                |
| YOLO11n | ~96%                       | Attention blocks in the backbone are more INT8-sensitive |
| YOLO26n | ~93%                       | End-to-end head plus attention; see the confidence note  |

Retention compares both models at the same confidence threshold. YOLOv8 and YOLO11 HEFs bake the export-time `conf` (default 0.25) into the HailoRT NMS, so validating against a PyTorch baseline at its default low threshold integrates a larger part of the precision-recall curve and overstates the quantization gap.

Beyond detection, the segmentation, pose, OBB, and classification exporter paths were validated on the same Hailo-8L (DFC 3.33, HailoRT 4.23). Each INT8 HEF was compared with its PyTorch checkpoint on the same validation split, using in-domain calibration:

| Task                  | Metric (validation split)                     | YOLOv8n | YOLO11n |
| :-------------------- | :-------------------------------------------- | :------ | :------ |
| Instance segmentation | mask mAP<sub>50</sub> retention (COCO128-seg) | 98.0%   | 93.6%   |
| Pose                  | box mAP<sub>50</sub> retention (COCO8-pose)   | 98.1%   | 90.8%   |
| Oriented bounding box | mAP<sub>50</sub> retention (DOTA128)          | ~100%   | 96.9%   |
| Classification        | top-1 retention (ImageNet val)                | 92.6%   | 95.4%   |

Segmentation, pose, and OBB were calibrated with each task's default in-domain set (COCO128-seg, COCO8-pose, DOTA128); classification was calibrated with ImageNet100. Two caveats follow from those defaults: COCO8-pose is only 8 images, so treat pose as indicative and pass a larger `data=` for production, and DOTA8 saturates mAP<sub>50</sub> near 100% for both models, which is why OBB is read on DOTA128. Classification is also the one task where YOLO11 retains more than YOLOv8; for the others the YOLO11 attention backbone is more INT8-sensitive.

Three practical rules follow from device measurements:

1. **Calibrate in-domain, always.** Fine-tuning with out-of-domain images is equivalent to disabling fine-tuning entirely: a YOLO26n calibrated with 1,238 out-of-domain images retains the same accuracy (85.7%) as one compiled without fine-tuning. A small in-domain set beats a large out-of-domain one.
2. **Lower `conf` by about 0.05 for YOLO26 deployments.** Quantization shifts YOLO26 scores down by roughly 0.05 on average, so a threshold tuned in PyTorch drops valid detections on the HEF. Using `conf=0.20` on device matches the detection count of PyTorch at `conf=0.25`, and lowering slightly further (around `conf=0.15`) recovers essentially all of the remaining mAP<sub>50</sub> gap at the cost of more low-confidence detections. Quantization also re-ranks roughly 20% of detections — a permanent ordering effect that no threshold undoes — but that reshuffling does not block mAP<sub>50</sub> recovery at the lower threshold.
3. **The attention penalty is structural on Hailo-8/8L (DFC 3.33).** The attention blocks compile to `matmul` operations that keep INT8 activation inputs in every mode the compiler offers for them; the 16-bit-output mode fails allocation for this graph, and raising the precision of the surrounding layers does not help because the matmul requantizes its inputs to INT8 anyway (protecting the depthwise and output convolutions at 16-bit left mAP unchanged in Ultralytics tests). When accuracy is the priority and the model is interchangeable, YOLO11 quantized better than YOLO26 in these measurements; newer Hailo generations (DFC 5.x) expose more mixed-precision options and may differ.

## Output Format

The export writes one directory:

| File              | Contents                                                                                                                                                                                                                    |
| ----------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `yolo26n.hef`     | The compiled INT8 model that HailoRT loads                                                                                                                                                                                  |
| `metadata.yaml`   | Class names, task, image size, batch size, stride, the export arguments, and the Hailo keys `hailo_arch`, `nms`, and `semantic_baked` (plus `cal_a` and `cal_b` for depth), which Ultralytics reads when it loads the model |
| `nms_config.json` | Only for YOLOv8 and YOLO11 detection models: the HailoRT NMS configuration that the export compiled into the HEF, with the `conf` and `iou` thresholds and 100 boxes per class                                              |

The intermediate `yolo26n.onnx` file is deleted after the compilation. The DFC also writes its own logs into the working directory, `hailo_sdk.core.log` (1.0 MB for YOLO26n with DFC 3.34.0, 0.8 to 0.9 MB with DFC 5.5.0), `hailo_sdk.client.log`, `allocator.log`, and, for some exports, `acceleras.log`, and an `.install_logs/` directory when the DFC runs its system check; they are not needed to run the model.

The table lists the HEF sizes of the exports for this page in MB (10^6 bytes), at the default `imgsz` of each checkpoint; the export log prints the size of the whole directory in MiB, as `(10.6 MB)` for YOLO26n with `name="hailo8l"`. Repeated exports of the same model differed by up to 0.2 MB, because the DFC fine-tuning and allocation are not deterministic:

| Model           | `imgsz` | PyTorch | Hailo-8L (DFC 3.34.0) | Hailo-10H (DFC 5.5.0) |
| --------------- | ------- | ------- | --------------------- | --------------------- |
| `yolo26n`       | 640     | 5.5     | 11.1                  | 4.3–4.5               |
| `yolo26s`       | 640     | 20.4    | 21.4                  | 11.1                  |
| `yolo26m`       | 640     | 44.3    | 41.3                  | 20.6                  |
| `yolo26l`       | 640     | 53.2    | 45.4                  | 22.2                  |
| `yolo26x`       | 640     | 118.7   | 79.4                  | 45.2                  |
| `yolo26n-sem`   | 1024    | 3.5     | 10.2                  | 3.5                   |
| `yolo26n-depth` | 768     | 13.0    | 14.4                  | 5.7                   |
| `yolo26n-cls`   | 224     | 5.8     | 7.1                   | 3.4                   |
| `yolo11n`       | 640     | 5.6     | 10.4                  | 4.4                   |
| `yolo11n-seg`   | 640     | 6.2     | 13.0                  | 5.1                   |
| `yolo11n-cls`   | 224     | 5.8     | 7.0                   | 3.4                   |
| `yolo11n-pose`  | 640     | 6.3     | 11.9                  | 5.3                   |
| `yolo11n-obb`   | 1024    | 5.8     | 14.2                  | 5.4                   |
| `yolov8n`       | 640     | 6.5     | 9.4                   | 4.4                   |
| `yolov8n-seg`   | 640     | 7.1     | 11.2                  | 5.5                   |
| `yolov8n-cls`   | 224     | 5.6     | 5.1                   | 2.3                   |
| `yolov8n-pose`  | 640     | 6.8     | 10.7                  | 4.1                   |
| `yolov8n-obb`   | 1024    | 6.6     | 13.1                  | 5.5                   |

The HEF takes one `uint8` RGB image, channels last, of shape `(640, 640, 3)` at the default size: the division by 255 is compiled into the model (`normalization([0, 0, 0], [255, 255, 255])` in the model script of the export). HailoRT returns `float32` outputs, channels last. The outputs depend on the task and model family. They were read from the quantized model (HAR) that each export compiles into its HEF, on the export host, not from the HEF on a Hailo device:

| Model                          | `name`                                                     | Outputs                                                                                        |
| ------------------------------ | ---------------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| YOLO26n, `nms=None` or `False` | all five (`nms=None`); `hailo8l`, `hailo10h` (`nms=False`) | 6: `(80, 80, 4)`, `(40, 40, 4)`, `(20, 20, 4)`, `(80, 80, 80)`, `(40, 40, 80)`, `(20, 20, 80)` |
| YOLO11n                        | `hailo8l`, `hailo10h`                                      | 1: `(80, 5, 100)`                                                                              |
| YOLOv8n                        | `hailo8l`                                                  | 1: `(80, 5, 100)`                                                                              |
| YOLO11n-seg                    | `hailo8l`                                                  | 10: 3 per stride, such as `(80, 80, 64)`, `(80, 80, 80)`, `(80, 80, 32)`, and `(160, 160, 32)` |
| YOLO26n-sem (Cityscapes, 1024) | `hailo8l`                                                  | 1: `(128, 128, 19)`, class scores                                                              |
| YOLO26n-sem (Cityscapes, 1024) | `hailo10h`                                                 | 1: `(1024, 1024, 1)`, class map                                                                |
| YOLO26n-depth (768)            | `hailo8l`, `hailo10h`                                      | 1: `(192, 192, 1)`                                                                             |
| YOLO26n-cls                    | `hailo8l`, `hailo10h`                                      | 1: `(1, 1, 1000)`                                                                              |
| YOLO11n-pose                   | `hailo8l`                                                  | 9: 3 per stride, such as `(80, 80, 64)`, `(80, 80, 1)`, `(80, 80, 51)`                         |
| YOLO11n-obb at 1024            | `hailo8l`                                                  | 9: 3 per stride, such as `(128, 128, 64)`, `(128, 128, 15)`, `(128, 128, 1)`                   |

- **YOLO26 detection**: six raw tensors, the box distances and the class scores at strides 8, 16, and 32, in the same order for all five targets. `nms=None` (default) compiles the one-to-many head, which Ultralytics decodes and passes through NMS; `nms=False` compiles the NMS-free one-to-one head, which Ultralytics decodes into the top 300 detections without NMS, a fixed limit that `max_det` does not raise. Both are kept in 16-bit precision (`a16_w16`) on the output layers.
- **YOLOv8 and YOLO11 detection**: one output from the HailoRT NMS that the export adds to the HEF with `nms_postprocess(..., engine=cpu)`, so HailoRT runs it on the CPU of the host, not on the accelerator: `(80, 5, 100)` for 80 classes: for each class up to 100 boxes of `y1, x1, y2, x2, score`, normalized to 0-1, after the score threshold `conf` (0.25 when not set) and the IoU threshold `iou` (0.5). Detections below `conf` are dropped before Ultralytics sees them, so `val` and `predict` cannot recover them with a lower threshold.
- **Embedded NMS**: `nms=True` logs `format=hailo does not support embedded NMS; using nms=None.` and builds the same HEF as `nms=None`.
- **Segmentation (YOLOv8 and YOLO11)**: three raw tensors per stride, the 64 box-distribution values, the class scores with the sigmoid compiled in, and the mask coefficients, plus the mask prototypes. Ultralytics decodes them on the host.
- **Semantic segmentation**: by the export code, on Hailo-8 and Hailo-8L, and for single-class models on every target, the HEF returns the class scores at stride 8, `(128, 128, 19)` for the Cityscapes model at 1024, which Ultralytics upsamples and reduces on the host; on Hailo-10H and Hailo-15 a multi-class model compiles the upsampling and the argmax and returns the class map, `(1024, 1024, 1)`. Of these, the Cityscapes model was exported for Hailo-8L and Hailo-10H for this page.
- **Depth estimation**: the depth logit at stride 4, `(192, 192, 1)` at 768, in 16-bit precision. Ultralytics applies the clamp, exponent, and log-affine calibration of the depth head from `cal_a` and `cal_b` in `metadata.yaml`.
- **Classification**: the class probabilities, with the softmax compiled into the model. By the export code, a [multi-label](../tasks/classify.md#multi-label-classification) model compiles its sigmoid instead.
- **Pose and OBB (YOLOv8 and YOLO11)**: three raw tensors per stride, the 64 box-distribution values, the class scores with the sigmoid compiled in, and the keypoints or angle. Ultralytics decodes them on the host.

`YOLO("yolo26n_hailo_model")` reads the layout from `metadata.yaml`, so you only need these details when you run the HEF in your own HailoRT code.

## Deploy

On the device with the Hailo accelerator, install HailoRT as described in [Run Inference on Hailo Hardware](#run-inference-on-hailo-hardware). On Raspberry Pi OS Bookworm or newer, `pip` refuses to install into the system Python with `error: externally-managed-environment`, so install Ultralytics into a virtual environment that can also see the HailoRT Python package that apt installed (`python3-hailort`). This was not run on a device for this page:

```bash
python3 -m venv --system-site-packages hailo-env && source hailo-env/bin/activate
pip install ultralytics
```

With `--system-site-packages`, pip keeps every package that apt already installed in a version that Ultralytics accepts, such as NumPy or PyTorch. Copy the `yolo26n_hailo_model/` directory to the device. `YOLO("yolo26n_hailo_model")` then runs the HEF through HailoRT with the `hailo_platform` Python package. On the Hailo-10H this currently fails, see [Limitations and Troubleshooting](#limitations-and-troubleshooting). The points below follow from the Ultralytics code and were not run on a Hailo device for this page:

- **Input conversion**: Ultralytics converts each preprocessed image to the `uint8` channels-last array that the HEF takes, so `predict` and `val` need no extra arguments.
- **Fixed input shape**: the model always runs at its export `imgsz`, which Ultralytics reads from `metadata.yaml`. An `imgsz` passed to `predict` or `val` is ignored; export again to change it.
- **PCIe interface**: Ultralytics configures the HEF for the PCIe interface of HailoRT, which the Raspberry Pi AI HAT+ and the M.2 modules use. `YOLO()` was not run for this page on the Hailo-15H or Hailo-15L vision processors, where HailoRT runs on the processor itself.
- **One HEF per directory**: Ultralytics loads the first `.hef` file it finds in the directory and its subdirectories, so keep only one there.
- **Directory name**: keep `_hailo_model` in the directory name, with no other format suffix after it, because Ultralytics recognizes the format by it: a copy named `a_npu` loads with `YOLO("a_npu")`, but its first prediction fails with `model='a_npu' is not a supported model format.`
- **Device lifetime**: each loaded model opens a HailoRT virtual device and keeps it, with the network activated, until the model is deleted.

### Run Inference on Hailo Hardware

The steps in this section come from earlier versions of this page and from the Raspberry Pi documentation, and were not run for this page.

Install HailoRT on the target device. Raspberry Pi AI HAT+ and AI HAT+ 2 users can follow the [Raspberry Pi AI software guide](https://www.raspberrypi.com/documentation/computers/ai.html). On Raspberry Pi OS the two package sets cannot be installed together, so run only the block that matches your hardware, then reboot.

For the AI HAT+ (Hailo-8 / Hailo-8L):

```bash
sudo apt install dkms
sudo apt install hailo-all
sudo reboot
```

For the AI HAT+ 2 (Hailo-10H, Raspberry Pi OS Trixie or newer):

```bash
sudo apt install dkms
sudo apt install hailo-h10-all
sudo reboot
```

After rebooting, confirm the accelerator is detected:

```bash
hailortcli fw-control identify
```

!!! note

    The `hailo-all` and `hailo-h10-all` packages install HailoRT only on Raspberry Pi OS. On any other host, download and install the HailoRT package from the Hailo Developer Zone — the same source as the DFC.

For a GStreamer deployment, pass the HEF to `hailonet`:

```bash
gst-launch-1.0 filesrc location=video.mp4 ! decodebin ! videoconvert ! \
  hailonet hef-path=yolo11n_hailo_model/yolo11n.hef ! \
  hailofilter function-name=yolov8 ! hailooverlay ! autovideosink
```

### Hailo Deployment Options

The HEF is the same deployable model artifact across several Hailo runtime interfaces. Choose the interface that fits the application:

| Runtime option                         | Best suited for                                     |
| :------------------------------------- | :-------------------------------------------------- |
| HailoRT Python or C/C++ API            | Custom applications and direct control of inference |
| Raspberry Pi `picamera2.devices.Hailo` | Camera Module projects on Raspberry Pi              |
| GStreamer and Hailo applications       | Real-time video streams and multi-stage pipelines   |
| `hailortcli`                           | Device checks, HEF inspection, and benchmarking     |

Keep `metadata.yaml` with the HEF when the application needs Ultralytics class names, input size, stride, or other model information. The HEF itself does not replace the application-level logic for camera capture, visualization, tracking, alerts, or storage.

### Verify the Hailo Device and HEF

Before integrating a camera or video pipeline, verify the runtime and accelerator independently:

```bash
hailortcli fw-control identify
hailortcli parse-hef yolo11n_hailo_model/yolo11n.hef
```

Device-only performance measurements isolate Hailo inference from video decoding, image resizing, drawing, and application I/O. Measure the complete application separately when estimating end-to-end latency or frames per second.

### Deployment Guides

- **[Raspberry Pi AI software](https://www.raspberrypi.com/documentation/computers/ai.html)**: HailoRT installation and camera examples for the AI HAT+ and AI HAT+ 2.
- **[Raspberry Pi guide](../guides/raspberry-pi.md)**: set up a Raspberry Pi 5 for Ultralytics YOLO.
- **[Hailo Developer Zone](https://hailo.ai/developer-zone/)**: the DFC and HailoRT downloads and their documentation.
- **[Model deployment options](../guides/model-deployment-options.md)**: compare Hailo with the other export formats.

## Hailo Compared with Other YOLO Export Formats

Choose an export format based on the hardware that will execute the model. HEF is hardware-specific and should be selected when the final device already contains a Hailo accelerator, not as a general-purpose or automatically fastest edge format.

| Deployment target or priority          | Recommended Ultralytics format | Comparison with Hailo                                                                                |
| :------------------------------------- | :----------------------------- | :--------------------------------------------------------------------------------------------------- |
| Existing Hailo NPU or Raspberry Pi HAT | Hailo HEF (`format="hailo"`)   | Uses the installed Hailo accelerator and HailoRT stack                                               |
| New power-constrained M.2 or SBC NPU   | [DEEPX](deepx.md)              | Start here for higher YOLO performance and better performance per watt                               |
| High-throughput, multi-stream edge NPU | [Axelera](axelera.md)          | Evaluate for higher stream density and throughput on newer accelerator hardware                      |
| NVIDIA GPU                             | [TensorRT](tensorrt.md)        | Uses NVIDIA GPU kernels with FP16 and INT8 options instead of a separate NPU                         |
| Intel CPU, GPU, or NPU                 | [OpenVINO](openvino.md)        | Targets accelerators already integrated into Intel systems                                           |
| Apple hardware                         | [CoreML](coreml.md)            | Uses the Apple Neural Engine, GPU, and CPU through the native Apple runtime                          |
| Qualcomm Snapdragon NPU                | [QNN](qnn.md)                  | Compiles for Qualcomm's on-device NPU rather than requiring an external accelerator                  |
| Rockchip NPU                           | [RKNN](rockchip-rknn.md)       | Widely used across affordable SBCs and embedded systems                                              |
| Huawei Ascend NPU                      | [Ascend](ascend.md)            | Compiles a CANN `.om` model for the Ascend AI Core on Atlas boards and Orange Pi AIpro               |
| Google Coral Edge TPU                  | [Edge TPU](edge-tpu.md)        | Runs an INT8 LiteRT model on the Coral accelerator instead of a Hailo module                         |
| Ambarella CVflow SoC                   | [Ambarella](ambarella.md)      | Compiles for Ambarella camera and embedded-vision SoCs                                               |
| Raspberry Pi AI Camera                 | [Sony IMX500](sony-imx500.md)  | Runs the network in the camera sensor rather than through a host-attached Hailo accelerator          |
| Mobile or embedded CPU/GPU             | [NCNN](ncnn.md)                | Provides a lightweight portable runtime when a dedicated supported NPU is unavailable                |
| Portable cross-runtime deployment      | [ONNX](onnx.md)                | Preserves portability across runtimes; HailoRT cannot execute ONNX without first compiling it to HEF |

Do not assume Hailo is faster or more power-efficient solely because it is an NPU. For new M.2 deployments, DEEPX is the stronger candidate for higher YOLO performance and better performance per watt, while Axelera targets substantially higher multi-stream throughput. Rockchip is a popular lower-cost option across SBCs and embedded systems. Vendor TOPS and power figures are not directly comparable application benchmarks, so validate the same YOLO checkpoint, input size, accuracy, host, and complete video pipeline on the [candidate devices](https://www.ultralytics.com/blog/picking-the-right-edge-device-for-your-computer-vision-project) before purchasing hardware.

## Limitations and Troubleshooting

- **Export host**: the DFC is a wheel for x86-64 Linux only. On macOS, Windows, and ARM64 Linux, such as a Raspberry Pi, the export stops with `Hailo export is only supported on Linux x86_64.` before it installs anything; this was run on macOS arm64 for this page. Export on an x86-64 Linux computer or with [Ultralytics Platform](https://platform.ultralytics.com).
- **DFC not installed**: without the Dataflow Compiler in the environment, the export fails with `Hailo export requires the Hailo Dataflow Compiler.` Install the DFC wheel that matches your accelerator, see [Quickstart](#quickstart).
- **Python 3.11 and 3.12 with PyTorch 2.15 and DFC 3.34.0**: DFC 3.34.0 pins `typing-extensions` 4.12.2, which PyTorch 2.15.0 cannot import, so `import ultralytics` fails with `ImportError: cannot import name 'Format' from 'typing_extensions'`, followed by ``ImportError: `torch` can only be initialized once per process, so this module cannot be imported again``. Install `torch==2.9.1 torchvision==0.24.1` before Ultralytics, as in the [Quickstart](#quickstart). On Python 3.10, the exports for this page ran with PyTorch 2.14.1, which imports with that pin.
- **Python 3.13 or newer**: both DFC versions pin `scipy` 1.12.0, which has no packages for Python 3.13, and their installation fails while pip tries to build it from source. Use Python 3.10 to 3.12.
- **Wrong DFC version for `name`**: DFC 3.34.0 rejects the Hailo-10H and Hailo-15 targets with `hailo10h is not a valid hw arch. Please use Dataflow Compiler v5.x instead`, and DFC 5.5.0 rejects the default `name="hailo8l"` with `hailo8l is not a valid hw arch. Please use Dataflow Compiler v3.x instead`. Install the DFC generation of your accelerator, or pass the `name` of an accelerator that your DFC supports.
- **Hailo-8 with DFC 5.5.0**: `name="hailo8"` fails with `hailo8 is a legacy architecture and is disabled by default. Add 'allow_hailo8()' to the model script (.alls) to enable it.` Ultralytics does not add that command, so export Hailo-8 models with DFC 3.x.
- **Unknown `name`**: any other value fails with `Invalid name='hailo9' for format='hailo'. Valid names are ('hailo8l', 'hailo8', 'hailo10h', 'hailo15h', 'hailo15l').`
- **NVIDIA Blackwell GPUs**: TensorFlow 2.18.0 and 2.19.1, which DFC 3.34.0 and 5.5.0 install, have no kernels for Blackwell GPUs such as the RTX PRO 6000. When such a GPU is visible and TensorFlow finds CUDA 12 libraries (CUDA 12.8 on the server used for this page), the export fails while it loads the DFC, with `CUDA_ERROR_INVALID_HANDLE`. Hide the GPU with `CUDA_VISIBLE_DEVICES=""` to export on the CPU, as all exports for this page did. Exports on older NVIDIA GPUs were not run for this page.
- **DFC system check**: the first `yolo export` in the activated virtual environment printed `First time Hailo Dataflow Compiler is being used. Checking system requirements...`, then `[Error] Requirement python3-tk not found.`, and the same for `graphviz` and `libgraphviz-dev`, wrote an `.install_logs/` directory into the working directory, and continued; the Python export run before it with the interpreter of the environment, without activating it, printed no check. The exports for this page completed without these packages. The same check lists 16 GB of RAM as required and 32 GB as recommended.
- **YOLO26 segmentation, pose, and OBB**: the export of `yolo26n-seg.pt` fails with `Hailo export does not currently support YOLO26 segmentation models.`, and the same message names pose and OBB for `yolo26n-pose.pt` and `yolo26n-obb.pt`. Use a [YOLO11](../models/yolo11.md) or [YOLOv8](../models/yolov8.md) checkpoint for these tasks, see [Supported Tasks](#supported-tasks).
- **YOLOv10, YOLO-World, YOLOE, and RT-DETR**: the exports of `yolov10n.pt`, `yolov8s-worldv2.pt`, `yoloe-26n-seg.pt`, and `rtdetr-l.pt` fail with `Hailo export currently supports YOLOv8/YOLO11/YOLO26 detection and classification models, YOLOv8/YOLO11 segmentation, pose, and OBB models, and YOLO26 semantic segmentation and depth models.`
- **`dynamic`, `batch`, and `opset`**: `dynamic=True`, a `batch` other than 1, and any `opset` fail with `argument 'dynamic' is not supported for format='hailo'`, and the same message for `batch` and `opset`; the defaults pass. The HEF has a batch size of 1 and a fixed input size, and the export always builds the intermediate ONNX graph with opset 11.
- **Fixed input size**: one HEF runs at one `imgsz`. `imgsz=320` and `imgsz=(480, 640)` compiled for this page; export again for another size, or letterbox frames on the host to the compiled size.
- **Calibration on few images**: with `data="coco8.yaml"` the export ran, but the DFC calibrated and fine-tuned on its 4 images (`Using dataset with 4 entries for calibration`). Pass a dataset of deployment images, see [Export a Hailo HEF Model](#export-a-hailo-hef-model).
- **Inference on the export host**: without HailoRT, `YOLO("yolo26n_hailo_model")` loads, but its first prediction fails with `Hailo inference requires HailoRT. See https://docs.ultralytics.com/integrations/hailo#run-inference-on-hailo-hardware`. On the export host you can validate the PyTorch checkpoint, which does not check the INT8 computation of the HEF.
- **Hailo-10H**: Predict and Validate currently fail on the device with `HAILO_NOT_IMPLEMENTED` ([#27937](https://github.com/ultralytics/ultralytics/issues/27937)). Run the HEF with the `InferModel` API of HailoRT instead.
- **HEF does not load on the device**: confirm that `name` matched the physical Hailo architecture and that the device driver, firmware, and HailoRT packages are mutually compatible. Inspect the artifact with `hailortcli parse-hef` and verify the accelerator with `hailortcli fw-control identify`.
- **Output parsing in your own application**: keep `metadata.yaml` beside the HEF so Ultralytics can select the matching YOLOv8, YOLO11, or YOLO26 post-processing path. Custom HailoRT applications must likewise match post-processing to the exported model family, see [Output Format](#output-format).

For other errors, see the [Common Issues guide](../guides/yolo-common-issues.md).

## Benchmarks

No Hailo device was available for this page. The tables below come from two sources: the INT8 accuracy that this page measured in the DFC emulator on the full validation set, and the measurements on a Raspberry Pi 5 with the AI HAT+ (Hailo-8) that earlier versions of this page published, carried over cell by cell with their version.

### Accuracy in the DFC Emulator

The DFC can run a quantized model in emulation on the export host (`ClientRunner.infer` in the `SDK_QUANTIZED` context). This page saved the quantized model that each export compiles into its HEF and validated it in the emulator with `YOLO().val()`, the same `metadata.yaml`, and the same host-side decoding as on a device, against the PyTorch checkpoint on the same images. The emulator computes the INT8 arithmetic of the compiled model but not the device itself, so it does not include HailoRT or hardware effects, and it measures no latency.

| Model                | Target    | Validation data                   | Metric                                                | PyTorch | DFC emulator, INT8 | Kept  |
| -------------------- | --------- | --------------------------------- | ----------------------------------------------------- | ------- | ------------------ | ----- |
| YOLO26n              | Hailo-8L  | COCO val2017, 5,000 images        | mAP<sub>50-95</sub>                                   | 0.409   | 0.375              | 91.7% |
| YOLO26n, `nms=False` | Hailo-8L  | COCO val2017, 5,000 images        | mAP<sub>50-95</sub>                                   | 0.403   | 0.361              | 89.6% |
| YOLO26n              | Hailo-10H | COCO val2017, 5,000 images        | mAP<sub>50-95</sub>                                   | 0.409   | 0.385              | 94.1% |
| YOLO11n              | Hailo-8L  | COCO val2017, 5,000 images        | mAP<sub>50-95</sub>, both at `conf=0.25`, `iou=0.5`   | 0.332   | 0.313              | 94.3% |
| YOLOv8n              | Hailo-8L  | COCO val2017, 5,000 images        | mAP<sub>50-95</sub>, both at `conf=0.25`, `iou=0.5`   | 0.314   | 0.308              | 98.1% |
| YOLO11n-seg          | Hailo-8L  | COCO val2017, 5,000 images        | mask mAP<sub>50-95</sub>                              | 0.321   | 0.307              | 95.6% |
| YOLO26n-sem          | Hailo-8L  | Cityscapes val, 500 images        | mIoU                                                  | 0.713   | 0.704              | 98.7% |
| YOLO26n-depth        | Hailo-8L  | NYU Depth V2, 654 images          | δ<sub>1</sub>, calibrated on `depth8.yaml` (default)  | 0.783   | 0.518              | 66.2% |
| YOLO26n-depth        | Hailo-8L  | NYU Depth V2, 654 images          | δ<sub>1</sub>, calibrated on the 795 NYU train images | 0.783   | 0.770              | 98.3% |
| YOLO26n-cls          | Hailo-8L  | ImageNet val, 50,000 images       | top-1                                                 | 0.714   | 0.700              | 98.0% |
| YOLO11n-pose         | Hailo-8L  | COCO val2017 person, 2,346 images | pose mAP<sub>50-95</sub>                              | 0.498   | 0.449              | 90.2% |
| YOLO11n-obb          | Hailo-8L  | DOTAv1 val, 458 images            | mAP<sub>50-95</sub>                                   | 0.461   | 0.446              | 96.7% |

- **Detection**: each YOLO26n row compares with the PyTorch model with the same head, so the `nms=False` row uses PyTorch validated with `nms=False`.
- **YOLOv8 and YOLO11**: their HEF applies the HailoRT NMS with the `conf` and `iou` of the export, 0.25 and 0.5 by default, so the table compares them with PyTorch validated at `conf=0.25` and `iou=0.5`. At the default validation threshold PyTorch scores higher, as the earlier note on [accuracy expectations](#accuracy-expectations-by-model-family) explains.
- **Model families**: with DFC 3.34.0 in the emulator, YOLO11n kept 94.3% of its mAP<sub>50-95</sub> and YOLO26n 91.7%. In mAP<sub>50</sub>, the metric of the device measurements, YOLO11n kept 94.7% (0.425 of 0.449, both at `conf=0.25`, `iou=0.5`) and YOLO26n 95.1% (0.540 of 0.568, both at the default validation threshold). The two families were validated at different thresholds here, so these figures do not rank them against the device measurements in [Accuracy Expectations by Model Family](#accuracy-expectations-by-model-family), which used one threshold for both.
- **Calibration**: every export calibrated on the default dataset of its task, such as the 128 images of COCO128, except the second depth row, which calibrated on the 795 NYU train images, none of them among the 654 validation images.

Measured with `ultralytics` 8.4.220, DFC 3.34.0 (Hailo-8L) with PyTorch 2.14.1 on Python 3.10, and DFC 5.5.0 (Hailo-10H) with PyTorch 2.9.1 on Python 3.12, on the CPU of an AMD EPYC 9655 x86-64 Linux server without a Hailo device. On COCO, the dataset YAML set `val: val2017.txt` with the COCO `annotations` folder beside it, so the Ultralytics validator scored both columns against the COCO JSON annotations and ignored crowd regions, as the COCO API does. PyTorch ran with `rect=False`, at the same fixed input as the HEF. The emulator ran the validation in batches of 32 images on a copy of the export directory whose `metadata.yaml` sets `batch: 32`; the HEF itself has a batch size of 1.

### Raspberry Pi 5 with the AI HAT+ (Hailo-8)

The Ultralytics team benchmarked [YOLO26](../models/yolo26.md) models on a Raspberry Pi 5 with the AI HAT+ (Hailo-8), comparing speed and accuracy between PyTorch on the CPU and Hailo on the accelerator. These cells were not measured again for this page:

!!! tip "Performance"

    === "Raspberry Pi 5 + AI HAT+ (Hailo-8)"

        <div align="center">
        <img width="800" src="https://cdn.ul.run/i/819fc70745c567ecb814812b2f75f9ce.avif" alt="Raspberry Pi 5 Hailo 8 NPU vs PyTorch benchmarks">
        </div>

        | Model   | Format  | Status | Size (MB) | metrics/mAP50-95(B) | Inference time (ms/im) |
        | ------- | ------- | ------ | --------- | ------------------- | ---------------------- |
        | YOLO26n | PyTorch | ✅     | 5.3       | 0.477               | 364.6                  |
        | YOLO26n | Hailo   | ✅     | 7.3       | 0.455               | 21.7                   |

        | Model       | Format  | Status | Size (MB) | metrics/mIoU | Inference time (ms/im) |
        | ----------- | ------- | ------ | --------- | ------------ | ---------------------- |
        | YOLO26n-sem | PyTorch | ✅     | 3.3       | 0.611        | 831.2                  |
        | YOLO26n-sem | Hailo   | ✅     | 6.2       | 0.611        | 34.8                   |

        | Model         | Format  | Status | Size (MB) | metrics/delta1 | metrics/abs_rel | metrics/rmse | Inference time (ms/im) |
        | ------------- | ------- | ------ | --------- | -------------- | --------------- | ------------ | ---------------------- |
        | YOLO26n-depth | PyTorch | ✅     | 12.4      | 0.8535         | 0.0983          | 0.2047       | 2133.4                 |
        | YOLO26n-depth | Hailo   | ✅     | 9.9       | 0.8241         | 0.1232          | 0.2554       | 29.6                   |

        | Model       | Format  | Status | Size (MB) | acc (top1) | acc (top5) | Inference time (ms/im) |
        | ----------- | ------- | ------ | --------- | ---------- | ---------- | ---------------------- |
        | YOLO26n-cls | PyTorch | ✅     | 5.5       | 0.431      | 0.716      | 33.8                   |
        | YOLO26n-cls | Hailo   | ✅     | 3.5       | 0.441      | 0.716      | 2.0                    |

    === "More devices coming soon!"

    Benchmarked with Ultralytics 8.4.174

    !!! note

        Validation for the above benchmarks was done using COCO128 for detection, Cityscapes8 for semantic segmentation, Depth8 for depth estimation, and ImageNet100 for classification. Cityscapes8 and Depth8 contain only 4 validation images each, so treat their semantic segmentation and depth accuracy values as smoke-test results, not accuracy-retention measurements; validate on a full dataset such as [Cityscapes](../datasets/semantic/cityscapes.md) or [NYU Depth V2](../datasets/depth/nyu-depth-v2.md) before drawing accuracy conclusions. Inference time does not include pre/post-processing.

The sizes in that table are in MiB: the YOLO26n HEF for `name="hailo8"` is 7,658,350 bytes, 7.3 MiB, with `ultralytics` 8.4.220 and DFC 3.34.0. For accuracy on the full validation sets, see [Accuracy in the DFC Emulator](#accuracy-in-the-dfc-emulator).

## About Hailo

<p align="center">
  <img width="640" src="https://github.com/user-attachments/assets/6ea5bffa-5a80-4e81-a68c-a60ebd4d0718" alt="Hailo edge AI ecosystem for Ultralytics YOLO">
</p>

[Hailo](https://hailo.ai/) designs AI accelerators and vision processors for [edge AI](https://www.ultralytics.com/glossary/edge-ai) devices that run models such as [object detection](https://www.ultralytics.com/glossary/object-detection) locally. Its software consists of the Dataflow Compiler, which quantizes and compiles a model into a HEF on an x86-64 Linux computer, and HailoRT, the runtime that loads the HEF on the device.

## FAQ

### Can I export a Hailo HEF on a Raspberry Pi?

No: Ultralytics exports Hailo models only on x86-64 Linux, because the Hailo Dataflow Compiler has no packages for ARM64, so the export stops on a Raspberry Pi. Export on an x86-64 Linux computer or with [Ultralytics Platform](https://platform.ultralytics.com), then copy the `yolo26n_hailo_model/` directory to the Raspberry Pi with the AI HAT+.

### Which DFC version do I need for my Hailo accelerator?

Ultralytics compiles Hailo-8 and Hailo-8L models with DFC 3.x and Hailo-10H and Hailo-15 models with DFC 5.x, and each DFC rejects the other generation's targets, see [Target Accelerator](#target-accelerator). A HEF runs only on the accelerator named by `name` at export, so export again for each accelerator you deploy on.

### Do I need a GPU to export a Hailo model?

No: every Ultralytics Hailo export on this page ran on the CPU of an x86-64 server. The DFC fine-tunes the quantized model with TensorFlow and can use a GPU that TensorFlow supports, which was not run for this page; on NVIDIA Blackwell GPUs it fails, see [Limitations and Troubleshooting](#limitations-and-troubleshooting). On a shared 192-core server CPU, a YOLO26n export took 643 to 914 s, see [Quickstart](#quickstart).

### How much accuracy does a YOLO26 model lose on Hailo?

In the DFC emulator, the Ultralytics YOLO26n export for Hailo-8L kept 91.7% of the PyTorch mAP<sub>50-95</sub> on the full COCO validation set; see [Benchmarks](#benchmarks) for the other tasks and [Accuracy Expectations by Model Family](#accuracy-expectations-by-model-family) for earlier measurements on a Hailo-8L device. Calibrate on images from your deployment scene, and, per those earlier device measurements, lower `conf` by about 0.05 for YOLO26.

### Can I test a Hailo model on my PC before I copy it to the device?

Not with `YOLO()` on a computer without a Hailo accelerator: Ultralytics loads the HEF through HailoRT, and the first prediction fails without it. You can validate the PyTorch checkpoint on the export host; the DFC emulator that this page used for the [Benchmarks](#benchmarks) is part of the DFC Python API and is not wired into `YOLO()`.

### What license do I need to ship Ultralytics YOLO on a Hailo-accelerated device?

If you ship a device that runs a YOLO26 HEF on a Hailo accelerator, such as a Raspberry Pi AI HAT+, you need an Ultralytics Enterprise License unless you open-source your entire project under AGPL-3.0. This requirement does not apply if you hold rights to use Ultralytics YOLO under a separate agreement with Ultralytics or one of its authorized licensees. [Request an Enterprise License](https://www.ultralytics.com/license#license-form) for your device, or use the [license checker for Hailo devices](https://www.ultralytics.com/license#license-qualification-survey).
