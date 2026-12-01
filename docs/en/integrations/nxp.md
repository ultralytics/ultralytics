---
title: NXP i.MX95 Export with Neutron
description: Export and run Ultralytics YOLO models on the NXP i.MX95 Neutron NPU with INT8 calibration, Python and CLI examples, and deployment guidance.
keywords: YOLO26, NXP i.MX 95, NXP YOLO, YOLO26 NXP, i.MX95 NPU, eIQ Neutron NPU, Neutron SDK, eiq-neutron-sdk, NeutronGraph, NXP model export, INT8 quantization, LiteRT, TensorFlow Lite, libneutron_delegate, embedded object detection, edge AI, Ultralytics Platform
comments: true
---

# NXP i.MX95 Export with Neutron

The [NXP i.MX 95](https://www.nxp.com/products/i.MX95) applications processor pairs six Arm Cortex-A55 cores with the eIQ Neutron [NPU](https://www.ultralytics.com/glossary/neural-processing-unit-npu). Exporting an [Ultralytics YOLO26](../models/yolo26.md) model with `format="nxp"` calibrates it to [INT8](https://www.ultralytics.com/glossary/model-quantization) with the [LiteRT](litert.md) export, then compiles it with the NXP eIQ Neutron SDK 3.3.0 into a single `yolo26n_nxp.tflite` file, a TensorFlow Lite model in which `NeutronGraph` operators hold the parts that run on the NPU. The export runs on an x86-64 Linux computer and needs no NXP hardware.

This target is distinct from [Sony IMX500](sony-imx500.md) (`format="imx"`). NXP i.MX8M Plus, i.MX93, and other NXP processors use different accelerator stacks; an i.MX95 artifact is not interchangeable with those targets.

## At a Glance

| Property          | Details                                                                                                                                                                             |
| ----------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `format` argument | `nxp`                                                                                                                                                                               |
| Output            | `yolo26n_nxp.tflite`, one file with the [metadata](#output-format) inside. The calibrated `yolo26n_int8.tflite` that the compiler reads stays next to it                            |
| Runs on           | The eIQ Neutron NPU of the NXP i.MX 95, with the operators that the compiler does not map to the NPU on its Arm CPU                                                                 |
| Runtime           | The TensorFlow Lite runtime (`tflite_runtime`) with NXP's Neutron delegate `libneutron_delegate.so`, driver, and firmware on the board, for a BSP compatible with Neutron SDK 3.3.0 |
| Precision         | INT8 only, calibrated on images from `data`. YOLO26n is 3.0 MB                                                                                                                      |
| Export host       | Linux x86-64 with Python 3.10 to 3.14. Not macOS, Windows, or ARM64 Linux. The export runs on the CPU and needs no GPU and no i.MX 95 board                                         |

## Quickstart

Install the Ultralytics package with the LiteRT export packages and the Neutron SDK from NXP's package index, in a virtual environment on an x86-64 Linux computer:

```bash
python3 -m venv nxp-env && source nxp-env/bin/activate
pip install "ultralytics[export-litert]" eiq-neutron-sdk==3.3.0 --extra-index-url https://eiq.nxp.com/repository
```

The `export-litert` extra installs `litert-torch`, `ai-edge-litert`, and `ai-edge-quantizer`, and pip then picks a PyTorch version that `litert-torch` accepts, so the first export installs nothing. With a plain `pip install ultralytics`, the first export installs the missing packages itself, including `eiq-neutron-sdk==3.3.0` from NXP's index, and can fail once if that replaces PyTorch, see [Limitations](#limitations-and-troubleshooting). The export has these version requirements:

| Requirement         | Version                                                                                                                                                                                         |
| ------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Python              | 3.10 to 3.14, the versions that `eiq-neutron-sdk` 3.3.0 has packages for and `litert-torch` supports. Exports ran with every version from 3.10 to 3.14                                          |
| Operating system    | Linux x86-64 with glibc 2.31 or newer. `eiq-neutron-sdk` 3.3.0 also has Windows x64 packages, but Ultralytics exports only on Linux x86-64, see [Limitations](#limitations-and-troubleshooting) |
| `eiq-neutron-sdk`   | Exactly 3.3.0, from `https://eiq.nxp.com/repository`. The board runtime must be compatible with this version, which was not checked on a board                                                  |
| `litert-torch`      | 0.10.0 or newer                                                                                                                                                                                 |
| `torch`             | The range the installed `litert-torch` accepts: 2.4.0 or newer and below 2.15.0 for 0.10.0                                                                                                      |
| `ai-edge-litert`    | 2.3.0 or newer                                                                                                                                                                                  |
| `ai-edge-quantizer` | 0.10.0 or newer                                                                                                                                                                                 |

For other installation methods, see the [installation guide](../quickstart.md). Then export your model:

!!! example "Export"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a YOLO26 model
        model = YOLO("yolo26n.pt")

        # Export the model to NXP i.MX 95 format, calibrated to INT8
        model.export(format="nxp")  # creates 'yolo26n_nxp.tflite' and 'yolo26n_int8.tflite'
        ```

    === "CLI"

        ```bash
        # Export a YOLO26n PyTorch model to NXP i.MX 95 format, calibrated to INT8
        yolo export model=yolo26n.pt format=nxp # creates 'yolo26n_nxp.tflite' and 'yolo26n_int8.tflite'
        ```

On a shared AMD EPYC 9655 server, exports of YOLO26n took 14 to 16 s with the packages installed, of which the Neutron compiler took 3 to 4 s (`Conversion time` in its log). YOLO26x took 169 to 187 s, of which the compiler took 127 to 136 s, on 8 CPUs of the same server. Without `data`, the export calibrates on the default dataset of the task, the 128 images of `coco128.yaml` for detection; calibrate on images from your deployment data before you ship the model, see [Calibration](#calibration).

The compiled model runs only on the i.MX 95 board, so check the accuracy of the export on the export host with the INT8 model that the compiler read. Ultralytics loads `yolo26n_int8.tflite` with LiteRT on the CPU:

!!! example "Validate the INT8 model on the export host"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load the calibrated INT8 model that the Neutron compiler read
        model = YOLO("yolo26n_int8.tflite")

        # Validate accuracy on the COCO8 dataset on the export host
        metrics = model.val(data="coco8.yaml")
        ```

    === "CLI"

        ```bash
        # Validate the calibrated INT8 model on the export host
        yolo val model=yolo26n_int8.tflite data=coco8.yaml
        ```

This does not run the `NeutronGraph` operators of `yolo26n_nxp.tflite`, so it shows the accuracy cost of INT8 calibration but not the result on the NPU. To predict and validate with the compiled model, see [Deploy on i.MX95](#deploy-on-imx95).

### Platform

In [Ultralytics Platform](../platform/train/models.md), open a model's **Export** tab and select **NXP**. Choose the image size and download the compiled `_nxp.tflite` artifact when the export completes. Platform runs the compiler on its CPU workers; an NXP board is needed only for deployment and performance measurements. See the [Platform model export walkthrough](https://www.ultralytics.com/blog/how-to-export-ultralytics-yolo-models-using-ultralytics-platform) for the general workflow.

Platform displays INT8 as a fixed setting and uses the exporter's default calibration dataset for the model's task. It does not currently expose calibration `data` or `fraction` controls. Use the Python or CLI export examples above to calibrate with your own representative images.

## Supported Tasks

Ultralytics NXP export compiles models of all seven tasks: [detection](../tasks/detect.md), [segmentation](../tasks/segment.md), [semantic segmentation](../tasks/semantic.md), [depth estimation](../tasks/depth.md), [classification](../tasks/classify.md), [pose estimation](../tasks/pose.md), and [OBB](../tasks/obb.md). Semantic segmentation and depth estimation are available only with [YOLO26](../models/yolo26.md), the only family that ships those heads. The YOLO26n checkpoint of every task compiled with `NeutronGraph` operators, and so did [YOLO11](../models/yolo11.md) and [YOLOv8](../models/yolov8.md) detection, segmentation, classification, pose, and OBB models and [YOLOv10](../models/yolov10.md) detection. None of these exports ran on an i.MX 95 board; the INT8 model of every YOLO26n task was validated on the export host, see [Benchmarks](#benchmarks). [RT-DETR](../models/rtdetr.md) does not export, see [Limitations and Troubleshooting](#limitations-and-troubleshooting).

## Export Arguments

| Argument   | Type                      | Default         | Description                                                                                                                                                                                                                                                                                                                                                                                   |
| ---------- | ------------------------- | --------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `format`   | `str`                     | `'nxp'`         | Target format for the exported model, defining compatibility with various deployment environments.                                                                                                                                                                                                                                                                                            |
| `imgsz`    | `int` or `tuple`          | checkpoint size | Image size of the model input, fixed in the compiled file: an integer for square images or a tuple `(height, width)`. When not passed, the export uses the size the checkpoint was trained at. The official YOLO26 checkpoints use `640` for detect and segment, `640` (ADE20K) or `1024` (Cityscapes) for semantic, `768` for depth, `224` for classify, `640` for pose, and `1024` for OBB. |
| `quantize` | `int` or `str`            | `None`          | Precision. Unset and `8` build INT8, the only precision; `16`, `32`, `'w8a16'`, and `'w8a32'` raise an error, see [Precision](#precision). Replaces the deprecated `half`/`int8` flags.                                                                                                                                                                                                       |
| `data`     | `str`                     | `None`          | Dataset YAML with the calibration images; classification instead takes a dataset directory or a built-in dataset name. Calibration reads the images of the `val` split unless `split` is set. If omitted, Ultralytics uses the default calibration dataset of the task, see [Calibration](#calibration).                                                                                      |
| `split`    | `str`                     | `'val'`         | Dataset split whose images calibrate the model, for example `'train'`.                                                                                                                                                                                                                                                                                                                        |
| `fraction` | `float`, `int`, or `list` | `1.0`           | Calibration subset: a ratio, an image count (integers above `1`), or a `[train, val, test]` list, from which the entry of the calibration split (`val` unless `split` is set) is used.                                                                                                                                                                                                        |
| `nms`      | `bool`, optional          | `None`          | Has no effect: `True` logs a warning, and `False` keeps the raw output, see [Output Format](#output-format).                                                                                                                                                                                                                                                                                  |
| `device`   | `str`                     | `None`          | The export always runs on the CPU, whatever value is passed.                                                                                                                                                                                                                                                                                                                                  |

For the arguments shared by all formats, see the [Export mode documentation](../modes/export.md).

### Precision

The LiteRT step quantizes the model to 8-bit weights and 8-bit activations, and the Neutron compiler maps the INT8 operators to the NPU. There is no FP32 or FP16 export:

| `quantize`              | Result                                                                                                                   |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| unset, `8`, or `'int8'` | INT8 model. YOLO26n is 3.0 MB. Without `quantize`, the export logs `nxp export requires INT8 quantization, enabling it.` |
| `16` or `'fp16'`        | Fails with `quantize=16 (FP16) is not supported; format='nxp' supports quantize=8 (INT8).`                               |
| `32`                    | Fails with `quantize=32 (FP32) is not supported; format='nxp' supports quantize=8 (INT8).`                               |
| `'w8a16'`               | Fails with `quantize='w8a16' is not supported; format='nxp' supports quantize=8 (INT8).`                                 |
| `'w8a32'`               | Fails with `quantize='w8a32' is not supported; format='nxp' supports quantize=8 (INT8).`                                 |

For detection, segmentation, classification, pose, and OBB models, the LiteRT step keeps the output convolutions and the decoding of the head in FP32, and gives the classification `Linear` layer INT8 weights with float outputs, because INT8 outputs clip class scores and put boxes and scores under one coarse scale. The Neutron compiler leaves these FP32 operators to the CPU of the i.MX 95 and logs `Graph "main" has FLOAT operators which are NOT supported! This can result in low conversion ratio!` Semantic segmentation and depth models are quantized completely: only their input and output are `float32`.

### Calibration

The LiteRT step calibrates the INT8 activation ranges on the images of the `val` split of `data`, or of the split set with `split`, resized and padded to the export size (classification images are resized and center-cropped), and the Neutron compiler then maps the calibrated INT8 model without further calibration. Without `data`, Ultralytics uses the default calibration dataset of the task, downloaded on first use:

| Task     | Default `data`     | Calibration images |
| -------- | ------------------ | ------------------ |
| Detect   | `coco128.yaml`     | 128                |
| Segment  | `coco128-seg.yaml` | 128                |
| Semantic | `cityscapes8.yaml` | 4                  |
| Depth    | `depth8.yaml`      | 4                  |
| Classify | `imagenet100`      | 102                |
| Pose     | `coco8-pose.yaml`  | 4                  |
| OBB      | `dota128.yaml`     | 128                |

Pass `data` with images that look like your deployment scene, with its camera, lighting, and object sizes:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n.pt")

        # Calibrate on the 128 images of COCO128; replace coco128.yaml with your own dataset
        model.export(format="nxp", data="coco128.yaml")  # creates 'yolo26n_nxp.tflite'
        ```

    === "CLI"

        ```bash
        # Calibrate on the 128 images of COCO128; replace coco128.yaml with your own dataset
        yolo export model=yolo26n.pt format=nxp data=coco128.yaml # creates 'yolo26n_nxp.tflite'
        ```

- **Calibration split**: calibration reads the `val` split of `data` by default. Pass `split="train"` to calibrate on the training images instead, and keep the images you validate on out of the calibration set.
- **`fraction`**: limits the calibration images: `fraction=0.25` calibrated on 32 of the 128 images of `coco128.yaml`, and `fraction=10` on 10.
- **Calibration size warning**: below 300 images the export logs, for example, `>300 images recommended for INT8 calibration, found 128 images.`
- **Depth estimation**: the default `depth8.yaml` holds 4 calibration images. YOLO26n depth calibrated on them reached a delta1 of 56.0 to 74.8 on the NYU Depth V2 validation set in 6 exports, against 78.3 for the PyTorch model; calibrated on 300 or all 795 NYU training images it reached 77.4 and 77.1, in one export each. The output of the depth head is INT8 up to its last operator, so its range is fixed by the depths the model predicted on the calibration images: it tops out at 2.1 to 3.7 m in the default exports and 4.8 m with the NYU training images, while 17.5% of the valid NYU validation pixels lie beyond 3.74 m, the highest of the default ceilings. See [Benchmarks](#benchmarks).
- **Repeatability**: two exports with the same arguments gave INT8 models with different quantization scales and different accuracy, so validate the export you deploy; [Benchmarks](#benchmarks) lists every export measured. The compiler statistics were the same for repeated exports and changed by one operator with other calibration images, for example 408 of 512 operators on the NPU with `coco8.yaml`.

## Output Format

The export writes two files next to the checkpoint:

| File                  | Contents                                                                                                                                                                                                                                                                                                      |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `yolo26n_nxp.tflite`  | The compiled model for the i.MX 95: a TensorFlow Lite flatbuffer in which `NeutronGraph` custom operators replace the subgraphs that run on the NPU, plus the TensorFlow Lite operators that run on the CPU, and a `metadata.json` entry with the class names, task, image size, stride, and export arguments |
| `yolo26n_int8.tflite` | The calibrated INT8 LiteRT model that the compiler read, with the same metadata. It runs on any CPU with LiteRT and does not run on the NPU                                                                                                                                                                   |

Both files take one RGB image as a `float32` array of shape `(1, 3, height, width)`, channels first, with values from 0 to 1, and return `float32` outputs; the batch size is always 1. The compiled file converts the input to INT8 for the NPU and the outputs back to `float32` with its own operators. The outputs below are those of the official YOLO26n checkpoints at their default export size, with the Cityscapes checkpoint `yolo26n-sem.pt` for semantic segmentation. They are the same for `nms=None`, `nms=True`, and `nms=False`:

| Task     | Default `imgsz` | Output                                                  | `_nxp.tflite` (MB) | `_int8.tflite` (MB) |
| -------- | --------------- | ------------------------------------------------------- | ------------------ | ------------------- |
| Detect   | `640`           | `(1, 84, 8400)`                                         | 3.0                | 3.1                 |
| Segment  | `640`           | `(1, 116, 8400)` and `(1, 32, 160, 160)`                | 3.4                | 3.4                 |
| Semantic | `1024`          | `(1, 19, 1024, 1024)`, a score for each class and pixel | 2.7                | 1.8                 |
| Depth    | `768`           | `(1, 1, 768, 768)`, depth map                           | 5.6                | 5.6                 |
| Classify | `224`           | `(1, 1000)`, class probabilities                        | 3.0                | 3.1                 |
| Pose     | `640`           | `(1, 56, 8400)`                                         | 3.6                | 3.7                 |
| OBB      | `1024`          | `(1, 20, 21504)`                                        | 3.5                | 3.2                 |

- **Raw output**: for each anchor the box center x, center y, width, and height, then the class scores, then the values of the task (32 mask coefficients, 17 x 3 keypoint values, or the OBB angle in radians). The LiteRT step divides the box coordinates and keypoints by the input size so that INT8 keeps the score resolution, so they range from 0 to 1: multiply them by the input width and height, then apply NMS. `YOLO()` does both.
- **`nms`**: `nms=True` logs `format=nxp does not support embedded NMS; using nms=None.` For YOLO26 detection, segmentation, pose, and OBB models, `nms=False` logs `This export format does not support end2end models, disabling the end2end branch.` Both write the raw output.
- **Segmentation**: the second output holds the mask prototypes.
- **Semantic segmentation**: the output holds a score for each class and pixel, so take the argmax over the class axis in your own code.
- **Metadata**: `metadata.json` is a zip entry appended to the `.tflite` flatbuffer. Its keys include `names`, `task`, `imgsz`, `stride`, `batch`, `end2end`, `args`, and, for pose models, `kpt_shape`. TensorFlow Lite runtimes ignore it.

## Deploy

Copy `yolo26n_nxp.tflite` to the i.MX 95 board, which needs NXP's TensorFlow Lite runtime and Neutron delegate, see [Deploy on i.MX95](#deploy-on-imx95). `YOLO("yolo26n_nxp.tflite")` loads the file with `tflite_runtime.interpreter` and the delegate `libneutron_delegate.so`, which runs the `NeutronGraph` operators on the NPU; the other operators run on the CPU of the board. This follows from the Ultralytics code and was not run on a board. These points were checked on the export host:

- **No TensorFlow Lite runtime**: on a computer without `tflite_runtime`, `YOLO("yolo26n_nxp.tflite")` loads, but its first prediction fails with `ModuleNotFoundError: No module named 'tflite_runtime'`.
- **No Neutron delegate**: with `tflite-runtime` 2.14.0 from PyPI installed on x86-64 Linux, the first prediction fails with `OSError: libneutron_delegate.so: cannot open shared object file: No such file or directory`.
- **File name**: Ultralytics recognizes the format by `_nxp.tflite` in the file name. A copy renamed to `yolo26n_npu.tflite` was treated as a LiteRT model, and its first prediction failed with `Encountered unresolved custom op: NeutronGraph.`, because the LiteRT runtime has no `NeutronGraph` operator.
- **The INT8 model**: `YOLO("yolo26n_int8.tflite")` runs on the CPU of any computer with LiteRT, also on the export host. It does not use the NPU.
- **Fixed input shape**: the model has a batch size of 1 and the input size of the export, which Ultralytics reads from the metadata; export again to change the image size.
- **`device`**: an export with `device=0` on a server with a visible NVIDIA GPU ran on the CPU and wrote the same files.

### Deploy on i.MX95

Install the TensorFlow Lite runtime, `libneutron_delegate.so`, Neutron driver, and firmware supplied by NXP for a BSP compatible with **Neutron SDK 3.3.0**. Follow [NXP's deployment guide](https://community.nxp.com/t5/FRDM-Training-Hub/FRDM-i-MX-95-Pro-Hands-On-NPU-Inference-with-eIQ-Neutron/ta-p/2419604) for board setup and runtime compatibility.

The Ultralytics runtime loads the board's `tflite_runtime` and Neutron delegate. Keep the `_nxp.tflite` suffix so Ultralytics selects the NXP runtime. Run the following [prediction](../modes/predict.md) and [validation](../modes/val.md) examples on the board. They were not run on an i.MX 95 board for this page:

!!! example "Predict with an NXP model"

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n_nxp.tflite")
        results = model.predict("https://ultralytics.com/images/bus.jpg", imgsz=640)
        ```

    === "CLI"

        ```bash
        yolo predict model=yolo26n_nxp.tflite source=https://ultralytics.com/images/bus.jpg imgsz=640
        ```

!!! example "Validate an NXP model"

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n_nxp.tflite")
        metrics = model.val(data="coco128.yaml", imgsz=640, batch=1)
        ```

    === "CLI"

        ```bash
        yolo val model=yolo26n_nxp.tflite data=coco128.yaml imgsz=640 batch=1
        ```

For a direct TensorFlow Lite benchmark, use the board's benchmark executable. This command was not run for this page:

```bash
benchmark_model --graph=yolo26n_nxp.tflite --external_delegate_path=/usr/lib/libneutron_delegate.so
```

### Deployment Guides

- **[NXP FRDM i.MX 95 NPU hands-on guide](https://community.nxp.com/t5/FRDM-Training-Hub/FRDM-i-MX-95-Pro-Hands-On-NPU-Inference-with-eIQ-Neutron/ta-p/2419604)**: NXP's board setup and Neutron runtime walkthrough.
- **[NXP i.MX 95 product page](https://www.nxp.com/products/i.MX95)**: the processor, its NPU, and NXP's software for it.
- **[Model deployment best practices](../guides/model-deployment-practices.md)**: plan the application-level validation on the target.
- **[Model deployment options](../guides/model-deployment-options.md)**: compare NXP with the other export formats.

## Operator Coverage and Performance

The Neutron compiler replaces the subgraphs it can map with `NeutronGraph` operators, which run on the NPU, and leaves the other operators to TensorFlow Lite on the CPU. A successful export does **not** mean that every operator runs on the NPU. Ultralytics calls the compiler with `--dump-statistics`, so the export log ends with its statistics: the operators converted, the number of NPU partitions, the memory, and an estimate of the NPU cycles. For the official YOLO26n checkpoints at their default export size and with the default calibration:

| Task     | `imgsz` | Operators on the NPU | NPU partitions | CPU operators | NPU estimate (ms) | Data memory (MB) | Weights (MB) |
| -------- | ------- | -------------------- | -------------- | ------------- | ----------------- | ---------------- | ------------ |
| Detect   | `640`   | 409 of 513 (80%)     | 5              | 104           | 8.8               | 6.1              | 2.9          |
| Segment  | `640`   | 461 of 585 (79%)     | 5              | 124           | 12.5              | 9.5              | 3.4          |
| Semantic | `1024`  | 266 of 301 (88%)     | 2              | 35            | 47.6              | 123.6            | 2.7          |
| Depth    | `768`   | 384 of 455 (84%)     | 8              | 71            | 42.3              | 11.8             | 5.6          |
| Classify | `224`   | 163 of 199 (82%)     | 3              | 36            | 0.7               | 0.8              | 2.9          |
| Pose     | `640`   | 432 of 557 (78%)     | 5              | 125           | 10.2              | 6.1              | 3.7          |
| OBB      | `1024`  | 427 of 551 (77%)     | 3              | 124           | 26.8              | 15.7             | 3.5          |

- **Operators on the NPU**: `Operator conversion ratio` in the log, the converted operators out of the compiler's `Number of operators total`.
- **CPU operators**: the TensorFlow Lite operators left outside the `NeutronGraph` operators in the compiled file. In every task they include the `BATCH_MATMUL` and `SOFTMAX` operators of the attention block, `RESHAPE` and `TRANSPOSE` layout changes, and the INT8/`float32` conversions at the input and output; for detection, segmentation, pose, and OBB also the FP32 head convolutions described in [Precision](#precision), for depth the `RESIZE_BILINEAR` upsampling, and for classification the `FULLY_CONNECTED` layer.
- **NPU estimate**: `Latency estimation` in the log, the compiler's cycle count of the NPU work at the 1000 MHz it assumes. The compiler notes that its cycle counts are pure NPU compute and exclude register programming, CPU computation, and cache coherency; they also exclude the CPU operators, preprocessing, and postprocessing.
- **Memory**: `Total data` (inputs, outputs, and intermediate tensors) and `Total weights` from the overall statistics of the graph.

Other model families split differently. Each line is the default export at 640 pixels:

| Detection model | Operators on the NPU | NPU partitions | NPU estimate (ms) |
| --------------- | -------------------- | -------------- | ----------------- |
| YOLO26n         | 409 of 513 (80%)     | 5              | 8.8               |
| YOLO11n         | 360 of 442 (81%)     | 3              | 9.4               |
| YOLOv8n         | 279 of 333 (84%)     | 1              | 9.2               |
| YOLOv10n        | 333 of 415 (80%)     | 3              | 9.3               |

These estimates do not include the CPU part of the model or the transfers between CPU and NPU, so they are a lower bound for the NPU work only. Measure complete frame latency, peak RAM, and deployment storage on the target board; theoretical TOPS and compiled file size cannot determine those values.

The share of operators on the NPU and the NPU estimate of YOLO26 detection models at other image sizes, as `operators on the NPU / NPU estimate in ms`. The compiler runs on one CPU core: it took 127 to 136 s for YOLO26x at 640, and its compilation of YOLO26x at 1280 did not finish within the 2 hours that the run allowed:

| Model   | `256`      | `320`      | `384`      | `448`       | `512`       | `576`       | `640`       | `1280`              | `(480, 640)` |
| ------- | ---------- | ---------- | ---------- | ----------- | ----------- | ----------- | ----------- | ------------------- | ------------ |
| YOLO26n | 80% / 1.4  | 80% / 2.1  | 80% / 2.6  | 80% / 3.9   | 79% / 5.1   | 80% / 6.7   | 80% / 8.8   | 80% / 44.6          | 80% / 6.3    |
| YOLO26s | 80% / 3.4  | 80% / 5.3  | 80% / 7.8  | 80% / 10.9  | 79% / 14.3  | 80% / 19.6  | 80% / 26.8  | 80% / 127.8         | 80% / 17.5   |
| YOLO26m | 81% / 9.4  | 81% / 19.0 | 81% / 28.2 | 81% / 39.5  | 81% / 57.0  | 81% / 70.9  | 81% / 90.5  | 81% / 359.2         | 81% / 62.6   |
| YOLO26l | 83% / 11.9 | 84% / 19.6 | 83% / 34.5 | 84% / 48.0  | 83% / 66.3  | 84% / 83.8  | 83% / 105.7 | 83% / 449.6         | 84% / 72.5   |
| YOLO26x | 83% / 24.9 | 84% / 43.8 | 83% / 85.0 | 84% / 110.8 | 83% / 115.5 | 84% / 196.5 | 83% / 234.3 | not finished in 2 h | 84% / 172.6  |

The share of operators on the NPU stayed between 79% and 84% at every size measured, so the input size changes the NPU work much more than the share of operators that the compiler maps.

## Limitations and Troubleshooting

- **Export host**: Ultralytics NXP export runs only on x86-64 Linux. On macOS the export stops with `AssertionError: NXP export is only supported on Linux x86_64.` before it installs anything. The same check stops it on ARM64 Linux, where `eiq-neutron-sdk` has no packages, and on Windows, although `eiq-neutron-sdk` 3.3.0 has Windows x64 packages; neither was run for this page. Export on an x86-64 Linux computer or with [Ultralytics Platform](#platform).
- **Python 3.9**: `pip install eiq-neutron-sdk==3.3.0` fails with `ERROR: Could not find a version that satisfies the requirement eiq-neutron-sdk==3.3.0 (from versions: none)`, and the export fails with `No module named 'litert_torch'`, because `litert-torch` needs Python 3.10 or newer. Use Python 3.10 to 3.14.
- **First export after `pip install ultralytics`**: when the export installs `litert-torch` and replaces a PyTorch version that `litert-torch` does not accept, Ultralytics logs `Restart runtime or rerun command for updates to take effect` and the export fails with `duplicate registrations for aten.miopen_batch_norm.default`. Run the export again, or install with the command in the [Quickstart](#quickstart).
- **Automatic installation turned off**: with `YOLO_AUTOINSTALL=false` and a plain `pip install ultralytics`, the export logs `Ultralytics requirements ['litert-torch>=0.10.0', 'ai-edge-litert>=2.3.0'] not found, AutoUpdate disabled by YOLO_AUTOINSTALL=False` and fails with `No module named 'litert_torch'`. Install the packages first with the command in the [Quickstart](#quickstart); the export then needs no installation.
- **`batch`, `dynamic`, and other arguments**: `batch` above 1, `dynamic=True`, `optimize=True`, `simplify=False`, and any `opset` fail with the same message, for example `argument 'batch' is not supported for format='nxp'`; the default values pass. The compiled model has a batch size of 1 and a fixed input size.
- **Precision**: only INT8. `quantize=16`, `32`, `'w8a16'`, and `'w8a32'` fail before the export starts, see [Precision](#precision).
- **Embedded NMS and the NMS-free head**: `nms=True` and `nms=False` both write the raw output, which needs NMS, see [Output Format](#output-format). For models without an NMS-free head, such as YOLO11, `nms=False` logs `This model has no one-to-one head; using one-to-many outputs.`
- **RT-DETR**: the export of `rtdetr-l.pt` fails in the LiteRT step with `INVALID_ARGUMENT: Failed to serialize StableHLO to plugin version 1.19.0;` followed by the graph that could not be serialized.
- **YOLO-World**: `yolov8s-worldv2.pt` compiled, but logged `YOLOWorldv2 models (i.e. 'yolov8s-worldv2.pt') only support export to (torchscript, onnx, openvino, engine, coreml) formats.`, and its INT8 model found no objects on `bus.jpg`, where the PyTorch model found 6 and its FP32 LiteRT export 5.
- **Checkpoints trained with `quantize=8`**: a checkpoint fine-tuned with [quantization-aware training](../modes/export.md#quantization-aware-training) fails with `format='nxp' cannot export a QAT model: its Q/DQ ranges are only read by the 'onnx' and 'engine' backends. Export a non-QAT checkpoint to this format instead.`
- **Calibration with the default dataset**: the default datasets of semantic segmentation, depth estimation, and pose estimation hold 4 images, and depth lost the most accuracy with them, see [Calibration](#calibration). Pass `data` with images of your deployment scene.
- **Output files**: every export of one checkpoint writes the same `yolo26n_nxp.tflite` and `yolo26n_int8.tflite`, whatever its `imgsz` or `data`, and replaces existing files. Rename them before you export a second variant, and keep `_nxp.tflite` at the end of the compiled file's name.
- **Inference on the export host**: predictions with `YOLO("yolo26n_nxp.tflite")` fail without NXP's runtime, see [Deploy](#deploy). Validate `yolo26n_int8.tflite` on the export host instead, as in the [Quickstart](#quickstart); it does not run the `NeutronGraph` operators.
- **Runtime version**: a file compiled with Neutron SDK 3.3.0 needs a board runtime, Neutron delegate, driver, and firmware compatible with that SDK version. This was not checked on a board for this page.

For other errors, see the [Common Issues guide](../guides/yolo-common-issues.md).

## Benchmarks

No i.MX 95 board was available for this page, so the latency, accuracy, and memory of the compiled model on the NPU were not measured. The [compiler estimates](#operator-coverage-and-performance) are not latency measurements.

The table compares the PyTorch checkpoint with the INT8 model that the Neutron compiler read, `yolo26n_int8.tflite` from two default exports with the default calibration dataset of the task (six for depth), run on the CPU of the export host, an AMD EPYC 9655 server, on the full validation set of each task. It shows what INT8 calibration costs; it does not run the `NeutronGraph` operators, so the compiled model on the NPU can differ:

| Task     | Dataset (images)          | Metric        | PyTorch | INT8 model, each export | Change        |
| -------- | ------------------------- | ------------- | ------- | ----------------------- | ------------- |
| Detect   | COCO val2017 (5,000)      | mAP50-95      | 40.4    | 39.5 / 39.7             | -0.9 to -0.7  |
| Segment  | COCO val2017 (5,000)      | mask mAP50-95 | 34.4    | 33.5 / 33.5             | -0.9          |
| Semantic | Cityscapes val (500)      | mIoU          | 71.3    | 71.1 / 71.0             | -0.3 to -0.2  |
| Depth    | NYU Depth V2 val (654)    | delta1        | 78.3    | 56.0 to 74.8            | -22.3 to -3.5 |
| Classify | ImageNet val (50,000)     | top-1         | 71.4    | 70.5 / 70.5             | -0.9          |
| Pose     | COCO-Pose val2017 (2,346) | pose mAP50-95 | 56.8    | 53.0 / 54.7             | -3.8 to -2.1  |
| OBB      | DOTAv1 val (458)          | mAP50-95      | 46.4    | 45.2 / 45.1             | -1.3 to -1.2  |

- **Detection, segmentation, semantic segmentation, classification, pose, and OBB**: the INT8 model scored 0.2 to 3.8 points below PyTorch.
- **Depth estimation**: calibrated on the 4 images of `depth8.yaml`, the INT8 model lost 3.5 to 22.3 points, and the result changed widely from export to export. Calibrated on 300 or all 795 NYU training images it reached a delta1 of 77.4 and 77.1, in one export each, see [Calibration](#calibration).

Sizes of the YOLO26 detection exports at `imgsz=640`, in MB (10^6 bytes), with the compiler's NPU estimate. The export log prints sizes in MiB, as `(2.8 MB)` for `yolo26n_nxp.tflite`:

| Model   | PyTorch | `_int8.tflite` | `_nxp.tflite` | NPU estimate (ms) |
| ------- | ------- | -------------- | ------------- | ----------------- |
| YOLO26n | 5.5     | 3.1            | 3.0           | 8.8               |
| YOLO26s | 20.4    | 10.4           | 10.0          | 26.8              |
| YOLO26m | 44.3    | 21.6           | 21.0          | 90.5              |
| YOLO26l | 53.2    | 26.4           | 25.3          | 105.7             |
| YOLO26x | 118.7   | 57.8           | 57.2          | 234.3             |

Measured with `ultralytics` 8.4.224, `eiq-neutron-sdk` 3.3.0, `litert-torch` 0.10.0, `ai-edge-litert` 2.3.0, `ai-edge-quantizer` 0.10.1, and PyTorch 2.14.1, on Python 3.13. The INT8 models ran at `batch=1`, the size they were exported with. PyTorch ran with `rect=False`, at the same input size as the exported model. The [YOLO26 model page](../models/yolo26.md) lists the accuracy of the PyTorch checkpoints measured with other settings.

## About NXP eIQ Neutron

[NXP](https://www.nxp.com/) designs the i.MX family of applications processors for industrial, automotive, and IoT devices, where [edge AI](https://www.ultralytics.com/blog/understanding-the-real-world-applications-of-edge-ai) runs a model next to the camera. The i.MX 95 adds the eIQ Neutron NPU, and the eIQ Neutron SDK on NXP's package index provides the `neutron-compiler` that converts INT8 TensorFlow Lite models for it. NXP supplies the runtime side, the Neutron delegate, driver, and firmware, with its Linux BSP for the board; the `eiq-neutron-sdk` 3.3.0 package also contains ARM64 builds of `libneutron_delegate.so` and the Neutron driver and the NPU firmware for the i.MX 95.

## FAQ

### Do I need an i.MX 95 board to export a YOLO26 model for the Neutron NPU?

No: Ultralytics calibrates and compiles Ultralytics YOLO26 models for the Neutron NPU on an x86-64 Linux computer without a GPU, and every export on this page ran on a server without NXP hardware. You need the board, with NXP's TensorFlow Lite runtime and Neutron delegate, only to run the compiled `yolo26n_nxp.tflite` file.

### How accurate is a YOLO26 model after NXP INT8 export?

On the export host, the INT8 model of Ultralytics YOLO26n that NXP export compiles scored 0.2 to 3.8 points below the PyTorch model on the full validation sets of detection, segmentation, semantic segmentation, classification, pose, and OBB; depth estimation lost more unless it was calibrated on its own data. These numbers come from `yolo26n_int8.tflite` on a CPU, not from the compiled model on the NPU, which was not run for this page. See [Benchmarks](#benchmarks).

### Does NXP export support i.MX8M Plus or i.MX93?

No: Ultralytics `format="nxp"` targets the **i.MX95 only**. Other NXP processors have different accelerators and deployment toolchains: NXP lists an eIQ Neutron NPU for the i.MX 95, a 2.3 TOPS NPU for the i.MX 8M Plus, and an Arm Ethos-U65 microNPU for the i.MX 93, and the Neutron compiler that Ultralytics calls is run with `--target imx95`; `eiq-neutron-sdk` 3.3.0 has no target for the other two. An i.MX95 Neutron artifact cannot be reused on i.MX8M Plus or i.MX93. The separate `format="imx"` option targets Sony IMX500, not NXP i.MX processors.

### Why do some YOLO operators run on the CPU after NXP export?

The Neutron compiler that Ultralytics calls maps only the INT8 operators it supports to the NPU and leaves the rest in TensorFlow Lite for the CPU: for YOLO26n detection it converted 409 of 513 operators into 5 NPU partitions. The FP32 head outputs, the attention block, layout changes, and postprocessing stay on the CPU, and each switch between CPU and NPU costs time. See [Operator Coverage and Performance](#operator-coverage-and-performance) for every task, then profile the complete application on the board.

### How fast does YOLO26 run on the i.MX 95 NPU?

The latency of Ultralytics YOLO26 models on an i.MX 95 board was not measured for this page. The Neutron compiler estimates 8.8 ms of NPU work for YOLO26n detection at 640 pixels, at the 1000 MHz it assumes, but that estimate excludes the CPU operators, the transfers between CPU and NPU, preprocessing, and postprocessing. Measure the complete frame latency in your application on the board: the `benchmark_model` command in [Deploy on i.MX95](#deploy-on-imx95) times the model alone, without preprocessing and postprocessing.
