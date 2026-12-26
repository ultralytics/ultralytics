---
comments: true
description: Export Ultralytics YOLO models with format="stedgeai" to float or INT8 ONNX for STMicroelectronics STM32 devices, check accuracy on your computer, and compile with ST Edge AI Core.
keywords: YOLO26, ST Edge AI, STEdgeAI, format="stedgeai", STMicroelectronics, STM32, STM32N6, Neural-ART, ST Edge AI Core, STM32 AI Model Zoo, ONNX QDQ, INT8 quantization, whole-graph INT8, calibration, microcontroller, MCU, edge AI, ONNX Runtime, Ultralytics, Ultralytics Platform, YOLO11, ONNX export
---

# ST Edge AI Export for Ultralytics YOLO Models

[ST Edge AI Core](https://dev.st.com/edge-ai-docs/st-edge-ai-core/4.1.0/en/index.html) is the STMicroelectronics toolchain that compiles neural networks into C code for STM32 microcontrollers and microprocessors, including the STM32N6 with its Neural-ART accelerator. Exporting an [Ultralytics YOLO26](../models/yolo26.md) model with `format="stedgeai"` writes a single [ONNX](onnx.md) file shaped for that toolchain: a float model, `yolo26n_stedgeai.onnx`, by default, or a whole-graph INT8 model, `yolo26n_int8_stedgeai.onnx`, with `quantize=8`. Ultralytics runs either file on your computer with ONNX Runtime, so you can measure accuracy with `predict` and `val` before you compile for the device.

!!! note "Validated on the host"

    Ultralytics validates these models with ONNX Runtime on a computer. Measuring accuracy, latency and memory on an STM32 board are steps you run with the ST tools; see [Deploy to STM32](#deploy-to-stm32).

## At a Glance

| Property          | Details                                                                                                                                                            |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `format` argument | `stedgeai`                                                                                                                                                         |
| Output            | `yolo26n_stedgeai.onnx` (float) or `yolo26n_int8_stedgeai.onnx` (`quantize=8`), one ONNX file with the Ultralytics metadata inside                                 |
| Runs on           | STM32 microcontrollers and the STM32N6 Neural-ART accelerator after compilation with ST Edge AI Core. Ultralytics runs the file on your computer with ONNX Runtime |
| Runtime           | ST Edge AI Core generates the C model for the STM32 target; on the export host, ONNX Runtime (`onnxruntime`)                                                       |
| Precision         | FP32 (default) and whole-graph INT8 in the ONNX QDQ format. YOLO26n is 10.0 MB in FP32 and 3.1 MB in INT8                                                          |
| Export host       | Linux and macOS; Windows was not run. See [Quickstart](#quickstart). The export needs no GPU                                                                       |

!!! tip "Export on Ultralytics Platform"

    [Ultralytics Platform](../platform/train/models.md#export-model) exports a trained model to ST Edge AI from the model's **Export** tab, in FP32 or INT8, and the download keeps the `_stedgeai.onnx` ending. Platform calibrates INT8 on the task's default dataset (see [Format Restrictions](../platform/train/models.md#format-restrictions)), so pass `data` in a local export to calibrate on your own images.

## Quickstart

Install the Ultralytics package in a virtual environment, here on Linux or macOS:

```bash
python3 -m venv stedgeai-env && source stedgeai-env/bin/activate
pip install ultralytics
```

The first export installs the ONNX packages it uses: [`onnx`](https://pypi.org/project/onnx/), [`onnxslim`](https://pypi.org/project/onnxslim/), and [`onnxruntime`](https://pypi.org/project/onnxruntime/), which also quantizes INT8 models, together with their dependencies. The export logs `Restart runtime or rerun command for updates to take effect` and still completes in the same run. If no ONNX Runtime build is installed yet, exporting on a CUDA GPU with `device=0` installs `onnxruntime-gpu` instead of `onnxruntime` (below 1.27 with a CUDA 12 build of PyTorch); an installed `onnxruntime` is kept.

To install them before the first export, for example with `YOLO_AUTOINSTALL=false`, run `pip install "ultralytics[export-base]"` instead; float and INT8 exports then install nothing, except `onnxruntime` on ARM64 Linux with Python 3.10 or older, where that extra does not include it. The export has these version requirements:

| Requirement      | Version                                                                                                                                                                                                                                                                                                                      |
| ---------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Python           | 3.8 or newer, as for the Ultralytics package. Float and INT8 exports ran with every version from 3.9 to 3.14                                                                                                                                                                                                                 |
| PyTorch          | 1.8 or newer, as for the Ultralytics package; the export adds no requirement of its own. Exports for this page ran with PyTorch 2.15.0, 2.8.0 on Python 3.9, and 2.14.1 on Python 3.10                                                                                                                                       |
| `onnx`           | 1.12.0 or newer and below 2.0.0, installed by the first export; on macOS, `ultralytics[export-base]` installs a version below 1.18.0 on Python 3.12 and older. Exports ran with 1.23.2, 1.19.1 on Python 3.9, and 1.17.0 on macOS with Python 3.12                                                                           |
| `onnxruntime`    | No version requirement for the export, which needs it to quantize INT8 models; `ultralytics[export-base]` installs a version below 1.20.0 on Python 3.10 and older, none on ARM64 Linux there, and 1.20.0 or newer on 3.11 and newer. Exports and inference ran with 1.32.0, 1.23.2 on Python 3.10, and 1.19.2 on Python 3.9 |
| `onnxslim`       | 0.1.82 or newer, for the default `simplify=True`. Exports ran with 0.1.99                                                                                                                                                                                                                                                    |
| Operating system | Exports for this page ran on Ubuntu 24.04 x86-64 and on macOS 27 with an Apple M4; Windows and ARM64 Linux were not run                                                                                                                                                                                                      |

For other installation methods, see the [installation guide](../quickstart.md). Then export an Ultralytics YOLO26 model and load the exported file to run inference or validate its accuracy:

!!! example "Export"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a YOLO26 model
        model = YOLO("yolo26n.pt")

        # Export a float model
        model.export(format="stedgeai")  # creates 'yolo26n_stedgeai.onnx'

        # Export an INT8 model calibrated on COCO8
        model.export(format="stedgeai", quantize=8, data="coco8.yaml")  # creates 'yolo26n_int8_stedgeai.onnx'
        ```

    === "CLI"

        ```bash
        # Export a float model
        yolo export model=yolo26n.pt format=stedgeai # creates 'yolo26n_stedgeai.onnx'

        # Export an INT8 model calibrated on COCO8
        yolo export model=yolo26n.pt format=stedgeai quantize=8 data=coco8.yaml # creates 'yolo26n_int8_stedgeai.onnx'
        ```

On 32 CPUs of a shared AMD EPYC 9655 server, Python 3.9 to 3.14, the float export of YOLO26n took 1.0 to 1.6 s, and the INT8 export with the default calibration on 4 images 2.9 to 8.1 s; the first export in a new environment, which also installs the packages, took 2.9 to 4.0 s. Calibrating on 300 COCO images instead, limited to 8 CPUs, took 118 s. The exported Ultralytics YOLO26 model runs on the export host, so you can test it there:

!!! example "Predict"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load the exported ST Edge AI model
        model = YOLO("yolo26n_int8_stedgeai.onnx")

        # Run inference
        results = model("https://ultralytics.com/images/bus.jpg")
        ```

    === "CLI"

        ```bash
        # Run inference with the exported ST Edge AI model
        yolo predict model=yolo26n_int8_stedgeai.onnx source='https://ultralytics.com/images/bus.jpg'
        ```

Validate the INT8 Ultralytics YOLO26 model on COCO8 with ONNX Runtime on the export host:

!!! example "Validate"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load the exported ST Edge AI model
        model = YOLO("yolo26n_int8_stedgeai.onnx")

        # Measure INT8 accuracy on the COCO8 dataset
        metrics = model.val(data="coco8.yaml")
        ```

    === "CLI"

        ```bash
        # Measure INT8 accuracy on the COCO8 dataset
        yolo val model=yolo26n_int8_stedgeai.onnx data=coco8.yaml
        ```

## Supported Tasks

The ST Edge AI export supports all seven Ultralytics tasks: [detection](../tasks/detect.md), [segmentation](../tasks/segment.md), [semantic segmentation](../tasks/semantic.md), [depth estimation](../tasks/depth.md), [classification](../tasks/classify.md), [pose estimation](../tasks/pose.md), and [OBB](../tasks/obb.md). Semantic segmentation and depth estimation are available only with [YOLO26](../models/yolo26.md), the only family that ships those heads. For this page, the YOLO26n checkpoint of every task was exported in float and INT8, run on the export host, and validated on the full validation set of its task, see [Benchmarks](#benchmarks). [YOLO11](../models/yolo11.md) and [YOLOv8](../models/yolov8.md) detection, segmentation, pose, and OBB models and the [YOLOv10](../models/yolov10.md) detection model were also exported in float and INT8 and run on the export host. Among the other [Ultralytics models](../models/index.md), RT-DETR and YOLO-NAS models are not supported, see [Limitations and Troubleshooting](#limitations-and-troubleshooting).

## Export Arguments

| Argument   | Type                      | Default         | Description                                                                                                                                                                                                                                                                                                                                                                                                                          |
| ---------- | ------------------------- | --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `format`   | `str`                     | `'stedgeai'`    | Target format for the exported model.                                                                                                                                                                                                                                                                                                                                                                                                |
| `imgsz`    | `int` or `tuple`          | checkpoint size | Image size of the model input: an integer for square images or a tuple `(height, width)`, fixed in the exported file. When not passed, the export uses the size the checkpoint was trained at: for the official YOLO26 checkpoints, `640` for detect and segment, `1024` for semantic models pretrained on Cityscapes, `768` for depth, `224` for classify, `640` for pose, and `1024` for OBB. OBB models require a square `imgsz`. |
| `quantize` | `int` or `str`            | `None`          | Precision: `32` or unset for a float model, `8` (also spelled `'int8'` or `'w8a8'`) for a whole-graph INT8 model. Other values fail, see [Precision](#precision). Replaces the deprecated `half`/`int8` flags.                                                                                                                                                                                                                       |
| `data`     | `str`                     | `None`          | Dataset whose images calibrate the INT8 model: a dataset YAML, or a dataset directory or built-in dataset name for classification. Without it, `quantize=8` calibrates on the default dataset of the task, see [Calibration](#calibration). Ignored for float exports.                                                                                                                                                               |
| `fraction` | `float`, `int`, or `list` | `1.0`           | Calibration subset: a ratio, an image count (integers above `1`), or a `[train, val, test]` list, from which the entry of the calibration split is used.                                                                                                                                                                                                                                                                             |
| `opset`    | `int`                     | `None`          | ONNX opset. If not set, the export uses opset 18 with PyTorch 2.4 or newer, 17 with 1.13 to 2.3, and 12 to 15 with older versions, capped at the newest opset that the installed `onnx` supports. For INT8, see the opset note in [Precision](#precision).                                                                                                                                                                           |
| `simplify` | `bool`                    | `True`          | Simplifies the ONNX graph with `onnxslim` before quantization.                                                                                                                                                                                                                                                                                                                                                                       |
| `nms`      | `bool`, optional          | `None`          | Accepted for compatibility; every value writes the same raw output without NMS, see [Output Format](#output-format).                                                                                                                                                                                                                                                                                                                 |
| `device`   | `str`                     | `None`          | Device that runs the PyTorch model while the export traces it, such as `cpu` or `0` for the first CUDA GPU.                                                                                                                                                                                                                                                                                                                          |

`batch` and `dynamic` accept only their defaults, see [Limitations and Troubleshooting](#limitations-and-troubleshooting). For the arguments shared by all formats, see the [Export mode documentation](../modes/export.md).

### Precision

| `quantize`                     | Result                                                                                                             |
| ------------------------------ | ------------------------------------------------------------------------------------------------------------------ |
| unset, `32`, or `'fp32'`       | Float model, `yolo26n_stedgeai.onnx`. YOLO26n is 10.0 MB                                                           |
| `8`, `'int8'`, or `'w8a8'`     | Whole-graph INT8 model, `yolo26n_int8_stedgeai.onnx`. YOLO26n is 3.1 MB; the three spellings write the same model  |
| `16`, `'fp16'`, or `half=True` | Fails with `quantize=16 (FP16) is not supported; format='stedgeai' supports quantize=8 (INT8), 32 or None (FP32).` |
| `'w8a16'`                      | Fails with `quantize='w8a16' is not supported; format='stedgeai' supports quantize=8 (INT8), 32 or None (FP32).`   |
| `'w8a32'`                      | Fails with `quantize='w8a32' is not supported; format='stedgeai' supports quantize=8 (INT8), 32 or None (FP32).`   |

With `quantize=8`, Ultralytics quantizes the model with [ONNX Runtime](https://onnxruntime.ai/) static quantization, using the scheme that ST Edge AI Core [recommends](https://dev.st.com/edge-ai-docs/st-edge-ai-core/4.1.0/en/docs/user-manual/core-quantization.html) for ONNX models:

- **Format**: QDQ, with QuantizeLinear and DequantizeLinear nodes around every operator.
- **Weights**: signed INT8, symmetric (zero point 0), per channel: in YOLO26n, the weights of all 102 convolutions. Biases are INT32.
- **Activations**: signed INT8, asymmetric, one scale per tensor. With the per-channel weights this is the "ss/sa per channel" scheme that ST Edge AI Core lists for STM32 targets with the Neural-ART accelerator.
- **Calibration**: MinMax over the calibration images, preprocessed exactly as during Ultralytics validation.
- **Opset**: the weights are quantized per channel only at `opset` 13 or higher; at 12 and below the export quantizes them per tensor, which the ST Edge AI Core documentation lists as not recommended and not tested. The default opset is per channel with PyTorch 1.10 or newer; with PyTorch 1.8 and 1.9 it is 12, so pass `opset=13` or higher there.

Unlike the standard [ONNX `quantize=8` export](onnx.md#int8-quantization), which quantizes only `Conv`, `Gemm`, and `MatMul` nodes outside the head's output layers and leaves every other op in float, including those that assemble the output, every operator of the ST Edge AI INT8 model is quantized, except that in OBB models one subtraction of the head, `/model.23/Sub` in YOLO26n-obb, passes a float output to the division that follows it. To quantize with the ST tools instead, export the float model and pass it to the [STM32 AI Model Zoo Services](https://github.com/STMicroelectronics/stm32ai-modelzoo-services).

### Calibration

Without `data`, `quantize=8` logs `INT8 export requires a missing 'data' arg for calibration. Using default 'data=coco8.yaml'.`, with the default dataset of the task in place of `coco8.yaml`, and calibrates on the `split` of that dataset, `val` by default: 4 images of COCO8, COCO8-seg, Cityscapes8, and Depth8, 12 of ImageNet10 for classification, and 4 of COCO8-pose and DOTA8. The export then logs `>300 images recommended for INT8 calibration, found 4 images.` Pass `data` to calibrate on your own images: the export reads the `split` of the dataset (`val` unless you pass `split="train"`), preprocessed as for validation, and `fraction=0.25` of the 128 COCO128 images calibrated on 32. The INT8 export of YOLO26n detection took 5.7 s with 32 images and 13.3 s with 128, with 32 CPUs of the export host.

!!! tip "Calibrate on your own data"

    INT8 accuracy depends on the calibration images, and more images do not always help: on the full validation sets in [INT8 Accuracy on Full Validation Sets](#int8-accuracy-on-full-validation-sets), 300 training images kept less accuracy than the default calibration for most tasks. Export one INT8 model with the default calibration and one with `data=` set to images from your deployment scene, validate both on your own validation set, and keep the more accurate one.

## Output Format

The export writes one file next to the `.pt` file, `yolo26n_stedgeai.onnx` or `yolo26n_int8_stedgeai.onnx`. The Ultralytics metadata (class names, task, image size, stride, and export arguments) is stored in the ONNX `metadata_props`, where Ultralytics reads it when it loads the model. The table lists the sizes of the official YOLO26n checkpoints at their default export size, in MB (10^6 bytes), with INT8 calibrated on the default dataset of each task. The export log prints the size in MiB, as `(9.6 MB)` and `(3.0 MB)` for the detection model:

| Task     | Default `imgsz` | Float (MB) | INT8 (MB) |
| -------- | --------------- | ---------- | --------- |
| Detect   | `640`           | 10.0       | 3.1       |
| Segment  | `640`           | 11.3       | 3.5       |
| Semantic | `1024`          | 6.3        | 1.9       |
| Depth    | `768`           | 20.8       | 5.7       |
| Classify | `224`           | 11.3       | 3.1       |
| Pose     | `640`           | 12.2       | 3.7       |
| OBB      | `1024`          | 10.4       | 3.2       |

The model takes one input, `images`, with shape `(1, 3, height, width)`: RGB, channels first (NCHW), `float32`, scaled to 0-1. The INT8 ONNX file keeps the `float32` input and outputs: its QuantizeLinear and DequantizeLinear nodes sit inside the graph. ST Edge AI Core does not keep them by default: it compiles the model with the INT8 data type of the activations at its input and outputs unless you pass advanced options such as `--input-data-type float32`, see the ST Edge AI Core [quantization documentation](https://dev.st.com/edge-ai-docs/st-edge-ai-core/4.1.0/en/docs/user-manual/core-quantization.html). Ultralytics resizes each image to the input size with gray padding (letterbox; classification models are resized and center-cropped instead). The output shapes for the official YOLO26n checkpoints at their default export size, all `float32`, are the same for float and INT8 and for every value of `nms`:

| Task     | Default `imgsz` | Output (`nms=None`, `False`, or `True`)                                                                        |
| -------- | --------------- | -------------------------------------------------------------------------------------------------------------- |
| Detect   | `640`           | `(1, 84, 8400)`: 4 box values, then 80 class scores                                                            |
| Segment  | `640`           | `(1, 116, 8400)` and `(1, 32, 160, 160)`: 4 box values, 80 class scores, 32 mask coefficients; mask prototypes |
| Semantic | `1024`          | `(1, 19, 128, 128)`: class logits at 1/8 resolution                                                            |
| Depth    | `768`           | `(1, 1, 192, 192)`: log-depth at 1/4 resolution                                                                |
| Classify | `224`           | `(1, 1000)`: class probabilities                                                                               |
| Pose     | `640`           | `(1, 56, 8400)`: 4 box values, 1 class score, then 17 keypoints x 3                                            |
| OBB      | `1024`          | `(1, 20, 21504)`: 4 box values, 15 class scores, then the angle                                                |

- **Normalized coordinates**: for detection, segmentation, pose, and OBB, the box center x and width are divided by the input width, and the center y and height by the input height, and so are the x and y of each keypoint, so the coordinates lie near `[0, 1]` (the YOLO26n detection output on `bus.jpg` ranged from 0.003 to 1.029). Class scores follow the four box values; then come the 32 mask coefficients, the 17 x 3 keypoint values, or the OBB angle in radians.
- **No NMS**: the output is the raw output of the one-to-many head for every value of `nms`. `nms=True` logs `format=stedgeai does not support embedded NMS; using nms=None.`, and `nms=False` on a model with an NMS-free head, such as YOLO26 or YOLOv10, logs `This export format does not support end2end models, disabling the end2end branch.`. Run NMS on the output in your application.
- **Segmentation**: the export divides the 32 mask coefficients by 16 and multiplies the prototypes by 16, so the coefficients stay close to the normalized boxes in the shared INT8 output; the factors cancel, and multiplying the coefficients and prototypes of the same export gives the mask logits as usual.
- **Semantic segmentation**: class logits at 1/8 of the input resolution, `(1, 19, 128, 128)` for the 19 Cityscapes classes at 1024x1024. Upsample them to the input size and take the per-pixel argmax.
- **Depth estimation**: the natural log of the depth at 1/4 of the input resolution. Apply `exp` for metric depth, then upsample.
- **Classification**: class probabilities, as in the PyTorch model.

The table below compares the float and INT8 exports on the x86-64 export host with the [ONNX](onnx.md) export of the same checkpoint on one image, `bus.jpg`, and for OBB on the aerial image `boats.jpg`. For detection, segmentation, pose, and OBB, the ST Edge AI output was converted to the ONNX layout (coordinates multiplied back to pixels, mask coefficients and prototypes rescaled); the float column is the largest absolute difference of any output value, and the INT8 column the correlation of the outputs. Semantic segmentation, depth, and classification are compared on the results of `YOLO()`:

| Task     | Float against ONNX                 | INT8, default calibration                   | INT8, 300 training images                   |
| -------- | ---------------------------------- | ------------------------------------------- | ------------------------------------------- |
| Detect   | 1.2e-4 (largest difference)        | 0.9992                                      | 0.9985                                      |
| Segment  | 1.2e-4 (largest difference)        | 0.9994; prototypes 0.9628                   | 0.9994; prototypes 0.9488                   |
| Semantic | 99.4% of pixels same class         | 94.6% of pixels                             | 91.5% of pixels                             |
| Depth    | 1.6e-5 largest relative difference | 23.4% mean relative difference              | 8.5% mean relative difference               |
| Classify | 0 (largest difference)             | same top-1 class, probabilities within 0.13 | same top-1 class, probabilities within 0.16 |
| Pose     | 1.2e-4 (largest difference)        | 0.9985                                      | 0.9984                                      |
| OBB      | 0 (largest difference)             | 0.9996                                      | 0.9970                                      |

On these images, the float export gave the same detections, masks, classes, and keypoints as ONNX. The semantic class maps differ on 0.6% of the pixels of `bus.jpg`, because Ultralytics upsamples the 1/8 logits on the host while the ONNX export upsamples them inside the graph; on the 500 Cityscapes validation images both scored 0.713 mIoU. With the same input tensor on both hosts, the float detection outputs on the export host and on an Apple M4 differed by at most 1.3e-5, while the same INT8 detection file differed by up to 0.14 on the normalized output (correlation 0.9999), and the INT8 pose file by up to 0.79 (correlation 0.9956): ONNX Runtime runs INT8 with different kernels on x86-64 and Arm, so INT8 results depend on the host, and an STM32 can differ from both.

### Why a Dedicated ST Edge AI Format?

Microcontrollers run INT8 models, and a standard ONNX export does not quantize well end to end:

- **Mixed ranges in one output.** A YOLO detection head joins box coordinates in pixels (about `0` to `640`) and class scores (`0` to `1`) in a single tensor. INT8 quantization gives that tensor one scale, so the scores lose almost all of their resolution. The ST Edge AI export normalizes box and keypoint coordinates to `[0, 1]` by the input size, the same normalization Ultralytics uses for [Edge TPU](edge-tpu.md), so the whole graph can be quantized.
- **Large dense outputs.** Semantic segmentation and depth models normally upsample to the input resolution inside the graph. The ST Edge AI export stops before that upsampling, which makes the output buffer 64x smaller for semantic segmentation and 16x smaller for depth, and it keeps depth in the log domain, where INT8 levels are spread evenly.
- **Post-processing in the graph.** Embedded NMS and the YOLO26 NMS-free head add TopK and gather operators after the head. The export leaves them out and always returns raw predictions, so NMS runs in your application.

If you want the standard layout instead (pixel coordinates, full-resolution maps, optional embedded NMS), use the [ONNX export](onnx.md).

## Deploy

What `YOLO()` does with an ST Edge AI file on the export host:

- **File name**: Ultralytics picks the runtime from the file name, and the ST Edge AI code converts the normalized coordinates back to pixels and log-depth to metric depth. Keep `_stedgeai.onnx` at the end of the name: `best_stedgeai.onnx` loads like the exported file, but a copy renamed to `yolo26n.onnx` or `yolo26n_stedgeai_v2.onnx` loads as a standard ONNX model and treats the normalized coordinates as pixels, so the boxes collapse near the image origin, such as `[0.0, 0.36, 0.0, 1.17]` on `bus.jpg`, and a segmentation model renamed that way found no objects. A copy named `yolo26n_stedgeai.onnx.bak` uses the ST Edge AI code but does not read the metadata, so it returns the class names `class0`, `class1`, and so on, and the same collapsed boxes. The reverse also fails: a standard ONNX export renamed to end in `_stedgeai.onnx` is scaled a second time, and every box becomes the image corner `[810.0, 1080.0, 810.0, 1080.0]`.
- **Files to copy**: the single `.onnx` file; the metadata is inside it. The computer that loads it needs `onnx` and `onnxruntime`, which the first load installs.
- **CPU threads**: as for [ONNX](onnx.md), ONNX Runtime uses one thread per physical core, at most 8, and on Linux at most the CPUs the process may use: 1, 4, and 8 threads under `taskset` with 1, 4, and 8 CPUs, and 8 with 16 CPUs or all 384 of the export host. Set `ORT_INTRA_OP_NUM_THREADS` to choose the number yourself.
- **`device`**: `YOLO()` runs ST Edge AI files on the CPU on a machine with a CUDA GPU, also with `device=0` or `device="cuda:0"`. With `device=0` and `onnxruntime-gpu` installed, the log shows `CPUExecutionProvider`, while a standard ONNX export of the same checkpoint runs with `CUDAExecutionProvider`. On a Mac, `device="mps"` ran the float and INT8 files with the CoreML execution provider of ONNX Runtime 1.32.0.
- **Fixed input shape**: the exported file has a fixed batch size of 1 and the export `imgsz`. Export at the size you will run on the device.
- **Several models**: a float file, an INT8 file, and a standard ONNX file loaded one after another in one process gave the same results as each one alone.

### Deploy to STM32

1. **Export** the model with `format="stedgeai"` at the `imgsz` you will run on the device.
2. **Validate** the float and INT8 models on your dataset with `yolo val`.
3. **Compile** the model with ST Edge AI Core. The commands below follow the ST Edge AI Core [command-line documentation](https://dev.st.com/edge-ai-docs/st-edge-ai-core/4.1.0/en/docs/user-manual/core-cli.html) and [Neural-ART getting started guide](https://dev.st.com/edge-ai-docs/st-edge-ai-core/4.1.0/en/docs/user-manual/core-neural-art-getting-started.html); see them for memory profiles and input options.

    ```bash
    # Report the model's memory and operator usage for an STM32 target
    stedgeai analyze -m yolo26n_int8_stedgeai.onnx --target stm32

    # Generate the C model for an STM32N6 with the Neural-ART accelerator
    stedgeai generate -m yolo26n_int8_stedgeai.onnx --target stm32n6 --st-neural-art
    ```

4. **Deploy** the generated model in your STM32 application. The [STM32 AI Model Zoo Services](https://github.com/STMicroelectronics/stm32ai-modelzoo-services) provide application code and tutorials for Ultralytics YOLO models on the STM32N6.

!!! warning "Outputs need post-processing"

    Code that reads the exported model outside Ultralytics, such as C post-processing on the device, must multiply box and keypoint `x` and `w` values by the input width and `y` and `h` values by the input height, run NMS, upsample semantic logits before the argmax, and apply `exp` to the depth output before upsampling it. Keep `imgsz` identical across training, export and deployment.

With ST Edge AI Core 4.1.0-20732 on the x86-64 export host, `stedgeai analyze` ran on the INT8 exports of all seven tasks (`ultralytics` 8.4.224, default calibration), and the `stedgeai generate` command above compiled the detection, segmentation, depth, classification, and pose models for the STM32N6; for semantic segmentation and OBB see [Limitations and Troubleshooting](#limitations-and-troubleshooting). The compiler reported the memory below for the STM32N6 with its default memory pools: the weights go to the external flash, and the activations that do not fit in the internal RAM go to the external RAM. No compiled model ran on an STM32 board.

| Task     | `imgsz` | Weights in external flash (MB) | Activations (MB) | Of which in external RAM (MB) |
| -------- | ------- | ------------------------------ | ---------------- | ----------------------------- |
| Detect   | 640     | 2.5                            | 5.3              | 2.5                           |
| Segment  | 640     | 3.2                            | 8.3              | 5.4                           |
| Depth    | 768     | 6.3                            | 17.0             | 14.1                          |
| Classify | 224     | 2.8                            | 0.4              | none                          |
| Pose     | 640     | 3.1                            | 6.1              | 3.3                           |

STMicroelectronics compiled the INT8 exports of all seven tasks with the same ST Edge AI Core version, from 640x640 exports (224x224 for classification). A model compiled for the STM32N6 can only be checked on a board: `stedgeai validate --mode host` stops with `E102(CliArgumentError): Validation on host is not supported for devices enabling the ST Neural-ART NPU unit.` Use `--mode target` with the board connected.

### Deployment Guides

- [ONNX export](onnx.md): the standard ONNX layout with pixel coordinates, full-resolution semantic and depth maps, and optional embedded NMS.
- [STM32 AI Model Zoo Services](https://github.com/STMicroelectronics/stm32ai-modelzoo-services): STMicroelectronics training, quantization, benchmarking, and deployment workflows, with deployment examples for YOLO26n, YOLO11n, and YOLOv8 models on the STM32N6570-DK board.
- [ST Edge AI Core documentation](https://dev.st.com/edge-ai-docs/st-edge-ai-core/4.1.0/en/index.html): the `stedgeai` command line, quantized model support, and the Neural-ART supported operators.

For a comparison with the other export formats, see the [model deployment options](../guides/model-deployment-options.md) guide.

## Limitations and Troubleshooting

- **Automatic installation turned off**: with `YOLO_AUTOINSTALL=false` and a plain `pip install ultralytics`, the export logs `Ultralytics requirements ['onnx>=1.12.0,<2.0.0', 'onnxruntime', 'onnxslim>=0.1.82'] not found, AutoUpdate disabled by YOLO_AUTOINSTALL=False` and fails with `No module named 'onnx'`. Install the packages first with `pip install "ultralytics[export-base]"`.
- **RT-DETR and YOLO-NAS**: the export fails with `ST Edge AI export is not supported for YOLO-NAS and RT-DETR models.` Use the [ONNX export](onnx.md) for these models.
- **OBB with a rectangular `imgsz`**: the export fails with `ST Edge AI OBB export requires square imgsz.` Rotated boxes are normalized by one scale, so OBB models need a square input.
- **`batch` and `dynamic`**: only the defaults `batch=1` and `dynamic=False` are accepted: `batch=2` fails with `argument 'batch' is not supported for format='stedgeai'`, and `dynamic=True` with `argument 'dynamic' is not supported for format='stedgeai'`.
- **Minimum opset**: depth models fail with `ONNX export requires opset>=11 for this model, but got opset=10` below opset 11. Detection exported down to opset 9; the INT8 file at `opset=9` is written as opset 11. For INT8, see the opset note in [Precision](#precision).
- **INT8 accuracy on fine coordinates**: on the full validation sets, OBB models and the keypoints of pose models lost the most accuracy, see [INT8 Accuracy on Full Validation Sets](#int8-accuracy-on-full-validation-sets). Validate the INT8 model on your own data before you compile it.
- **INT8 results depend on the host**: the same INT8 file gives slightly different outputs on x86-64 and on Apple silicon, see [Output Format](#output-format), and the STM32 runs its own integer kernels.
- **ONNX Runtime messages during INT8 export**: the log contains `Please consider to run pre-processing before quantization.` and `Please consider pre-processing before quantization.` from ONNX Runtime. The exports for this page that logged them completed.
- **Checkpoints trained with `quantize=8`**: the Ultralytics code rejects [quantization-aware training](../modes/export.md#quantization-aware-training) checkpoints with `format='stedgeai' cannot export a QAT model: its Q/DQ ranges are only read by the 'onnx' and 'engine' backends.`; this was not run. Export a checkpoint trained without `quantize=8`.
- **Semantic segmentation and OBB on the STM32N6**: at their default `imgsz=1024`, `stedgeai generate --target stm32n6 --st-neural-art` stops in the Neural-ART compiler with `Assertion '(unsigned)(fsize * cinfo->KNR_ROUNDS) <= lv_size' failed.` and `E103(CliRuntimeError): Error calling the Neural Art compiler`. The compiler fails on the second matrix multiplication of the attention block, `/model.10/m/m.0/attn/MatMul_1`, and in OBB models also on `/model.22/m.0/m.0.1/attn/MatMul_1` in the head, whenever the profile includes the `--Os` option, as the default profile does. Exports at `imgsz` 640, 768, and 896 compiled with the default profile, and 928, 960, and 1024 did not. Three ways to compile follow, with the external RAM the compiler reported and the INT8 accuracy on the full validation sets with ONNX Runtime on the export host (semantic mIoU, OBB mAP<sub>50-95</sub>); no compiled model ran on a board, so their latency was not measured:
    - export at `imgsz=640`: the attention block stays on the Neural-ART accelerator, with 3.3 MB of external RAM, at 0.615 mIoU and 0.237 mAP on the export host, against 0.708 and 0.263 at 1024;
    - keep 1024 and pass `--st-neural-art minimal@<path>`, with the path of `Utilities/linux/targets/stm32/resources/NPU/STM32N6xx/neural_art.json` in the Linux installation: the `minimal` profile leaves out `--enable-virtual-mem-pools --Os --Oauto-sched --enable-epoch-controller`, and the compiler moves 16 (semantic) and 32 (OBB) pieces of the attention multiplications to float software on the CPU, with 13.4 MB of external RAM;
    - keep the default profile and add `--disable-hw-matmul` to its options in your own profile file: the matrix multiplications run in float software on the CPU.
- **Windows and ARM64 Linux**: exports there were not run for this page.

For other problems, see the [Common Issues guide](../guides/yolo-common-issues.md).

## Benchmarks

No STM32 board was available for this page, so these tables measure no latency, memory, or accuracy on an STM32 device. They measure the exported ONNX files with ONNX Runtime on the CPU of the export host, an **AMD EPYC 9655** server, which shows how much accuracy INT8 keeps and how the files compare with PyTorch and ONNX on a computer.

!!! tip "Performance"

    === "Latency"

        Milliseconds per image on 8 CPUs, lower is better, as the mean of two runs. The fastest format for each model is in bold.

        | Model   | `imgsz` | PyTorch   | ONNX FP32 | ST Edge AI FP32 | ST Edge AI INT8 |
        | ------- | ------- | --------- | --------- | --------------- | --------------- |
        | YOLO26n | 640     | **12.9**  | 20.1      | 19.5            | 38.3            |
        | YOLO26s | 640     | **34.5**  | 35.0      | 48.5            | 65.0            |
        | YOLO26m | 640     | 69.1      | **68.0**  | 77.1            | 153.8           |
        | YOLO26l | 640     | 99.7      | 90.0      | **88.8**        | 184.8           |
        | YOLO26x | 640     | **155.2** | 166.0     | 181.1           | 317.3           |

    === "Accuracy"

        mAP<sup>val</sup> 50-95 on 500 images of COCO val2017, higher is better.

        | Model   | PyTorch  | ONNX FP32 | ST Edge AI FP32 | ST Edge AI INT8 |
        | ------- | -------- | --------- | --------------- | --------------- |
        | YOLO26n | **42.1** | **42.1**  | **42.1**        | 37.6            |
        | YOLO26s | **49.5** | **49.5**  | **49.5**        | 42.7            |
        | YOLO26m | **53.6** | **53.6**  | **53.6**        | 46.5            |
        | YOLO26l | **55.5** | **55.5**  | **55.5**        | 47.4            |
        | YOLO26x | **55.7** | **55.7**  | **55.7**        | 48.1            |

    === "Size"

        File size in MB (10^6 bytes), smaller is better.

        | Model   | PyTorch | ONNX FP32 | ST Edge AI FP32 | ST Edge AI INT8 |
        | ------- | ------- | --------- | --------------- | --------------- |
        | YOLO26n | 5.5     | 9.9       | 10.0            | **3.1**         |
        | YOLO26s | 20.4    | 38.3      | 38.4            | **10.4**        |
        | YOLO26m | 44.3    | 82.0      | 82.1            | **21.4**        |
        | YOLO26l | 53.2    | 99.6      | 99.7            | **26.2**        |
        | YOLO26x | 118.7   | 223.3     | 223.4           | **57.4**        |

- **INT8 on the export host**: the INT8 model was 1.3 to 2.1 times slower than the float model with ONNX Runtime on the CPU of the export host. On an STM32N6, the Neural-ART accelerator runs the INT8 model, so these host latencies say nothing about the speed on the device.
- **Accuracy**: the ST Edge AI float model scored the same as the ONNX export for every model size, and INT8, calibrated on 300 COCO train2017 images, lost 4.5 to 8.1 mAP points.
- **All CPUs**: with all 384 CPUs of the server, where ONNX Runtime uses 8 threads, YOLO26n took 21.7 ms with PyTorch, 15.4 ms with ONNX, 16.3 ms as ST Edge AI FP32, and 71.0 ms as ST Edge AI INT8, as the mean of two runs, with a load average of 433 to 511 on the server.

Measured with `ultralytics` 8.4.223, PyTorch 2.15.0, and ONNX Runtime 1.32.0 at `batch=1`, every process limited to the 8 CPUs of one 8-core CCD of the processor with `taskset -c 40-47`. The server was shared with other jobs, so every cell is the mean of two runs that started with the 8 CPUs at least 85% idle; runs on a busier server were repeated (71 timed runs in all). PyTorch ran with `rect=False`, at the same 640x640 input as the exported models. The INT8 models were calibrated on 300 COCO train2017 images. Accuracy is on the last 500 images of COCO val2017 in sorted order, so it differs from the values for the full validation set on the [YOLO26 model page](../models/yolo26.md). Latency is the inference stage that `val` reports and does not include preprocessing or postprocessing; the two runs differed by up to 32%.

### INT8 Accuracy on Full Validation Sets

The table below validates the YOLO26n checkpoint of every task at its default `imgsz` on the full validation set of its task, as PyTorch and as the float and INT8 exports run with ONNX Runtime on the CPU of the export host. The first INT8 column calibrates on the default dataset of the task (4 images, 12 for classification), the second on 300 images drawn from the training split of the same dataset as the validation images. The 12 ImageNet10 images are copies of 10 ImageNet validation images, so the default classification calibration includes 10 of the 50,000 validation images. Kept is the INT8 metric as a percentage of the float metric, computed from the rounded cells.

| Task     | Validation data                   | Metric                         | PyTorch       | ST Edge AI float | INT8, default calibration | Kept          | INT8, 300 training images | Kept          |
| -------- | --------------------------------- | ------------------------------ | ------------- | ---------------- | ------------------------- | ------------- | ------------------------- | ------------- |
| Detect   | COCO val2017, 5,000 images        | mAP<sub>50-95</sub>            | 0.409         | 0.409            | 0.367                     | 89.7%         | 0.360                     | 88.0%         |
| Segment  | COCO val2017, 5,000 images        | box / mask mAP<sub>50-95</sub> | 0.406 / 0.344 | 0.406 / 0.344    | 0.345 / 0.309             | 85.0% / 89.8% | 0.330 / 0.300             | 81.3% / 87.2% |
| Semantic | Cityscapes val, 500 images        | mIoU                           | 0.713         | 0.713            | 0.708                     | 99.3%         | 0.682                     | 95.7%         |
| Depth    | NYU Depth V2, 654 images          | δ<sub>1</sub>                  | 0.783         | 0.783            | 0.746                     | 95.3%         | 0.782                     | 99.9%         |
| Classify | ImageNet val, 50,000 images       | top-1                          | 0.714         | 0.714            | 0.706                     | 98.9%         | 0.696                     | 97.5%         |
| Pose     | COCO val2017 person, 2,346 images | box / pose mAP<sub>50-95</sub> | 0.503 / 0.567 | 0.503 / 0.567    | 0.449 / 0.340             | 89.3% / 60.0% | 0.414 / 0.280             | 82.3% / 49.4% |
| OBB      | DOTAv1 val, 458 images            | mAP<sub>50-95</sub>            | 0.464         | 0.464            | 0.263                     | 56.7%         | 0.211                     | 45.5%         |

- **Calibration data**: 300 training images kept more accuracy than the default calibration for depth, and less for detection, segmentation, semantic segmentation, classification, pose, and OBB.
- **Largest losses**: OBB kept at most 56.7% of its float mAP and pose at most 60.0% of its keypoint mAP with either calibration, while the pose box mAP kept 82.3% to 89.3%. Rotated boxes, angles, and keypoints need fine coordinates, and whole-graph INT8 gives each output one scale.
- **Float**: the float export scored the same as PyTorch in every row.

Measured with `ultralytics` 8.4.223, PyTorch 2.15.0, and ONNX Runtime 1.32.0 on the CPU of an AMD EPYC 9655 x86-64 Linux server, at `batch=1`. PyTorch ran with `rect=False`, at the same fixed input as the exports. On COCO, the dataset YAML set `val: val2017.txt` with the COCO `annotations` folder beside it, so the Ultralytics validator scored against the COCO JSON annotations and ignored crowd regions, as the COCO API does; the pose box mAP counts all 9,349 person boxes of the 2,346 images, including 2,997 people without labeled keypoints. mAP on DOTAv1 is the Ultralytics validator metric. The float ONNX export scored the same as the ST Edge AI float export in every row.

## About ST Edge AI

[STMicroelectronics](https://www.st.com/) builds the STM32 family of microcontrollers and microprocessors. [ST Edge AI Core](https://dev.st.com/edge-ai-docs/st-edge-ai-core/4.1.0/en/index.html) converts trained models into optimized C code for STM32 targets, including the Neural-ART accelerator of the STM32N6, and is part of the ST Edge AI Suite with the [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models) and the [STM32 AI Model Zoo Services](https://github.com/STMicroelectronics/stm32ai-modelzoo-services).

## FAQ

### Can I check the INT8 accuracy of an Ultralytics YOLO model without an STM32 board?

Yes: Ultralytics runs `yolo26n_int8_stedgeai.onnx` with ONNX Runtime on your computer, so `yolo val model=yolo26n_int8_stedgeai.onnx data=your_data.yaml` reports the same metrics as for any other Ultralytics model. INT8 outputs depend on the host, see [Limitations and Troubleshooting](#limitations-and-troubleshooting), so confirm the accuracy with the ST tools after compiling.

### How does the Ultralytics ST Edge AI export differ from the standard ONNX export?

The Ultralytics ST Edge AI export writes normalized coordinates, semantic logits at 1/8 and log-depth at 1/4 of the input resolution, a fixed batch size of 1, and never embeds NMS, and with `quantize=8` it quantizes the whole graph. The standard [ONNX export](onnx.md) writes pixel coordinates and full-resolution maps, can embed NMS or use the NMS-free head of YOLO26, and with `quantize=8` quantizes only the convolutions and matrix multiplications outside the head's output layers.

### Why is the Ultralytics ST Edge AI INT8 model slower than the float model on my computer?

The Ultralytics ST Edge AI INT8 model wraps every operator in QuantizeLinear and DequantizeLinear nodes for the STM32 toolchain, and ONNX Runtime ran the YOLO26 detection models 1.3 to 2.1 times slower than the float model on 8 CPUs of the export host, see [Benchmarks](#benchmarks). The INT8 model is meant for the integer hardware of the STM32; use the float model or the [ONNX export](onnx.md) for speed on a computer.
