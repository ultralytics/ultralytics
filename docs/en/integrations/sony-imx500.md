---
comments: true
description: Export Ultralytics YOLO11n and YOLOv8n to the Sony IMX500 of the Raspberry Pi AI Camera with format=imx. MCT INT8 quantization, calibration, packerOut.zip, host validation of model_imx.onnx, requirements, and deployment.
keywords: YOLO11, YOLOv8, Sony IMX500, IMX500 export, imx, Raspberry Pi AI Camera, AITRIOS, Model Compression Toolkit, MCT, imx500-converter, packerOut.zip, model_imx.onnx, INT8 quantization, modlib, edge AI
---

# Sony IMX500 Export

The [Sony IMX500](https://www.aitrios.sony-semicon.com/edge-ai-devices/raspberry-pi-ai-camera) is an image sensor with an AI accelerator on the chip for [edge AI](https://www.ultralytics.com/glossary/edge-ai), used in the [Raspberry Pi AI Camera](https://www.raspberrypi.com/products/ai-camera/): the camera runs the network itself and sends the results with each frame to the Raspberry Pi. Exporting an [Ultralytics YOLO11n](../models/yolo11.md) or [YOLOv8n](../models/yolov8.md) model with `format="imx"` quantizes it to INT8 with Sony's Model Compression Toolkit (MCT), compiles it with the IMX500 converter, and writes a directory named after the model, such as `yolo11n_imx_model/` for `yolo11n.pt` or `yolov8n_imx_model/` for `yolov8n.pt`, with `packerOut.zip`, the compiled model that you copy to the Raspberry Pi. Other model families, including [YOLO26](../models/yolo26.md), are not supported, nor are larger sizes, except the s models for classification. The export runs on a Linux computer and needs no camera.

## At a Glance

| Property          | Details                                                                                                                                                                                                                                   |
| ----------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `format` argument | `imx`                                                                                                                                                                                                                                     |
| Output            | `<model>_imx_model/`, such as `yolo11n_imx_model/`, a directory with `packerOut.zip` for the camera, `model_imx.onnx` for tests on a computer, and `labels.txt`, see [Output Format](#output-format)                                      |
| Runs on           | The IMX500 sensor, for example in the Raspberry Pi AI Camera on a Raspberry Pi 5 or 4 Model B. `YOLO()` runs `model_imx.onnx` on the CPU of a computer to check the quantized model                                                       |
| Runtime           | On the Raspberry Pi: the IMX500 firmware (`imx500-all`) and Sony's [Application Module Library](https://github.com/SonySemiconductorSolutions/aitrios-rpi-application-module-library). On a computer: ONNX Runtime with the MCT operators |
| Precision         | INT8 only, quantized with MCT post-training quantization on calibration images from `data`. YOLO11n detection is 2.3 MB as `packerOut.zip`                                                                                                |
| Export host       | Linux with Python 3.10 to 3.12 and Java 17 or newer. Not macOS or Windows. The export needs no camera; a CUDA GPU, when present, runs the quantization                                                                                    |

!!! tip "Export in the cloud"

    [Ultralytics Platform](../platform/train/models.md#export-model) can export a trained YOLO11n or YOLOv8n model to IMX500, so you do not need a local export environment.

## Quickstart

Install the Ultralytics package in a virtual environment on a Linux machine with Python 3.10, 3.11, or 3.12. Upgrade pip first: pip 24.0 to 25.0, including the pip 24.0 that `python3 -m venv` puts into a new environment on Ubuntu 24.04, cannot resolve the IMX packages. The `pulp<4` pin is needed on Python 3.12 and changes nothing on 3.10 and 3.11, see [Limitations and Troubleshooting](#limitations-and-troubleshooting):

```bash
python3 -m venv imx-env && source imx-env/bin/activate
pip install --upgrade pip
pip install ultralytics "pulp<4"
```

The export also needs Java 17 or newer on the `PATH` for the IMX500 converter. Check with `java --version`. Install it with `sudo apt install openjdk-21-jre` on Ubuntu and Debian 13 or newer, or `openjdk-17-jre` on Debian 12 and Raspberry Pi OS Bookworm; without Java, the export tries this command itself, see [Limitations and Troubleshooting](#limitations-and-troubleshooting). Without `sudo`, unpack a JDK archive, such as [Eclipse Temurin](https://adoptium.net/temurin/releases/), into your home directory and add its `bin` directory to the `PATH`, as was done for this page.

The first Ultralytics IMX export installs Sony's Model Compression Toolkit (`model-compression-toolkit`), the IMX500 converter (`imx500-converter[pt]`), and their dependencies, 42 packages in the Python 3.11 environment used for this page, and replaces `matplotlib` 3.11.2 with 3.9.4 and `networkx` 3.6.1 with 3.0, the versions that these packages require. It logs `Restart runtime or rerun command for updates to take effect` and still completes in the same run. A second export in the same environment installed nothing.

To install all of this before the first Ultralytics export, for example in a container image that runs with `YOLO_AUTOINSTALL=false`, run:

```bash
pip install "model-compression-toolkit>=2.4.1" "edge-mdt-cl>=1.1.0" "edge-mdt-tpc>=1.2.0" "pydantic<2.12" "imx500-converter[pt]>=3.18.2" "pulp<4"
```

With these packages, an export with `YOLO_AUTOINSTALL=false` installed nothing on Python 3.11 and 3.12, and prediction and validation ran with the same environment. Prediction needs `model-compression-toolkit`, `edge-mdt-cl`, `onnxruntime-extensions`, `onnx`, and `onnxruntime`; on a computer that only runs an exported model, the first prediction installs them, see [Deploy](#deploy). The export has these version requirements:

| Requirement                   | Version                                                                                                                                                                                          |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Python                        | 3.10 to 3.12, checked by the export. Exports for this page ran with 3.10, 3.11, and 3.12, see [Limitations and Troubleshooting](#limitations-and-troubleshooting) for 3.12 and 3.13              |
| PyTorch                       | No version check in the export; the Ultralytics CI environment for IMX uses 2.9 or newer and below 2.12. Exports for this page ran with 2.10.0, 2.11.0, 2.14.1, and 2.15.0                       |
| `model-compression-toolkit`   | 2.4.1 or newer. All exports for this page used 2.5.1: `uni-pytorch` 3.19.0, which `imx500-converter[pt]` 3.19.2 installs, requires `mct-quantizers` 1.6, which the newer MCT 2.6 does not accept |
| `imx500-converter[pt]`        | 3.18.2 or newer. All exports for this page used 3.19.2, with `uni-pytorch` 3.19.0                                                                                                                |
| `edge-mdt-cl`, `edge-mdt-tpc` | 1.1.0 and 1.2.0 or newer. All exports for this page used 1.1.1 and 1.3.0                                                                                                                         |
| `pydantic`                    | Below 2.12. Exports for this page used 2.11.9 and 2.11.10                                                                                                                                        |
| `pulp`                        | Below 4 on Python 3.12, see [Limitations and Troubleshooting](#limitations-and-troubleshooting). All exports for this page used 3.3.2                                                            |
| Java                          | 17 or newer, for the converter. Exports for this page used Eclipse Temurin 21.0.13                                                                                                               |
| Operating system              | Linux, checked by the export. Exports for this page ran on Ubuntu 24.04 x86-64                                                                                                                   |

For other installation methods, see the [installation guide](../quickstart.md). Then export an Ultralytics YOLO11n model:

!!! example "Export"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a YOLO11n model
        model = YOLO("yolo11n.pt")

        # Export the model to IMX500 format with INT8 quantization
        model.export(format="imx")  # creates 'yolo11n_imx_model/'
        ```

    === "CLI"

        ```bash
        # Export a YOLO11n PyTorch model to IMX500 format with INT8 quantization
        yolo export model=yolo11n.pt format=imx # creates 'yolo11n_imx_model/'
        ```

On a shared AMD EPYC 9655 server with an NVIDIA RTX PRO 6000 Blackwell GPU, the default export of YOLO11n, with no other arguments, took 145 to 458 s with the packages installed, 154 to 457 s for the first export in a new environment, which also installs them, and 156 to 214 s on the CPU with the GPU hidden. Exports that calibrate on the 128 images of `coco128.yaml` took 370 to 647 s. The server ran other jobs, with a load average of 68 to 685.

[Predict](../modes/predict.md) and [Validate](../modes/val.md) with the exported Ultralytics IMX500 directory run `model_imx.onnx` on the CPU of the computer, to check the quantized model before you [deploy it to the Raspberry Pi AI Camera](#raspberry-pi-ai-camera):

!!! example "Predict"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load the exported IMX500 model; Ultralytics runs model_imx.onnx on the CPU
        model = YOLO("yolo11n_imx_model")

        # Run inference
        results = model("https://ultralytics.com/images/bus.jpg")
        ```

    === "CLI"

        ```bash
        # Run inference with the exported IMX500 model on the CPU
        yolo predict model=yolo11n_imx_model source='https://ultralytics.com/images/bus.jpg'
        ```

!!! example "Validate"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load the exported IMX500 model
        model = YOLO("yolo11n_imx_model")

        # Validate accuracy on the COCO8 dataset
        metrics = model.val(data="coco8.yaml")
        ```

    === "CLI"

        ```bash
        # Validate the exported IMX500 model on the CPU
        yolo val model=yolo11n_imx_model data=coco8.yaml
        ```

## Supported Tasks

Ultralytics IMX500 export supports four of the seven tasks for the nano models of YOLO11 and YOLOv8, and classification also for their s models. For each task, the YOLO11n and YOLOv8n checkpoints were exported at their default image size and run on the export host:

| Task                             | Default `imgsz` | YOLO11n | YOLOv8n | `packerOut.zip` (MB), YOLO11n and YOLOv8n                                                                                                                          |
| -------------------------------- | --------------- | ------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| [Detect](../tasks/detect.md)     | `640`           | ✅      | ✅      | 2.3 and 2.2                                                                                                                                                        |
| [Segment](../tasks/segment.md)   | `640`           | ✅      | ✅      | 2.2 and 2.2                                                                                                                                                        |
| [Semantic](../tasks/semantic.md) | —               | —       | —       | No YOLO11 or YOLOv8 checkpoints. The YOLO26 export fails with `IMX export only supported for detection, pose estimation, classification, and segmentation models.` |
| [Depth](../tasks/depth.md)       | —               | —       | —       | No YOLO11 or YOLOv8 checkpoints. The YOLO26 export fails with `IMX export is not supported for depth models.`                                                      |
| [Classify](../tasks/classify.md) | `224`           | ✅      | ✅      | 2.4 and 2.3                                                                                                                                                        |
| [Pose](../tasks/pose.md)         | `640`           | ✅      | ✅      | 2.1 and 2.1                                                                                                                                                        |
| [OBB](../tasks/obb.md)           | —               | ❌      | ❌      | `IMX export only supported for detection, pose estimation, classification, and segmentation models.`                                                               |

Other model families fail with `IMX export only supported for YOLOv8n and YOLO11n models.`: [YOLO26](../models/yolo26.md) for each task, [YOLO12](../models/yolo12.md), [YOLOv10](../models/yolov10.md), YOLOv5nu, and [RT-DETR](../models/rtdetr.md) models were tried. Ultralytics recognizes the two supported models by the number of their layers and uses MCT settings made for each of them, so a model trained from YOLO11n or YOLOv8n with your own classes exports too: a YOLO11n detection model fine-tuned from `yolo11n.pt` on 3 classes did. The s models of the two families have as many layers and pass that check. For detection they do not fit: YOLOv8s fails during the quantization with `The model cannot be quantized to meet the specified resource utilization for the following targets: {'weights': 2550540.8}`, a limit on the weight memory that Ultralytics sets for detection, segmentation, and pose, and YOLO11s is quantized and then fails in the IMX500 converter with `Not enough memory, available: 8.00MB , required: 9.53MB`. Classification has no such limit, and YOLO11s-cls and YOLOv8s-cls exported and fit, with `packerOut.zip` files of 5.7 and 5.4 MB using 7.33MB and 6.93MB of the memory. YOLO11m-cls and YOLOv8m-cls have more layers and fail with `IMX export only supported for YOLOv8n and YOLO11n models.`; by the layer check in the code, larger detection models fail it too, which was not run.

## Export Arguments

| Argument   | Type                      | Default | Description                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| ---------- | ------------------------- | ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `format`   | `str`                     | `'imx'` | Target format for the exported model, defining compatibility with various deployment environments.                                                                                                                                                                                                                                                                                                                                                              |
| `imgsz`    | `int` or `tuple`          | `640`   | Image size of the model input, fixed in the export: an integer for square images or a tuple `(height, width)`. When not passed, the export uses the size the checkpoint was trained at: `640` for detect and segment, `224` for classify, `640` for pose. See [Image Size](#image-size).                                                                                                                                                                        |
| `quantize` | `int` or `str`            | `None`  | Precision. Unset, `8`, `'int8'`, and `'w8a8'` build INT8, the only precision; see [Precision](#precision). Replaces the deprecated `half`/`int8` flags.                                                                                                                                                                                                                                                                                                         |
| `data`     | `str`                     | `None`  | [Dataset](../datasets/index.md) YAML with the calibration images; classification instead takes a dataset directory or a built-in dataset name. If omitted, Ultralytics uses the small default dataset of the task, such as `coco8.yaml` for detection. See [Calibration](#calibration).                                                                                                                                                                         |
| `fraction` | `float`, `int`, or `list` | `1.0`   | Calibration subset: a ratio, an image count (integers above `1`), or a `[train, val, test]` list, from which the entry of the calibration split is used.                                                                                                                                                                                                                                                                                                        |
| `nms`      | `bool`, optional          | `None`  | Detection, segmentation, and pose exports always embed NMS: `None` and `False` log `IMX export requires nms=True, setting nms=True.` Classification models reject `nms=True`. See [Output Format](#output-format).                                                                                                                                                                                                                                              |
| `conf`     | `float`                   | `None`  | Score threshold of the embedded NMS, `0.25` when not set. It is fixed in the model, see [Thresholds in the Model](#thresholds-in-the-model).                                                                                                                                                                                                                                                                                                                    |
| `iou`      | `float`                   | `None`  | IoU threshold of the embedded NMS, `0.5` when not set, fixed in the model.                                                                                                                                                                                                                                                                                                                                                                                      |
| `max_det`  | `int`                     | `300`   | Number of detections that the embedded NMS returns, fixed in the model.                                                                                                                                                                                                                                                                                                                                                                                         |
| `device`   | `str`                     | `None`  | Device for the quantization. Without `device`, the export uses the first CUDA GPU when one is available and logs `Exporting on CPU while CUDA is available, setting device=0 for faster export on GPU.` To quantize on the CPU of a computer with a GPU, hide the GPU with `CUDA_VISIBLE_DEVICES=""`: `device=cpu` fails while a GPU is visible, see [Limitations and Troubleshooting](#limitations-and-troubleshooting). The IMX500 converter runs on the CPU. |

For the arguments shared by all formats, see the [Export mode documentation](../modes/export.md).

### Precision

The IMX500 runs INT8 models, so the export always quantizes the model with MCT:

| `quantize`                 | Result                                                                                                                                                                                        |
| -------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| unset                      | INT8. The export logs `imx export requires INT8 quantization, enabling it.`                                                                                                                   |
| `8`, `'int8'`, or `'w8a8'` | INT8, the same as unset; the legacy `int8=True` too                                                                                                                                           |
| `16` or `'fp16'`           | Fails with `quantize=16 (FP16) is not supported; format='imx' supports quantize=8 (INT8). See https://docs.ultralytics.com/modes/export#quantization-options`; the legacy `half=True` too     |
| `32` or `'fp32'`           | Fails with `quantize=32 (FP32) is not supported; format='imx' supports quantize=8 (INT8). See https://docs.ultralytics.com/modes/export#quantization-options`                                 |
| `'w8a16'` or `'w8a32'`     | Fail with `quantize='w8a16' is not supported; format='imx' supports quantize=8 (INT8). See https://docs.ultralytics.com/modes/export#quantization-options` and the same message for `'w8a32'` |

Ultralytics runs MCT post-training [quantization](https://www.ultralytics.com/glossary/model-quantization) with the IMX500 target platform settings of `edge-mdt-tpc`. It keeps 16-bit activations for the layers of the detection, segmentation, and pose heads that decode the boxes and keypoints, and lets the mixed-precision search of MCT choose the bit width of the weights so that the model fits the memory of the sensor. The export uses post-training quantization only: the gradient-based post-training quantization (GPTQ) and the [quantization-aware training](https://www.ultralytics.com/glossary/quantization-aware-training-qat) of MCT are not available through `model.export()`.

### Calibration

The export quantizes the model with MCT post-training quantization: MCT runs the model on calibration images to measure the range of every activation. Ultralytics passes it the `val` split of `data`, or the `split` you pass. Without `data`, the export uses the small default dataset of the task and logs `INT8 export requires a missing 'data' arg for calibration. Using default 'data=coco8.yaml'.`, for example; for detection that is 4 images, and the export also logs `>300 images recommended for INT8 calibration, found 4 images.` Classification models use the 12 images of `imagenet10`.

- **Number of images**: the Ultralytics export uses every image of the split: 128 with `coco128.yaml`, 64 with `fraction=0.5`, and 10 with `fraction=10`.
- **More images helped little**: on the 500 COCO images of the [benchmarks](#benchmarks), run on the export host, calibration on the first 500 images of COCO train2017 instead of the 4 default images changed the accuracy by -2.9 to 2.9 mAP50-95 points with `conf=0.001` (each set exported once); for YOLO11n and YOLOv8n detection, `coco128.yaml` with `conf=0.001` gave 38.0 and 36.7. Calibrate on images from your deployment data and validate the result, see [Deploy](#deploy).
- **Time**: the calibration images go through MCT. On the shared server, in the accuracy runs, exports of the six YOLO11n and YOLOv8n detection, segmentation, and pose models with the default calibration took 150 to 314 s, and with 500 images 591 to 1655 s.

### Thresholds in the Model

Detection, segmentation, and pose exports end with the NMS of the model, and the IMX500 runs it on the sensor, so the `conf`, `iou`, and `max_det` of the export are fixed in `packerOut.zip` and in `model_imx.onnx`. Without `conf`, the export uses 0.25, the default score threshold of predictions. A `conf` passed later to `predict` or `val` can only remove more detections, see [Deploy](#deploy).

This lowers the accuracy that `val` reports, which counts low-score detections: on the 500 COCO images of the [benchmarks](#benchmarks), the default export was 5.5 to 14.2 mAP50-95 points below PyTorch, and the same export with `conf=0.001` 1.1 to 10.6 points below it. The camera scripts in [Raspberry Pi AI Camera](#raspberry-pi-ai-camera) keep detections above 0.4 or 0.55 anyway. To measure the accuracy of the quantization, export a second Ultralytics YOLO11n model with `conf=0.001` for validation:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo11n.pt")

        # Keep detections down to a score of 0.001, as validation does, then validate on the export host
        model.export(format="imx", conf=0.001)  # overwrites 'yolo11n_imx_model/'
        metrics = YOLO("yolo11n_imx_model").val(data="coco8.yaml")
        ```

    === "CLI"

        ```bash
        # Keep detections down to a score of 0.001, as validation does, then validate on the export host
        yolo export model=yolo11n.pt format=imx conf=0.001 # overwrites 'yolo11n_imx_model/'
        yolo val model=yolo11n_imx_model data=coco8.yaml
        ```

### Image Size

The IMX500 has 8 MB of memory for the model and its activations, and the converter reports in `model_imx_MemoryReport.json` how much of it the compiled model uses. The table lists that memory in MB for YOLO11n / YOLOv8n at each `imgsz` that was exported, with the default calibration; each square size that was exported, 256 to 704 pixels in steps of 64, compiled for both models and all three tasks, and `packerOut.zip` stayed between 2.1 and 2.3 MB:

| `imgsz`      | Detect                                                            | Segment                 | Pose                          |
| ------------ | ----------------------------------------------------------------- | ----------------------- | ----------------------------- |
| `256`        | 3.45 / 3.45                                                       | 3.38 / 3.49             | 3.41 / 3.40                   |
| `320`        | 3.78 / 3.78                                                       | 3.71 / 3.82             | 3.74 / 3.72                   |
| `384`        | 4.35 / 4.35                                                       | 4.28 / 4.38             | 4.30 / 4.30                   |
| `448`        | 4.81 / 4.80                                                       | 4.77 / 4.88             | 4.76 / 4.76                   |
| `512`        | 5.57 / 5.56                                                       | 5.49 / 5.59             | 5.53 / 5.52                   |
| `576`        | 6.21 / 6.18                                                       | 6.29 / 6.40             | 6.17 / 6.15                   |
| `640`        | 7.17 / 7.14                                                       | 7.18 / 7.28             | 7.13 / 7.12                   |
| `704`        | 7.90 / 7.85                                                       | 7.79 / 7.89             | 7.85 / 7.84                   |
| `1280`       | Fails: `#boxes X #classes exceeds the supported limit of 2097120` | Fails, as for detection | Fails: needs 19.73 / 19.71 MB |
| `(480, 640)` | Exports; see [Deploy](#deploy) for `predict`                      | Exports                 | Exports                       |

- **704 pixels** fills what the converter reports as 98 to 99% of the memory; for the segmentation models, the converter first logs `ConvFe failed with insufficient memory, trying to run Tiling Advisor` and then compiles the model.
- **1280 pixels**: the detection and segmentation exports fail in the converter, which supports at most 2,097,120 boxes times classes in the NMS of the model, while 1280 pixels give 33,600 boxes for 80 classes; the pose exports fail with `Not enough memory, available: 8.00MB , required: 19.73MB` (19.71 MB for YOLOv8n). The export then fails with `returned non-zero exit status 3.` and `1.`, respectively.
- **Classification** models compiled at each size that was exported, 128, 160, 224, 288, 320, 384, 448, 512, 640 pixels, using 2.96MB to 7.28MB of the memory.
- **Accuracy at other sizes** was not measured for this page; validate the size you choose on your data, see [Deploy](#deploy). The camera scripts in [Raspberry Pi AI Camera](#raspberry-pi-ai-camera) were written for the default sizes.

## Output Format

The export writes a `yolo11n_imx_model/` directory of 14.7 MB for YOLO11n, next to the `.pt` file; the export log prints the size in MiB, as `(14.0 MB)`. Only `packerOut.zip` and `labels.txt` are needed on the Raspberry Pi; `model_imx.onnx` is for tests on a computer. File sizes are in MB (10^6 bytes):

| File                          | Size (MB) | Contents                                                                                                                                                            |
| ----------------------------- | --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `packerOut.zip`               | 2.3       | The compiled model for the IMX500 sensor, which you copy to the Raspberry Pi, where the IMX500 tools turn it into the firmware file of the camera                   |
| `labels.txt`                  | <0.01     | The class names, one per line, for your application on the camera                                                                                                   |
| `model_imx.onnx`              | 10.9      | The quantized model with MCT quantizer operators and the NMS of the model, which `YOLO()` runs on the CPU of a computer, with the [metadata](#output-format) inside |
| `model_imx.pbtxt`             | 1.5       | The graph of the compiled model as text, written by the converter                                                                                                   |
| `dnnParams.xml`               | <0.01     | The input and output tensors of the compiled model, also inside `packerOut.zip`                                                                                     |
| `model_imx_MemoryReport.json` | <0.01     | The memory that the model uses on the sensor: 7.17MB of 8.00MB for YOLO11n detection                                                                                |

`model_imx.onnx` takes one input named `input` with shape `(batch, 3, 640, 640)`: RGB images, channels first, as `float32` scaled to 0-1, like the [ONNX export](onnx.md#output-format); classification models take `(batch, 3, 224, 224)`. The batch size is not fixed. Detection, segmentation, and pose models end with the NMS of the model, so their outputs are the detections after NMS, with room for 300, the `max_det` of the export. The shapes are for one image and are the same for YOLO11n and YOLOv8n:

| Task     | Outputs                                                                                                                                              |
| -------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| Detect   | Boxes `(1, 300, 4)` `float32`, scores `(1, 300)` `float32`, class indices `(1, 300)` `int32`, and the number of detections `(1, 1)` `int32`          |
| Segment  | Boxes, scores, and class indices as for detection, then mask coefficients `(1, 300, 32)` `float32` and mask prototypes `(1, 32, 160, 160)` `float32` |
| Classify | `(1, 1000)` `float32`: a probability for each of the 1000 ImageNet classes                                                                           |
| Pose     | Boxes, scores, and class indices as for detection, then 17 keypoints x 3 values `(1, 300, 51)` `float32`                                             |

- **Boxes**: `x1, y1, x2, y2` corners in pixels of the 640x640 input. Detection exports also return the number of valid detections, and the rows after it are padding; segmentation and pose exports return no count, so filter their rows by score.
- **NMS**: the NMS of the model keeps detections with a score above `conf` and suppresses overlaps above `iou`, with the values of the export: by default 0.25 and 0.5, see [Thresholds in the Model](#thresholds-in-the-model). `nms=False` gives the same model, and the NMS-free head of YOLO26 is not available because YOLO26 does not export.
- **Segmentation**: multiply the 32 mask coefficients of each detection with the `(32, 160, 160)` prototypes to get its mask, as for the [ONNX export](onnx.md#output-format).
- **Metadata**: `model_imx.onnx` stores the Ultralytics metadata (`names`, `task`, `imgsz`, `stride`, `args`) in its ONNX metadata, which `YOLO()` reads; `labels.txt` holds the class names for the camera.

On `bus.jpg`, the detections of `model_imx.onnx` were compared with those of the FP32 [ONNX export](onnx.md) of the same checkpoint, run by `YOLO()` at the same 640x640 input (224x224 for classification) on the x86-64 export host, one image per task. A detection counts as matched when its class is the same and its box overlaps by more than 0.5 IoU:

| Task     | YOLO11n                                                                                 | YOLOv8n                                                                                  |
| -------- | --------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| Detect   | 5 of 5 ONNX detections matched, 5 detections, boxes within 12 px                        | 5 of 5 ONNX detections matched, 5 detections, boxes within 33 px                         |
| Segment  | 5 of 5 ONNX detections matched, 5 detections, boxes within 17 px, masks IoU ≥ 0.84      | 4 of 6 ONNX detections matched, 4 detections, boxes within 50 px, masks IoU ≥ 0.94       |
| Classify | same top-1 class, top-1 score 0.57 → 0.62                                               | same top-1 class, top-1 score 0.51 → 0.64                                                |
| Pose     | 4 of 4 ONNX detections matched, 4 detections, boxes within 5 px, keypoints within 28 px | 4 of 4 ONNX detections matched, 4 detections, boxes within 13 px, keypoints within 29 px |

Seven of the eight INT8 models found the same objects as ONNX; YOLOv8n-seg found 4 of the 6 ONNX detections. The largest difference of a box corner was 50 pixels of the 1080-pixel-high image, and the INT8 scores differed from ONNX, so validate the INT8 model on your own data, see [Benchmarks](#benchmarks) for the accuracy on COCO.

### Run with ONNX Runtime

To run an Ultralytics IMX500 export in your own Python code on a computer, load `model_imx.onnx` with ONNX Runtime and the session options of `mct-quantizers`, which register the MCT quantizer operators, as Ultralytics does. The example needs the packages that the first Ultralytics prediction installs and a `bus.jpg` image in the working directory:

```python
import mct_quantizers as mctq
import numpy as np
import onnxruntime as ort
from edgemdt_cl.pytorch.nms import nms_ort  # noqa: F401, registers the NMS operator of the model
from PIL import Image

# Export first: yolo export model=yolo11n.pt format=imx
options = mctq.get_ort_session_options()  # registers the MCT quantizer operators
options.enable_mem_reuse = False  # as Ultralytics does; without it, some models fail with a buffer shape mismatch
session = ort.InferenceSession("yolo11n_imx_model/model_imx.onnx", options, providers=["CPUExecutionProvider"])
labels = open("yolo11n_imx_model/labels.txt").read().splitlines()

# Letterbox the RGB image to 640x640 with gray padding, channels first, scaled to 0-1
image = Image.open("bus.jpg").convert("RGB")
r = 640 / max(image.size)
w, h = round(image.width * r), round(image.height * r)
canvas = Image.new("RGB", (640, 640), (114, 114, 114))
canvas.paste(image.resize((w, h), Image.BILINEAR), ((640 - w) // 2, (640 - h) // 2))
x = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255

boxes, scores, classes, n = session.run(None, {"input": x})
for box, score, c in zip(boxes[0][: n[0, 0]], scores[0], classes[0]):
    x1, y1, x2, y2 = (box - [(640 - w) // 2, (640 - h) // 2] * 2) / r  # back to the original image
    print(f"{labels[c]} {score:.2f} [{x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}]")
```

For YOLO11n, this printed the same 5 objects in `bus.jpg` as `YOLO()`, with scores within 0.04 and box corners within 7 pixels: the example resizes with Pillow, while Ultralytics resizes with OpenCV. Boxes are in pixels of the 640x640 input until the last line maps them back to the image.

## Deploy

`YOLO("yolo11n_imx_model")` loads `model_imx.onnx` from the directory and runs it with ONNX Runtime on the CPU, with the MCT quantizer operators of `mct-quantizers` and the NMS operator of `edge-mdt-cl`. This checks the quantized Ultralytics model on a computer before you copy it to the camera; it does not use the IMX500. The points below were run on the x86-64 export host with copies of one YOLO11n export:

- **CPU only**: Ultralytics runs the model with the CPU execution provider of ONNX Runtime, also when you pass `device=0`. The MCT quantizer operators make it slow: on 32 CPUs of the shared export host, the inference stage of `val` took 2032 to 4078 ms per image for the eight YOLO11n and YOLOv8n detection exports of the [benchmarks](#benchmarks), against 18.1 to 18.5 ms for their FP32 ONNX exports in the same runs. This is not the speed on the camera, see [Benchmarks](#benchmarks).
- **Fixed input size**: the model runs only at its export `imgsz`, which `YOLO()` reads from the metadata for a square export. An `imgsz` passed to `predict` or `val` that differs from it fails with `[ONNXRuntimeError] : 2 : INVALID_ARGUMENT : Got invalid dimensions for input: input for the following indices`, followed by `index: 2 Got: 320 Expected: 640` for `imgsz=320` on a 640-pixel export; export again to change the size. A rectangular export, such as `imgsz=(480, 640)`, predicts only when you pass the same `imgsz=(480, 640)`, and without it fails with `index: 2 Got: 640 Expected: 480`; `val` failed with and without it.
- **Batches**: the batch size is not fixed. A list of three images gave three results, also with `batch=3`, and `val` ran with `batch=4`, which gave 48.1 mAP50-95 on COCO8 on the x86-64 export host against 47.1 with `batch=1`.
- **Thresholds**: the NMS of the model keeps only detections with a score above the `conf` of the export. With the default 0.25, `predict` with `conf=0.1` gave the same 5 detections on `bus.jpg` as the default, and `conf=0.5` gave 4, see [Thresholds in the Model](#thresholds-in-the-model).
- **Directory name**: Ultralytics recognizes the format by `_imx_model` in the directory name, in any letter case, and reads the metadata only when the name ends with it. A directory named `mymodel` fails with `model='mymodel' is not a supported model format.`, and one named `yolo11n_imx_model_v2` loads without its metadata and returns wrong results without an error: class names `class0`, `class1`, and so on, and scores above 1. Rename the directory as you like, but keep `_imx_model` at the end, such as `custom_imx_model`.
- **Files to load**: `YOLO()` needs only the `.onnx` file in the directory, under any name; a directory with nothing but `model_imx.onnx` loaded with its class names and task. It loads the first `.onnx` file that it finds, so keep one there. Loading the `model_imx.onnx` file itself, instead of its directory, treats it as a plain ONNX model: on a computer with a CUDA GPU it first installs `onnxruntime-gpu`, which in the environment of this page (1.32.0) replaced the `protobuf` 4.25.5 that the IMX500 converter pins with 7.36.2, and then fails with `mct_quantizers:ActivationPOTQuantizer(-1) is not a registered function/op`.
- **macOS**: on an Apple silicon Mac, `YOLO()` loaded a directory exported on Linux, installed the packages it needs, and found the same 5 objects in `bus.jpg`. Validation on COCO8 gave 48.9 mAP50-95 there with MCT 2.6.2 and `mct-quantizers` 1.7.0, against 47.1 on the x86-64 export host with MCT 2.5.1 and `mct-quantizers` 1.6.0, both with ONNX Runtime 1.32.0. The export itself runs only on Linux.

### Raspberry Pi AI Camera

The steps below come from earlier versions of this page, written with `ultralytics` 8.3.28 to 8.3.234, and are carried over unchanged. No Raspberry Pi AI Camera was available for this page, so they were not run on the camera. On an x86-64 computer, the command of Step 4 installed Sony's `modlib` 1.5.0, the imports of the four scripts resolved, and the model class of each script loaded the `packerOut.zip` and `labels.txt` of an Ultralytics export made for this page; `AiCamera()` then stopped with `ImportError: libcamera module is not available...`, as expected without the camera. The [Application Module Library](https://github.com/SonySemiconductorSolutions/aitrios-rpi-application-module-library) lists Raspberry Pi OS Bookworm with Python 3.11 and Raspberry Pi OS Trixie with Python 3.13; the note below names the release that these steps were first tested with.

After exporting an Ultralytics YOLO11n model to IMX500 format, you can deploy it to the Raspberry Pi AI Camera for inference.

### Hardware Prerequisites

Make sure you have the following hardware:

1. Raspberry Pi 5 or Raspberry Pi 4 Model B
2. Raspberry Pi AI Camera

Connect the Raspberry Pi AI Camera to the 15-pin MIPI CSI connector on the Raspberry Pi and power on the Raspberry Pi.

### Software Prerequisites

!!! note

    This guide has been tested with Raspberry Pi OS Bookworm running on a [Raspberry Pi 5](../guides/raspberry-pi.md).

Step 1: Open a terminal window and execute the following commands to update the Raspberry Pi software to the latest version.

```bash
sudo apt update && sudo apt full-upgrade
```

Step 2: Install IMX500 firmware which is required to operate the IMX500 sensor.

```bash
sudo apt install imx500-all
```

Step 3: Reboot the Raspberry Pi for the changes to take effect.

```bash
sudo reboot
```

Step 4: Install the [AITRIOS Raspberry Pi application module library](https://github.com/SonySemiconductorSolutions/aitrios-rpi-application-module-library)

```bash
pip install git+https://github.com/SonySemiconductorSolutions/aitrios-rpi-application-module-library.git
```

Step 5: Run YOLO11 object detection, pose estimation, classification, and segmentation using the following scripts, which are available in [aitrios-rpi-application-module-library examples](https://github.com/SonySemiconductorSolutions/aitrios-rpi-application-module-library/tree/main/examples/aicam).

!!! note

    Make sure to replace `model_file` and `labels.txt` directories according to your environment before running these scripts.

!!! example "Python Scripts"

    === "Object Detection"

        ```python
        import numpy as np
        from modlib.apps import Annotator
        from modlib.devices import AiCamera
        from modlib.models import COLOR_FORMAT, MODEL_TYPE, Model
        from modlib.models.post_processors import pp_od_yolo_ultralytics


        class YOLO(Model):
            """YOLO model for IMX500 deployment."""

            def __init__(self):
                """Initialize the YOLO model for IMX500 deployment."""
                super().__init__(
                    model_file="yolo11n_imx_model/packerOut.zip",  # replace with proper directory
                    model_type=MODEL_TYPE.CONVERTED,
                    color_format=COLOR_FORMAT.RGB,
                    preserve_aspect_ratio=False,
                )

                self.labels = np.genfromtxt(
                    "yolo11n_imx_model/labels.txt",  # replace with proper directory
                    dtype=str,
                    delimiter="\n",
                )

            def post_process(self, output_tensors):
                """Post-process the output tensors for object detection."""
                return pp_od_yolo_ultralytics(output_tensors)


        device = AiCamera(frame_rate=16)  # Optimal frame rate for maximum FPS of the YOLO model running on the AI Camera
        model = YOLO()
        device.deploy(model)

        annotator = Annotator()

        with device as stream:
            for frame in stream:
                detections = frame.detections[frame.detections.confidence > 0.55]
                labels = [f"{model.labels[class_id]}: {score:0.2f}" for _, score, class_id, _ in detections]

                annotator.annotate_boxes(frame, detections, labels=labels, alpha=0.3, corner_radius=10)
                frame.display()
        ```

    === "Pose Estimation"

        ```python
        from modlib.apps import Annotator
        from modlib.devices import AiCamera
        from modlib.models import COLOR_FORMAT, MODEL_TYPE, Model
        from modlib.models.post_processors import pp_yolo_pose_ultralytics


        class YOLOPose(Model):
            """YOLO pose estimation model for IMX500 deployment."""

            def __init__(self):
                """Initialize the YOLO pose estimation model for IMX500 deployment."""
                super().__init__(
                    model_file="yolo11n-pose_imx_model/packerOut.zip",  # replace with proper directory
                    model_type=MODEL_TYPE.CONVERTED,
                    color_format=COLOR_FORMAT.RGB,
                    preserve_aspect_ratio=False,
                )

            def post_process(self, output_tensors):
                """Post-process the output tensors for pose estimation."""
                return pp_yolo_pose_ultralytics(output_tensors)


        device = AiCamera(frame_rate=17)  # Optimal frame rate for maximum FPS of the YOLO-pose model running on the AI Camera
        model = YOLOPose()
        device.deploy(model)

        annotator = Annotator()

        with device as stream:
            for frame in stream:
                detections = frame.detections[frame.detections.confidence > 0.4]

                annotator.annotate_keypoints(frame, detections)
                annotator.annotate_boxes(frame, detections, corner_length=20)
                frame.display()
        ```

    === "Classification"

        ```python
        import cv2
        import numpy as np
        from modlib.apps import Annotator
        from modlib.devices import AiCamera
        from modlib.models import COLOR_FORMAT, MODEL_TYPE, Model
        from modlib.models.post_processors import pp_cls


        class YOLOClassification(Model):
            """YOLO classification model for IMX500 deployment."""

            def __init__(self):
                """Initialize the YOLO classification model for IMX500 deployment."""
                super().__init__(
                    model_file="yolo11n-cls_imx_model/packerOut.zip",  # replace with proper directory
                    model_type=MODEL_TYPE.CONVERTED,
                    color_format=COLOR_FORMAT.RGB,
                    preserve_aspect_ratio=False,
                )

                self.labels = np.genfromtxt("yolo11n-cls_imx_model/labels.txt", dtype=str, delimiter="\n")

            def post_process(self, output_tensors):
                """Post-process the output tensors for classification."""
                return pp_cls(output_tensors)


        device = AiCamera()
        model = YOLOClassification()
        device.deploy(model)

        annotator = Annotator()

        with device as stream:
            for frame in stream:
                for i, label in enumerate([model.labels[id] for id in frame.detections.class_id[:3]]):
                    text = f"{i + 1}. {label}: {frame.detections.confidence[i]:.2f}"
                    cv2.putText(frame.image, text, (50, 30 + 40 * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 0, 100), 2)

                frame.display()
        ```

    === "Instance Segmentation"

        ```python
        import numpy as np
        from modlib.apps import Annotator
        from modlib.devices import AiCamera
        from modlib.models import COLOR_FORMAT, MODEL_TYPE, Model
        from modlib.models.post_processors import pp_yolo_segment_ultralytics


        class YOLOSegment(Model):
            """YOLO segmentation model for IMX500 deployment."""

            def __init__(self):
                """Initialize the YOLO segmentation model for IMX500 deployment."""
                super().__init__(
                    model_file="yolo11n-seg_imx_model/packerOut.zip",  # replace with proper directory
                    model_type=MODEL_TYPE.CONVERTED,
                    color_format=COLOR_FORMAT.RGB,
                    preserve_aspect_ratio=False,
                )

                self.labels = np.genfromtxt(
                    "yolo11n-seg_imx_model/labels.txt",  # replace with proper directory
                    dtype=str,
                    delimiter="\n",
                )

            def post_process(self, output_tensors):
                """Post-process the output tensors for instance segmentation."""
                return pp_yolo_segment_ultralytics(output_tensors)


        device = AiCamera(frame_rate=17)  # Optimal frame rate for maximum FPS of the YOLO-seg model running on the AI Camera
        model = YOLOSegment()
        device.deploy(model)

        annotator = Annotator()

        with device as stream:
            for frame in stream:
                detections = frame.detections[frame.detections.confidence > 0.4]

                labels = [f"{model.labels[c]}" for m, c, s, _, _ in detections]
                annotator.annotate_instance_segments(frame, detections)
                annotator.annotate_boxes(frame, detections, labels=labels)
                frame.display()
        ```

### Deployment Guides

- **[Raspberry Pi AI Camera documentation](https://www.raspberrypi.com/documentation/accessories/ai-camera.html)**: set up the camera, the IMX500 firmware, and the `rpicam-apps` and Picamera2 examples.
- **[AITRIOS Raspberry Pi AI Camera documentation](https://www.aitrios.sony-semicon.com/edge-ai-devices/raspberry-pi-ai-camera)**: Sony's documentation of the IMX500 tools, the converter, and the packager.
- **[Application Module Library](https://github.com/SonySemiconductorSolutions/aitrios-rpi-application-module-library)**: Sony's Python library for applications on the AI Camera, with [examples for Ultralytics YOLO models](https://github.com/SonySemiconductorSolutions/aitrios-rpi-application-module-library/tree/main/examples/aicam).
- **[Raspberry Pi guide](../guides/raspberry-pi.md)**: set up Ultralytics YOLO on a Raspberry Pi.
- **[Model deployment options](../guides/model-deployment-options.md)**: compare IMX500 with the other export formats.

## Limitations and Troubleshooting

- **pip 24.0 to 25.0: `ResolutionImpossible`**: in a new environment made with `python3 -m venv` on Ubuntu 24.04, which contains pip 24.0, installing the IMX packages stops with `Cannot install imx500-converter>=3.18.2 and imx500-converter[pt]==3.19.2 because these package versions have conflicting dependencies.`, and the first export, which installs them with the same pip, then fails with `No module named 'model_compression_toolkit'`. pip 24.2, 24.3.1, and 25.0 stopped the same way; pip 23.0.1, 25.1, and 26.3 resolved the same packages. Run `pip install --upgrade pip` first, as in the [Quickstart](#quickstart).
- **Python 3.12: `TypeError` about `lowBound`**: on Python 3.12, the first export installs PuLP 4 (4.3.1 in the environment of this page), which `model-compression-toolkit` 2.5.1 does not support, and fails with `TypeError: LpVariable.__init__() got an unexpected keyword argument 'lowBound'`. PuLP 4 requires Python 3.12 or newer, so Python 3.10 and 3.11 get PuLP 3 and export without the pin. Run `pip install "pulp<4"`, as in the [Quickstart](#quickstart), and export again.
- **Python 3.13 and newer**: the export stops with `IMX export requires Python>=3.10,<3.13.` before it installs anything. The IMX500 converter does not install there: its `uni-pytorch` package requires Python below 3.13, and pip stops with `No matching distribution found for ortools==9.9.3963 (from conv-allocator)`. MCT itself installs on Python 3.13: with the Python check of the export lifted for a test, the quantization ran and the export then failed with `FileNotFoundError: imxconv-pt not found. Install with: pip install imx500-converter[pt]`. For the export, use Python 3.10 to 3.12; the system Python 3.13 of Raspberry Pi OS Trixie cannot run it.
- **macOS and Windows**: the export stops with `Export only supported on Linux. See https://developer.aitrios.sony-semicon.com/en/docs/raspberry-pi-ai-camera/imx500-converter?version=3.17.3&progLang=` on macOS; the same check stops it on Windows, where it was not run. Export on Linux or with [Ultralytics Platform](../platform/train/models.md#export-model); `YOLO()` can still run the exported directory on a Mac, see [Deploy](#deploy).
- **No Java**: without `java` on the `PATH`, the export runs `sudo apt` to install `openjdk-21-jre` on Ubuntu and Debian 13 or newer, or `openjdk-17-jre` on Debian 12 and Raspberry Pi OS Bookworm, and on Ubuntu logs `Ultralytics requirement ['openjdk-21-jre'] not found, attempting AutoUpdate...` first; on other Linux distributions it installs nothing. Without `sudo` rights it logs `Command '['sudo', 'apt', 'update']' returned non-zero exit status 1.`, quantizes the model, and fails in the converter with `java: command not found` and `returned non-zero exit status 127.` Install Java 17 or newer, see [Quickstart](#quickstart).
- **Automatic installation turned off**: with `YOLO_AUTOINSTALL=false` and a plain `pip install ultralytics`, the export logs `Ultralytics requirements ['model-compression-toolkit>=2.4.1', 'edge-mdt-cl>=1.1.0', 'edge-mdt-tpc>=1.2.0', 'pydantic<2.12', 'imx500-converter[pt]>=3.18.2'] not found, AutoUpdate disabled by YOLO_AUTOINSTALL=False` and fails with `No module named 'model_compression_toolkit'`. Install the packages first, see [Quickstart](#quickstart).
- **Other models and sizes**: the other families and sizes that were tried fail, most with `IMX export only supported for YOLOv8n and YOLO11n models.`; the exception is classification, where the s models also export, see [Supported Tasks](#supported-tasks).
- **Semantic segmentation, depth estimation, and OBB**: semantic segmentation models fail with `IMX export only supported for detection, pose estimation, classification, and segmentation models.`, depth models with `IMX export is not supported for depth models.`, and OBB models with the same message as semantic segmentation.
- **`batch`, `dynamic`, `opset`, `simplify`, `optimize`, and `workspace`**: `batch` other than 1, `dynamic=True`, any `opset`, `simplify=False`, `optimize=True`, and any `workspace` fail with `argument 'batch' is not supported for format='imx'` and the same message for the others; the defaults pass. The exported model accepts any batch size anyway, see [Deploy](#deploy).
- **`nms`**: detection, segmentation, and pose models always embed NMS, and `nms=None` or `nms=False` logs `IMX export requires nms=True, setting nms=True.`. Classification models fail with `'nms=True' is not valid for classification models.`
- **`device=cpu` on a computer with a GPU**: while a CUDA GPU is visible, the export with `device=cpu` fails in MCT with `RuntimeError: ShapeProp error for: node=%sub`: MCT 2.5.1 and `mct-quantizers` 1.6.0 put their tensors on the GPU whenever PyTorch sees one, while Ultralytics keeps the model on the CPU. Without `device`, the export uses the GPU and completes. To quantize on the CPU, hide the GPU with `CUDA_VISIBLE_DEVICES=""`; with no GPU visible, the export with and without `device=cpu` completed.
- **Large image sizes**: at `imgsz=1280`, detection and segmentation exports fail in the converter with `#boxes X #classes exceeds the supported limit of 2097120`, and pose exports with `Not enough memory, available: 8.00MB , required: 19.73MB` (19.71 MB for YOLOv8n); export at 704 pixels or less, see [Image Size](#image-size).
- **Repeated exports differ**: 5 exports of YOLO11n with the same default settings, 3 on the GPU and 2 on the CPU, gave 5 different `packerOut.zip` files of 2,291,836 to 2,292,214 bytes and 30.3 to 32.1 mAP50-95 on the 500 COCO images of the [benchmarks](#benchmarks). Compare exports on your own validation data rather than one run.
- **Output directory**: every export of one checkpoint deletes and rewrites `yolo11n_imx_model/`, whatever its `imgsz`, `data`, or `conf`, so rename the directory before you export a second variant and keep `_imx_model` at the end of the name.
- **Messages in the export log**: MCT logs `OperatorSetNames.DEPTHWISE_CONV is not in model.` and, with fewer than 10 calibration images, `Not enough images in representative dataset to generate 10 data points, only 4 were generated`; neither stops the export.
- **Export on a Raspberry Pi**: the export checks only for Linux and Python 3.10 to 3.12, so it does not stop on Raspberry Pi OS Bookworm with Python 3.11, but this was not run for this page; the Ultralytics test suite skips the IMX export on a Raspberry Pi because it ran out of memory on a Raspberry Pi 5 with 16 GB. Export on another Linux computer and copy `packerOut.zip` and `labels.txt` to the Raspberry Pi.

For other errors, see the [Common Issues guide](../guides/yolo-common-issues.md).

## Benchmarks

No Raspberry Pi AI Camera was available for this page, so the speed and accuracy of the models on the IMX500 were not measured again. The tables below are the measurements on the Raspberry Pi AI Camera that the Ultralytics team made for earlier versions of this page, carried over unchanged. The detection rows were measured again when the pose export was added, first released in `ultralytics` 8.3.167; the classification rows were added with the classification export, first released in 8.3.222, and the pose rows with the pose export, first released in 8.3.167.

=== "Latency"

    Inference time on the Raspberry Pi AI Camera, in ms per image.

    | Model        | `imgsz` | Inference time on the AI Camera (ms/im) |
    | ------------ | ------- | --------------------------------------- |
    | YOLOv8n      | 640     | 58.79                                   |
    | YOLO11n      | 640     | 58.82                                   |
    | YOLOv8n-pose | 640     | 58.79                                   |
    | YOLO11n-pose | 640     | 62.50                                   |
    | YOLOv8n-cls  | 224     | 33.31                                   |
    | YOLO11n-cls  | 224     | 33.31                                   |

=== "Accuracy"

    Accuracy of the exported models on the Raspberry Pi AI Camera.

    | Model        | Validation data | mAP<sub>50-95</sub>(B) |
    | ------------ | --------------- | ---------------------- |
    | YOLOv8n      | COCO128         | 0.470                  |
    | YOLO11n      | COCO128         | 0.517                  |
    | YOLOv8n-pose | COCO8-Pose      | 0.687                  |
    | YOLO11n-pose | COCO8-Pose      | 0.788                  |

    | Model       | Validation data | Top-1 accuracy | Top-5 accuracy |
    | ----------- | --------------- | -------------- | -------------- |
    | YOLOv8n-cls | ImageNet10      | 0.25           | 0.5            |
    | YOLO11n-cls | ImageNet10      | 0.25           | 0.417          |

=== "Size"

    Size of `packerOut.zip` in MB, as recorded with those versions.

    | Model        | `packerOut.zip` (MB) |
    | ------------ | -------------------- |
    | YOLOv8n      | 2.1                  |
    | YOLO11n      | 2.2                  |
    | YOLOv8n-pose | 2.0                  |
    | YOLO11n-pose | 2.1                  |
    | YOLOv8n-cls  | 2.3                  |
    | YOLO11n-cls  | 2.3                  |

- **COCO128**, used for the detection rows, is [the first 128 images of COCO train2017](https://platform.ultralytics.com/ultralytics/datasets/coco128), on which the models were trained, so its values are higher than on validation images: on the export host, the PyTorch YOLOv8n and YOLO11n models reached 0.450 and 0.511 mAP50-95 on COCO128. The camera values of both models, 0.470 and 0.517, are above these PyTorch values; the `conf` and the calibration data of those exports are not recorded, and the camera runs could not be repeated for this page, so the cause was not established.
- **ImageNet10**, used for the classification rows, has [12 validation images](https://platform.ultralytics.com/ultralytics/datasets/imagenet10), and on the export host the PyTorch YOLOv8n-cls and YOLO11n-cls models scored the same 0.25 top-1 and 0.5 and 0.417 top-5 accuracy as the camera, so these rows show that the camera matched PyTorch on 12 images, not the accuracy of the models. On the 102 validation images of `imagenet100`, YOLO11n-cls reached 40.2% top-1 in PyTorch and 36.3% as `model_imx.onnx` of the default export, and YOLOv8n-cls 40.2% and 34.3%.
- **COCO8-Pose**, used for the pose rows, has [4 validation images](https://platform.ultralytics.com/ultralytics/datasets/coco8-pose); the PyTorch YOLOv8n-pose and YOLO11n-pose models reached 0.666 and 0.743 box mAP50-95 on it on the export host.
- **Size**: the `packerOut.zip` files of the exports for this page are listed in [Supported Tasks](#supported-tasks).

### Accuracy on the Export Host

The table compares the accuracy of `model_imx.onnx`, the quantized model in the export, run by `YOLO()` on the CPU of the export host, an **AMD EPYC 9655** server, with the PyTorch model and its FP32 ONNX export. The IMX500 runs the compiled form of the same INT8 model; its accuracy on the camera was not measured for this page.

=== "Accuracy"

    mAP<sup>val</sup> 50-95 on 500 images of COCO val2017, higher is better; for segmentation and pose, the box and the mask or keypoint accuracy. The IMX columns differ in the calibration images and the `conf` of the export, see [Calibration](#calibration) and [Thresholds in the Model](#thresholds-in-the-model). The best IMX value of each row is in bold, both on a tie.

    | Model             | PyTorch | ONNX FP32 | IMX, default (4 images, `conf` 0.25) | IMX, 4 images, `conf=0.001` | IMX, 500 images, `conf` 0.25 | IMX, 500 images, `conf=0.001` |
    | ----------------- | ------- | --------- | ------------------------------------ | --------------------------- | ---------------------------- | ----------------------------- |
    | YOLO11n           | 40.3    | 40.3      | 30.3                                 | 37.4                        | 33.0                         | **38.3**                      |
    | YOLO11n-seg box   | 40.0    | 40.0      | 31.6                                 | **37.0**                    | 31.8                         | **37.0**                      |
    | YOLO11n-seg mask  | 33.2    | 33.2      | 27.7                                 | **32.1**                    | 28.0                         | 31.7                          |
    | YOLO11n-pose box  | 72.1    | 72.1      | 64.7                                 | **69.3**                    | 64.3                         | 68.4                          |
    | YOLO11n-pose pose | 52.1    | 52.1      | 40.0                                 | 41.5                        | 40.2                         | **44.4**                      |
    | YOLOv8n           | 38.6    | 38.6      | 29.0                                 | 35.5                        | 29.7                         | **36.3**                      |
    | YOLOv8n-seg box   | 38.0    | 38.0      | 23.8                                 | **34.3**                    | 23.9                         | 33.7                          |
    | YOLOv8n-seg mask  | 31.7    | 31.7      | 21.3                                 | **29.9**                    | 21.5                         | 29.8                          |
    | YOLOv8n-pose box  | 71.1    | 71.1      | 58.5                                 | **66.2**                    | 58.3                         | 64.9                          |
    | YOLOv8n-pose pose | 53.2    | 53.2      | 41.5                                 | **46.3**                    | 40.5                         | 43.4                          |

- **ONNX FP32** gave the same values as PyTorch in every row.
- **The `conf` of the export** explains most of the difference of the default export, except for the keypoints of both pose models: `conf=0.001` raised the accuracy by 1.5 to 10.5 points. With it, the INT8 model was 1.1 to 10.6 points below PyTorch, the most for YOLO11n-pose keypoints.
- **500 calibration images** with `conf=0.001` were 1.5 to 9.8 points below PyTorch.

Measured with `ultralytics` 8.4.220, `model-compression-toolkit` 2.5.1, `imx500-converter` 3.19.2, PyTorch 2.15.0, and ONNX Runtime 1.32.0 (with `protobuf` 7.36.2) on Python 3.11 at `batch=1`. `model_imx.onnx` and the ONNX FP32 models ran with the CPU execution provider, except YOLOv8n-seg FP32, which ran with the CUDA execution provider; PyTorch ran on the RTX PRO 6000 GPU with `rect=False`, at the same 640x640 input as the exported models. Accuracy is on the last 500 images of COCO val2017 in sorted order, for pose the last 500 images with people, so it differs from the values for the full validation set on the [YOLO11 model page](../models/yolo11.md). The 500 calibration images are the first 500 images of COCO train2017 in sorted order, and for pose the first 500 with people. Each IMX column is one export; repeated exports differ, see [Limitations and Troubleshooting](#limitations-and-troubleshooting).

## About Sony IMX500

<p align="center">
  <img width="100%" src="https://cdn.ul.run/i/206ebf34f868bfca400757f6d3caff71.avif" alt="Raspberry Pi AI Camera with Sony IMX500 sensor">
</p>

Sony's [IMX500 Intelligent Vision Sensor](https://www.aitrios.sony-semicon.com/edge-ai-devices/raspberry-pi-ai-camera) runs AI processing on the sensor itself, so a camera can send [inference results](https://www.ultralytics.com/blog/empowering-edge-ai-with-sony-imx500-and-aitrios) as metadata with each frame, or only the metadata, instead of images alone. Sony's [Model Compression Toolkit (MCT)](https://github.com/SonySemiconductorSolutions/mct-model-optimization) quantizes the model for the sensor, see the Ultralytics blog post on [MCT](https://www.ultralytics.com/blog/sonys-mct-bridging-ai-research-to-real-time-edge), and the IMX500 converter compiles the quantized model; on the Raspberry Pi, the packager of the `imx500-all` tools turns `packerOut.zip` into the firmware file that the camera loads.

<p align="center">
  <img width="640" src="https://cdn.ul.run/i/932006d7bb653f4878ab378a9f877735.avif" alt="Sony IMX500 YOLO model deployment workflow">
</p>

## FAQ

### Can I export Ultralytics YOLO26 to the Sony IMX500?

No: the Ultralytics IMX500 export supports only YOLO11n and YOLOv8n, plus YOLO11s-cls and YOLOv8s-cls for classification, and a YOLO26 detection, segmentation, classification, or pose model fails with `IMX export only supported for YOLOv8n and YOLO11n models.`; semantic segmentation, depth, and OBB models fail earlier with the message for their task. Ultralytics uses MCT settings made for the layers of these two models. Train or fine-tune a YOLO11n or YOLOv8n model on your data to deploy it on the Raspberry Pi AI Camera, see [Supported Tasks](#supported-tasks).

### Can I test an Ultralytics IMX500 model without the Raspberry Pi AI Camera?

Yes: `YOLO("yolo11n_imx_model")` runs the quantized `model_imx.onnx` that the Ultralytics export writes next to `packerOut.zip` on the CPU of a Linux computer or a Mac, so you can predict and validate the INT8 model before you copy it to the camera, see [Deploy](#deploy). This checks the quantization, not the IMX500: the speed and the results on the camera were not measured for this page.

### Why is the IMX500 model less accurate than the PyTorch model?

An Ultralytics IMX500 export is INT8, and by default its NMS keeps only detections with a score above 0.25, which `val` counts against it: on 500 COCO images on the export host, the default export was 5.5 to 14.2 mAP50-95 points below PyTorch, and an export with `conf=0.001` 1.1 to 10.6 points below it, see [Benchmarks](#benchmarks). Calibrate on images from your own data with `data`, export with `conf=0.001` to measure the quantization, and keep the default `conf` or the threshold of your application for the camera, see [Thresholds in the Model](#thresholds-in-the-model).

### Can I export an Ultralytics IMX500 model on a Raspberry Pi or a Mac?

The Ultralytics IMX500 export runs only on Linux with Python 3.10 to 3.12; on a Mac it stops with `Export only supported on Linux. See https://developer.aitrios.sony-semicon.com/en/docs/raspberry-pi-ai-camera/imx500-converter?version=3.17.3&progLang=`. On a Raspberry Pi, it does not stop on Raspberry Pi OS Bookworm with Python 3.11, but this was not run for this page, and the Ultralytics tests skip it there because it ran out of memory on a Raspberry Pi 5 with 16 GB. Export on a Linux computer or with [Ultralytics Platform](../platform/train/models.md#export-model) and copy `packerOut.zip` and `labels.txt` to the Raspberry Pi, see [Limitations and Troubleshooting](#limitations-and-troubleshooting).
