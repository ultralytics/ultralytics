---
comments: true
title: Export Ultralytics YOLO26 to LiteRT (TFLite) for Android NPUs
description: Export Ultralytics YOLO26 to Google LiteRT (TFLite) with format=litert. Static INT8 runs all seven tasks on Snapdragon and MediaTek Dimensity 9500 NPUs; covers quantization, Android NPU setup, browsers, and Intel devices.
keywords: YOLO26, LiteRT, LiteRT export, TFLite, TensorFlow Lite, LiteRT.js, INT8 quantization, w8a32, w8a16, Android, Android NPU, Snapdragon NPU, Qualcomm NPU, MediaTek NPU, on-device inference, edge deployment, WebGPU
---

# Google LiteRT Export

[LiteRT](https://developers.google.com/edge/litert/overview) is Google's runtime for on-device AI and the new name of TensorFlow Lite (TFLite). Exporting an [Ultralytics YOLO26](../models/yolo26.md) model with `format="litert"` creates a single `.tflite` file for Android and iOS phones, embedded Linux boards, and web browsers, in FP32 or with one of three INT8 [quantization](https://www.ultralytics.com/glossary/model-quantization) schemes.

## At a Glance

| Property          | Details                                                                                                                                                                                                                     |
| ----------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `format` argument | `litert`. The older `tflite` and `tfjs` values still work: they log a deprecation warning and export the same LiteRT file                                                                                                   |
| Output            | `yolo26n.tflite`, one file with the class names, task, and image size stored inside it as [metadata](#output-format); quantized exports are named `yolo26n_w8a32.tflite`, `yolo26n_int8.tflite`, and `yolo26n_w8a16.tflite` |
| Runs on           | Android and iOS devices, embedded Linux boards, desktop CPUs, web browsers through [LiteRT.js](https://developers.google.com/edge/litert/web), and [Intel GPUs and NPUs](#intel-gpu-and-npu-inference)                      |
| Runtime           | LiteRT: the `ai-edge-litert` Python package (2.1.4 or newer), the LiteRT libraries for Android and iOS, or LiteRT.js                                                                                                        |
| Precision         | FP32, `w8a32`, INT8, and `w8a16`. See [Quantization](#quantization) for YOLO26n file sizes.                                                                                                                                 |
| Export host       | Linux x86-64 or macOS on Apple silicon, with Python 3.10 or newer. The export runs on the CPU and needs no GPU                                                                                                              |

!!! tip "Export in the cloud"

    [Ultralytics Platform](../platform/train/models.md#export-model) can export a trained model to LiteRT for you, so you do not need a local export environment.

## Quickstart

Install the Ultralytics package with the LiteRT export dependencies:

```bash
pip install "ultralytics[export-litert]"
```

This installs `litert-torch`, which brings the `ai-edge-litert` and `litert-quantizer` versions it is built for. With a plain `pip install ultralytics`, the first export installs the missing packages, and can stop with an error [if that replaces PyTorch](#limitations-and-troubleshooting). The export has these version requirements:

| Package            | Required version                                                                                                            |
| ------------------ | --------------------------------------------------------------------------------------------------------------------------- |
| Python             | 3.10 or newer                                                                                                               |
| `litert-torch`     | 0.11.0 or newer                                                                                                             |
| `torch`            | 2.9.0 or newer and below 2.17.0 with `litert-torch` 0.12.0, or below 2.15.0 with 0.11.1, the newest version for Python 3.10 |
| `torchao`          | The version `litert-torch` requires; on PyTorch 2.9 the export installs a version below 0.18.0                              |
| `ai-edge-litert`   | The version `litert-torch` requires to export; 2.1.4 or newer, on Python 3.10 or newer, to run                              |
| `litert-quantizer` | The version `litert-torch` requires, for `quantize="w8a32"`, `quantize=8`, and `"w8a16"`                                    |

For other installation methods, see the [installation guide](../quickstart.md). Then export your model and load the exported file to run inference or validate its accuracy.

!!! example "Export"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a YOLO26 model
        model = YOLO("yolo26n.pt")

        # Export with static INT8 for Android NPU, GPU, and CPU deployment (recommended for mobile)
        model.export(format="litert", quantize=8)  # creates 'yolo26n_int8.tflite'

        # Export with dynamic INT8 (INT8 weights, FP32 activations; needs no calibration data)
        model.export(format="litert", quantize="w8a32")  # creates 'yolo26n_w8a32.tflite'
        ```

    === "CLI"

        ```bash
        # Export with static INT8 for Android NPU, GPU, and CPU deployment (recommended for mobile)
        yolo export model=yolo26n.pt format=litert quantize=8 # creates 'yolo26n_int8.tflite'

        # Export with dynamic INT8 (INT8 weights, FP32 activations; needs no calibration data)
        yolo export model=yolo26n.pt format=litert quantize=w8a32 # creates 'yolo26n_w8a32.tflite'
        ```

!!! example "Predict"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load the exported LiteRT model
        model = YOLO("yolo26n_int8.tflite")

        # Run inference
        results = model("https://ultralytics.com/images/bus.jpg")
        ```

    === "CLI"

        ```bash
        # Run inference with the exported LiteRT model
        yolo predict model=yolo26n_int8.tflite source='https://ultralytics.com/images/bus.jpg'
        ```

!!! example "Validate"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load the exported LiteRT model
        model = YOLO("yolo26n_int8.tflite")

        # Validate accuracy on the COCO8 dataset
        metrics = model.val(data="coco8.yaml")
        ```

    === "CLI"

        ```bash
        # Validate the exported LiteRT model
        yolo val model=yolo26n_int8.tflite data=coco8.yaml
        ```

## Supported Tasks

LiteRT export supports all seven Ultralytics tasks with [YOLOv8](../models/yolov8.md), [YOLO11](../models/yolo11.md), and [YOLO26](../models/yolo26.md) models: [detection](../tasks/detect.md), [segmentation](../tasks/segment.md), [semantic segmentation](../tasks/semantic.md), [depth estimation](../tasks/depth.md), [classification](../tasks/classify.md), [pose estimation](../tasks/pose.md), and [OBB](../tasks/obb.md). Semantic segmentation and depth estimation are available only with YOLO26, the only family that ships those heads.

## Export Arguments

| Argument   | Type                      | Default    | Description                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| ---------- | ------------------------- | ---------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `format`   | `str`                     | `'litert'` | Target format for the exported model, defining compatibility with various deployment environments.                                                                                                                                                                                                                                                                                                                                                                                                      |
| `imgsz`    | `int` or `tuple`          | `640`      | Image size of the model input: an integer for square images or a tuple `(height, width)`. When not passed, the export uses the size the checkpoint was trained at. The official YOLO26 checkpoints use `640` for detect, segment, and pose models and for semantic models pretrained on ADE20K, `1024` for OBB models and for semantic models pretrained on Cityscapes, `768` for depth, and `224` for classify.                                                                                        |
| `quantize` | `int` or `str`            | `None`     | Quantization scheme: `'w8a32'` (INT8 weights, FP32 activations, no calibration), `8` (INT8 weights and activations, calibrated on `data`), or `'w8a16'` (INT8 weights, INT16 activations, calibrated on `data`); `32`/unset is FP32. `16` raises an error, and a checkpoint trained with `quantize=8` cannot be exported to LiteRT, see [Limitations and Troubleshooting](#limitations-and-troubleshooting). Replaces the deprecated `half`/`int8` flags.                                               |
| `data`     | `str`                     | `None`     | Dataset YAML used for calibration with `quantize=8` and `'w8a16'`; classification instead takes a dataset directory or a built-in dataset name. Calibration uses the `val` split unless `split` is set. If omitted, Ultralytics uses the task calibration dataset (`coco128.yaml` for detection, `coco128-seg.yaml` for segmentation, `cityscapes8.yaml` for semantic segmentation, `depth8.yaml` for depth, `imagenet100` for classification, `coco8-pose.yaml` for pose, and `dota128.yaml` for OBB). |
| `fraction` | `float`, `int`, or `list` | `1.0`      | Calibration subset: a ratio, an image count (integers above `1`), or a `[train, val, test]` list, from which the entry of the calibration split is used.                                                                                                                                                                                                                                                                                                                                                |
| `nms`      | `bool`, optional          | `None`     | Select raw output (`None`, default) or the NMS-free head (`False`, FP32 and `'w8a32'` exports only). Embedded NMS (`True`) is not available for LiteRT. See [output format](#output-format).                                                                                                                                                                                                                                                                                                            |
| `batch`    | `int`                     | `1`        | Batch size of the exported model, fixed in the input shape. Also the batch size used for calibration.                                                                                                                                                                                                                                                                                                                                                                                                   |
| `embed`    | `int`                     | `None`     | Append the first `n` Detect [feature maps](../modes/export.md#feature-map-outputs) as the last `n` outputs (finest first).                                                                                                                                                                                                                                                                                                                                                                              |
| `device`   | `str`                     | `None`     | The export always runs on the CPU, whatever value is passed.                                                                                                                                                                                                                                                                                                                                                                                                                                            |

For the arguments shared by all formats, see the [Export mode documentation](../modes/export.md).

!!! note "Image size of the official mobile and web models"

    The official LiteRT, [Core ML](coreml.md), and [QNN](qnn.md) mobile models are exported at `imgsz=640`, and at `imgsz=224` for classification. The Cityscapes semantic, depth, and OBB checkpoints export at a larger size by default, so pass `imgsz=640` to match them.

### Quantization

`quantize` selects one of three INT8 schemes. All of them store the weights as 8-bit integers and differ in how the activations, the values that flow between layers, are stored:

| `quantize`    | Weights | Activations | Calibration data | YOLO26n file           | Size    |
| ------------- | ------- | ----------- | ---------------- | ---------------------- | ------- |
| unset or `32` | FP32    | FP32        | No               | `yolo26n.tflite`       | 10.0 MB |
| `'w8a32'`     | INT8    | FP32        | No               | `yolo26n_w8a32.tflite` | 2.9 MB  |
| `8`           | INT8    | INT8        | Yes              | `yolo26n_int8.tflite`  | 3.1 MB  |
| `'w8a16'`     | INT8    | INT16       | Yes              | `yolo26n_w8a16.tflite` | 3.1 MB  |

- **Inputs and outputs**: the input and the outputs stay `float32` in all four precisions, so inference code written for the FP32 model runs a quantized model exported with the same `nms` layout unchanged.
- **`8` (static INT8, recommended for Android)**: quantizes both weights and activations to 8-bit integers (keeping head outputs float32 and the final classification linear weights FP16), keeping the compact ~3 MB nano download size while compiling cleanly on Snapdragon and MediaTek Dimensity 9500 NPUs as well as LiteRT GPU and XNNPACK CPU backends. This is the precision of the official `ultralytics_yolo` `0.9.3+` Android mobile models in [Measured Performance](#measured-performance).
- **`'w8a32'`**: dynamic-range quantization. It needs no calibration data and supports the [NMS-free head](#output-format) with `nms=False`, running on CPU and GPU (it does not compile fully on Snapdragon or MediaTek NPUs).
- **`8` and `'w8a16'` calibration**: the export calibrates on every full batch of the `val` split of `data`, or of the split you set with `split`, defaulting to the task calibration dataset (`coco128.yaml` for detection) when `data` is omitted, and warns below 300 images. Use `fraction` to limit the number of images.
- **Head outputs with `quantize=8` and `'w8a16'`**: for detect, segment, depth, classify, pose, and OBB models the output layers of the head and the operations that decode them stay in floating point, because static quantization clips class scores and depth values at the calibrated range, and `quantize=8` coarsens box coordinates. Depth models also keep the upsampling and additions between the convolutions of the head in floating point.
- **NMS-free head**: `quantize=8` and `'w8a16'` exports of a YOLO26 or YOLOv10 model use the one-to-many head and return raw predictions that need NMS, also with `nms=False`.
- **FP16**: there is no FP16 export. LiteRT GPU delegates run an FP32 model in [half precision](https://www.ultralytics.com/glossary/half-precision) by default, so `quantize=16` is not needed and raises an error.

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n.pt")

        # Calibrate on 10% of the COCO validation images (500 images); replace coco.yaml with your own dataset
        model.export(format="litert", quantize=8, data="coco.yaml", fraction=0.1)  # creates 'yolo26n_int8.tflite'

        # Load the exported INT8 model and run inference
        model = YOLO("yolo26n_int8.tflite")
        results = model("https://ultralytics.com/images/bus.jpg")
        ```

    === "CLI"

        ```bash
        # Calibrate on 10% of the COCO validation images (500 images); replace coco.yaml with your own dataset
        yolo export model=yolo26n.pt format=litert quantize=8 data=coco.yaml fraction=0.1 # creates 'yolo26n_int8.tflite'

        # Run inference with the exported INT8 model
        yolo predict model=yolo26n_int8.tflite source='https://ultralytics.com/images/bus.jpg'
        ```

For YOLO26n-depth exported at 768 pixels with `quantize="w8a16"` and the four default `depth8.yaml` calibration images, keeping the head outputs in floating point raised δ<sub>1</sub> from 65.24% to 78.50% and reduced RMSE from 0.816 m to 0.578 m. These results use single-scale validation with median depth alignment on all 654 [NYU Depth v2](../datasets/depth/nyu-depth-v2.md) validation images. Validate a quantized model on your own data before you deploy it.

## Output Format

The export writes one `.tflite` file. The model takes one input with shape `(batch, 3, height, width)`: RGB, channels first (NCHW), `float32`, scaled to 0-1. This differs from the TFLite files of the earlier `format="tflite"` export, which took channels-last (NHWC) images. The `nms` argument and the task set the outputs. The shapes below are for the official YOLO26n checkpoints at their default export size, with the Cityscapes checkpoint `yolo26n-sem.pt` for semantic segmentation:

| Task     | Default `imgsz` | Output with `nms=None`                                  | Output with `nms=False`                              |
| -------- | --------------- | ------------------------------------------------------- | ---------------------------------------------------- |
| Detect   | `640`           | `(1, 84, 8400)`                                         | `(1, 1000, 6)`                                       |
| Segment  | `640`           | `(1, 116, 8400)` and `(1, 32, 160, 160)`                | `(1, 1000, 38)` and `(1, 32, 160, 160)`              |
| Semantic | `1024`          | `(1, 19, 1024, 1024)`, a score for each class and pixel | Same as `nms=None`                                   |
| Depth    | `768`           | `(1, 1, 768, 768)`, depth map                           | Same as `nms=None`                                   |
| Classify | `224`           | `(1, 1000)`, class probabilities                        | Same as `nms=None`                                   |
| Pose     | `640`           | `(1, 56, 8400)`                                         | `(1, 1000, 57)`: 6 box values, then 17 keypoints x 3 |
| OBB      | `1024`          | `(1, 20, 21504)`                                        | `(1, 1000, 7)`: 4 box values, score, class, angle    |

- **Raw output (`nms=None`)**: shape `(batch, values, anchors)`. For each anchor: the box center x, center y, width, and height, then the class scores, then the values of the task (32 mask coefficients, 17 x 3 keypoint values, or the OBB angle in radians). The box values and the keypoint x and y are normalized to 0-1, so multiply them by the input width and height. Apply NMS yourself.
- **NMS-free output (`nms=False`)**: `max_det` (default 1000) rows of `x1, y1, x2, y2, score, class` in input pixels, with no NMS step. OBB rows are `center x, center y, width, height, score, class, angle`, with the angle in radians. Filter the rows by score. Available for FP32 and `'w8a32'` exports of models with an NMS-free head.
- **Segmentation**: the 32 mask coefficients are the last 32 values of each anchor or row, and the second output holds the mask prototypes.
- **Semantic segmentation**: the output holds class scores, not the class map of the [ONNX export](onnx.md#output-format), so take the argmax over the class axis in your own code.

`YOLO("yolo26n.tflite")` reads the layout from the file metadata and scales the coordinates, so you only need these details when you run the model in your own code. The metadata is a `metadata.json` entry that the export appends to the file as a ZIP archive, readable with any ZIP library. Its keys include `names`, `task`, `imgsz`, `stride`, `batch`, `end2end`, `args`, and, for pose models, `kpt_shape`.

### Run with the LiteRT Interpreter

To run the model outside the Ultralytics package, load it with the interpreter of the `ai-edge-litert` package. Read the input and output shapes from the model instead of relying on tensor names. A segmentation model has two outputs: the 3-D one holds the detections and the 4-D one the mask prototypes.

```python
# Export first: yolo export model=yolo26n.pt format=litert nms=False
import json
import zipfile

import numpy as np
from ai_edge_litert.interpreter import Interpreter

interpreter = Interpreter(model_path="yolo26n.tflite")
interpreter.allocate_tensors()

image = np.zeros((1, 3, 640, 640), dtype=np.float32)  # your preprocessed image: RGB, NCHW, 0-1
interpreter.set_tensor(interpreter.get_input_details()[0]["index"], image)
interpreter.invoke()
detections = interpreter.get_tensor(interpreter.get_output_details()[0]["index"])[0]  # shape (1000, 6)
assert detections.shape == (1000, 6), "export the model with nms=False"
detections = detections[detections[:, 4] > 0.25]  # keep rows above the confidence threshold

with zipfile.ZipFile("yolo26n.tflite") as z:
    names = json.loads(z.read("metadata.json"))["names"]  # {'0': 'person', '1': 'bicycle', ...}
```

## Deploy

`YOLO("yolo26n.tflite")` runs the model with the `ai-edge-litert` interpreter on the CPU, with up to 8 threads. On Linux, the CPU affinity (`taskset`, Docker `--cpuset-cpus`) and a cgroup CPU quota (Docker `--cpus`) can lower that count, down to one thread. Other `device` values, such as `0` or `mps`, also run on the CPU; `xpu` and `npu` select [Intel hardware](#intel-gpu-and-npu-inference). The [inference devices table](../modes/predict.md#inference-devices) compares these names across formats.

The model always runs at its export `imgsz` and `batch`, which Ultralytics reads from the file metadata. An `imgsz` passed to `predict` or `val` is ignored. Larger batches are split into chunks of the export batch size and smaller ones are padded, so any number of images works.

### Intel GPU and NPU Inference

Exported `.tflite` models run on Intel hardware through the [LiteRT Intel OpenVINO](https://developers.google.com/edge/litert/next/intel) plugin. Pass `device=xpu` for the GPU or `device=npu` for the NPU, and Ultralytics installs `ai-edge-litert>=2.3.0` and `ai-edge-litert-sdk-intel` on first use. The plugin pins its own `openvino` version, so keep it in a separate environment if you also run [OpenVINO](openvino.md) models with a different version. The NPU needs a processor with [YOLO26 NPU support](intel.md#npu-support-by-processor-generation) and the [Intel NPU driver](intel.md#install-the-drivers-on-ubuntu); see the [latency measured on a Core Ultra X7 358H](#intel-core-ultra-x7-358h). On a machine without the requested Intel device, the OpenVINO plugin fails to compile the model and LiteRT runs it on its own CPU backend (XNNPACK), not through OpenVINO: on an AMD server CPU, YOLO26n took 29 to 30 ms per image with `device=xpu` and `device=npu`, against 18 ms with `device=cpu`. Ultralytics logs no warning in this case, so compare the latency with `device=cpu` to confirm that the device is in use. The same fallback hits `w8a32` models on the Intel GPU: on a Core Ultra X7 358H with `ai-edge-litert` 2.4.1 and `ai-edge-litert-sdk-intel` 2.5.0, a `w8a32` YOLO26n failed to compile for the GPU and took 34.7 to 34.9 ms per image with `device=xpu` in three runs, against 16.1 to 18.1 ms with `device=cpu`, while the FP32 model ran on the GPU in 3.0 ms. Export in FP32 for the Intel GPU; the NPU ran both models in 3.2 to 3.3 ms.

!!! example "Predict"

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n.tflite")
        results = model("https://ultralytics.com/images/bus.jpg", device="npu")  # or "xpu"
        ```

    === "CLI"

        ```bash
        yolo predict model=yolo26n.tflite source='https://ultralytics.com/images/bus.jpg' device=npu
        ```

### Android NPU Setup

The [Ultralytics YOLO Flutter plugin](https://github.com/ultralytics/yolo-flutter-app) runs a static INT8 (`quantize=8`) model exported with Ultralytics 8.4.251 or newer on the phone's NPU only when `useGpu` is `true` (the default), the app packages LiteRT's runtime for that NPU vendor, the phone runs Android 12 or later, a MediaTek phone has the Dimensity 9500, and the whole model compiles for the NPU. Otherwise, with `useGpu` true, the plugin runs the model on the GPU, or on the XNNPACK CPU backend when the GPU cannot compile it; with `useGpu: false` it runs on the CPU. Since `ultralytics_yolo` `0.9.8`, a Pixel 10 skips its GPU, which is slower than its CPU, for models with `int8` in the file name. The [MediaTek guide](mediatek.md) explains the Dimensity 9500 limit, in place since `ultralytics_yolo` `0.9.6`, and a compiler failure on Android 17. To choose a processor for each task, see [NPU vs GPU vs CPU on Android phones](https://www.ultralytics.com/blog/npu-vs-gpu-vs-cpu-android-yolo26). The plugin adds no NPU runtime itself, so add the runtime of each vendor you target to `android/app/build.gradle`, and set `useLegacyPackaging = true` so that Android extracts the native libraries LiteRT loads:

```groovy
android {
    packaging {
        jniLibs {
            useLegacyPackaging = true
        }
    }
}

dependencies {
    implementation("com.google.ai.edge.litert:litert-npu-runtime-qualcomm:2.5.0") // Snapdragon Hexagon NPU
    implementation("com.qualcomm.qti:qnn-runtime:2.53.0") // Qualcomm libraries for the Snapdragon runtime
    implementation("com.google.ai.edge.litert:litert-npu-runtime-mediatek:2.5.0") // MediaTek Dimensity 9500 NPU
}
```

The Qualcomm runtime adds about 72 MB compressed to the app, against about 0.6 MB for MediaTek. The plugin's example app (`ultralytics_yolo` `0.9.8`) keeps the MediaTek runtime in its base module and delivers the Qualcomm runtime in install-time Play Feature Delivery modules, one shared and one per Hexagon version (v68 to v81), targeted to supported Snapdragon phones on Android 12 or later. This cut the example app's Play Store download on non-Snapdragon phones from 111 MB to 33.7 MB, while supported Snapdragon phones download about 80 MB with the runtime. Your own app can use the same pattern, described with the size-trimming packaging options in the plugin's [`useGpu` guide](https://github.com/ultralytics/yolo-flutter-app/blob/main/doc/use_gpu_feature.md#android). Direct APK and `flutter run` builds of the example app include the Snapdragon runtime only when built with `ENABLE_QNN=1`.

### Deployment Guides

- **[Ultralytics YOLO Flutter plugin](https://github.com/ultralytics/yolo-flutter-app)**: runs LiteRT `.tflite` exports on Android with real-time camera inference, single-image prediction, and NPU → GPU → CPU fallback; the NPU needs the [vendor runtime in the app](#android-npu-setup).
- **[@ultralytics/yolo npm package](https://www.npmjs.com/package/@ultralytics/yolo)**: runs LiteRT `.tflite` exports in the browser through [LiteRT.js](https://developers.google.com/edge/litert/web) with WebGPU acceleration and a CPU (WASM) fallback. Install it with `npm i @ultralytics/yolo @litertjs/core`.
- **[MediaTek Dimensity](mediatek.md)**: Android deployment on MediaTek phones, including the NPU of the Dimensity 9500.
- **[Qualcomm QNN](qnn.md)** and **[Core ML](coreml.md)**: Hexagon context binaries for Snapdragon NPUs, and the format for Apple devices.
- **[NXP i.MX95](nxp.md)** and **[Coral Edge TPU](edge-tpu.md)**: formats for these accelerators.
- **[Raspberry Pi](../guides/raspberry-pi.md)**: set up Ultralytics on Raspberry Pi boards.
- **LiteRT documentation**: integrate the runtime in [Android](https://developers.google.com/edge/litert/android) and [iOS](https://developers.google.com/edge/litert/ios/quickstart) applications, or [in the browser](https://developers.google.com/edge/litert/web).

## Limitations and Troubleshooting

- **Export host**: on Windows and on Linux ARM64, such as a Raspberry Pi, the export fails with `LiteRT export only supported on Linux x86 and macOS`. Export on a supported host and copy the `.tflite` file to the device.
- **First export after a plain install**: when the first export installs a `litert-torch` that does not accept the installed PyTorch version (2.4.0 to below 2.15.0 for 0.11.1), pip replaces PyTorch, Ultralytics logs `Restart runtime or rerun command for updates to take effect`, and that export can fail, for example with `RuntimeError: duplicate registrations for aten.miopen_batch_norm.default`. Run the export again. pip keeps PyTorch 2.4.0 to 2.8, which `litert-torch` 0.11.1 accepts, but the export fails there, on PyTorch 2.8.0 with `AttributeError: 'ExportGraphSignature' object has no attribute 'parameters_to_mutate'`: upgrade to PyTorch 2.9.0 or newer.
- **FP16**: `quantize=16` fails with `quantize=16 (FP16) is not supported; format='litert' supports quantize=8 (INT8), 'w8a16' (INT8 weights + 16-bit activations), 'w8a32' (dynamic INT8), 32 or None (FP32).` Export FP32 and let the GPU delegate run it in half precision.
- **Checkpoints trained with `quantize=8`**: a checkpoint fine-tuned with [quantization-aware training](../modes/export.md#quantization-aware-training) fails with `format='litert' cannot export a QAT model: its Q/DQ ranges are only read by the 'onnx' and 'engine' backends`. Export the checkpoint you started the fine-tuning from with `quantize=8` instead, or export the fine-tuned checkpoint to [ONNX](onnx.md) or [TensorRT](tensorrt.md).
- **NMS-free head with `quantize=8` or `'w8a16'`**: with `nms=False`, the export logs `LiteRT INT8 export does not support end2end models, disabling end2end branch.` and writes raw predictions that need NMS. Use FP32 or `'w8a32'` to keep the NMS-free head.
- **Embedded NMS**: `nms=True` logs `format=litert does not support embedded NMS; using nms=None.` and writes the raw output.
- **NMS-free head on other models**: `nms=False` needs a model with an NMS-free head, such as YOLO26 or YOLOv10. For other models, for example YOLO11, the export warns `This model has no one-to-one head; using one-to-many outputs.` and writes the raw `(1, 84, 8400)` output.
- **Fixed input shape**: `dynamic=True` fails with `argument 'dynamic' is not supported for format='litert'`. Export again to change the image size or the batch size.
- **Calibration without `data`**: a `quantize=8` or `'w8a16'` export defaults to the task's calibration dataset (such as `coco128.yaml` for detection) when `data` is omitted. Pass `data` with images that represent your deployment domain for best accuracy.
- **Calibration size**: the export logs `>300 images recommended for INT8 calibration, found 4 images.` when the calibration split has fewer than 300 images. `coco8.yaml` has only 4 validation images, which is enough to test the export but not to calibrate a model for deployment.
- **`'w8a16'` on x86 CPUs**: on an AMD EPYC 9655 with 8 threads, LiteRT 2.3.0 ran YOLO26n detection at 640 pixels in 984 ms per image with `'w8a16'` and 8.8 ms with FP32 (median inference time, batch 1). Measure `'w8a16'` on the device and delegate you deploy to.
- **File name**: every export of one checkpoint with the same `quantize` value writes the same file, such as `yolo26n.tflite` for FP32, whatever its `imgsz`, `batch`, or `nms`, so the later export replaces the earlier one.

For other errors, see the [Common Issues guide](../guides/yolo-common-issues.md).

## Measured Performance

The tables below give the latency of one image for the YOLO26n model of each task on four Android phones and on an Intel Core Ultra processor. Each cell shows the total time in milliseconds with the preprocess / inference / postprocess split beneath it, and the fastest column for each model is in bold. The [YOLO26 model page](../models/yolo26.md) lists the accuracy of the PyTorch checkpoints.

### Xiaomi 17

**Hardware:** [Xiaomi 17](https://www.mi.com/global/product/xiaomi-17/) with 12 GB LPDDR5X memory and Android 17 /
API 37. Its 3 nm [Snapdragon 8 Elite Gen 5](https://www.qualcomm.com/smartphones/products/8-series/snapdragon-8-elite-gen-5)
(SM8850) has an 8-core Qualcomm Oryon CPU (2 Prime cores up to 4.6 GHz and 6 Performance cores up to 3.62 GHz),
Adreno GPU, and Hexagon NPU.

| Model         | Task     | size<br><sup>(pixels)</sup> | CPU<br><sup>int8 LiteRT<br>(ms)</sup> | NPU<br><sup>int8 LiteRT<br>(ms)</sup>   | GPU<br><sup>w8a32 LiteRT<br>(ms)</sup> |
| ------------- | -------- | --------------------------- | ------------------------------------- | --------------------------------------- | -------------------------------------- |
| YOLO26n       | Detect   | 640                         | 15.2<br><sup>1.2 / 13.5 / 0.5</sup>   | **3.8**<br><sup>1.2 / 2.0 / 0.5</sup>   | 10.6<br><sup>1.8 / 6.2 / 2.6</sup>     |
| YOLO26n-seg   | Segment  | 640                         | 29.0<br><sup>1.8 / 23.3 / 3.9</sup>   | **9.3**<br><sup>1.8 / 3.8 / 3.7</sup>   | 18.0<br><sup>1.9 / 9.5 / 6.6</sup>     |
| YOLO26n-sem   | Semantic | 640                         | 33.2<br><sup>1.8 / 23.2 / 8.2</sup>   | **20.7**<br><sup>1.8 / 10.8 / 8.1</sup> | 30.6<br><sup>1.9 / 20.5 / 8.3</sup>    |
| YOLO26n-depth | Depth    | 640                         | 31.7<br><sup>2.2 / 27.0 / 2.5</sup>   | **8.2**<br><sup>2.0 / 3.8 / 2.4</sup>   | 21.9<br><sup>2.1 / 10.1 / 9.8</sup>    |
| YOLO26n-cls   | Classify | 224                         | 1.8<br><sup>0.3 / 1.5 / 0.0</sup>     | **0.9**<br><sup>0.3 / 0.6 / 0.0</sup>   | 2.0<br><sup>0.4 / 1.4 / 0.2</sup>      |
| YOLO26n-pose  | Pose     | 640                         | 16.1<br><sup>1.2 / 14.6 / 0.2</sup>   | **4.0**<br><sup>1.4 / 2.4 / 0.3</sup>   | 10.0<br><sup>1.8 / 6.7 / 1.4</sup>     |
| YOLO26n-obb   | OBB      | 640                         | 16.1<br><sup>1.4 / 14.5 / 0.2</sup>   | **3.1**<br><sup>1.2 / 1.8 / 0.1</sup>   | 10.1<br><sup>2.6 / 5.9 / 1.6</sup>     |

- **Speed** values are **single-image burst latencies** — the mean of 15 runs after 3 warmup runs on `bus.jpg`. The `int8 LiteRT` columns use release (R8) [Ultralytics Flutter plugin](https://github.com/ultralytics/yolo-flutter-app) `0.9.3` with the official static INT8 `v0.7.0` assets, LiteRT 2.5.0 with `litert-npu-runtime-qualcomm:2.5.0` and `qnn-runtime:2.53.0`, and 6-thread XNNPACK CPU. Every NPU row passed `isNonCpuFullyAccelerated()` (7/7 full Hexagon HTP execution). The `w8a32` GPU reference column was measured with `ultralytics_yolo` `0.7.1` on the same device.
- The LiteRT export traces the PyTorch model directly, producing an **NCHW** `.tflite` with a float input. Consumers should read tensor shapes and signature names instead of assuming the legacy onnx2tf NHWC layout or `Identity` output names; pack RGB data directly as planar CHW or transpose it before inference. Semantic exports return NCHW logits and require a host-side class argmax. The official Android assets are hosted on the [yolo-flutter-app `v0.7.0` release](https://github.com/ultralytics/yolo-flutter-app/releases/tag/v0.7.0), with the detailed benchmark record in [the Flutter performance doc](https://github.com/ultralytics/yolo-flutter-app/blob/main/doc/performance.md).
- The matching Snapdragon **Hexagon NPU** numbers for the opt-in ONNX Runtime QNN assets are in the [Qualcomm QNN integration](qnn.md).
- Compare the Apple CPU/accelerator results in the [CoreML integration](coreml.md#measured-performance).

The following device sweeps use the same official `v0.7.0` static INT8 assets and release `ultralytics_yolo` `0.9.3`.

### Google Pixel 10

**Hardware:** [Google Pixel 10](https://store.google.com/product/pixel_10_specs) with 12 GB memory and Android 17 /
API 37. Its 3 nm [Google Tensor G5](https://blog.google/products-and-platforms/devices/pixel/tensor-g5-pixel-10/) has
an 8-core CPU (1 Prime core up to 3.78 GHz, 5 Performance cores up to 3.05 GHz, and 2 Efficiency cores up to
2.25 GHz), PowerVR D-Series GPU, and Google TPU. Core clocks and the GPU driver name were read from the benchmark
device because Google does not publish them in the linked specifications.

| Model         | Task     | size<br><sup>(pixels)</sup> | CPU<br><sup>int8 LiteRT<br>(ms)</sup>   | GPU<br><sup>int8 LiteRT<br>(ms)</sup> |
| ------------- | -------- | --------------------------- | --------------------------------------- | ------------------------------------- |
| YOLO26n       | Detect   | 640                         | **29.4**<br><sup>1.5 / 27.3 / 0.7</sup> | 53.2<br><sup>3.6 / 45.2 / 4.5</sup>   |
| YOLO26n-seg   | Segment  | 640                         | **42.6**<br><sup>1.5 / 38.2 / 2.8</sup> | 51.6<br><sup>1.6 / 43.0 / 7.0</sup>   |
| YOLO26n-sem   | Semantic | 640                         | **47.7**<br><sup>1.5 / 38.4 / 7.9</sup> | 73.4<br><sup>1.6 / 60.1 / 11.7</sup>  |
| YOLO26n-depth | Depth    | 640                         | **50.1**<br><sup>1.6 / 46.1 / 2.3</sup> | 52.4<br><sup>2.2 / 43.9 / 6.3</sup>   |
| YOLO26n-cls   | Classify | 224                         | **3.3**<br><sup>0.3 / 3.0 / 0.0</sup>   | 19.0<br><sup>1.0 / 17.7 / 0.2</sup>   |
| YOLO26n-pose  | Pose     | 640                         | **31.3**<br><sup>1.5 / 29.5 / 0.3</sup> | 53.1<br><sup>3.6 / 46.6 / 2.9</sup>   |
| YOLO26n-obb   | OBB      | 640                         | **28.0**<br><sup>1.5 / 26.4 / 0.2</sup> | 49.4<br><sup>3.8 / 44.5 / 1.1</sup>   |

**Benchmark:** Mean of 15 `predict()` calls after 3 warmups on `bus.jpg`, using release (R8) `ultralytics_yolo` `0.9.3`
and the official static INT8 `v0.7.0` assets. Native logs confirmed every CPU row used 6-thread LiteRT XNNPACK and every
GPU row delegated the complete graph to LiteRT OpenCL (`LITERT_CL`). On Tensor G5's PowerVR GPU, 6-thread XNNPACK INT8
is faster than OpenCL across all seven tasks, so `ultralytics_yolo` `0.9.8` and later run INT8 models on the CPU there
by default (set `useGpu: false` in earlier versions).
The Tensor NPU has no LiteRT row: Google's EdgeTPU service rejects apps that are not on its allowlist.

### Samsung Galaxy S26

**Hardware:** [Samsung Galaxy S26](https://www.samsung.com/uk/smartphones/galaxy-s26/) (SM-S942B) with 12 GB memory
and Android 17 / API 37. Its 2 nm [Exynos 2600](https://semiconductor.samsung.com/processor/mobile-processor/exynos-2600/)
has a 10-core Armv9.3 CPU (1 C1-Ultra core up to 3.8 GHz, 3 performance C1-Pro cores up to 3.26 GHz, and 6 efficiency
C1-Pro cores up to 2.76 GHz), Xclipse 960 GPU, and Samsung NPU.

| Model         | Task     | size<br><sup>(pixels)</sup> | CPU<br><sup>int8 LiteRT<br>(ms)</sup> | GPU<br><sup>int8 LiteRT<br>(ms)</sup>   |
| ------------- | -------- | --------------------------- | ------------------------------------- | --------------------------------------- |
| YOLO26n       | Detect   | 640                         | 21.9<br><sup>1.4 / 19.9 / 0.5</sup>   | **14.7**<br><sup>1.4 / 12.5 / 0.8</sup> |
| YOLO26n-seg   | Segment  | 640                         | 33.0<br><sup>1.3 / 29.3 / 2.4</sup>   | **30.0**<br><sup>1.3 / 24.9 / 3.9</sup> |
| YOLO26n-sem   | Semantic | 640                         | 36.4<br><sup>1.3 / 27.2 / 7.9</sup>   | **32.9**<br><sup>1.3 / 23.5 / 8.0</sup> |
| YOLO26n-depth | Depth    | 640                         | 43.0<br><sup>1.4 / 39.4 / 2.1</sup>   | **24.8**<br><sup>1.4 / 18.9 / 4.4</sup> |
| YOLO26n-cls   | Classify | 224                         | **2.2**<br><sup>0.2 / 2.0 / 0.0</sup> | 3.5<br><sup>0.3 / 3.2 / 0.0</sup>       |
| YOLO26n-pose  | Pose     | 640                         | 25.9<br><sup>1.3 / 24.4 / 0.3</sup>   | **16.8**<br><sup>1.6 / 14.4 / 0.8</sup> |
| YOLO26n-obb   | OBB      | 640                         | 23.1<br><sup>1.3 / 21.7 / 0.2</sup>   | **14.7**<br><sup>1.3 / 13.0 / 0.3</sup> |

**Benchmark:** Mean of 15 `predict()` calls after 3 warmups on `bus.jpg`, using release (R8) `ultralytics_yolo` `0.9.3`
and the official static INT8 `v0.7.0` assets. Native logs confirmed every CPU row used 6-thread LiteRT XNNPACK and every
GPU row delegated the complete graph to LiteRT OpenCL (`LITERT_CL`).
Samsung Exynos has no on-device LiteRT compiler (only a Linux x86_64 AOT plugin), Google does not yet publish a
Samsung LiteRT Maven runtime for 2.5.0, and the Exynos AI LiteCore AOT SDK download is currently gated upstream, so
Galaxy Exynos runs on the Xclipse GPU.

### Xiaomi 17T Pro

**Hardware:** [Xiaomi 17T Pro](https://www.mi.com/global/product/xiaomi-17t-pro/specs/) (2602EPTC0G) with 12 GB
LPDDR5X memory and Android 16 / API 36. Its 3 nm
[MediaTek Dimensity 9500](https://www.mediatek.com/products/smartphones/mediatek-dimensity-9500) (MT6993) has an
8-core Armv9.3 CPU (1 C1-Ultra core up to 4.21 GHz, 3 C1-Premium cores up to 3.5 GHz, and 4 C1-Pro cores up to
2.7 GHz), Mali-G1 Ultra MC12 GPU, and MediaTek NPU 990.

| Model         | Task     | size<br><sup>(pixels)</sup> | CPU<br><sup>int8 LiteRT<br>(ms)</sup>   | NPU<br><sup>int8 LiteRT<br>(ms)</sup>   |
| ------------- | -------- | --------------------------- | --------------------------------------- | --------------------------------------- |
| YOLO26n       | Detect   | 640                         | 23.4<br><sup>1.3 / 21.5 / 0.5</sup>     | **8.9**<br><sup>1.4 / 7.0 / 0.5</sup>   |
| YOLO26n-seg   | Segment  | 640                         | 64.4<br><sup>2.7 / 56.8 / 4.9</sup>     | **28.6**<br><sup>2.6 / 21.3 / 4.7</sup> |
| YOLO26n-sem   | Semantic | 640                         | **37.9**<br><sup>1.4 / 27.6 / 8.9</sup> | 88.4<br><sup>2.6 / 68.9 / 17.0</sup>    |
| YOLO26n-depth | Depth    | 640                         | 73.2<br><sup>2.8 / 66.1 / 4.3</sup>     | **19.2**<br><sup>2.9 / 12.0 / 4.3</sup> |
| YOLO26n-cls   | Classify | 224                         | 4.0<br><sup>0.4 / 3.5 / 0.0</sup>       | **2.4**<br><sup>0.4 / 2.0 / 0.1</sup>   |
| YOLO26n-pose  | Pose     | 640                         | 50.1<br><sup>2.5 / 47.0 / 0.5</sup>     | **13.2**<br><sup>2.5 / 10.1 / 0.6</sup> |
| YOLO26n-obb   | OBB      | 640                         | 43.6<br><sup>2.6 / 40.7 / 0.4</sup>     | **9.0**<br><sup>2.5 / 6.1 / 0.4</sup>   |

**Benchmark:** Mean of 15 `predict()` calls after 3 warmups on `bus.jpg`, using release (R8) `ultralytics_yolo` `0.9.3`
and the official static INT8 `v0.7.0` assets with `litert-npu-runtime-mediatek:2.5.0`. Every NPU row passed
`isNonCpuFullyAccelerated()` (7/7 full MediaTek NPU execution, including depth, classify, and OBB). After this phone's update to Android 17,
LiteRT 2.5.0's MediaTek compiler rejects YOLO26n, so it runs on the GPU.

For the Android deployment workflow, see the [MediaTek Dimensity guide](mediatek.md).

### Intel Core Ultra X7 358H

**Hardware:** Intel Core Ultra X7 358H (Panther Lake) and Intel AI Boost NPU 5010, Fedora Linux, NPU driver 1.38.0, `ai-edge-litert` 2.3.0.

| Model         | Task     | size<br><sup>(pixels)</sup> | CPU<br><sup>w8a32 LiteRT<br>(ms)</sup> | CPU<br><sup>w8a32 Intel<br>(ms)</sup> | NPU<br><sup>w8a32 Intel<br>(ms)</sup>   |
| ------------- | -------- | --------------------------- | -------------------------------------- | ------------------------------------- | --------------------------------------- |
| YOLO26n       | Detect   | 640                         | 17.5<br><sup>0.8 / 16.1 / 0.6</sup>    | 22.6<br><sup>1.2 / 20.6 / 0.8</sup>   | **4.8**<br><sup>1.0 / 3.3 / 0.4</sup>   |
| YOLO26n-seg   | Segment  | 640                         | 24.2<br><sup>0.9 / 22.1 / 1.3</sup>    | 32.6<br><sup>1.0 / 30.1 / 1.5</sup>   | **6.2**<br><sup>0.8 / 4.2 / 1.2</sup>   |
| YOLO26n-sem   | Semantic | 640                         | 25.2<br><sup>1.0 / 14.2 / 10.0</sup>   | 33.1<br><sup>1.1 / 21.9 / 10.2</sup>  | **16.5**<br><sup>1.0 / 5.5 / 10.0</sup> |
| YOLO26n-depth | Depth    | 640                         | 31.7<br><sup>0.9 / 30.2 / 0.5</sup>    | 76.6<br><sup>0.9 / 75.2 / 0.5</sup>   | **9.1**<br><sup>1.0 / 7.5 / 0.5</sup>   |
| YOLO26n-cls   | Classify | 224                         | 4.6<br><sup>2.8 / 1.7 / 0.0</sup>      | 7.3<br><sup>3.3 / 3.9 / 0.0</sup>     | **4.1**<br><sup>3.2 / 0.9 / 0.0</sup>   |
| YOLO26n-pose  | Pose     | 640                         | 20.3<br><sup>0.8 / 19.0 / 0.5</sup>    | 28.6<br><sup>1.1 / 26.8 / 0.8</sup>   | **6.3**<br><sup>0.8 / 4.9 / 0.5</sup>   |
| YOLO26n-obb   | OBB      | 640                         | 17.2<br><sup>0.8 / 16.1 / 0.3</sup>    | 22.1<br><sup>1.2 / 20.5 / 0.4</sup>   | **4.6**<br><sup>0.9 / 3.4 / 0.3</sup>   |

**Benchmark:** Mean of 15 `predict()` calls after 3 warmups on `bus.jpg`, using `ultralytics` 8.4.174 and `ai-edge-litert` 2.3.0 with `w8a32` exports. Each cell shows total time with the preprocess / inference / postprocess split beneath it. These timings are not comparable with the [OpenVINO Intel Core Ultra X7 358H benchmarks](intel.md#intel-core-ultra-x7-358h), which report the inference stage of COCO128 validation.

## About LiteRT

LiteRT, short for Lite Runtime, continues TensorFlow Lite under a new name and runs the same `.tflite` model format. It executes models on the CPU with XNNPACK and on GPUs and NPUs through hardware delegates, and LiteRT.js brings the same file to [web browsers](https://www.ultralytics.com/blog/export-ultralytics-yolo-with-litert-for-edge-and-browser-deployment). For the full reference, see the [LiteRT documentation](https://developers.google.com/edge/litert/overview).

<p align="center">
  <img width="75%" src="https://cdn.ul.run/i/77f69836dfc1d1e96a7e9c9968fa98fd.avif" alt="LiteRT edge deployment framework">
</p>

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/FmgrfmZlhpY"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> How to Export Ultralytics YOLO26 to Google LiteRT | Deploy Vision AI on Android & iOS | Mobile AI 📱🚀
</p>

## FAQ

### What is the difference between LiteRT, TFLite, and TF.js?

LiteRT is the new name of TensorFlow Lite, with the same `.tflite` model format. In Ultralytics, `format="litert"` replaces two earlier export formats: `tflite` for mobile, embedded, and edge devices, and `tfjs` for browsers and Node.js. LiteRT.js runs the same `.tflite` file in the browser, but [not in Node.js](tfjs.md#does-litertjs-run-ultralytics-yolo26-models-in-nodejs). Both earlier values still export a LiteRT file with a deprecation warning. The [TFLite](tflite.md) and [TF.js](tfjs.md) pages describe the earlier formats.

### Which quantization should I use for a LiteRT model?

For Android mobile deployment, start with `quantize=8` (static INT8). It keeps the file less than a third of the FP32 size (~3 MB for YOLO26n), is the precision of the official `ultralytics_yolo` `0.9.3+` Android assets, and compiles cleanly across Snapdragon and MediaTek Dimensity 9500 NPUs as well as LiteRT GPU and XNNPACK CPU backends (also required by [NXP i.MX95](nxp.md)). Use `quantize="w8a32"` when you need no calibration data or want the NMS-free head of YOLO26 with `nms=False` on CPU/GPU. `'w8a16'` keeps more activation precision than `8` for specialized targets, though it does not compile on LiteRT GPU delegates. Pass representative [calibration data](#quantization) for `quantize=8` and `'w8a16'`, and measure latency and accuracy on your target device before shipping.

### Can I export a LiteRT model on a Raspberry Pi or on Windows?

No. The export runs only on Linux x86-64 and on macOS with Apple silicon. Export the model on one of these hosts, or with [Ultralytics Platform](../platform/train/models.md#export-model), and copy the `.tflite` file to the device. See the [Raspberry Pi guide](../guides/raspberry-pi.md) for running models on the board, where a [Coral Edge TPU](edge-tpu.md) can accelerate inference.

### Can I run a YOLO26 LiteRT model in a web browser?

Yes. [LiteRT.js](https://developers.google.com/edge/litert/web) runs the exported `.tflite` file in a browser with WebGPU or WASM, so there is no separate browser export. The [@ultralytics/yolo npm package](https://www.npmjs.com/package/@ultralytics/yolo) wraps it with webcam and single-image inference for the detect, segment, semantic, depth, classify, pose, and OBB tasks.

### How do I run a YOLO26 LiteRT model in an Android app?

Use the [Ultralytics YOLO Flutter plugin](https://github.com/ultralytics/yolo-flutter-app), which loads LiteRT `.tflite` exports on Android and covers all seven YOLO26 tasks. Export at `imgsz=640`, or `imgsz=224` for classification, to match the official models. To run the model on a Snapdragon or MediaTek Dimensity 9500 NPU, export with `quantize=8` and add the vendor's LiteRT NPU runtime to the app, as described in [Android NPU Setup](#android-npu-setup). For a native app, follow the [LiteRT Android guide](https://developers.google.com/edge/litert/android) and feed the model as described in [Output Format](#output-format). On iPhone, [Core ML](coreml.md) is the native format.

### What license do I need to ship Ultralytics YOLO in an Android app?

If you bundle the [YOLO26 `.tflite` export](#how-do-i-run-a-yolo26-litert-model-in-an-android-app) in an Android app, or run it in a web app, and keep the app's source closed, you need an Ultralytics Enterprise License, even if the app itself is free. This applies unless you hold rights to use Ultralytics YOLO under a separate agreement with Ultralytics or one of its authorized licensees. The AGPL-3.0 route means open-sourcing your entire project under AGPL-3.0. The [license checker for Android apps](https://www.ultralytics.com/license#license-qualification-survey) recommends a license for your use case in a few questions.
