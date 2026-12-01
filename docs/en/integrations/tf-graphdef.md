---
title: Export YOLO26 to TF GraphDef
comments: true
description: Export Ultralytics YOLO26 models to a TensorFlow GraphDef frozen graph with format=pb. Covers yolo26n.pb and its metadata, the NHWC input x:0, outputs for nms, plain TensorFlow inference, conversion limits, and benchmarks.
keywords: YOLO26, TF GraphDef, TensorFlow frozen graph, format=pb, yolo26n.pb, wrap_frozen_graph, import_graph_def, NHWC, onnx2tf, Ultralytics, model deployment
---

# TF GraphDef Export

[TensorFlow](https://www.ultralytics.com/glossary/tensorflow) GraphDef is the protocol buffer that describes a TensorFlow graph ([`tf.Graph`](https://www.tensorflow.org/api_docs/python/tf/Graph)); a frozen GraphDef also stores the [weights](https://www.ultralytics.com/glossary/model-weights) in the graph as constants, so one `.pb` file holds the whole model. Exporting an [Ultralytics YOLO26](../models/yolo26.md) model with `format="pb"` converts it through ONNX with [`onnx2tf`](https://github.com/PINTO0309/onnx2tf) into a [TF SavedModel](tf-savedmodel.md) and freezes the same converted model into a single `yolo26n.pb` file with FP32 weights and a channels-last (NHWC) input, which `YOLO()` and TensorFlow in Python load.

## At a Glance

| Property          | Details                                                                                                                                                                                                                                     |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `format` argument | `pb`                                                                                                                                                                                                                                        |
| Output            | `yolo26n.pb`, one file with the graph and the FP32 weights; the export also writes `yolo26n_saved_model/` next to it, where `YOLO()` reads the [metadata](#output-format)                                                                   |
| Runs on           | CPUs, in TensorFlow. Ultralytics runs it with TensorFlow in Python on the CPU. With TensorFlow 2.19.0, running the graph on the NVIDIA RTX PRO 6000 Blackwell GPU of the export host failed, see [Deploy](#deploy); other GPUs were not run |
| Runtime           | TensorFlow: the `tensorflow` Python package, which reads the frozen graph with `tf.compat.v1`                                                                                                                                               |
| Precision         | FP32 only. YOLO26n is 9.9 MB                                                                                                                                                                                                                |
| Export host       | Linux and macOS, Python 3.10 to 3.13, below 3.13 on macOS (run with 3.12); see [Quickstart](#quickstart). The export needs no GPU                                                                                                           |

!!! tip "Export in the cloud"

    [Ultralytics Platform](../platform/train/models.md#export-model) can export a trained model to TF GraphDef, so you do not need a local export environment.

## Quickstart

Install the Ultralytics package in a virtual environment, here on Linux, to export Ultralytics YOLO26 models to TF GraphDef:

```bash
python3 -m venv tf-env && source tf-env/bin/activate
pip install ultralytics
```

The first Ultralytics TF GraphDef export installs TensorFlow, [`onnx2tf`](https://pypi.org/project/onnx2tf/), `tf_keras`, and the ONNX packages that the conversion uses. On Python 3.10 to 3.12, it installs TensorFlow 2.19.0, which requires NumPy below 2.2.0, so the export replaces a newer NumPy with a version below 2.2.0. The export installs `protobuf` last, 6.31.1 or newer and below 7.0.0, and pip then reports a conflict with TensorFlow 2.19.0, see [Limitations and Troubleshooting](#limitations-and-troubleshooting). The export logs `Restart runtime or rerun command for updates to take effect` and still completes in the same run.

To install all of this on Linux before the first Ultralytics export, for example in a container image that runs with `YOLO_AUTOINSTALL=false`, run these commands. They install the packages that the export checks for, `onnx2tf` without its dependencies as the export does, and `protobuf` last. On Python 3.13, use `tensorflow>2.19.0` and `tf_keras>2.19.0` instead of the first two packages. On macOS, the export checks for `ai-edge-litert` below 1.4.0, so use `"ai-edge-litert<1.4.0"` there; the commands were not run on macOS:

```bash
pip install "tensorflow<=2.19.0" "tf_keras<=2.19.0" sng4onnx onnx_graphsurgeon ai-edge-litert "onnx<2.0.0" "onnxslim>=0.1.82" onnxruntime
pip install --no-deps "onnx2tf>=1.26.3,<1.29.0" "protobuf>=6.31.1,<7.0.0"
```

With these, an export with `YOLO_AUTOINSTALL=false` installed nothing on Python 3.12 and 3.13, and the exported model predicted in the same environment. The export has these version requirements:

| Requirement      | Version                                                                                                                                                                                                                                                                                                                                                                                                                         |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Python           | 3.10 to 3.13. On Python 3.9 the export failed with `No module named 'onnx2tf'`, because `onnx2tf` 1.26.3 and newer require Python 3.10 or newer. In the runs for this page on Python 3.14, the first export installed the pre-release TensorFlow 2.22.0rc1, for which pip found no matching `tf_keras` (`ResolutionImpossible`), and failed with `No module named 'tf_keras'`. Exports ran with every version from 3.10 to 3.13 |
| PyTorch          | No requirement of its own beyond the Ultralytics package. Exports for this page ran with PyTorch 2.15.0, and 2.14.1 on Python 3.10                                                                                                                                                                                                                                                                                              |
| `tensorflow`     | 2.0.0 to 2.19.0 on Python 3.12 and older, newer than 2.19.0 on Python 3.13 and newer, the ranges the export installs. Exports for this page used 2.19.0, and 2.21.0 on Python 3.13                                                                                                                                                                                                                                              |
| `onnx2tf`        | 1.26.3 or newer and below 1.29.0, installed without its dependencies. All exports for this page used 1.28.8                                                                                                                                                                                                                                                                                                                     |
| `protobuf`       | 6.31.1 or newer and below 7.0.0, checked last. All exports for this page used 6.33.6                                                                                                                                                                                                                                                                                                                                            |
| Operating system | Linux and macOS; on macOS with Python 3.13 or newer the export stops, see [Limitations and Troubleshooting](#limitations-and-troubleshooting). Exports for this page ran on Ubuntu 24.04 x86-64 and on macOS 27 with an Apple M4; Windows and ARM64 Linux were not run                                                                                                                                                          |

For other installation methods, see the [installation guide](../quickstart.md). Then export an Ultralytics YOLO26 model and load the exported `.pb` file to [run inference](../modes/predict.md) or [validate](../modes/val.md) its accuracy:

!!! example "Export"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a YOLO26 model
        model = YOLO("yolo26n.pt")

        # Export the model to TF GraphDef format
        model.export(format="pb")  # creates 'yolo26n.pb'
        ```

    === "CLI"

        ```bash
        # Export a YOLO26n PyTorch model to TF GraphDef format
        yolo export model=yolo26n.pt format=pb # creates 'yolo26n.pb'
        ```

On a shared AMD EPYC 9655 server, the export of YOLO26n with default arguments, or arguments with the same result, took 12.9 to 19.1 s in 13 runs with the packages installed, and 29.7 to 47.4 s for the first export in a new environment, which also installs them. Most of it is the SavedModel conversion; freezing the graph into `yolo26n.pb` took 0.5 to 1.2 s. The exported Ultralytics YOLO26 model runs on the export host, so you can test it there:

!!! example "Predict"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load the exported TF GraphDef model
        model = YOLO("yolo26n.pb")

        # Run inference
        results = model("https://ultralytics.com/images/bus.jpg")
        ```

    === "CLI"

        ```bash
        # Run inference with the exported TF GraphDef model
        yolo predict model=yolo26n.pb source='https://ultralytics.com/images/bus.jpg'
        ```

!!! example "Validate"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load the exported TF GraphDef model
        model = YOLO("yolo26n.pb")

        # Validate accuracy on the COCO8 dataset
        metrics = model.val(data="coco8.yaml")
        ```

    === "CLI"

        ```bash
        # Validate the exported TF GraphDef model
        yolo val model=yolo26n.pb data=coco8.yaml
        ```

## Supported Tasks

Ultralytics TF GraphDef export supports all seven Ultralytics tasks: [detection](../tasks/detect.md), [segmentation](../tasks/segment.md), [semantic segmentation](../tasks/semantic.md), [depth estimation](../tasks/depth.md), [classification](../tasks/classify.md), [pose estimation](../tasks/pose.md), and [OBB](../tasks/obb.md). Semantic segmentation and depth estimation are available only with [YOLO26](../models/yolo26.md), the only family that ships those heads. For this page, the YOLO26n checkpoint of every task was exported with every value of `nms`, run on the export host, and validated on the small dataset of its task (`coco8.yaml`, `coco8-seg.yaml`, `cityscapes8.yaml`, `depth8.yaml`, `imagenet10`, `coco8-pose.yaml`, and `dota8.yaml`). On larger validation sets, the GraphDef reached the accuracy of the PyTorch checkpoint to 0.1 for segmentation (box and mask mAP50-95 42.0 and 35.3 on the last 500 COCO validation images), semantic segmentation (mIoU 71.3 on the 500 Cityscapes validation images), classification (top-1 71.7 on one ImageNet validation image for each of the 1,000 classes), pose estimation (pose mAP50-95 58.7 on the last 500 COCO-Pose validation images), and OBB (mAP50-95 47.2 on the last 500 DOTAv1 validation tiles); detection is in [Benchmarks](#benchmarks). Depth estimation was checked on the 4 images of `depth8.yaml` only, where the GraphDef reached a δ1 of 0.851 against 0.854 for PyTorch and an RMSE of 0.260 against 0.205, see [Output Format](#output-format). [YOLO11](../models/yolo11.md), [YOLOv10](../models/yolov10.md), [YOLOv8](../models/yolov8.md), [YOLOv5](../models/yolov5.md) (`yolov5nu.pt`), and [RT-DETR](../models/rtdetr.md) detection models were exported and run too.

## Export Arguments

| Argument   | Type             | Default         | Description                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| ---------- | ---------------- | --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `format`   | `str`            | `'pb'`          | Target format for the exported model, defining compatibility with various deployment environments.                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `imgsz`    | `int` or `tuple` | checkpoint size | Image size of the model input: an integer for square images or a tuple `(height, width)`. Fixed in the `.pb` file. When not passed, the export uses the size the checkpoint was trained at. The official YOLO26 checkpoints use `640` for detect and segment, `640` for semantic models pretrained on ADE20K and `1024` for those pretrained on Cityscapes, `768` for depth, `224` for classify, `640` for pose, and `1024` for OBB.                                                                                                                    |
| `quantize` | `int` or `str`   | `None`          | Only `32`, `'fp32'`, `'w32a32'`, or unset (FP32). Every other value fails, see [Precision](#precision). Replaces the deprecated `half`/`int8` flags.                                                                                                                                                                                                                                                                                                                                                                                                    |
| `batch`    | `int`            | `1`             | Batch size of the exported model, fixed in the input shape.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `opset`    | `int`            | `None`          | ONNX opset of the intermediate ONNX model. If not set, the export uses opset 18 (19 for RT-DETR, lower with PyTorch older than 2.4), capped at the newest opset that the installed `onnx` supports. For the YOLO26n detection model, opset 8 to 10 failed and 11, 12, 17, 18 (the default), 19, and 20 passed. RT-DETR needs 16 to 19, see [Limitations and Troubleshooting](#limitations-and-troubleshooting).                                                                                                                                         |
| `nms`      | `bool`, optional | `None`          | `None` writes the raw output, which needs NMS for YOLO detection, segmentation, pose, and OBB models; `False` keeps the NMS-free head of models that have one, such as YOLO26, and a model without one, such as YOLO11, logs `This model has no one-to-one head; using one-to-many outputs.` and writes the raw output. `True` is not available for this format: the export logs `format=pb does not support embedded NMS; using nms=None.` and writes the same file as `nms=None` when exported in a new process. See [Output Format](#output-format). |
| `device`   | `str`            | `None`          | Device that runs the PyTorch model while the export traces it. The exports for this page ran on the CPU, and on an Apple M4 also with `device="mps"`, which wrote a file of the same size; `device=0` failed on the GPU of the export host, see [Limitations and Troubleshooting](#limitations-and-troubleshooting).                                                                                                                                                                                                                                    |

For the arguments shared by all formats, see the [Export mode documentation](../modes/export.md).

### Precision

TF GraphDef export writes FP32 weights only. Every value of `quantize` other than FP32 stops the export before the conversion:

| `quantize`    | Result                                                                                             |
| ------------- | -------------------------------------------------------------------------------------------------- |
| unset or `32` | FP32 weights. The YOLO26n file is 9.9 MB                                                           |
| `16`          | Fails with `quantize=16 (FP16) is not supported; format='pb' supports quantize=32 or None (FP32).` |
| `8`           | Fails with `quantize=8 (INT8) is not supported; format='pb' supports quantize=32 or None (FP32).`  |
| `'w8a16'`     | Fails with `quantize='w8a16' is not supported; format='pb' supports quantize=32 or None (FP32).`   |
| `'w8a32'`     | Fails with `quantize='w8a32' is not supported; format='pb' supports quantize=32 or None (FP32).`   |

The spellings `'fp32'` and `'w32a32'` export FP32 like `32`, `'fp16'` and `'w16a16'` fail like `16`, and `'int8'` and `'w8a8'` fail like `8`. For a `.tflite` model with INT8 weights or INT8 activations, export [LiteRT](litert.md#quantization) with `format="litert"`; for a server that runs FP16 or INT8, see [ONNX](onnx.md) or [TensorRT](tensorrt.md).

## Output Format

The export writes `yolo26n.pb` next to the `.pt` file. On the way, it also writes the intermediate `yolo26n.onnx` and the whole [TF SavedModel](tf-savedmodel.md) directory `yolo26n_saved_model/`, and freezes the same converted model into the `.pb` file, so all of these stay next to it. For YOLO26n detection, in MB (10^6 bytes); the export log prints the size of the `.pb` in MiB, as `(9.5 MB)`:

| File or directory      | Size | Contents                                                                                                                                                          |
| ---------------------- | ---- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `yolo26n.pb`           | 9.9  | The frozen graph: graph and FP32 weights as constants. The only file that TensorFlow needs                                                                        |
| `yolo26n_saved_model/` | 24.9 | The TF SavedModel of the same export, with `metadata.yaml`, the Ultralytics metadata that `YOLO()` reads for the `.pb`, and two LiteRT files written by `onnx2tf` |
| `yolo26n.onnx`         | 9.9  | The intermediate ONNX model; not needed to run the `.pb`                                                                                                          |

The size of `yolo26n.pb` for the official YOLO26n checkpoints at their default export size, with the Cityscapes checkpoint `yolo26n-sem.pt` for semantic segmentation, in MB:

| Task     | Default `imgsz` | `nms=None` | `nms=False` |
| -------- | --------------- | ---------- | ----------- |
| Detect   | `640`           | 9.9        | 10.0        |
| Segment  | `640`           | 11.2       | 11.2        |
| Semantic | `1024`          | 6.3        | 6.3         |
| Depth    | `768`           | 20.8       | 20.8        |
| Classify | `224`           | 11.3       | 11.3        |
| Pose     | `640`           | 12.1       | 12.1        |
| OBB      | `1024`          | 10.2       | 10.2        |

The graph has one input, the placeholder `x` (tensor `x:0`), with shape `(batch, height, width, 3)`: RGB, channels last (NHWC), `float32`, scaled to 0-1. This is the layout of the ONNX input `(batch, 3, height, width)` transposed, so code that feeds the [ONNX export](onnx.md) must transpose the image before it calls the graph. Ultralytics resizes each image to that size with gray padding (letterbox; classification models are resized and center-cropped instead), and the box coordinates in the output refer to the padded image. The outputs are the graph nodes that no other node reads: `Identity:0`, `Identity_1:0` for segmentation, and with `nms=False` also a `(1, 300)` top-k node, see below. The shapes below are for the official YOLO26n checkpoints at their default export size, with the Cityscapes checkpoint `yolo26n-sem.pt` for semantic segmentation:

| Task     | Default `imgsz` | `nms=None` (default) and `nms=True`                                 | `nms=False`                                             |
| -------- | --------------- | ------------------------------------------------------------------- | ------------------------------------------------------- |
| Detect   | `640`           | `(1, 84, 8400)`                                                     | `(1, 300, 6)`, plus `(1, 300)`                          |
| Segment  | `640`           | `(1, 116, 8400)` and `(1, 160, 160, 32)`                            | `(1, 300, 38)` and `(1, 160, 160, 32)`, plus `(1, 300)` |
| Semantic | `1024`          | `(1, 1024, 1024, 19)`, `float32` score for each class               | Same as `nms=None`                                      |
| Depth    | `768`           | `(1, 768, 768, 1)`, depth map                                       | Same as `nms=None`                                      |
| Classify | `224`           | `(1, 1000)`, class probabilities                                    | Same as `nms=None`                                      |
| Pose     | `640`           | `(1, 56, 8400)`: 4 box values, 1 class score, then 17 keypoints x 3 | `(1, 300, 57)`, plus `(1, 300)`                         |
| OBB      | `1024`          | `(1, 20, 21504)`: 4 box values, 15 class scores, then the angle     | `(1, 300, 7)`, plus `(1, 300)`                          |

- **Raw output (`nms=None`)**: detection, segmentation, pose, and OBB models write shape `(batch, values, anchors)`, the same layout as the [ONNX output](onnx.md#output-format): for each anchor the box center x, center y, width, and height in input pixels, then the class scores, then the values of the task (32 mask coefficients, 17 x 3 keypoint values, or the OBB angle in radians). Apply NMS to this output yourself. `nms=True` writes this same output, see [Export Arguments](#export-arguments).
- **NMS-free head (`nms=False`)**: YOLO26 detection, segmentation, pose, and OBB models write up to 300 detections per image in `Identity:0`, each with the box corners x1, y1, x2, y2 in input pixels, the score, the class index, and then the values of the task, so no NMS is needed. OBB rows hold the rotated box center x, center y, width, and height, the score, the class index, and the angle in radians. Keep the rows whose score is above your confidence threshold. The graph also ends in a second `(1, 300)` output, the top-k scores, named like `model_56/tf.math.top_k/TopKV2:0` for YOLO26n detection (the number depends on the export); Ultralytics reads `Identity:0` and ignores it.
- **Segmentation**: the mask prototypes `Identity_1:0` are channels last, `(1, 160, 160, 32)`; `YOLO()` transposes them to `(1, 32, 160, 160)`, the ONNX layout.
- **Semantic segmentation and depth**: the semantic output is a `float32` score for each class and pixel, channels last, `(1, 1024, 1024, 19)` for the Cityscapes model, where the [ONNX export](onnx.md#output-format) writes a `uint8` class map; take the argmax over the last axis for the class of each pixel. The depth output is a `float32` depth map, `(1, 768, 768, 1)`. Both are the same for every value of `nms`.

The table below compares the outputs on the x86-64 export host with those of the [ONNX](onnx.md) export of the same checkpoint on one image, `bus.jpg`, and for OBB on the aerial image `boats.jpg`, both run through Ultralytics. The `nms=None` column is the largest absolute difference of any output value, where box values are in pixels; the `nms=False` column compares the detections with a score above 0.25:

| Task              | `nms=None` against ONNX                     | `nms=False` against ONNX           |
| ----------------- | ------------------------------------------- | ---------------------------------- |
| Detect            | 0.0054                                      | Same 5 detections, within 0.0001   |
| Segment           | 0.0016                                      | Same 4 detections, within 0.0004   |
| Semantic          | Same class on every pixel                   | Same as `nms=None`                 |
| Depth             | 6.38, mean 0.23, on values from 2.0 to 15.0 | Same as `nms=None`                 |
| Classify          | below 0.0001, same top-1 class              | Same as `nms=None`                 |
| Pose              | 0.0026                                      | Same 4 detections, within 0.0001   |
| OBB (`boats.jpg`) | 0.0059                                      | Same 170 detections, within 0.0001 |

The depth output differs more than the others; validate a depth model on your own data before you deploy it. On an Apple M4 with macOS, the GraphDef and the ONNX export of YOLO26n both reached a mAP50-95 of 69.2 on `coco8.yaml`, and so did the `.pb` exported on the x86-64 host. On the x86-64 host, the GraphDef, the ONNX export, and the PyTorch checkpoint all reached 67.5.

The `.pb` file holds no Ultralytics metadata. `YOLO("yolo26n.pb")` reads the class names, task, image size, batch size, and whether the output is NMS-free from `yolo26n_saved_model/metadata.yaml`, see [Deploy](#deploy), so you only need these details when you run the model in your own code.

### Run with TensorFlow

The following Python example loads an Ultralytics YOLO26 `.pb` file with TensorFlow, without PyTorch or the Ultralytics package, and needs only `tensorflow`, `numpy`, and `opencv-python`; it ran for this page in the export environment. It imports the frozen graph with `tf.compat.v1`, as the Ultralytics backend does, and prunes it to the input `x:0` and the output `Identity:0`. It reads the output of an export with `nms=False`, `(1, 300, 6)` for YOLO26n, which needs no NMS, letterboxes the image to 640x640 as Ultralytics does, and maps the boxes back to the original image. Download [`bus.jpg`](https://ultralytics.com/images/bus.jpg) into the working directory first.

```python
import cv2
import numpy as np
import tensorflow as tf

# Export first: yolo export model=yolo26n.pt format=pb nms=False
graph_def = tf.compat.v1.GraphDef()
with open("yolo26n.pb", "rb") as f:
    graph_def.ParseFromString(f.read())
graph = tf.compat.v1.wrap_function(lambda: tf.compat.v1.import_graph_def(graph_def, name=""), [])
infer = graph.prune(graph.graph.as_graph_element("x:0"), graph.graph.as_graph_element("Identity:0"))

# Letterbox the image to 640x640 with gray padding, as Ultralytics does
img = cv2.imread("bus.jpg")
h, w = img.shape[:2]
r = min(640 / h, 640 / w)
nh, nw = round(h * r), round(w * r)
top, left = (640 - nh) // 2, (640 - nw) // 2
x = np.full((640, 640, 3), 114, np.uint8)
x[top : top + nh, left : left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
x = x[..., ::-1].astype(np.float32)[None] / 255  # BGR to RGB, NHWC, 0-1

y = infer(tf.constant(x)).numpy()[0]  # (300, 6): x1, y1, x2, y2, score, class
for x1, y1, x2, y2, score, cls in y[y[:, 4] > 0.25]:
    box = (np.array([x1, y1, x2, y2]) - [left, top, left, top]) / r  # undo the letterbox
    box = box.clip(0, [w, h, w, h])  # clip to the image, as Ultralytics does
    print(int(cls), round(float(score), 2), box.round(1))
```

It ran for this page with TensorFlow 2.19.0 and found the same 5 objects in `bus.jpg` as `YOLO("yolo26n.pb")`, with the same classes, scores, and boxes.

### Convert to Other TensorFlow Formats

A `.pb` file is a TensorFlow 1 artifact, and current TensorFlow tools read it only through their compatibility paths. For each target, Ultralytics exports a format of its own:

- **LiteRT**: TensorFlow 2 converts SavedModels, Keras models, and concrete functions, according to the [LiteRT conversion guide](https://ai.google.dev/edge/litert/models/convert_tf); `tf.lite.TFLiteConverter.from_frozen_graph` fails with `type object 'TFLiteConverterV2' has no attribute 'from_frozen_graph'`. The TensorFlow 1 converter, [`tf.compat.v1.lite.TFLiteConverter.from_frozen_graph`](https://www.tensorflow.org/api_docs/python/tf/compat/v1/lite/TFLiteConverter), with the input `x` and the output `Identity`, converted the YOLO26n `.pb` file in TensorFlow 2.19.0, and the `.tflite` model gave the same output to 0.002 on a random input. For phones and embedded boards, export [LiteRT](litert.md) instead, which also offers INT8.
- **TensorFlow.js**: the [TensorFlow.js converter](https://github.com/tensorflow/tfjs/tree/master/tfjs-converter) reads a frozen graph with `--input_format=tf_frozen_model` and `--output_node_names`, and its documentation says: "Frozen model is a deprecated format and support is added for backward compatibility purpose." `tensorflowjs_converter` 4.21.0 with `--input_format=tf_frozen_model --output_node_names=Identity` converted the YOLO26n `.pb` file into a 10.1 MB graph model for this page, after `protobuf` 6.33.6 and `setuptools` below 81 were installed into its environment: with `tensorflowjs` 4.21.0, TensorFlow 2.19.0, and `protobuf` 5.29.6, the converter failed with `Detected incompatible Protobuf Gencode/Runtime versions` and then with `No module named 'pkg_resources'`. The converted model loaded in TensorFlow.js 4.22.0 with the CPU backend in Node.js and failed at the first inference with `Error in conv2d: depth of input (128) must match input depth for filter 1.`; it was not run in a browser. For browsers, export [LiteRT](litert.md), which runs in the browser with LiteRT.js.
- **TensorFlow Serving**: [TensorFlow Serving](https://www.tensorflow.org/tfx/guide/serving) loads SavedModels. With the `.pb` file as `saved_model.pb` in version directory `1`, `tensorflow/serving:2.21.0` failed with `Could not find meta graph def matching supplied tags: { serve }`. Serve the `yolo26n_saved_model/` directory of the same export, see [Run with TensorFlow Serving](tf-savedmodel.md#run-with-tensorflow-serving).

## Deploy

`YOLO("yolo26n.pb")` runs the model with TensorFlow in the Python process. This works on the export host too, so you can check a model before you deploy it:

- **CPU threads**: TensorFlow chooses its own thread count, and Ultralytics does not limit it. On the Linux server with 384 logical CPUs, the process ran 778 threads after the Ultralytics backend loaded YOLO26n, and the median of 20 forwards through the Ultralytics backend on a random 640x640 input took 133.9 to 153.5 ms in 2 runs. Limited with `taskset` to the 8 CPUs of one 8-core CCD of the processor, it ran 26 threads and took 14.4 to 15.8 ms; with 16 CPUs across two CCDs 19.9 to 20.5 ms, with 4 CPUs 15.1 to 18.5 ms, and with 1 CPU 30.8 to 36.4 ms. On a machine with many cores, limit the CPUs of the process, on Linux with `taskset` or Docker `--cpuset-cpus`.
- **`device` and GPUs**: Ultralytics hides the GPUs from TensorFlow and runs the `.pb` on the CPU, so `device` does not change where TensorFlow runs. On the export host, with one NVIDIA RTX PRO 6000 Blackwell GPU, shared with other jobs, visible and registered by TensorFlow 2.19.0, the prediction with `device="cpu"` and `device=0` found the same 5 objects in `bus.jpg`. When TensorFlow code in the same process had already used the GPU before `YOLO()` loaded the model, the GPU stayed visible, the graph ran on it, and the prediction failed with `CUDA_ERROR_INVALID_HANDLE`; then load the model in a new process, or hide the GPUs with `CUDA_VISIBLE_DEVICES=""`. On an Apple M4, `device="mps"` ran and found the same 5 objects in `bus.jpg` and the same mAP on `coco8.yaml` as the CPU.
- **Fixed input shape**: the model runs at its export `imgsz` and `batch`, which Ultralytics reads from the metadata. An `imgsz` passed to `predict` or `val` is ignored: YOLO26n exported at 640 gave the same detections with `imgsz=320` and `imgsz=1280`. A list of three images ran on models exported with `batch=1` and `batch=4`, and models exported with `batch=2` and `batch=4` reached the same accuracy on `coco8.yaml` as with `batch=1`.
- **File name**: Ultralytics recognizes the format by `.pb` anywhere in the file name, unless the suffix of another format ends after it, so `yolo26n.pb.bak` and `YOLO26N.PB` loaded, without their metadata (see the next item), and `yolo26n.graphdef` failed with `is not a supported model format`. The `saved_model.pb` file inside a SavedModel directory is not a frozen graph: `YOLO("yolo26n_saved_model/saved_model.pb")` failed with `DecodeError: Error parsing message with type 'tensorflow.GraphDef'`; load the directory as a [TF SavedModel](tf-savedmodel.md) instead.
- **Metadata and files to copy**: for `<name>.pb`, Ultralytics reads `metadata.yaml` from a `<name>_saved_model*` folder next to the file: `<name>_saved_model/` first, otherwise a renamed folder such as `<name>_saved_model_640/` (the first in alphabetical order when there are several, so `_1280` before `_320`), and a `metadata.yaml` in the same folder as the `.pb` only when there is none. Folders further down, such as `old/yolo26n_saved_model/`, are not searched. To deploy, copy `yolo26n.pb` with `yolo26n_saved_model/metadata.yaml`, or with that `metadata.yaml` next to it. Without metadata, such as for a renamed copy (`detector.pb`) or the file alone, a YOLO26n detection `.pb` still found the same 5 objects in `bus.jpg`, with the class names `class0`, `class1`, and so on, while the segmentation and classification `.pb` files failed in `predict` (`mm: mat1 and mat2 shapes cannot be multiplied (70x0 and 160x5120)` for segmentation).
- **Several exports in one folder**: with `yolo26n_saved_model_640/` kept from an export at 640, as the [TF SavedModel page](tf-savedmodel.md#limitations-and-troubleshooting) suggests before a second export, the `.pb` exported next to it at 320 read `yolo26n_saved_model/` and found the same 5 objects in `bus.jpg`, and so did the reverse order. A `.pb` next to only a subfolder such as `old/yolo26n_saved_model_320/` or `backup/yolo26n_saved_model/` ran without metadata, as described above. This is the behavior of `ultralytics` versions after 8.4.224. Version 8.4.224 and earlier take the first `<name>_saved_model*/metadata.yaml` in the folder of the `.pb` and its subfolders, in file-system order: in the runs for this page with 8.4.223, on an ext4 file system, the `.pb` exported at 320 took the image size 640 and failed with `Input to reshape is a tensor with 102400 values, but the requested shape has 25600`, and a nested segmentation export made a detection `.pb` fail with `IndexError: list index out of range`. With those versions, keep a single `<name>_saved_model*` folder in and below the folder of the `.pb` file.
- **Re-export**: every export of one checkpoint replaces `yolo26n.pb`, `yolo26n_saved_model/`, and `yolo26n.onnx`, whatever its `imgsz` or `nms`. Before you export a second variant, move the `.pb` file with its `yolo26n_saved_model/` into a folder of their own, outside the export folder, or rename both to a new name such as `yolo26n_640.pb` with `yolo26n_640_saved_model/`, so that each `.pb` keeps its own metadata.
- **Several models**: a detection and a segmentation model ran alternately in one process.

### Deployment Guides

- **[TF SavedModel](tf-savedmodel.md)**: the directory the same export writes, for TensorFlow Serving and TensorFlow 2 APIs.
- **[`tf.Graph` and GraphDef](https://www.tensorflow.org/api_docs/python/tf/Graph)**: the TensorFlow API reference for graphs.
- **[TensorFlow.js conversion](https://www.tensorflow.org/js/guide/conversion)** and **[TFLiteConverter](https://www.tensorflow.org/api_docs/python/tf/lite/TFLiteConverter)**: the TensorFlow guides on converting models for browsers and devices; see [Convert to Other TensorFlow Formats](#convert-to-other-tensorflow-formats) for what they accept.
- **[LiteRT](litert.md)**: export a `.tflite` model for phones, embedded boards, and browsers, and **[Raspberry Pi](../guides/raspberry-pi.md)** to run Ultralytics on the board.
- **[Model deployment options](../guides/model-deployment-options.md)**: compare TF GraphDef with the other export formats.

## Limitations and Troubleshooting

- **Automatic installation turned off**: with `YOLO_AUTOINSTALL=false` and a plain `pip install ultralytics`, the export logs `Ultralytics requirements ['onnx>=1.12.0,<2.0.0', 'onnxruntime', 'onnxslim>=0.1.82'] not found, AutoUpdate disabled by YOLO_AUTOINSTALL=False` and fails with `No module named 'onnx'`. Install the packages first with the commands in [Quickstart](#quickstart).
- **`protobuf` conflict**: after the first export, pip reports `tensorflow 2.19.0 requires protobuf!=4.21.0,!=4.21.1,!=4.21.2,!=4.21.3,!=4.21.4,!=4.21.5,<6.0.0dev,>=3.20.3, but you have protobuf 6.33.6 which is incompatible.` on Python 3.10 to 3.12. The export and the inference for this page ran with this combination. With TensorFlow 2.19.0 and `protobuf` 6.33.6, every import of TensorFlow also logs `AttributeError: 'MessageFactory' object has no attribute 'GetPrototype'` several times; the exports that logged it completed and gave the same outputs as ONNX.
- **Python 3.9 and 3.14**: the export failed with `No module named 'onnx2tf'` on Python 3.9 and, in the runs for this page, with `No module named 'tf_keras'` on Python 3.14, see [Quickstart](#quickstart).
- **macOS with Python 3.13 or newer**: the export stops with `TensorFlow exports not supported on macOS with Python>=3.13: the ai-edge-litert macOS wheel fails to load (missing libpywrap_litert_common.dylib). TensorFlow export works on Linux Python 3.13.` Use Python 3.12 on macOS, with which YOLO26n export, prediction, and validation ran on an Apple M4. A `.pb` file exported elsewhere loads there: with `pip install tensorflow` (TensorFlow 2.21.0) on Python 3.13, `YOLO()` ran a `.pb` file exported on Linux, with its metadata.
- **`nms=True`**: the format has no embedded NMS; the export logs `format=pb does not support embedded NMS; using nms=None.` and writes the raw output. Use `nms=False` for an NMS-free YOLO26 model, or apply NMS to the raw output.
- **FP16 and INT8**: `quantize=16` fails with `quantize=16 (FP16) is not supported; format='pb' supports quantize=32 or None (FP32).`, and so do `8`, `'w8a16'`, and `'w8a32'`. Export [LiteRT](litert.md) for a quantized `.tflite` model.
- **Dynamic shapes**: `dynamic=True` fails with `argument 'dynamic' is not supported for format='pb'`. Export again to change the image size or the batch size.
- **`simplify=False`**: fails with `argument 'simplify' is not supported for format='pb'`; the export always simplifies the intermediate ONNX model.
- **Minimum opset**: for YOLO26n detection, with `opset=8`, the export fails with `ONNX export requires opset>=9 for this model, but got opset=8`, and with `opset=9` or `opset=10`, `onnx2tf` fails in a `tf.split` layer. YOLO26n detection exported with opset 11, 12, 17, 18 (the default), 19, and 20; the other tasks were not run with other opsets.
- **RT-DETR**: `opset` above 19 fails with `RTDETR TensorFlow export requires opset<=19`, and the ONNX step requires 16 or newer. The RT-DETR-L `.pb` file is 132.6 MB, and its export took 280.9 s on the same shared server.
- **Checkpoints trained with `quantize=8`**: a checkpoint fine-tuned with [quantization-aware training](../modes/export.md#quantization-aware-training) fails with `format='pb' cannot export a QAT model: its Q/DQ ranges are only read by the 'onnx' and 'engine' backends. Export a non-QAT checkpoint to this format instead.` Export the checkpoint you started the fine-tuning from, or export the QAT checkpoint to [ONNX](onnx.md) or [TensorRT](tensorrt.md).
- **GPU on the export host**: with an NVIDIA RTX PRO 6000 Blackwell GPU, shared with other jobs, visible to the process and registered by TensorFlow 2.19.0 from PyPI, the export with `device=0` failed in the SavedModel step with `CUDA_ERROR_INVALID_HANDLE`. Export without `device=0`; the export needs no GPU.
- **Leftover files**: every export leaves `yolo26n.onnx` and `yolo26n_saved_model/` next to the `.pt` file, replacing existing ones, and the `onnx2tf` sample file `calibration_image_sample_data_20x128x128x3_float32.npy` in the working directory. Keep `yolo26n_saved_model/metadata.yaml` with the `.pb` file, see [Deploy](#deploy); the rest is not needed to run it.
- **Windows and ARM64 Linux**: TensorFlow has packages for both, but exports there were not run for this page; the [NVIDIA Jetson guide](../guides/nvidia-jetson.md#nvidia-jetson-yolo26-benchmarks) benchmarks TF GraphDef on Jetson devices, which run ARM64 Linux.

For other errors, see the [Common Issues guide](../guides/yolo-common-issues.md).

## Benchmarks

TF GraphDef models were benchmarked on the CPU of the export host for this page. The [NVIDIA Jetson guide](../guides/nvidia-jetson.md#nvidia-jetson-yolo26-benchmarks) compares TF GraphDef with the other export formats on Jetson devices.

### FP32 on a Server CPU

The tables below compare PyTorch, the ONNX export, and the TF GraphDef of every YOLO26 detection model on the CPU of the export host, an **AMD EPYC 9655** server shared with other jobs. For the latency table, every process was limited to the 8 CPUs of one 8-core CCD of the processor with `taskset -c 40-47`. The results apply to this x86 setup; TF GraphDef was not benchmarked on a GPU for this page, see [Deploy](#deploy).

=== "Latency"

    Milliseconds per image, lower is better, as the mean of two runs. The fastest format for each model is in bold.

    | Model   | `imgsz` | PyTorch  | ONNX FP32 | TF GraphDef FP32 |
    | ------- | ------- | -------- | --------- | ---------------- |
    | YOLO26n | 640     | **12.2** | 18.8      | 13.3             |
    | YOLO26s | 640     | 29.8     | 42.5      | **28.4**         |
    | YOLO26m | 640     | 71.5     | 69.5      | **69.3**         |
    | YOLO26l | 640     | **82.8** | 84.8      | 82.9             |
    | YOLO26x | 640     | 162.1    | **149.1** | 152.0            |

=== "Accuracy"

    mAP<sup>val</sup> 50-95 on 500 images of COCO val2017, higher is better.

    | Model   | PyTorch | ONNX FP32 | TF GraphDef FP32 |
    | ------- | ------- | --------- | ---------------- |
    | YOLO26n | 42.1    | 42.1      | 42.1             |
    | YOLO26s | 49.5    | 49.5      | 49.5             |
    | YOLO26m | 53.6    | 53.6      | 53.6             |
    | YOLO26l | 55.5    | 55.5      | 55.5             |
    | YOLO26x | 55.7    | 55.7      | 55.7             |

=== "Size"

    Size of the `.pt` checkpoint, the ONNX file, and the `.pb` file, in MB (10^6 bytes). The smallest for each model is in bold.

    | Model   | PyTorch   | ONNX FP32 | TF GraphDef FP32 |
    | ------- | --------- | --------- | ---------------- |
    | YOLO26n | **5.5**   | 9.9       | 9.9              |
    | YOLO26s | **20.4**  | 38.3      | 38.3             |
    | YOLO26m | **44.3**  | 82.0      | 81.9             |
    | YOLO26l | **53.2**  | 99.6      | 99.6             |
    | YOLO26x | **118.7** | 223.3     | 223.3            |

- **Accuracy**: the TF GraphDef reached the same mAP as PyTorch and ONNX for every model in the table.
- **Latency on 8 CPUs**: through Ultralytics, the TF GraphDef took 0.7 to 1.0 times as long as ONNX and 0.9 to 1.1 times as long as PyTorch; it was faster than ONNX for YOLO26n, YOLO26s, YOLO26m, and YOLO26l.
- **All CPUs**: without `taskset`, on all 384 logical CPUs, YOLO26n took 140.5 ms as a TF GraphDef, against 15.2 ms in PyTorch and 14.1 ms in ONNX, as the mean of two runs; see [Deploy](#deploy) for the threads that TensorFlow ran.

Measured with `ultralytics` 8.4.223, TensorFlow 2.19.0, `onnx2tf` 1.28.8, PyTorch 2.15.0, and ONNX Runtime 1.32.0 at `batch=1`. PyTorch ran with `rect=False`, at the same 640x640 input as the exported models. Accuracy is on the last 500 images of COCO val2017 in sorted order, so it differs from the values for the full validation set on the [YOLO26 model page](../models/yolo26.md). Latency is the inference stage that `val` reports and does not include preprocessing or postprocessing; the PyTorch and ONNX columns were measured again for this page and differ from those on the [TF SavedModel page](tf-savedmodel.md#benchmarks) by up to 47%. The two runs differed by up to 12%; the runs of YOLO26n, YOLO26l, and YOLO26x were repeated because the first two runs of those models differed by up to 41%.

## About TensorFlow GraphDef

<p align="center">
  <img width="640" src="https://cdn.ul.run/i/50678f5c4ceb39fe69db84674e5c1691.avif" alt="TensorFlow GraphDef model serialization format">
</p>

[TensorFlow](https://www.tensorflow.org/) is the open-source machine learning framework from Google, released under the Apache 2.0 license. A GraphDef is the serialized form of a [`tf.Graph`](https://www.tensorflow.org/api_docs/python/tf/Graph), the graph format of TensorFlow 1; a frozen GraphDef replaces the variables of the graph with constants, so the file runs without a checkpoint. TensorFlow 2 saves models as [SavedModels](https://www.tensorflow.org/guide/saved_model) and reads frozen graphs through `tf.compat.v1`.

## FAQ

### Can I serve an Ultralytics YOLO26 `.pb` file with TensorFlow Serving?

No: TensorFlow Serving loads SavedModels, and with an Ultralytics YOLO26 `.pb` file as `saved_model.pb`, `tensorflow/serving:2.21.0` failed with `Could not find meta graph def matching supplied tags: { serve }`. Serve the `yolo26n_saved_model/` directory that the same export writes next to the `.pb` file, as described on the [TF SavedModel page](tf-savedmodel.md#run-with-tensorflow-serving).

### Should I export Ultralytics YOLO26 to TF GraphDef or TF SavedModel?

Export Ultralytics YOLO26 to TF GraphDef when your code or tool needs one frozen-graph `.pb` file, such as TensorFlow 1 code that imports a graph with `tf.compat.v1`; the same export also writes the SavedModel. Export [TF SavedModel](tf-savedmodel.md) for TensorFlow Serving, the TensorFlow 2 APIs, and `nms=True`, which the `.pb` format does not support. For other runtimes, [ONNX](onnx.md) supports FP16 and INT8, and [LiteRT](litert.md) is the format for phones, embedded boards, and browsers.

### Can I convert an Ultralytics YOLO26 `.pb` file to LiteRT or TensorFlow.js?

Only through compatibility paths: an Ultralytics YOLO26 `.pb` file converts to LiteRT with the TensorFlow 1 converter in `tf.compat.v1`, and to TensorFlow.js with `--input_format=tf_frozen_model`, which the TensorFlow.js converter calls deprecated; the converted YOLO26n model failed at the first inference in TensorFlow.js 4.22.0, see [Convert to Other TensorFlow Formats](#convert-to-other-tensorflow-formats). Exporting [LiteRT](litert.md) directly gives a `.tflite` model with INT8 options that runs on phones, embedded boards, and in browsers.

### Why is my Ultralytics YOLO26 `.pb` model slow on a server CPU?

An Ultralytics YOLO26 `.pb` model can be slow on a server with many cores, where TensorFlow chooses its own thread count and Ultralytics does not limit it: on the 384-CPU export host, YOLO26n took 140.5 ms per image through `YOLO()` on all CPUs and 13.3 ms limited to 8 CPUs with `taskset`, see [Benchmarks](#benchmarks). Limit the CPUs of the process with `taskset` or Docker `--cpuset-cpus` and compare on your machine, see [Deploy](#deploy).
