---
title: TensorFlow.js (TF.js) Export (Deprecated)
comments: true
description: Ultralytics YOLO26 TensorFlow.js (TF.js) export is deprecated. Since 8.4.83, format="tfjs" writes a LiteRT yolo26n.tflite instead of yolo26n_web_model/. Covers the changes, LiteRT.js, and earlier TF.js files.
keywords: YOLO26, TensorFlow.js, TF.js, TF.js export, format=tfjs, yolo26n_web_model, LiteRT, LiteRT.js, browser inference, model export, Ultralytics
---

# Export to TF.js Model Format From a YOLO26 Model Format (Deprecated)

[TensorFlow.js](https://www.tensorflow.org/js) (TF.js) runs machine learning models in JavaScript, in the browser and in Node.js. Since Ultralytics 8.4.83, `format="tfjs"` is a deprecated name for `format="litert"`: an [Ultralytics YOLO26](../models/yolo26.md) export with `format="tfjs"` logs a warning and writes a single [LiteRT](litert.md) `.tflite` file, such as `yolo26n.tflite`, instead of a `yolo26n_web_model/` directory. In the browser, [LiteRT.js](https://developers.google.com/edge/litert/web) runs that file. To migrate, export with `format="litert"` and update the code that runs the model: at the default size, the FP32 file takes a channels-first `(1, 3, 640, 640)` input and returns raw predictions unless you pass `nms=False`. For a TF.js model, use Ultralytics 8.4.82 as the [FAQ](#can-i-still-export-a-yolo26-model-to-tensorflowjs) shows. The [LiteRT page](litert.md) documents the current export in full.

## What Changed

The table compares the export of the official YOLO26n checkpoint in Ultralytics 8.4.82, the last release with the TF.js export, and in Ultralytics 8.4.223. Both exports ran on Linux x86-64 with Python 3.12.

| Property                                                       | Ultralytics 8.4.82: `format="tfjs"`                                                                                                                                     | Ultralytics 8.4.223: `format="tfjs"` or `"litert"`                                                        |
| -------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| Converter                                                      | `tensorflowjs_converter` (4.22.0 in these runs), from a frozen TensorFlow graph that the export builds through ONNX and `onnx2tf`                                       | `litert-torch`, directly from the PyTorch model                                                           |
| Packages the first export installs after a plain `pip install` | TensorFlow, `tensorflowjs`, `onnx2tf`, `tf_keras`, ONNX, ONNX Runtime, JAX, and more                                                                                    | `litert-torch`, `ai-edge-litert`, `ai-edge-quantizer`, and their dependencies, such as JAX; no TensorFlow |
| Returned path                                                  | `yolo26n_web_model/`                                                                                                                                                    | `yolo26n.tflite`, next to the checkpoint                                                                  |
| Model files                                                    | `model.json`, the weight files `group1-shard1of3.bin` to `group1-shard3of3.bin`, and `metadata.yaml`: 10.6 MB                                                           | One 10.0 MB file                                                                                          |
| Other files written                                            | `yolo26n.onnx`, `yolo26n.pb`, and `yolo26n_saved_model/` next to the checkpoint, plus `calibration_image_sample_data_20x128x128x3_float32.npy` in the working directory | None                                                                                                      |
| `quantize=16`                                                  | FP16 weights in two weight files, 5.7 MB in total                                                                                                                       | Stops with an error                                                                                       |
| `quantize=8`                                                   | UINT8 weights in one weight file, 3.3 MB in total, computed in `float32`                                                                                                | `yolo26n_int8.tflite`, 3.1 MB, with INT8 weights and activations calibrated on `data`                     |
| Input                                                          | `(1, 640, 640, 3)`, channels last (NHWC), named `x`                                                                                                                     | `(1, 3, 640, 640)`, channels first (NCHW)                                                                 |
| Default output                                                 | `(1, 300, 6)`: NMS-free rows with box coordinates in input pixels, plus a second `(1, 300)` output                                                                      | `(1, 84, 8400)`: raw predictions that need NMS                                                            |
| Output with `nms=False`                                        | Same as the default                                                                                                                                                     | `(1, 300, 6)`: NMS-free rows with box coordinates in input pixels                                         |
| Output with `nms=True`                                         | Same as the default, with the warning `'nms=True' is not available for end2end models. Forcing 'nms=False'.`                                                            | The raw output, with a warning that `format=litert` does not support embedded NMS                         |
| Metadata                                                       | `metadata.yaml` in the directory                                                                                                                                        | A `metadata.json` entry inside the `.tflite` file                                                         |
| Runs with `YOLO()`                                             | No                                                                                                                                                                      | Yes, for `predict` and `val`                                                                              |

On the same server, in three alternating runs pinned to the same 8 CPUs, the 8.4.82 TF.js export of YOLO26n took 31 to 35 seconds and the 8.4.223 export 9 to 12 seconds.

## Behavior Since 8.4.83

A Python or CLI export with `format="tfjs"`, such as `yolo export model=yolo26n.pt format=tfjs`, first logs this warning:

```text
WARNING ⚠️ format='tfjs' is deprecated as of 8.4.83 and has been replaced by the unified Google LiteRT format. Exporting format='litert' instead. See https://docs.ultralytics.com/integrations/litert
```

It then runs the LiteRT export and writes `yolo26n.tflite` next to the checkpoint. The bullets below describe Ultralytics 8.4.223. According to the Ultralytics code, releases 8.4.83 to 8.4.141 had an `end2end` argument and `nms=False` as the default, so their YOLO26 exports kept the NMS-free `(1, 300, 6)` output by default, and their `nms` and precision messages had other wording.

- **Same model**: for FP32, `quantize="w8a32"`, and `nms=False`, the model data in the file is byte-identical to the one `format="litert"` writes, and the two files differ only in the export time stored in the metadata. In `YOLO()`, the FP32 `format="tfjs"` and `format="litert"` files gave the same detections on `bus.jpg` and the same mAP<sub>50-95</sub> of 0.675 on [COCO8](../datasets/detect/coco8.md) on the x86-64 export host.
- **Arguments and errors**: the arguments, checks, and messages are those of [LiteRT](litert.md#export-arguments): `batch`, `quantize`, `data`, and `fraction`, plus the arguments of every format, such as `imgsz`. The messages name `litert`, for example `argument 'dynamic' is not supported for format='litert'` for `dynamic=True`. `imgsz=320` and `batch=2` change the input to `(1, 3, 320, 320)` and `(2, 3, 640, 640)`, as they changed the TF.js input before.
- **Precision**: `quantize=16`, and the earlier `half=True`, stop with `quantize=16 (FP16) is not supported; format='litert' supports quantize=8 (INT8), 'w8a16' (INT8 weights + INT16 activations), 'w8a32' (dynamic INT8), 32 or None (FP32).` `quantize=8`, and the earlier `int8=True`, write `yolo26n_int8.tflite`, calibrated on the task's default dataset, `coco8.yaml` for detection, when `data` is not set.
- **`nms`**: `nms` was a TF.js export argument and is not a LiteRT one, so `nms=True` logs `format=litert does not support embedded NMS; using nms=None.`
- **Export host**: according to the Ultralytics code, the LiteRT export runs on Linux x86-64 and macOS with Python 3.10 or newer, and stops with `LiteRT export only supported on Linux x86 and macOS` on other hosts.
- **Packages**: after a plain `pip install ultralytics`, the first export installs `litert-torch` and its dependencies, which can replace PyTorch and stop that export with `RuntimeError: duplicate registrations for aten.miopen_batch_norm.default`. See [LiteRT troubleshooting](litert.md#limitations-and-troubleshooting); installing `ultralytics[export-litert]` beforehand avoids it.

## Migrate to LiteRT

Install the LiteRT export packages with `pip install "ultralytics[export-litert]"`, then replace the `format` value in the Ultralytics YOLO26 export:

!!! example "Export"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a YOLO26 model
        model = YOLO("yolo26n.pt")

        # Export the model to LiteRT format
        model.export(format="litert")  # creates 'yolo26n.tflite'
        ```

    === "CLI"

        ```bash
        # Export a YOLO26n PyTorch model to LiteRT format
        yolo export model=yolo26n.pt format=litert # creates 'yolo26n.tflite'
        ```

For prediction, validation, and the version requirements, see the [LiteRT quickstart](litert.md#quickstart). JavaScript code that ran the TF.js model needs these changes:

- **Runtime**: load `yolo26n.tflite` with [LiteRT.js](https://developers.google.com/edge/litert/web) (`npm install @litertjs/core`) instead of loading `yolo26n_web_model/model.json` with TF.js. In headless Chrome 158 on an Apple M4 Mac, `@litertjs/core` 2.6.0 with its `wasm` accelerator ran the FP32 YOLO26n exports, default and `nms=False`. Their outputs differed by less than 0.0005 from those of the `ai-edge-litert` Python runtime on the x86-64 export host, and the `nms=False` export returned the same five detections on `bus.jpg` as `YOLO()`. The WebGPU accelerator was not run.
- **Input**: pass the image as `(1, 3, 640, 640)`, channels first, instead of `(1, 640, 640, 3)`. The values stay RGB `float32` scaled to 0-1. LiteRT.js needs fixed input and output shapes and `float32` or `int32` tensors; the FP32 and all three INT8 exports of YOLO26n have fixed `float32` inputs and outputs. The INT8 files were not run in LiteRT.js.
- **Output**: export with `nms=False` to keep the `(1, 300, 6)` rows of `x1, y1, x2, y2, score, class` in input pixels that the first output of the YOLO26 TF.js model returned; there is no second `(1, 300)` output. Without `nms=False`, and for `quantize=8` and `"w8a16"` exports also with it, the file returns raw `(1, 84, 8400)` predictions that need NMS. The other tasks have other shapes, see [Output Format](litert.md#output-format).
- **Node.js**: LiteRT.js did not load in Node.js, see the [FAQ](#does-litertjs-run-ultralytics-yolo26-models-in-nodejs). In Node.js, keep TensorFlow.js with a TF.js model from Ultralytics 8.4.82.

## Load Earlier TF.js Files

`YOLO()` accepts the path of a `yolo26n_web_model/` directory or its `model.json`, but the first prediction stops with `TypeError: model='yolo26n_web_model' is not a supported model format`, followed by the list of supported formats. Ultralytics 8.4.82 did not run TF.js models either: the first prediction on the directory that it had just exported stopped with `NotImplementedError: Ultralytics TF.js inference is not currently supported.`

To run the model with Ultralytics, export it again from the `.pt` checkpoint with `format="litert"`, or with any other [export format](../modes/export.md#export-formats).

The files still run in TensorFlow.js. On an Apple M4 Mac, TF.js 4.22.0 on Node.js 26.5.0 with its CPU backend ran the FP32 `yolo26n_web_model/` that Ultralytics 8.4.82 exported. For `bus.jpg` it returned a `(1, 300, 6)` and a `(1, 300)` output, and the rows of the first output matched the five detections of the current `nms=False` LiteRT export.

## Next Steps

- **[LiteRT](litert.md)**: the current export, with its [quantization schemes](litert.md#quantization), [output format](litert.md#output-format), and [browser, Android, and iOS deployment guides](litert.md#deployment-guides).
- **[TFLite](tflite.md)**: `format="tflite"`, deprecated in the same release, and how to load the `.tflite` files of the earlier export.

The diagram shows how TensorFlow.js converts models and runs them in the browser and in Node.js:

<p align="center">
  <img width="100%" src="https://cdn.ul.run/i/deb6049be0dd044a4eb34b7c680977f0.avif" alt="TensorFlow.js browser ML inference architecture">
</p>

The TensorFlow.js guides cover the [Chrome extension](https://www.tensorflow.org/js/tutorials/deployment/web_ml_in_chrome), [Node.js](https://www.tensorflow.org/js/guide/nodejs), and [Node.js on a cloud platform](https://www.tensorflow.org/js/guide/node_in_cloud) deployments. For everything else, see the [TensorFlow.js guide](https://www.tensorflow.org/js/guide).

## FAQ

### Can I still export a YOLO26 model to TensorFlow.js?

Not with Ultralytics 8.4.83 or newer, where `format="tfjs"` writes a LiteRT file. Ultralytics 8.4.82, the last release with the TF.js export, still exported YOLO26n to a TF.js graph model when it was installed with its TensorFlow extra in a new virtual environment, here with Python 3.12 on Linux x86-64:

```bash
pip install "ultralytics[export-tensorflow]==8.4.82"
yolo export model=yolo26n.pt format=tfjs
```

The export writes the `yolo26n_web_model/` directory described in [What Changed](#what-changed). According to the 8.4.82 code, it stops on Linux ARM64 and with Python 3.13 or newer. A plain `pip install ultralytics==8.4.82` is not enough: its first TF.js export installed `tensorflowjs` and stopped with `ModuleNotFoundError: No module named 'pkg_resources'`, and the next one with a `Detected incompatible Protobuf Gencode/Runtime versions` error. A TF.js model converted with `tensorflowjs_converter` from the `yolo26n.pb` of the current [`format="pb"` export](tf-graphdef.md) did not run in TF.js 4.22.0: it stopped with `Error in conv2d: depth of input (128) must match input depth for filter 1.`

### Does LiteRT.js run Ultralytics YOLO26 models in Node.js?

No: in Node.js 26.5.0, `@litertjs/core` 2.6.0 stopped with `ReferenceError: document is not defined` before it loaded a model, so the Ultralytics YOLO26n export ran only in a browser. `@litertjs/core` 2.6.0 loads its WebAssembly runtime through a `<script>` element or a web worker. For Node.js, a TF.js model from Ultralytics 8.4.82 ran with TF.js 4.22.0, as described above.
