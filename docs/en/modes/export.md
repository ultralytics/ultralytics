---
title: Export YOLO Models to ONNX, TensorRT and Other Runtimes
comments: true
description: Export Ultralytics YOLO26 models to ONNX, TensorRT, CoreML, OpenVINO, LiteRT, and more, with export arguments, INT8/FP16 quantization, QAT, and where exported files are saved.
keywords: YOLO26, Model Export, export path, ONNX, TensorRT, CoreML, OpenVINO, Ultralytics, quantization, INT8, Inference, Deployment
---

# Model Export with Ultralytics YOLO

## Introduction

Export a trained checkpoint to the format your application can load. Start with the target hardware and runtime, then choose the input size and precision. Keep the original `.pt` file for training and accuracy checks.

## Choose a runtime

| Target           | Format                                  | What to check                                                    |
| ---------------- | --------------------------------------- | ---------------------------------------------------------------- |
| ONNX Runtime     | [ONNX](../integrations/onnx.md)         | Check the supported opset and whether input dimensions can vary. |
| NVIDIA GPU       | [TensorRT](../integrations/tensorrt.md) | Build and test the engine on compatible hardware.                |
| Intel CPU or GPU | [OpenVINO](../integrations/openvino.md) | Compare latency at the batch size used by your application.      |
| Apple devices    | [Core ML](../integrations/coreml.md)    | Test on the target device with its available compute units.      |

For additional runtimes, see [export formats](#export-formats). [Benchmark](benchmark.md) the exported model with the same inputs as the PyTorch checkpoint. The [YOLO27 export matrix](../models/yolo27.md#supported-tasks-and-modes) lists planned support for unreleased checkpoints.

## Usage Examples

Export [YOLO26n](https://platform.ultralytics.com/ultralytics/yolo26/yolo26n) to ONNX. Replace `yolo26n.pt` with your own `best.pt` to export a fine-tuned model.

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n.pt")

        # Export the model
        model.export(format="onnx")
        ```

    === "CLI"

        ```bash
        yolo export model=yolo26n.pt format=onnx
        ```

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/KGHYU-MKYeE"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> How to Export Ultralytics YOLO26 in different formats for Deployment | ONNX, TensorRT, CoreML 🚀
</p>

## Arguments

This table lists the arguments available for exporting YOLO models to different formats. They control the exported model's performance, size, and compatibility with the target platform and environment.

{% include "macros/export-args.md" %}

Choose the format and settings that fit your deployment environment, hardware constraints, and performance targets to get the best balance between model size, speed, and [accuracy](https://www.ultralytics.com/glossary/accuracy).

## Export Formats

Available YOLO26 export formats are in the table below. You can export to any format using the `format` argument, e.g., `format='onnx'` or `format='engine'`. You can predict or validate directly on exported models, e.g., `yolo predict model=yolo26n.onnx`. Usage examples are shown for your model after export completes. Models can also be exported directly from the browser on [Ultralytics Platform](../platform/train/models.md#export-model) without any local setup.

{% include "macros/export-table.md" %}

!!! note "Automatic installation of export dependencies"

    Most formats need packages that are not installed with `ultralytics`. When one is missing, export installs it at runtime with `uv` or `pip`, and on Linux with `apt` for system packages such as Java for IMX. The Edge TPU compiler is downloaded without `apt` or `sudo`. To keep the environment fixed, for example in a container image, CI job, or production service, set `YOLO_AUTOINSTALL=False`. Export then still checks for the missing packages and reports them, but leaves the environment unchanged and fails until they are installed.

    ```bash
    export YOLO_AUTOINSTALL=False
    ```

In [Ultralytics Platform](../platform/train/models.md#export-model), open a model’s **Export** tab to see which formats it supports and download completed exports.

[![Ultralytics Platform Export tab showing available formats and completed exports](https://cdn.ul.run/i/645bc9efd7aaf3fc223ae9d9942a2e38.avif)](https://platform.ultralytics.com)

## Where Exported Models Are Saved

Export saves the model next to the weights it starts from, under the same name, with the file or folder shown in the **Model** column above; some formats add a precision suffix or a subfolder. For example, `runs/detect/train/weights/best.pt` exports to `runs/detect/train/weights/best.onnx` or `best_openvino_model/` in the same folder. A bare name such as `yolo26n.pt` usually resolves to the current working directory, where it is downloaded if missing (see [how bare model names are found](../usage/settings.md#settings-reference)), so its exports land there too. A model built from a YAML file such as `yolo26n.yaml` also exports to the current working directory. The export log prints the exact path (`saved as '...'`), and `model.export()` returns it.

Export has no argument for an output folder. To save elsewhere, move the exported file after export, or copy the weights into the target folder and export from there:

!!! example

    === "Python"

        ```python
        import shutil
        from pathlib import Path

        from ultralytics import YOLO

        model = YOLO("path/to/best.pt")
        path = model.export(format="onnx")  # returns 'path/to/best.onnx'
        Path("deploy").mkdir(exist_ok=True)
        shutil.move(path, "deploy/best.onnx")
        ```

    === "CLI"

        ```bash
        mkdir -p deploy && cp path/to/best.pt deploy/
        yolo export model=deploy/best.pt format=onnx # saves deploy/best.onnx
        ```

## Feature Map Outputs

Set `embed=n` to add the first `n` Detect feature maps, finest first, as the last `n` outputs of the exported model. `embed=1` adds the input of the Detect head at its finest scale, which is stride 8 on standard models and shaped `(batch, channels, height/8, width/8)`. These are the tensors a PyTorch forward pass feeds the head, so tracking or re-identification code can reuse them without a second backbone pass. Exports without `embed` are unchanged.

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n.pt")
        model.export(format="onnx", embed=1)  # outputs: output0, then the feature map as output1
        ```

    === "CLI"

        ```bash
        yolo export model=yolo26n.pt format=onnx embed=1
        ```

- **Output order:** the maps follow the head outputs by position, after `output0` on detect, pose and OBB models and after `output0` and `output1` on segment models. The `embed` value is stored in the export metadata under `args`.
- **Formats:** see the `embed` entries of the [export formats table](#export-formats). `embed` needs a Detect head, so classification, semantic segmentation, depth and RT-DETR models do not take it, and CoreML does not combine it with `nms=True`.
- **Tracking:** `model.track()` with the [Ultralytics Tracker](track.md#ultralytics-tracker) ([paper](https://arxiv.org/abs/2612.14102)) samples the first map of an exported model for appearance matching, as it does on a PyTorch model. Exports without `embed` still use image color appearance when `with_reid` is enabled, or motion only when `with_reid: False`.

## Quantization Options

Use the `quantize` argument to request the export precision. String values are case-insensitive, and Ultralytics canonicalizes accepted aliases before export:

| Request values                     | Canonical value | Meaning                                                                               |
| ---------------------------------- | --------------- | ------------------------------------------------------------------------------------- |
| `8`, `"8"`, `"int8"`, `"w8a8"`     | `8`             | INT8 weights and activations                                                          |
| `16`, `"16"`, `"fp16"`, `"w16a16"` | `16`            | FP16 weights and activations                                                          |
| `32`, `"32"`, `"fp32"`, `"w32a32"` | `32`            | FP32 export; same as unset except CoreML NMS ML Programs, which default to FP16       |
| `"w8a16"`                          | `"w8a16"`       | INT8 weights, FP16 activations on Core ML and Core AI, INT16 on LiteRT, UINT16 on QNN |
| `"w8a32"`                          | `"w8a32"`       | INT8 weights with FP32 activations (LiteRT dynamic INT8, no calibration needed)       |

The legacy `half=True` and `int8=True` flags are still accepted with deprecation warnings and forward to `quantize=16` and `quantize=8`.

Not every export format supports every precision. Explicit `quantize` requests either produce that precision or fail before export:

| Format          | FP32 (`32`/unset) | FP16 (`16`)       | INT8 (`8`) | W8A16 (`"w8a16"`) | Notes                                                                                                                                                                                                                                                   |
| --------------- | ----------------- | ----------------- | ---------- | ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| PyTorch         | ✅                | N/A               | N/A        | N/A               | Native training/checkpoint format.                                                                                                                                                                                                                      |
| TorchScript     | ✅                | ✅ GPU only       | ❌         | ❌                | FP16 TorchScript export requires `device=0` or `device=mps`; CPU export is FP32.                                                                                                                                                                        |
| ExportedProgram | ✅                | ✅ GPU only       | ❌         | ❌                | FP16 export requires `device=0` or `device=mps`; the FP16 file also runs on a CPU, but much slower than FP32.                                                                                                                                           |
| ONNX            | ✅                | ✅                | ✅         | ❌                | INT8 uses ONNX Runtime static quantization and calibration data.                                                                                                                                                                                        |
| OpenVINO        | ✅                | ✅                | ✅         | ❌                | INT8 uses NNCF post-training quantization.                                                                                                                                                                                                              |
| TensorRT        | ✅                | ✅                | ✅         | ❌                | INT8 needs representative calibration data.                                                                                                                                                                                                             |
| CoreML          | ✅¹               | ✅                | ✅         | ✅                | CoreML INT8 is weight quantization; W8A16 uses INT8 weights with FP16 activations. ¹Unset NMS ML Programs default to FP16, and segment/pose `nms=True` exports are always FP16.                                                                         |
| Core AI         | ✅                | ✅                | ✅         | ✅                | INT8 (`8`) quantizes weights and activations with Apple's `coreai-opt` and calibration data, keeping the head's decode in FP16; `"w8a16"` quantizes only the weights and needs no calibration.                                                          |
| TF SavedModel   | ✅                | ❌                | ❌         | ❌                | No export-time precision conversion; use LiteRT for INT8.                                                                                                                                                                                               |
| TF GraphDef     | ✅                | ❌                | ❌         | ❌                | No export-time precision conversion.                                                                                                                                                                                                                    |
| Edge TPU        | ❌                | ❌                | ✅ auto    | ❌                | Edge TPU requires INT8; it is auto-enabled when unset.                                                                                                                                                                                                  |
| LiteRT          | ✅                | ❌                | ✅         | ✅                | Static INT8 (`8`) and `"w8a16"` (int8 weights + **int16** activations) use calibration data; also supports `"w8a32"` dynamic INT8 (no calibration). `quantize=16` is not a separate export; an FP32 model runs in FP16 at runtime via the GPU delegate. |
| NXP             | ❌                | ❌                | ✅ auto    | ❌                | NXP i.MX95 export requires INT8 with Neutron SDK 3.3.0; it is auto-enabled when unset.                                                                                                                                                                  |
| PaddlePaddle    | ✅                | ❌                | ❌         | ❌                | No export-time precision conversion.                                                                                                                                                                                                                    |
| MNN             | ✅                | ✅                | ✅         | ❌                | INT8 is weight quantization through MNN conversion.                                                                                                                                                                                                     |
| NCNN            | ✅                | ✅                | ❌         | ❌                | Mobile/embedded runtime format.                                                                                                                                                                                                                         |
| IMX500          | ❌                | ❌                | ✅ auto    | ❌                | IMX500 requires quantization; INT8 is auto-enabled when unset.                                                                                                                                                                                          |
| RKNN            | ❌                | ✅ chip-dependent | ✅         | ❌                | RK3588/RK3576/RK3566/RK3568/RK3562/RK2118/RV1126B support FP16 or INT8; RV1103/RV1106 variants are INT8-only.                                                                                                                                           |
| RDK             | ❌                | ❌                | ✅ auto    | ❌                | RDK X5 export requires INT8; it is auto-enabled when unset.                                                                                                                                                                                             |
| ExecuTorch      | ✅                | ✅                | ✅         | ❌                | Static INT8 (`8`) uses calibration data and keeps the detect, segment, pose, and OBB head in FP32. FP16 (`16`) and INT8 need `executorch>=1.6.0`.                                                                                                       |
| Axelera         | ❌                | ❌                | ✅ auto    | ❌                | Axelera export requires INT8; it is auto-enabled when unset.                                                                                                                                                                                            |
| DEEPX           | ❌                | ❌                | ✅ auto    | ❌                | DEEPX export requires INT8; it is auto-enabled when unset.                                                                                                                                                                                              |
| Qualcomm QNN    | ❌                | ✅                | ❌         | ✅ auto           | FP16 (`16`) keeps the float graph and the HTP runs it at FP16 precision; unset auto-enables the default W8A16 export (INT8 weights, 16-bit activations).                                                                                                |
| Hailo           | ❌                | ❌                | ✅ auto    | ❌                | Hailo export requires INT8; it is auto-enabled when unset.                                                                                                                                                                                              |
| Huawei Ascend   | ❌                | ✅ auto           | ❌         | ❌                | Ascend AI Core convolutions accept only FP16/INT8 inputs, so ATC compiles FP16; it is auto-enabled when unset.                                                                                                                                          |
| AMD Xilinx      | ❌                | ❌                | ✅ auto    | ❌                | AMD Xilinx export requires Vitis AI INT8 (`VINT8`); it is auto-enabled when unset.                                                                                                                                                                      |
| ST Edge AI      | ✅                | ❌                | ✅         | ❌                | INT8 quantizes the whole graph in the ONNX Runtime QDQ format; box and keypoint outputs are normalized to `[0, 1]` so the head quantizes too.                                                                                                           |
| AXERA           | ❌                | ✅ AX8860 (BF16)  | ✅ auto    | ❌                | INT8 by default; `quantize=16` builds BF16 weights and activations, on the AX8860 only.                                                                                                                                                                 |

For INT8 and W8A16 exports that quantize activations, provide representative calibration data with `data`, such as `data="coco8.yaml"`, unless the target integration documents a default or auto-enabled behavior. Core ML INT8, Core ML and Core AI W8A16, and LiteRT `"w8a32"` (dynamic INT8) need no calibration data.

### Quantization-Aware Training

The calibrated INT8 exports above are [post-training quantization](https://www.ultralytics.com/glossary/model-quantization) (PTQ): ranges are observed in a single calibration pass over `data`. [Quantization-aware training (QAT)](https://www.ultralytics.com/glossary/quantization-aware-training-qat) instead learns weights that tolerate INT8 by fine-tuning with fake-quantization in the loop, which recovers accuracy that calibration alone loses. Pass `quantize=8` to `train` to fine-tune a pretrained checkpoint, then export it as usual:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n.pt")
        model.train(
            data="coco.yaml",
            quantize=8,
            epochs=5,
            batch=64,
            optimizer="AdamW",
            lr0=0.00001,
            lrf=0.1,
            warmup_epochs=0.5,
            warmup_bias_lr=0.0,
            cos_lr=True,
            mosaic=0.0,
        )
        model.export(format="engine", quantize=8)  # ranges travel with the checkpoint, no calibration data needed
        ```

    === "CLI"

        ```bash
        yolo train model=yolo26n.pt data=coco.yaml quantize=8 epochs=5 batch=64 optimizer=AdamW lr0=0.00001 lrf=0.1 warmup_epochs=0.5 warmup_bias_lr=0.0 cos_lr=True mosaic=0
        yolo export model=runs/detect/train/weights/best.pt format=engine quantize=8
        ```

Use a small learning rate when fine-tuning a pretrained checkpoint. QAT can initially reduce accuracy, and its benefit over post-training quantization depends on the model, dataset, and training budget. Validate the exported model against both the original checkpoint and a post-training quantized export; fake-quantization scores during training do not establish deployment accuracy.

How much QAT is worth depends on how well the export backend's own calibration handles the model. The values below are mAP<sub>50-95</sub> on COCO val2017, measured with TensorRT 10.16 engines at `imgsz=640` and batch 1, where each QAT checkpoint was trained with `epochs=20 patience=3` and the default `warmup_bias_lr=0.1`:

| Model     | FP32 engine | PTQ INT8 engine | QAT INT8 engine |
| --------- | ----------- | --------------- | --------------- |
| `yolo26n` | 0.4032      | 0.3934          | 0.3935          |
| `yolo26s` | 0.4794      | 0.4412          | 0.4711          |
| `yolo26m` | 0.5269      | 0.4696          | 0.5137          |
| `yolo26l` | 0.5440      | 0.4889          | 0.5307          |
| `yolo26x` | 0.5701      | 0.5138          | 0.5527          |

QAT costs 0.008 to 0.017 mAP<sub>50-95</sub> against FP32 across the range, while post-training quantization costs 0.010 on `yolo26n` and 0.038 to 0.057 on the larger models. So QAT buys almost nothing on the smallest model, where calibration already works well, and 0.030 to 0.044 on the rest. Expect different figures on another dataset, export format, or TensorRT version, and measure your own.

QAT models require `compile=False`; ModelOpt's quantized modules do not support `torch.compile`.

The head's output layers, the bare convolutions and linears outside its `Conv` blocks, are deliberately left in float to limit INT8 accuracy loss; TensorRT enables FP16 mixed precision for its unquantized layers. QAT runs through [NVIDIA TensorRT Model Optimizer](https://github.com/NVIDIA/TensorRT-Model-Optimizer), installed automatically on first use, and the resulting checkpoint needs it installed to load. Those ranges travel with the checkpoint and `onnx` and `engine` exports emit them as Q/DQ nodes; other formats read calibration instead and reject a QAT checkpoint.

## What's Next

Find your deployment target's integration guide — [ONNX](../integrations/onnx.md), [TensorRT](../integrations/tensorrt.md), [CoreML](../integrations/coreml.md), and more are on the [full integrations list](../integrations/index.md) — for how to run the exported model.

## FAQ

### How do I verify an ONNX export?

Load the file from the [export directory](#where-exported-models-are-saved) with `YOLO("yolo26n.onnx")`. Run the same image through the original and exported models using matching `imgsz`, `rect=False`, and confidence thresholds. Compare class scores and coordinates, then validate both models on the same split. See the [ONNX guide](../integrations/onnx.md).

### When should I use TensorRT?

Consider [TensorRT](../integrations/tensorrt.md) for an NVIDIA deployment. Measure latency and memory usage after warmup, and compare the engine's validation metrics with the original checkpoint before choosing a precision.

### How do I enable INT8 quantization when exporting my YOLO26 model?

INT8 quantization compresses the model and speeds up inference, especially on edge devices. Enable it with `quantize=8`:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n.pt")  # Load a model
        model.export(format="onnx", quantize=8, data="coco8.yaml")
        ```

    === "CLI"

        ```bash
        yolo export model=yolo26n.pt format=onnx quantize=8 data=coco8.yaml # export ONNX model with INT8 quantization
        ```

INT8 quantization can be applied to formats such as [ONNX](../integrations/onnx.md), [TensorRT](../integrations/tensorrt.md), [OpenVINO](../integrations/openvino.md), [CoreML](../integrations/coreml.md), [Rockchip RKNN](../integrations/rockchip-rknn.md), [D-Robotics RDK](../integrations/rdk.md), and [AMD Xilinx](../integrations/xilinx.md). For optimal quantization results, provide a representative [dataset](../datasets/index.md) using the `data` parameter. See [Quantization Options](#quantization-options) for accepted `quantize` values and supported formats.

### Why is dynamic input size important when exporting models?

Use `dynamic=True` if the [ONNX](../integrations/onnx.md) or [TensorRT](../integrations/tensorrt.md) model must accept several input shapes. For a fixed camera pipeline, start with a fixed input size and benchmark both options on the target device.

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n.pt")
        model.export(format="onnx", dynamic=True)
        ```

    === "CLI"

        ```bash
        yolo export model=yolo26n.pt format=onnx dynamic=True
        ```

Dynamic input sizing is particularly useful for applications where input dimensions may vary, such as video processing or when handling images from different sources.

A dynamic export loaded with `YOLO()` predicts and validates at its export `imgsz` (the longer side of a non-square export), as a PyTorch model uses its training `imgsz`. Pass `imgsz` to run it at another size.

### Why do exported model predictions differ from PyTorch on non-square images?

PyTorch models and dynamic exports use [minimum-rectangle padding](../modes/predict.md#fixed-shape-vs-minimum-rectangle-rect) by default, while static exports pad to the full `imgsz`, so detections near the confidence threshold can differ. Use `rect=False` for native inference to match a static export, or export with `dynamic=True` where supported.

### What are the key export arguments to consider for optimizing model performance?

These export arguments have the most impact on model performance:

- **`format:`** The target format for the exported model (e.g., `onnx`, `torchscript`, `saved_model`).
- **`imgsz:`** Desired image size for the model input (e.g., `640` or `(height, width)`).
- **`quantize:`** Quantization precision, such as `8`/`"int8"`, `16`/`"fp16"`, `32`/`"fp32"`, or the mixed weight/activation schemes `"w8a16"` and `"w8a32"` (LiteRT dynamic INT8) on supported formats. See [Quantization Options](#quantization-options).
- **`dynamic:`** Accepts variable input sizes on formats that support dynamic shapes, such as ONNX, OpenVINO, and TensorRT.
- **`nms:`** Selects raw outputs for external NMS (`None`; YOLO26 keeps its NMS-free head on Axelera), embedded NMS (`True`), or the NMS-free head (`False`).
- **`device:`** Device used to trace the model during export, such as `cpu` or `0` for the first CUDA GPU; FP16 TorchScript and ExportedProgram exports require a GPU.

For deployment on specific hardware platforms, consider using specialized export formats like [TensorRT](../integrations/tensorrt.md) for NVIDIA GPUs, [CoreML](../integrations/coreml.md) for Apple devices, or [Edge TPU](../integrations/edge-tpu.md) for Google Coral devices.

### What do the output tensors represent in exported YOLO models?

When you export a YOLO model to formats like ONNX or TensorRT, the output tensor structure depends on the model task. Understanding these outputs is important for custom inference implementations.

For **YOLO26 detection models** (e.g., `yolo26n.pt`) exported with `nms=False`, supported formats produce NMS-free output shaped like `(batch_size, max_detections, 6)` with `[x1, y1, x2, y2, confidence, class_id]` values. With the default `max_det=1000`, this is commonly `(batch_size, 1000, 6)`. Some constrained formats automatically fall back to the traditional output layout when end-to-end operators are unsupported.

By default (`nms=None`), detection models including YOLO26 export raw one-to-many predictions (YOLO26 keeps its NMS-free head on [Axelera](../integrations/axelera.md#supported-tasks)). The output is typically a single tensor shaped like `(batch_size, 4 + num_classes, num_predictions)` where the channels represent box coordinates plus per-class scores, and `num_predictions` depends on the export input resolution (and can be dynamic). The [End-to-End Detection guide](../guides/end2end-detection.md) covers which formats keep the end-to-end output.

For **segmentation models** (e.g., `yolo26n-seg.pt`), you'll typically get two outputs: the first tensor shaped like `(batch_size, 4 + num_classes + mask_dim, num_predictions)` (boxes, class scores, and mask coefficients), and the second tensor shaped like `(batch_size, mask_dim, proto_h, proto_w)` containing mask prototypes used with the coefficients to generate instance masks. Sizes depend on the export input resolution (and can be dynamic).

For **pose models** (e.g., `yolo26n-pose.pt`), the output tensor is typically shaped like `(batch_size, 4 + num_classes + keypoint_dims, num_predictions)`, where `keypoint_dims` depends on the pose specification (e.g., number of keypoints and whether confidence is included), and `num_predictions` depends on the export input resolution (and can be dynamic).

The examples in the [ONNX inference examples](https://github.com/ultralytics/ultralytics/tree/main/examples) demonstrate how to process these outputs for each model type.

### Is there an official Ultralytics C++ inference API?

Ultralytics does not currently provide a dedicated C++ inference API for YOLO models. For C++ deployments, export the
model to a runtime format such as [ONNX](../integrations/onnx.md), [TensorRT](../integrations/tensorrt.md),
[TorchScript](../integrations/torchscript.md), or [MNN](../integrations/mnn.md), then load the exported artifact with
that runtime's native C++ API.

For example, export a detection model with `yolo export model=yolo26n.pt format=onnx` and run the `.onnx` file with
ONNX Runtime C++, or export with `format=engine` and run the TensorRT engine from a TensorRT C++ application. When you
use custom C++ post-processing, match the output tensor layout for your task and export settings; default YOLO26 detection
exports return raw prediction tensors that require external NMS. Export with `nms=False` for NMS-free detections shaped
`(batch, max_det, 6)`, or `nms=True` to embed NMS in supported formats.

### Why is `output0` FP32 when exporting quantized models with `nms=False`?

When exporting with `quantize=16` (FP16) or `quantize=8` (INT8), most tensors are converted to lower precision to reduce model size and improve performance. However, when `nms=False` is enabled, post-processing (including class indices) is embedded directly in the exported graph.

The `output0` tensor contains class indices, which are internally represented as floating-point values. FP16 cannot reliably represent integer values above 2048 due to its limited mantissa precision. To avoid potential precision loss or incorrect class IDs, `output0` is intentionally kept in FP32.

If full FP16 outputs are required, export with `nms=None` on a GPU and perform post-processing externally. FP16 ONNX exports on CPU keep FP32 inputs and outputs regardless, converting only the internal graph.

### What license do I need to ship an exported Ultralytics YOLO model?

If you ship an exported YOLO26 model in a closed-source product, such as a [LiteRT export in an Android app](../integrations/litert.md) or an [NCNN export on an edge device](../integrations/ncnn.md), you need an Ultralytics Enterprise License. This applies unless you hold rights to use Ultralytics YOLO under a separate agreement with Ultralytics or one of its authorized licensees. The AGPL-3.0 route means open-sourcing your entire project under AGPL-3.0. [Request an Enterprise License](https://www.ultralytics.com/license#license-form) or use the [license checker for exported models](https://www.ultralytics.com/license#license-qualification-survey) to confirm which license you need.
