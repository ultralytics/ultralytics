---
title: Benchmark YOLO Inference Speed, Accuracy and Model Size
comments: true
description: Benchmark Ultralytics YOLO26 speed and accuracy across ONNX, TensorRT, OpenVINO, CoreML, and other export formats with one Python call or CLI command.
keywords: model benchmarking, YOLO26, Ultralytics, performance evaluation, export formats, ONNX, TensorRT, OpenVINO, CoreML, TensorFlow, optimization, mAP50-95, inference time
---

# Model Benchmarking with Ultralytics YOLO

## Introduction

Benchmark mode exports a model and evaluates each selected format. Use it to compare inference time, the [task metric](#key-metrics-in-benchmark-mode), and file size on the device that will run your application.

## Benchmark Visualization

<benchmark-chart></benchmark-chart>

## Set up a fair comparison

Start with a small checkpoint such as [YOLO26n](https://platform.ultralytics.com/ultralytics/yolo26/yolo26n). Use the same weights, dataset split, image size, batch size, precision, and hardware for every run. Compare only successful rows. If a format fails, check its [runtime requirements](#export-formats) before interpreting the table.

See the [published YOLO26 device benchmarks](../guides/model-deployment-options.md#published-yolo26-device-benchmarks) for hardware-specific measurements. The [YOLO27 results](../models/yolo27.md#performance-metrics) are preliminary and use different hardware.

### Key Metrics in Benchmark Mode

Read the [benchmark walkthrough](https://www.ultralytics.com/blog/how-to-benchmark-ultralytics-yolo-models-like-yolo11) for a worked comparison.

- **[mAP<sub>50-95</sub>](https://www.ultralytics.com/glossary/mean-average-precision-map):** For [object detection](https://www.ultralytics.com/glossary/object-detection), instance segmentation, pose estimation, and OBB.
- **mIoU:** For [semantic segmentation](https://www.ultralytics.com/glossary/semantic-segmentation).
- **δ<sub>1</sub>:** For [depth estimation](https://www.ultralytics.com/glossary/depth-estimation).
- **accuracy_top1:** For [image classification](https://www.ultralytics.com/glossary/image-classification), or **mAP** for [multi-label](../tasks/classify.md#multi-label-classification) data.
- **Inference Time:** Time taken for each image in milliseconds.

A lower inference time means the model processes each image faster. Measure decoding, preprocessing, postprocessing, and network transfers separately if your application has an end-to-end latency target.

## Usage Examples

!!! tip "Recommended install"

    Install Ultralytics with export dependencies before benchmarking to avoid missing packages.

    ```bash
    pip install "ultralytics[export]"
    ```

Start with ONNX and COCO8 on CPU to check your setup. Set `device=0` to use the first CUDA GPU. Omit `format` to test all supported formats. Use a representative validation set for deployment decisions.

!!! example

    === "Python"

        ```python
        from ultralytics.utils.benchmarks import benchmark

        benchmark(model="yolo26n.pt", data="coco8.yaml", imgsz=640, format="onnx", device="cpu")
        ```

    === "CLI"

        ```bash
        yolo benchmark model=yolo26n.pt data=coco8.yaml imgsz=640 format=onnx device=cpu
        ```

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/UF7pYdLSMng"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> Benchmark Ultralytics YOLO26 Models | How to Compare Model Performance on Different Hardware?
</p>

## Arguments

Arguments such as `model`, `data`, `imgsz`, `quantize`, `device`, `verbose`, and `format` let you tailor benchmarks to your needs and compare the performance of different export formats.

| Key        | Default Value | Description                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| ---------- | ------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `model`    | `None`        | Specifies the path to the model file. Accepts both `.pt` and `.yaml` formats, e.g., `"yolo26n.pt"` for pretrained models or configuration files.                                                                                                                                                                                                                                                                                                                                                                        |
| `data`     | `None`        | Path to the dataset YAML for benchmarking, typically including paths and settings for [validation data](https://www.ultralytics.com/glossary/validation-data). Example: `"coco8.yaml"`. Classification instead takes a dataset directory or a built-in dataset name (e.g., `imagenet10`), or a detection dataset YAML for [multi-label](../tasks/classify.md#multi-label-classification) models.                                                                                                                        |
| `imgsz`    | `640`         | The input image size for the model. Must be a single integer for square images (e.g., `640`); `benchmark()` only supports square image sizes.                                                                                                                                                                                                                                                                                                                                                                           |
| `quantize` | `None`        | Requested precision: `16` (FP16) or `8` (INT8; PTQ schemes need calibration `data`/`fraction`, weight-only ones do not); `32`/unset is FP32 where the format supports it — a format that cannot export FP32 rejects an explicit `32` or falls back to the precision it requires. The native PyTorch row is not exported: only `16` affects it, selecting FP16 inference off CPU; otherwise, it runs in FP32. Each format then runs inference at its own runtime precision. Replaces the deprecated `half`/`int8` flags. |
| `device`   | `None`        | Defines the computation device for benchmarking, such as `"cpu"` or `"cuda:0"`; unset uses the first available GPU, else CPU. With `format="openvino"` or `"litert"`, `"xpu"` and `"npu"` select the Intel GPU and NPU; see [inference devices](predict.md#inference-devices).                                                                                                                                                                                                                                          |
| `verbose`  | `False`       | If `True` or a float, benchmark failures (other than assertions) raise instead of logging an error; a float such as `0.25` also asserts every successful format's metric exceeds that floor.                                                                                                                                                                                                                                                                                                                            |
| `eps`      | `0.001`       | Small epsilon (milliseconds) added to the per-image inference time before converting it to FPS, preventing division by zero. Standalone `benchmark()` only; rarely changed.                                                                                                                                                                                                                                                                                                                                             |
| `format`   | `''`          | Benchmarks only the specified export format (e.g., `format=onnx`). Leave it blank to test every supported format automatically.                                                                                                                                                                                                                                                                                                                                                                                         |

In Python, `benchmark()` returns an Ultralytics `Polars` table. Use `table[0]` for the first row or `table["FPS"]` for the FPS column. To use the third-party Polars API, install Polars and call `polars.DataFrame(table)`.

!!! note "Standalone `benchmark()` function defaults"

    The standalone `benchmark()` function (`from ultralytics.utils.benchmarks import benchmark`) uses its own signature defaults instead of the table values above, notably `model="yolo26n.pt"`, `imgsz=160`, and `device="cpu"`; pass `imgsz` and `device` explicitly to match the `yolo benchmark` CLI.

## Export Formats

Set `format` to benchmark one runtime, such as [ONNX Runtime](../integrations/onnx.md), [OpenVINO](../integrations/openvino.md), or [TensorRT](../integrations/tensorrt.md). Omit it to try the supported formats for your model and environment.

{% include "macros/export-table.md" %}

After you choose a runtime, [export the model](export.md) and test it on the target device. For a hosted model, [monitor request latency](../platform/deploy/monitoring.md) separately from the inference time reported by Benchmark.

[![Ultralytics Platform lifecycle: annotate with SAM smart annotation, train on cloud GPUs, and deploy across global regions, with integration partner logos](https://cdn.ul.run/i/fd142d7f9060567b827d8416040733a8.avif)](https://platform.ultralytics.com)

## FAQ

### How do I measure energy per frame?

Benchmark mode reports inference time. To measure energy, record average system power in watts and end-to-end video throughput in frames per second (FPS) over the same interval. Divide watts by FPS to get joules per frame. For example, a device drawing 16 W at 15.94 FPS uses about 1.00 J per frame.

[Tables 4 and 6 of a Scientific Reports study](https://doi.org/10.1038/s41598-026-46453-6) report these YOLOv8l results at 640 × 640. The last column uses the rounded power and throughput figures. Each frame can contain several detections, so energy per detected object also depends on the scene.

| Device         | Runtime            |   FPS | Average system power (W) | Energy (J/frame) |
| -------------- | ------------------ | ----: | -----------------------: | ---------------: |
| Raspberry Pi 5 | NCNN               |  1.47 |                     9.99 |             6.80 |
| Raspberry Pi 5 | MNN                |  0.94 |                     7.62 |             8.11 |
| Raspberry Pi 5 | MNN (int8)         |  0.95 |                     7.65 |             8.05 |
| Jetson Orin NX | TensorRT (float32) | 10.46 |                    20.39 |             1.95 |
| Jetson Orin NX | TensorRT (int8)    | 15.94 |                    16.00 |             1.00 |
| Jetson Orin NX | MNN                |  1.70 |                    16.03 |             9.43 |

In this comparison, NCNN used less energy per frame than MNN on the Raspberry Pi 5 (6.80 vs. 8.11 J), despite drawing more watts. On the Jetson Orin NX, TensorRT INT8 used about half the energy per frame of TensorRT FP32 (1.00 vs. 1.95 J). At one million frames that is about 0.28 vs. 0.54 kWh. Multiply kWh by the local grid's emissions per kWh to estimate electricity-related emissions.

Measure your own model, input size, camera pipeline and device power mode before sizing a deployment. For an always-on camera fleet, daily energy in kWh equals average watts per device × device count × 24 ÷ 1,000. Count shared processors once and include cameras separately if the meter excludes them.

### How do I benchmark my YOLO26 model's performance using Ultralytics?

Ultralytics YOLO26 offers a Benchmark mode to assess your model's performance across different export formats. This mode reports key metrics such as mean Average Precision (mAP<sub>50-95</sub>), [accuracy](https://www.ultralytics.com/glossary/accuracy), and inference time in milliseconds. To run benchmarks, you can use either Python or CLI commands. For example, to benchmark on a GPU:

!!! example

    === "Python"

        ```python
        from ultralytics.utils.benchmarks import benchmark

        # Benchmark on GPU
        benchmark(model="yolo26n.pt", data="coco8.yaml", imgsz=640, device=0)
        ```

    === "CLI"

        ```bash
        yolo benchmark model=yolo26n.pt data='coco8.yaml' imgsz=640 device=0
        ```

For more details on benchmark arguments, visit the [Arguments](#arguments) section.

### How do I choose between two successful exports?

Set a minimum acceptable validation score and a maximum latency for your application. Compare the rows that meet both limits. If memory is tight, measure peak runtime memory on the device as well as file size.

### Why does measured FPS differ from the benchmark?

The inference time measures the model step. A live pipeline may also wait for camera frames, decode video, draw annotations, or write results. Time the entire pipeline under the same load before estimating throughput.

### How can I benchmark an external tracking kernel?

For a local research comparison, run a compiled kernel on the same boxes as the NumPy implementation. This example uses Nytro 3.1.0 to build an optional CPU extension outside the Ultralytics package. Its `area` function takes two flat float32 arrays of xyxy coordinates, a writable flat float32 output buffer, and the two box counts. It writes pairwise intersection areas in row-major order.

Save this compiler input as `_nytro_area.py` in an empty working directory. The type names and decorators belong to the compiler's input language.

```text
@verified
def area(a: Slice[f32], b: Slice[f32], out: MutSlice[f32], m: i64, n: i64) -> i64:
    requires(m >= 1)
    requires(m <= 4096)
    requires(n >= 1)
    requires(n <= 4096)
    requires(len(a) == m * 4)
    requires(len(b) == n * 4)
    requires(len(out) == m * n)
    requires(finite(a))
    requires(finite(b))
    ensures(result == m)
    for i in range(0, m):
        for j in range(0, n):
            left: f32 = max(a[i * 4], b[j * 4])
            top: f32 = max(a[i * 4 + 1], b[j * 4 + 1])
            right: f32 = min(a[i * 4 + 2], b[j * 4 + 2])
            bottom: f32 = min(a[i * 4 + 3], b[j * 4 + 3])
            out[i * n + j] = max(right - left, 0.0) * max(bottom - top, 0.0)
    return m
```

With Nytro, a C compiler, Python headers and Z3 installed, build and verify the extension locally.

```bash
nytro build _nytro_area.py --backend c --out-dir .
nytro-check _nytro_area.pyrcert --pyvir _nytro_area.pyvir --smt _nytro_area.smt2 --smt-solver z3 --require-external
```

Run the following Python code in the same directory. Each sample includes output allocation and 100 calls. The equality check compares all 90,000 results before timing the extension.

```python
from statistics import median
from timeit import repeat

import numpy as np

from ultralytics.utils.metrics import _box_intersection

rng = np.random.default_rng(42)
a, b = rng.random((2, 300, 4), dtype=np.float32)
a[:, 2:] += a[:, :2]
b[:, 2:] += b[:, :2]
reference = _box_intersection(a, b)
print("NumPy (ms)", median(repeat(lambda: _box_intersection(a, b), number=100, repeat=5)) * 1000 / 100)


def compiled():
    from _nytro_area import area

    out = np.empty((len(a), len(b)), dtype=np.float32)
    area(a.ravel(), b.ravel(), out.ravel(), len(a), len(b))
    return out


np.testing.assert_array_equal(compiled(), reference)
print("Compiled (ms)", median(repeat(compiled, number=100, repeat=5)) * 1000 / 100)
```

Run the NumPy portion independently on a standard installation. Keep the extension in a separate research environment and review the compiler's terms before sharing or deploying artifacts. The private helper can change between releases. Record the Ultralytics revision, compiler version and device alongside timings. To measure the effect on tracking, replay identical saved detections through both implementations and compare track IDs and coordinates on each frame.

### What arguments can I use to fine-tune my YOLO26 benchmarks?

When running benchmarks, several arguments can be customized to suit specific needs:

- **model:** Path to the model file (e.g., "yolo26n.pt").
- **data:** Path to the dataset YAML (e.g., `"coco8.yaml"`); classification instead takes a dataset directory or a built-in dataset name (e.g., `imagenet10`), or a detection dataset YAML for multi-label models.
- **imgsz:** The square input image size as a single integer, such as `640`. Benchmark mode uses the same square image size across PyTorch and exported formats for fair comparison.
- **quantize:** Requested precision: `16` for FP16, `8` for INT8 (useful for edge devices); `32`/unset is FP32 where the format supports it — a format that cannot export FP32 rejects an explicit `32` or falls back to the precision it requires. The native PyTorch row is not exported: only `16` affects it, selecting FP16 inference off CPU; otherwise, it runs in FP32. Each format then runs inference at its own runtime precision.
- **device:** Specify the computation device (e.g., "cpu", "cuda:0"), or "xpu" and "npu" for the Intel GPU and NPU with `format="openvino"` or `"litert"`.
- **verbose:** Raise on benchmark failures instead of logging them; pass a float to also require each format's metric to exceed that floor.

For a full list of arguments, refer to the [Arguments](#arguments) section.
