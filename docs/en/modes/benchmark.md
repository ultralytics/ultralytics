---
comments: true
description: Benchmark Ultralytics YOLO26 speed and accuracy across ONNX, TensorRT, OpenVINO, CoreML, and other export formats with one Python call or CLI command.
keywords: model benchmarking, YOLO26, Ultralytics, performance evaluation, export formats, ONNX, TensorRT, OpenVINO, CoreML, TensorFlow, optimization, mAP50-95, inference time
---

# Model Benchmarking with Ultralytics YOLO

<img width="1024" src="https://cdn.ul.run/i/f874ab850f33f361d01a01e9a8c98655.avif" alt="Ultralytics YOLO ecosystem and integrations">

## Benchmark Visualization

<canvas id="modelComparisonChart" width="1024" height="400"></canvas>

## Introduction

Once your model is trained and validated, the next step is to [evaluate how it performs in deployment](https://www.ultralytics.com/blog/how-to-benchmark-ultralytics-yolo-models-like-yolo11). Benchmark mode in Ultralytics YOLO26 measures the speed and [accuracy](https://www.ultralytics.com/glossary/accuracy) of your model across a range of export formats. For results the Ultralytics team has already measured on NVIDIA Jetson, Raspberry Pi, NPUs, and phones, see the [published YOLO26 device benchmarks](../guides/model-deployment-options.md#published-yolo26-device-benchmarks).

See the [unreleased YOLO27 preview](../models/yolo27.md#performance-metrics) for preliminary speed benchmarks.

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

## Why Is Benchmarking Crucial?

- **Informed Decisions:** Gain insights into the trade-offs between speed and accuracy.
- **Resource Allocation:** Understand how different export formats perform on different hardware.
- **Optimization:** Learn which export format offers the best performance for your specific use case.
- **Cost Efficiency:** Make more efficient use of hardware resources based on benchmark results.

### Key Metrics in Benchmark Mode

- **[mAP<sub>50-95</sub>](https://www.ultralytics.com/glossary/mean-average-precision-map):** For [object detection](https://www.ultralytics.com/glossary/object-detection), instance segmentation, pose estimation, and OBB.
- **mIoU:** For [semantic segmentation](https://www.ultralytics.com/glossary/semantic-segmentation).
- **δ<sub>1</sub>:** For [depth estimation](https://www.ultralytics.com/glossary/depth-estimation).
- **accuracy_top1:** For [image classification](https://www.ultralytics.com/glossary/image-classification).
- **Inference Time:** Time taken for each image in milliseconds.

### Supported Export Formats

- **ONNX:** For optimal CPU performance
- **TensorRT:** For maximal GPU efficiency
- **OpenVINO:** For Intel hardware optimization
- **CoreML, TensorFlow SavedModel, and More:** For diverse deployment needs.

!!! tip

    * Export to ONNX or OpenVINO for up to 3x CPU speedup.
    * Export to TensorRT for up to 5x GPU speedup.

## Usage Examples

!!! tip "Recommended install"

    Install Ultralytics with export dependencies before benchmarking to avoid missing packages.

    ```bash
    pip install "ultralytics[export]"
    ```

Run [YOLO26n](https://platform.ultralytics.com/ultralytics/yolo26/yolo26n) benchmarks across all supported export formats (ONNX, TensorRT, etc.).

!!! example

    === "Python"

        ```python
        from ultralytics.utils.benchmarks import benchmark

        # Benchmark on GPU
        benchmark(model="yolo26n.pt", data="coco8.yaml", imgsz=640, device=0)

        # Benchmark specific export format
        benchmark(model="yolo26n.pt", data="coco8.yaml", imgsz=640, format="onnx")
        ```

    === "CLI"

        ```bash
        yolo benchmark model=yolo26n.pt data='coco8.yaml' imgsz=640 device=0

        # Benchmark specific export format
        yolo benchmark model=yolo26n.pt data='coco8.yaml' imgsz=640 format=onnx
        ```

## Arguments

Arguments such as `model`, `data`, `imgsz`, `quantize`, `device`, `verbose`, and `format` let you tailor benchmarks to your needs and compare the performance of different export formats.

| Key        | Default Value | Description                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| ---------- | ------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `model`    | `None`        | Specifies the path to the model file. Accepts both `.pt` and `.yaml` formats, e.g., `"yolo26n.pt"` for pretrained models or configuration files.                                                                                                                                                                                                                                                                                                                                                                        |
| `data`     | `None`        | Path to the dataset YAML for benchmarking, typically including paths and settings for [validation data](https://www.ultralytics.com/glossary/validation-data). Example: `"coco8.yaml"`. Classification instead takes a dataset directory or a built-in dataset name (e.g., `imagenet10`).                                                                                                                                                                                                                               |
| `imgsz`    | `640`         | The input image size for the model. Must be a single integer for square images (e.g., `640`); `benchmark()` only supports square image sizes.                                                                                                                                                                                                                                                                                                                                                                           |
| `quantize` | `None`        | Requested precision: `16` (FP16) or `8` (INT8; PTQ schemes need calibration `data`/`fraction`, weight-only ones do not); `32`/unset is FP32 where the format supports it — a format that cannot export FP32 rejects an explicit `32` or falls back to the precision it requires. The native PyTorch row is not exported: only `16` affects it, selecting FP16 inference off CPU; otherwise, it runs in FP32. Each format then runs inference at its own runtime precision. Replaces the deprecated `half`/`int8` flags. |
| `device`   | `None`        | Defines the computation device for benchmarking, such as `"cpu"` or `"cuda:0"`; unset uses the first available GPU, else CPU. With `format="openvino"` or `"litert"`, `"xpu"` and `"npu"` select the Intel GPU and NPU; see [inference devices](predict.md#inference-devices).                                                                                                                                                                                                                                          |
| `verbose`  | `False`       | If `True` or a float, benchmark failures (other than assertions) raise instead of logging an error; a float such as `0.25` also asserts every successful format's metric exceeds that floor.                                                                                                                                                                                                                                                                                                                            |
| `eps`      | `0.001`       | Small epsilon (milliseconds) added to the per-image inference time before converting it to FPS, preventing division by zero. Rarely changed.                                                                                                                                                                                                                                                                                                                                                                            |
| `format`   | `''`          | Benchmarks only the specified export format (e.g., `format=onnx`). Leave it blank to test every supported format automatically.                                                                                                                                                                                                                                                                                                                                                                                         |

!!! note "Standalone `benchmark()` function defaults"

    The standalone `benchmark()` function (`from ultralytics.utils.benchmarks import benchmark`) uses its own signature defaults instead of the table values above, notably `model="yolo26n.pt"`, `imgsz=160`, and `device="cpu"`; pass `imgsz` and `device` explicitly to match the `yolo benchmark` CLI.

## Export Formats

Benchmarks will attempt to run automatically on all possible export formats listed below. Alternatively, you can run benchmarks for a specific format by using the `format` argument, which accepts any of the formats mentioned below.

{% include "macros/export-table.md" %}

See full `export` details in the [Export](../modes/export.md) page.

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

Ultralytics YOLO26 offers a Benchmark mode to assess your model's performance across different export formats. This mode reports key metrics such as mean Average Precision (mAP<sub>50-95</sub>), accuracy, and inference time in milliseconds. To run benchmarks, you can use either Python or CLI commands. For example, to benchmark on a GPU:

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

### What are the benefits of exporting YOLO26 models to different formats?

Exporting YOLO26 models to different formats such as [ONNX](../integrations/onnx.md), [TensorRT](../integrations/tensorrt.md), and [OpenVINO](../integrations/openvino.md) allows you to optimize performance based on your deployment environment. For instance:

- **ONNX:** Provides up to 3x CPU speedup.
- **TensorRT:** Offers up to 5x GPU speedup.
- **OpenVINO:** Specifically optimized for Intel hardware.

These formats improve inference speed on their target hardware, making your models more efficient for various real-world applications. Visit the [Export](../modes/export.md) page for complete details.

### Why is benchmarking crucial in evaluating YOLO26 models?

Benchmarking your YOLO26 models is essential for several reasons:

- **Informed Decisions:** Understand the trade-offs between speed and accuracy.
- **Resource Allocation:** Gauge the performance across different hardware options.
- **Optimization:** Determine which export format offers the best performance for specific use cases.
- **Cost Efficiency:** Optimize hardware usage based on benchmark results.

Key metrics such as mAP<sub>50-95</sub>, Top-1 accuracy, and inference time help in making these evaluations. Refer to the [Key Metrics](#key-metrics-in-benchmark-mode) section for more information.

### Which export formats are supported by YOLO26, and what are their advantages?

YOLO26 supports a variety of export formats, each tailored for specific hardware and use cases:

- **ONNX:** Best for CPU performance.
- **TensorRT:** Ideal for GPU efficiency.
- **OpenVINO:** Optimized for Intel hardware.
- **CoreML and [TensorFlow](https://www.ultralytics.com/glossary/tensorflow):** CoreML for Apple devices; TensorFlow formats for mobile, web, and general ML deployment.

For a complete list of supported formats and their respective advantages, check out the [Supported Export Formats](#supported-export-formats) section.

### What arguments can I use to fine-tune my YOLO26 benchmarks?

When running benchmarks, several arguments can be customized to suit specific needs:

- **model:** Path to the model file (e.g., "yolo26n.pt").
- **data:** Path to the dataset YAML (e.g., `"coco8.yaml"`); classification instead takes a dataset directory or a built-in dataset name (e.g., `imagenet10`).
- **imgsz:** The square input image size as a single integer, such as `640`. Benchmark mode uses the same square image size across PyTorch and exported formats for fair comparison.
- **quantize:** Requested precision: `16` for FP16, `8` for INT8 (useful for edge devices); `32`/unset is FP32 where the format supports it — a format that cannot export FP32 rejects an explicit `32` or falls back to the precision it requires. The native PyTorch row is not exported: only `16` affects it, selecting FP16 inference off CPU; otherwise, it runs in FP32. Each format then runs inference at its own runtime precision.
- **device:** Specify the computation device (e.g., "cpu", "cuda:0"), or "xpu" and "npu" for the Intel GPU and NPU with `format="openvino"` or `"litert"`.
- **verbose:** Raise on benchmark failures instead of logging them; pass a float to also require each format's metric to exceed that floor.

For a full list of arguments, refer to the [Arguments](#arguments) section.
