---
title: YOLO26 on Jetson DeepStream & TensorRT
comments: true
description: Deploy Ultralytics YOLO26 on NVIDIA Jetson with the DeepStream SDK and TensorRT, covering ONNX export, INT8 calibration, multi-stream setup, and benchmarks.
keywords: Ultralytics, YOLO26, NVIDIA Jetson, JetPack, AI deployment, embedded systems, deep learning, TensorRT, DeepStream SDK, computer vision
---

# Ultralytics YOLO26 on NVIDIA Jetson using DeepStream SDK and TensorRT

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/hvGqrVT2wPg"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> How to use Ultralytics YOLO26 models with NVIDIA Deepstream on Jetson Orin NX 🚀
</p>

This guide walks through deploying Ultralytics YOLO26 on [NVIDIA Jetson](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/) devices using DeepStream SDK and TensorRT. Here we use [TensorRT](../integrations/tensorrt.md) to maximize the inference performance on the Jetson platform.

This guide walks through [DeepStream configuration for YOLO26](#deepstream-configuration-for-yolo26), [INT8 calibration](#int8-calibration), [multi-stream setup](#multistream-setup), and [benchmark results](#benchmark-results).

<img width="1024" src="https://cdn.ul.run/i/e1a3abefffbe04f2b32bb08d151e9e62.avif" alt="NVIDIA DeepStream SDK on Jetson platform">

!!! note

    This guide has been tested with [NVIDIA Jetson Orin Nano Super Developer Kit](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/nano-super-developer-kit) running JetPack release of [JP6.1](https://developer.nvidia.com/embedded/jetpack-sdk-61),
    [Seeed Studio reComputer J4012](https://www.seeedstudio.com/reComputer-J4012-p-5586.html) which is based on NVIDIA Jetson Orin NX 16GB running JetPack release of [JP5.1.3](https://developer.nvidia.com/embedded/jetpack-sdk-513) and [Seeed Studio reComputer J1020 v2](https://www.seeedstudio.com/reComputer-J1020-v2-p-5498.html) which is based on NVIDIA Jetson Nano 4GB running JetPack release of [JP4.6.4](https://developer.nvidia.com/jetpack-sdk-464). It is expected to work across all the NVIDIA Jetson hardware lineup including latest and legacy.

## What is NVIDIA DeepStream?

[NVIDIA's DeepStream SDK](https://developer.nvidia.com/deepstream-sdk) is a complete streaming analytics toolkit based on GStreamer for AI-based multi-sensor processing, video, audio, and image understanding. It's ideal for vision AI developers, software partners, startups, and OEMs building IVA (Intelligent Video Analytics) apps and services. You can create stream-processing pipelines that incorporate [neural networks](https://www.ultralytics.com/glossary/neural-network-nn) and other complex processing tasks like tracking, video encoding/decoding, and video rendering. These pipelines enable real-time analytics on video, image, and sensor data. DeepStream's multi-platform support gives you a faster, easier way to develop vision AI applications and services on-premise, at the edge, and in the cloud.

## Prerequisites

Before you start to follow this guide:

- Visit our documentation, [Quick Start Guide: NVIDIA Jetson with Ultralytics YOLO26](nvidia-jetson.md) to set up your NVIDIA Jetson device with Ultralytics YOLO26
- Install [DeepStream SDK](https://developer.nvidia.com/deepstream-getting-started) according to the JetPack version
    - For JetPack 4.6.4, install [DeepStream 6.0.1](https://archive.docs.nvidia.com/metropolis/deepstream/6.0.1/dev-guide/text/DS_Quickstart.html)
    - For JetPack 5.1.3, install [DeepStream 6.3](https://archive.docs.nvidia.com/metropolis/deepstream/6.3/dev-guide/text/DS_Quickstart.html)
    - For JetPack 6.1, install [DeepStream 7.1](https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_Overview.html)
    - For JetPack 7.1, install [DeepStream 9.0](https://docs.nvidia.com/metropolis/deepstream/9.0/text/DS_Overview.html)

!!! tip

    In this guide we have used the Debian package method of installing DeepStream SDK to the Jetson device. You can also visit the [DeepStream SDK on Jetson (Archived)](https://developer.nvidia.com/embedded/deepstream-on-jetson-downloads-archived) to access legacy versions of DeepStream.

## DeepStream Configuration for YOLO26

Here we are using [marcoslucianops/DeepStream-Yolo](https://github.com/marcoslucianops/DeepStream-Yolo) GitHub repository which includes NVIDIA DeepStream SDK support for YOLO models. We appreciate the contributions of marcoslucianops.

1.  Install Ultralytics with necessary dependencies

    ```bash
    pip install ultralytics onnx onnxslim
    ```

2.  Clone the DeepStream-Yolo repository

    ```bash
    cd ~
    git clone https://github.com/marcoslucianops/DeepStream-Yolo
    ```

3.  Download an Ultralytics YOLO26 detection model (.pt) of your choice from the [YOLO26 project](https://platform.ultralytics.com/ultralytics/yolo26). Here we use [yolo26s.pt](https://platform.ultralytics.com/ultralytics/yolo26/yolo26s).

    ```bash
    wget https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.pt
    ```

    !!! note

        You can also use a [custom-trained YOLO26 model](../modes/train.md).

4.  Convert the model to ONNX and write the `labels.txt` file DeepStream reads the class names from

    ```python
    from ultralytics import YOLO

    model = YOLO("yolo26s.pt")
    model.export(format="onnx", nms=False, agnostic_nms=True)  # creates 'yolo26s.onnx'
    with open("labels.txt", "w") as f:
        f.write("\n".join(model.names.values()))
    ```

    !!! note "Export arguments"

        `nms=False` exports the NMS-free head, and `agnostic_nms=True` keeps a single class per detection so that `cluster-mode=4` (no clustering) in the DeepStream config does not draw a box twice. Add `imgsz=1280` to change the inference size (default: 640), `batch=4` for a batch size of 4 (the exported batch is static, so it must match `batch-size` in the DeepStream config), and `opset=12` for TensorRT 8.2 or older (DeepStream 6.0.1 and earlier). See the [export arguments](../modes/export.md#arguments) for the full list.

5.  Copy the generated `.onnx` model file and `labels.txt` file to the `DeepStream-Yolo` folder

    ```bash
    cp yolo26s.onnx labels.txt ~/DeepStream-Yolo
    cd ~/DeepStream-Yolo
    ```

6.  Set the CUDA version according to the JetPack version installed

    For JetPack 4.6.4:

    ```bash
    export CUDA_VER=10.2
    ```

    For JetPack 5.1.3:

    ```bash
    export CUDA_VER=11.4
    ```

    For JetPack 6.1:

    ```bash
    export CUDA_VER=12.6
    ```

    For JetPack 7.1:

    ```bash
    export CUDA_VER=13.0
    ```

7.  Compile the library

    ```bash
    make -C nvdsinfer_custom_impl_Yolo clean && make -C nvdsinfer_custom_impl_Yolo
    ```

8.  Edit the `config_infer_primary_yolo26.txt` file according to your model (for YOLO26s with 80 classes)

    ```bash
    [property]
    ...
    onnx-file=yolo26s.onnx
    ...
    num-detected-classes=80
    ...
    parse-bbox-func-name=NvDsInferParseYolo
    ...
    ```

    !!! note "YOLO26 accuracy settings"

        YOLO26 resizes the input with center padding and runs without NMS. For the best [accuracy](https://www.ultralytics.com/glossary/accuracy), add the following to the `[property]` section of `config_infer_primary_yolo26.txt`:

        ```bash
        [property]
        ...
        maintain-aspect-ratio=1
        symmetric-padding=1
        cluster-mode=4
        ...
        ```

9.  Edit the `deepstream_app_config` file

    ```bash
    ...
    [primary-gie]
    ...
    config-file=config_infer_primary_yolo26.txt
    ```

10. You can also change the video source in `deepstream_app_config` file. Here, a default video file is loaded

    ```bash
    ...
    [source0]
    ...
    uri=file:///opt/nvidia/deepstream/deepstream/samples/streams/sample_1080p_h264.mp4
    ```

### Run Inference

```bash
deepstream-app -c deepstream_app_config.txt
```

!!! note

    Generating the TensorRT engine file can take a long time before inference starts.

<div align=center><img width=1000 src="https://cdn.ul.run/i/42c8bde3499593b9dea44594eacfccda.avif" alt="YOLO26 object detection running in NVIDIA DeepStream on Jetson"></div>

!!! tip

    To convert the model to FP16 precision, set `model-engine-file=model_b1_gpu0_fp16.engine` and `network-mode=2` inside `config_infer_primary_yolo26.txt`

## INT8 Calibration

To use [INT8 precision](https://www.ultralytics.com/glossary/model-quantization) for inference, follow these steps:

!!! note

    Currently INT8 does not work with TensorRT 10.x. This section of the guide has been tested with TensorRT 8.x which is expected to work.

1.  Set `OPENCV` environment variable

    ```bash
    export OPENCV=1
    ```

2.  Compile the library

    ```bash
    make -C nvdsinfer_custom_impl_Yolo clean && make -C nvdsinfer_custom_impl_Yolo
    ```

3.  For COCO dataset, download the [val2017](http://images.cocodataset.org/zips/val2017.zip), extract, and move to `DeepStream-Yolo` folder

4.  Make a new directory for calibration images

    ```bash
    mkdir calibration
    ```

5.  Run the following to select 1000 random images from COCO dataset to run calibration

    ```bash
    for jpg in $(ls -1 val2017/*.jpg | sort -R | head -1000); do
      cp ${jpg} calibration/
    done
    ```

    !!! note

        NVIDIA recommends at least 500 images to get good accuracy. In this example, 1000 images are chosen to get better accuracy (more images generally give more accuracy). You can set it from **head -1000**. For example, for 2000 images, **head -2000**. This process can take a long time.

6.  Create the `calibration.txt` file with all selected images

    ```bash
    realpath calibration/*jpg > calibration.txt
    ```

7.  Set environment variables

    ```bash
    export INT8_CALIB_IMG_PATH=calibration.txt
    export INT8_CALIB_BATCH_SIZE=1
    ```

    !!! note

        Higher `INT8_CALIB_BATCH_SIZE` values give more accurate and faster calibration. Set it according to your GPU memory.

8.  Update the `config_infer_primary_yolo26.txt` file

    From

    ```bash
    ...
    model-engine-file=model_b1_gpu0_fp32.engine
    #int8-calib-file=calib.table
    ...
    network-mode=0
    ...
    ```

    To

    ```bash
    ...
    model-engine-file=model_b1_gpu0_int8.engine
    int8-calib-file=calib.table
    ...
    network-mode=1
    ...
    ```

### Run INT8 Inference

Run the same command to build the INT8 engine and start inference:

```bash
deepstream-app -c deepstream_app_config.txt
```

## MultiStream Setup

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/BpSuXSUzEYY"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> How to Run Multi-Stream Inference with Ultralytics YOLO26 using NVIDIA DeepStream on Jetson Orin 🚀
</p>

To set up multiple streams under a single DeepStream application, make the following changes to the `deepstream_app_config.txt` file:

1. Change the rows and columns to build a grid display according to the number of streams you want to have. For example, for 4 streams, we can add 2 rows and 2 columns.

    ```bash
    [tiled-display]
    rows=2
    columns=2
    ```

2. Add a separate `[sourceN]` group for each stream, each with its own `uri` and `num-sources=1`.

    ```bash
    [source0]
    enable=1
    type=3
    uri=file:///path/to/video1.mp4
    num-sources=1

    [source1]
    enable=1
    type=3
    uri=file:///path/to/video2.mp4
    num-sources=1

    [source2]
    enable=1
    type=3
    uri=file:///path/to/video3.mp4
    num-sources=1

    [source3]
    enable=1
    type=3
    uri=file:///path/to/video4.mp4
    num-sources=1
    ```

### Run Multi-Stream Inference

Run the same command to launch all streams in the tiled display:

```bash
deepstream-app -c deepstream_app_config.txt
```

<div align=center><img width=1000 src="https://cdn.ul.run/i/05593b559056db5d9d9320800650c67e.avif" alt="DeepStream multi-camera streaming configuration"></div>

## Benchmark Results

The following [benchmarks](../modes/benchmark.md) summarize how YOLO11 models perform at different TensorRT precision levels with an input size of 640x640 on NVIDIA Jetson Orin NX 16GB. YOLO26 uses the same DeepStream export and inference workflow described above.

### Comparison Chart

<div align=center><img width=1000 src="https://cdn.ul.run/i/74e5a09c38eabbfb5514b1ee60caf698.avif" alt="NVIDIA Jetson DeepStream performance benchmarks"></div>

### Detailed Comparison Table

!!! tip "Performance"

    === "YOLO11n"

        | Format          | Status | Inference time (ms/im) |
        | --------------- | ------ | ---------------------- |
        | TensorRT (FP32) | ✅     | 8.64                   |
        | TensorRT (FP16) | ✅     | 5.27                   |
        | TensorRT (INT8) | ✅     | 4.54                   |

    === "YOLO11s"

        | Format          | Status | Inference time (ms/im) |
        | --------------- | ------ | ---------------------- |
        | TensorRT (FP32) | ✅     | 14.53                  |
        | TensorRT (FP16) | ✅     | 7.91                   |
        | TensorRT (INT8) | ✅     | 6.05                   |

    === "YOLO11m"

        | Format          | Status | Inference time (ms/im) |
        | --------------- | ------ | ---------------------- |
        | TensorRT (FP32) | ✅     | 32.05                  |
        | TensorRT (FP16) | ✅     | 15.55                  |
        | TensorRT (INT8) | ✅     | 10.43                  |

    === "YOLO11l"

        | Format          | Status | Inference time (ms/im) |
        | --------------- | ------ | ---------------------- |
        | TensorRT (FP32) | ✅     | 39.68                  |
        | TensorRT (FP16) | ✅     | 19.88                  |
        | TensorRT (INT8) | ✅     | 13.64                  |

    === "YOLO11x"

        | Format          | Status | Inference time (ms/im) |
        | --------------- | ------ | ---------------------- |
        | TensorRT (FP32) | ✅     | 80.65                  |
        | TensorRT (FP16) | ✅     | 39.06                  |
        | TensorRT (INT8) | ✅     | 22.83                  |

## Acknowledgments

This guide was initially created by our friends at Seeed Studio, Lakshantha and Elaine.

## FAQ

### How do I set up Ultralytics YOLO26 on an NVIDIA Jetson device?

To set up Ultralytics YOLO26 on an [NVIDIA Jetson](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/) device, you first need to install the [DeepStream SDK](https://developer.nvidia.com/deepstream-getting-started) compatible with your JetPack version. Follow the step-by-step guide in our [Quick Start Guide](nvidia-jetson.md) to configure your NVIDIA Jetson for YOLO26 deployment.

### What is the benefit of using TensorRT with YOLO26 on NVIDIA Jetson?

Using TensorRT with YOLO26 optimizes the model for inference, significantly reducing latency and improving throughput on NVIDIA Jetson devices. TensorRT provides high-performance, low-latency [deep learning](https://www.ultralytics.com/glossary/deep-learning-dl) inference through layer fusion, precision calibration, and kernel auto-tuning. This leads to faster and more efficient execution, particularly useful for real-time applications like video analytics and autonomous machines.

### Can I run Ultralytics YOLO26 with DeepStream SDK across different NVIDIA Jetson hardware?

Yes, the guide for deploying Ultralytics YOLO26 with the DeepStream SDK and TensorRT is compatible across the entire NVIDIA Jetson lineup. This includes devices like the Jetson Orin NX 16GB with [JetPack 5.1.3](https://developer.nvidia.com/embedded/jetpack-sdk-513) and the Jetson Nano 4GB with [JetPack 4.6.4](https://developer.nvidia.com/jetpack-sdk-464). Refer to the section [DeepStream Configuration for YOLO26](#deepstream-configuration-for-yolo26) for detailed steps.

### How can I convert a YOLO26 model to ONNX for DeepStream?

Export the model with the NMS-free head using the Ultralytics exporter, and write the `labels.txt` file DeepStream reads the class names from:

```python
from ultralytics import YOLO

model = YOLO("yolo26s.pt")
model.export(format="onnx", nms=False, agnostic_nms=True)  # creates 'yolo26s.onnx'
with open("labels.txt", "w") as f:
    f.write("\n".join(model.names.values()))
```

Add `opset=12` for TensorRT 8.2 or older (DeepStream 6.0.1 and earlier). For more details on model conversion, check out our [model export section](../modes/export.md).

### How do I run INT8 inference with YOLO26 on DeepStream?

To run INT8 inference, calibrate the model on a representative image set and switch the DeepStream config to INT8 mode. Download the COCO val2017 images, select around 1000 calibration images, set the `INT8_CALIB_IMG_PATH` and `INT8_CALIB_BATCH_SIZE` environment variables, then update `config_infer_primary_yolo26.txt` with `model-engine-file=model_b1_gpu0_int8.engine`, `int8-calib-file=calib.table`, and `network-mode=1`. See the [INT8 Calibration](#int8-calibration) section for the full steps. INT8 currently requires TensorRT 8.x.

### How do I run multiple camera streams with DeepStream on Jetson?

To process multiple streams in a single DeepStream application, edit the `deepstream_app_config.txt` file to add a tiled-display grid and list each source URI. Set the `rows` and `columns` under `[tiled-display]` to build the grid, add a separate `[sourceN]` group per stream with its own `uri` and `num-sources=1`, and adjust the grid to fit the number of streams. See the [MultiStream Setup](#multistream-setup) section for a complete example.

### What are the performance benchmarks for YOLO on NVIDIA Jetson Orin NX?

The performance of YOLO11 models on NVIDIA Jetson Orin NX 16GB varies based on TensorRT precision levels. For example, YOLO11s models achieve:

- **FP32 Precision**: 14.53 ms/im, 68.8 FPS
- **FP16 Precision**: 7.91 ms/im, 126 FPS
- **INT8 Precision**: 6.05 ms/im, 165 FPS

These results show how much FP16 and INT8 TensorRT engines speed up YOLO11 models on NVIDIA Jetson hardware.

### What license do I need to run Ultralytics YOLO in a production DeepStream pipeline?

If your Jetson runs Ultralytics YOLO across [multiple camera streams](#multistream-setup) for a commercial video analytics product or a private monitoring system, you need an Ultralytics Enterprise License unless you open-source your entire project under AGPL-3.0. This requirement does not apply if you hold rights to use Ultralytics YOLO under a separate agreement with Ultralytics or one of its authorized licensees. The [license checker for video analytics](https://www.ultralytics.com/license#license-qualification-survey) recommends a license for your use case in a few questions.
