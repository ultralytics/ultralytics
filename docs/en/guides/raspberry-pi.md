---
title: Raspberry Pi Setup Guide for YOLO
comments: true
description: Deploy Ultralytics YOLO26 on Raspberry Pi 4 and 5 with install steps, ExecuTorch export for fast inference, camera setup, and benchmarks across eight formats.
keywords: Ultralytics, YOLO26, Raspberry Pi, setup, guide, benchmarks, computer vision, object detection, ExecuTorch, NCNN, Docker, camera modules
---

# Quick Start Guide: Raspberry Pi with Ultralytics YOLO26

[Raspberry Pi](https://www.raspberrypi.com/) is a small, affordable computer that runs [Ultralytics YOLO26](../models/yolo26.md) for real-time [object detection](https://www.ultralytics.com/glossary/object-detection) at the [edge](https://www.ultralytics.com/glossary/edge-ai) — no GPU required. This guide walks you through deploying YOLO26 on Raspberry Pi 4 and 5: flashing the OS, installing Ultralytics, exporting to [ExecuTorch](../integrations/executorch.md) for fast [inference](../modes/predict.md) on ARM, and running predictions on a live camera feed. It also includes performance benchmarks across eight export formats so you can pick the best speed and [accuracy](https://www.ultralytics.com/glossary/accuracy) trade-off for your hardware.

Jump to [setting up Ultralytics](#set-up-ultralytics), [exporting to ExecuTorch and running inference](#use-executorch-on-raspberry-pi-5), [benchmarks](#raspberry-pi-5-yolo26-benchmarks), or [camera inference](#use-raspberry-pi-camera).

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/yul4gq_LrOI"
    title="Introducing Raspberry Pi 5" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> Raspberry Pi 5 updates and improvements.
</p>

!!! note

    This guide has been tested with Raspberry Pi 4 and Raspberry Pi 5 running the latest [Raspberry Pi OS Bookworm (Debian 12)](https://www.raspberrypi.com/software/operating-systems/). Using this guide for older Raspberry Pi devices such as the Raspberry Pi 3 is expected to work as long as the same Raspberry Pi OS Bookworm is installed.

## What is Raspberry Pi?

Raspberry Pi is a small, affordable, single-board computer. It has become popular for a wide range of projects and applications, from hobbyist home automation to industrial uses. [Raspberry Pi boards](https://www.ultralytics.com/partners/raspberry-pi) are capable of running a variety of operating systems, and they offer GPIO (General Purpose Input/Output) pins that allow for easy integration with sensors, actuators, and other hardware components. They come in different models with varying specifications, but they all share the same basic design philosophy of being low-cost, compact, and versatile.

## Raspberry Pi Series Comparison

|                   | Raspberry Pi 3                         | Raspberry Pi 4                         | Raspberry Pi 5                         |
| ----------------- | -------------------------------------- | -------------------------------------- | -------------------------------------- |
| CPU               | Broadcom BCM2837, Cortex-A53 64Bit SoC | Broadcom BCM2711, Cortex-A72 64Bit SoC | Broadcom BCM2712, Cortex-A76 64Bit SoC |
| CPU Max Frequency | 1.4GHz                                 | 1.8GHz                                 | 2.4GHz                                 |
| GPU               | VideoCore IV                           | VideoCore VI                           | VideoCore VII                          |
| GPU Max Frequency | 400MHz                                 | 500MHz                                 | 800MHz                                 |
| Memory            | 1GB LPDDR2 SDRAM                       | 1GB, 2GB, 4GB, 8GB LPDDR4-3200 SDRAM   | 2GB, 4GB, 8GB, 16GB LPDDR4X-4267 SDRAM |
| PCIe              | N/A                                    | N/A                                    | 1xPCIe 2.0 Interface                   |
| Max Power Draw    | 2.5A@5V                                | 3A@5V                                  | 5A@5V (PD enabled)                     |

## What is Raspberry Pi OS?

[Raspberry Pi OS](https://www.raspberrypi.com/software/) (formerly known as Raspbian) is a Unix-like operating system based on the Debian GNU/Linux distribution for the Raspberry Pi family of compact single-board computers distributed by the Raspberry Pi Foundation. Raspberry Pi OS is highly optimized for the Raspberry Pi with ARM CPUs and uses a lightweight desktop environment that runs on Wayland by default on Raspberry Pi 4 and 5. Raspberry Pi OS is under active development, with an emphasis on improving the stability and performance of as many Debian packages as possible on Raspberry Pi.

## Flash Raspberry Pi OS to Raspberry Pi

The first thing to do after getting your hands on a Raspberry Pi is to flash a micro-SD card with Raspberry Pi OS, insert it into the device, and boot into the OS. Follow the detailed [Getting Started Documentation by Raspberry Pi](https://www.raspberrypi.com/documentation/computers/getting-started.html) to prepare your device for first use.

## Set Up Ultralytics

You can set up the Ultralytics package on Raspberry Pi in two ways for your next [Computer Vision](https://www.ultralytics.com/glossary/computer-vision-cv) project:

- [Start with Docker](#start-with-docker)
- [Start without Docker](#start-without-docker)

### Start with Docker

The fastest way to get started with Ultralytics YOLO26 on Raspberry Pi is to run with a pre-built Docker image for Raspberry Pi.

Run the command below to pull the Docker container and run it on Raspberry Pi. This is based on the official [Python](https://hub.docker.com/_/python) `3.13-slim` image, which runs Python 3.13 on the latest Debian release.

```bash
t=ultralytics/ultralytics:latest-arm64
sudo docker pull $t && sudo docker run -it --ipc=host $t
```

The Docker image already includes Ultralytics, so you can go straight to [exporting your model to ExecuTorch](#use-executorch-on-raspberry-pi-5).

### Start without Docker

#### Install Ultralytics Package

Here we will install the Ultralytics package on the Raspberry Pi. Export dependencies for formats such as [NCNN](../integrations/ncnn.md) are installed automatically the first time you export a [PyTorch](https://www.ultralytics.com/glossary/pytorch) model, so only the base package is needed here.

1. Update packages list, install pip and upgrade to latest

    ```bash
    sudo apt update
    sudo apt install python3-pip -y
    pip install -U pip
    ```

2. Install `ultralytics` pip package

    ```bash
    pip install ultralytics
    ```

3. Reboot the device

    ```bash
    sudo reboot
    ```

## Use ExecuTorch on Raspberry Pi 5

On a Raspberry Pi 5, [export](../modes/export.md) your model to [ExecuTorch](../integrations/executorch.md) with `quantize=16`. It then runs in FP16, which is about 2x faster than FP32 in the [Raspberry Pi 5 benchmarks](#raspberry-pi-5-yolo26-benchmarks) at nearly the same mAP<sub>50-95</sub>.

Convert your [YOLO26n](https://platform.ultralytics.com/ultralytics/yolo26/yolo26n) PyTorch model to ExecuTorch, then run inference with the exported model:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a YOLO26n PyTorch model
        model = YOLO("yolo26n.pt")

        # Export the model to ExecuTorch format at FP16
        model.export(format="executorch", quantize=16)  # creates 'yolo26n_executorch_model'

        # Load the exported ExecuTorch model
        executorch_model = YOLO("yolo26n_executorch_model")

        # Run inference
        results = executorch_model("https://ultralytics.com/images/bus.jpg")
        ```

    === "CLI"

        ```bash
        # Export a YOLO26n PyTorch model to ExecuTorch format at FP16
        yolo export model=yolo26n.pt format=executorch quantize=16 # creates 'yolo26n_executorch_model'

        # Run inference with the exported model
        yolo predict model='yolo26n_executorch_model' source='https://ultralytics.com/images/bus.jpg'
        ```

!!! tip "Other fast formats on a Raspberry Pi 5"

    [NCNN](#use-ncnn-on-raspberry-pi-4) runs at about the same speed. [LiteRT](../integrations/litert.md) at INT8 is faster than both, but it has a lower mAP<sub>50-95</sub> and cannot be exported on the Raspberry Pi.

!!! tip "Arm Runtime for YOLO26n"

    Arm maintains an [open-source runtime](https://github.com/arm/Optimized-Runtimes/tree/main/yolo26-raspberry-pi-5) built for YOLO26n detection on the Raspberry Pi 5. Arm reports 36.60 ms per image at an image size of 640, compared with 67.20 ms for NCNN in the same test, at a similar mAP<sub>50-95</sub>. The runtime is separate from the Ultralytics export formats. To run it, follow [Arm's learning path](https://learn.arm.com/learning-paths/embedded-and-microcontrollers/yolo26-arm-runtime/).

## Use NCNN on Raspberry Pi 4

On a Raspberry Pi 4, use [NCNN](../integrations/ncnn.md), which is slightly faster there than ExecuTorch. The Raspberry Pi 4 CPU does not support FP16 arithmetic, so FP16 models run in FP32 and are not faster. The same steps work on a Raspberry Pi 5, where NCNN runs in FP16 by default (see [Precision](../integrations/ncnn.md#precision)). On both boards, adding `quantize=16` to the export halves the file size. Convert your [YOLO26n](https://platform.ultralytics.com/ultralytics/yolo26/yolo26n) PyTorch model to NCNN, then run inference with the exported model:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a YOLO26n PyTorch model
        model = YOLO("yolo26n.pt")

        # Export the model to NCNN format
        model.export(format="ncnn")  # creates 'yolo26n_ncnn_model'

        # Load the exported NCNN model
        ncnn_model = YOLO("yolo26n_ncnn_model")

        # Run inference
        results = ncnn_model("https://ultralytics.com/images/bus.jpg")
        ```

    === "CLI"

        ```bash
        # Export a YOLO26n PyTorch model to NCNN format
        yolo export model=yolo26n.pt format=ncnn # creates 'yolo26n_ncnn_model'

        # Run inference with the exported model
        yolo predict model='yolo26n_ncnn_model' source='https://ultralytics.com/images/bus.jpg'
        ```

!!! tip

    For more details about supported export options, see the [model deployment options guide](model-deployment-options.md).

## YOLO26 Performance Improvements over YOLO11

YOLO26 is specifically designed to run on hardware-constrained devices such as the Raspberry Pi 5. Compared to YOLO11n, YOLO26n achieves a ~15% increase in FPS (6.79 → 7.79) while also delivering higher [mAP](https://www.ultralytics.com/glossary/mean-average-precision-map) (40.1 vs 39.5) at 640 input size with ONNX-exported models on the Raspberry Pi 5. The table and chart below showcase this comparison.

<figure style="text-align: center;">
    <img width="800" src="https://cdn.ul.run/i/b2c28f4a5cfa8bc9cb64ce4d7daabaa8.avif" alt="YOLO26 benchmarks on RPi 5">
    <figcaption style="font-style: italic; color: gray;">Benchmarked with Ultralytics 8.4.14</figcaption>
</figure>

!!! tip "Performance"

    === "YOLO26 (ONNX)"

        | Model   | mAP<sub>50-95</sub>(B) | Inference time (ms/im) |
        | ------- | ---------------------- | ---------------------- |
        | YOLO26n | 40.1                   | 128.42                 |
        | YOLO26s | 47.8                   | 352.84                 |
        | YOLO26m | 52.5                   | 993.78                 |
        | YOLO26l | 54.4                   | 1259.46                |
        | YOLO26x | 56.9                   | 2636.26                |

    === "YOLO11 (ONNX)"

        | Model   | mAP<sub>50-95</sub>(B) | Inference time (ms/im) |
        | ------- | ---------------------- | ---------------------- |
        | YOLO11n | 39.5                   | 147.20                 |
        | YOLO11s | 47.0                   | 366.83                 |
        | YOLO11m | 51.5                   | 997.46                 |
        | YOLO11l | 53.4                   | 1274.95                |
        | YOLO11x | 54.7                   | 2646.76                |

    Benchmarked with Ultralytics 8.4.14.

## Raspberry Pi 5 YOLO26 Benchmarks

YOLO26 [benchmarks](../modes/benchmark.md) were run by the Ultralytics team on eight different model formats measuring speed and accuracy: PyTorch, TorchScript, ONNX, OpenVINO, LiteRT, MNN, NCNN, ExecuTorch. Benchmarks were run on a Raspberry Pi 5 with FP32 exports, plus INT8 for LiteRT and FP16 for NCNN and ExecuTorch, at the default input image size of 640.

For a separate YOLOv8l study on Raspberry Pi 5, see [measured power and energy per frame](../modes/benchmark.md#how-do-i-measure-energy-per-frame).

### Comparison Chart

Only YOLO26n and YOLO26s are included because larger model sizes run too slowly on Raspberry Pi to be practical.

<figure style="text-align: center;">
    <img width="800" src="https://cdn.ul.run/i/d0d153a0f460c43d90f6ccfe8d3ea215.avif" alt="YOLO26 benchmarks on RPi 5">
    <figcaption style="font-style: italic; color: gray;">Benchmarked with Ultralytics 8.4.239</figcaption>
</figure>

### Detailed Comparison Table

The table below shows the benchmark results for two different models (YOLO26n, YOLO26s) across eight different formats (PyTorch, TorchScript, ONNX, OpenVINO, LiteRT, MNN, NCNN, ExecuTorch), running on a Raspberry Pi 5, giving the status, size, mAP<sub>50-95</sub>(B) metric, and inference time for each combination.

!!! tip "Performance"

    === "YOLO26n"

        | Format            | Status | Size on disk (MB) | mAP<sub>50-95</sub>(B) | Inference time (ms/im) |
        | ----------------- | ------ | ----------------- | ---------------------- | ---------------------- |
        | PyTorch           | ✅     | 5.3               | 0.4805                 | 357.77                 |
        | TorchScript       | ✅     | 9.8               | 0.4805                 | 345.91                 |
        | ONNX              | ✅     | 9.5               | 0.4805                 | 123.24                 |
        | OpenVINO          | ✅     | 9.6               | 0.4805                 | 93.31                  |
        | LiteRT (FP32)     | ✅     | 9.5               | 0.4805                 | 116.60                 |
        | LiteRT (INT8)     | ✅     | 2.9               | 0.4615                 | 55.69                  |
        | MNN               | ✅     | 9.4               | 0.4800                 | 91.31                  |
        | NCNN (FP32)       | ✅     | 9.3               | 0.4805                 | 142.71                 |
        | NCNN (FP16)       | ✅     | 4.8               | 0.4787                 | 64.96                  |
        | ExecuTorch (FP32) | ✅     | 9.4               | 0.4805                 | 126.08                 |
        | ExecuTorch (FP16) | ✅     | 9.4               | 0.4804                 | 64.60                  |

    === "YOLO26s"

        | Format            | Status | Size on disk (MB) | mAP<sub>50-95</sub>(B) | Inference time (ms/im) |
        | ----------------- | ------ | ----------------- | ---------------------- | ---------------------- |
        | PyTorch           | ✅     | 19.5              | 0.5701                 | 1042.28                |
        | TorchScript       | ✅     | 36.8              | 0.5701                 | 1031.16                |
        | ONNX              | ✅     | 36.5              | 0.5701                 | 341.80                 |
        | OpenVINO          | ✅     | 36.7              | 0.5701                 | 266.36                 |
        | LiteRT (FP32)     | ✅     | 36.5              | 0.5701                 | 344.09                 |
        | LiteRT (INT8)     | ✅     | 9.9               | 0.5540                 | 128.03                 |
        | MNN               | ✅     | 36.4              | 0.5716                 | 237.11                 |
        | NCNN (FP32)       | ✅     | 36.3              | 0.5701                 | 344.32                 |
        | NCNN (FP16)       | ✅     | 18.3              | 0.5701                 | 163.42                 |
        | ExecuTorch (FP32) | ✅     | 36.4              | 0.5701                 | 345.30                 |
        | ExecuTorch (FP16) | ✅     | 36.4              | 0.5682                 | 162.56                 |

    Benchmarked with Ultralytics 8.4.239

    !!! note

        Inference time does not include pre/post-processing. NCNN (FP32) was measured with `use_fp16_packed`, `use_fp16_storage`, and `use_fp16_arithmetic` set to `False` in the [ncnn package](../integrations/ncnn.md#run-with-the-ncnn-package), which Ultralytics has no setting for. By default, NCNN runs FP32 exports in FP16 on the Raspberry Pi 5, at the same speed as NCNN (FP16).

### Reproduce Our Results

To reproduce the above Ultralytics benchmarks on all [export formats](../modes/export.md), run this code:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a YOLO26n PyTorch model
        model = YOLO("yolo26n.pt")

        # Benchmark YOLO26n speed and accuracy on the COCO128 dataset for all export formats
        results = model.benchmark(data="coco128.yaml", imgsz=640)
        ```

    === "CLI"

        ```bash
        # Benchmark YOLO26n speed and accuracy on the COCO128 dataset for all export formats
        yolo benchmark model=yolo26n.pt data=coco128.yaml imgsz=640
        ```

    The code above benchmarks FP32 exports. For the NCNN (FP16) and ExecuTorch (FP16) rows, set `quantize=16` with `format=ncnn` or `format=executorch`. The NCNN (FP32) rows also need the settings in the note above.

    Note that benchmarking results might vary based on the exact hardware and software configuration of a system, as well as the current workload of the system at the time the benchmarks are run. For the most reliable results, use a dataset with a large number of images, e.g., `data='coco.yaml'` (5000 val images).

!!! note "LiteRT export runs off-device"

    `format=litert` export (via `litert-torch`) is only supported on Linux x86_64 and macOS with Apple silicon, not on the Raspberry Pi itself. Export the `.tflite` model on one of these machines, copy it to the Raspberry Pi, and use the Pi for inference. For the LiteRT (INT8) rows, the models were exported with `quantize=8 data=coco.yaml fraction=1000`.

## Use Raspberry Pi Camera

Computer vision projects on Raspberry Pi often need real-time video feeds for inference. The onboard MIPI CSI connector on the Raspberry Pi allows you to connect official Raspberry Pi camera modules. In this guide, we have used a [Raspberry Pi Camera Module 3](https://www.raspberrypi.com/products/camera-module-3/) to grab the video feeds and perform inference using YOLO26 models.

!!! tip

    Learn more about the [different camera modules offered by Raspberry Pi](https://www.raspberrypi.com/documentation/accessories/camera.html) and also [how to get started with the Raspberry Pi camera modules](https://www.raspberrypi.com/documentation/computers/camera_software.html#introducing-the-raspberry-pi-cameras).

!!! note

    Raspberry Pi 5 uses smaller CSI connectors than the Raspberry Pi 4 (22-pin vs 15-pin), so you will need a [15-pin to 22-pin adapter cable](https://www.raspberrypi.com/products/camera-cable/) to connect to a Raspberry Pi Camera.

### Test the Camera

Execute the following [`rpicam-hello`](https://www.raspberrypi.com/documentation/computers/camera_software.html#rpicam-hello) command after connecting the camera to the Raspberry Pi. You should see a live video feed from the camera for about 5 seconds.

```bash
rpicam-hello
```

### Inference with Camera

There are two methods of using the Raspberry Pi Camera to run inference on YOLO26 models.

!!! example "Run inference with the Raspberry Pi camera"

    === "Method 1"

        Use `picamera2`, which comes pre-installed with Raspberry Pi OS, to access the camera and run inference on YOLO26 models.

        !!! example

            === "Python"

                ```python
                import cv2
                from picamera2 import Picamera2

                from ultralytics import YOLO

                # Initialize the Picamera2
                picam2 = Picamera2()
                picam2.preview_configuration.main.size = (1280, 720)
                picam2.preview_configuration.main.format = "RGB888"
                picam2.preview_configuration.align()
                picam2.configure("preview")
                picam2.start()

                # Load the YOLO26 model
                model = YOLO("yolo26n.pt")

                while True:
                    # Capture frame-by-frame
                    frame = picam2.capture_array()

                    # Run YOLO26 inference on the frame
                    results = model(frame)

                    # Visualize the results on the frame
                    annotated_frame = results[0].plot()

                    # Display the resulting frame
                    cv2.imshow("Camera", annotated_frame)

                    # Break the loop if 'q' is pressed
                    if cv2.waitKey(1) == ord("q"):
                        break

                # Release resources and close windows
                cv2.destroyAllWindows()
                ```

    === "Method 2"

        Start a TCP stream with [`rpicam-vid`](https://www.raspberrypi.com/documentation/computers/camera_software.html#rpicam-vid) from the connected camera, then use the stream URL as the [inference source](../modes/predict.md#inference-sources). Run the following command to start the TCP stream.

        ```bash
        rpicam-vid -n -t 0 --inline --listen -o tcp://127.0.0.1:8888
        ```

        !!! example

            === "Python"

                ```python
                from ultralytics import YOLO

                # Load a YOLO26n PyTorch model
                model = YOLO("yolo26n.pt")

                # Run inference
                results = model("tcp://127.0.0.1:8888")
                ```

            === "CLI"

                ```bash
                yolo predict model=yolo26n.pt source="tcp://127.0.0.1:8888"
                ```

## Best Practices when using Raspberry Pi

Follow these best practices to get maximum performance from YOLO26 on Raspberry Pi.

1. Use an SSD

    For continuous 24/7 operation, use an SSD for the system because an SD card may wear out or fail under continuous writes. With the onboard PCIe connector on the Raspberry Pi 5, you can connect SSDs using an adapter such as the [NVMe Base for Raspberry Pi 5](https://shop.pimoroni.com/products/nvme-base).

2. Flash without GUI

    When flashing Raspberry Pi OS, you can choose to not install the Desktop environment (Raspberry Pi OS Lite) and this can save a bit of RAM on the device, leaving more space for computer vision processing.

3. Overclock Raspberry Pi

    If you want a little boost in performance while running Ultralytics YOLO26 models on Raspberry Pi 5, you can overclock the CPU from its base 2.4GHz to 3.0GHz and the GPU from 800MHz to 1GHz. If the system becomes unstable or crashes, reduce the overclock values by 100MHz increments. Ensure proper cooling is in place, as overclocking increases heat generation and may lead to thermal throttling.

    a. Upgrade the software

    ```bash
    sudo apt update && sudo apt dist-upgrade
    ```

    b. Open to edit the configuration file

    ```bash
    sudo nano /boot/firmware/config.txt
    ```

    c. Add the following lines at the bottom

    ```bash
    arm_freq=3000
    gpu_freq=1000
    force_turbo=1
    ```

    d. Save and exit by pressing CTRL + X, then Y, and hit ENTER

    e. Reboot the Raspberry Pi

## Next Steps

You have successfully set up YOLO26 on your Raspberry Pi. To go further, explore [Predict mode](../modes/predict.md) for more inference options, [Export mode](../modes/export.md) for additional deployment formats, or the [NVIDIA Jetson guide](nvidia-jetson.md) if you need more compute at the edge. For the complete documentation, visit the [Ultralytics YOLO26 Docs](../index.md).

## Acknowledgments and Citations

This guide was initially created by Daan Eeltink for Kashmir World Foundation, an organization dedicated to the use of YOLO for the conservation of endangered species. We acknowledge their pioneering work and educational focus in the realm of object detection technologies.

For more information about Kashmir World Foundation's activities, you can visit their [website](https://www.kashmirworldfoundation.org/).

## FAQ

### How do I set up Ultralytics YOLO26 on a Raspberry Pi without using Docker?

To set up Ultralytics YOLO26 on a Raspberry Pi without Docker, follow these steps:

1. Update the package list and install `pip`:
    ```bash
    sudo apt update
    sudo apt install python3-pip -y
    pip install -U pip
    ```
2. Install the Ultralytics package:
    ```bash
    pip install ultralytics
    ```
3. Reboot the device to apply changes:
    ```bash
    sudo reboot
    ```

For detailed instructions, refer to the [Start without Docker](#start-without-docker) section.

### Which export format should I use for YOLO26 on Raspberry Pi?

On a Raspberry Pi 5, use ExecuTorch with `quantize=16`. It runs about 2x faster than ExecuTorch at FP32 and at about the same speed as NCNN at FP16 in the [benchmarks above](#raspberry-pi-5-yolo26-benchmarks). On a Raspberry Pi 4, use [NCNN](#use-ncnn-on-raspberry-pi-4), which is slightly faster there than ExecuTorch. FP16 does not speed up either format on that board, because its CPU does not support FP16 arithmetic.

### How can I convert a YOLO26 model to ExecuTorch format for use on Raspberry Pi 5?

You can convert a PyTorch YOLO26 model to ExecuTorch format using either Python or CLI commands:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a YOLO26n PyTorch model
        model = YOLO("yolo26n.pt")

        # Export the model to ExecuTorch format at FP16
        model.export(format="executorch", quantize=16)  # creates 'yolo26n_executorch_model'

        # Load the exported ExecuTorch model
        executorch_model = YOLO("yolo26n_executorch_model")

        # Run inference
        results = executorch_model("https://ultralytics.com/images/bus.jpg")
        ```

    === "CLI"

        ```bash
        # Export a YOLO26n PyTorch model to ExecuTorch format at FP16
        yolo export model=yolo26n.pt format=executorch quantize=16 # creates 'yolo26n_executorch_model'

        # Run inference with the exported model
        yolo predict model='yolo26n_executorch_model' source='https://ultralytics.com/images/bus.jpg'
        ```

For more details, see the [Use ExecuTorch on Raspberry Pi 5](#use-executorch-on-raspberry-pi-5) section.

### What are the hardware differences between Raspberry Pi 4 and Raspberry Pi 5 relevant to running YOLO26?

Key differences include:

- **CPU**: Raspberry Pi 4 uses Broadcom BCM2711, Cortex-A72 64-bit SoC, while Raspberry Pi 5 uses Broadcom BCM2712, Cortex-A76 64-bit SoC.
- **Max CPU Frequency**: Raspberry Pi 4 has a max frequency of 1.8GHz, whereas Raspberry Pi 5 reaches 2.4GHz.
- **Memory**: Raspberry Pi 4 offers up to 8GB of LPDDR4-3200 SDRAM, while Raspberry Pi 5 features LPDDR4X-4267 SDRAM, available in 2GB, 4GB, 8GB, and 16GB variants.

These enhancements contribute to better performance benchmarks for YOLO26 models on Raspberry Pi 5 compared to Raspberry Pi 4. Refer to the [Raspberry Pi Series Comparison](#raspberry-pi-series-comparison) table for more details.

### How can I set up a Raspberry Pi Camera Module to work with Ultralytics YOLO26?

There are two methods to set up a Raspberry Pi Camera for YOLO26 inference:

1. **Using `picamera2`**:

    ```python
    import cv2
    from picamera2 import Picamera2

    from ultralytics import YOLO

    picam2 = Picamera2()
    picam2.preview_configuration.main.size = (1280, 720)
    picam2.preview_configuration.main.format = "RGB888"
    picam2.preview_configuration.align()
    picam2.configure("preview")
    picam2.start()

    model = YOLO("yolo26n.pt")

    while True:
        frame = picam2.capture_array()
        results = model(frame)
        annotated_frame = results[0].plot()
        cv2.imshow("Camera", annotated_frame)

        if cv2.waitKey(1) == ord("q"):
            break

    cv2.destroyAllWindows()
    ```

2. **Using a TCP Stream**:

    ```bash
    rpicam-vid -n -t 0 --inline --listen -o tcp://127.0.0.1:8888
    ```

    ```python
    from ultralytics import YOLO

    model = YOLO("yolo26n.pt")
    results = model("tcp://127.0.0.1:8888")
    ```

For detailed setup instructions, visit the [Inference with Camera](#inference-with-camera) section.

### What license do I need to sell a Raspberry Pi product that runs Ultralytics YOLO?

If you turn a [Raspberry Pi camera setup](#inference-with-camera) into a product that runs YOLO26 and keep the project closed-source, you need an Ultralytics Enterprise License. This applies unless you hold rights to use Ultralytics YOLO under a separate agreement with Ultralytics or one of its authorized licensees. The AGPL-3.0 route means open-sourcing your entire project under AGPL-3.0. The [license checker for Raspberry Pi products](https://www.ultralytics.com/license#license-qualification-survey) recommends a license for your use case in a few questions.
