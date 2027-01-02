---
comments: true
description: Run Ultralytics YOLO26 on Intel Core Ultra CPUs, integrated GPUs, and NPUs with format=openvino and device=cpu, xpu, or npu, train on the GPU with PyTorch XPU, and compare measured FP32, FP16, and INT8 results.
keywords: YOLO26, Intel Core Ultra, Intel, Panther Lake, Lunar Lake, Meteor Lake, Intel NPU, Intel AI Boost, Intel Arc GPU, OpenVINO, PyTorch XPU, INT8, Ultralytics
---

# Ultralytics YOLO on Intel Core Ultra CPU, GPU, and NPU

Intel Core Ultra processors combine CPU cores, an integrated Intel GPU, and an Intel AI Boost [NPU](https://www.ultralytics.com/glossary/neural-processing-unit-npu) on one chip. Export an Ultralytics YOLO26 model once to [OpenVINO](openvino.md) (`format="openvino"`), Intel's inference toolkit, and run it on any of the three devices with the `device` argument. For training, PyTorch built for Intel GPUs runs `.pt` models on the integrated GPU with `device=xpu`.

## At a Glance

| Property    | Details                                                                                                                      |
| ----------- | ---------------------------------------------------------------------------------------------------------------------------- |
| `format`    | `openvino`, the [OpenVINO export](openvino.md)                                                                               |
| Devices     | `device=cpu` for the CPU, `device=xpu` for the integrated GPU, `device=npu` for the NPU                                      |
| NPU support | Lunar Lake (Core Ultra 200V) and Panther Lake (Core Ultra Series 3), see [NPU support](#npu-support-by-processor-generation) |
| Precision   | FP32 (default), FP16 (`quantize=16`), INT8 (`quantize=8` with calibration data)                                              |
| Drivers     | GPU compute runtime and NPU driver, see [Install the Drivers on Ubuntu](#install-the-drivers-on-ubuntu); none for the CPU    |
| Training    | `.pt` models on the integrated GPU with PyTorch built for Intel GPUs (`device=xpu`)                                          |

!!! tip "Export in the cloud"

    [Ultralytics Platform](../platform/train/models.md#export-model) can export a trained model to OpenVINO for you, so you do not need a local export environment.

## Quickstart

The commands in this section ran on an Intel Core Ultra X7 358H:

| Requirement               | Version                                                                                            |
| ------------------------- | -------------------------------------------------------------------------------------------------- |
| `ultralytics`             | 8.4.210 or newer for the `cpu`, `xpu`, and `npu` names with OpenVINO models; ran 8.4.244           |
| Operating system          | Ran Ubuntu 26.04.1 with Linux kernel 7.0; the driver steps below are for Ubuntu                    |
| `openvino`, `nncf`        | As listed on the [OpenVINO page](openvino.md#quickstart); ran `openvino` 2026.5.1 and `nncf` 3.5.0 |
| Intel GPU compute runtime | Ran 26.05.37020 from the Ubuntu archive                                                            |
| Intel NPU driver          | Ran 1.39.1                                                                                         |
| PyTorch for Intel GPUs    | For training only; ran 2.16.0+xpu                                                                  |

### Install the Drivers on Ubuntu

OpenVINO needs the Intel GPU compute runtime for `device=xpu` and the Intel NPU driver for `device=npu`; the CPU needs no driver. Ubuntu 26.04.1 with Linux kernel 7.0 already loads the GPU and NPU kernel drivers, so only the user-space packages are needed:

```bash
# Intel GPU: OpenCL and Level Zero compute runtime from the Ubuntu archive
sudo apt update
sudo apt install intel-opencl-icd libze1 libze-intel-gpu1 clinfo

# Intel NPU: user-space driver, compiler, and firmware from github.com/intel/linux-npu-driver
wget https://github.com/intel/linux-npu-driver/releases/download/v1.39.1/linux-npu-driver-v1.39.1.20261119-44517102376-ubuntu2604.tar.gz
tar -xf linux-npu-driver-v1.39.1.20261119-44517102376-ubuntu2604.tar.gz
sudo apt install ./intel-fw-npu_*.deb ./intel-level-zero-npu_*.deb ./intel-driver-compiler-npu_*.deb
```

For Ubuntu 24.04, whose archive has Intel GPU compute runtime 23.43, released before the Lunar Lake and Panther Lake GPUs, install the GPU runtime from Intel's [GPU configuration guide](https://docs.openvino.ai/2025/get-started/install-openvino/configurations/configurations-intel-gpu.html) instead of the `apt` command above, and download the `ubuntu2404` archive of the same [NPU driver release](https://github.com/intel/linux-npu-driver/releases) and follow the dependency steps of its release notes. For other systems, see the same GPU guide and Intel's [NPU configuration guide](https://docs.openvino.ai/2025/get-started/install-openvino/configurations/configurations-intel-npu.html). Your user must be in the `render` group to open `/dev/dri/renderD128` and `/dev/accel/accel0`: check with `groups`, and if `render` is missing, run `sudo usermod -aG render $USER` and log in again.

Install Ultralytics and OpenVINO, then check that OpenVINO finds all three devices:

```bash
pip install "ultralytics[export-openvino]"                            # Ultralytics, OpenVINO, and NNCF for INT8 export
python -c "import openvino as ov; print(ov.Core().available_devices)" # ['CPU', 'GPU', 'NPU']
```

### Choose a Device

Export once and pass `device` at validation or prediction time: `cpu` for the CPU, `xpu` for the integrated GPU, and `npu` for the NPU. For the fastest INT8 model on the NPU, add `device=npu` to the export (the [`device` export argument](openvino.md#export-arguments)), which selects symmetric INT8 activations, and pass a dataset YAML of your own images in `data` for [calibration](openvino.md#int8-quantization); the examples use COCO128.

!!! example "Export and run on the CPU, GPU, or NPU"

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n.pt")
        model.export(format="openvino")  # FP32: creates 'yolo26n_openvino_model/'
        model.export(format="openvino", quantize=8, data="coco128.yaml", device="npu")  # symmetric INT8, faster on the NPU

        ov_model = YOLO("yolo26n_openvino_model/")
        results = ov_model("https://ultralytics.com/images/bus.jpg", device="xpu")  # or "cpu", "npu"

        int8_model = YOLO("yolo26n_int8_openvino_model/")
        results = int8_model("https://ultralytics.com/images/bus.jpg", device="npu")
        ```

    === "CLI"

        ```bash
        yolo export model=yolo26n.pt format=openvino
        yolo export model=yolo26n.pt format=openvino quantize=8 data=coco128.yaml device=npu

        yolo predict model=yolo26n_openvino_model source='https://ultralytics.com/images/bus.jpg' device=xpu
        yolo predict model=yolo26n_int8_openvino_model source='https://ultralytics.com/images/bus.jpg' device=npu
        ```

With `device` unset, OpenVINO `AUTO` mode does not choose the NPU, so pass `device=npu`; the [OpenVINO Deploy section](openvino.md#deploy) maps every `device` value and describes how the NPU runs batches and image sizes.

Keep the default `nms` when you export for the NPU, see [Limitations and Troubleshooting](#limitations-and-troubleshooting).

## NPU Support by Processor Generation

The CPU of every Intel Core Ultra processor and the integrated GPU of every processor except F models, such as the Core Ultra 7 265KF, run OpenVINO models. The table shows which generations run YOLO26 on the NPU:

| Processors                                      | Codename     | YOLO26 on the NPU |
| ----------------------------------------------- | ------------ | ----------------- |
| Intel Core Ultra Series 3 (for example X7 358H) | Panther Lake | ✅                |
| Intel Core Ultra 200V (for example 258V)        | Lunar Lake   | ✅                |
| Intel Core Ultra 200H, 200U, 200HX, 200S        | Arrow Lake   | ❌                |
| Intel Core Ultra Series 1 (for example 155H)    | Meteor Lake  | ❌                |

YOLO26 is not supported on the NPUs of Meteor Lake and Arrow Lake processors; run it on their CPU or GPU.

## Train on the Intel GPU with PyTorch XPU

PyTorch built for Intel GPUs trains, validates, and predicts with `.pt` models on the integrated GPU. Install it in a separate environment from the default CUDA or CPU build of PyTorch:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/xpu
pip install ultralytics
python -c "import torch; print(torch.xpu.is_available(), torch.xpu.get_device_name(0))" # True and the GPU name
```

!!! example "Train on the Intel GPU"

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n.pt")
        results = model.train(data="coco8.yaml", epochs=100, imgsz=640, device="xpu")
        ```

    === "CLI"

        ```bash
        yolo detect train data=coco8.yaml model=yolo26n.pt epochs=100 imgsz=640 device=xpu
        ```

See [training on Intel GPUs](../modes/train.md#multi-gpu-training) for the `device` values.

## Benchmarks

### Intel Core Ultra X7 358H

The [Intel Core Ultra X7 358H](https://www.ultralytics.com/blog/accelerating-ultralytics-yolo26-with-openvino-on-intel-core-ultra-series-3-panther-lake) (Panther Lake) combines CPU cores, an integrated Intel Arc GPU, and an Intel AI Boost NPU. These tables compare the YOLO26 detection models in PyTorch and in OpenVINO FP32, FP16 (`quantize=16`), and INT8 (`quantize=8`) exports with the default `nms`, run with `device` set to `cpu`, `xpu`, or `npu` as in [Choose a Device](#choose-a-device).

=== "Latency"

    Milliseconds per image, lower is better. The fastest column for each model is in bold. The NPU INT8 column uses the model exported with `device=npu`.

    | Model   | PyTorch CPU | CPU FP32 | CPU FP16 | CPU INT8 | GPU FP32 | GPU FP16 | GPU INT8 | NPU FP32 | NPU FP16 | NPU INT8 |
    | ------- | ----------- | -------- | -------- | -------- | -------- | -------- | -------- | -------- | -------- | -------- |
    | YOLO26n | 19.42       | 18.79    | 18.63    | 7.67     | **1.98** | **1.98** | 2.09     | 3.13     | 3.08     | 2.77     |
    | YOLO26s | 56.55       | 35.45    | 34.89    | 15.35    | 2.95     | 2.92     | **2.45** | 4.21     | 4.23     | 3.44     |
    | YOLO26m | 162.57      | 107.23   | 105.14   | 35.42    | 6.18     | 6.19     | **3.67** | 8.31     | 8.37     | 5.16     |
    | YOLO26l | 203.67      | 136.27   | 133.71   | 46.50    | 6.97     | 6.95     | 6.88     | 10.36    | 10.36    | **6.00** |
    | YOLO26x | 438.24      | 283.35   | 278.48   | 88.42    | 12.08    | 12.10    | **8.59** | 20.68    | 20.65    | 10.22    |

=== "Accuracy"

    mAP<sup>val</sup> 50-95 on the 5,000 images of COCO val2017, higher is better. The NPU INT8 column uses the model exported with `device=npu`.

    | Model   | PyTorch CPU | CPU FP32 | CPU FP16 | CPU INT8 | GPU FP32 | GPU FP16 | GPU INT8 | NPU FP32 | NPU FP16 | NPU INT8 |
    | ------- | ----------- | -------- | -------- | -------- | -------- | -------- | -------- | -------- | -------- | -------- |
    | YOLO26n | 40.9        | 40.9     | 40.9     | 40.3     | 40.9     | 40.9     | 40.4     | 40.9     | 40.9     | 39.6     |
    | YOLO26s | 48.5        | 48.5     | 48.5     | 47.6     | 48.5     | 48.5     | 47.5     | 48.5     | 48.5     | 47.0     |
    | YOLO26m | 53.2        | 53.2     | 53.2     | 52.3     | 53.2     | 53.2     | 52.2     | 53.2     | 53.2     | 51.8     |
    | YOLO26l | 54.9        | 54.9     | 54.9     | 54.2     | 54.9     | 54.9     | 54.1     | 54.8     | 54.8     | 53.3     |
    | YOLO26x | 57.5        | 57.5     | 57.5     | 56.8     | 57.5     | 57.5     | 56.8     | 57.5     | 57.5     | 54.9     |

=== "Charts"

    Latency from the table above, milliseconds per image, lower is better. The CPU chart includes PyTorch; the GPU and NPU charts give its range in the subtitle.

    <p align="center"><img width="800" src="https://cdn.ul.run/i/3d3151fb525db4ca33864c0ac0ce7f7b.avif" alt="YOLO26 latency on the Intel Core Ultra X7 358H CPU with PyTorch and OpenVINO FP32, FP16, and INT8"></p>

    <p align="center"><img width="800" src="https://cdn.ul.run/i/96b980adfa98371f6b5f966feafbf9ac.avif" alt="YOLO26 latency on the Intel Core Ultra X7 358H integrated Arc GPU with OpenVINO FP32, FP16, and INT8"></p>

    <p align="center"><img width="800" src="https://cdn.ul.run/i/cbcbdd646262084d57cd1f886152bd15.avif" alt="YOLO26 latency on the Intel Core Ultra X7 358H AI Boost NPU with OpenVINO FP32, FP16, and INT8"></p>

On the Core Ultra X7 358H:

- **CPU**: INT8 ran 2.3 to 3.3 times faster than FP32 and 2.5 to 5.0 times faster than PyTorch. FP32 ran 1.4 to 1.6 times faster than PyTorch for YOLO26s to YOLO26x, and as fast as PyTorch for YOLO26n.
- **GPU**: the integrated GPU ran FP32 models 9.8 to 36.3 times faster than PyTorch on the CPU. INT8 ran 1.2 to 1.7 times faster than FP32 for YOLO26s, YOLO26m and YOLO26x, as fast as FP32 for YOLO26l, and 5% slower than FP32 for YOLO26n.
- **NPU**: FP32 models ran 6.2 to 21.2 times faster than PyTorch on the CPU. INT8 models exported with `device=npu` ran 1.1 to 2.1 times faster than FP32 and 1.4 to 1.8 times faster than the default INT8 export on the NPU.
- **GPU or NPU**: the GPU ran every FP32 model 1.3 to 1.8 times faster than the NPU, and every INT8 model faster except YOLO26l.
- **FP16** ran as fast as FP32 on every device, within 3%. OpenVINO computes FP32 and FP16 exports in FP16 on the Intel GPU and NPU by default, so the FP16 export mainly halves the file size.
- **Accuracy**: INT8 models lost 0.5 to 1.0 points of mAP50-95 against FP32 on the CPU and GPU. On the NPU, INT8 models exported with `device=npu` lost 1.3 to 2.6 points against FP32, 0.3 to 1.9 points more than the default INT8 export, which was slower than FP16 on the NPU for YOLO26n, YOLO26s and YOLO26m. For the highest accuracy on the NPU use FP16, and for the lowest latency INT8 exported with `device=npu`. FP16 matched FP32 within 0.1 points.
- **First inference**: each latency includes the first image, which on the GPU and the NPU took longer than the rest: FP32 YOLO26n took 8.7 ms for the first image on the GPU against 1.92 ms for the others, and 18.0 ms against 3.00 ms on the NPU. Loading and compiling the model come before the timed images and are not part of any latency here; see [managing first-inference latency](../guides/optimizing-openvino-latency-vs-throughput-modes.md#managing-first-inference-latency).

All numbers come from one Core Ultra X7 358H with Ubuntu 26.04.1 and Linux kernel 7.0 on AC power with the performance power profile, `ultralytics` 8.4.242, `openvino` 2026.5.1, `nncf` 3.5.0, PyTorch 2.15.0 (the CPU build, for the PyTorch column), Intel GPU compute runtime 26.05.37020, and Intel NPU driver 1.39.1. Each latency is the inference stage of `val` on the 128 images of COCO128 at batch size 1 and 640x640 (PyTorch with `rect=False`), measured in a new process after 180 seconds of idle cooldown, including the first inference, and is the median of three rounds. Between rounds, CPU and GPU results varied by up to 3% and individual NPU runs by up to 49%: in 5 of the 15 NPU cells one of the three runs was 19 to 49% slower than the fastest, which the median leaves out, and in the other 10 the runs stayed within 7%. INT8 models were calibrated on 591 COCO train2017 images (`split="train"`, `fraction=0.005`). Accuracy comes from a separate run on COCO val2017, since COCO128 is part of the training data. These latencies are not comparable with the [LiteRT Intel Core Ultra X7 358H](litert.md#intel-core-ultra-x7-358h) table, which times whole `predict()` calls on one image.

### Earlier Intel Core Ultra Processors

The Core Ultra 7 258V was measured earlier with `openvino` 2026.2.1 in [benchmark mode](../modes/benchmark.md) (`model.benchmark(data="coco128.yaml", format="openvino", device=...)`), with the default INT8 export on the NPU. Its accuracy is mAP50-95 on COCO128, and its `ultralytics`, operating system, and driver versions were not recorded, so compare it with the X7 358H only by trend.

??? abstract "Intel Core Ultra 7 258V (Lunar Lake)"

    === "Latency"

        Milliseconds per image, lower is better. The fastest column for each model is in bold.

        | Model   | PyTorch CPU | CPU FP32 | CPU FP16 | CPU INT8 | GPU FP32 | GPU FP16 | GPU INT8  | NPU FP32 | NPU FP16 | NPU INT8 |
        | ------- | ----------- | -------- | -------- | -------- | -------- | -------- | --------- | -------- | -------- | -------- |
        | YOLO26n | 27.33       | 16.84    | 16.73    | 8.62     | **3.33** | 3.34     | 3.46      | 23.71    | 23.70    | 23.96    |
        | YOLO26s | 60.20       | 54.71    | 54.45    | 20.19    | 4.66     | 4.65     | **3.99**  | 26.62    | 26.62    | 25.89    |
        | YOLO26m | 152.87      | 178.59   | 179.25   | 53.07    | 9.03     | 8.98     | **5.70**  | 32.94    | 33.01    | 30.95    |
        | YOLO26l | 201.57      | 238.15   | 233.70   | 67.73    | 11.32    | 11.36    | **7.45**  | 36.02    | 35.77    | 32.64    |
        | YOLO26x | 431.04      | 567.22   | 561.39   | 151.11   | 19.08    | 19.63    | **13.69** | 49.64    | 49.69    | 41.75    |

    === "Accuracy"

        mAP50-95 on COCO128, higher is better.

        | Model   | PyTorch CPU | CPU FP32 | CPU FP16 | CPU INT8 | GPU FP32 | GPU FP16 | GPU INT8 | NPU FP32 | NPU FP16 | NPU INT8 |
        | ------- | ----------- | -------- | -------- | -------- | -------- | -------- | -------- | -------- | -------- | -------- |
        | YOLO26n | 0.4765      | 0.4734   | 0.4771   | 0.4720   | 0.4764   | 0.4764   | 0.4634   | 0.4724   | 0.4760   | 0.4615   |
        | YOLO26s | 0.5703      | 0.5632   | 0.5630   | 0.5513   | 0.5616   | 0.5616   | 0.5462   | 0.5618   | 0.5616   | 0.5497   |
        | YOLO26m | 0.6196      | 0.6191   | 0.6180   | 0.6046   | 0.6168   | 0.6168   | 0.6055   | 0.6165   | 0.6165   | 0.6042   |
        | YOLO26l | 0.6215      | 0.6206   | 0.6210   | 0.5974   | 0.6203   | 0.6203   | 0.5938   | 0.6200   | 0.6198   | 0.6009   |
        | YOLO26x | 0.6512      | 0.6552   | 0.6552   | 0.6365   | 0.6568   | 0.6568   | 0.6385   | 0.6563   | 0.6563   | 0.6399   |

    === "Charts"

        <p align="center"><img width="800" src="https://cdn.ul.run/i/070db9675dfee5a2662aa09f0ba42c33.avif" alt="YOLO26 OpenVINO benchmarks on the Intel Core Ultra 7 258V Lunar Lake CPU"></p>

        <p align="center"><img width="800" src="https://cdn.ul.run/i/49405e2a81ee5cedcb04c0cb1751bed9.avif" alt="YOLO26 OpenVINO benchmarks on the Intel Core Ultra 7 258V integrated Arc GPU"></p>

        <p align="center"><img width="800" src="https://cdn.ul.run/i/ed172cc0d4eff0c333c3cdd584600c3d.avif" alt="YOLO26 OpenVINO benchmarks on the Intel Core Ultra 7 258V AI Boost NPU"></p>

## Limitations and Troubleshooting

- **`nms=True` and `nms=False` exports on the NPU**: on a Core Ultra X7 358H with `openvino` 2026.5.1 and NPU driver 1.39.1, detect, segment, pose, and OBB models exported with `nms=True` failed to compile on the NPU with `IE.Reshape doesn't support dynamic shapes` (OBB: `cannot compute output bounds dimension`), while the same files ran on the CPU. FP32 YOLO26n took 3.13 ms per image in `val` on the NPU with the default export, as in the [benchmarks](#benchmarks), and 52 ms with `nms=False`. With `nms=False`, the INT8 model exported with `device=npu` failed in `val` with `ZE_RESULT_ERROR_UNKNOWN`, and the INT8 model exported without `device=npu` returned wrong detections, at 0.19 mAP50-95 on COCO128 against 0.46 for the same model on the GPU. [DL Streamer](../guides/dlstreamer-intel.md) runs `nms=False` models through its own pipeline, which was not measured here. Leave `nms` unset when you export a model that Ultralytics runs on the NPU.
- **`ValueError: Invalid NPU 'device=npu'. Install 'torch_npu' at https://github.com/Ascend/pytorch`**: for a `.pt` model, `device=npu` selects a Huawei Ascend NPU, not the Intel NPU, see the [inference devices table](../modes/predict.md#inference-devices). Export to OpenVINO to run on the Intel NPU.

For other problems, see the [Common Issues guide](../guides/yolo-common-issues.md).

## Related Guides

- **[Intel OpenVINO](openvino.md)**: export arguments, INT8 calibration, output format, the OpenVINO Runtime API, and server CPU benchmarks.
- **[Intel DL Streamer](../guides/dlstreamer-intel.md)**: GStreamer video analytics pipelines with OpenVINO models on the CPU, GPU, and NPU.
- **[OpenVINO latency and throughput modes](../guides/optimizing-openvino-latency-vs-throughput-modes.md)**: serve one stream with the lowest latency or many with the highest throughput.
- **[LiteRT on Intel hardware](litert.md#intel-gpu-and-npu-inference)**: run `.tflite` exports on the Intel GPU and NPU through the LiteRT Intel OpenVINO plugin.

## About Intel Core Ultra

[Intel Core Ultra](https://www.intel.com/content/www/us/en/products/details/processors/core-ultra.html) is Intel's processor family for laptops and desktops; most models combine CPU cores, an integrated Intel GPU, and an Intel AI Boost NPU on one chip. [OpenVINO](https://docs.openvino.ai/) is Intel's toolkit that compiles and runs models on all three.

## FAQ

### Which Intel NPUs run YOLO26?

Ultralytics YOLO26 runs on the NPUs of Intel Core Ultra 200V (Lunar Lake) and Intel Core Ultra Series 3 (Panther Lake) processors, see [NPU support by processor generation](#npu-support-by-processor-generation).

### Should I run YOLO26 on the Intel GPU or the NPU?

Ultralytics YOLO26 runs with the lowest latency on the Intel GPU for most models: on the Core Ultra X7 358H in the [benchmarks](#benchmarks), FP32 YOLO26n took 1.98 ms per image on the GPU and 3.13 ms on the NPU, and YOLO26x 12.08 ms and 20.68 ms. Start with FP16 on the GPU, which needs no calibration, keeps FP32 accuracy and speed, and halves the file size; INT8 on the GPU is faster for YOLO26s, YOLO26m and YOLO26x, such as YOLO26m at 3.67 ms against 6.19 ms for 1.0 points of mAP50-95. Use the NPU when the GPU is busy with other work, such as rendering or video decoding, and INT8 on the CPU when no GPU or NPU is available.

### Can I train YOLO26 on an Intel GPU?

Yes, Ultralytics YOLO26 trains on the integrated Intel GPU with PyTorch built for Intel GPUs and `device=xpu`, as shown in [Train on the Intel GPU with PyTorch XPU](#train-on-the-intel-gpu-with-pytorch-xpu). Training on the NPU is not supported.
