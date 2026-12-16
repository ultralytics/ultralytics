---
title: AMD GPU Training and Inference with Ultralytics YOLO, ROCm and MIGraphX
comments: true
description: Train and deploy Ultralytics YOLO26 on AMD Instinct and Radeon GPUs with PyTorch ROCm training and ONNX Runtime MIGraphX inference for all tasks, with benchmarks.
keywords: AMD, ROCm, HIP, MIGraphX, MIGraphXExecutionProvider, onnxruntime-ep-migraphx, AMD GPU inference, AMD GPU training, Radeon, Instinct, Ryzen AI Max, Strix Halo, PyTorch ROCm, ONNX Runtime, AMD Docker, Ultralytics, YOLO, YOLO26, model deployment
---

# AMD GPU Training and Inference with Ultralytics YOLO, ROCm and MIGraphX

!!! warning "Linux x86_64 only"

    This guide targets **Linux x86_64** hosts with the AMD GPU kernel driver (`amdgpu`) installed, and all commands below are for a Linux shell. The MIGraphX execution provider is published only as Linux x86_64 wheels for Python 3.11 or newer, so native Windows is not supported, and Windows Subsystem for Linux (WSL2) has not been validated yet.

Ultralytics YOLO runs on AMD Instinct and supported Radeon GPUs through [ROCm](https://rocm.docs.amd.com/), AMD's open GPU compute stack. With a ROCm build of PyTorch, you [train](#train-on-amd-gpus-with-pytorch-rocm), validate, and predict with `.pt` models using the same `device=0` argument as on any other GPU, with no code changes.

For deployment, export the trained model to [ONNX](onnx.md) and run it through [MIGraphX](https://github.com/ROCm/AMDMIGraphX), AMD's graph-optimization and inference engine. The Ultralytics [ONNX backend](onnx.md) detects ROCm and selects the ONNX Runtime `MIGraphXExecutionProvider` automatically, so the same `predict` call that runs on NVIDIA GPUs runs on AMD GPUs. Scheduled Ultralytics continuous integration runs ONNX export and MIGraphX inference for every task on AMD GPU hardware.

## Installation

The Python stack installs entirely through `pip` from AMD's ROCm wheel indexes, so no `apt` packages or root access are needed for PyTorch, the plugin, or the ROCm runtime libraries, provided the host already has the AMD GPU kernel driver (`amdgpu` / `/dev/kfd`) in place.

!!! tip "Installation"

    === "Auto-detect (recommended)"

        Detect your GPU architecture (for example `gfx1151` on Strix Halo) and install only the PyTorch kernels it needs:

        ```bash
        # Read the GPU architecture from the amdgpu driver, e.g. device-gfx1151
        GPU_ARCH=$(grep -rhs '^gfx_target_version' /sys/class/kfd/kfd/topology/nodes | awk '$2 {printf "device-gfx%d%d%x\n", int($2/10000), int($2/100)%100, $2%100}' | sort -u | paste -sd, -)

        # ROCm PyTorch + torchvision for the detected architecture
        pip install "torch[${GPU_ARCH:?No AMD GPU found}]" "torchvision[$GPU_ARCH]" --index-url https://stable.repo.amd.com/rocm/whl-next/

        # Ultralytics
        pip install ultralytics
        ```

    === "All architectures"

        Install PyTorch kernels for every supported AMD GPU architecture. Use this for container images or environments shared across different GPUs, since it is a much larger download.

        ```bash
        # ROCm PyTorch + torchvision with kernels for all supported architectures
        pip install "torch[device-all]" "torchvision[device-all]" --index-url https://stable.repo.amd.com/rocm/whl-next/

        # Ultralytics
        pip install ultralytics
        ```

Ultralytics installs `onnx` automatically on the first ONNX export. On the first ONNX inference on a ROCm system, it also installs the MIGraphX execution provider plugin ([`onnxruntime-ep-migraphx`](https://stable.repo.amd.com/rocm/onnxruntime/whl-next/onnxruntime-ep-migraphx/)) and the MIGraphX runtime libraries it loads ([`migraphx-libs`](https://stable.repo.amd.com/rocm/migraphx/whl-next/migraphx-libs/)), pinned to versions tested together. The plugin is published for Python 3.11 or newer on Linux x86_64 only; on other Python versions or architectures, or with `YOLO_AUTOINSTALL=false` and no plugin installed, ONNX inference falls back to the CPU with a warning. For detailed instructions and best practices, check our [YOLO26 Installation guide](../quickstart.md); if you encounter any difficulties, consult our [Common Issues guide](../guides/yolo-common-issues.md).

Verify that PyTorch sees the AMD GPU before training or exporting:

```python
import torch

print(torch.cuda.is_available())  # True on a working ROCm install
print(torch.cuda.get_device_name(0))  # AMD GPU name, e.g. AMD Radeon 8060S
print(torch.version.hip)  # HIP version of the ROCm PyTorch build, None on CUDA or CPU builds
```

## Train on AMD GPUs with PyTorch ROCm

Native training, validation, and prediction on `.pt` models run on AMD GPUs through [PyTorch ROCm](https://pytorch.org/get-started/locally/), independent of the MIGraphX inference path below. Install a ROCm build of PyTorch as shown in [Installation](#installation) and use the same device arguments as any other [Ultralytics Train](../modes/train.md) run:

!!! note "Why AMD GPUs report as CUDA in Ultralytics"

    The ROCm build of PyTorch uses HIP internally but deliberately reuses the `torch.cuda` interfaces, so `torch.cuda.is_available()` returns `True` and AMD GPUs are addressed with standard CUDA-style IDs. Use `device=0` or `device=cuda:0` for AMD GPUs; `rocm` is not a PyTorch device type. See the [PyTorch HIP semantics](https://docs.pytorch.org/docs/stable/notes/hip.html) for details.

!!! example "ROCm Training"

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n.pt")

        # Train on the first AMD GPU exposed by PyTorch ROCm
        results = model.train(data="coco8.yaml", epochs=100, imgsz=640, device=0)

        # Train across two AMD GPUs
        results = model.train(data="coco8.yaml", epochs=100, imgsz=640, device=[0, 1])
        ```

    === "CLI"

        ```bash
        # Train on one AMD GPU
        yolo detect train data=coco8.yaml model=yolo26n.pt epochs=100 imgsz=640 device=0

        # Train across two AMD GPUs
        yolo detect train data=coco8.yaml model=yolo26n.pt epochs=100 imgsz=640 device=0,1
        ```

[Validation](../modes/val.md) and [prediction](../modes/predict.md) of `.pt` models use the same device selection:

```bash
yolo detect val model=path/to/best.pt data=coco8.yaml device=0
yolo predict model=path/to/best.pt source=path/to/image.jpg device=0
```

!!! tip "Mixed precision on ROCm"

    Ultralytics enables AMP by default and disables it automatically if a pre-training check finds that [mixed-precision](https://www.ultralytics.com/glossary/mixed-precision) results diverge from full precision. ROCm AMP behavior can change with the PyTorch and ROCm versions, so if a run still produces NaN losses or zero mAP, train with `amp=False`:

    ```bash
    yolo detect train data=coco8.yaml model=yolo26n.pt device=0 amp=False
    ```

## Export and Inference with MIGraphX

[ONNX Runtime](https://onnxruntime.ai/) is a cross-platform [inference engine](https://www.ultralytics.com/glossary/inference-engine) that runs a single ONNX model on many hardware backends through pluggable [execution providers](https://onnxruntime.ai/docs/execution-providers/) (EPs). Each EP maps the ONNX graph onto a specific accelerator: CUDA for NVIDIA GPUs, CoreML for Apple silicon, and **MIGraphX** for AMD GPUs on ROCm, which ships as the `onnxruntime-ep-migraphx` plugin and compiles the graph into a tuned program for your GPU.

MIGraphX inference uses the standard [ONNX export](onnx.md). Export the model to ONNX (`format="onnx"`) and Ultralytics inference will automatically use the `MIGraphXExecutionProvider` backend to run the ONNX model on your AMD GPU.

### Key Features of MIGraphX Inference

- **Automatic provider selection**: On a ROCm host the ONNX backend registers the plugin and selects `MIGraphXExecutionProvider` with no code changes. If the plugin is missing or fails to load, inference falls back to the CPU with a warning.
- **Graph optimization**: MIGraphX applies operator fusion, memory planning, and kernel selection tuned for AMD GPU architectures.
- **Zero-copy IO binding**: Inputs and outputs are bound directly to GPU tensors through the DLPack protocol, avoiding host round-trips during inference.
- **Precision options**: Run FP32 or export an [FP16](https://www.ultralytics.com/glossary/half-precision) ONNX model with `quantize=16`. In the [benchmarks](#benchmarks) below, FP16 inference is about 1.6x to 3.1x faster than FP32 with nearly identical accuracy, except for YOLO26n-cls, which already takes about 0.5 ms in FP32.
- **Portable artifact**: A single `.onnx` file runs on CPUs, NVIDIA GPUs, and AMD GPUs, letting you target multiple platforms from one export.
- **Reproducible deployment**: The full stack (ROCm PyTorch, the MIGraphX plugin, and its libraries) installs through `pip` from AMD's ROCm wheel indexes.

### Supported Tasks

MIGraphX inference supports all seven Ultralytics tasks. Semantic segmentation and depth estimation are available only with [YOLO26](https://platform.ultralytics.com/ultralytics/yolo26), the only family that ships those heads.

{% include "macros/supported-tasks.md" %}

### Usage

The ONNX format supports the [Export](../modes/export.md), [Predict](../modes/predict.md), and [Validate](../modes/val.md) modes. Inference and validation on an AMD GPU require a ROCm system with the MIGraphX plugin installed. Export your model, then load the exported model to run inference or validate its accuracy on `device=0`.

!!! warning "Conflict with onnxruntime-gpu"

    `onnxruntime-gpu` and the standard `onnxruntime` package install into the same `onnxruntime` Python module, so whichever is installed last overwrites the other. Uninstalling only one of them leaves the module broken, and older `onnxruntime-gpu` releases can crash MIGraphX inference. If an earlier setup installed `onnxruntime-gpu`, run `pip uninstall -y onnxruntime-gpu onnxruntime`, and Ultralytics reinstalls the standard `onnxruntime` on the next ONNX inference.

!!! example "Export"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a YOLO26 model
        model = YOLO("yolo26n.pt")

        # Export the model to ONNX format
        model.export(format="onnx")  # creates 'yolo26n.onnx'
        ```

    === "CLI"

        ```bash
        # Export a YOLO26n PyTorch model to ONNX format
        yolo export model=yolo26n.pt format=onnx # creates 'yolo26n.onnx'
        ```

!!! example "Predict"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load the exported ONNX model and run inference on an AMD GPU
        model = YOLO("yolo26n.onnx")

        # The MIGraphX execution provider is selected automatically on ROCm
        results = model.predict("https://ultralytics.com/images/bus.jpg", device=0)
        ```

    === "CLI"

        ```bash
        # Run inference with the exported ONNX model on an AMD GPU
        yolo predict model=yolo26n.onnx source='https://ultralytics.com/images/bus.jpg' device=0
        ```

!!! example "Validate"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load the exported ONNX model
        model = YOLO("yolo26n.onnx")

        # Validate accuracy on the COCO8 dataset on an AMD GPU
        metrics = model.val(data="coco8.yaml", device=0)
        ```

    === "CLI"

        ```bash
        # Validate the exported ONNX model on an AMD GPU
        yolo val model=yolo26n.onnx data=coco8.yaml device=0
        ```

### Export Arguments

MIGraphX inference reuses the ONNX export arguments. The most relevant options for AMD GPU deployment are:

| Argument   | Type             | Default  | Description                                                                                                                                                                                                                           |
| :--------- | :--------------- | :------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `format`   | `str`            | `'onnx'` | Target format for the exported model. Use `onnx` for MIGraphX EP inference.                                                                                                                                                           |
| `imgsz`    | `int` or `tuple` | `640`    | Desired image size for the model input. Can be an integer for square images or a tuple `(height, width)`.                                                                                                                             |
| `quantize` | `int` or `str`   | `None`   | Precision of the exported ONNX model: `16` (FP16) for reduced-precision inference; `32`/unset is FP32.                                                                                                                                |
| `dynamic`  | `bool`           | `False`  | Allows dynamic input sizes. Static shapes let MIGraphX compile a specialized program and enable zero-copy IO binding.                                                                                                                 |
| `simplify` | `bool`           | `True`   | Simplifies the model graph with `onnxslim`, potentially improving performance and compatibility.                                                                                                                                      |
| `opset`    | `int`            | `None`   | ONNX opset version for compatibility with different runtimes. If not set, uses opset `18` (lower on PyTorch < 2.4), capped at the installed `onnx` version.                                                                           |
| `nms`      | `bool`, optional | `None`   | Select raw output (`None`, default), embedded NMS (`True`), or the NMS-free head (`False`). Embedded NMS (`True`) is not yet supported by the MIGraphX EP ([ROCm/AMDMIGraphX#5246](https://github.com/ROCm/AMDMIGraphX/issues/5246)). |
| `batch`    | `int`            | `1`      | Export batch size, or the max number of images the exported model processes concurrently in `predict` mode.                                                                                                                           |
| `device`   | `str`            | `None`   | Device for exporting: GPU (`device=0`), CPU (`device=cpu`).                                                                                                                                                                           |

For the full list of export arguments, see the [ONNX integration](onnx.md#export-arguments) and the [Ultralytics documentation page on exporting](../modes/export.md).

## Deploying on AMD GPUs with MIGraphX

!!! note "Compiled-program cache"

    The MIGraphX EP compiles the graph on the first session, which dominates initial load time. Ultralytics caches the compiled program per model under the [Ultralytics config directory](../quickstart.md#ultralytics-settings) so later loads of the same model skip recompilation. The cache keeps the 8 most recently used models and evicts older ones, so it cannot grow without bound. Set `ORT_MIGRAPHX_CACHE_DIR` to override the location, and delete the cache directory to force recompilation after upgrading ROCm or MIGraphX.

!!! note "Compile time"

    Ultralytics disables MIGraphX Winograd convolution kernels by default (`MIGRAPHX_DISABLE_WINOGRAD=1`) to cut cold-compile time on YOLO graphs with no measurable inference change ([ROCm/AMDMIGraphX#5234](https://github.com/ROCm/AMDMIGraphX/issues/5234)); set `MIGRAPHX_DISABLE_WINOGRAD=0` to re-enable them.

For a ready-to-run environment, [`Dockerfile-amd`](https://github.com/ultralytics/ultralytics/blob/main/docker/Dockerfile-amd) builds the [`ultralytics/ultralytics:latest-amd`](https://hub.docker.com/r/ultralytics/ultralytics/tags?name=latest-amd) image with ROCm PyTorch and the MIGraphX EP preinstalled. See [Using GPUs](../guides/docker-quickstart.md#using-gpus) in the Docker Quickstart for the `docker run` flags that expose AMD GPUs to the container.

## Benchmarks

YOLO26 [benchmarks](../modes/benchmark.md) below were run by the Ultralytics team on an AMD Radeon 8060S GPU (Ryzen AI Max+ PRO 395), comparing speed and accuracy between PyTorch and ONNX on the MIGraphX execution provider. PyTorch runs through ROCm at FP32 precision, `ONNX (MIGraphX)` is the default FP32 export, and `ONNX FP16 (MIGraphX)` is the same model exported with `quantize=16`.

!!! tip "Performance"

    === "Detection (COCO)"

        | Model   | Format               | Status | Size (MB) | metrics/mAP50-95(B) | Inference time (ms/im) |
        | ------- | -------------------- | ------ | --------- | ------------------- | ---------------------- |
        | YOLO26n | PyTorch              | ✅     | 5.3       | 0.4089              | 4.0                    |
        | YOLO26n | ONNX (MIGraphX)      | ✅     | 9.5       | 0.4089              | 1.9                    |
        | YOLO26n | ONNX FP16 (MIGraphX) | ✅     | 4.8       | 0.4088              | 1.1                    |
        | YOLO26s | PyTorch              | ✅     | 19.5      | 0.4850              | 6.8                    |
        | YOLO26s | ONNX (MIGraphX)      | ✅     | 36.5      | 0.4850              | 4.4                    |
        | YOLO26s | ONNX FP16 (MIGraphX) | ✅     | 18.3      | 0.4847              | 2.0                    |
        | YOLO26m | PyTorch              | ✅     | 42.2      | 0.5323              | 14.5                   |
        | YOLO26m | ONNX (MIGraphX)      | ✅     | 78.2      | 0.5323              | 10.1                   |
        | YOLO26m | ONNX FP16 (MIGraphX) | ✅     | 39.1      | 0.5320              | 4.0                    |
        | YOLO26l | PyTorch              | ✅     | 50.7      | 0.5489              | 18.1                   |
        | YOLO26l | ONNX (MIGraphX)      | ✅     | 95.0      | 0.5489              | 13.5                   |
        | YOLO26l | ONNX FP16 (MIGraphX) | ✅     | 47.6      | 0.5485              | 5.2                    |
        | YOLO26x | PyTorch              | ✅     | 113.2     | 0.5748              | 37.6                   |
        | YOLO26x | ONNX (MIGraphX)      | ✅     | 212.9     | 0.5748              | 25.6                   |
        | YOLO26x | ONNX FP16 (MIGraphX) | ✅     | 106.6     | 0.5745              | 9.4                    |

    === "Segmentation (COCO)"

        | Model       | Format               | Status | Size (MB) | metrics/mAP50-95(B) | metrics/mAP50-95(M) | Inference time (ms/im) |
        | ----------- | -------------------- | ------ | --------- | ------------------- | ------------------- | ---------------------- |
        | YOLO26n-seg | PyTorch              | ✅     | 6.4       | 0.4057              | 0.3437              | 4.9                    |
        | YOLO26n-seg | ONNX (MIGraphX)      | ✅     | 10.7      | 0.4057              | 0.3437              | 3.0                    |
        | YOLO26n-seg | ONNX FP16 (MIGraphX) | ✅     | 5.4       | 0.4057              | 0.3438              | 1.9                    |
        | YOLO26s-seg | PyTorch              | ✅     | 22.4      | 0.4807              | 0.4028              | 8.2                    |
        | YOLO26s-seg | ONNX (MIGraphX)      | ✅     | 40.0      | 0.4807              | 0.4028              | 6.2                    |
        | YOLO26s-seg | ONNX FP16 (MIGraphX) | ✅     | 20.0      | 0.4803              | 0.4026              | 3.0                    |
        | YOLO26m-seg | PyTorch              | ✅     | 52.2      | 0.5315              | 0.4429              | 17.8                   |
        | YOLO26m-seg | ONNX (MIGraphX)      | ✅     | 90.2      | 0.5316              | 0.4429              | 15.4                   |
        | YOLO26m-seg | ONNX FP16 (MIGraphX) | ✅     | 45.2      | 0.5312              | 0.4429              | 6.2                    |
        | YOLO26l-seg | PyTorch              | ✅     | 60.7      | 0.5497              | 0.4569              | 21.7                   |
        | YOLO26l-seg | ONNX (MIGraphX)      | ✅     | 107.1     | 0.5497              | 0.4569              | 18.8                   |
        | YOLO26l-seg | ONNX FP16 (MIGraphX) | ✅     | 53.6      | 0.5494              | 0.4571              | 7.3                    |
        | YOLO26x-seg | PyTorch              | ✅     | 135.5     | 0.5711              | 0.4730              | 45.5                   |
        | YOLO26x-seg | ONNX (MIGraphX)      | ✅     | 240.0     | 0.5711              | 0.4730              | 36.9                   |
        | YOLO26x-seg | ONNX FP16 (MIGraphX) | ✅     | 120.1     | 0.5707              | 0.4729              | 13.3                   |

    === "Semantic Segmentation (Cityscapes)"

        | Model       | Format               | Status | Size (MB) | metrics/mIoU | Inference time (ms/im) |
        | ----------- | -------------------- | ------ | --------- | ------------ | ---------------------- |
        | YOLO26n-sem | PyTorch              | ✅     | 3.3       | 0.7819       | 22.1                   |
        | YOLO26n-sem | ONNX (MIGraphX)      | ✅     | 6.0       | 0.7819       | 13.0                   |
        | YOLO26n-sem | ONNX FP16 (MIGraphX) | ✅     | 3.0       | 0.7819       | 6.2                    |
        | YOLO26s-sem | PyTorch              | ✅     | 12.6      | 0.8076       | 56.2                   |
        | YOLO26s-sem | ONNX (MIGraphX)      | ✅     | 23.7      | 0.8076       | 28.5                   |
        | YOLO26s-sem | ONNX FP16 (MIGraphX) | ✅     | 11.9      | 0.8076       | 12.6                   |
        | YOLO26m-sem | PyTorch              | ✅     | 27.6      | 0.8194       | 155.3                  |
        | YOLO26m-sem | ONNX (MIGraphX)      | ✅     | 50.1      | 0.8194       | 73.1                   |
        | YOLO26m-sem | ONNX FP16 (MIGraphX) | ✅     | 25.1      | 0.8194       | 30.1                   |
        | YOLO26l-sem | PyTorch              | ✅     | 34.5      | 0.8284       | 193.1                  |
        | YOLO26l-sem | ONNX (MIGraphX)      | ✅     | 63.7      | 0.8284       | 96.1                   |
        | YOLO26l-sem | ONNX FP16 (MIGraphX) | ✅     | 31.9      | 0.8284       | 39.6                   |
        | YOLO26x-sem | PyTorch              | ✅     | 77.0      | 0.8364       | 416.2                  |
        | YOLO26x-sem | ONNX (MIGraphX)      | ✅     | 143.1     | 0.8364       | 180.8                  |
        | YOLO26x-sem | ONNX FP16 (MIGraphX) | ✅     | 71.6      | 0.8364       | 72.8                   |

    === "Depth Estimation (NYU Depth V2)"

        | Model         | Format               | Status | Size (MB) | metrics/delta1 | metrics/abs_rel | metrics/rmse | Inference time (ms/im) |
        | ------------- | -------------------- | ------ | --------- | -------------- | --------------- | ------------ | ---------------------- |
        | YOLO26n-depth | PyTorch              | ✅     | 12.4      | 0.7834         | 0.1563          | 0.5701       | 5.9                    |
        | YOLO26n-depth | ONNX (MIGraphX)      | ✅     | 19.8      | 0.7834         | 0.1563          | 0.5701       | 6.0                    |
        | YOLO26n-depth | ONNX FP16 (MIGraphX) | ✅     | 10.0      | 0.7833         | 0.1563          | 0.5702       | 2.9                    |
        | YOLO26s-depth | PyTorch              | ✅     | 25.5      | 0.7932         | 0.1500          | 0.5570       | 9.1                    |
        | YOLO26s-depth | ONNX (MIGraphX)      | ✅     | 46.0      | 0.7932         | 0.1500          | 0.5570       | 9.1                    |
        | YOLO26s-depth | ONNX FP16 (MIGraphX) | ✅     | 23.0      | 0.7932         | 0.1500          | 0.5570       | 3.7                    |
        | YOLO26m-depth | PyTorch              | ✅     | 44.8      | 0.8404         | 0.1275          | 0.5309       | 19.5                   |
        | YOLO26m-depth | ONNX (MIGraphX)      | ✅     | 84.3      | 0.8404         | 0.1275          | 0.5309       | 17.0                   |
        | YOLO26m-depth | ONNX FP16 (MIGraphX) | ✅     | 42.2      | 0.8404         | 0.1275          | 0.5309       | 6.1                    |
        | YOLO26l-depth | PyTorch              | ✅     | 53.3      | 0.8529         | 0.1202          | 0.5169       | 23.8                   |
        | YOLO26l-depth | ONNX (MIGraphX)      | ✅     | 101.2     | 0.8529         | 0.1202          | 0.5169       | 21.4                   |
        | YOLO26l-depth | ONNX FP16 (MIGraphX) | ✅     | 50.7      | 0.8529         | 0.1203          | 0.5169       | 7.7                    |
        | YOLO26x-depth | PyTorch              | ✅     | 109.3     | 0.8600         | 0.1155          | 0.5061       | 45.7                   |
        | YOLO26x-depth | ONNX (MIGraphX)      | ✅     | 213.0     | 0.8600         | 0.1155          | 0.5061       | 34.6                   |
        | YOLO26x-depth | ONNX FP16 (MIGraphX) | ✅     | 106.6     | 0.8601         | 0.1155          | 0.5061       | 12.5                   |

    === "Classification (ImageNet)"

        | Model       | Format               | Status | Size (MB) | acc (top1) | acc (top5) | Inference time (ms/im) |
        | ----------- | -------------------- | ------ | --------- | ---------- | ---------- | ---------------------- |
        | YOLO26n-cls | PyTorch              | ✅     | 5.5       | 0.7139     | 0.9010     | 1.6                    |
        | YOLO26n-cls | ONNX (MIGraphX)      | ✅     | 10.8      | 0.7139     | 0.9010     | 0.5                    |
        | YOLO26n-cls | ONNX FP16 (MIGraphX) | ✅     | 5.4       | 0.7140     | 0.9010     | 0.5                    |
        | YOLO26s-cls | PyTorch              | ✅     | 13.0      | 0.7598     | 0.9290     | 1.8                    |
        | YOLO26s-cls | ONNX (MIGraphX)      | ✅     | 25.7      | 0.7598     | 0.9290     | 0.9                    |
        | YOLO26s-cls | ONNX FP16 (MIGraphX) | ✅     | 12.9      | 0.7599     | 0.9290     | 0.5                    |
        | YOLO26m-cls | PyTorch              | ✅     | 22.4      | 0.7808     | 0.9416     | 2.7                    |
        | YOLO26m-cls | ONNX (MIGraphX)      | ✅     | 44.4      | 0.7808     | 0.9416     | 1.9                    |
        | YOLO26m-cls | ONNX FP16 (MIGraphX) | ✅     | 22.2      | 0.7808     | 0.9416     | 0.6                    |
        | YOLO26l-cls | PyTorch              | ✅     | 27.2      | 0.7903     | 0.9458     | 3.9                    |
        | YOLO26l-cls | ONNX (MIGraphX)      | ✅     | 53.9      | 0.7903     | 0.9458     | 2.7                    |
        | YOLO26l-cls | ONNX FP16 (MIGraphX) | ✅     | 27.0      | 0.7902     | 0.9459     | 1.0                    |
        | YOLO26x-cls | PyTorch              | ✅     | 56.8      | 0.7990     | 0.9504     | 5.5                    |
        | YOLO26x-cls | ONNX (MIGraphX)      | ✅     | 113.1     | 0.7990     | 0.9504     | 4.1                    |
        | YOLO26x-cls | ONNX FP16 (MIGraphX) | ✅     | 56.6      | 0.7990     | 0.9503     | 1.8                    |

    === "Pose (COCO)"

        | Model        | Format               | Status | Size (MB) | metrics/mAP50-95(P) | Inference time (ms/im) |
        | ------------ | -------------------- | ------ | --------- | ------------------- | ---------------------- |
        | YOLO26n-pose | PyTorch              | ✅     | 7.5       | 0.5669              | 4.2                    |
        | YOLO26n-pose | ONNX (MIGraphX)      | ✅     | 11.6      | 0.5669              | 2.5                    |
        | YOLO26n-pose | ONNX FP16 (MIGraphX) | ✅     | 5.8       | 0.5671              | 1.3                    |
        | YOLO26s-pose | PyTorch              | ✅     | 23.0      | 0.6286              | 7.0                    |
        | YOLO26s-pose | ONNX (MIGraphX)      | ✅     | 39.9      | 0.6286              | 5.0                    |
        | YOLO26s-pose | ONNX FP16 (MIGraphX) | ✅     | 20.0      | 0.6286              | 2.3                    |
        | YOLO26m-pose | PyTorch              | ✅     | 46.8      | 0.6872              | 14.6                   |
        | YOLO26m-pose | ONNX (MIGraphX)      | ✅     | 82.6      | 0.6872              | 11.1                   |
        | YOLO26m-pose | ONNX FP16 (MIGraphX) | ✅     | 41.4      | 0.6871              | 4.3                    |
        | YOLO26l-pose | PyTorch              | ✅     | 55.3      | 0.7004              | 18.6                   |
        | YOLO26l-pose | ONNX (MIGraphX)      | ✅     | 99.4      | 0.7004              | 14.5                   |
        | YOLO26l-pose | ONNX FP16 (MIGraphX) | ✅     | 49.8      | 0.7004              | 5.6                    |
        | YOLO26x-pose | PyTorch              | ✅     | 120.4     | 0.7146              | 38.2                   |
        | YOLO26x-pose | ONNX (MIGraphX)      | ✅     | 220.0     | 0.7146              | 27.2                   |
        | YOLO26x-pose | ONNX FP16 (MIGraphX) | ✅     | 110.1     | 0.7147              | 9.8                    |

    === "OBB (DOTAv1)"

        | Model       | Format               | Status | Size (MB) | metrics/mAP50-95(B) | Inference time (ms/im) |
        | ----------- | -------------------- | ------ | --------- | ------------------- | ---------------------- |
        | YOLO26n-obb | PyTorch              | ✅     | 5.6       | 0.3424              | 6.4                    |
        | YOLO26n-obb | ONNX (MIGraphX)      | ✅     | 9.7       | 0.3424              | 3.8                    |
        | YOLO26n-obb | ONNX FP16 (MIGraphX) | ✅     | 4.9       | 0.3419              | 2.1                    |
        | YOLO26s-obb | PyTorch              | ✅     | 20.7      | 0.3809              | 15.1                   |
        | YOLO26s-obb | ONNX (MIGraphX)      | ✅     | 37.6      | 0.3808              | 8.9                    |
        | YOLO26s-obb | ONNX FP16 (MIGraphX) | ✅     | 18.9      | 0.3798              | 3.7                    |
        | YOLO26m-obb | PyTorch              | ✅     | 46.1      | 0.4061              | 39.5                   |
        | YOLO26m-obb | ONNX (MIGraphX)      | ✅     | 81.3      | 0.4061              | 23.6                   |
        | YOLO26m-obb | ONNX FP16 (MIGraphX) | ✅     | 40.7      | 0.4049              | 9.2                    |
        | YOLO26l-obb | PyTorch              | ✅     | 54.6      | 0.4127              | 47.4                   |
        | YOLO26l-obb | ONNX (MIGraphX)      | ✅     | 98.1      | 0.4127              | 31.9                   |
        | YOLO26l-obb | ONNX FP16 (MIGraphX) | ✅     | 49.2      | 0.4117              | 12.7                   |
        | YOLO26x-obb | PyTorch              | ✅     | 121.1     | 0.4251              | 105.4                  |
        | YOLO26x-obb | ONNX (MIGraphX)      | ✅     | 220.0     | 0.4251              | 63.9                   |
        | YOLO26x-obb | ONNX FP16 (MIGraphX) | ✅     | 110.1     | 0.4239              | 22.0                   |

    Benchmarked with Ultralytics 8.4.239

    !!! note

        Validation for the above benchmarks was done at batch size 1 on the full validation sets, at 640 for detection, segmentation and pose estimation, 2048 for semantic segmentation, 768 for depth estimation, 224 for classification and 1024 for OBB. Inference time does not include pre/post-processing or the one-time MIGraphX compile.

## Support at a Glance

Support for one AMD product or runtime does not imply support for every AMD accelerator. This table summarizes the current status in the Ultralytics Python package.

| AMD product or runtime                           | Support | Usage or status                                                                                                      |
| :----------------------------------------------- | :------ | :------------------------------------------------------------------------------------------------------------------- |
| AMD Instinct and supported Radeon GPUs with ROCm | ✅      | Train, validate, and run native PyTorch models with `device=0` or `device=cuda:0`.                                   |
| MIGraphX inference                               | ✅      | Run exported ONNX models on AMD GPUs through the MIGraphX EP. All YOLO26 tasks are supported.                        |
| Multi-GPU ROCm                                   | ✅      | Use `device=0,1` or `device=[0, 1]`; distributed execution follows the installed PyTorch ROCm stack.                 |
| ROCm Automatic Mixed Precision (AMP)             | ⚠️      | Available when the installed PyTorch and ROCm versions pass Ultralytics AMP checks; use `amp=False` if incompatible. |
| AMD Docker image                                 | ✅      | [`latest-amd`](../guides/docker-quickstart.md#using-gpus) ships ROCm PyTorch with the MIGraphX EP preinstalled.      |
| Native MIGraphX export                           | ❌      | Export to ONNX with `format="onnx"` and run it on the MIGraphX EP for AMD GPU inference.                             |
| Windows DirectML                                 | ❌      | No DirectML training or prediction backend in the Python package.                                                    |
| Ryzen AI NPU                                     | ❌      | No native NPU integration; external ONNX/Vitis AI workflows are community-managed.                                   |
| AMD Xilinx Versal AI Edge Gen 2 NPUs             | ✅      | Export with `format="xilinx"`; see the [AMD Xilinx guide](xilinx.md).                                                |
| AMD Xilinx Zynq, Kria, Versal AI Edge Gen 1      | ❌      | No native export; use AMD Vitis AI flows in the [AMD Xilinx guide](xilinx.md#deploying-on-other-amd-xilinx-targets). |
| AMD CPUs                                         | ✅ CPU  | Use `device=cpu`; standard CPU execution, not an AMD-specific acceleration backend.                                  |

!!! note "Check AMD and PyTorch compatibility first"

    ROCm availability depends on the exact GPU, operating system, ROCm version, and PyTorch build. Confirm your hardware in AMD's [ROCm compatibility matrix](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html) before installing.

## Summary

In this guide, you learned how to train Ultralytics YOLO26 models on AMD GPUs with PyTorch ROCm using the standard `device=0` argument, then export them to ONNX for accelerated inference through the ONNX Runtime MIGraphX execution provider. The ONNX backend selects `MIGraphXExecutionProvider` automatically, caches the compiled program for fast subsequent loads, and supports all YOLO26 tasks with no code changes.

## FAQ

### Can I train YOLO26 on an AMD GPU?

Yes. Install a ROCm build of PyTorch as shown in [Installation](#installation), then train `.pt` models with `device=0`, or `device=0,1` for multiple GPUs. Training runs through PyTorch ROCm and does not use MIGraphX or the ONNX plugin. See [Train on AMD GPUs with PyTorch ROCm](#train-on-amd-gpus-with-pytorch-rocm) for examples.

### How do I run YOLO26 inference on an AMD GPU?

Export your model to ONNX, then run it with `device=0` on a ROCm system. Ultralytics installs the MIGraphX plugin on the first ONNX inference:

!!! example "Usage"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Export to ONNX
        model = YOLO("yolo26n.pt")
        model.export(format="onnx")  # creates 'yolo26n.onnx'

        # Run inference on the AMD GPU (MIGraphX EP selected automatically)
        onnx_model = YOLO("yolo26n.onnx")
        results = onnx_model.predict("https://ultralytics.com/images/bus.jpg", device=0)
        ```

    === "CLI"

        ```bash
        yolo export model=yolo26n.pt format=onnx
        yolo predict model=yolo26n.onnx source='https://ultralytics.com/images/bus.jpg' device=0
        ```

### Do I need to change my code to use the MIGraphX execution provider?

No. On a ROCm system, the Ultralytics ONNX backend detects HIP, installs and registers the `onnxruntime-ep-migraphx` plugin, and selects `MIGraphXExecutionProvider` automatically. If the plugin cannot be installed or loaded, for example on Python older than 3.11 or on ARM64, inference falls back to the CPU with a warning.

### Why is the first inference slow on AMD GPUs?

MIGraphX compiles the ONNX graph into an optimized program on the first session, which dominates initial load time. Ultralytics caches the compiled program, so later loads of the same model skip recompilation. See the [compiled-program cache](#deploying-on-amd-gpus-with-migraphx) note for its location and size limit.

### Why does `torch.cuda.is_available()` return `False` on my AMD system?

The installed PyTorch package is probably a CPU or CUDA build rather than a ROCm build, or the GPU is not supported by the active ROCm stack. Reinstall PyTorch from AMD's ROCm wheel index as shown in [Installation](#installation), check that `torch.version.hip` is not `None`, and confirm the GPU in AMD's [ROCm compatibility matrix](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html). Also make sure the user can access `/dev/kfd` and `/dev/dri`, typically by joining the `video` and `render` groups.

### Why does `torch.cuda.is_available()` return `True` on my AMD system?

This is expected. PyTorch ROCm intentionally reuses the `torch.cuda` API and CUDA-style device strings for Python compatibility. Use `device=0` or `device=cuda:0`; the model still executes through HIP and ROCm on the AMD GPU.

### Does Ultralytics support DirectML or Ryzen AI NPUs?

Not through the Python package. DirectML has no training or prediction backend, and Ryzen AI NPUs are not exposed through PyTorch ROCm. Community workflows may export to ONNX and run with AMD's external Ryzen AI or Vitis AI tools, but those runtimes are outside the supported Ultralytics execution path. For embedded AMD Xilinx Versal AI Edge Series Gen 2 NPUs, export with `format="xilinx"`; for Zynq, Kria and first-generation Versal AI Edge devices, see the [AMD Xilinx guide](xilinx.md).

### How do I select a specific GPU on a multi-GPU AMD host?

Pass the GPU index directly, for example `device=1` for the second GPU, for both PyTorch and MIGraphX EP inference. To restrict a process or container to specific GPUs, set `HIP_VISIBLE_DEVICES` (or `ROCR_VISIBLE_DEVICES` for containers), for example `HIP_VISIBLE_DEVICES=2`; the visible GPUs are then renumbered from `device=0`.
