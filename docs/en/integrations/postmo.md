---
comments: true
description: Export YOLO26 checkpoints to PostMo M50 PMM models, run inference with RGB NCHW input, and compare accuracy against ONNX on the LQ50 DUO.
keywords: YOLO26, PostMo M50, LQ50 DUO, PMM, W8A8 SEFP, RGB, NCHW, model deployment
---

# PostMo M50 Export

Use `format="postmo"` to compile an [Ultralytics YOLO26](../models/yolo26.md) checkpoint for a PostMo M50 accelerator. The exporter converts the model through ONNX, applies W8A8 SEFP quantization, and writes a single `.pmm` file. The SDK simplifies the intermediate ONNX graph (opset 13 by default) to resolve static shapes. The file includes the task, class names, and input size, so you can copy it to the device or rename it without a separate metadata file.

## Set up the M50 development environment

### Download the software

Sign in to the [Houmo developer portal](https://developer.houmoai.com/). Select your M50 board, release, architecture, and operating system. Choose **Direct download** (直接下载) or **wget link** (wget链接). Generate a new link on the portal if a signed download URL expires.

For Linux x86-64, Houmo recommends Ubuntu 24.04 and requires Docker Engine 20.10.17 or later. The following examples use the [v1.6.0 release](https://developer.houmoai.com/hmdoc/v3/software/software-manual/getting-started/jcrjksrm/latest/quickstart_guide/release_info/index.html).

| Portal resource             | Example download                                        | When to use it                                                                             |
| --------------------------- | ------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| Conversion image (转换镜像) | `Dadao-docker-xh2-v1.6.0-ubuntu24.04-x86.64.tar`        | Develop, quantize, compile, and run models. Choose this image for export and benchmarking. |
| Deployment image (部署镜像) | `Dadao-deploy-docker-xh2-v1.6.0-ubuntu24.04-x86.64.tar` | Run prediction and validation with existing PMM files.                                     |
| Runtime SDK                 | `houmo_tcim_runtime_xh2_linux_x86_64-1.6.0.tar.gz`      | Run PMM files in a local Python environment outside Docker.                                |
| Examples (示例代码)         | `houmo-examples-xh2_v1.6.0.zip`                         | Optionally check the deployment environment with `tools/hm_check`.                         |

!!! warning "Match the firmware to the board"

    On the M50 host, follow [Houmo's Linux setup guide](https://developer.houmoai.com/hmdoc/v3/software/software-manual/getting-started/jcrjksrm/latest/quickstart_guide/setup/linux.html) to install the driver and check the firmware. The x86-64 driver package is `houmo-drv-xh2_v1.6.0_linux_x86_64.run`. The **LQ50 DUO M.2** uses **DM2** firmware. The `M50_M2_fw-xh2_v1.6.0.tar.gz` package is for the LQ50 M.2 and LQ50f eM.2. Check your board model before updating firmware.

### Develop in Docker

From the root of an Ultralytics checkout that includes PostMo support, load **one** image on the host. Adjust the download path as needed. If `docker load` prints a different tag, set `IMAGE` to the full name it prints.

=== "Conversion (development and inference)"

    ```bash
    docker load -i "$HOME/Downloads/Dadao-docker-xh2-v1.6.0-ubuntu24.04-x86.64.tar"
    IMAGE=harbor.houmo.ai/toolchain/release:Dadao-xh2-v1.6.0-ubuntu24.04-x86.64
    ```

=== "Deployment (inference only)"

    ```bash
    docker load -i "$HOME/Downloads/Dadao-deploy-docker-xh2-v1.6.0-ubuntu24.04-x86.64.tar"
    IMAGE=harbor.houmo.ai/toolchain/release:Dadao-deploy-xh2-v1.6.0-ubuntu24.04-x86.64
    ```

Run `postmo-smi` on the host to check device visibility. Choose the launch instructions for your hardware.

- For a **single logical device**, Houmo's [single-device configuration](https://developer.houmoai.com/hmdoc/v3/software/software-manual/getting-started/jcrjksrm/latest/quickstart_guide/setup/linux.html#dockerop) grants the container privileged host access. Use it only with a trusted image on a host where this is permitted.

    ```bash
    docker run -it --name m50-dev --pid=host --privileged --shm-size=64g \
        -v "$PWD:/hmdd" -w /hmdd "$IMAGE" /bin/bash
    ```

- For **LQ50 DUO or multiple logical devices**, check the group and chip IDs with `postmo-smi info IPU` on the host. Follow [Houmo's multi-chip mapping instructions](https://developer.houmoai.com/hmdoc/v3/software/software-manual/getting-started/jcrjksrm/latest/quickstart_guide/setup/linux.html#multidocker) to pass the `/dev/xh2a_*` nodes for consecutive chip IDs in one group. Keep the checkout mounted at `/hmdd`. Ultralytics uses the logical device number inside the container.

Inside the container, work in the SDK's Python environment. The editable installation uses your local source, and models saved under `/hmdd` remain on the host.

```bash
cd /hmdd
python -m pip install -e .
python -c "from tcim_lite import runtime; print(runtime.get_version(), runtime.get_device_num('Xh2HalBackend'))"
```

In the **v1.6.0 conversion container**, verify the quantizer and compiler before exporting a model. This release calls the M50 target XH2 and uses the HMONNX intermediate format. Skip this check for inference-only installations.

```bash
python -c "from xhquant.api import convert_quanted_model_to_hmonnx; from tcim import build_from_hmonnx"
```

### Run without Docker

For inference outside Docker, use a virtual environment and follow the [Runtime SDK prerequisites](https://developer.houmoai.com/hmdoc/v3/software/software-manual/getting-started/jcrjksrm/latest/quickstart_guide/setup/linux.html#linuxruntimesetup) for your host. Run these commands from the Ultralytics checkout. Adjust the archive path and driver location for your host.

```bash
python -m pip install -e .
python -m pip install "$HOME/Downloads/houmo_tcim_runtime_xh2_linux_x86_64-1.6.0.tar.gz"
export HOUMO_SDK_PATH=/usr/local/houmo-sdk
export TCIM_BACKEND=Xh2HalBackend HOUMO_TARGET=xh2
export TCIM_RUNTIME_PATH="$(python -c 'import sysconfig; print(sysconfig.get_path("platlib"))')/tcim_lite"
export LD_LIBRARY_PATH="$TCIM_RUNTIME_PATH/lib:$HOUMO_SDK_PATH/hal/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -c "from tcim_lite import runtime; print(runtime.get_version())"
```

### Tested versions

We exported all 35 YOLO26 models with the **v1.6.0 conversion image** and again with SDK development build `1.7.0.dev20261227`. Each SDK ran prediction and validation on all 70 exports. The standalone Runtime 1.6.0 also ran all 35 models exported with the development build. Tests used an LQ50 DUO with driver `1.6.0`, Ubuntu 24.04 x86-64, Python 3.12, and PyTorch 2.8.0.

??? note "Reproduce the CPU export environment with SDK development wheels"

    Install the matching PostMo Quant and Compiler wheels from Houmo in a fresh Python 3.12 environment with PyTorch 2.8.0 and torchvision 0.23.0. This SDK build imports Loguru and Triton even for CPU export. The following ONNX package versions preserved constant resize scales during conversion.

    ```bash
    python -m pip install loguru==0.8.0 triton==3.4.0 onnxsim==0.6.2 onnx-graphsurgeon==0.5.8
    python -m pip check
    python -c "from postmo_quant.api import convert_quanted_model_to_pmonnx; from tcim import build_from_pmonnx"
    ```

## Export and run a detector

Run the example from the checkout root. On an inference-only host, copy `yolo26n.pmm` into that directory and skip the export step. In Python, load it with `model = YOLO("yolo26n.pmm")`.

!!! example "YOLO26n on the first M50"

    === "Python"

        ```python
        from ultralytics import YOLO
        from ultralytics.utils import ASSETS

        path = YOLO("yolo26n.pt").export(format="postmo", imgsz=640, nms=False, max_det=300)
        model = YOLO(path)
        results = model.predict(ASSETS / "bus.jpg", device="m50:0")
        print(results[0].boxes)
        metrics = model.val(data="coco128.yaml", device="m50:0", batch=1)
        ```

    === "CLI"

        ```bash
        yolo export model=yolo26n.pt format=postmo imgsz=640 nms=False max_det=300
        yolo predict model=yolo26n.pmm source=ultralytics/assets/bus.jpg device=m50:0
        yolo val model=yolo26n.pmm data=coco128.yaml device=m50:0 batch=1
        ```

During export, `device` selects the host CPU (`cpu`) or CUDA GPU (for example, `0`). During [prediction](../modes/predict.md) and [validation](../modes/val.md), `m50:0` selects the first M50, the default. Use `m50:1` for the second device. Running a `.pmm` requires M50 hardware.

- Ultralytics resizes and normalizes **input images** on the host. Direct tensor inputs must use RGB channels, NCHW layout, and values in `[0, 1]`. The compiled model accepts FP16 input with a fixed shape of `(1, 3, height, width)`. No YUV conversion is required. Keep the default `simplify=True` so the SDK can resolve split sizes and resize scales. By default, `imgsz` comes from the checkpoint. Export again to change the resolution.
- PostMo uses **W8A8 SEFP** (`quantize=8`) by default. The tested SDK quantizes weights directly and uses only the first RGB batch (one image) for shape inference. It does not collect activation statistics across images. Use `data` to choose another dataset for the same task and `fraction` to limit the pool of available images.
- For detection heads, omit `nms` to run **non-maximum suppression** on the host. Set `nms=False` to use the YOLO26 NMS-free head where available. If you set `nms=True`, the exporter warns that PostMo cannot embed NMS and falls back to host NMS.

## Supported tasks and validation

All seven tasks ran on the M50 at sizes `n`, `s`, `m`, `l`, and `x`. The table compares the official YOLO26n ONNX models with PMM exports at the same resolution on each task's default export dataset. The image counts refer to validation. The PMM exports used the v1.6.0 conversion image with `device="cpu"`, `nms=False`, and `max_det=300`. Use the same SDK and export device when comparing runs. CPU and CUDA exports can produce different scores. These small samples check functionality. Validate on your own data before deployment.

| Task                  | Model              | `imgsz` | Default `data`     | Images | Metric            |   ONNX |    M50 |
| --------------------- | ------------------ | ------: | ------------------ | -----: | ----------------- | -----: | -----: |
| Detection             | `yolo26n.pt`       |     640 | `coco128.yaml`     |    128 | Box mAP50-95      | 0.4774 | 0.4676 |
| Instance segmentation | `yolo26n-seg.pt`   |     640 | `coco128-seg.yaml` |    128 | Mask mAP50-95     | 0.4197 | 0.4118 |
| Semantic segmentation | `yolo26n-sem.pt`   |    1024 | `cityscapes8.yaml` |      4 | mIoU              | 0.6104 | 0.6098 |
| Depth estimation      | `yolo26n-depth.pt` |     768 | `depth8.yaml`      |      4 | δ1                | 0.8539 | 0.8475 |
| Classification        | `yolo26n-cls.pt`   |     224 | `imagenet100`      |    102 | Top-1             | 0.4314 | 0.4510 |
| Pose estimation       | `yolo26n-pose.pt`  |     640 | `coco8-pose.yaml`  |      4 | Keypoint mAP50-95 | 0.4693 | 0.4541 |
| Oriented detection    | `yolo26n-obb.pt`   |    1024 | `dota128.yaml`     |    128 | Box mAP50-95      | 0.6458 | 0.6395 |

To [benchmark](../modes/benchmark.md) a checkpoint, run the following command on a host with both the conversion tools and the M50. Ultralytics exports on the CPU and measures inference on the selected device.

```bash
yolo benchmark model=yolo26n.pt format=postmo data=coco128.yaml device=m50:0 imgsz=640 nms=False
```
