---
title: YOLO26 with NVIDIA Triton Inference Server
comments: true
description: Serve Ultralytics YOLO26 on NVIDIA Triton Inference Server for all seven tasks. Export to ONNX, add the metadata to config.pbtxt, and run predict and val from a Triton URL.
keywords: Triton Inference Server, YOLO26, Ultralytics, NVIDIA, ONNX, config.pbtxt, tritonclient, TensorRT, dynamic batching, gRPC, model serving
---

# Triton Inference Server with Ultralytics YOLO26

[NVIDIA Triton Inference Server](https://developer.nvidia.com/dynamo-triton) is open-source [model serving](https://www.ultralytics.com/glossary/model-serving) software that loads models from a model repository and serves them over HTTP and gRPC on NVIDIA GPUs or the CPU. Ultralytics YOLO26 runs on it as an ONNX export whose Ultralytics metadata you copy into the model's `config.pbtxt`; `YOLO("http://localhost:8000/yolo", task="detect")` then sends images to the server and returns the same [`Results`](../modes/predict.md#working-with-results) as a local [Ultralytics YOLO26](../models/yolo26.md) model, for predict and val.

## At a Glance

| Property         | Details                                                                                                                                              |
| ---------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| Pipeline         | Model repository `<repo>/<model>/1/model.onnx` + `config.pbtxt`, served by the `tritonserver` container on port `8000` (HTTP) and `8001` (gRPC)      |
| Model artifact   | [ONNX export](../integrations/onnx.md) with `dynamic=True`; Triton runs it with ONNX Runtime, on the GPU optionally through the TensorRT accelerator |
| Ultralytics code | `YOLO("http://<host>:8000/<model>", task=...)` or `grpc://<host>:8001/<model>`, for predict and val; the client needs `tritonclient[http,grpc]`      |
| Runs on          | Linux x86-64 with an NVIDIA GPU (run on an RTX PRO 6000 Blackwell) or on the CPU without a GPU; Jetson was not run                                   |
| Vendor stack     | `nvcr.io/nvidia/tritonserver:26.11-py3`: Triton 2.75.0, ONNX Runtime 1.31.1, TensorRT 11.5.0.61                                                      |
| Tasks            | All seven, with `task=` set and, for a dynamic export, the training `imgsz` passed; see [Supported Tasks](#supported-tasks)                          |

!!! tip "Deploy on Ultralytics Platform"

    To serve a model without running a server yourself, [Ultralytics Platform](https://platform.ultralytics.com) deploys it to a [dedicated endpoint](../platform/deploy/endpoints.md) in the region you pick.

## Quickstart

Install Ultralytics and the Triton HTTP and gRPC clients:

```bash
pip install ultralytics "tritonclient[http,grpc]"
```

| Requirement                                                                                               | Version                                                                                                                                          |
| --------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| Docker with the [NVIDIA Container Toolkit](docker-quickstart.md#using-gpus) for CDI GPU access, or Podman | minimum versions in the [Docker quickstart](docker-quickstart.md#using-gpus); ran Docker 29.8.0 and Container Toolkit 1.20.0; Podman was not run |
| Triton container                                                                                          | ran `nvcr.io/nvidia/tritonserver:26.11-py3` (Triton 2.75.0) with NVIDIA driver 595.84                                                            |
| `ultralytics`                                                                                             | ran 8.4.231                                                                                                                                      |
| `tritonclient[http,grpc]`                                                                                 | Python >= 3.9; ran 2.75.0 on Python 3.12                                                                                                         |
| `onnx`, `onnxruntime`, `onnxslim`                                                                         | installed by Ultralytics on the first ONNX export unless `YOLO_AUTOINSTALL=false`; ran 1.23.2, 1.32.0, 0.1.99                                    |

Run this setup block to export Ultralytics YOLO26 to ONNX, build the Triton model repository, and start Triton Inference Server. Set `runtime` to `"docker"` or `"podman"`:

```python
import contextlib
import json
import subprocess
import time
from pathlib import Path
from string import Template

from tritonclient.http import InferenceServerClient

from ultralytics import YOLO

runtime = "docker"  # set to "podman" to use Podman

# 1) Exporting YOLO26 to ONNX Format

# Load a model
model = YOLO("yolo26n.pt")  # load an official model

# Retrieve metadata during export. Metadata needs to be added to config.pbtxt. See next section.
metadata = []


def export_cb(exporter):
    metadata.append(exporter.metadata)


model.add_callback("on_export_end", export_cb)

# Export the model
onnx_file = model.export(format="onnx", dynamic=True, quantize=16)  # FP16 engine: TensorRT 11 keeps the ONNX precision


# 2) Setting Up Triton Model Repository

# Define paths
model_name = "yolo"
triton_repo_path = Path("tmp") / "triton_repo"
triton_model_path = triton_repo_path / model_name

# Create directories
(triton_model_path / "1").mkdir(parents=True, exist_ok=True)

# Move ONNX model to Triton Model path
Path(onnx_file).rename(triton_model_path / "1" / "model.onnx")

data = """
# Add metadata
parameters {
  key: "metadata"
  value {
    string_value: $metadata
  }
}

# Enable TensorRT acceleration on the GPU (a CPU-only server ignores this block)
# The first request builds the TensorRT engine, so it is slow
optimization {
  execution_accelerators {
    gpu_execution_accelerator {
      name: "tensorrt"
      parameters {
        key: "max_workspace_size_bytes"
        value: "3221225472"
      }
      parameters {
        key: "trt_engine_cache_enable"
        value: "1"
      }
      parameters {
        key: "trt_engine_cache_path"
        value: "/models/$model_name/1"
      }
    }
  }
}
"""
# json.dumps quotes and escapes the metadata, so class names may contain quotes
data = Template(data).substitute(metadata=json.dumps(str(metadata[0])), model_name=model_name)

with open(triton_model_path / "config.pbtxt", "w") as f:
    f.write(data)

# 3) Running Triton Inference Server

# Define image https://catalog.ngc.nvidia.com/orgs/nvidia/containers/tritonserver
tag = "nvcr.io/nvidia/tritonserver:26.11-py3"

subprocess.call(f"{runtime} pull {tag}", shell=True)

# CDI GPU request works identically on Docker and Podman
gpu_flags = "--device nvidia.com/gpu=all"  # set to "" for a CPU-only server

container_name = "triton_server"

# Note: The :z flag on the volume mount is necessary for systems with SELinux (like Fedora/RHEL)
subprocess.run(
    f"{runtime} run -d --name {container_name} {gpu_flags} -v {triton_repo_path.absolute()}:/models:z -p 8000:8000 -p 8001:8001 {tag} tritonserver --model-repository=/models",
    shell=True,
    check=True,
)

# Wait until Triton has loaded the model
triton_client = InferenceServerClient(url="127.0.0.1:8000", verbose=False, ssl=False)
for _ in range(120):
    with contextlib.suppress(Exception):
        if triton_client.is_model_ready(model_name):
            break
    time.sleep(1)
else:
    raise RuntimeError(f"Model '{model_name}' is not ready, see `{runtime} logs {container_name}`")
```

Run inference with the Ultralytics YOLO26 model on the server:

```python
from ultralytics import YOLO

# Load the Triton Server model
model = YOLO("http://127.0.0.1:8000/yolo", task="detect")

# Run inference on the server
results = model("https://ultralytics.com/images/bus.jpg")
print(results[0].verbose())
```

The model reports `4 persons, 1 bus`. Triton marks the model ready before the TensorRT engine exists, so the first request builds the engine: 14.9 seconds for YOLO26n on an RTX PRO 6000 Blackwell, and 10 to 15 ms per `predict()` call once it is built. See [Engine Builds and Warm-Up](#engine-builds-and-warm-up).

Stop and remove the Triton container that serves the Ultralytics YOLO26 model:

```python
import subprocess

runtime = "docker"  # set to "podman" to use Podman
container_name = "triton_server"  # Stop and remove the named container
subprocess.call(f"{runtime} rm -f {container_name}", shell=True)
```

## Supported Tasks

Every Ultralytics YOLO26 task runs on Triton with the setup above: FP16 dynamic ONNX through the TensorRT accelerator, validated through `YOLO("http://...")` against the local `.pt` model on the same GPU. Pass `task=` for every model and `imgsz=` with the size in this table:

| Task                             | Model              | `imgsz` | Validated on                  | Metric      | Triton | Local `.pt` |
| -------------------------------- | ------------------ | ------- | ----------------------------- | ----------- | ------ | ----------- |
| [Detect](../tasks/detect.md)     | `yolo26n.pt`       | 640     | COCO val2017, last 500 images | mAP50-95(B) | 0.423  | 0.423       |
| [Segment](../tasks/segment.md)   | `yolo26n-seg.pt`   | 640     | coco8-seg                     | mAP50-95(M) | 0.583  | 0.587       |
| [Semantic](../tasks/semantic.md) | `yolo26n-sem.pt`   | 1024    | cityscapes8                   | mIoU        | 0.610  | 0.610       |
| [Depth](../tasks/depth.md)       | `yolo26n-depth.pt` | 768     | depth8                        | δ1          | 0.854  | 0.854       |
| [Classify](../tasks/classify.md) | `yolo26n-cls.pt`   | 224     | imagenet10                    | top-1       | 0.250  | 0.250       |
| [Pose](../tasks/pose.md)         | `yolo26n-pose.pt`  | 640     | coco8-pose                    | mAP50-95(P) | 0.403  | 0.410       |
| [OBB](../tasks/obb.md)           | `yolo26n-obb.pt`   | 1024    | dota8                         | mAP50-95(B) | 0.684  | 0.684       |

The datasets other than COCO have 4 validation images each (12 for imagenet10), so one changed box or pixel moves their metrics. On the 500 COCO images, every precision path (FP32 and FP16, ONNX Runtime CUDA and the TensorRT accelerator) stayed within 0.001 mAP50-95 of the `.pt` model. Single-image predictions match the local model with box IoU >= 0.93, mask IoU >= 0.998 and keypoints within 0.66 pixels. YOLO11 detection models run the same way.

## Export for Triton

The setup exports with three arguments that the Triton pipeline depends on; the [ONNX integration](../integrations/onnx.md) covers every other export argument.

- **`dynamic=True`**: lets the client send each image at its own letterbox size (`[1, 3, 640, 480]` for `bus.jpg`) and send batches. A fixed export receives `[1, 3, 640, 640]` for every image and one image per request, also when `val` runs with `batch=4`.
- **`quantize=16`**: exports FP16 ONNX. TensorRT 11 builds the engine in the precision of the ONNX file and ignores the accelerator's `precision_mode` parameter; ONNX Runtime logs `TensorRT EP was compiled for TensorRT version >= 11.0 - precision flags (BF16 / FP16 / INT8) have been removed and no longer have an effect`. For FP32 serving, export without `quantize`.
- **`nms`**: leave it unset, so the Ultralytics client runs NMS. `nms=True` embeds NMS with the export's confidence threshold, 0.25 by default, so validation no longer sees low-confidence boxes: coco8 mAP50-95 was 0.474 against 0.643 for the default FP16 export, while the predictions on `bus.jpg` matched. `nms=False` uses the YOLO26 NMS-free head (coco8 mAP50-95 0.663), whose boxes differ from the default export's. See the [ONNX integration](../integrations/onnx.md) for both options.

The Ultralytics metadata in `config.pbtxt` carries the task, class names, image size and stride. The setup writes it with `json.dumps(str(metadata[0]))` so that class names with quotes or backslashes stay valid text format. Without the metadata, detect and segment models still run, with class names `class0`, `class1`, and so on and every image sent at 640x640, so their predictions differ from the local model; pose models fail (see [Limitations](#limitations-and-troubleshooting)).

## Running Inference

`YOLO()` accepts a Triton URL of the form `<scheme>://<host>:<port>/<model_name>`:

- `http://` uses the HTTP client on port `8000`; `grpc://` uses the gRPC client on port `8001`. Both returned the same results.
- `task=` is required: `YOLO("http://127.0.0.1:8000/yolo")` without it fails at the first call with `NotImplementedError: 'YOLO' model does not support 'predict' mode for 'None' task.`
- For a dynamic export made at a size other than 640, pass the export `imgsz` (the training size by default): `imgsz=1024` for semantic, `768` for depth, `224` for classify and `1024` for OBB. Without it the client letterboxes to 640: semantic mIoU on cityscapes8 fell from 0.610 to 0.533 and classify top-1 on imagenet10 from 0.250 to 0.083. A fixed export takes its size from the metadata.
- `model.val(data=..., batch=4)` validates through the server like a local model. The default `batch=16` exceeds the `max_batch_size: 4` that Triton sets for the setup's model and fails with `batch-size must be <= 4`; see [Dynamic Batching and Instances](#dynamic-batching-and-instances).

This example calls an Ultralytics YOLO26 classify model over gRPC. To serve it next to `yolo`, run the cleanup block, then the setup with `YOLO("yolo26n-cls.pt")` and `model_name = "cls"`: Triton then serves both models from `tmp/triton_repo`.

```python
from ultralytics import YOLO

# Classify model trained at 224, served as dynamic ONNX under the name "cls"
model = YOLO("grpc://127.0.0.1:8001/cls", task="classify")
results = model("https://ultralytics.com/images/bus.jpg", imgsz=224)
metrics = model.val(data="imagenet10", imgsz=224, batch=4)  # batch <= max_batch_size
```

To call one server from several threads, give each thread its own `YOLO` object, as described in [thread-safe inference](yolo-thread-safe-inference.md).

## Dynamic Batching and Instances

For a dynamic ONNX export without a batching setting, Triton completes the configuration itself: `max_batch_size: 4`, a `dynamic_batching` scheduler with `preferred_batch_size: [4]` and no queue delay, and one model instance per GPU (two on a CPU-only server). Read the configuration Triton applied with `curl localhost:8000/v2/models/yolo/config`.

A request with more images than `max_batch_size`, such as `model(sources, batch=8)` or `model.val()` with its default `batch=16`, fails with `InferenceServerException: [400] [request id: <id_unknown>] inference request batch-size must be <= 4 for 'yolo'`. To accept larger batches, add to `config.pbtxt`:

```
max_batch_size: 16
dynamic_batching {
  max_queue_delay_microseconds: 100
}
instance_group [{ count: 2, kind: KIND_GPU }]
```

On a CPU-only server, use `kind: KIND_CPU`.

For YOLO26n on one RTX PRO 6000 Blackwell, `max_batch_size: 16` with a 100 µs queue delay, with one or two instances, did not raise throughput beyond run-to-run variation over the configuration Triton completes by itself, at 1, 4 and 16 concurrent requests.

## Other Model Formats and Clients

- **TensorRT**: to serve an Ultralytics `.engine` file as a `tensorrt_plan` model, strip its [metadata header](../integrations/tensorrt.md#load-the-engine-outside-ultralytics) and build the engine with the exact TensorRT version of the Triton container, patch level included, for example TensorRT 11.5.0.61 in `26.11-py3`. The [NVIDIA DALI guide](nvidia-dali.md#step-3-configure-triton) shows a `tensorrt_plan` model configuration. This path was not run for this page.
- **TorchScript**: serve a TorchScript export with Triton's PyTorch backend, as shown in the [TorchScript integration](../integrations/torchscript.md#nvidia-triton-inference-server).
- **GPU preprocessing**: run letterbox resize and normalization on the server in a [DALI ensemble](nvidia-dali.md#triton-inference-server-with-dali).
- **C++ client**: the [Triton C++ example](https://github.com/ultralytics/ultralytics/tree/main/examples/cpp/Triton) runs Ultralytics YOLO models on Triton over gRPC; the setup publishes its gRPC port `8001`. Its README lists the Triton client version it was written for; it did not build against the client libraries of the `26.11-py3-sdk` container (Triton 2.75.0).

## Performance

Measured on one RTX PRO 6000 Blackwell in a shared host with YOLO26n, `perf_analyzer`, 640x640 inputs and one image per request, in two passes; the run with two instances at 16 concurrent requests completed only one pass. Throughput varied between passes on that host, so only differences larger than that variation are stated:

- On the RTX PRO 6000 Blackwell at 16 concurrent requests, the setup's FP16 TensorRT path served at least 2.6 times the throughput of FP32 ONNX Runtime CUDA without the TensorRT accelerator. With the batching Triton enables by default, FP32 ONNX Runtime CUDA served fewer images per second at 4 concurrent requests than at 1, in both passes.
- With one request at a time on the same GPU, every path served 179 to 259 images per second; sending the 4.9 MB FP32 input takes a large share of each call.
- HTTP and gRPC were within run-to-run variation of each other.

### Engine Builds and Warm-Up

With the TensorRT accelerator, Triton builds the engine on the first request rather than at start-up, and rebuilds it when a request arrives at an input size outside the sizes it was built for: in the cold run, the first `boats.jpg` request (`[1, 3, 384, 640]`) after a `bus.jpg` request (`[1, 3, 640, 480]`) took 21 seconds. The setup caches the engine in the model's version directory, so after a restart the first request took 1.0 seconds. Validating 500 COCO images, whose letterbox sizes vary, with `batch=1` took 63 to 81 seconds through the TensorRT accelerator against 7 to 10 seconds through ONNX Runtime CUDA, most likely because of these rebuilds. Send warm-up requests at your production image sizes before taking traffic, or export with a fixed `imgsz` (without `dynamic=True`): the client then pads every image to the export size and sends one image per request, and the engine is built once.

## Limitations and Troubleshooting

- **`NotImplementedError: 'YOLO' model does not support 'predict' mode for 'None' task.`**: pass `task=` when you load the Triton URL.
- **Wrong results for semantic, depth, classify or OBB**: pass the export `imgsz` for a dynamic export; see [Running Inference](#running-inference).
- **The server exits with `Error parsing text-format inference.ModelConfig` and `failed to load all models`**: a class name with a quote broke the metadata line in `config.pbtxt`, for example `Message type "inference.ModelParameter" has no field named "carpenter".` for the class `carpenter's_kit` of the Ultralytics YOLO26 classify model. Write the metadata with `json.dumps`, as the setup does.
- **Pose fails with `RuntimeError: split_with_sizes expects split_sizes have only non-negative entries, but got split_sizes=[4, 999, -947]`**: `config.pbtxt` has no Ultralytics metadata; add it as the setup does.
- **`InferenceServerException: [404] Request for unknown model: 'v2' is not found`**: the URL contained Triton's REST path, as in `http://127.0.0.1:8000/v2/models/yolo`; use `http://127.0.0.1:8000/yolo`.
- **`https://` URLs** are treated as files to download and fail with `ConnectionError: ❌  Download failure for https://127.0.0.1:8000/yolo. Retry limit reached.`; use `http://` or `grpc://`.
- **Server not running**: HTTP fails with `ConnectionRefusedError`, gRPC with `InferenceServerException: [StatusCode.UNAVAILABLE] failed to connect to all addresses; last error: UNKNOWN: ipv4:127.0.0.1:8001: Failed to connect to remote host: Connection refused`. The setup stops with `CalledProcessError` when the container does not start, for example when the GPU flag names no available GPU; run the cleanup block before running the setup again, because the failed container keeps the name `triton_server`. The setup raises `RuntimeError` when the model is not ready within 120 seconds; `docker logs triton_server`, or `podman logs triton_server` with `runtime = "podman"`, shows why.
- **`batch-size must be <= 4`**, also from `model.val()` with the default `batch=16`: pass `batch=4` or raise `max_batch_size`; see [Dynamic Batching and Instances](#dynamic-batching-and-instances).
- **Root-owned files**: the container runs as root and writes the TensorRT engine cache into `tmp/triton_repo/yolo/1` as root. Delete them through a container, or add `--user $(id -u):$(id -g)` to the `run` command.
- **`pip install tritonclient[all]`** pulls `perf-analyzer`, whose 2.61.0 wheels need Linux with glibc 2.39 or newer and Python 3.10 or newer. On other systems, such as macOS, pip falls back to an older tritonclient (2.36.0 with Python 3.14 on macOS). Install `tritonclient[http,grpc]`, which is all Ultralytics needs.
- **Jetson** and **Podman** were not run for this page.

For other errors, see the [Common Issues guide](yolo-common-issues.md).

## About Triton Inference Server

[Triton Inference Server](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/index.html), formerly TensorRT Inference Server, serves models of several frameworks from one server instance; the `26.11-py3` container has backends for [PyTorch](https://www.ultralytics.com/glossary/pytorch), [ONNX](../integrations/onnx.md), [OpenVINO](../integrations/openvino.md), [TensorRT](../integrations/tensorrt.md) and Python. Started with `--model-control-mode=poll` or `explicit`, it loads and unloads models without a restart; it also runs ensembles of several models and keeps model versions for A/B testing and rolling updates.

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/NQDtfSi5QF4"
    title="Getting Started with NVIDIA Triton Inference Server" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> Getting Started with NVIDIA Triton Inference Server.
</p>

## FAQ

### How do I set up Ultralytics YOLO26 with NVIDIA Triton Inference Server?

Export the Ultralytics YOLO26 model to ONNX, place it in a Triton model repository with a `config.pbtxt` that carries the Ultralytics metadata, start the Triton container, and load `YOLO("http://127.0.0.1:8000/yolo", task="detect")`. The [Quickstart](#quickstart) does all four steps.

### What benefits does using Ultralytics YOLO26 with NVIDIA Triton Inference Server offer?

Triton adds server features around Ultralytics YOLO26 models:

- **Scalable AI Inference**: Triton serves multiple models from a single server instance and, with `--model-control-mode=poll` or `explicit`, loads and unloads them without a restart.
- **High Performance**: the TensorRT accelerator runs Ultralytics YOLO26 on NVIDIA GPUs; see [Performance](#performance).
- **Ensemble and Model Versioning**: Triton's ensemble mode combines multiple models, and its model versioning supports A/B testing and rolling updates.
- **Dynamic Batching**: Triton batches concurrent requests for a dynamic ONNX export on its own; see [Dynamic Batching and Instances](#dynamic-batching-and-instances).
- **Simplified Deployment**: Ultralytics [loads a Triton endpoint like a local model](#running-inference), so you can adopt Triton without rewriting your inference code.

### Why should I export my YOLO26 model to ONNX format before using Triton Inference Server?

Triton serves Ultralytics ONNX exports with its ONNX Runtime backend on the GPU, optionally through the TensorRT accelerator shown in the setup, or on the CPU. Triton builds the TensorRT engine from the ONNX file on the server GPU, so you do not rebuild the export for each GPU or TensorRT version. The engine keeps the ONNX model's precision, which is why the setup exports with `quantize=16` for FP16. For ONNX export options, see the [ONNX integration](../integrations/onnx.md).

### Why is the first request to Ultralytics YOLO26 on Triton slow?

Ultralytics YOLO26 served through the TensorRT accelerator waits for Triton to build the TensorRT engine on the first request and again for each new range of input sizes: 14.9 seconds for YOLO26n on the first request on an RTX PRO 6000 Blackwell. Send warm-up requests at your production image sizes before serving traffic; see [Engine Builds and Warm-Up](#engine-builds-and-warm-up).
