---
title: YOLO26 with NVIDIA Triton Inference Server
comments: true
description: Deploy Ultralytics YOLO26 on NVIDIA Triton Inference Server by exporting to ONNX, building a model repository with TensorRT acceleration, and running inference.
keywords: Triton Inference Server, YOLO26, Ultralytics, NVIDIA, deep learning, AI model deployment, ONNX, scalable inference
---

# Triton Inference Server with Ultralytics YOLO26

The [Triton Inference Server](https://developer.nvidia.com/dynamo-triton) (formerly known as TensorRT Inference Server) is an open-source software solution developed by NVIDIA. It provides a cloud inference solution optimized for NVIDIA GPUs. Triton simplifies [model serving](https://www.ultralytics.com/glossary/model-serving) at scale in production. Integrating [Ultralytics YOLO26](../models/yolo26.md) with Triton Inference Server allows you to deploy scalable, high-performance [deep learning](https://www.ultralytics.com/glossary/deep-learning-dl) inference workloads. This guide provides steps to set up and test the integration.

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

## What is Triton Inference Server?

Triton Inference Server is designed to deploy a variety of AI models in production. It supports a wide range of deep learning and [machine learning](https://www.ultralytics.com/glossary/machine-learning-ml) frameworks, including [PyTorch](https://www.ultralytics.com/glossary/pytorch), [TensorFlow](../integrations/tf-savedmodel.md), [ONNX](../integrations/onnx.md), [OpenVINO](../integrations/openvino.md), [TensorRT](../integrations/tensorrt.md) and many others. Its primary use cases are:

- Serving multiple models from a single server instance
- Dynamic model loading and unloading without server restart
- Ensemble inference, allowing multiple models to be used together to achieve results
- Model versioning for A/B testing and rolling updates

## Prerequisites

Ensure you have the following prerequisites before proceeding:

- Docker (>= 28.2.0, with [NVIDIA Container Toolkit](docker-quickstart.md) >= 1.18 for CDI GPU access) or Podman installed on your machine
- Install `ultralytics`:
    ```bash
    pip install ultralytics
    ```
- Install `tritonclient`:
    ```bash
    pip install tritonclient[all]
    ```

## Setting Up Triton Inference Server

Run this full setup block to export Ultralytics YOLO26 to ONNX, build the Triton model repository, and start Triton Inference Server:

!!! note

    Use the `runtime` switch in the script to choose your container engine:

    - Set `runtime = "docker"` for Docker
    - Set `runtime = "podman"` for Podman

```python
import contextlib
import subprocess
import time
from pathlib import Path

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

# Create config file
(triton_model_path / "config.pbtxt").touch()

data = """
# Add metadata
parameters {
  key: "metadata"
  value {
    string_value: "%s"
  }
}

# Enable TensorRT acceleration (requires a GPU and TensorRT-enabled Triton; remove this block for CPU-only serving)
# The first run will be slow due to TensorRT engine conversion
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
        value: "/models/yolo/1"
      }
    }
  }
}
""" % metadata[0]  # noqa

with open(triton_model_path / "config.pbtxt", "w") as f:
    f.write(data)

# 3) Running Triton Inference Server

# Define image https://catalog.ngc.nvidia.com/orgs/nvidia/containers/tritonserver
tag = "nvcr.io/nvidia/tritonserver:26.11-py3"

subprocess.call(f"{runtime} pull {tag}", shell=True)

# CDI GPU request works identically on Docker and Podman
gpu_flags = "--device nvidia.com/gpu=all"

container_name = "triton_server"

# Note: The :z flag on the volume mount is necessary for systems with SELinux (like Fedora/RHEL)
subprocess.call(
    f"{runtime} run -d --rm --name {container_name} {gpu_flags} -v {triton_repo_path.absolute()}:/models:z -p 8000:8000 {tag} tritonserver --model-repository=/models",
    shell=True,
)

# Wait for the Triton server to start
triton_client = InferenceServerClient(url="127.0.0.1:8000", verbose=False, ssl=False)

# Wait until model is ready
for _ in range(10):
    with contextlib.suppress(Exception):
        assert triton_client.is_model_ready(model_name)
        break
    time.sleep(1)
```

## Running Inference

Run inference using the Triton Server model:

```python
from ultralytics import YOLO

# Load the Triton Server model
model = YOLO("http://127.0.0.1:8000/yolo", task="detect")

# Run inference on the server
results = model("path/to/image.jpg")
```

Clean up the container:

```python
import subprocess

runtime = "docker"  # set to "podman" to use Podman
container_name = "triton_server"  # Kill the named container
subprocess.call(f"{runtime} kill {container_name}", shell=True)
```

## Other Model Formats and Clients

- **TensorRT**: to serve an Ultralytics `.engine` file as a `tensorrt_plan` model, strip its [metadata header](../integrations/tensorrt.md#load-the-engine-outside-ultralytics) and build the engine with the same TensorRT version as the Triton container, for example TensorRT 11.5 in `26.11-py3`. The [NVIDIA DALI guide](nvidia-dali.md#step-3-configure-triton) shows a `tensorrt_plan` model configuration.
- **TorchScript**: serve a TorchScript export with Triton's PyTorch backend, as shown in the [TorchScript integration](../integrations/torchscript.md#nvidia-triton-inference-server).
- **GPU preprocessing**: run letterbox resize and normalization on the server in a [DALI ensemble](nvidia-dali.md#triton-inference-server-with-dali).
- **C++ client**: the [Triton C++ example](https://github.com/ultralytics/ultralytics/tree/main/examples/cpp/Triton) runs Ultralytics YOLO models on Triton over gRPC; publish port `8001` with `-p 8001:8001` when starting the container above.

You can now deploy and run Ultralytics YOLO26 models on [Triton Inference Server](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/index.html) for scalable, high-performance inference. If you prefer managed hosting, Ultralytics Platform offers [dedicated deployment endpoints](../platform/deploy/endpoints.md).

## FAQ

### How do I set up Ultralytics YOLO26 with NVIDIA Triton Inference Server?

Export the model to ONNX, place it in a Triton model repository with a `config.pbtxt` that carries the Ultralytics metadata, and start the Triton container. See [Setting Up Triton Inference Server](#setting-up-triton-inference-server) and [Running Inference](#running-inference).

### What benefits does using Ultralytics YOLO26 with NVIDIA Triton Inference Server offer?

Integrating Ultralytics YOLO26 with NVIDIA Triton Inference Server provides several advantages:

- **Scalable AI Inference**: Triton allows serving multiple models from a single server instance, supporting dynamic model loading and unloading, making it highly scalable for diverse AI workloads.
- **High Performance**: Optimized for NVIDIA GPUs, Triton Inference Server ensures high-speed inference operations, perfect for real-time applications such as [object detection](https://www.ultralytics.com/glossary/object-detection).
- **Ensemble and Model Versioning**: Triton's ensemble mode enables combining multiple models to improve results, and its model versioning supports A/B testing and rolling updates.
- **Dynamic Batching**: for a model exported with a dynamic batch dimension, a `dynamic_batching` block in `config.pbtxt` lets Triton group concurrent requests into batches to improve throughput.
- **Simplified Deployment**: Ultralytics [loads a Triton endpoint like a local model](#running-inference), so you can adopt Triton without rewriting your inference code.

### Why should I export my YOLO26 model to ONNX format before using Triton Inference Server?

Triton serves ONNX models with its ONNX Runtime backend on the GPU, optionally through the TensorRT accelerator shown in the setup, or on the CPU. Triton builds the TensorRT engine from the ONNX file on the server GPU, so you do not rebuild the export for each GPU or TensorRT version. The engine keeps the ONNX model's precision, which is why the setup exports with `quantize=16` for FP16. For ONNX export options, see the [ONNX integration](../integrations/onnx.md).

### Can I run inference using the Ultralytics YOLO26 model on Triton Inference Server?

Yes, you can run inference using the Ultralytics YOLO26 model on NVIDIA Triton Inference Server. Once your model is set up in the Triton Model Repository and the server is running, you can load and run inference on your model as follows:

```python
from ultralytics import YOLO

# Load the Triton Server model
model = YOLO("http://127.0.0.1:8000/yolo", task="detect")

# Run inference on the server
results = model("path/to/image.jpg")
```

This approach allows you to leverage Triton's optimizations while using the familiar Ultralytics YOLO interface.
