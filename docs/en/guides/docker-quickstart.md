---
comments: true
title: YOLO Docker Quickstart for CPU and NVIDIA or AMD GPUs
description: Run Ultralytics YOLO in Docker on CPU or NVIDIA and AMD GPUs, mount local data, persist training runs, and serve a local REST API.
keywords: Ultralytics, Docker, Quickstart Guide, YOLO Docker GPU, CPU support, GPU support, NVIDIA Docker, NVIDIA Container Toolkit, container setup, Docker environment, Docker Hub, YOLO inference server, REST API, FastAPI, Ultralytics projects
---

# Docker Quickstart Guide for Ultralytics

<p align="center">
  <img width="800" src="https://cdn.ul.run/i/d99e8da40d9d1fc1ed886265ec8676f0.avif" alt="Ultralytics Docker images on Docker Hub">
</p>

This guide shows how to set up a Docker environment for your Ultralytics projects. [Docker](https://www.docker.com/) is a platform for developing, shipping, and running applications in [containers](https://www.ultralytics.com/glossary/containerization), which ensures that the software runs the same regardless of where it's deployed.

[![Docker Image Version](https://img.shields.io/docker/v/ultralytics/ultralytics?sort=semver&logo=docker)](https://hub.docker.com/r/ultralytics/ultralytics)
[![Docker Pulls](https://img.shields.io/docker/pulls/ultralytics/ultralytics)](https://hub.docker.com/r/ultralytics/ultralytics)

## What You Will Learn

- Setting up Docker with NVIDIA support
- Installing Ultralytics Docker images
- Running Ultralytics in a Docker container with CPU or GPU support
- Using a display server with Docker to show Ultralytics detection results
- Mounting local directories into the container
- Serving YOLO predictions as a local REST API from the container

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/91sqzDRJYzA"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> How to Run Ultralytics YOLO26 with Docker | Training, Inference & Visualization 🚀
</p>

## Prerequisites

- Make sure Docker is installed on your system. If not, you can download and install it from [Docker's website](https://www.docker.com/products/docker-desktop/).
- For GPU acceleration, ensure that your system has an NVIDIA GPU and [NVIDIA drivers](https://docs.nvidia.com/datacenter/tesla/driver-installation-guide/index.html) installed. CPU images do not require NVIDIA hardware.
- If you are using NVIDIA Jetson devices, ensure that you have the appropriate JetPack version installed. Refer to the [NVIDIA Jetson guide](nvidia-jetson.md) for more details.

## Setting up Docker with NVIDIA Support (Optional)

First, verify that the NVIDIA drivers are properly installed by running:

```bash
nvidia-smi
```

### Installing NVIDIA Container Toolkit

Install the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/index.html) to enable GPU support in Docker containers:

=== "Ubuntu/Debian"

    ```bash
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg \
      && curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
      | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
        | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
    ```
    Update the package lists and install the NVIDIA Container Toolkit:

    ```bash
    sudo apt-get update
    ```

    ```bash
    sudo apt-get install -y nvidia-container-toolkit
    ```

=== "RHEL/CentOS/Fedora/Amazon Linux"

    ```bash
    curl -s -L https://nvidia.github.io/libnvidia-container/stable/rpm/nvidia-container-toolkit.repo \
      | sudo tee /etc/yum.repos.d/nvidia-container-toolkit.repo
    ```

    ```bash
    sudo dnf install -y nvidia-container-toolkit
    ```

=== "SLES/openSUSE"

    ```bash
    sudo zypper addrepo https://nvidia.github.io/libnvidia-container/stable/rpm/nvidia-container-toolkit.repo
    ```

    ```bash
    sudo zypper --gpg-auto-import-keys install -y nvidia-container-toolkit
    ```

### Verify CDI Devices with Docker

Run `nvidia-ctk cdi list` to ensure the GPU CDI devices are available (the toolkit's `nvidia-cdi-refresh` service generates and maintains the spec automatically on toolkit >= 1.18):

```bash
nvidia-ctk cdi list
```

You should see entries such as `nvidia.com/gpu=0` and `nvidia.com/gpu=all`. Discovered CDI devices also appear in `docker info`.

## Installing Ultralytics Docker Images

Ultralytics publishes the following images to [Docker Hub](https://hub.docker.com/r/ultralytics/ultralytics/tags). Each image is built from its linked Dockerfile by the [Docker publishing workflow](https://github.com/ultralytics/ultralytics/blob/main/.github/workflows/docker.yml).

| Tag                                                                                                           | Platform and purpose                                                                                                                 | Source                                                                                                                 |
| ------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------- |
| [`latest`](https://hub.docker.com/r/ultralytics/ultralytics/tags?name=latest)                                 | Linux AMD64 with CUDA for GPU training and inference                                                                                 | [`Dockerfile`](https://github.com/ultralytics/ultralytics/blob/main/docker/Dockerfile)                                 |
| [`latest-export`](https://hub.docker.com/r/ultralytics/ultralytics/tags?name=latest-export)                   | Linux AMD64 with CUDA and export dependencies for conversion and benchmarking                                                        | [`Dockerfile-export`](https://github.com/ultralytics/ultralytics/blob/main/docker/Dockerfile-export)                   |
| [`latest-amd`](https://hub.docker.com/r/ultralytics/ultralytics/tags?name=latest-amd)                         | Linux AMD64 with [ROCm](https://rocm.docs.amd.com/) and MIGraphX for AMD GPU training and inference                                  | [`Dockerfile-amd`](https://github.com/ultralytics/ultralytics/blob/main/docker/Dockerfile-amd)                         |
| [`latest-python`](https://hub.docker.com/r/ultralytics/ultralytics/tags?name=latest-python)                   | Lightweight Linux AMD64 Python 3.14 image for CPU inference                                                                          | [`Dockerfile-python`](https://github.com/ultralytics/ultralytics/blob/main/docker/Dockerfile-python)                   |
| [`latest-python-export`](https://hub.docker.com/r/ultralytics/ultralytics/tags?name=latest-python-export)     | Linux AMD64 Python 3.13 CPU image with export dependencies                                                                           | [`Dockerfile-python-export`](https://github.com/ultralytics/ultralytics/blob/main/docker/Dockerfile-python-export)     |
| [`latest-cpu`](https://hub.docker.com/r/ultralytics/ultralytics/tags?name=latest-cpu)                         | Linux AMD64 CPU image with Bash as the default command                                                                               | [`Dockerfile-cpu`](https://github.com/ultralytics/ultralytics/blob/main/docker/Dockerfile-cpu)                         |
| [`latest-jupyter`](https://hub.docker.com/r/ultralytics/ultralytics/tags?name=latest-jupyter)                 | Linux AMD64 CPU image with JupyterLab and Ultralytics tutorial notebooks                                                             | [`Dockerfile-jupyter`](https://github.com/ultralytics/ultralytics/blob/main/docker/Dockerfile-jupyter)                 |
| [`latest-arm64`](https://hub.docker.com/r/ultralytics/ultralytics/tags?name=latest-arm64)                     | Linux ARM64 Python 3.14 CPU image for Apple silicon, [Raspberry Pi](raspberry-pi.md), and other ARM64 systems                        | [`Dockerfile-arm64`](https://github.com/ultralytics/ultralytics/blob/main/docker/Dockerfile-arm64)                     |
| [`latest-nvidia-arm64`](https://hub.docker.com/r/ultralytics/ultralytics/tags?name=latest-nvidia-arm64)       | Linux ARM64 for [DGX Spark](nvidia-dgx-spark.md) and PyTorch on Thor (JetPack 7.1); bundled TensorRT lacks JetPack support           | [`Dockerfile-nvidia-arm64`](https://github.com/ultralytics/ultralytics/blob/main/docker/Dockerfile-nvidia-arm64)       |
| [`latest-jetson-jetpack6`](https://hub.docker.com/r/ultralytics/ultralytics/tags?name=latest-jetson-jetpack6) | Linux ARM64 for [NVIDIA Jetson](nvidia-jetson.md) devices running [JetPack 6](https://developer.nvidia.com/embedded/jetpack-sdk-61)  | [`Dockerfile-jetson-jetpack6`](https://github.com/ultralytics/ultralytics/blob/main/docker/Dockerfile-jetson-jetpack6) |
| [`latest-jetson-jetpack5`](https://hub.docker.com/r/ultralytics/ultralytics/tags?name=latest-jetson-jetpack5) | Linux ARM64 for [NVIDIA Jetson](nvidia-jetson.md) devices running [JetPack 5](https://developer.nvidia.com/embedded/jetpack-sdk-512) | [`Dockerfile-jetson-jetpack5`](https://github.com/ultralytics/ultralytics/blob/main/docker/Dockerfile-jetson-jetpack5) |
| [`latest-jetson-jetpack4`](https://hub.docker.com/r/ultralytics/ultralytics/tags?name=latest-jetson-jetpack4) | Linux ARM64 for [NVIDIA Jetson](nvidia-jetson.md) devices running [JetPack 4](https://developer.nvidia.com/embedded/jetpack-sdk-461) | [`Dockerfile-jetson-jetpack4`](https://github.com/ultralytics/ultralytics/blob/main/docker/Dockerfile-jetson-jetpack4) |
| [`latest-runner`](https://hub.docker.com/r/ultralytics/ultralytics/tags?name=latest-runner)                   | Linux AMD64 CUDA image for a self-hosted GitHub Actions GPU runner                                                                   | [`Dockerfile-runner`](https://github.com/ultralytics/ultralytics/blob/main/docker/Dockerfile-runner)                   |
| [`latest-runner-cpu`](https://hub.docker.com/r/ultralytics/ultralytics/tags?name=latest-runner-cpu)           | Linux AMD64 image for a self-hosted GitHub Actions CPU runner                                                                        | [`Dockerfile-runner-cpu`](https://github.com/ultralytics/ultralytics/blob/main/docker/Dockerfile-runner-cpu)           |

The AMD64 GPU images (`latest`, `latest-export`, and `latest-runner`) use PyTorch 2.16 and CUDA 13.2. Check the [host driver's CUDA support](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html) with `nvidia-smi` before launching them; installing a newer container does not upgrade the host driver. [CUDA 13 removes support](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html#deprecated-architectures) for Maxwell, Pascal, and Volta GPUs, including Tesla P100 and V100.

The Conda Dockerfile is available for [local builds](conda-quickstart.md#ultralytics-conda-docker-image); automated publishing of `latest-conda` is disabled, so that registry tag does not contain these updates.

The Python, CPU, Jupyter, ARM64, and CPU runner images use Python 3.14. The Python export image uses the `latest-python-3.13` base, built from the same `Dockerfile-python` with `--build-arg PYTHON_VERSION=3.13`, because CoreML and PaddlePaddle do not support Python 3.14 yet.

Tags beginning with `latest` track the most recently published main-branch build. Versioned tags replace the `latest` prefix with an Ultralytics release, such as `VERSION`, `VERSION-cpu`, or `VERSION-jetson-jetpack6`. Use a versioned tag for a reproducible environment.

To pull the latest image:

```bash
# Pull the latest Ultralytics image from Docker Hub
sudo docker pull ultralytics/ultralytics:latest
```

To build an image yourself instead, clone the repository and pass the matching Dockerfile from the table above, using the repository root as the build context:

```bash
# Build the CPU image locally from docker/Dockerfile-cpu
sudo docker build -t ultralytics/ultralytics:latest-cpu -f docker/Dockerfile-cpu .
```

## Running Ultralytics in Docker Container

Here's how to run the Ultralytics Docker container:

### Using only the CPU

```bash
# Run without GPU
sudo docker run -it --ipc=host ultralytics/ultralytics:latest-cpu
```

### Using GPUs

=== "NVIDIA"

    ```bash
    # Run with all GPUs
    sudo docker run -it --ipc=host --device nvidia.com/gpu=all ultralytics/ultralytics:latest

    # Run specifying which GPUs to use
    sudo docker run -it --ipc=host --device nvidia.com/gpu=2 --device nvidia.com/gpu=3 ultralytics/ultralytics:latest
    ```

=== "AMD (ROCm)"

    For AMD GPUs with [ROCm](https://rocm.docs.amd.com/) support on Linux, use the `latest-amd` image and pass the GPU devices:

    ```bash
    # Run with AMD GPU access
    sudo docker run -it --ipc=host --device=/dev/kfd --device=/dev/dri --group-add video ultralytics/ultralytics:latest-amd
    ```

    See the [AMD GPU guide](../integrations/amd.md#usage) for MIGraphX inference in this image.

The `-it` flag assigns a pseudo-TTY and keeps stdin open, allowing you to interact with the container. The `--ipc=host` flag enables sharing of host's IPC namespace, essential for sharing memory between processes. For NVIDIA GPUs, the `--device nvidia.com/gpu=...` flag grants access through [CDI](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html). For AMD GPUs, the `--device` flags grant access to the GPU kernel driver (`/dev/kfd`) and display render nodes (`/dev/dri`).

!!! warning "Use CDI instead of `--gpus all`"

    On Linux, CDI device requests require [Docker >= 28.2.0](https://docs.docker.com/engine/release-notes/28/#2820) (CDI enabled by default) and `nvidia-container-toolkit` >= 1.18 (automatic CDI spec generation). Upgrade older Linux hosts before running GPU containers. The legacy `--gpus all` flag can lose GPU access (`Failed to initialize NVML: Unknown Error`) when the host reloads systemd during routine package updates ([nvidia-container-toolkit#48](https://github.com/NVIDIA/nvidia-container-toolkit/issues/48)). CDI `--device` requests include the device nodes in the container configuration, so long-running containers such as training workers or CI runners keep GPU access across reloads.

    [Docker Desktop GPU support on Windows](https://docs.docker.com/desktop/features/gpu/) currently uses `--gpus all` with the WSL 2 backend because NVIDIA CDI devices are not available there. Windows does not use Linux systemd, so the daemon-reload failure above does not apply.

### Note on File Accessibility

To work with files on your local machine within the container, you can use Docker volumes:

```bash
# Mount a local directory into the container
sudo docker run -it --ipc=host --device nvidia.com/gpu=all -v /path/on/host:/path/in/container ultralytics/ultralytics:latest
```

Replace `/path/on/host` with the directory path on your local machine and `/path/in/container` with the desired path inside the Docker container.

### Persisting Training Outputs

Training outputs save to `/ultralytics/runs/<task>/<name>/` inside the container by default. Without mounting a host directory, outputs are lost when the container is removed.

To persist training outputs:

```bash
# Recommended: mount workspace and specify project path
sudo docker run --rm -it -v "$(pwd)":/w -w /w ultralytics/ultralytics:latest \
  yolo train model=yolo26n.pt data=coco8.yaml project=/w/runs
```

This saves all training outputs to `./runs` on your host machine.

## Serve YOLO as a Local REST API from the Container

Ultralytics images don't start an inference server on their own, but they include everything a small HTTP server needs except FastAPI, its Uvicorn server, and `python-multipart` for uploads. Save this [FastAPI](https://fastapi.tiangolo.com/) app as `app.py` in your working directory. It loads the model once at startup and returns each image's detections as JSON:

```python
# app.py
import io

from fastapi import FastAPI, UploadFile
from PIL import Image

from ultralytics import YOLO

app = FastAPI()
model = YOLO("yolo26n.pt")  # or the path to your own trained weights


@app.post("/predict")
async def predict(file: UploadFile):  # async, so requests run one at a time on the shared model
    """Run YOLO on one uploaded image and return its detections."""
    image = Image.open(io.BytesIO(await file.read()))
    results = model.predict(image, verbose=False)
    return results[0].summary()
```

Start a container that mounts the directory, installs those packages, and serves the app on port 8000. On Apple silicon and other ARM64 hosts, use the `latest-arm64` image; add `--device nvidia.com/gpu=all` and use the `latest` image to [run on NVIDIA GPUs](#using-gpus):

```bash
sudo docker run -d --name yolo-api --ipc=host -p 127.0.0.1:8000:8000 -v "$(pwd)":/w -w /w ultralytics/ultralytics:latest-cpu \
  bash -c "uv pip install --system fastapi uvicorn python-multipart && uvicorn app:app --host 0.0.0.0 --port 8000"
```

The first start installs the packages and downloads `yolo26n.pt` into the mounted directory. Follow it with `sudo docker logs -f yolo-api`, and once it shows `Uvicorn running on http://0.0.0.0:8000`, send an image from the host:

```bash
curl -F "file=@image.jpg" http://localhost:8000/predict
```

For a detection model, the response lists one object per detection with its `name`, `class`, `confidence`, and `box` coordinates in pixels. Other tasks add or replace fields, while `summary()` returns an empty list for depth models, so return their depth maps yourself, as described in [Working with Results](../modes/predict.md#working-with-results). FastAPI also serves interactive API docs at `http://localhost:8000/docs`.

`-p 127.0.0.1:8000:8000` publishes the port on the host's loopback interface only, because the server has no authentication or upload size limit. Publish it on other interfaces only behind a reverse proxy or gateway that adds them.

This server suits local testing. For production, choose the option that fits your traffic:

- **Your own container image**: the [Vertex AI deployment guide](vertex-ai-deployment-with-docker.md) extends the Ultralytics image with a FastAPI server that adds a health check and base64 image input, and the image runs on any container host.
- **Dedicated model serving**: [NVIDIA Triton Inference Server](triton-inference-server.md) serves an ONNX export on GPU or CPU, optionally accelerated with TensorRT on the GPU, with dynamic batching.
- **No servers to manage**: [Ultralytics Platform dedicated endpoints](../platform/deploy/endpoints.md) host your model behind an HTTPS API with scale-to-zero and monitoring.

## Run graphical user interface (GUI) applications in a Docker Container

!!! danger "Highly Experimental - User Assumes All Risk"

    The following instructions are experimental. Sharing an X11 socket with a Docker container poses [potential security risks](http://users.stat.umn.edu/~geyer/secure.html). Therefore, it's recommended to test this solution only in a controlled environment.

Docker is primarily used to containerize background applications and CLI programs, but it can also run graphical programs. In the Linux world, two main graphic servers handle graphical display: [X11](https://en.wikipedia.org/wiki/X_Window_System) (also known as the X Window System) and [Wayland](<https://en.wikipedia.org/wiki/Wayland_(protocol)>). Before starting, it's essential to determine which graphics server you are currently using. Run this command to find out:

```bash
env | grep -E -i 'x11|xorg|wayland'
```

Setup and configuration of an X11 or Wayland display server is outside the scope of this guide. If the above command returns nothing, then you'll need to start by getting either working for your system before continuing.

### Running a Docker Container with a GUI

!!! example

    ??? info "Use GPUs"

        If you're using [GPUs](#using-gpus), you can add the `--device nvidia.com/gpu=all` flag to the command.

    === "X11"

        If you're using X11, you can run the following command to allow the Docker container to access the X11 socket:

        ```bash
        xhost +local:docker && docker run -e DISPLAY=$DISPLAY \
          -v /tmp/.X11-unix:/tmp/.X11-unix \
          -v ~/.Xauthority:/root/.Xauthority \
          -it --ipc=host ultralytics/ultralytics:latest
        ```

        This command sets the `DISPLAY` environment variable to the host's display, mounts the X11 socket, and maps the `.Xauthority` file to the container. The [`xhost +local:docker`](https://linux.die.net/man/1/xhost) command allows the Docker container to access the X11 server.

    === "Wayland"

        For Wayland, use the following command:

        ```bash
        xhost +local:docker && docker run -e DISPLAY=$DISPLAY \
          -v $XDG_RUNTIME_DIR/$WAYLAND_DISPLAY:/tmp/$WAYLAND_DISPLAY \
          --net=host -it --ipc=host ultralytics/ultralytics:latest
        ```

        This command sets the `DISPLAY` environment variable to the host's display, mounts the Wayland socket, and allows the Docker container to access the Wayland server.

### Using Docker with a GUI

Ultralytics images ship headless OpenCV, so first install the GUI build of OpenCV and its system libraries inside the container:

```bash
apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libsm6
uv pip uninstall --system opencv-python-headless && uv pip install --system opencv-python
```

Now you can display graphical applications inside your Docker container. For example, you can run the following [CLI command](../usage/cli.md) to visualize the [predictions](../modes/predict.md) from a [YOLO26 model](../models/yolo26.md):

```bash
yolo predict model=yolo26n.pt show=True
```

??? info "Testing"

    A simple way to validate that the Docker group has access to the X11 server is to run a container with a GUI program like [`xclock`](https://xorg.freedesktop.org/archive/X11R6.8.1/doc/xclock.1.html) or [`xeyes`](https://xorg.freedesktop.org/archive/X11R7.5/doc/man/man1/xeyes.1.html). Alternatively, you can also install these programs in the Ultralytics Docker container to test the access to the X11 server of your GNU/Linux display server. If you run into any problems, consider setting the environment variable `-e QT_DEBUG_PLUGINS=1`. Setting this environment variable enables the output of debugging information, aiding in the troubleshooting process.

### When finished with Docker GUI

!!! warning "Revoke access"

    In both cases, don't forget to revoke access from the Docker group when you're done.

    ```bash
    xhost -local:docker
    ```

??? question "Want to view image results directly in the Terminal?"

    On Linux and macOS, you can [display image results in the VSCode integrated terminal](./view-results-in-terminal.md) using the `sixel` protocol.

You are now set up to [use Ultralytics](../quickstart.md) with Docker. To self-host the Ultralytics web application, see the [Platform On-Premise guide](../platform/integrations/on-premise.md).

## FAQ

### How do I set up Ultralytics with Docker?

To set up Ultralytics with Docker, first ensure that Docker is installed on your system. If you have an NVIDIA GPU, install the [NVIDIA Container Toolkit](#installing-nvidia-container-toolkit) to enable GPU support. Then, pull the latest [Ultralytics Docker image](#installing-ultralytics-docker-images) from Docker Hub using the following command:

```bash
sudo docker pull ultralytics/ultralytics:latest
```

### What are the benefits of using Ultralytics Docker images for machine learning projects?

Using Ultralytics Docker images ensures a consistent environment across different machines, replicating the same software and dependencies. This is particularly useful for collaborating across teams, running models on various hardware, and [keeping model deployments reproducible](https://www.ultralytics.com/blog/containerization-using-docker-to-streamline-model-deployment). Use `latest` for general NVIDIA GPU training or select the image matching your JetPack version for an NVIDIA Jetson device.

### How can I run Ultralytics YOLO in a Docker container with GPU support?

First, ensure that the [NVIDIA Container Toolkit](#installing-nvidia-container-toolkit) is installed and configured. Then, use the following command to run Ultralytics YOLO with GPU support:

```bash
sudo docker run -it --ipc=host --device nvidia.com/gpu=all ultralytics/ultralytics:latest # all GPUs
```

This command sets up a Docker container with [GPU access](#using-gpus), which you can limit to specific GPUs or switch to AMD ROCm.

### How do I visualize YOLO prediction results in a Docker container with a display server?

To visualize YOLO prediction results with a GUI in a Docker container, you need to allow Docker to access your display server. For systems running X11, the command is:

```bash
xhost +local:docker && docker run -e DISPLAY=$DISPLAY \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v ~/.Xauthority:/root/.Xauthority \
  -it --ipc=host ultralytics/ultralytics:latest
```

For systems running Wayland, use:

```bash
xhost +local:docker && docker run -e DISPLAY=$DISPLAY \
  -v $XDG_RUNTIME_DIR/$WAYLAND_DISPLAY:/tmp/$WAYLAND_DISPLAY \
  --net=host -it --ipc=host ultralytics/ultralytics:latest
```

Inside the container, install the GUI build of OpenCV before using `show=True`, as described in the [Run graphical user interface (GUI) applications in a Docker Container](#run-graphical-user-interface-gui-applications-in-a-docker-container) section.

### Can I mount local directories into the Ultralytics Docker container?

Yes, you can mount local directories into the Ultralytics Docker container using the `-v` flag:

```bash
sudo docker run -it --ipc=host --device nvidia.com/gpu=all -v /path/on/host:/path/in/container ultralytics/ultralytics:latest
```

Replace `/path/on/host` with the directory on your local machine and `/path/in/container` with the desired path inside the container. This setup allows you to work with your local files within the container. For more information, refer to the [Note on File Accessibility](#note-on-file-accessibility) section.
