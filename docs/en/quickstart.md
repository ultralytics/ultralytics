---
title: "Install Ultralytics YOLO and Run Your First Prediction"
comments: true
description: Install Ultralytics YOLO with pip, conda, Docker, or from source, then run your first prediction with a pretrained YOLO26 model from the CLI or Python.
keywords: Install Ultralytics, Ultralytics, YOLO26, YOLO11, pip install ultralytics, conda, Docker, quickstart, yolo predict, object detection
---

# Install Ultralytics

Install [Ultralytics](https://pypi.org/project/ultralytics/) in a Python environment, then run your first prediction in the [terminal](#use-ultralytics-with-cli) or [Python](#use-ultralytics-with-python). See [pyproject.toml](https://github.com/ultralytics/ultralytics/blob/main/pyproject.toml) for dependencies. Choose **Headless** for a server without a display or **Git clone** to edit the source.

To try YOLO in a browser, [open the YOLO26 notebook in Colab](https://colab.research.google.com/github/ultralytics/ultralytics/blob/main/examples/tutorial.ipynb) and run **Setup** and **Predict**. See the [Colab guide](integrations/google-colab.md) to select a GPU and save checkpoints.

!!! example "Install"

    === "Pip (recommended)"

        Install or update the [ultralytics](https://pypi.org/project/ultralytics/) package in a Python>=3.8 environment with PyTorch>=1.8:

        ```bash
        pip install -U ultralytics
        ```

        [Ultralytics Plots](reference/utils/plots.md) draws charts for training, validation, tuning, and Analytics. Set `plots=False` to skip training and validation plots.

        For the latest development version, install directly from the [Ultralytics GitHub repository](https://github.com/ultralytics/ultralytics):

        ```bash
        pip install git+https://github.com/ultralytics/ultralytics.git@main
        ```

    === "Conda"

        Install from [conda-forge](https://anaconda.org/conda-forge/ultralytics) into a new environment, creating it with Python in the same command so conda resolves current, compatible versions together:

        ```bash
        conda create --name ultralytics-env -c conda-forge python=3.11 ultralytics -y
        conda activate ultralytics-env
        ```

        In a CUDA environment, add `torchvision` and the `pytorch-gpu` metapackage to the same command so conda resolves matching CUDA-enabled builds. PyTorch no longer publishes new releases to the `pytorch` conda channel, so install everything from conda-forge:

        ```bash
        conda create --name ultralytics-env -c conda-forge python=3.11 ultralytics torchvision pytorch-gpu -y
        conda activate ultralytics-env
        ```

        See the [Conda Quickstart Guide](guides/conda-quickstart.md) for environment setup, the libmamba solver, and the Conda Docker image.

    === "Docker"

        Run the package in an isolated container with the official images on [Docker Hub](https://hub.docker.com/r/ultralytics/ultralytics):

        ```bash
        # Pull the latest ultralytics image and run it with GPU support
        sudo docker pull ultralytics/ultralytics:latest
        sudo docker run -it --ipc=host --device nvidia.com/gpu=all ultralytics/ultralytics:latest
        ```

        On Linux, CDI device requests require Docker >= 28.2.0 and NVIDIA Container Toolkit >= 1.18; the legacy `--gpus all` flag can lose GPU access after host daemon reloads, so use `--device` instead. See the [Docker Quickstart Guide](guides/docker-quickstart.md) for the [full image table](guides/docker-quickstart.md#installing-ultralytics-docker-images) (CPU, export, ARM64, and JetPack variants), host driver requirements, and volume mounts.

    === "Git clone"

        Clone the repository and install it in editable mode (`-e`) to run the latest source or develop locally:

        ```bash
        git clone https://github.com/ultralytics/ultralytics
        cd ultralytics
        pip install -e .
        ```

        To work from a fork or pin a custom branch in another project, see [Development Installation](help/contributing.md#development-installation).

    === "Headless"

        On servers without a display (cloud VMs, containers, CI pipelines), install the variant that depends on `opencv-python-headless` to avoid `libGL` errors:

        ```bash
        pip install ultralytics-opencv-headless
        ```

        It provides the same functionality and API as `ultralytics`, minus OpenCV's GUI components.

!!! tip

    [PyTorch](https://www.ultralytics.com/glossary/pytorch) requirements vary by operating system and CUDA version. To use a specific build, install PyTorch first by following the [PyTorch installation instructions](https://pytorch.org/get-started/locally/), then install `ultralytics`. For AMD GPUs on Linux, install a ROCm build of PyTorch as described in the [AMD integration guide](integrations/amd.md#installation).

## Use Ultralytics with CLI

Run your first prediction from the terminal with the `yolo` command:

```bash
yolo predict model=yolo26n.pt source=https://ultralytics.com/images/bus.jpg
```

The CLI downloads the weights and sample image. Open `bus.jpg` in the output directory printed by the command (normally `runs/detect/predict` on a first run). Replace the URL with a file or directory, or use a webcam on a machine with a display.

```bash
yolo predict model=yolo26n.pt source=0 show=True
```

`predict` is the **mode**, what to do with the model: `train`, `val`, `predict`, `export`, `track`, or `benchmark`. The **task** (`detect`, `segment`, `semantic`, `depth`, `classify`, `pose`, or `obb`) is read from the model file, so the `yolo TASK MODE ARGS` syntax usually needs only the mode plus `arg=value` pairs such as `imgsz=640`. See the [CLI Guide](usage/cli.md) for every mode and the [Configuration](usage/cfg.md) page for all arguments.

## Use Ultralytics with Python

The same prediction in Python:

```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")  # load a pretrained YOLO26n detection model
results = model("https://ultralytics.com/images/bus.jpg", save=True)  # predict and save the annotated image
```

`results` is a list of [Results](modes/predict.md#working-with-results) objects, one per image, carrying boxes, masks, keypoints, or class probabilities depending on the task. The [Python Guide](usage/python.md) covers training, validation, export, and tracking with the same `YOLO` class.

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/_a7cVL9hqnk"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> Ultralytics YOLO Quick Start Guide
</p>

## Ultralytics Settings

Persistent settings such as the datasets, weights, and runs directories, the [Ultralytics Platform](https://platform.ultralytics.com) API key, and experiment-logger toggles live in a JSON file managed with `yolo settings`. See the [Settings](usage/settings.md) page to view, change, or reset them, or to [keep them separate per project](usage/settings.md#keep-settings-separate-per-project).

## What's Next

Choose a [task](tasks/index.md), compare [YOLO26 sizes](models/yolo26.md), and try the [pretrained models on Platform](https://platform.ultralytics.com/ultralytics/yolo26). For custom training, [format your dataset](datasets/index.md) and follow [Train mode](modes/train.md). The [Modes guide](modes/index.md) covers validation, prediction, export, tracking, and benchmarking. On [NVIDIA Jetson](guides/nvidia-jetson.md), match the PyTorch build to your JetPack version.

Using a coding assistant? [Install Agent Skills](integrations/agent-skills.md#installation) and ask it to adapt the prediction example above to your own images. To work with datasets and models in your Platform account, [connect the MCP server](platform/mcp.md#connect).

For a look ahead, explore [YOLO27 (Coming Soon)](models/yolo27.md). Its models are not yet available; the examples above use the released YOLO26 family.

## FAQ

### Why is the yolo command missing after installation?

Activate the environment where you installed the package and run `python -m pip show ultralytics`. If Python finds the package, check that the environment’s executable directory is on your `PATH`. With `ultralytics>=8.4.255`, you can also replace `yolo` with `python -m ultralytics`. See [common installation issues](guides/yolo-common-issues.md).

### How do I install Ultralytics using pip?

Run `python -m pip install -U ultralytics` in your active environment. Check the installation with `yolo checks`.

### Can I install Ultralytics YOLO using conda?

Yes. The Conda tab above creates an isolated environment with Python and Ultralytics from conda-forge. See the [Conda guide](guides/conda-quickstart.md) for GPU setup.

### What are the advantages of using Docker to run Ultralytics YOLO?

Docker packages dependencies with the application. Use the [Docker guide](guides/docker-quickstart.md) to choose an image and mount your data so results persist after the container exits.

### How do I clone the Ultralytics repository for development?

Use the Git clone tab above and run `pip install -e .` inside the repository. See [development installation](help/contributing.md#development-installation) for forks and branches.

### Why should I use Ultralytics YOLO CLI?

Use the [CLI](usage/cli.md) for shell scripts or one-off jobs. Use [Python](usage/python.md) when your application needs to read boxes, masks, or other prediction outputs.

### Is Ultralytics YOLO open source?

Yes. The `ultralytics` package is open source under AGPL-3.0, which requires open-sourcing your entire project under AGPL-3.0. If you build on Ultralytics YOLO and keep your project closed-source, you need an Ultralytics Enterprise License. This applies unless you hold rights to use Ultralytics YOLO under a separate agreement with Ultralytics or one of its authorized licensees. See the [YOLO licensing overview](index.md#yolo-licenses-how-is-ultralytics-yolo-licensed) before you integrate the package, or use the [license checker for Ultralytics YOLO projects](https://www.ultralytics.com/license#license-qualification-survey). For a full walkthrough of internal tools, SaaS and embedded use, read [Is YOLO free for commercial use?](https://www.ultralytics.com/blog/is-yolo-free-for-commercial-use).
