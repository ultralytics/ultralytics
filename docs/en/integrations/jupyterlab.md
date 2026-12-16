---
title: Train YOLO26 Models with JupyterLab
comments: true
description: Train Ultralytics YOLO26 in JupyterLab on your own computer or a GPU server. Install in one venv, pick the right kernel, use device=mps on a Mac, resume from last.pt, and connect over an SSH tunnel.
keywords: YOLO26, JupyterLab, Ultralytics, Jupyter Notebook, ipykernel, model training, Apple silicon MPS, remote server, SSH tunnel, resume training
---

# A Guide on How to Use JupyterLab to Train Your YOLO26 Models

[JupyterLab](https://jupyter.org) is Project Jupyter's web editor for notebooks, terminals and files. It runs on your own computer or on a server you connect to, and the notebook's kernel uses that machine's CPU and GPU. [Ultralytics YOLO26](../models/yolo26.md) trains in a JupyterLab notebook with the same Python code as in a script. Download the [YOLO26 tutorial notebook](https://github.com/ultralytics/ultralytics/blob/main/examples/tutorial.ipynb) into the folder you start JupyterLab from and open it, or follow the steps below in a new notebook.

## At a Glance

| Property              | Details                                                                                                                                                                           |
| --------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Account               | None: JupyterLab runs on your computer or on a server you reach over SSH                                                                                                          |
| GPU                   | The GPU of the machine that runs the kernel: an NVIDIA GPU with CUDA, an AMD GPU with a [ROCm build of PyTorch](amd.md), or an Apple silicon GPU with `device="mps"`              |
| Session limit         | None: a kernel runs until you shut it down or stop JupyterLab                                                                                                                     |
| Storage that persists | The disk of that machine: runs go to `runs_dir`, downloaded weights to the notebook's folder                                                                                      |
| Datasets              | Any local path; datasets that Ultralytics downloads go to `datasets_dir` in the [Ultralytics settings](../usage/settings.md); `yolo settings` shows it                            |
| Tested with           | Ultralytics 8.4.240, JupyterLab 4.7.0 and 4.6.7, PyTorch 2.15.0 and 2.14.1, Python 3.10, 3.12 and 3.13 on macOS (Apple M4) and Ubuntu 24.04, on the CPU and NVIDIA RTX 6000D GPUs |

## Quickstart

### Set Up the Runtime

Install JupyterLab and Ultralytics into one virtual environment and start JupyterLab from it, so the notebook kernel, `%pip` and `!` commands all use that environment:

```bash
python3 -m venv yolo-env
source yolo-env/bin/activate
pip install jupyterlab ultralytics
jupyter lab
```

| Requirement  | Version                                                    |
| ------------ | ---------------------------------------------------------- |
| Python       | 3.8 or newer for `ultralytics`                             |
| `jupyterlab` | 4.7.0 needs Python 3.11 or newer; 4.6.7 ran on Python 3.10 |
| `torch`      | 1.8 or newer                                               |

These commands were run on macOS and Linux, not on Windows, where the environment is activated with a different command listed in the [venv documentation](https://docs.python.org/3/library/venv.html#how-venvs-work). JupyterLab opens in your browser. Choose **File > New > Notebook** with the **Python 3 (ipykernel)** kernel, then check which Python the kernel runs and what Ultralytics sees:

```python
import sys

import ultralytics

print(sys.executable)
ultralytics.checks()
```

`print(sys.executable)` prints a path inside `yolo-env/bin`, and `ultralytics.checks()` names the device, for example `CPU (Apple M4)` or `CUDA:0 (NVIDIA RTX 6000D, 85042MiB)`. The first time Ultralytics runs, it also prints that it created its settings file.

### Run a First Prediction

Ultralytics YOLO26 detects objects in an image in one cell:

```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
result = model("https://ultralytics.com/images/bus.jpg")[0]
print(result.boxes.xyxy)
result.plot(pil=True)
```

The last line shows the annotated image under the cell. Ultralytics YOLO26 downloads `yolo26n.pt` and `bus.jpg` into the notebook's folder. See [prediction results](../modes/predict.md) for classes and confidence scores.

![Ultralytics YOLO26 detections on bus.jpg shown under a JupyterLab notebook cell](https://cdn.ul.run/i/19a2ce9d8afbb94f39f8703e7b74450c.avif)

## Train a Model

Train Ultralytics YOLO26 on [COCO8](../datasets/detect/coco8.md) first, an eight-image dataset for checking that the whole [training](../modes/train.md) pipeline runs. It is too small to judge accuracy.

```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
results = model.train(data="coco8.yaml", epochs=3, imgsz=320, batch=4)
print(model.trainer.save_dir)
```

Assigning the result to a variable keeps the cell from printing the whole metrics object. The first run saves to `runs/detect/train`, the next one to `train-2`, and `print(model.trainer.save_dir)` shows the full path; [where training results are saved](../modes/train.md#where-training-results-are-saved) explains where the `runs` folder is.

Ultralytics trains on the first GPU that `torch.cuda` reports, NVIDIA or AMD with a ROCm build of PyTorch, and on the CPU otherwise, including on a Mac. Pass `device="mps"` to train on an [Apple silicon GPU](../modes/train.md#apple-silicon-mps-training). To train on several GPUs of one machine, pass `device=[0, 1]`: the cell runs [multi-GPU training](../modes/train.md#multi-gpu-training) in separate processes and returns the final metrics as a `dict`, so read the run folder from `model.trainer.save_dir`.

### Use Your Own Dataset

To train Ultralytics YOLO26 on your own images, the images and labels must follow the [YOLO dataset format](../datasets/detect/index.md). Write a dataset YAML whose `path` is the absolute path of the folder that holds `images` and `labels`, and list your classes under `names`:

```python
from pathlib import Path

from ultralytics import YOLO

Path("data.yaml").write_text("""
path: /path/to/my-dataset # replace with your dataset folder
train: images/train
val: images/val
names:
  0: person
  1: helmet
""")

model = YOLO("yolo26n.pt")
results = model.train(data="data.yaml", epochs=100, imgsz=640)
```

## Save Results and Resume

A run's files stay on the disk after the kernel stops. To copy `best.pt` to another computer, right-click it in the file browser and choose **Download**.

To stop training, choose **Kernel > Interrupt Kernel** or press `I` twice in command mode. `weights/last.pt` holds the last finished epoch. [Resume](../modes/train.md#resuming-interrupted-trainings) Ultralytics YOLO26 training in the same kernel or after **Kernel > Restart Kernel**. Replace `train` with the folder of the interrupted run, such as `train-2`:

```python
from ultralytics import YOLO

model = YOLO("runs/detect/train/weights/last.pt")
results = model.train(resume=True)
```

Training prints a line such as `Resuming training runs/detect/train/weights/last.pt from epoch 2 to 3 total epochs` and continues in the same folder. Only an interrupted run can resume: on a finished run, `resume=True` [starts a new training](../modes/train.md#continue-training-after-early-stopping) in a new folder.

## Run on a Remote Server

To train on a GPU server, run JupyterLab there and open it through an SSH tunnel. Start it inside [tmux](https://github.com/tmux/tmux/wiki), because JupyterLab, its kernels and any training in them stop when the interactive SSH session that started JupyterLab closes:

```bash
ssh -L 8888:localhost:8888 user@server
tmux new -s jupyter
source yolo-env/bin/activate
jupyter lab --no-browser --port 8888
```

Open the `http://localhost:8888/lab?token=...` address that JupyterLab prints in the browser on your computer. If port 8888 is taken on the server, JupyterLab logs `The port 8888 is already in use, trying another port.` and prints a different port: reconnect with that port in `-L`. If JupyterLab already runs on port 8888 on your computer, ssh prints `bind [127.0.0.1]:8888: Address already in use` and logs in without the tunnel: stop the local JupyterLab, or forward another local port such as `-L 8889:localhost:8888` and open `http://localhost:8889`. Press `Ctrl+B`, then `D`, to leave tmux running, and `tmux attach -t jupyter` to return to it.

Closing the browser tab does not stop training. The reopened notebook does not show output printed while it was closed, so follow the run in its `results.csv`. To view [TensorBoard](tensorboard.md#view-tensorboard-on-a-remote-machine) from a remote server, forward its port as well.

The [`latest-jupyter` Docker image](../guides/docker-quickstart.md), a Linux AMD64 CPU image, starts JupyterLab with Ultralytics and the tutorial notebook installed. It saves runs to `/data/runs` inside the container, and they are deleted when the container is removed unless you mount a folder there with `-v`:

```bash
docker run -it --ipc=host -p 8888:8888 ultralytics/ultralytics:latest-jupyter
```

## Limitations and Troubleshooting

- **`ModuleNotFoundError: No module named 'ultralytics'`**: the kernel runs a different Python from the one you installed into, as `print(sys.executable)` shows. Start JupyterLab from the activated environment, or, in that environment, run `pip install ipykernel` and `python -m ipykernel install --user --name yolo26`, then select **yolo26** under **Kernel > Change Kernel**. `jupyter kernelspec list` shows each kernel's folder, and the `kernel.json` in it names the Python that kernel runs; `python` there means the Python that runs JupyterLab itself.
- **`yolo: command not found` in a `!yolo` cell**, or `!pip` installing into another Python: `!` commands use the `PATH` of the JupyterLab server, not the kernel's environment. `%pip install` installs into the kernel's Python.
- **`result.show()` shows nothing in the cell**: outside Google Colab and Kaggle, Ultralytics passes the image to Pillow's `Image.show()`, which opens it in a viewer program on the machine that runs the kernel, such as Preview on macOS, and shows it in the cell only when no viewer program is installed. On a Linux server without a display that has `xdg-utils` installed, nothing opens and `xdg-open: no method available for opening` appears in the output of a later cell. Put `result.plot(pil=True)` on the last line of a cell instead.
- **`ensurepip is not available`** when creating `yolo-env` on Debian or Ubuntu: install the venv module with `sudo apt install python3-venv`, then create the environment again.
- **`WARNING ⚠️ Environment does not support cv2.imshow() or PIL Image.show()`**: `show=True` on a server without a display. Prediction still runs; use `save=True` or `result.plot(pil=True)`.
- **GPU memory stays in use after training ends**: the kernel keeps its CUDA context and cached memory, 0.8 to 1.0 GB after training YOLO26n on an RTX 6000D, and `torch.cuda.empty_cache()` freed less than 0.1 GB of it. Choose **Kernel > Shut Down Kernel** to release it before training in another notebook.

For errors that are not specific to JupyterLab, see the [Common Issues guide](../guides/yolo-common-issues.md).

## About JupyterLab

[JupyterLab](https://jupyterlab.readthedocs.io/en/stable/getting_started/starting.html) is developed by Project Jupyter. Its [installation guide](https://jupyterlab.readthedocs.io/en/stable/getting_started/installation.html), [FAQ](https://jupyterlab.readthedocs.io/en/stable/getting_started/faq.html) and [extensions](https://jupyterlab.readthedocs.io/en/latest/user/extensions.html) pages cover the editor itself, and [Binder](https://mybinder.org/v2/gh/jupyterlab/jupyterlab-demo/HEAD?urlpath=lab/tree/demo) runs a JupyterLab demo without installing anything. For a walkthrough with Ultralytics YOLO models, read [Train Ultralytics YOLO11 using JupyterLab](https://www.ultralytics.com/blog/train-ultralytics-yolo11-using-the-jupyterlab-integration).

## FAQ

### Should I train YOLO26 in JupyterLab, Google Colab or Kaggle?

Ultralytics YOLO26 runs the same training code in all three. JupyterLab uses your own computer or server, with no session limit, while [Google Colab](google-colab.md) and [Kaggle](kaggle.md) give free cloud GPUs for sessions of limited length.

### Can I use the Jupyter Notebook interface instead of JupyterLab?

Yes: Ultralytics YOLO26 runs the same in both, since they share the kernel. Install it with `pip install notebook` in the same environment, then replace `/lab` with `/tree` in the address. Without the `notebook` package, `/tree` returns `404`. Notebook 7.7.0 was run with JupyterLab 4.7.0.
