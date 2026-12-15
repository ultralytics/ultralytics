---
title: Train YOLO26 Models on Kaggle
comments: true
description: Train Ultralytics YOLO26 on Kaggle's free T4 GPUs. Turn on internet and the GPU, train on one or two GPUs, use /kaggle/input datasets, and resume from last.pt.
keywords: YOLO26, Kaggle, Ultralytics, Kaggle Notebooks, free GPU, T4 x2, model training, multi-GPU, resume training, object detection
---

# A Guide on Using Kaggle to Train Your YOLO26 Models

[Kaggle Notebooks](https://www.kaggle.com/docs/notebooks) run Python in the browser with free access to two NVIDIA T4 [GPUs](https://www.ultralytics.com/glossary/gpu-graphics-processing-unit). Ultralytics YOLO26 installs with one `pip` command and trains there with the same code as on your own machine. [Open the YOLO26 tutorial notebook in Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/ultralytics/ultralytics/blob/main/examples/tutorial.ipynb), or follow the steps below in a new notebook.

## At a Glance

| Property              | Details                                                                               |
| --------------------- | ------------------------------------------------------------------------------------- |
| Account               | Free Kaggle account with a verified phone number, needed for internet access and GPUs |
| GPU                   | `GPU T4 x2`: two Tesla T4 cards, 30 hours per week                                    |
| Session limit         | 12 hours for CPU and GPU sessions; an interactive session stops after 20 idle minutes |
| Storage that persists | Up to 20 GB in `/kaggle/working`, kept as the output of a **Save & Run All** version  |
| Datasets              | Mounted read-only under `/kaggle/input`                                               |
| Tested with           | Ultralytics 8.4.239, Python 3.13, PyTorch 2.11                                        |

Kaggle sets the [session and storage limits](https://www.kaggle.com/docs/notebooks) and can change them. The weekly GPU limit appears when you turn the GPU on.

!!! tip "Train on Ultralytics Platform"

    [Ultralytics Platform cloud training](../platform/train/cloud-training.md) runs the same YOLO26 training on a cloud GPU without a notebook. It is paid from Platform credits, and new accounts start with free credits.

## Quickstart

### Set Up the Runtime

In the notebook editor, open **Settings**:

1. Click **Turn on internet** if the menu shows it. New notebooks start with internet on, and the item then reads **Turn off internet**.
2. Select **Accelerator > GPU T4 x2** and confirm. Kaggle restarts the session, so do this before you install anything.

![Kaggle notebook Settings menu showing Turn on internet and the GPU T4 x2 option](https://cdn.ul.run/i/a807aeaa29403e017bd620a34c8ae728.avif)

If the menu has no internet item and the GPU is grayed out, verify your phone number in your Kaggle account settings and reload the notebook.

Install Ultralytics and check that PyTorch sees the GPU:

```ipython
%pip install ultralytics
```

```python
import ultralytics

ultralytics.checks()
```

The output names the device, for example `CUDA:0 (Tesla T4, 14912MiB)`.

### Run a First Prediction

```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
result = model("https://ultralytics.com/images/bus.jpg")[0]
print(result.boxes.xyxy)
result.plot(pil=True)
```

The last line shows the annotated image under the cell. See [prediction results](../modes/predict.md) for classes and confidence scores.

## Train a Model

Start with [COCO8](../datasets/detect/coco8.md), an eight-image dataset that checks the whole [training](../modes/train.md) pipeline in under a minute. It is too small to judge accuracy.

```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
metrics = model.train(data="coco8.yaml", epochs=3, imgsz=320, batch=4)
print(metrics.save_dir)
print(model.trainer.best)
```

The first run saves to `/kaggle/working/runs/detect/train`, the next one to `train-2`. Check `train_batch0.jpg` for misplaced labels and `results.csv` for losses and metrics, and use `weights/best.pt` for prediction or [export](../modes/export.md).

To train on both T4 GPUs, pass `device=[0, 1]`. `batch` is the total across the two cards:

```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
model.train(data="coco8.yaml", epochs=3, imgsz=320, batch=4, device=[0, 1])
```

### Use Your Own Dataset

Click **Add Input** in the right panel to attach a Kaggle dataset, or **Upload** to add your own. Check the license of a public dataset before you train on it. Under **Input**, expand the dataset to the folder that contains `images` and `labels`, and click **Copy file path** next to it.

The images and labels must follow the [YOLO dataset format](../datasets/detect/index.md). `/kaggle/input` is read-only, so write the dataset YAML to `/kaggle/working`, set `path` to the copied path, and list your own classes under `names`:

```python
from pathlib import Path

from ultralytics import YOLO

Path("/kaggle/working/data.yaml").write_text("""
path: /kaggle/input/datasets/<owner>/<dataset> # replace with the copied path
train: images/train
val: images/val
names:
  0: person
  1: helmet
""")

model = YOLO("yolo26n.pt")
model.train(data="/kaggle/working/data.yaml", epochs=100, imgsz=640)
```

Training prints `Cache directory ... is not writable, cache not saved`. It continues normally and scans the labels again on the next run.

## Save Results and Resume

In an interactive session, download `best.pt` before the session ends: open **Output** in the right panel, find the file, and choose **Download** from its menu.

To keep a run or resume it later, train with **Save & Run All**, as shown [below](#run-in-the-background). It does not save what you already trained interactively. It runs the whole notebook again in a new session and stores everything in `/kaggle/working` as the notebook's output. Datasets that Ultralytics downloads, such as COCO8, also land in `/kaggle/working/datasets` and count toward the 20 GB.

To [resume an interrupted run](../modes/train.md#resuming-interrupted-trainings) in a new session, turn on the GPU and install Ultralytics again. Then click **Add Input**, attach the output of the notebook that holds the checkpoint, and load its `last.pt`. Replace `<username>` and `<notebook>` with your own, and `<run>` with the folder of the run to resume, such as `train` or `train-2`:

```python
from ultralytics import YOLO

model = YOLO("/kaggle/input/notebooks/<username>/<notebook>/runs/detect/<run>/weights/last.pt")
model.train(resume=True)
```

The checkpoint can stay in `/kaggle/input`. Training continues from the next epoch and writes to `/kaggle/working`, where the new `results.csv` holds only the resumed epochs. If none of them beats the earlier best, the new folder has no `best.pt`, so use the one from the first run.

For a run on your own dataset, attach that dataset too and write `/kaggle/working/data.yaml` again before you resume. The checkpoint stores this path, and without the file training stops with `'/kaggle/working/data.yaml' does not exist`.

Only an interrupted run can resume. If training finished, `resume=True` starts a new run on COCO8 instead, so [start a new run from `best.pt`](../modes/train.md#continue-training-after-early-stopping) with your own `data` and `epochs`.

## Run in the Background

Long runs do not need an open browser tab. Click **Save Version**, keep **Save & Run All (Commit)**, and check under **Advanced Settings** that the version runs with the GPU. Kaggle then runs a fresh copy of the notebook from the first cell, so include the install cell and remove test runs you do not need.

![Kaggle Save version dialog with Save and Run All selected and Run with GPU for this session](https://cdn.ul.run/i/6f7b5a00136242b18619790d04c2cef2.avif)

When the version finishes, open its **Output** tab to download the weights. If a version ran out of time, check the same tab for `last.pt` and [resume](#save-results-and-resume) from it.

## Limitations and Troubleshooting

- **`No matching distribution found for ultralytics`**: the notebook has no internet access. Turn it on under **Settings** and run the install cell again.
- **`Invalid CUDA 'device=0,1' requested`**, or training that runs on `CPU`: no GPU is attached. Select **Accelerator > GPU T4 x2** and run the install cell again in the new session. The error text suggests a Colab menu, which Kaggle does not have.
- **`pip's dependency resolver does not currently take into account all the packages that are installed`**: appears after `pip install --upgrade --force-reinstall ultralytics`, which upgrades Kaggle's PyTorch, NumPy and other packages. Some preinstalled packages, such as `numba`, do not support the new NumPy. Start a new session and use `%pip install ultralytics`, which keeps Kaggle's versions.
- **TPU**: Ultralytics YOLO26 trains on Kaggle's GPUs or CPU, not on `TPU v5e-8`.

For errors that are not specific to Kaggle, see the [Common Issues guide](../guides/yolo-common-issues.md).

## About Kaggle

[Kaggle](https://www.kaggle.com) is Google's platform for datasets, competitions and hosted notebooks. For a walkthrough with Ultralytics YOLO models, read [Train Ultralytics YOLO Models Using the Kaggle Integration](https://www.ultralytics.com/blog/train-ultralytics-yolo-models-using-the-kaggle-integration). To learn Kaggle itself, start with the [Getting Started notebook](https://www.kaggle.com/code/alexisbcook/getting-started-with-kaggle) or the free [Kaggle Learn](https://www.kaggle.com/learn) courses.

## FAQ

### Is Kaggle free for training YOLO26?

Yes, Ultralytics YOLO26 trains on Kaggle's free T4 GPUs within Kaggle's weekly GPU quota. If a training needs more than one session, set `epochs` to the full number from the start and [resume from `last.pt`](#save-results-and-resume) after a session is cut off.

### Should I train YOLO26 on Kaggle or Google Colab?

Ultralytics YOLO26 runs the same training code on both. Kaggle publishes its weekly GPU quota and can run a saved notebook in the background, while [Google Colab](google-colab.md) can write checkpoints straight to Google Drive.

### What if YOLO26 training runs out of GPU memory on Kaggle?

Lower `batch` in the Ultralytics `model.train()` call first, then `imgsz`, or choose a smaller [YOLO26 model](../models/yolo26.md). Each T4 has about 15 GB of memory.
