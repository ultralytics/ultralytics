---
title: Run and Train Ultralytics YOLO26 in Google Colab
comments: true
description: Run and train Ultralytics YOLO26 in Google Colab on a free T4 GPU. Check the GPU, predict, train on COCO8, save checkpoints to Google Drive, and resume from last.pt after the runtime resets.
keywords: YOLO26, Google Colab, Ultralytics, Jupyter notebook, free GPU, T4, training, Google Drive, checkpoints, resume training
---

# Run YOLO26 in Google Colab

[Open the YOLO26 tutorial in Colab](https://colab.research.google.com/github/ultralytics/ultralytics/blob/main/examples/tutorial.ipynb) and run **Setup** and **Predict** for a first detection. For a longer project, choose a [notebook by task](https://github.com/ultralytics/notebooks) or follow the [Academy training course](https://academy.ultralytics.com/courses/train-your-first-yolo).

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/ZN3nRZT7b24"
    title="Train Ultralytics YOLO11 on a custom dataset in Google Colab" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> Train Ultralytics YOLO11 on a custom dataset in <a href="https://colab.research.google.com/github/ultralytics/ultralytics/blob/main/examples/tutorial.ipynb">Google Colab</a>.
</p>

## At a Glance

| Property              | Details                                                                                                                                                                        |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Account               | A Google account                                                                                                                                                               |
| GPU                   | `T4 GPU` on the free tier when available, a Tesla T4 with about 15 GB of memory; A100, L4, H100 and G4 need a paid plan                                                        |
| Session limit         | At most 12 hours on the free tier, and the runtime stops earlier when idle                                                                                                     |
| Storage that persists | Google Drive [mounted at `/content/drive`](#keep-checkpoints-across-sessions) and files downloaded to your computer; other files under `/content` are deleted with the runtime |
| Datasets              | Datasets that Ultralytics downloads, such as COCO8, go to `/content/datasets` on the runtime disk                                                                              |
| Tested with           | Ultralytics 8.4.240, Python 3.13, PyTorch 2.14                                                                                                                                 |

Colab sets the [session and usage limits](https://research.google.com/colaboratory/faq.html#resource-limits), does not publish all of them, and can change them.

!!! tip "Train on Ultralytics Platform"

    [Ultralytics Platform cloud training](../platform/train/cloud-training.md) runs the same YOLO26 training on a cloud GPU without a notebook. It is paid from Platform credits, and new accounts start with free credits.

## Set up the runtime

Sign in to Colab. Save a copy in Drive to keep edits. For [GPU](https://www.ultralytics.com/glossary/gpu-graphics-processing-unit) training, select **Runtime > Change runtime type**, select an available GPU under **Hardware accelerator**, and click **Save**. Reconnect if prompted. A CPU is enough for the prediction below.

[![Google Colab's Change runtime type dialog with T4 GPU selected for the YOLO26 tutorial](https://cdn.ul.run/i/0e996f7fe08511abcd8f7739c81a3fb6.avif)](https://cdn.ul.run/i/0e996f7fe08511abcd8f7739c81a3fb6.avif)

In a new notebook, run each block in a separate cell. Use [`%pip`](https://ipython.readthedocs.io/en/stable/interactive/magics.html#magic-pip) to install the package in the active kernel.

```ipython
%pip install -U ultralytics
```

```python
import torch

import ultralytics

ultralytics.checks()
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
```

If the output says `CPU`, PyTorch cannot see a CUDA device. Check the runtime type before starting a long run. [Colab resource availability and session limits](https://research.google.com/colaboratory/faq.html) vary.

## Inspect a prediction

```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
result = model("https://ultralytics.com/images/bus.jpg")[0]
print(result.boxes.xyxy)
result.plot(pil=True)
```

The last line displays an annotated image in the notebook. Each row printed above it gives the top-left and bottom-right corners of one detected object in pixels. See [prediction results](../modes/predict.md) for class IDs and confidence scores.

## Train on COCO8

Start with [COCO8](../datasets/detect/coco8.md) to check that [training](../modes/train.md) and validation work. Its eight images are too few to judge accuracy.

```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
metrics = model.train(data="coco8.yaml", epochs=3, imgsz=320, batch=4)
print(metrics.save_dir)
print(model.trainer.best)
```

Open the printed run folder in the **Files** pane. Check `train_batch0.jpg` for misplaced labels and `results.csv` for losses and validation metrics. Use `weights/best.pt` for [prediction](../modes/predict.md) or [export](../modes/export.md).

## Keep checkpoints across sessions

Saving the notebook does not save files on the runtime disk. Download `best.pt` before disconnecting. For longer jobs, mount Drive **before** starting training and use a persistent project directory. Only grant Drive access to notebooks you trust.

```python
from google.colab import drive

drive.mount("/content/drive")
```

```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
model.train(data="coco8.yaml", epochs=20, project="/content/drive/MyDrive/yolo", name="coco8")
```

Use the actual run directory printed by training. Training again with the same `name` writes to `coco8-2`, then `coco8-3`. To keep [extra checkpoints](../modes/train.md#where-training-results-are-saved) every five epochs, add `save_period=5` to `model.train()`. Keep large datasets on the runtime disk and use Drive for checkpoints.

## More Colab examples

Watch [training on a custom dataset](https://www.youtube.com/watch?v=LNwODJXcvt4) or follow the [instance segmentation walkthrough](https://www.ultralytics.com/blog/image-segmentation-with-ultralytics-yolo11-on-google-colab). For runtime limits and availability, see [Colab’s documentation](https://developers.google.com/colab). For an existing YOLOv8 project, the [custom data tutorial](https://www.ultralytics.com/blog/training-custom-datasets-with-ultralytics-yolov8-in-google-colab) shows how to prepare a custom dataset in Colab.

## Limitations and Troubleshooting

- **`ValueError: mount failed` from `drive.mount()`**: the first mount of a new session can fail this way after you click **Connect to Google Drive**. Run the cell again. Colab's [FAQ](https://research.google.com/colaboratory/faq.html) also links mount failures to more than about ten thousand items in the root of **My Drive**.
- **`is not a resumable training checkpoint (missing epoch/optimizer state)`**: `resume=True` was called on the `last.pt` or `best.pt` of a finished run. Ultralytics prints `Starting new training instead.` and starts a new 100-epoch run in `/content/runs`, on the runtime disk and not in Drive. Stop the cell and start a new run from `best.pt` with your own `data`, `epochs` and `project`.
- **`'/content/<dataset>/data.yaml' does not exist`** when resuming: the checkpoint stores the dataset path, and a new runtime no longer has files you put on the runtime disk. Copy or extract the dataset to the same path, then resume again. COCO8 downloads again on its own.
- **The GPU check prints `CPU`**: select **T4 GPU** under **Runtime > Change runtime type**, then run the install cell and the check again.

For errors that are not specific to Colab, see the [Common Issues guide](../guides/yolo-common-issues.md).

## About Google Colab

[Google Colab](https://colab.research.google.com) is Google's hosted Jupyter notebook service, with free access to GPUs. Its paid plans add compute power and longer runtimes.

## FAQ

### What if Colab has no GPU available?

Run the Ultralytics YOLO26 prediction example on CPU. For training, check [Kaggle notebook accelerators](kaggle.md) or start a [Platform cloud training run](../platform/train/cloud-training.md) that continues after you close the notebook.

### How do I resume after a disconnect?

Reconnect, install Ultralytics again, mount Drive, and make the dataset available at the same path. For an **interrupted** run, [resume training](../modes/train.md#resuming-interrupted-trainings) from the last saved epoch.

```python
from ultralytics import YOLO

model = YOLO("/content/drive/MyDrive/yolo/coco8/weights/last.pt")
model.train(resume=True)
```

If training finished, load `best.pt` and start a new run with `data` and `epochs`. If the runtime was deleted and the checkpoint was only on its local disk, you need to train again.

### How do I train on my own images?

Prepare a [detection dataset](../datasets/detect/index.md) in the Ultralytics YOLO format and pass its YAML path as `data`. Check the training and validation paths after mounting or extracting the dataset. The [Medical Pills notebook](https://colab.research.google.com/github/ultralytics/notebooks/blob/main/notebooks/how-to-train-ultralytics-yolo-on-medical-pills-dataset.ipynb) shows training, prediction, and export on a complete example.

### What if I run out of GPU memory?

Reduce `batch` in the Ultralytics `model.train()` call first. If `batch=1` still fails, reduce `imgsz` or try a smaller [model](../models/yolo26.md). Rerun the cell that loads the pretrained checkpoint before trying again.
