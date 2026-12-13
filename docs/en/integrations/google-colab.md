---
title: Run and Train Ultralytics YOLO26 in Google Colab
comments: true
description: Run YOLO26 in Google Colab, check GPU availability, inspect predictions, train on COCO8, and save checkpoints before the runtime disconnects.
keywords: Ultralytics, YOLO26, Google Colab, Jupyter notebook, GPU, training, checkpoints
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

Use the actual run directory printed by training. Reusing the same name can create a numbered directory. To keep [extra checkpoints](../modes/train.md#where-training-results-are-saved) every five epochs, add `save_period=5` to `model.train()`. Keep large datasets on the runtime disk and use Drive for checkpoints.

## More Colab examples

Watch [training on a custom dataset](https://www.youtube.com/watch?v=LNwODJXcvt4) or follow the [instance segmentation walkthrough](https://www.ultralytics.com/blog/image-segmentation-with-ultralytics-yolo11-on-google-colab). For runtime limits and availability, see [Colab’s documentation](https://developers.google.com/colab). For an existing YOLOv8 project, the [custom data tutorial](https://www.ultralytics.com/blog/training-custom-datasets-with-ultralytics-yolov8-in-google-colab) shows how to prepare a custom dataset in Colab.

## FAQ

### What if Colab has no GPU available?

Run the prediction example on CPU. For training, check [Kaggle notebook accelerators](kaggle.md) or start a [Platform cloud training run](../platform/train/cloud-training.md) that continues after you close the notebook.

### How do I resume after a disconnect?

Reconnect, install Ultralytics again, mount Drive, and make the dataset available at the same path. For an **interrupted** run, [resume training](../modes/train.md#resuming-interrupted-trainings) from the last saved epoch.

```python
from ultralytics import YOLO

model = YOLO("/content/drive/MyDrive/yolo/coco8/weights/last.pt")
model.train(resume=True)
```

If training finished, load `best.pt` and start a new run with `data` and `epochs`. If the runtime was deleted and the checkpoint was only on its local disk, you need to train again.

### How do I train on my own images?

Prepare a [detection dataset](../datasets/detect/index.md) and pass its YAML path as `data`. Check the training and validation paths after mounting or extracting the dataset. The [Medical Pills notebook](https://colab.research.google.com/github/ultralytics/notebooks/blob/main/notebooks/how-to-train-ultralytics-yolo-on-medical-pills-dataset.ipynb) shows training, prediction, and export on a complete example.

### What if I run out of GPU memory?

Reduce `batch` first. If `batch=1` still fails, reduce `imgsz` or try a smaller [model](../models/yolo26.md). Rerun the cell that loads the pretrained checkpoint before trying again.
