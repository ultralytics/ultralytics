---
title: YOLO26 TensorBoard Integration
comments: true
description: Log Ultralytics YOLO26 training to TensorBoard after yolo settings tensorboard=True. Covers the scalar keys per task, the model graph, where the event files go, Jupyter, remote viewing and resume.
keywords: YOLO26, TensorBoard, Ultralytics, yolo settings tensorboard, tensorboard --logdir, event files, training metrics, model graph, Jupyter, Google Colab, remote server, SSH port forwarding, resume training
---

# Gain Visual Insights with YOLO26's Integration with TensorBoard

<p align="center">
  <video width="640" src="https://cdn.ul.run/v/9a84f8f496ec26b77cd289d8d2823a39.mp4" autoplay loop muted playsinline aria-label="TensorBoard training visualization dashboard"></video>
</p>

[TensorBoard](https://www.tensorflow.org/tensorboard) is TensorFlow's open-source dashboard for machine learning experiments. Once the `tensorboard` package is installed and the `tensorboard` [setting](../usage/settings.md) is `True`, [Ultralytics YOLO26](../models/yolo26.md) training writes the losses, learning rates and validation metrics of each epoch, and the model graph, to TensorBoard event files in the run folder, with no change to the training code.

## At a Glance

| Property    | Details                                                                                                                                       |
| ----------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| Setting     | `yolo settings tensorboard=True`; the default is `False`                                                                                      |
| Package     | [`tensorboard`](https://pypi.org/project/tensorboard/), also installed by `pip install "ultralytics[logging]"`; Ultralytics checks no version |
| Logs        | Per-epoch losses, learning rates and validation metrics as scalars, plus the model graph, see [What Gets Logged](#what-gets-logged)           |
| Destination | `events.out.tfevents.*` files in the run folder, such as `runs/detect/train`; open them with `tensorboard --logdir`                           |
| Run         | One run folder per training, named by `project` and `name`, see [Log Folder and Comparing Runs](#log-folder-and-comparing-runs)               |
| Scope       | Training only, all seven tasks, one event file per training under [multi-GPU](#resume-and-multi-gpu)                                          |

!!! tip "Track on Ultralytics Platform"

    With an [Ultralytics Platform](https://platform.ultralytics.com) API key and a `project` set, the same training also streams its metrics to the Platform dashboard on Python 3.11 or later, with no TensorBoard server to run. See [Remote Training](../platform/train/cloud-training.md#remote-training).

## Quickstart

Install Ultralytics and TensorBoard in one environment, and turn on the `tensorboard` setting:

```bash
pip install ultralytics tensorboard
yolo settings tensorboard=True
```

| Requirement   | Version                                                                                                                                                |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Python        | What your `tensorboard` version requires: 3.9 or later for tensorboard 2.14.1 and later, 3.8 or later for 2.12.0 to 2.14.0; ran with 3.12.3 and 3.8.20 |
| `tensorboard` | No version check; ran with 2.22.0, 2.20.0 and 2.14.0                                                                                                   |
| `ultralytics` | Ran with 8.4.230                                                                                                                                       |
| OS            | Training ran on Linux x86-64 and, on the CPU, on macOS on Apple silicon, where the dashboard also ran                                                  |

!!! example "Train with TensorBoard logging"

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n.pt")
        model.train(data="coco8.yaml", epochs=3, imgsz=640)
        ```

    === "CLI"

        ```bash
        yolo train model=yolo26n.pt data=coco8.yaml epochs=3 imgsz=640
        ```

The Ultralytics training log names the folder of the event files, as an absolute path:

```text
TensorBoard: Start with 'tensorboard --logdir /path/to/runs/detect/train', view at http://localhost:6006/
```

Start TensorBoard with that folder, from the directory you trained from or with the absolute path, then open `http://localhost:6006/`:

```bash
tensorboard --logdir runs/detect/train
```

TensorBoard reads new values from the folder every 5 seconds while the training runs; click the reload button at the top right of the dashboard to show them, or turn on **Reload data** in its settings to refresh the charts every 30 seconds. With TensorFlow installed in the same environment, the event file is written through TensorFlow's file layer, which holds the writes until its buffer fills or the writer flushes every 120 seconds, so a new value can take up to 2 minutes to reach the event file.

<img width="1024" src="https://cdn.ul.run/i/5df7f7157dbfceca562e1283b634fec3.avif" alt="TensorBoard Time Series dashboard of a YOLO26n model trained for 30 epochs on the construction PPE dataset, with metrics/mAP50(B) and metrics/mAP50-95(B) charted against step">

## What Gets Logged

The [Ultralytics TensorBoard callback](../reference/utils/callbacks/tensorboard.md) writes one event file per training (a [resumed](#resume-and-multi-gpu) training adds a second), with the epoch number, starting at 1, as the step of every value:

| Item               | Logged as                                                                                                                                                                                                                                             | When                                                                                                         |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| Learning rates     | `lr/pg0`, `lr/pg1`, ..., one per optimizer parameter group: 3 with any other optimizer, 8 with MuSGD, which `optimizer=auto` picks when `ceil(images / max(batch, nbs)) × epochs` exceeds 10,000 (`nbs` is 64 by default), such as COCO at 300 epochs | After each epoch                                                                                             |
| Training losses    | `train/<loss>`                                                                                                                                                                                                                                        | After each epoch                                                                                             |
| Validation losses  | `val/<loss>`                                                                                                                                                                                                                                          | After each epoch; with `val=False`, only the last epoch is validated and the other epochs log `0`            |
| Validation metrics | `metrics/<metric>`                                                                                                                                                                                                                                    | As validation losses, plus once more at the step after the last epoch, for the final validation of `best.pt` |
| Model graph        | The **Graphs** tab, traced from a blank `imgsz` image                                                                                                                                                                                                 | Once, before the first epoch; the training log then shows `TensorBoard: model graph visualization added ✅`  |

The keys keep the column names of `results.csv`, parentheses included, such as `metrics/mAP50-95(B)`. They depend on the task and the model. For YOLO26 models:

| Task     | Validation metrics                                                                                                                                                             | Losses (`train/<loss>` and `val/<loss>`)                                |
| -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------- |
| Detect   | `metrics/precision(B)`, `metrics/recall(B)`, `metrics/mAP50(B)`, `metrics/mAP50-95(B)`                                                                                         | `box_loss`, `cls_loss`, `l1_loss`                                       |
| Segment  | `metrics/precision(B)`, `metrics/recall(B)`, `metrics/mAP50(B)`, `metrics/mAP50-95(B)`, `metrics/precision(M)`, `metrics/recall(M)`, `metrics/mAP50(M)`, `metrics/mAP50-95(M)` | `box_loss`, `cls_loss`, `l1_loss`, `seg_loss`, `sem_loss`               |
| Semantic | `metrics/mIoU`, `metrics/pixel_acc`                                                                                                                                            | `aux_loss`, `ce_loss`, `dice_loss`                                      |
| Depth    | `metrics/abs_rel`, `metrics/delta1`, `metrics/delta2`, `metrics/delta3`, `metrics/rmse`, `metrics/silog`                                                                       | `dgrad_loss`, `dlog_loss`                                               |
| Classify | `metrics/accuracy_top1`, `metrics/accuracy_top5`                                                                                                                               | `loss`                                                                  |
| Pose     | `metrics/precision(B)`, `metrics/recall(B)`, `metrics/mAP50(B)`, `metrics/mAP50-95(B)`, `metrics/precision(P)`, `metrics/recall(P)`, `metrics/mAP50(P)`, `metrics/mAP50-95(P)` | `box_loss`, `cls_loss`, `kobj_loss`, `l1_loss`, `pose_loss`, `rle_loss` |
| OBB      | `metrics/precision(B)`, `metrics/recall(B)`, `metrics/mAP50(B)`, `metrics/mAP50-95(B)`                                                                                         | `angle_loss`, `box_loss`, `cls_loss`, `l1_loss`                         |

YOLO11 and YOLOv8 models log `dfl_loss` in place of `l1_loss`, and their pose models log no `rle_loss`; RT-DETR logs `giou_loss`, `cls_loss` and `l1_loss`.

Ultralytics writes no images, plots, histograms, hyperparameters or weights to TensorBoard, so TensorBoard shows only its Time Series, Scalars and Graphs dashboards; the plots, `results.csv` and `weights/` stay in the run folder. To log your own values into the same event file, add them to `trainer.metrics` in an `on_fit_epoch_end` [callback](../usage/callbacks.md) added with `model.add_callback()`, which runs before the TensorBoard one:

```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
model.add_callback(
    "on_fit_epoch_end", lambda trainer: trainer.metrics.update({"custom/epoch_time": trainer.epoch_time})
)
model.train(data="coco8.yaml", epochs=3, imgsz=640)
```

The key gets one more point at the step after the last epoch, as the validation metrics do. Keep the default `val=True` with this pattern: with `val=False`, a key added on epochs without validation also lands in some rows of `results.csv`, so its plot fails with `found more fields than defined in 'Schema'`, and validation values such as `trainer.fitness` are `None` until the last epoch, so logging them stops training with `NotImplementedError`.

## Configuration

### Enable and Disable

Turn Ultralytics TensorBoard logging on or off with the `tensorboard` setting:

!!! example "Change the TensorBoard setting"

    === "CLI"

        ```bash
        yolo settings tensorboard=False # stop logging to TensorBoard
        yolo settings tensorboard=True  # log again
        ```

    === "Python"

        ```python
        from ultralytics import settings

        settings.update({"tensorboard": True})  # log the next training to TensorBoard
        ```

The setting is saved in the Ultralytics settings file, so it stays until you change it, and it is read each time a trainer is created, so a `settings.update()` applies to the next `train()` call in the same Python process.

### Log Folder and Comparing Runs

Ultralytics YOLO writes the event files into the run folder of each training: `<runs_dir>/<task>/<name>`, `<runs_dir>/<task>/<project>/<name>` with a relative `project`, and `<project>/<name>` with an absolute one. `<runs_dir>` is the `runs_dir` [setting](../usage/settings.md), which `yolo settings` shows: `runs` in the directory you train from, or `runs` at the root of a Git repository when the settings file was first written by an Ultralytics installation inside that repository, such as a source checkout or a virtual environment in your project repository. A second training with the same `name` writes to `<name>-2`, as its other files do; with `exist_ok=True` it writes a second event file into the same folder, and TensorBoard draws both trainings as one run.

Point TensorBoard at the parent folder to see every training as its own run, named by its path, such as `detect/train` and `detect/train-2`, and compare them on the same charts:

```bash
tensorboard --logdir runs
```

### Jupyter and Google Colab

In a notebook, load TensorBoard's notebook extension and start it in a cell before training; the dashboard appears in the cell output and shows trainings that start after it once you reload it, as in the [Quickstart](#quickstart):

```python
%load_ext tensorboard
%tensorboard --logdir runs
```

The cell output loads the dashboard from TensorBoard's port, 6006 or the next free one, on the machine that runs Jupyter, so for a Jupyter server on a remote machine forward that port too, as in [View TensorBoard on a Remote Machine](#view-tensorboard-on-a-remote-machine). The extension starts the `tensorboard` command found on the `PATH` of the Jupyter server; set the `TENSORBOARD_BINARY` environment variable to choose another. These cells were run in JupyterLab on macOS and in Jupyter on Linux. [Google Colab](google-colab.md) uses the same notebook extension; it was not run for this page.

## View TensorBoard on a Remote Machine

TensorBoard serves on `localhost` only by default. When Ultralytics YOLO trains on a remote server, forward TensorBoard's port over SSH from your own computer, start TensorBoard on the server, and open `http://localhost:6006/` on your computer:

```bash
ssh -L 6006:localhost:6006 user@server # on your computer
tensorboard --logdir runs              # on the server, in the directory you trained from
```

To serve on every network interface of the server instead, add `--bind_all`; anyone who can reach the port can then open the dashboard. When port 6006 is in use, TensorBoard moves to the next free port, such as 6007, and prints the address it uses. Forward that port instead, such as `ssh -L 6006:localhost:6007 user@server`, or choose one with `tensorboard --logdir runs --port 6010`.

## Resume and Multi-GPU

- **Resume**: `yolo train resume model=path/to/last.pt` writes a second event file into the same run folder; TensorBoard shows both as one run, with the steps continuing from the resumed epoch.
- **Ctrl+C**: Ultralytics closes the event file, which keeps every finished epoch except at most the validation metrics of the last one: stopped after 125 epochs with TensorFlow installed, the event file held the learning rates of all 125 and the validation metrics of 124.
- **Killed process**: a process stopped by SIGKILL, as the out-of-memory killer does, loses the values not yet on disk. Without TensorFlow each value is written at once: killed after 131 epochs, the event file held the learning rates of all 131 and the validation metrics of 130. With TensorFlow installed, values written in the last 2 minutes can be lost, as the [Quickstart](#quickstart) explains: killed after 122 epochs, the event file held 120 of them.
- **Failed training**: when training raises an error, Ultralytics closes the event file with the epochs finished before the error, and the next `train()` in the same process writes to its own run folder.
- **Multi-GPU**: with `device=0,1`, only the process on the first GPU logs, so one training writes one event file.

## Limitations and Troubleshooting

- **Nothing is logged**: check that `yolo settings` shows `tensorboard: True` (see [Enable and Disable](#enable-and-disable)). When the `tensorboard` package is not installed, training runs without a message about TensorBoard; install it with `pip install tensorboard`.
- **`No dashboards are active for the current data set.`**: TensorBoard finds no event file under `--logdir`. Point it at the folder named in the `TensorBoard: Start with` line of the training log, or at its parent.
- **`TensorFlow installation not found - running with reduced feature set.`**: TensorBoard prints this when TensorFlow is not installed. The Time Series, Scalars and Graphs tabs that Ultralytics YOLO writes to work without it.
- **`UserWarning: The input to trace is already a ScriptModule, tracing it is a no-op. Returning the object as is.`**: printed when Ultralytics traces the model graph, with PyTorch 2.4.1 and 2.15.0; PyTorch 2.15.0 also prints `FutureWarning` messages to switch from `torch.jit.trace` and `torch.jit.trace_method` to `torch.compile` or `torch.export`. The graph is still written, as the `TensorBoard: model graph visualization added ✅` line shows, and the scalars are logged.
- **Runs from several trackers**: the ClearML, Comet, DVC and MLflow [settings](../usage/settings.md) are `True` by default, so each of them that is installed also tries to log the training. Turn off the ones you do not use, for example `yolo settings mlflow=False`.

For other errors, see the [Common Issues guide](../guides/yolo-common-issues.md).

## About TensorBoard

[TensorBoard](https://www.tensorflow.org/tensorboard) is the visualization toolkit of [TensorFlow](https://www.ultralytics.com/glossary/tensorflow), published as its own `tensorboard` package; it runs without TensorFlow, and Ultralytics writes to it through PyTorch's `torch.utils.tensorboard`. See TensorBoard's [get started guide](https://www.tensorflow.org/tensorboard/get_started) and its [GitHub repository](https://github.com/tensorflow/tensorboard), and the [Ultralytics blog post on the TensorBoard integration](https://www.ultralytics.com/blog/visualizing-training-metrics-with-the-tensorboard-integration).

## FAQ

### How do I use TensorBoard with Ultralytics YOLO training?

Ultralytics YOLO logs to TensorBoard once `tensorboard` is installed and `yolo settings tensorboard=True` is set; then train as usual and run `tensorboard --logdir runs/detect/train`, as in the [Quickstart](#quickstart).

### Why does my Ultralytics YOLO training not appear in TensorBoard?

Ultralytics YOLO logs to TensorBoard only when the `tensorboard` setting is `True`, and it is `False` by default; run `yolo settings tensorboard=True`, and see [Limitations and Troubleshooting](#limitations-and-troubleshooting) for the other causes.

### How do I compare several Ultralytics YOLO trainings in TensorBoard?

Ultralytics YOLO writes each training to its own run folder, so `tensorboard --logdir runs` shows every training as a separate run on the same charts; see [Log Folder and Comparing Runs](#log-folder-and-comparing-runs).

### How do I view TensorBoard for Ultralytics YOLO training on a remote server or in a notebook?

Ultralytics YOLO training on a remote server is viewed through an SSH port forward, `ssh -L 6006:localhost:6006 user@server`, and in Jupyter through the `%tensorboard` notebook extension; see [View TensorBoard on a Remote Machine](#view-tensorboard-on-a-remote-machine) and [Jupyter and Google Colab](#jupyter-and-google-colab).
