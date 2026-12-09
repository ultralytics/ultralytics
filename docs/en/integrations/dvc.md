---
title: YOLO26 Experiment Tracking with DVCLive
comments: true
description: Log Ultralytics YOLO26 training to DVCLive, on by default, in a Git repository with no code change. Covers the dvclive folder, the keys per task, DVC experiments, dvc exp show and dvc plots diff, resume and the out-of-Git error.
keywords: YOLO26, DVCLive, DVC, Ultralytics, experiment tracking, yolo settings dvc, dvc exp show, dvc plots diff, DVC experiments, dvclive folder, training metrics, resume training, Git repository
---

# Advanced YOLO26 Experiment Tracking with DVCLive

<p align="center">
  <img width="640" src="https://cdn.ul.run/i/51f227a2cf9c3008135aa0c7cfeaec95.avif" alt="DVCLive experiment tracking integration">
</p>

[DVCLive](https://doc.dvc.org/dvclive) is the [experiment tracking](https://www.ultralytics.com/glossary/experiment-tracking) library of [DVC](https://doc.dvc.org/), which keeps each experiment in your Git repository instead of a server. Once the `dvclive` package is installed, [Ultralytics YOLO26](../models/yolo26.md) training inside a Git repository with at least one commit writes its training arguments, the losses, learning rates and validation metrics of each epoch, its plots and its `best.pt` to a `dvclive/` folder and saves the training as a DVC experiment, with no change to the training code.

## At a Glance

| Property    | Details                                                                                                                                                                                                                                              |
| ----------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Setting     | `yolo settings dvc=True`; the default is `True`, so training logs whenever `dvclive` is installed                                                                                                                                                    |
| Package     | [`dvclive`](https://pypi.org/project/dvclive/), which installs `dvc`; not part of `ultralytics[logging]`, see the [Quickstart](#quickstart) for versions                                                                                             |
| Logs        | Training arguments, per-epoch losses, learning rates and validation metrics, plots, the confusion matrix and `best.pt`, see [What Gets Logged](#what-gets-logged)                                                                                    |
| Destination | `dvclive/` and `dvc.yaml` in the directory you train from, not the run folder                                                                                                                                                                        |
| Experiment  | One DVC experiment per finished training, with a generated name or [`DVC_EXP_NAME`](#experiment-names); compare them with [`dvc exp show`](#compare-experiments)                                                                                     |
| Scope       | Training only, all seven tasks, inside a Git repository with at least one commit; one experiment per training under [multi-GPU](#resume-and-multi-gpu); outside Git, training raises at the end, see [Limitations](#limitations-and-troubleshooting) |

!!! tip "Track on Ultralytics Platform"

    With an [Ultralytics Platform](https://platform.ultralytics.com) API key and a `project` set, the same training also streams its metrics to the Platform dashboard on Python 3.11 or later, with no Git repository to set up. See [Remote Training](../platform/train/cloud-training.md#remote-training).

## Quickstart

Install Ultralytics and DVCLive in one environment, and train from a Git repository that has at least one commit. Commit the DVC configuration that `dvc init` writes, and keep the run folder, the downloaded datasets, the weights and the `dvc plots diff` output out of the experiments with `.gitignore`:

```bash
pip install ultralytics dvclive
git init -q
git config --local user.email "you@example.com"
git config --local user.name "Your Name"
dvc init -q
printf "runs/\ndatasets/\n*.pt\ndvc_plots/\n" > .gitignore
git add .gitignore .dvc .dvcignore
git commit -q -m "Start YOLO26 project"
```

| Requirement   | Version                                                                                                                               |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| Python        | What your `dvclive` version requires: 3.9 or later for dvclive 3.42.0 and later, 3.8 for earlier versions; ran with 3.12.3 and 3.8.20 |
| `dvclive`     | Ultralytics checks for 2.11.0 or later and passes `cache_images`, which `dvclive` accepts from 2.12.0; ran with 3.49.1 and 3.41.1     |
| `dvc`         | Installed with `dvclive`; ran with 3.67.1 and 3.42.0                                                                                  |
| `ultralytics` | Ran with 8.4.231                                                                                                                      |
| OS            | Linux x86-64 and, on the CPU, macOS on Apple silicon                                                                                  |

!!! example "Train with DVCLive logging"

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

The Ultralytics training log confirms that DVCLive started; the experiment is saved when the training finishes:

```text
DVCLive is detected and auto logging is enabled (run 'yolo settings dvc=False' to disable).
```

DVCLive writes the values to `dvclive/` and `dvc.yaml` in the directory you trained from, and saves the finished training as a DVC experiment with a generated name. List the experiments:

```bash
dvc exp show
```

<img width="1024" src="https://cdn.ul.run/i/b8ea32eacff51bd5486568a9e7980a66.avif" alt="dvc plots diff chart of mAP50-95(B) and mAP50(B) against step for two YOLO26n experiments trained for 30 epochs on the construction PPE dataset, leady-firm at imgsz=512 and tidal-ribs at imgsz=640">

## What Gets Logged

The [Ultralytics DVCLive callback](../reference/utils/callbacks/dvc.md) logs each epoch as one step, counting from 0. Metrics go to `dvclive/plots/metrics/<key>.tsv` for the plots and to `dvclive/metrics.json` for the last value, which `dvc exp show` reads:

| Item                 | Logged as                                                                                                                                                                                                                            | When                                                                                                               |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------ |
| Training arguments   | `dvclive/params.yaml`, every [training argument](../usage/cfg.md) including `save_dir`                                                                                                                                               | At the start                                                                                                       |
| Learning rates       | `lr/pg0`, `lr/pg1`, ..., one per optimizer parameter group: 8 with [MuSGD](../modes/train.md#musgd-optimizer), 3 with any other optimizer                                                                                            | After each epoch                                                                                                   |
| Training losses      | `train/<loss>`                                                                                                                                                                                                                       | After each epoch                                                                                                   |
| Validation losses    | `val/<loss>`                                                                                                                                                                                                                         | After each epoch                                                                                                   |
| Validation metrics   | `metrics/<metric>`                                                                                                                                                                                                                   | After each epoch; at the end, `metrics.json` holds the final validation of `best.pt` instead, which is not plotted |
| Model size and speed | `model/parameters`, `model/GFLOPs` and `model/speed_PyTorch(ms)` in `metrics.json`, not plotted                                                                                                                                      | After the first epoch of a new training                                                                            |
| Plots and images     | `dvclive/plots/images/train/` and `val/`: the label and training batch images, the PR, F1, P and R curves and confusion matrices that the task draws, `results.png`, and the validation batches; cached by DVC as `plots/images.dvc` | As they are drawn, and at the end                                                                                  |
| Confusion matrix     | `dvclive/plots/sklearn/cf.json`, for every task except depth                                                                                                                                                                         | At the end                                                                                                         |
| Best model           | `dvclive/artifacts/best.pt`, cached by DVC and listed in `dvc.yaml` as the model artifact `best`                                                                                                                                     | At the end                                                                                                         |

With `val=False`, only the last epoch is validated: the validation losses and metrics of the other epochs log `0`, and so does `model/speed_PyTorch(ms)`.

The keys keep the column names of `results.csv`, parentheses included, such as `metrics/mAP50-95(B)`; `dvc exp show` prints them with a dot, as `metrics.mAP50-95(B)`. They depend on the task and the model. For YOLO26 models:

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

To log your own values with the others, add them to `trainer.metrics` in an `on_fit_epoch_end` [callback](../usage/callbacks.md) added with `model.add_callback()`, which runs before the DVCLive one:

```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
model.add_callback(
    "on_fit_epoch_end", lambda trainer: trainer.metrics.update({"custom/epoch_time": trainer.epoch_time})
)
model.train(data="coco8.yaml", epochs=3, imgsz=640)
```

The key gets its own plot, `dvclive/plots/metrics/custom/epoch_time.tsv`, and a column in `dvc exp show`. Keep the default `val=True` with this pattern: with `val=False`, a key added on an epoch without validation also lands in the following rows of `results.csv`, which shifts its columns and stops `results.png` from being drawn, and a value of `None`, such as `trainer.fitness` on an epoch without validation, makes DVCLive raise `InvalidDataTypeError` and stops the training.

## Configuration

### Enable and Disable

Turn the `dvc` [setting](../usage/settings.md) off or on again:

!!! example "Change the DVC setting"

    === "CLI"

        ```bash
        yolo settings dvc=False # stop logging to DVCLive
        yolo settings dvc=True  # log again
        ```

    === "Python"

        ```python
        from ultralytics import settings

        settings.update({"dvc": False})  # do not log the next training to DVCLive
        ```

The setting is saved in the Ultralytics settings file, so it stays until you change it, and it is read each time a trainer is created, so a `settings.update()` applies to the next `train()` call in the same Python process.

### Experiment Names

DVCLive gives each experiment a generated two-word name, such as `tidal-ribs`; the `name` and `project` arguments of the training do not name the experiment and do not move `dvclive/`. To choose the name, set `DVC_EXP_NAME` for the training:

```bash
DVC_EXP_NAME=yolo26n-coco8 yolo train model=yolo26n.pt data=coco8.yaml epochs=3 imgsz=640
```

DVCLive does not reuse a name that an experiment already has: the next training with the same `DVC_EXP_NAME` logs `Experiment conflicts with existing experiment 'yolo26n-coco8'.` and gets a generated name.

### Environment Variables

Ultralytics passes no name or folder to DVCLive, so these DVCLive environment variables, set before training, are how you change what it does:

| Variable           | Default          | Effect                                                                                                                                                                                                                          |
| ------------------ | ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `DVC_EXP_NAME`     | A generated name | Name of the experiment that the training saves, see [Experiment Names](#experiment-names)                                                                                                                                       |
| `DVCLIVE_RESUME`   | `false`          | `true` keeps the values already in `dvclive/` and continues their steps; set it only for a resume, since a new training with it set continues the previous training's series. See [Resume and Multi-GPU](#resume-and-multi-gpu) |
| `DVCLIVE_LOGLEVEL` | `WARNING`        | `INFO` also prints the experiment name at the start, such as `Logging to experiment 'yolo26n-coco8'`                                                                                                                            |

### Use a Live Run You Started

Ultralytics YOLO does not log into a `dvclive.Live()` run that you open around `train()`: it starts its own run in the same `dvclive/` folder, which removes what your run logged before, and when your run ends it rewrites `dvclive/metrics.json` without the training's metrics. Both runs save an experiment. Log your own values through `trainer.metrics` instead, as in [What Gets Logged](#what-gets-logged).

## Compare Experiments

`dvclive/` holds only the last training; every finished training stays available as a DVC experiment of the Git commit it started from. After two or more trainings with different arguments, such as `imgsz=512` and `imgsz=640`, `dvc exp show` prints one row per experiment of the current commit, with the training arguments and the final metrics as columns; after a new `git commit`, add `-A` to `dvc exp show` and `dvc exp list` to include the experiments of earlier commits. To compare the metric plots of experiments, render them to `dvc_plots/index.html`:

```bash
dvc plots diff $(dvc exp list --names-only)
```

To work with the experiments in Python, load them with DVC's [`exp_show()`](https://doc.dvc.org/api-reference/exp_show) into pandas, which DVCLive does not install, and plot the arguments against a metric with Plotly:

```bash
pip install pandas plotly
```

```python
import dvc.api
import pandas as pd
from plotly.express import parallel_coordinates

columns = ["Experiment", "epochs", "imgsz", "model", "metrics.mAP50-95(B)"]
df = pd.DataFrame(dvc.api.exp_show(), columns=columns).dropna().reset_index(drop=True)
print(df)

fig = parallel_coordinates(df, columns, color="metrics.mAP50-95(B)")
fig.show()
```

`exp_show()` returns the experiments of the current Git commit, plus the workspace and the commit as rows without an experiment name, and `dropna()` leaves one row per detection experiment; for other tasks, use the task's metric key from the table in [What Gets Logged](#what-gets-logged). In a Jupyter notebook, show the plots that `dvc plots diff` wrote in the cell output:

```python
from IPython.display import HTML

HTML(filename="./dvc_plots/index.html")
```

## Resume and Multi-GPU

- **Resume**: `yolo train resume model=path/to/last.pt` starts a new `dvclive/`, so the values of the epochs before the interruption are removed and the steps start again at 0. Set `DVCLIVE_RESUME=true` for the resume to keep them and continue the steps; the resumed training is saved as one experiment when it finishes:

    ```bash
    DVCLIVE_RESUME=true yolo train resume model=runs/detect/train/weights/last.pt
    ```

- **Ctrl+C**: Ultralytics writes each epoch to `dvclive/` as it ends, so the finished epochs stay, except at most the last one, but the training is not saved as an experiment and `best.pt` is not copied: stopped after 200 epochs, `dvclive/` held all 200; in another run stopped after 84, it held 83.
- **Killed process**: a process stopped by SIGKILL, as the out-of-memory killer does, also leaves the epochs written so far and no experiment: killed during epoch 197, `dvclive/` held 196.
- **Failed training**: when training raises an error, no experiment is saved for it, and the next `train()` in the same directory starts `dvclive/` again.
- **Multi-GPU**: with `device=0,1`, only the process on the first GPU logs, so one training saves one experiment.

## Limitations and Troubleshooting

- **`AttributeError: 'NoneType' object has no attribute 'add'`**: training with `dvclive` installed outside a Git repository logs `Can't save experiment without a Git Repo.`, trains, and raises this error from DVCLive at the very end, after `best.pt` is saved, so `train()` raises instead of returning its metrics and `yolo train` exits with code 1. Train inside a Git repository with a commit, as in the [Quickstart](#quickstart), or run `yolo settings dvc=False`. Ran on Linux and macOS.
- **`DVCLive installed but not initialized correctly, not logging this run. Empty git repo`**: the Git repository has no commit yet, and nothing is logged. Make a first commit.
- **`DVCLive installed but not initialized correctly, not logging this run. Live.__init__() got an unexpected keyword argument 'cache_images'`**: `dvclive` 2.11 is too old for the Ultralytics callback, and nothing is logged; with `dvclive` older than 2.11.0, training logs `dvclive2.11.0 is required, but dvclive==2.10.0 is currently installed` instead. Upgrade with `pip install -U dvclive`.
- **`The following untracked files were present in the workspace before saving but will not be included in the experiment commit:`**: files that Git does not track or ignore are not part of the experiment. Commit `.dvc/` and `.dvcignore`, and add the run folder, the datasets and the weights to `.gitignore`, as in the [Quickstart](#quickstart).
- **Nothing is logged**: check that `yolo settings` shows `dvc: True` (see [Enable and Disable](#enable-and-disable)). When the `dvclive` package is not installed, training runs without a message about DVCLive; install it with `pip install dvclive`.
- **Runs from several trackers**: the ClearML, Comet and MLflow [settings](../usage/settings.md) are also `True` by default, so each of them that is installed also tries to log the training. Turn off the ones you do not use, for example `yolo settings mlflow=False`.

For other errors, see the [Common Issues guide](../guides/yolo-common-issues.md).

## About DVCLive

[DVCLive](https://doc.dvc.org/dvclive) is the Python logging library of [DVC](https://doc.dvc.org/), the open-source data version control tool; it records experiments as Git commits that `dvc exp` commands list and compare, and it ships its own [Ultralytics YOLO page](https://doc.dvc.org/dvclive/ml-frameworks/yolo). See also the [Ultralytics blog post on experiment tracking with DVC](https://www.ultralytics.com/blog/experiment-tracking-with-ultralytics-yolo11-and-dvc).

## FAQ

### How do I track Ultralytics YOLO training with DVCLive?

Ultralytics YOLO logs to DVCLive as soon as `dvclive` is installed, because the `dvc` setting is `True` by default; train from a Git repository with at least one commit and run `dvc exp show` afterwards, as in the [Quickstart](#quickstart).

### Why does Ultralytics YOLO training fail at the end with `'NoneType' object has no attribute 'add'`?

Ultralytics YOLO training with `dvclive` installed raises this error at the end when it runs outside a Git repository; train inside a Git repository or turn the integration off, as [Limitations and Troubleshooting](#limitations-and-troubleshooting) explains.

### How do I compare Ultralytics YOLO trainings logged with DVCLive?

Ultralytics YOLO saves each finished training as a DVC experiment, so `dvc exp show` lists the experiments of the current Git commit side by side and `dvc plots diff $(dvc exp list --names-only)` plots them together; see [Compare Experiments](#compare-experiments).

### How do I resume an Ultralytics YOLO training without losing its DVCLive history?

Ultralytics YOLO starts a new `dvclive/` folder when a training resumes, so set `DVCLIVE_RESUME=true` before the resume to keep the earlier epochs; see [Resume and Multi-GPU](#resume-and-multi-gpu).
