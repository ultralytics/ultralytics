---
title: YOLO26 ClearML Integration for MLOps
comments: true
description: Log Ultralytics YOLO26 training to ClearML, on by default once clearml-init has run. Covers the scalars per task, plots, debug samples, the best.pt output model, task names, ClearML Agent re-runs, datasets and resume.
keywords: YOLO26, ClearML, Ultralytics, experiment tracking, clearml-init, ClearML task, ClearML Agent, clearml-data, ClearML Server, CLEARML_OFFLINE_MODE, resume training, MLOps
---

# Training YOLO26 with ClearML: Streamlining Your MLOps Workflow

<p align="center">
  <img width="100%" src="https://cdn.ul.run/i/d20155d7401dfbd70a5e486371ff32f1.avif" alt="ClearML MLOps platform dashboard">
</p>

[ClearML](https://clear.ml/) is an [MLOps](https://www.ultralytics.com/glossary/machine-learning-operations-mlops) platform for tracking experiments, running them on remote machines and versioning data, available as a hosted service or as a server you run yourself. Once the `clearml` package is installed and `clearml-init` has connected it to a ClearML server, [Ultralytics YOLO26](../models/yolo26.md) training creates a ClearML task and logs every training argument, the losses, learning rates and validation metrics of each epoch, the training plots and the trained `best.pt` to it, with no change to the training code. The `clearml` [setting](../usage/settings.md) that turns this on is `True` by default.

## At a Glance

| Property         | Details                                                                                                                                                    |
| ---------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Setting          | `yolo settings clearml=True`, the default                                                                                                                  |
| Package          | [`clearml`](https://pypi.org/project/clearml/), connected to a server with `clearml-init`; Ultralytics checks no version                                   |
| Logs             | Training arguments, per-epoch losses, learning rates and validation metrics, plots, debug samples and `best.pt`, see [What Gets Logged](#what-gets-logged) |
| Destination      | The ClearML server in `~/clearml.conf` or the `CLEARML_*` variables: the hosted [app.clear.ml](https://app.clear.ml/) or a self-hosted ClearML Server      |
| Project and task | `project`, else `Ultralytics`; task name from `name`, see [Project and Task Names](#project-and-task-names)                                                |
| Scope            | Training only, all seven tasks; see [Resume and Multi-GPU](#resume-and-multi-gpu) for which task each training logs to                                     |

!!! tip "Track on Ultralytics Platform"

    With an [Ultralytics Platform](https://platform.ultralytics.com) API key and a `project` set, the same training also streams its metrics to the Platform dashboard on Python 3.11 or later, with no ClearML server or account. See [Remote Training](../platform/train/cloud-training.md#remote-training).

## Quickstart

Install Ultralytics and the ClearML SDK, then run `clearml-init` once and paste the credentials that **Create new credentials** shows on the [ClearML workspace settings page](https://app.clear.ml/settings/workspace-configuration):

```bash
pip install ultralytics clearml
clearml-init
```

`clearml-init` writes the server addresses and keys to `~/clearml.conf`; nothing else needs to be turned on.

| Requirement     | Version                                                                 |
| --------------- | ----------------------------------------------------------------------- |
| Python          | `clearml` declares none; ran with 3.14.0, 3.12.3 and 3.8.20             |
| `clearml`       | No version check; ran with 2.4.0, 2.0.0, 1.16.5 and 1.14.4              |
| ClearML server  | Ran with the hosted app.clear.ml and a self-hosted ClearML Server 2.4.0 |
| `clearml-agent` | For remote runs only; ran with 4.0.19                                   |
| `ultralytics`   | Ran with 8.4.230                                                        |
| OS              | Ran on Linux x86-64 and macOS on Apple silicon                          |

!!! example "Train with ClearML logging"

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n.pt")
        model.train(data="coco8.yaml", epochs=3, imgsz=640, project="yolo26-clearml", name="coco8")
        ```

    === "CLI"

        ```bash
        yolo train model=yolo26n.pt data=coco8.yaml epochs=3 imgsz=640 project=yolo26-clearml name=coco8
        ```

The training log shows the task that Ultralytics created; open the results page link to follow the training:

```text
ClearML Task: created new task id=<task id>
ClearML results page: https://app.clear.ml/projects/<project id>/tasks/<task id>/output/log
```

<img width="1024" src="https://cdn.ul.run/i/f5361127352a0127975872c45179c5fa.avif" alt="ClearML Scalars tab of a YOLO26n task trained on the construction PPE dataset, with the Summary single values and the Epoch Time, lr, metrics and train charts">

## What Gets Logged

The [Ultralytics ClearML callback](../reference/utils/callbacks/clearml.md) logs the following to the training's ClearML task. Scalars use the epoch counted from 0 as the iteration:

| Item               | Logged as                                                                                                                                                                                              | When                                                                                                                                                                                                                          |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Training arguments | **Hyperparameters > General**, one entry per [configuration argument](../usage/cfg.md) of the trainer, predict and export ones included, plus `save_dir` and ClearML's own `_ignore_remote_overrides_` | Once, before the first epoch                                                                                                                                                                                                  |
| Learning rates     | Scalar `lr`, series `lr/pg0`, `lr/pg1`, ..., one per optimizer parameter group: 8 with [MuSGD](../modes/train.md#musgd-optimizer), 3 with any other optimizer                                          | After each epoch                                                                                                                                                                                                              |
| Training losses    | Scalar `train`, series `train/<loss>`                                                                                                                                                                  | After each epoch                                                                                                                                                                                                              |
| Validation losses  | Scalar `val`, series `val/<loss>`                                                                                                                                                                      | After each epoch; with `val=False`, `0` for every epoch before the last                                                                                                                                                       |
| Validation metrics | Scalar `metrics`, series `metrics/<metric>`                                                                                                                                                            | After each epoch, plus once more, one iteration after the last trained epoch, for the final validation of `best.pt`; with `val=False`, `0` for every epoch before the last                                                    |
| Epoch time         | Scalar `Epoch Time`                                                                                                                                                                                    | As validation metrics                                                                                                                                                                                                         |
| Model information  | Single values `model/parameters`, `model/GFLOPs`, `model/speed_PyTorch(ms)`                                                                                                                            | Once, after the first epoch                                                                                                                                                                                                   |
| Final metrics      | Single values: the validation metrics of `best.pt` and `fitness`                                                                                                                                       | Once, when training finishes                                                                                                                                                                                                  |
| Debug samples      | `Mosaic`: the `train_batch` images; `Validation`: the `val_batch` label and prediction images                                                                                                          | `Mosaic` after the second epoch, so not with `epochs=1`; `Validation` from the last epoch's validation, any validation after which early stopping may trigger, and the final validation; none for depth or with `plots=False` |
| Plots              | One plot per plot file, named after it, such as `results`, `labels`, `confusion_matrix` and `BoxPR_curve`                                                                                              | Once, when training finishes; none with `plots=False`                                                                                                                                                                         |
| Weights            | Output model named after the run folder (`name`), holding `best.pt`, uploaded to the ClearML file server or to `CLEARML_DEFAULT_OUTPUT_URI`                                                            | Once, when training finishes, also with `save=False`                                                                                                                                                                          |

ClearML itself also records the console output, the installed packages and the script. Its `:monitor:machine` and `:monitor:gpu` resource scalars appeared on a 30-epoch GPU training, but not on the 2-epoch trainings of a few seconds each run for this page.

The series keep the column names of `results.csv`, parentheses included, such as `metrics/mAP50-95(B)`. They depend on the task and the model. For YOLO26 models:

| Task     | Validation metrics (`metrics`)                                                                                                                                                 | Losses (`train` and `val`)                                              | Plots                                                                                                                                                                                          |
| -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Detect   | `metrics/precision(B)`, `metrics/recall(B)`, `metrics/mAP50(B)`, `metrics/mAP50-95(B)`                                                                                         | `box_loss`, `cls_loss`, `l1_loss`                                       | `BoxF1_curve`, `BoxPR_curve`, `BoxP_curve`, `BoxR_curve`, `confusion_matrix`, `confusion_matrix_normalized`, `labels`, `results`                                                               |
| Segment  | `metrics/precision(B)`, `metrics/recall(B)`, `metrics/mAP50(B)`, `metrics/mAP50-95(B)`, `metrics/precision(M)`, `metrics/recall(M)`, `metrics/mAP50(M)`, `metrics/mAP50-95(M)` | `box_loss`, `cls_loss`, `l1_loss`, `seg_loss`, `sem_loss`               | `BoxF1_curve`, `BoxPR_curve`, `BoxP_curve`, `BoxR_curve`, `MaskF1_curve`, `MaskPR_curve`, `MaskP_curve`, `MaskR_curve`, `confusion_matrix`, `confusion_matrix_normalized`, `labels`, `results` |
| Semantic | `metrics/mIoU`, `metrics/pixel_acc`                                                                                                                                            | `aux_loss`, `ce_loss`, `dice_loss`                                      | `confusion_matrix`, `confusion_matrix_normalized`, `iou_bar_chart`, `labels`, `results`                                                                                                        |
| Depth    | `metrics/abs_rel`, `metrics/delta1`, `metrics/delta2`, `metrics/delta3`, `metrics/rmse`, `metrics/silog`                                                                       | `dgrad_loss`, `dlog_loss`                                               | `labels`, `results`                                                                                                                                                                            |
| Classify | `metrics/accuracy_top1`, `metrics/accuracy_top5`                                                                                                                               | `loss`                                                                  | `confusion_matrix`, `confusion_matrix_normalized`, `results`                                                                                                                                   |
| Pose     | `metrics/precision(B)`, `metrics/recall(B)`, `metrics/mAP50(B)`, `metrics/mAP50-95(B)`, `metrics/precision(P)`, `metrics/recall(P)`, `metrics/mAP50(P)`, `metrics/mAP50-95(P)` | `box_loss`, `cls_loss`, `kobj_loss`, `l1_loss`, `pose_loss`, `rle_loss` | `BoxF1_curve`, `BoxPR_curve`, `BoxP_curve`, `BoxR_curve`, `PoseF1_curve`, `PosePR_curve`, `PoseP_curve`, `PoseR_curve`, `confusion_matrix`, `confusion_matrix_normalized`, `labels`, `results` |
| OBB      | `metrics/precision(B)`, `metrics/recall(B)`, `metrics/mAP50(B)`, `metrics/mAP50-95(B)`                                                                                         | `angle_loss`, `box_loss`, `cls_loss`, `l1_loss`                         | `BoxF1_curve`, `BoxPR_curve`, `BoxP_curve`, `BoxR_curve`, `confusion_matrix`, `confusion_matrix_normalized`, `labels`, `results`                                                               |

YOLO11 and YOLOv8 models log `dfl_loss` in place of `l1_loss`, and their pose models log no `rle_loss`.

To log your own values into the same task, add them to `trainer.metrics` in an `on_fit_epoch_end` [callback](../usage/callbacks.md) added with `model.add_callback()`, which runs before the ClearML one: a key such as `custom/score` becomes the series `custom/score` of the scalar `custom`. Or report them with `Task.current_task().get_logger()` while the task is open.

## Configuration

### Enable and Disable

Turn Ultralytics ClearML logging on or off with the `clearml` setting:

!!! example "Change the ClearML setting"

    === "CLI"

        ```bash
        yolo settings clearml=False # stop logging to ClearML
        yolo settings clearml=True  # log again
        ```

    === "Python"

        ```python
        from ultralytics import settings

        settings.update({"clearml": False})  # the next training does not log to ClearML
        ```

The setting is read each time a trainer is created, so a `settings.update()` applies to the next `train()` call in the same Python process.

### Project and Task Names

When Ultralytics creates the task, it names it from the training arguments:

| ClearML field | Taken from                                                                                                                                                                                                    |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Project       | The `project` argument without leading `/`, so `/data/exp` becomes the nested project `data/exp`, else `Ultralytics`; a `/` inside it creates subprojects, so `team/yolo` is the project `yolo` inside `team` |
| Task name     | The [run folder](../modes/train.md#where-training-results-are-saved) name: `name`, else `train`, `train-2`, ...; a second training with `name=exp` in a new process is the task `exp-2`, as its folder is     |
| Tags          | `Ultralytics`                                                                                                                                                                                                 |
| Output model  | The run folder name, the same as the task name                                                                                                                                                                |

To name the task otherwise, [start your own task](#use-a-task-you-started).

### Environment Variables

These variables are read by ClearML, not by Ultralytics, and take precedence over `~/clearml.conf`:

| Variable                                                     | Effect on Ultralytics training                                                                                                              |
| ------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------- |
| `CLEARML_API_ACCESS_KEY`, `CLEARML_API_SECRET_KEY`           | Credentials, in place of `clearml-init`, for example in CI or on a remote machine                                                           |
| `CLEARML_API_HOST`, `CLEARML_WEB_HOST`, `CLEARML_FILES_HOST` | API, web app and file server addresses, for a [self-hosted ClearML Server](#clearml-server-and-remote-execution)                            |
| `CLEARML_CONFIG_FILE`                                        | Path of a configuration file to use in place of `~/clearml.conf`                                                                            |
| `CLEARML_DEFAULT_OUTPUT_URI`                                 | Where `best.pt` is uploaded in place of the file server, such as `file:///data/models`; see [Limitations](#limitations-and-troubleshooting) |
| `CLEARML_OFFLINE_MODE`                                       | `1` writes the task to a local folder and sends nothing; see [Limitations](#limitations-and-troubleshooting)                                |

### Use a Task You Started

When a ClearML task is already running in the process, Ultralytics logs into it instead of creating one, and leaves it open after training:

```python
from clearml import Task

from ultralytics import YOLO

task = Task.init(project_name="my-project", task_name="yolo26n-coco8")
task.connect({"dataset_version": "v2"}, name="Dataset")
YOLO("yolo26n.pt").train(data="coco8.yaml", epochs=3, imgsz=640)
task.get_logger().report_scalar("custom", "after_training", value=1.0, iteration=0)  # same task
task.close()
```

- **Names**: the task keeps your project, name and tags; `project` and `name` only name the run folder and the output model.
- **Hyperparameters**: the training arguments are added as **General**, next to your own sections.
- **Multi-GPU**: with `device=0,1`, the training process on the first GPU joins your task, so its metrics and `best.pt` land in it.

## ClearML Server and Remote Execution

### Hosted or Self-Hosted Server

Ultralytics logs to whichever server `clearml-init` or the [environment variables](#environment-variables) point to. Point them at a self-hosted [ClearML Server](https://docs.clear.ml/docs/latest/docs/deploying_clearml/clearml_server/), such as ClearML Server 2.4.0 run with Docker Compose, and Ultralytics YOLO logs the same scalars, single values, plots, debug samples and output model there as to the hosted [app.clear.ml](https://app.clear.ml/).

### Run Remotely with ClearML Agent

A [ClearML Agent](https://docs.clear.ml/docs/latest/docs/clearml_agent/) pulls tasks from a queue, recreates their environment and runs them again on its machine, such as a cloud VM, a local GPU server or a laptop:

```bash
clearml-agent daemon --queue default --foreground
```

[ClearML Autoscalers](https://docs.clear.ml/docs/latest/docs/cloud_autoscaling/autoscaling_overview/) start and stop agents on AWS, GCP and Azure within a budget you set.

In the ClearML web app you can clone a task, edit it and enqueue the clone. Edits to **Hyperparameters > General** do not reach the training: the clone trains with the original arguments. Connect your own arguments under a section of their own before training, and edit that section on the clone; the agent passes the edited values to Ultralytics YOLO26 training:

```python
from clearml import Task

from ultralytics import YOLO

task = Task.init(project_name="my-project", task_name="yolo26n-remote")
args = {"data": "coco8.yaml", "epochs": 3, "imgsz": 640}
task.connect(args, name="Args")  # edit Args/epochs on a clone; the agent passes the new value here
YOLO("yolo26n.pt").train(**args)
```

<p align="center"><br>
  <video width="100%" src="https://cdn.ul.run/v/0bda035ae9950163a7148c89b28e5023.mp4" autoplay loop muted playsinline aria-label="Cloning, Editing, and Enqueuing with ClearML"></video>
</p>

### Version Datasets with ClearML Data

Ultralytics has no ClearML dataset loader, but a dataset stored with [ClearML Data](https://docs.clear.ml/docs/latest/docs/clearml_data/) trains like any local dataset. Put the dataset YAML at the root of the dataset folder, next to `images/` and `labels/`, with no `path:` key, so that Ultralytics resolves `train:` and `val:` against the YAML's own folder, and upload the folder:

```bash
cd your_dataset_folder
clearml-data sync --project YOLO26 --name your_dataset_name --folder .
```

Then download the dataset version and pass its YAML to Ultralytics YOLO26 training:

```python
from clearml import Dataset

from ultralytics import YOLO

path = Dataset.get(dataset_project="YOLO26", dataset_name="your_dataset_name").get_local_copy()
YOLO("yolo26n.pt").train(data=f"{path}/your_dataset.yaml", epochs=3, imgsz=640)
```

With a relative `path:` such as `path: your_dataset`, Ultralytics looks for the images under its own `datasets_dir` instead and stops with `images not found`.

## Resume and Multi-GPU

- **Resume**: `yolo train resume model=path/to/last.pt` creates a new ClearML task with the same name, whose iterations continue from the interrupted epoch.
- **Ctrl+C**: the task that Ultralytics created ends `stopped`, without the output model.
- **Killed process**: when the process is stopped by SIGKILL, its task stays **Running**, without the output model, until the server stops it as non-responsive. ClearML Server 2.4.0 does this once a task has not reported for 2 hours, marking it `stopped` with the reason `Forced stop (non-responsive)`; app.clear.ml stopped it the same way within 150 minutes.
- **Failed training**: when an error ends the script, its task ends `failed`, with the error as its status reason and without the output model.
- **Several trainings in one process**: Ultralytics does not close the task it created, so every later `train()` in the same Python process, including one after a training that raised an error you caught, logs into the first task, under its name, with each training's `best.pt` added as another output model. Start each training in its own process, or [start and close your own task](#use-a-task-you-started) around each one. `model.tune()` is not affected: each iteration trains in its own process and creates its own task.
- **Multi-GPU**: with `device=0,1`, only the process on the first GPU creates and logs the task, so one training is one ClearML task.

## Limitations and Troubleshooting

- **Nothing is logged and no ClearML line is printed**: the `clearml` package is not installed in the training environment, or the `clearml` setting is `False`. Run `pip install clearml` and check `yolo settings`.
- **`ClearML installed but not initialized correctly, not logging this run. It seems ClearML is not configured on this machine!`**: no credentials were found, so training runs without ClearML. Run `clearml-init`, or set `CLEARML_API_ACCESS_KEY`, `CLEARML_API_SECRET_KEY` and the host variables.
- **`Data validation error: name=String value is too short`**: when Ultralytics creates the task, the ClearML server rejects task names shorter than 3 characters, such as `name=ab`, and Ultralytics logs `ClearML installed but not initialized correctly, not logging this run.` with this error and trains without ClearML. Use a `name` of at least 3 characters.
- **`AttributeError: 'DummyModel' object has no attribute 'locked'`**: with `CLEARML_OFFLINE_MODE=1`, training raises this error after the final validation, when Ultralytics adds `best.pt` to the offline task; `best.pt` is already saved, and ClearML still writes the offline session to a `.zip` file when the process exits. This is [a ClearML issue](https://github.com/clearml/clearml/issues/1243) of clearml 1.16.5 to 2.4.0 among the versions run, and clearml 1.14.4 finished without it. `Task.import_offline_session("<session>.zip")` uploads the session later with everything but the output model.
- **Training does not start and prints nothing after the arguments**: when the ClearML server cannot be reached, training waits before the first epoch: training had not started 60 minutes later when the server address dropped the packets, nor 13 minutes later when its port refused the connection. Check the server addresses, or turn the integration off with `yolo settings clearml=False` to train now.
- **`Insufficient permissions (write failed) for file:///...`**: the `CLEARML_DEFAULT_OUTPUT_URI` destination does not exist. Ultralytics logs `not logging this run`, but the task was already created, so it still receives the scalars and `best.pt`, without its **General** hyperparameters, and stays **Running**. Create the destination first.
- **`ClearML Initialized a new task. If you want to run remotely, please add clearml-init and connect your arguments before initializing YOLO.`**: Ultralytics logs this warning each time it creates the task itself; it is a reminder for [remote execution](#run-remotely-with-clearml-agent), not an error.
- **Runs from several trackers**: the Comet, DVC and MLflow [settings](../usage/settings.md) are also `True` by default, so each of them that is installed also tries to log the training. Turn off the ones you do not use, for example `yolo settings mlflow=False`.

For other errors, see the [Common Issues guide](../guides/yolo-common-issues.md).

## About ClearML

[ClearML](https://clear.ml/), whose SDK is Apache 2.0 licensed, is an MLOps platform for experiment tracking, remote execution with agents, data versioning and model serving, offered as a hosted service and as a self-hosted server. ClearML's [YOLOv8 integration guide](https://docs.clear.ml/docs/latest/docs/integrations/yolov8/) describes the ClearML side; for what a cloned task can change in an Ultralytics training, follow [Run Remotely with ClearML Agent](#run-remotely-with-clearml-agent). The Ultralytics blog shows how to [remotely train and monitor YOLO models with ClearML](https://www.ultralytics.com/blog/remotely-train-and-monitor-yolov5-using-clearml).

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/iLcC7m3bCes?si=oSEAoZbrg8inCg_2"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> YOLO26 MLOps Integration using ClearML
</p>

## FAQ

### How do I log Ultralytics YOLO training to ClearML?

Ultralytics YOLO logs to ClearML once `clearml` is installed and `clearml-init` has stored your credentials, because the `clearml` setting is `True` by default; then train as usual and open the results page link from the training log, as in the [Quickstart](#quickstart).

### Why does my Ultralytics YOLO training not appear in ClearML?

Ultralytics YOLO trains without ClearML when `clearml` is not installed, when `yolo settings clearml=False` is set, when no credentials are configured, or when Ultralytics creates the task and `name` is shorter than 3 characters; the last two print a warning, see [Limitations and Troubleshooting](#limitations-and-troubleshooting).

### How do I change the arguments of an Ultralytics YOLO training when I re-run it with ClearML Agent?

Ultralytics YOLO ignores edits to the **General** hyperparameters of a cloned ClearML task, so connect your arguments under their own section with `task.connect(args, name="Args")` and edit that section; see [Run Remotely with ClearML Agent](#run-remotely-with-clearml-agent).

### Can Ultralytics YOLO log to a self-hosted ClearML Server?

Ultralytics YOLO logs to any ClearML server that `clearml-init` or the `CLEARML_API_HOST`, `CLEARML_WEB_HOST` and `CLEARML_FILES_HOST` variables point to, with that server's own credentials; see [Hosted or Self-Hosted Server](#hosted-or-self-hosted-server).
