---
title: YOLO26 Training Logging with Comet ML
comments: true
description: Log Ultralytics YOLO26 training to Comet with comet_ml installed and an API key set. Covers metric keys per task, plots, confusion matrix, image predictions, the best.pt model, COMET_* variables, offline upload and resume.
keywords: YOLO26, Comet, Comet ML, comet_ml, Ultralytics, experiment tracking, COMET_API_KEY, COMET_PROJECT_NAME, COMET_START_ONLINE, offline mode, comet upload, confusion matrix, model checkpoints, resume training
---

# Elevating YOLO26 Training: Simplify Your Logging Process with Comet

<p align="center">
  <img width="640" src="https://www.comet.com/docs/v2/img/landing/home-hero.svg" alt="Comet ML experiment tracking dashboard">
</p>

[Comet](https://www.comet.com/site/) is a hosted service for tracking machine learning experiments. Once the `comet_ml` package is installed and your Comet API key is set, [Ultralytics YOLO26](../models/yolo26.md) training logs every training argument, the losses, learning rates and validation metrics of each epoch, the training plots, a confusion matrix and the trained `best.pt` to a Comet experiment, with no change to the training code: the `comet` [setting](../usage/settings.md) is `True` by default.

## At a Glance

| Property               | Details                                                                                                                                                                      |
| ---------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Setting                | `comet`, `True` by default; logging starts once `comet_ml` is installed and an API key is set                                                                                |
| Package                | [`comet_ml`](https://pypi.org/project/comet-ml/) 3.47.0 or later, see [Requirements](#quickstart)                                                                            |
| Logs                   | Training arguments, per-epoch losses, learning rates and validation metrics, plots, a confusion matrix and `best.pt`, see [What Gets Logged](#what-gets-logged)              |
| Destination            | Your default Comet workspace or `COMET_WORKSPACE`, or a local `.zip` archive with `COMET_START_ONLINE=0`                                                                     |
| Project and experiment | `COMET_PROJECT_NAME`, else `project`, else Comet's `general` project; Comet generates the experiment name, see [Project and Experiment Names](#project-and-experiment-names) |
| Scope                  | Training only, all seven tasks; off on GitHub Actions runners and under pytest, see [Limitations](#limitations-and-troubleshooting)                                          |

!!! tip "Track on Ultralytics Platform"

    With an [Ultralytics Platform](https://platform.ultralytics.com) API key and a `project` set, the same training also streams its metrics to the Platform dashboard on Python 3.11 or later. See [Remote Training](../platform/train/cloud-training.md#remote-training).

## Quickstart

Install Ultralytics and the Comet client, then, with a [Comet account](https://www.comet.com/signup), store your [Comet API key](https://www.comet.com/account-settings/apiKeys) once with `comet login`, which prompts for it:

```bash
pip install ultralytics comet_ml
```

```bash
comet login # paste the API key from https://www.comet.com/account-settings/apiKeys
```

`comet login` saves the key to `~/.comet.config`. On a machine without a terminal, such as a CI job, set the `COMET_API_KEY` environment variable instead; on GitHub Actions runners, Ultralytics does not log to Comet (see [Limitations](#limitations-and-troubleshooting)).

| Requirement   | Version                                                                                                                         |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| Python        | 3.8 or later, as for Ultralytics; ran with 3.12.3 and 3.8.20                                                                    |
| `comet_ml`    | 3.47.0 or later; ran with 3.59.0 and 3.47.0. Ultralytics checks no version, see [Limitations](#limitations-and-troubleshooting) |
| `ultralytics` | Ran with 8.4.231                                                                                                                |
| OS            | Ran on Linux x86-64                                                                                                             |

!!! example "Train with Comet logging"

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n.pt")
        model.train(data="coco8.yaml", epochs=3, imgsz=640, project="yolo26-comet")
        ```

    === "CLI"

        ```bash
        yolo train model=yolo26n.pt data=coco8.yaml epochs=3 imgsz=640 project=yolo26-comet
        ```

The training log shows where the experiment went; open the link to see its charts:

```text
COMET INFO: Experiment is live on comet.com https://www.comet.com/<workspace>/yolo26-comet/<experiment-key>
```

With `coco8.yaml`, every chart point sits at step 0, so set the chart's x-axis to `epoch` in Comet; see [What Gets Logged](#what-gets-logged).

<p align="center">
  <img width="1024" src="https://cdn.ul.run/i/f9e3325e6008365251851cf1a86125ba.avif" alt="Comet project panels of a YOLO26n model trained on the construction PPE dataset for 30 epochs, with mAP50, mAP50-95, precision, recall, training and validation losses and the learning rate charted against epoch">
</p>

## What Gets Logged

The [Ultralytics Comet callback](../reference/utils/callbacks/comet.md) logs one Comet experiment per training:

| Item               | Logged as                                                                                                                                                                                                                                               | When                                                                                                                |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| Training arguments | Parameters: one per [configuration argument](../usage/cfg.md), predict and export ones included, plus `save_dir` and Comet's `curr_epoch` and `curr_step`; with the `yolo` CLI, Comet also logs the words after `yolo` as `run_arg_0`, `run_arg_1`, ... | Once, before the first epoch                                                                                        |
| Logging settings   | Others: `eval_batch_logging_interval`, `log_confusion_matrix_on_eval`, `log_image_predictions`, `max_image_predictions`, and `Created from`, which reads `ultralytics`, or `pytorch` when `comet_ml` was imported before PyTorch                        | Once, before the first epoch                                                                                        |
| Model information  | `model/parameters`, `model/GFLOPs`, `model/speed_PyTorch(ms)`                                                                                                                                                                                           | Once, after the first epoch; not in a resumed training                                                              |
| Learning rates     | `lr/pg0`, `lr/pg1`, ..., one per optimizer parameter group: 3 with AdamW or SGD, 8 with MuSGD, which `optimizer=auto` picks for trainings over 10,000 iterations, see [MuSGD](../modes/train.md#musgd-optimizer)                                        | As validation metrics                                                                                               |
| Training losses    | `train/<loss>`                                                                                                                                                                                                                                          | After each epoch                                                                                                    |
| Validation losses  | `val/<loss>`                                                                                                                                                                                                                                            | After each epoch; with `val=False`, only the last epoch is validated and the other epochs log `0`                   |
| Validation metrics | `metrics/<metric>`                                                                                                                                                                                                                                      | As validation losses, plus once more, one epoch after the last trained epoch, for the final validation of `best.pt` |
| Plots              | Images of the plot files, such as `labels.jpg`, `train_batch0.jpg`, `val_batch0_pred.jpg`, `BoxPR_curve.png` and `confusion_matrix.png`                                                                                                                 | Once, when training finishes; with `plots=False`, none                                                              |
| Confusion matrix   | Comet confusion matrix, for every task except depth                                                                                                                                                                                                     | Once, when training finishes, and at each `save_period` checkpoint with `COMET_EVAL_LOG_CONFUSION_MATRIX=true`      |
| Image predictions  | Validation images with their ground-truth and predicted boxes, for detect and segment, up to 100 images                                                                                                                                                 | With `save_json=True`: when training finishes, and at each `save_period` checkpoint                                 |
| Results            | `results.csv` as a table and `args.yaml` as an asset                                                                                                                                                                                                    | Once, when training finishes                                                                                        |
| Weights            | Model `Ultralytics` (`COMET_MODEL_NAME`) holding `best.pt`                                                                                                                                                                                              | Once, when training finishes, and at each `save_period` checkpoint, which replaces the earlier file                 |

Comet also logs what its own client collects, such as the training script's source code and system metrics; see Comet's [SDK configuration](https://www.comet.com/docs/v2/guides/experiment-management/configure-sdk/) for its `COMET_AUTO_LOG_*` switches.

The metric keys keep the column names of `results.csv`, parentheses included, such as `metrics/mAP50-95(B)`. They depend on the task and the model. For YOLO26 models:

| Task     | Validation metrics                                                                                                                                                             | Losses (`train/<loss>` and `val/<loss>`)                                | Curve images                        |
| -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------- | ----------------------------------- |
| Detect   | `metrics/precision(B)`, `metrics/recall(B)`, `metrics/mAP50(B)`, `metrics/mAP50-95(B)`                                                                                         | `box_loss`, `cls_loss`, `l1_loss`                                       | `Box*_curve.png`                    |
| Segment  | `metrics/precision(B)`, `metrics/recall(B)`, `metrics/mAP50(B)`, `metrics/mAP50-95(B)`, `metrics/precision(M)`, `metrics/recall(M)`, `metrics/mAP50(M)`, `metrics/mAP50-95(M)` | `box_loss`, `cls_loss`, `l1_loss`, `seg_loss`, `sem_loss`               | `Box*_curve.png`, `Mask*_curve.png` |
| Semantic | `metrics/mIoU`, `metrics/pixel_acc`                                                                                                                                            | `aux_loss`, `ce_loss`, `dice_loss`                                      | None                                |
| Depth    | `metrics/abs_rel`, `metrics/delta1`, `metrics/delta2`, `metrics/delta3`, `metrics/rmse`, `metrics/silog`                                                                       | `dgrad_loss`, `dlog_loss`                                               | None                                |
| Classify | `metrics/accuracy_top1`, `metrics/accuracy_top5`                                                                                                                               | `loss`                                                                  | None                                |
| Pose     | `metrics/precision(B)`, `metrics/recall(B)`, `metrics/mAP50(B)`, `metrics/mAP50-95(B)`, `metrics/precision(P)`, `metrics/recall(P)`, `metrics/mAP50(P)`, `metrics/mAP50-95(P)` | `box_loss`, `cls_loss`, `kobj_loss`, `l1_loss`, `pose_loss`, `rle_loss` | `Box*_curve.png`, `Pose*_curve.png` |
| OBB      | `metrics/precision(B)`, `metrics/recall(B)`, `metrics/mAP50(B)`, `metrics/mAP50-95(B)`                                                                                         | `angle_loss`, `box_loss`, `cls_loss`, `l1_loss`                         | `Box*_curve.png`                    |

With `save_json=True`, detect training also logs `metrics/mAP_small(B)`, `metrics/mAP_medium(B)` and `metrics/mAP_large(B)`, computed with [`faster-coco-eval`](https://pypi.org/project/faster-coco-eval/), which Ultralytics installs on first use; when it cannot be installed, for example with `YOLO_AUTOINSTALL=False`, the three are logged as `0`.

YOLO11 and YOLOv8 models log `dfl_loss` in place of `l1_loss`, and their pose models log no `rle_loss`.

Each metric carries the epoch, and Comet charts it against a step that Ultralytics sets to the epoch times the number of whole batches in the training set. With fewer training images than `batch`, such as `coco8.yaml` at the default `batch=16`, that step is `0` for every epoch, so set the chart's x-axis to `epoch` in Comet.

The predicted boxes of an image are every box that the validation keeps, so filter them by score in Comet. Their scores are multiplied by `COMET_MAX_CONFIDENCE_SCORE`, `100` by default; ground-truth boxes are labeled `gt_<class>` and carry that factor as their score. Segment predictions carry mask outlines only when [`faster-coco-eval`](https://pypi.org/project/faster-coco-eval/) is installed; otherwise they are boxes.

To log your own values into the same experiment, add them to `trainer.metrics` in an `on_fit_epoch_end` [callback](../usage/callbacks.md) added with `model.add_callback()`, which runs before the Comet one.

## Configuration

### Enable and Disable

Turn Ultralytics Comet logging off or on with the `comet` setting:

!!! example "Change the Comet setting"

    === "CLI"

        ```bash
        yolo settings comet=False # stop logging to Comet
        yolo settings comet=True  # log again
        ```

    === "Python"

        ```python
        from ultralytics import settings

        settings.update({"comet": False})  # do not log the next training to Comet
        ```

The setting is saved, so it also applies to later sessions, and it is read each time a trainer is created, so a `settings.update()` applies to the next `train()` call in the same Python process.

### Project and Experiment Names

| Comet field     | Taken from                                                                                                                                                                                                            |
| --------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Workspace       | `COMET_WORKSPACE`, else the default workspace of your API key                                                                                                                                                         |
| Project         | `COMET_PROJECT_NAME`, else the `project` argument, else Comet's `general` project; Comet lowercases it, replaces other characters with `-` and drops leading ones, so `Probe_Names Mixed` becomes `probe-names-mixed` |
| Experiment name | Generated by Comet from two words and a number, such as `indigo_mesa_6180`; the `name` argument names only the local run folder and appears in the parameters                                                         |

A training gets its own Comet experiment unless one is already running in the process and neither `COMET_PROJECT_NAME` nor `project` names a different project (see **Failed training** under [Resume and Multi-GPU](#resume-and-multi-gpu)), so a second training with the same `name` is a second experiment. An absolute `project` such as `/data/experiments` becomes the Comet project `data-experiments`. To choose the experiment name, start the experiment yourself (see [Use an Experiment You Started](#use-an-experiment-you-started)).

### Environment Variables

Set these before training starts. Ultralytics reads the first eight; the others are read by Comet:

| Variable                            | Default                | Effect                                                                                                                                                                                                                      |
| ----------------------------------- | ---------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `COMET_PROJECT_NAME`                | Not set                | Comet project, in place of the `project` argument                                                                                                                                                                           |
| `COMET_START_ONLINE`                | `1`                    | `0` writes the experiment to a local archive, see [Offline Mode and Upload](#offline-mode-and-upload)                                                                                                                       |
| `COMET_MODEL_NAME`                  | `Ultralytics`          | Name of the logged model                                                                                                                                                                                                    |
| `COMET_MAX_IMAGE_PREDICTIONS`       | `100`                  | Most validation images with predictions logged in one training                                                                                                                                                              |
| `COMET_EVAL_BATCH_LOGGING_INTERVAL` | `1`                    | Log the images of every Nth validation batch; a detect or segment validation batch holds twice the training `batch`, so on `coco8.yaml` with `batch=1`, `2` logs the two images of the second of its two validation batches |
| `COMET_EVAL_LOG_IMAGE_PREDICTIONS`  | `true`                 | `false` logs no image predictions                                                                                                                                                                                           |
| `COMET_EVAL_LOG_CONFUSION_MATRIX`   | `false`                | `true` also logs the confusion matrix at each `save_period` checkpoint                                                                                                                                                      |
| `COMET_MAX_CONFIDENCE_SCORE`        | `100.0`                | Factor applied to the predicted scores; `1.0` keeps them between 0 and 1                                                                                                                                                    |
| `COMET_API_KEY`                     | Not set                | API key, in place of `comet login`                                                                                                                                                                                          |
| `COMET_WORKSPACE`                   | Your default workspace | Comet workspace to log to                                                                                                                                                                                                   |
| `COMET_OFFLINE_DIRECTORY`           | `.cometml-runs`        | Folder of the offline archives, relative to the current directory                                                                                                                                                           |
| `COMET_URL_OVERRIDE`                | Comet's hosted service | Address of a self-hosted Comet server; only Comet's hosted service and an unreachable address were run for this page                                                                                                        |

The two `COMET_EVAL_LOG_*` switches accept `1`, `true`, `yes`, `on`, `y` and `t` for on, in any case; any other value is off. `COMET_MODE=offline` is the deprecated form of `COMET_START_ONLINE=0`: Ultralytics reads it only when `COMET_START_ONLINE` is not set, and then logs a deprecation warning.

### Use an Experiment You Started

When a Comet experiment is already running in the same process, Ultralytics logs into it when neither `COMET_PROJECT_NAME` nor `project` is set or when they match the experiment's project, and ends the experiment when training finishes:

```python
import comet_ml

from ultralytics import YOLO

experiment = comet_ml.start(project_name="yolo26-comet")
experiment.set_name("yolo26n-coco8")
experiment.log_parameter("dataset_version", "v2")
YOLO("yolo26n.pt").train(data="coco8.yaml", epochs=3, imgsz=640, project="yolo26-comet")
```

- **Ended after training**: log your own values before `train()`. A second `train()` in the same process starts a new experiment.
- **Another project**: with a `project` that differs from your experiment's, Comet ends your experiment as training starts, with `COMET WARNING: Ending the running experiment and creating a new Experiment because:` followed by `project_name doesn't match`, and training goes to a new experiment in that project; values you log to your experiment afterwards are not recorded.
- **Multi-GPU**: with `device=0,1`, training runs in a separate process that does not see your experiment, so the metrics go to a new experiment and yours stays empty.

## Offline Mode and Upload

With `COMET_START_ONLINE=0`, Ultralytics YOLO training writes the Comet experiment to a `.zip` archive in the `.cometml-runs` folder of the current directory and sends nothing; `comet upload` sends it later as a normal experiment, with the same metrics, plots and model:

```bash
export COMET_START_ONLINE=0
yolo train model=yolo26n.pt data=coco8.yaml epochs=3 imgsz=640 project=yolo26-comet
unset COMET_START_ONLINE
comet upload .cometml-runs/*.zip
```

`comet upload` is part of Comet's [command-line tools](https://www.comet.com/docs/v2/api-and-sdk/command-line/reference/). Comet prints the exact `comet upload` command at the end of training, and names the experiment when it is uploaded. Uploading needs the API key, as online logging does.

## Resume and Multi-GPU

- **Resume**: `yolo train resume model=path/to/last.pt` logs to a new Comet experiment whose epochs continue from where training stopped, starting at epoch 187 after an interruption at epoch 186, without the model information; the interrupted experiment keeps the earlier epochs.
- **Ctrl+C**: the experiment ends `finished`, without the plots, confusion matrix, `results.csv` and `args.yaml`, and without the model unless a `save_period` checkpoint logged it.
- **Killed process**: when the process is stopped by SIGKILL, as the out-of-memory killer does, its experiment shows as running until Comet notices: with comet_ml 3.59.0, Comet marked a killed experiment `finished` within 60 seconds, with the metrics up to the kill but without the training arguments and the model.
- **Failed training**: when training raises an error after the dataset check, the experiment ends `finished`, without the model unless a `save_period` checkpoint logged it, and the next `train()` in the same process logs to a new experiment. When the dataset check fails, for example on a dataset that does not exist, the experiment stays running, and the next `train()` in the same process with the same project logs into it; run `comet_ml.get_running_experiment().end()` before retrying to get a new experiment.
- **Multi-GPU**: with `device=0,1`, only the process on the first GPU logs, so one training is one Comet experiment.

## Limitations and Troubleshooting

- **`Comet installed but not initialized correctly, not logging this run. Comet.ml requires an API key.`**: no API key is stored or set, with or without a terminal. Training runs without logging; run `comet login` or set `COMET_API_KEY`.
- **`COMET ERROR: The given API key '...' is invalid on 'www.comet.com', please check it against the dashboard.`**: training runs without logging. Copy the key again from your [API keys page](https://www.comet.com/account-settings/apiKeys).
- **`COMET ERROR: Failed to establish a connection to Comet server. Please check your internet connection.`**: when Comet cannot reach its server, for example a wrong `COMET_URL_OVERRIDE`, training started 35 s later with comet_ml 3.59.0 and ran without logging. Check the network, or set `COMET_START_ONLINE=0` to train now and run `comet upload` later.
- **`Comet installed but not initialized correctly, not logging this run. start() got an unexpected keyword argument 'project_name'`**: comet_ml older than 3.47.0 is installed. With 3.40.0 and 3.46.0, training ran without logging; with 3.39.0, it then stopped after the first epoch with `AttributeError: module 'comet_ml' has no attribute 'get_running_experiment'`. Upgrade with `pip install -U comet_ml`, or turn the integration off with `yolo settings comet=False`.
- **`COMET WARNING: To get all data logged automatically, import comet_ml before the following modules: torch.`**: Comet prints it when PyTorch is imported before `comet_ml`, as in every training that does not import `comet_ml` first; everything in [What Gets Logged](#what-gets-logged) is logged anyway.
- **`COMET ERROR: We failed to read file '.../confusion_matrix.png' for uploading.`**: depth training prints it for `confusion_matrix.png` and `confusion_matrix_normalized.png`, which depth does not write; everything else is logged.
- **Nothing is logged**: check that `yolo settings` shows `comet: True` (see [Enable and Disable](#enable-and-disable)). When `comet_ml` is not installed, training runs without a message about Comet; install it with `pip install comet_ml`, and restart the Python process or notebook kernel if it already ran a training, because Ultralytics looks for `comet_ml` only at the first training of a process.
- **Nothing is logged on GitHub Actions**: Ultralytics does not log to Comet, without a message, when the `GITHUB_ACTIONS`, `GITHUB_WORKFLOW` and `RUNNER_OS` variables are all set, as on GitHub Actions runners, or under pytest.
- **Runs from several trackers**: the ClearML, DVC and MLflow [settings](../usage/settings.md) are also `True` by default, so each of them that is installed also tries to log the training. Turn off the ones you do not use, for example `yolo settings mlflow=False`.

For other errors, see the [Common Issues guide](../guides/yolo-common-issues.md).

## About Comet

[Comet](https://www.comet.com/site/) is a service for tracking, comparing and managing machine learning experiments and models. Comet's own [YOLOv8 integration guide](https://www.comet.com/docs/v2/integrations/third-party-tools/yolov8/) covers the same callback, and its blog shows [segmentation training with Comet](https://www.comet.com/site/blog/fine-tuning-yolov8-for-image-segmentation-with-comet/). For a walkthrough, watch the video below.

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/LPodYpvKkvI"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> How to Use Comet for Ultralytics YOLO Model Training Logs and Metrics 🚀
</p>

## FAQ

### How do I log Ultralytics YOLO training to Comet?

Ultralytics YOLO logs to Comet once `comet_ml` is installed and your API key is stored with `comet login` or set in `COMET_API_KEY`; then train as usual and open the link from the training log, as in the [Quickstart](#quickstart).

### Why does my Ultralytics YOLO training not appear in Comet?

Ultralytics YOLO logs to Comet only when `comet_ml` 3.47.0 or later is installed, an API key is set, the `comet` setting is `True` and training does not run on GitHub Actions or under pytest. The training log names the cause, except when `comet_ml` is missing, the setting is off, or training runs on GitHub Actions or under pytest; see [Limitations and Troubleshooting](#limitations-and-troubleshooting).

### Can I log Ultralytics YOLO training to Comet without internet access?

Ultralytics YOLO training writes the Comet experiment to a local archive when `COMET_START_ONLINE=0` is set, and `comet upload` sends it later; see [Offline Mode and Upload](#offline-mode-and-upload).

### How do I name the Comet experiment of an Ultralytics YOLO training?

Ultralytics YOLO leaves the experiment name to Comet, so start the experiment yourself with `comet_ml.start()`, name it with `set_name()`, and train in the same process; see [Use an Experiment You Started](#use-an-experiment-you-started).
