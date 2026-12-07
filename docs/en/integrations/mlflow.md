---
comments: true
description: Log Ultralytics YOLO26 training to MLflow, on by default. Covers the metric keys per task, parameters and artifacts, experiment and run names, environment variables, local store, tracking server and resume.
keywords: YOLO26, MLflow, Ultralytics, experiment tracking, MLFLOW_TRACKING_URI, MLFLOW_EXPERIMENT_NAME, mlflow ui, tracking server, metrics logging, artifact logging
---

# MLflow Integration for Ultralytics YOLO

<img width="1024" src="https://cdn.ul.run/i/64c0da1a71638049a8b218473f6c132d.avif" alt="MLflow experiment tracking with Ultralytics YOLO">

[MLflow](https://mlflow.org/) is an open-source platform for tracking machine learning experiments. When the `mlflow` package is installed, [Ultralytics YOLO26](../models/yolo26.md) training logs every training argument, the losses, learning rates and validation metrics of each epoch, and the trained weights and plots to MLflow, with no code change: the `mlflow` [setting](../usage/settings.md) that turns this on is `True` by default.

## At a Glance

| Property           | Details                                                                                                                                        |
| ------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| Setting            | `yolo settings mlflow=True`, the default                                                                                                       |
| Package            | [`mlflow`](https://pypi.org/project/mlflow/); Ultralytics checks no version                                                                    |
| Logs               | Training arguments, per-epoch losses, learning rates and validation metrics, then weights and plots, see [What Gets Logged](#what-gets-logged) |
| Destination        | `MLFLOW_TRACKING_URI`, or MLflow's local store in the directory you train from                                                                 |
| Experiment and run | `MLFLOW_EXPERIMENT_NAME` or `project`, else `/Shared/Ultralytics`; `MLFLOW_RUN` or `name`                                                      |
| Scope              | Training only, every task, one run per training under [multi-GPU](#resume-and-multi-gpu)                                                       |

!!! tip "Track on Ultralytics Platform"

    With an [Ultralytics Platform](https://platform.ultralytics.com) API key and a `project` set, the same training also streams its metrics to the Platform dashboard on Python 3.11 or later, with no tracking server to run. See [Remote Training](../platform/train/cloud-training.md#remote-training).

## Quickstart

Install Ultralytics and MLflow in one environment:

```bash
pip install ultralytics mlflow
```

| Requirement   | Version                                                                                      |
| ------------- | -------------------------------------------------------------------------------------------- |
| Python        | What your `mlflow` version requires, 3.10 or later for MLflow 3.2 and later; ran with 3.12.3 |
| `mlflow`      | No version check; ran with 3.18.0 and 2.22.5                                                 |
| `ultralytics` | Ran with 8.4.229                                                                             |
| OS            | Ran on Linux x86-64 and macOS on Apple silicon                                               |

!!! example "Train with MLflow logging"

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

With MLflow 3.7 and later, the Ultralytics training log shows the run going to a local database:

```text
MLflow: logging run_id(...) to sqlite:///.../mlflow.db
MLflow: disable with 'yolo settings mlflow=False'
```

Open the MLflow UI from the directory you trained from, then go to `http://127.0.0.1:5000`:

```bash
mlflow ui
```

<img width="1024" src="https://cdn.ul.run/i/fadeb64c047adb347fa87f3d1571faa4.avif" alt="MLflow run page with validation metric charts of a YOLO26n model trained on the construction PPE dataset">

## What Gets Logged

The [Ultralytics MLflow callback](../reference/utils/callbacks/mlflow.md) logs to one MLflow run per training:

| Item               | Logged as                                                                                                                                                                 | When                                                                                                     |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| Training arguments | Parameters, one per [configuration argument](../usage/cfg.md) of the trainer, predict and export ones included, plus `save_dir`                                           | Once, before the first epoch                                                                             |
| Learning rates     | `lr/pg0`, `lr/pg1`, ..., one per optimizer parameter group: 3 with AdamW or SGD, 8 with MuSGD, which `optimizer=auto` picks for long trainings such as COCO at 300 epochs | After each epoch, at step = epoch index from 0                                                           |
| Training losses    | `train/<loss>`                                                                                                                                                            | After each epoch                                                                                         |
| Validation losses  | `val/<loss>`                                                                                                                                                              | After each epoch                                                                                         |
| Validation metrics | `metrics/<metric>`                                                                                                                                                        | After each epoch, plus once more at the step after the last epoch, for the final validation of `best.pt` |
| Weights            | The `weights/` folder: `best.pt`, `last.pt` and the `save_period` checkpoints                                                                                             | Once, when training finishes                                                                             |
| Run files          | Every `.png`, `.jpg`, `.csv`, `.pt` and `.yaml` file of the run folder, such as `args.yaml`, `results.csv` and the plots                                                  | Once, when training finishes                                                                             |

MLflow keys cannot hold parentheses, so the callback removes them: the `metrics/mAP50-95(B)` column of `results.csv` becomes `metrics/mAP50-95B`. The keys depend on the task and the model. For YOLO26 models:

| Task     | Validation metrics                                                                                                                                             | Losses (`train/<loss>` and `val/<loss>`)                                |
| -------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| Detect   | `metrics/precisionB`, `metrics/recallB`, `metrics/mAP50B`, `metrics/mAP50-95B`                                                                                 | `box_loss`, `cls_loss`, `l1_loss`                                       |
| Segment  | `metrics/precisionB`, `metrics/recallB`, `metrics/mAP50B`, `metrics/mAP50-95B`, `metrics/precisionM`, `metrics/recallM`, `metrics/mAP50M`, `metrics/mAP50-95M` | `box_loss`, `cls_loss`, `l1_loss`, `seg_loss`, `sem_loss`               |
| Semantic | `metrics/mIoU`, `metrics/pixel_acc`                                                                                                                            | `aux_loss`, `ce_loss`, `dice_loss`                                      |
| Depth    | `metrics/abs_rel`, `metrics/delta1`, `metrics/delta2`, `metrics/delta3`, `metrics/rmse`, `metrics/silog`                                                       | `dgrad_loss`, `dlog_loss`                                               |
| Classify | `metrics/accuracy_top1`, `metrics/accuracy_top5`                                                                                                               | `loss`                                                                  |
| Pose     | `metrics/precisionB`, `metrics/recallB`, `metrics/mAP50B`, `metrics/mAP50-95B`, `metrics/precisionP`, `metrics/recallP`, `metrics/mAP50P`, `metrics/mAP50-95P` | `box_loss`, `cls_loss`, `kobj_loss`, `l1_loss`, `pose_loss`, `rle_loss` |
| OBB      | `metrics/precisionB`, `metrics/recallB`, `metrics/mAP50B`, `metrics/mAP50-95B`                                                                                 | `angle_loss`, `box_loss`, `cls_loss`, `l1_loss`                         |

YOLO11 and YOLOv8 models log `dfl_loss` in place of `l1_loss`, and their pose models log no `rle_loss`.

To log your own values into the same run, add them to `trainer.metrics` in an `on_fit_epoch_end` [callback](../usage/callbacks.md) added with `model.add_callback()`, which runs before the MLflow one, or call `mlflow.log_metric()` inside a run you started yourself (see [Use a Run You Started](#use-a-run-you-started)).

## Configuration

### Enable and Disable

Turn Ultralytics MLflow logging off or back on with the `mlflow` setting:

!!! example "Change the MLflow setting"

    === "CLI"

        ```bash
        yolo settings mlflow=False # stop logging to MLflow
        yolo settings mlflow=True  # log again
        ```

    === "Python"

        ```python
        from ultralytics import settings

        settings.update({"mlflow": False})  # stop logging to MLflow
        ```

The setting is read each time a trainer is created, so a `settings.update()` applies to the next `train()` call in the same Python process.

### Experiment and Run Names

| MLflow name | Taken from, in order                                                              |
| ----------- | --------------------------------------------------------------------------------- |
| Experiment  | `MLFLOW_EXPERIMENT_NAME`, then the `project` argument, then `/Shared/Ultralytics` |
| Run         | `MLFLOW_RUN`, then the run folder name: `name`, or `train` when `name` is not set |

The run name follows the run folder, so a second training with `name=exp` is named `exp-2` in MLflow, as its folder is. An absolute `project` path such as `/data/experiments` becomes the experiment name as written, slashes included.

### Environment Variables

| Variable                          | Default                                 | Effect                                                                                                                                                                |
| --------------------------------- | --------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `MLFLOW_TRACKING_URI`             | MLflow's local store                    | Tracking server or store to log to, for example `http://127.0.0.1:5000`; read by MLflow                                                                               |
| `MLFLOW_EXPERIMENT_NAME`          | `project`, else `/Shared/Ultralytics`   | Experiment name                                                                                                                                                       |
| `MLFLOW_RUN`                      | run folder name                         | Run name                                                                                                                                                              |
| `MLFLOW_KEEP_RUN_ACTIVE`          | unset: the run is closed after training | `1`, `true`, `yes`, `on`, `y` or `t` (any case) keep the run that Ultralytics started open after training; close it with `mlflow.end_run()` before the next `train()` |
| `MLFLOW_HTTP_REQUEST_MAX_RETRIES` | `7` in MLflow 3.18.0                    | Retries of each request to a tracking server; read by MLflow, see [Limitations](#limitations-and-troubleshooting)                                                     |

### Use a Run You Started

When an MLflow run is already active, Ultralytics logs into it instead of starting a new one, and leaves it open after training:

```python
import mlflow

from ultralytics import YOLO

mlflow.set_experiment("my-experiment")
with mlflow.start_run(run_name="yolo26n-coco8"):
    YOLO("yolo26n.pt").train(data="coco8.yaml", epochs=3, imgsz=640)
    mlflow.log_metric("my_metric", 1.0)  # same run as the training metrics
```

- **One training per run**: a second `train()` inside the same run logs `MLflow: Failed to initialize: Changing param values is not allowed` and is not tracked. Start a new run for each training.
- **Experiment**: Ultralytics sets the current MLflow experiment to `project` or `/Shared/Ultralytics` during training and creates it if it is missing. Set `MLFLOW_EXPERIMENT_NAME` to your experiment's name to keep it, or call `mlflow.set_experiment()` again before you start another run.
- **Multi-GPU**: with `device=0,1`, training runs in a separate process that does not see your run, so the metrics go to a new run in the `project` or `/Shared/Ultralytics` experiment and your run stays empty.

## Local Store and Tracking Server

Without `MLFLOW_TRACKING_URI`, MLflow writes to the directory you train from: with MLflow 3.7 and later, the runs go to an SQLite database `mlflow.db` and the weights and plots to `mlruns/`, unless the directory already holds runs in an `mlruns/` file store, which MLflow keeps using; with earlier versions, both go to `mlruns/`. MLflow 3.18.0 refuses such an existing `mlruns/` file store instead, see [Limitations](#limitations-and-troubleshooting). Run `mlflow ui` from that directory to browse it.

To log Ultralytics training to a shared tracking server, start one and point `MLFLOW_TRACKING_URI` at it. With the official MLflow image:

```bash
docker run -d -p 5000:5000 -v "$PWD/mlflow-server:/srv" ghcr.io/mlflow/mlflow:v3.18.0 \
  mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri sqlite:////srv/mlflow.db --artifacts-destination /srv/artifacts
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
yolo train model=yolo26n.pt data=coco8.yaml epochs=3 imgsz=640
```

With `--artifacts-destination`, this server stores the metrics and receives the weights and plots, so the training machine keeps no MLflow files.

## Resume and Multi-GPU

- **Resume**: `yolo train resume model=path/to/last.pt` starts a new MLflow run with the same name, which continues the step numbers from the resumed epoch. A run stopped with Ctrl+C ends with status `FAILED` and no artifacts; a killed process, for example by SIGKILL or the out-of-memory killer, leaves its run `RUNNING`.
- **Failed training**: when training raises an error, the run that Ultralytics started ends with status `FAILED`, and the next `train()` in the same process logs to a new run.
- **Multi-GPU**: with `device=0,1`, only the process on the first GPU logs, so one training is one MLflow run.

## Limitations and Troubleshooting

- **Nothing is logged**: when `mlflow` is not installed, training runs without a message about MLflow; install it with `pip install mlflow`, and check that `yolo settings` shows `mlflow: True`. The runs go to the `/Shared/Ultralytics` experiment, or the `project` one, not to `Default`. `mlflow ui` ignores `MLFLOW_TRACKING_URI`: start it in the directory you trained from, pass the store you logged to with `--backend-store-uri`, or open the tracking server's own address.
- **Tracking server unreachable**: with nothing listening at the address, MLflow 3.18.0's default of 7 retries delayed the start of training to 248 s after setup began (6 s with `MLFLOW_HTTP_REQUEST_MAX_RETRIES=0`); training then logged `MLflow: Failed to initialize` and `MLflow: Not tracking this run` and continued without MLflow. Check the address in `MLFLOW_TRACKING_URI`; set `MLFLOW_HTTP_REQUEST_MAX_RETRIES=0` only to fail fast while you diagnose, as it also drops the retries during training.
- **`Failed to initialize: The filesystem tracking backend (e.g., './mlruns') is in maintenance mode`**: MLflow 3.18.0 refuses file stores, such as the `mlruns/` folder that MLflow 2 and MLflow 3.6 and earlier created, so in a directory that already holds one, the training runs without MLflow. Set `MLFLOW_TRACKING_URI=sqlite:///mlflow.db` to log new runs to a database and browse them with `mlflow ui --backend-store-uri sqlite:///mlflow.db`, convert the old runs with [`mlflow migrate-filestore`](https://mlflow.org/docs/latest/self-hosting/migrate-from-file-store), or set `MLFLOW_ALLOW_FILE_STORE=true` to keep the file store.
- **Runs from several trackers**: the ClearML, Comet and DVC [settings](../usage/settings.md) are also `True` by default, so each of them that is installed also tries to log the training. Turn off the ones you do not use, for example `yolo settings comet=False`.

For other errors, see the [Common Issues guide](../guides/yolo-common-issues.md).

## About MLflow

[MLflow](https://mlflow.org/docs/latest/index.html) is an open-source platform from [Databricks](https://www.databricks.com/) for the machine learning lifecycle, with experiment tracking, a model registry and deployment tools. Read more in the [Ultralytics blog post on MLflow logging](https://www.ultralytics.com/blog/log-ultralytics-yolo-experiments-using-mlflow-integration).

## FAQ

### How do I log Ultralytics YOLO training to MLflow?

Ultralytics YOLO logs to MLflow automatically once `mlflow` is installed: train as usual and open `mlflow ui` from the same directory, as in the [Quickstart](#quickstart).

### How do I send Ultralytics YOLO runs to a remote MLflow tracking server?

Ultralytics YOLO logs to the server set in `MLFLOW_TRACKING_URI`, so export it before training, for example `export MLFLOW_TRACKING_URI=http://my-server:5000`; see [Local Store and Tracking Server](#local-store-and-tracking-server).

### How do I turn off MLflow logging in Ultralytics?

Ultralytics stops logging to MLflow after `yolo settings mlflow=False`, even with `mlflow` installed; see [Enable and Disable](#enable-and-disable).

### How do I keep the MLflow run open after Ultralytics YOLO training?

Ultralytics YOLO leaves the MLflow run open when `MLFLOW_KEEP_RUN_ACTIVE=True` is set or when you started the run yourself, so you can log more to it; close it with `mlflow.end_run()` before the next training, see [Use a Run You Started](#use-a-run-you-started).
