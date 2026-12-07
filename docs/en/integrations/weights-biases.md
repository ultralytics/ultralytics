---
title: Weights & Biases YOLO Integration
comments: true
description: Log Ultralytics YOLO26 training to Weights & Biases after yolo settings wandb=True. Covers the logged metric keys per task, plots, PR curves, the best.pt model artifact, project and run names, offline sync and resume.
keywords: YOLO26, Weights & Biases, W&B, wandb, Ultralytics, experiment tracking, yolo settings wandb, WANDB_API_KEY, WANDB_MODE offline, wandb sync, model artifact, resume training
---

# YOLO Experiment Tracking and Visualization with Weights & Biases

<p align="center">
  <video width="800" src="https://cdn.ul.run/v/55283d7d84901048e2b19807e4c9ff04.mp4" autoplay loop muted playsinline aria-label="Weights and Biases experiment tracking"></video>
</p>

[Weights & Biases](https://wandb.ai/site) (W&B) is a hosted service for tracking machine learning experiments. Once the `wandb` package is installed, you are logged in, and the `wandb` [setting](../usage/settings.md) is `True`, [Ultralytics YOLO26](../models/yolo26.md) training logs every training argument, the losses, learning rates and validation metrics of each epoch, the training plots and the trained `best.pt` to a W&B run, with no change to the training code.

Already have [YOLO checkpoints logged in W&B](https://www.ultralytics.com/blog/migrate-yolo-models-from-wandb)? [Import their projects into Ultralytics Platform](../platform/integrations/weights-biases.md) from **Settings > Integrations > Weights & Biases**.

## At a Glance

| Property        | Details                                                                                                                                                   |
| --------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Setting         | `yolo settings wandb=True`; the default is `False`                                                                                                        |
| Package         | [`wandb`](https://pypi.org/project/wandb/), also installed by `pip install "ultralytics[logging]"`; Ultralytics checks no version                         |
| Logs            | Training arguments, per-epoch losses, learning rates and validation metrics, plots, curve charts and `best.pt`, see [What Gets Logged](#what-gets-logged) |
| Destination     | The W&B server you logged in to with `wandb login` or `WANDB_API_KEY`, or local files with `WANDB_MODE=offline`                                           |
| Project and run | `project`, else `Ultralytics`; run name from `name`, see [Project and Run Names](#project-and-run-names)                                                  |
| Scope           | Training only, all seven tasks, one run per training under [multi-GPU](#resume-and-multi-gpu)                                                             |

## Quickstart

Install Ultralytics and the W&B client, log in once with your [W&B API key](https://wandb.ai/authorize), and turn on the `wandb` setting:

```bash
pip install ultralytics wandb
```

```bash
wandb login  # paste the API key from https://wandb.ai/authorize
yolo settings wandb=True
```

| Requirement   | Version                                                                                                                                                               |
| ------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Python        | What your `wandb` version requires: 3.10 or later for wandb 0.27 and later, 3.9 or later for 0.25 and 0.26, 3.8 or later for 0.19 to 0.24; ran with 3.12.3 and 3.8.20 |
| `wandb`       | No version check; ran with 0.31.3, 0.24.2 and 0.19.0                                                                                                                  |
| `ultralytics` | Ran with 8.4.230                                                                                                                                                      |
| OS            | Ran on Linux x86-64                                                                                                                                                   |

!!! example "Train with W&B logging"

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n.pt")
        model.train(data="coco8.yaml", epochs=3, imgsz=640, project="yolo26-wandb", name="coco8")
        ```

    === "CLI"

        ```bash
        yolo train model=yolo26n.pt data=coco8.yaml epochs=3 imgsz=640 project=yolo26-wandb name=coco8
        ```

The training log shows where the run went; open the `View run` link to see its charts:

```text
wandb: Syncing run coco8
wandb: ⭐️ View project at https://forge.coreweave.com/wandb/<entity>/yolo26-wandb
wandb: 🚀 View run at https://forge.coreweave.com/wandb/<entity>/yolo26-wandb/runs/coco8_<date>_<time>
```

With wandb 0.31.3, these links point to `forge.coreweave.com`; with wandb 0.24.2 and 0.19.0, they point to `wandb.ai`. Both reach the same account.

<img width="1024" src="https://cdn.ul.run/i/e6b1a4c0682420f626a153dcedcd3af9.avif" alt="Weights & Biases run page of a YOLO26n model trained on the construction PPE dataset, with metrics/recall(B), metrics/precision(B) and metrics/mAP50-95(B) charted against epoch">

## What Gets Logged

When Ultralytics starts the run, the [Ultralytics W&B callback](../reference/utils/callbacks/wb.md) logs to one W&B run per training, with `epoch` as the x-axis of the `train/`, `val/`, `lr/` and `metrics/` charts:

| Item               | Logged as                                                                                                                                                                                                            | When                                                                                                                |
| ------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| Training arguments | Run config, one key per [configuration argument](../usage/cfg.md) of the trainer, predict and export ones included, plus `save_dir`                                                                                  | Once, before the first epoch                                                                                        |
| Model information  | `model/parameters`, `model/GFLOPs`, `model/speed_PyTorch(ms)`                                                                                                                                                        | Once, after the first epoch                                                                                         |
| Learning rates     | `lr/pg0`, `lr/pg1`, ..., one per optimizer parameter group: 3 with AdamW or SGD, 8 with MuSGD, which `optimizer=auto` picks when `ceil(images / max(batch, 64)) × epochs` exceeds 10,000, such as COCO at 300 epochs | After each epoch                                                                                                    |
| Training losses    | `train/<loss>`                                                                                                                                                                                                       | After each epoch                                                                                                    |
| Validation losses  | `val/<loss>`                                                                                                                                                                                                         | After each epoch; with `val=False`, only the last epoch is validated and the other epochs log `0`                   |
| Validation metrics | `metrics/<metric>`                                                                                                                                                                                                   | As validation losses, plus once more, one epoch after the last trained epoch, for the final validation of `best.pt` |
| Plots              | Images named after the plot files, such as `labels`, `train_batch0`, `results` and `confusion_matrix`                                                                                                                | After the epoch in which each plot file is written; none with `plots=False`                                         |
| Curve charts       | `curves/<curve>` charts, such as `curves/Precision-Recall(B)`, for the tasks in the table below                                                                                                                      | Once, when training finishes; none with `plots=False`                                                               |
| Weights            | Model artifact `run_<run ID>_model` with alias `best`, holding `best.pt`                                                                                                                                             | Once, when training finishes; none with `save=False`                                                                |

The keys keep the column names of `results.csv`, parentheses included, such as `metrics/mAP50-95(B)`. They depend on the task and the model. For YOLO26 models:

| Task     | Validation metrics                                                                                                                                                             | Losses (`train/<loss>` and `val/<loss>`)                                | Curve charts                                                                                                                                                                                                                                       |
| -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Detect   | `metrics/precision(B)`, `metrics/recall(B)`, `metrics/mAP50(B)`, `metrics/mAP50-95(B)`                                                                                         | `box_loss`, `cls_loss`, `l1_loss`                                       | `curves/F1-Confidence(B)`, `curves/Precision-Confidence(B)`, `curves/Precision-Recall(B)`, `curves/Recall-Confidence(B)`                                                                                                                           |
| Segment  | `metrics/precision(B)`, `metrics/recall(B)`, `metrics/mAP50(B)`, `metrics/mAP50-95(B)`, `metrics/precision(M)`, `metrics/recall(M)`, `metrics/mAP50(M)`, `metrics/mAP50-95(M)` | `box_loss`, `cls_loss`, `l1_loss`, `seg_loss`, `sem_loss`               | `curves/F1-Confidence(B)`, `curves/Precision-Confidence(B)`, `curves/Precision-Recall(B)`, `curves/Recall-Confidence(B)`, `curves/F1-Confidence(M)`, `curves/Precision-Confidence(M)`, `curves/Precision-Recall(M)`, `curves/Recall-Confidence(M)` |
| Semantic | `metrics/mIoU`, `metrics/pixel_acc`                                                                                                                                            | `aux_loss`, `ce_loss`, `dice_loss`                                      | None                                                                                                                                                                                                                                               |
| Depth    | `metrics/abs_rel`, `metrics/delta1`, `metrics/delta2`, `metrics/delta3`, `metrics/rmse`, `metrics/silog`                                                                       | `dgrad_loss`, `dlog_loss`                                               | None                                                                                                                                                                                                                                               |
| Classify | `metrics/accuracy_top1`, `metrics/accuracy_top5`                                                                                                                               | `loss`                                                                  | None                                                                                                                                                                                                                                               |
| Pose     | `metrics/precision(B)`, `metrics/recall(B)`, `metrics/mAP50(B)`, `metrics/mAP50-95(B)`, `metrics/precision(P)`, `metrics/recall(P)`, `metrics/mAP50(P)`, `metrics/mAP50-95(P)` | `box_loss`, `cls_loss`, `kobj_loss`, `l1_loss`, `pose_loss`, `rle_loss` | `curves/F1-Confidence(B)`, `curves/Precision-Confidence(B)`, `curves/Precision-Recall(B)`, `curves/Recall-Confidence(B)`, `curves/F1-Confidence(P)`, `curves/Precision-Confidence(P)`, `curves/Precision-Recall(P)`, `curves/Recall-Confidence(P)` |
| OBB      | `metrics/precision(B)`, `metrics/recall(B)`, `metrics/mAP50(B)`, `metrics/mAP50-95(B)`                                                                                         | `angle_loss`, `box_loss`, `cls_loss`, `l1_loss`                         | `curves/F1-Confidence(B)`, `curves/Precision-Confidence(B)`, `curves/Precision-Recall(B)`, `curves/Recall-Confidence(B)`                                                                                                                           |

YOLO11 and YOLOv8 models log `dfl_loss` in place of `l1_loss`, and their pose models log no `rle_loss`.

To log your own values into the same run, add them to `trainer.metrics` in an `on_fit_epoch_end` [callback](../usage/callbacks.md) added with `model.add_callback()`, which runs before the W&B one (in a run Ultralytics starts, keys starting with `train/`, `val/`, `lr/` or `metrics/` are charted against `epoch`, others against W&B's step), or call `wandb.log()` inside a run you started yourself (see [Use a Run You Started](#use-a-run-you-started)).

## Configuration

### Enable and Disable

Turn Ultralytics W&B logging on or off with the `wandb` setting, which is `False` by default:

!!! example "Change the W&B setting"

    === "CLI"

        ```bash
        yolo settings wandb=False  # stop logging to W&B
        yolo settings wandb=True   # log again
        ```

    === "Python"

        ```python
        from ultralytics import settings

        settings.update({"wandb": True})  # log the next training to W&B
        ```

The setting is read each time a trainer is created, so a `settings.update()` applies to the next `train()` call in the same Python process.

### Project and Run Names

When Ultralytics starts the run, it names it from the training arguments:

| W&B field | Taken from                                                                                                                                                                  |
| --------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Project   | The `project` argument, else `Ultralytics`; `/`, `\`, `#`, `?`, `%` and `:` become `-` and only the last 128 characters are kept                                            |
| Run name  | The run folder name: `name`, else `train`, `train-2`, ...                                                                                                                   |
| Run ID    | The run name with characters other than letters, digits, `_`, `.` and `-` replaced by `_`, cut to 64 characters, plus the local start time, such as `coco8_20261207_070741` |

The run name follows the run folder, so a second training with `name=exp` is named `exp-2` in W&B, as its folder is, unless `exist_ok=True` reuses the folder. An absolute `project` such as `/data/experiments` becomes the W&B project `-data-experiments`.

### Environment Variables

These variables are read by W&B, not by Ultralytics:

| Variable                      | Effect on Ultralytics training                                                                                                                                            |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `WANDB_API_KEY`               | API key, in place of `wandb login`, for example in CI or on a remote machine                                                                                              |
| `WANDB_MODE`                  | `offline` writes the run to local files, see [Offline Mode and Sync](#offline-mode-and-sync); `disabled` turns W&B off for the process, and training runs without logging |
| `WANDB_TAGS`, `WANDB_NOTES`   | Comma-separated tags and a note added to the run                                                                                                                          |
| `WANDB_PROJECT`, `WANDB_NAME` | No effect when Ultralytics starts the run: it always passes `project` and `name` to W&B, so set those arguments instead, or [start your own run](#use-a-run-you-started)  |
| `WANDB_BASE_URL`              | Address of the W&B server, for a self-hosted W&B Server; only W&B's hosted service and an unreachable address were run for this page                                      |

### Use a Run You Started

When a W&B run is already active, Ultralytics logs into it instead of starting a new one, and leaves it open after training:

```python
import wandb

from ultralytics import YOLO

wandb.init(project="my-project", name="yolo26n-coco8", config={"dataset_version": "v2"})
YOLO("yolo26n.pt").train(data="coco8.yaml", epochs=3, imgsz=640)
wandb.log({"my_metric": 1.0})  # same run as the training metrics
wandb.finish()
```

- **Config**: the training arguments are added to the run config without replacing keys already set, so `lr0` in `wandb.init(config=...)` stays in the config, but training uses the `train()` arguments; with a [W&B sweep](https://docs.coreweave.com/products/wandb/sweeps), pass its values to `train()` yourself.
- **Charts**: Ultralytics sets `epoch` as the x-axis only in runs it starts, so the charts of your run use W&B's step.
- **Several trainings in one run**: a second `train()` logs into the same run, so its `epoch` values start again from 1, and its `best.pt` becomes the next version of the same model artifact, which takes the `best` alias.
- **Multi-GPU**: with `device=0,1`, training runs in a separate process that does not see your run, so the metrics go to a new run in the `project` or `Ultralytics` project and your run stays empty.

## Offline Mode and Sync

With `WANDB_MODE=offline`, Ultralytics YOLO training writes the W&B run to an `offline-run-*` folder in the `wandb/` folder of the run directory and sends nothing; `wandb sync` uploads it later as a normal run, with the same charts and model artifact. W&B prints the exact `wandb sync` command at the end of training; the block below assumes the default `runs/` folder in the current directory:

```bash
export WANDB_MODE=offline
yolo train model=yolo26n.pt data=coco8.yaml epochs=3 imgsz=640 project=yolo26-wandb name=offline
unset WANDB_MODE
wandb sync runs/detect/yolo26-wandb/offline/wandb/offline-run-*
```

Online runs keep their local copy in the same `wandb/` folder, as `run-*` folders.

## Resume and Multi-GPU

- **Resume**: `yolo train resume model=path/to/last.pt` continues the same W&B run, with the same run ID. Ultralytics reads the run ID from the most recent run file in the `wandb/` folder of the original run directory, so keep that folder. A run interrupted seconds after it started and resumed right away was sometimes started again by W&B under the same ID, without the earlier epochs; `results.csv` keeps every epoch.
- **Ctrl+C**: the run that Ultralytics started ends `failed`, without the model artifact.
- **Killed process**: when the process is stopped by SIGKILL, as the out-of-memory killer does, its run stays `running` until W&B notices: with wandb 0.31.3, W&B marked a killed run `crashed` within 6 minutes, without the model artifact.
- **Failed training**: when training raises an error, the run that Ultralytics started ends `failed`, without the model artifact, and the next `train()` in the same process logs to a new run.
- **Multi-GPU**: with `device=0,1`, only the process on the first GPU logs, so one training is one W&B run.

## Limitations and Troubleshooting

- **``wandb.errors.errors.UsageError: No API key configured. Use `wandb login` to log in.``**: on a machine without a terminal, such as a CI job or a background process, training stops before the first epoch when no API key is stored (wandb 0.19.0 words it `api_key not configured (no-tty)`). Run `wandb login` once, set `WANDB_API_KEY`, or set `WANDB_MODE=offline` and sync later.
- **`wandb.errors.errors.CommError: Timed out while retrying`**: when W&B cannot reach its server, for example a wrong `WANDB_BASE_URL`, wandb 0.31.3 retries for its 90-second `init_timeout`, and training stopped 102 s after setup began. Check the network and `WANDB_BASE_URL`, or set `WANDB_MODE=offline` to train now and run `wandb sync` later.
- **Nothing is logged**: check that `yolo settings` shows `wandb: True` (see [Enable and Disable](#enable-and-disable)). When `wandb` is not installed, training runs without a message about W&B; install it with `pip install wandb`.
- **Runs from several trackers**: the ClearML, Comet, DVC and MLflow [settings](../usage/settings.md) are `True` by default, so each of them that is installed also tries to log the training. Turn off the ones you do not use, for example `yolo settings mlflow=False`.

For other errors, see the [Common Issues guide](../guides/yolo-common-issues.md).

## About Weights & Biases

[Weights & Biases](https://docs.coreweave.com/products/wandb) is a service for tracking experiments, logging metrics and managing models, run by [CoreWeave](https://www.coreweave.com/). Examples of Ultralytics runs in W&B: [training metrics](https://imgur.com/D6NVnmN) and [validation results](https://imgur.com/a/kU5h7W4). For more, watch [Soumik Rakshit's YOLO VISION 2023 presentation](https://www.ultralytics.com/blog/supercharging-ultralytics-with-weights-biases) on this integration and the video below.

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/EeDd5P4eS6A"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> How to use Ultralytics YOLO26 with Weights and Biases
</p>

## FAQ

### How do I log Ultralytics YOLO training to Weights & Biases?

Ultralytics YOLO logs to W&B once `wandb` is installed, `wandb login` has stored your API key and `yolo settings wandb=True` is set; then train as usual and open the `View run` link from the training log, as in the [Quickstart](#quickstart).

### Why does my Ultralytics YOLO training not appear in Weights & Biases?

Ultralytics YOLO logs to W&B only when the `wandb` setting is `True`, and it is `False` by default; run `yolo settings wandb=True`, and see [Limitations and Troubleshooting](#limitations-and-troubleshooting) for the other causes.

### Can I log Ultralytics YOLO training to Weights & Biases without internet access?

Ultralytics YOLO training logs to local files when `WANDB_MODE=offline` is set, and `wandb sync` uploads them later as a normal run; see [Offline Mode and Sync](#offline-mode-and-sync).

### How do I log Ultralytics YOLO training into a W&B run I started?

Ultralytics YOLO logs into the active W&B run when you call `wandb.init()` before `train()`, and leaves it open for your own `wandb.log()` calls; see [Use a Run You Started](#use-a-run-you-started).
