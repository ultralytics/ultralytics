---
title: YOLO26 Hyperparameter Tuning - Ray Tune
comments: true
description: Tune Ultralytics YOLO26 hyperparameters with Ray Tune using model.tune(use_ray=True), covering the default search space, Optuna and other searchers, ASHA, gpu_per_trial, where trial weights go, resume, and ResultGrid.
keywords: YOLO26, Ray Tune, Ultralytics, hyperparameter tuning, model.tune, use_ray, ASHA, Optuna, gpu_per_trial, search space, ResultGrid, resume tuning, Weights & Biases
---

# Efficient Hyperparameter Tuning with Ray Tune and YOLO26

[Ray Tune](https://docs.ray.io/en/latest/tune/index.html) is the [hyperparameter tuning](https://www.ultralytics.com/glossary/hyperparameter-tuning) library of the Ray framework: it samples configurations with a search algorithm, runs them as parallel trials, and stops weak trials early with a scheduler. [Ultralytics YOLO26](../models/yolo26.md) runs a Ray Tune search when you call `model.tune(use_ray=True)`: each trial is one training run with sampled hyperparameters, and the ASHA scheduler stops trials whose validation metric falls behind at set epochs. Without `use_ray`, `model.tune()` runs the built-in tuner described in the [Hyperparameter Tuning guide](../guides/hyperparameter-tuning.md).

<p align="center">
  <img width="640" src="https://cdn.ul.run/i/dc2aec6593226b59809a3de0d0fb8a20.avif" alt="Ray Tune hyperparameter optimization workflow">
</p>

## At a Glance

| Property  | Details                                                                                                                                                                                                                           |
| --------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Call      | `model.tune(use_ray=True)` in Python; the `yolo` CLI has no tune mode                                                                                                                                                             |
| Package   | `ray[tune]` 2.41.0 or later, plus `optuna` for the default searcher                                                                                                                                                               |
| Search    | Optuna TPE over 26 training arguments by default; 9 searcher names, 6 of which ran with the default space, or your own searcher object                                                                                            |
| Scheduler | ASHA on the epoch (HyperBand with `search_alg="bohb"`), `grace_period` 10 by default, reduction factor 3, limit `epochs`                                                                                                          |
| GPUs      | `gpu_per_trial=1` reserves one GPU per trial; without it, the device depends on the Ray version, see [Parallel Trials](#parallel-trials-cpus-and-gpus)                                                                            |
| Tasks     | Detect, segment, semantic, depth, classify, pose and OBB, each run                                                                                                                                                                |
| Returns   | A Ray `ResultGrid`; Ray Tune's files go to `<runs_dir>/detect/tune`, and trial weights into Ray's temporary directory unless `project` or `runs_dir` is absolute, see [Where Trial Files Are Saved](#where-trial-files-are-saved) |

## Quickstart

Install Ultralytics, Ray Tune and Optuna, the default search algorithm, in a virtual environment:

```bash
pip install -U ultralytics "ray[tune]" optuna
```

| Requirement   | Version                                                                                                                                      |
| ------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| Python        | 3.9 or later with a Ray 2.41.0 or later wheel; ran with 3.10 to 3.14, and with 3.9 after installing `pydantic`. Python 3.8 has no Ray 2.41.0 |
| `ray[tune]`   | 2.41.0 or later, checked by Ultralytics; ran with 2.41.0, 2.51.2, 2.60.1 and 2.61.0                                                          |
| `optuna`      | No version check, needed for the default `search_alg`; ran with 5.1.0                                                                        |
| `ultralytics` | Ran with 8.4.230                                                                                                                             |
| OS            | Ran on Linux x86-64 and, with Python 3.12, on macOS on Apple silicon                                                                         |

When `ray[tune]` or `optuna` is missing, the first `model.tune(use_ray=True)` call installs it and continues in the same process, although it logs `Restart runtime or rerun command for updates to take effect`; with `YOLO_AUTOINSTALL=false`, a missing Ray Tune or searcher package stops the call instead, see [Limitations](#limitations-and-troubleshooting).

The Ultralytics YOLO26 example below runs a short search with the default search space from the pretrained [YOLO26n](https://platform.ultralytics.com/ultralytics/yolo26/yolo26n) weights:

```python
from ultralytics import YOLO

# Load a YOLO26n model
model = YOLO("yolo26n.pt")

# Run 4 Ray Tune trials of up to 3 epochs each on COCO8
result_grid = model.tune(data="coco8.yaml", epochs=3, iterations=4, use_ray=True)
```

Ultralytics logs `WARNING ⚠️ Search space not provided, using default search space.`, and Ray prints `View detailed results here: <runs_dir>/detect/tune` when the search starts. Leave out `epochs` and `iterations` only for a real search, see their defaults under [Arguments](#arguments). On a machine without COCO8 on disk, download the dataset before the first search, see [Limitations](#limitations-and-troubleshooting).

`model.tune(use_ray=True)` returns a Ray [`ResultGrid`](https://docs.ray.io/en/latest/tune/api/doc/ray.tune.ResultGrid.html). This Ultralytics YOLO26 snippet reads the best trial's configuration and detection metric; other tasks use their metric from the [table below](#reported-metrics-and-early-stopping):

```python
best = result_grid.get_best_result(metric="metrics/mAP50-95(B)", mode="max")
print(best.config["lr0"], best.metrics["metrics/mAP50-95(B)"])
```

The trial's `config` holds the sampled hyperparameters and `data`, but not the `optimizer="AdamW"` that `model.tune()` gave every trial ([How a Trial Runs](#how-a-trial-runs)). Pass it again, with the training arguments you passed to `model.tune()` such as `imgsz`, to train a final model with the tuned values: `model.train(**best.config, optimizer="AdamW", epochs=100)`. Without it, the default `optimizer="auto"` ignores the tuned `lr0` and `momentum`; with `optimizer` in your search space, `best.config` holds it already, so leave `optimizer="AdamW"` out.

## How a Trial Runs

Each trial calls `model.train()` with the sampled hyperparameters plus every other argument you passed to `model.tune()`, under a run name described in [Where Trial Files Are Saved](#where-trial-files-are-saved). An argument you pass to `model.tune()` replaces the sampled value of the same name in every trial, while `result.config` still shows the sampled value. `model.tune()` sets `optimizer="AdamW"` unless you pass `optimizer` or your search space contains it; with `optimizer` in the space, the trials used the optimizer it sampled.

### Reported Metrics and Early Stopping

After every epoch, the Ultralytics `raytune` callback reports the validation metrics and losses and the epoch number to Ray Tune. ASHA compares trials on the task's metric, maximized, at `grace_period` epochs and every further factor of 3 below `epochs` (10, 30 and 90 with the defaults), and stops a trial that ranks in the lower two thirds of the trials that reached that epoch; with the default `grace_period`, a search of 10 epochs or fewer stops no trial early. In an 8-trial search of 40 epochs on COCO8, six trials stopped at epoch 10, one at epoch 30, and one ran all 40.

| Task     | Metric ASHA maximizes   | Other reported keys                                                                                                                                                                                                                                      |
| -------- | ----------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Detect   | `metrics/mAP50-95(B)`   | `metrics/mAP50(B)`, `metrics/precision(B)`, `metrics/recall(B)`, `val/box_loss`, `val/cls_loss`, `val/l1_loss`                                                                                                                                           |
| Segment  | `metrics/mAP50-95(M)`   | `metrics/mAP50(B)`, `metrics/mAP50(M)`, `metrics/mAP50-95(B)`, `metrics/precision(B)`, `metrics/precision(M)`, `metrics/recall(B)`, `metrics/recall(M)`, `val/box_loss`, `val/cls_loss`, `val/l1_loss`, `val/seg_loss`, `val/sem_loss`                   |
| Semantic | `metrics/mIoU`          | `metrics/pixel_acc`, `val/aux_loss`, `val/ce_loss`, `val/dice_loss`                                                                                                                                                                                      |
| Depth    | `metrics/delta1`        | `metrics/abs_rel`, `metrics/delta2`, `metrics/delta3`, `metrics/rmse`, `metrics/silog`, `val/dgrad_loss`, `val/dlog_loss`                                                                                                                                |
| Classify | `metrics/accuracy_top1` | `metrics/accuracy_top5`, `val/loss`                                                                                                                                                                                                                      |
| Pose     | `metrics/mAP50-95(P)`   | `metrics/mAP50(B)`, `metrics/mAP50(P)`, `metrics/mAP50-95(B)`, `metrics/precision(B)`, `metrics/precision(P)`, `metrics/recall(B)`, `metrics/recall(P)`, `val/box_loss`, `val/cls_loss`, `val/kobj_loss`, `val/l1_loss`, `val/pose_loss`, `val/rle_loss` |
| OBB      | `metrics/mAP50-95(B)`   | `metrics/mAP50(B)`, `metrics/precision(B)`, `metrics/recall(B)`, `val/angle_loss`, `val/box_loss`, `val/cls_loss`, `val/l1_loss`                                                                                                                         |

The keys are those of YOLO26 models; YOLO11 detection models report `val/dfl_loss` instead of `val/l1_loss`.

In a new search on one dataset, Ray Tune stops every trial when it reports its last epoch, as the scheduler's limit equals `epochs`. A trial therefore ends without the final validation of `best.pt`, without the end-of-training plots, and without the experiment trackers' end-of-training step; its result is the metrics of its last epoch, and `weights/last.pt` and `weights/best.pt` are saved with the optimizer state still in them (`best.pt` 26.5 MB for YOLO26n detection with AdamW, against 5.5 MB from a trial that ran to the end). `yolo settings raytune=False` turns the per-epoch reports off: trials then run to the end and report their final metrics once, without `epoch` and the `val/*` losses, and ASHA can no longer stop a trial early.

### Parallel Trials, CPUs and GPUs

Each Ultralytics YOLO trial reserves `min(8, CPU count - 1)` CPUs and `gpu_per_trial` GPUs, and Ray Tune starts as many trials at once as those reservations fit. On a 384-CPU Linux server without `gpu_per_trial`, all 6 trials of a search ran at the same time; on a 10-CPU Apple M4, trials ran one after another on the CPU.

This Ultralytics YOLO26 example reserves one GPU per trial:

```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")

# Reserve one GPU per trial; on a GPU host, Ray runs up to one trial per GPU at a time
result_grid = model.tune(data="coco8.yaml", epochs=30, iterations=8, gpu_per_trial=1, use_ray=True)
```

With two GPUs, `gpu_per_trial=1` ran two trials at a time, each with one reserved GPU. Without `gpu_per_trial`, Ray reserves no GPU, and what the trial trains on depends on the Ray version: with Ray 2.60.1 and 2.61.0, every trial trained on the first visible GPU (`CUDA:0`), so the trials of a search without `gpu_per_trial` shared one GPU; with Ray 2.41.0 and 2.51.2, the trials trained on the CPU. Without `device`, a trial uses at most one GPU: `gpu_per_trial=2` reserved two GPUs, and the trial trained on `CUDA:0` alone; several GPUs in `device` make the trial fail, see [Limitations](#limitations-and-troubleshooting).

### Where Trial Files Are Saved

Ray Tune writes the experiment, with each trial's `progress.csv`, `result.json` and `params.json`, to `<runs_dir>/detect/tune` for every task, because Ultralytics builds this path without the model's task. Later searches in the same `runs_dir` write to `tune-2`, `tune-3` and so on; `name` replaces `tune`, a relative `project` adds a directory before it, and an absolute `project` replaces `<runs_dir>/detect`. Each trial's training run is named `<name>_<trial id>`, `tune_<trial id>` by default (`tune_00000`, `tune_00001` with `search_alg="random"`), and is saved relative to the trial's working directory:

- When `runs_dir` is an absolute path, as when the Ultralytics package sits inside a git repository or after `yolo settings runs_dir=<absolute path>`, the training runs are in `<runs_dir>/<task>/<run name>`, or `<runs_dir>/<task>/<project>/<run name>` with a relative `project`.
- When you pass an absolute `project`, the training runs are in `<project>/<run name>`, next to the experiment, whatever `runs_dir` is.
- When `runs_dir` is the relative `runs`, the default when the Ultralytics package is not inside a git repository, as in a virtual environment outside one, Ray Tune changes into a working directory inside its temporary session directory (`/tmp/ray` on Linux and macOS, or `ray` under `RAY_TMPDIR` or, on Linux, `TMPDIR` when set), and the training runs are in `<session dir>/artifacts/<time>/<experiment name>/working_dirs/_tune_<trial id>/runs/<task>/<run name>`, with `<project>/` before the run name when you pass a relative `project`.

To keep each Ultralytics YOLO trial's weights next to the experiment, pass an absolute `project` to `model.tune()`, or set an absolute `runs_dir` before tuning; the setting applies to every later Ultralytics run:

```bash
yolo settings runs_dir="$PWD/runs"
```

## Arguments

`model.tune(use_ray=True)` accepts these arguments and passes every other keyword, such as `imgsz` or [batch size](https://www.ultralytics.com/glossary/batch-size) `batch`, to `model.train()`:

| Argument        | Default                                             | Description                                                                                                                                                                                                                                                                                                                                                     |
| --------------- | --------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `data`          | the task's sample dataset, for example `coco8.yaml` | Dataset YAML with the training and [validation data](https://www.ultralytics.com/glossary/validation-data) paths, or for classification a dataset directory or name such as `imagenet10`. A list trains each trial on every dataset in turn and reports the mean of the task metric under its name, once at the end of the trial, so ASHA stops no trial early. |
| `space`         | the [default search space](#default-search-space)   | Dictionary of training arguments and Ray Tune search spaces.                                                                                                                                                                                                                                                                                                    |
| `iterations`    | `300`                                               | Number of trials, passed to Ray Tune as `num_samples`.                                                                                                                                                                                                                                                                                                          |
| `epochs`        | `100`                                               | [Epochs](https://www.ultralytics.com/glossary/epoch) per trial and the scheduler's limit, passed to `train()`.                                                                                                                                                                                                                                                  |
| `grace_period`  | `10`                                                | Epochs before ASHA can stop a trial, capped at `epochs`.                                                                                                                                                                                                                                                                                                        |
| `gpu_per_trial` | `None`                                              | GPUs Ray reserves for each trial; `None` reserves none. See [Parallel Trials, CPUs and GPUs](#parallel-trials-cpus-and-gpus).                                                                                                                                                                                                                                   |
| `search_alg`    | `"optuna"`                                          | Searcher name or Ray Tune searcher object, see [Search Algorithms](#search-algorithms).                                                                                                                                                                                                                                                                         |
| `resume`        | `False`                                             | Continue the experiment directory given by `name`, see [Resume](#resume-and-analyze-results).                                                                                                                                                                                                                                                                   |
| `name`          | `"tune"`                                            | Experiment directory name and the prefix of the trials' training run names.                                                                                                                                                                                                                                                                                     |

### Default Search Space

Without `space`, Ultralytics searches these 26 training arguments. Every range is a `tune.uniform()`, except `close_mosaic`, which is a `tune.randint()` with an exclusive upper bound.

| Parameter         | Range                      | Description                                                                                                                                      |
| ----------------- | -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| `lr0`             | `tune.uniform(1e-5, 1e-2)` | Initial learning rate                                                                                                                            |
| `lrf`             | `tune.uniform(0.01, 1.0)`  | Final learning rate factor                                                                                                                       |
| `momentum`        | `tune.uniform(0.7, 0.98)`  | Momentum                                                                                                                                         |
| `weight_decay`    | `tune.uniform(0.0, 0.001)` | Weight decay                                                                                                                                     |
| `warmup_epochs`   | `tune.uniform(0.0, 5.0)`   | Warmup epochs                                                                                                                                    |
| `warmup_momentum` | `tune.uniform(0.0, 0.95)`  | Initial momentum value that gradually increases during the warmup period.                                                                        |
| `box`             | `tune.uniform(1.0, 20.0)`  | Box loss weight                                                                                                                                  |
| `cls`             | `tune.uniform(0.1, 4.0)`   | Class loss weight                                                                                                                                |
| `cls_pw`          | `tune.uniform(0.0, 1.0)`   | Class weighting power                                                                                                                            |
| `dfl`             | `tune.uniform(0.4, 12.0)`  | Box-distance loss weight                                                                                                                         |
| `hsv_h`           | `tune.uniform(0.0, 0.1)`   | Hue augmentation range                                                                                                                           |
| `hsv_s`           | `tune.uniform(0.0, 0.9)`   | Saturation augmentation range that varies color intensity to improve robustness.                                                                 |
| `hsv_v`           | `tune.uniform(0.0, 0.9)`   | Value (brightness) augmentation range that helps the model perform under various lighting conditions.                                            |
| `degrees`         | `tune.uniform(0.0, 45.0)`  | Rotation augmentation range in degrees, improving recognition of rotated objects.                                                                |
| `translate`       | `tune.uniform(0.0, 0.9)`   | Translation augmentation range                                                                                                                   |
| `scale`           | `tune.uniform(0.0, 0.95)`  | Scaling augmentation range that simulates objects at different distances.                                                                        |
| `shear`           | `tune.uniform(0.0, 10.0)`  | Shear augmentation range in degrees, simulating perspective shifts.                                                                              |
| `perspective`     | `tune.uniform(0.0, 0.001)` | Perspective augmentation range that simulates 3D viewpoint changes.                                                                              |
| `flipud`          | `tune.uniform(0.0, 1.0)`   | Vertical flip augmentation probability, increasing dataset diversity.                                                                            |
| `fliplr`          | `tune.uniform(0.0, 1.0)`   | Horizontal flip augmentation probability, useful for symmetrical objects.                                                                        |
| `bgr`             | `tune.uniform(0.0, 1.0)`   | BGR channel swap augmentation probability, helping with color invariance.                                                                        |
| `mosaic`          | `tune.uniform(0.0, 1.0)`   | Mosaic augmentation probability that combines four images into one training sample.                                                              |
| `mixup`           | `tune.uniform(0.0, 1.0)`   | Mixup augmentation probability that blends two images and their labels together.                                                                 |
| `cutmix`          | `tune.uniform(0.0, 1.0)`   | Cutmix augmentation probability that combines image regions while maintaining local features.                                                    |
| `copy_paste`      | `tune.uniform(0.0, 1.0)`   | In `flip` mode the fraction of eligible objects copied into an image, in `mixup` mode also the probability of running it (needs polygon labels). |
| `close_mosaic`    | `tune.randint(0, 11)`      | Disables mosaic in the last N epochs to stabilize training before completion.                                                                    |

### Custom Search Space Example

Pass `space` as a dictionary of training arguments and [Ray Tune search spaces](https://docs.ray.io/en/latest/tune/api/search_space.html). The arguments you leave out of `space` keep their training defaults, except `optimizer` and the arguments you pass to `model.tune()`; for example the initial [learning rate](https://www.ultralytics.com/glossary/learning-rate) `lr0` below is searched while `weight_decay` stays at its default. This Ultralytics YOLO26 example searches two hyperparameters:

```python
from ray import tune

from ultralytics import YOLO

model = YOLO("yolo26n.pt")

# Search only the initial learning rate and momentum
result_grid = model.tune(
    data="coco8.yaml",
    space={"lr0": tune.uniform(1e-5, 1e-2), "momentum": tune.uniform(0.7, 0.98)},
    epochs=30,
    iterations=8,
    use_ray=True,
)
```

## Search Algorithms

`search_alg` selects the Ray Tune searcher by name. Ultralytics sets the searcher's metric to the task metric with `mode="max"` and installs its package on first use. The table lists what each name did with the default search space, on Linux x86-64 with Python 3.12 and Ray 2.61.0:

| `search_alg`       | Package Ultralytics installs   | Result                                                                                                                                                                                                                                                                                                                                                                           |
| ------------------ | ------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `optuna` (default) | `optuna`                       | Ran, Optuna TPE with `multivariate=True` and `constant_liar=True`                                                                                                                                                                                                                                                                                                                |
| `random`           | None                           | Ran, Ray Tune's random sampling                                                                                                                                                                                                                                                                                                                                                  |
| `hyperopt`         | `hyperopt`                     | Ran (hyperopt 0.3.0)                                                                                                                                                                                                                                                                                                                                                             |
| `bohb`             | `hpbandster`, `ConfigSpace`    | Ran; uses the `HyperBandForBOHB` scheduler instead of ASHA, so `grace_period` is unused. In a search of 8 trials and 30 epochs, the trials stopped at epoch 3, 9 or 27 and none ran all 30. HyperBand pauses trials, and a paused trial starts again from its first epoch because trials save no checkpoint: the 8 trials started 20 times (hpbandster 0.7.4, ConfigSpace 1.2.2) |
| `nevergrad`        | `nevergrad`                    | Ran, with the `OnePlusOne` optimizer (nevergrad 1.0.12)                                                                                                                                                                                                                                                                                                                          |
| `zoopt`            | `zoopt`                        | Ran with `iterations=3` or more, see [Limitations](#limitations-and-troubleshooting); in a 10-trial search, the first 4 trials ran together and the rest one at a time (zoopt 0.4.2)                                                                                                                                                                                             |
| `bayesopt`         | `bayesian-optimization==1.4.3` | [Bayesian optimization](https://www.ultralytics.com/glossary/bayesian-optimization); failed with the default space, ran with `tune.uniform()` ranges only, see [Limitations](#limitations-and-troubleshooting)                                                                                                                                                                   |
| `hebo`             | `HEBO>=0.2.0`                  | Failed, see [Limitations](#limitations-and-troubleshooting)                                                                                                                                                                                                                                                                                                                      |
| `ax`               | `ax-platform`                  | Failed, see [Limitations](#limitations-and-troubleshooting)                                                                                                                                                                                                                                                                                                                      |

This Ultralytics YOLO26 example selects HyperOpt by name:

```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")

# Select a Ray Tune searcher by name; Ultralytics installs hyperopt if it is missing
result_grid = model.tune(data="coco8.yaml", epochs=30, iterations=8, search_alg="hyperopt", use_ray=True)
```

To set a searcher's own options, such as the Optuna sampler, pass Ultralytics YOLO26 a searcher object instead of a name, with its `metric` set to the task metric from the [table above](#reported-metrics-and-early-stopping) and `mode="max"`:

```python
from ray.tune.search.optuna import OptunaSearch

from ultralytics import YOLO

model = YOLO("yolo26n.pt")

# Pass your own searcher object to set its options
searcher = OptunaSearch(metric="metrics/mAP50-95(B)", mode="max")
result_grid = model.tune(data="coco8.yaml", epochs=30, iterations=8, search_alg=searcher, use_ray=True)
```

## Resume and Analyze Results

### Resuming an Interrupted Hyperparameter Tuning Session with Ray Tune

One Ctrl+C ends a search: Ray Tune logs `Stop signal received (e.g. via SIGINT/Ctrl+C), ending Ray Tune run.`, saves the experiment state, and `model.tune()` returns the trials so far. `resume=True` continues the experiment in `<runs_dir>/detect/tune`, or in `<runs_dir>/detect/<name>` with `name`, so pass the `name` of the interrupted search, for example `tune-2`, and its `project` if it had one; it does not look for the most recent experiment. If that directory holds no experiment, `resume=True` starts a new search there. Ray Tune restores the search space, the scheduler and the number of trials, but not `epochs` or your other training arguments, so pass them again. This Ultralytics YOLO26 example resumes the first search:

```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")

# Resume runs/detect/tune; add name="tune-2" to resume runs/detect/tune-2
result_grid = model.tune(data="coco8.yaml", epochs=3, use_ray=True, resume=True)
```

Finished trials are kept. A trial that was running when you pressed Ctrl+C starts again from its first epoch, because the trials save no Ray Tune checkpoint. Without `epochs`, the restarted trials train for the default 100 epochs while the scheduler keeps the first search's limit: after a 300-epoch search, the restarted trials that ASHA did not stop ran all 100 epochs with final validation. On an experiment whose trials all finished without an error, `resume=True` trains nothing and returns its `ResultGrid`, which is how you load the results of an earlier search in a new Python session when you pass its `name`.

### Analyzing the ResultGrid

Check whether any Ultralytics YOLO trial failed:

```python
if result_grid.errors:
    print("One or more trials failed!")
else:
    print("No errors!")
```

Print each Ultralytics YOLO trial's hyperparameters and its last reported metrics:

```python
for i, result in enumerate(result_grid):
    print(f"Trial #{i}: Configuration: {result.config}, Last Reported Metrics: {result.metrics}")
```

Plot the detection metric each Ultralytics YOLO trial reported per epoch, with the `raytune` callback on; other tasks use their metric from the [table above](#reported-metrics-and-early-stopping):

```python
import matplotlib.pyplot as plt

for i, result in enumerate(result_grid):
    plt.plot(
        result.metrics_dataframe["epoch"],
        result.metrics_dataframe["metrics/mAP50-95(B)"],
        label=f"Trial {i}",
    )

plt.xlabel("Epoch")
plt.ylabel("mAP50-95")
plt.legend()
plt.show()
```

Ray Tune's [Analyze Results](https://docs.ray.io/en/latest/tune/examples/tune-analyze-results.html) page covers more of the `ResultGrid` API.

## Logging Trials to Weights & Biases

With the Ultralytics [Weights & Biases](weights-biases.md) integration on, each Ray Tune trial starts its own W&B run, named like the trial's training run, in the project you pass as `project`. Because Ray Tune stops each trial at its last epoch report (see [Reported Metrics and Early Stopping](#reported-metrics-and-early-stopping)), the runs of a 2-epoch search, read back from the [W&B](https://wandb.ai/site) server minutes after it ended, were still `running` with no logged metrics. With the `raytune` callback off, the W&B runs finished and held every epoch's metrics. Install W&B and set Ultralytics to log to it without the per-epoch reports:

```bash
pip install wandb
wandb login
yolo settings wandb=True raytune=False
```

This Ultralytics YOLO26 example then logs each trial to W&B:

```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")

# Each trial logs a W&B run named tune_<trial id> to the YOLO26-Tuning project
result_grid = model.tune(data="coco8.yaml", epochs=30, iterations=4, project="YOLO26-Tuning", use_ray=True)
```

Turn the reports back on with `yolo settings raytune=True` before the next search that should stop trials early.

## Limitations and Troubleshooting

- **`ModuleNotFoundError: Ray Tune required but not found. To install run: pip install "ray[tune]"`**: Ultralytics raises it when importing Ray Tune fails after any install attempt. It appeared with `YOLO_AUTOINSTALL=false`; on Python 3.8, where pip finds no `ray>=2.41.0`; and on Python 3.9 with Ray 2.51.2 when `pydantic` was missing, which Ray reports as `` `ray.train.v2` requires the pydantic package ``. Install `"ray[tune]"` and `"pydantic>=2.0,<2.12"`, or use Python 3.10 or later.
- **`ModuleNotFoundError: Ray Tune search_alg '<name>' requires additional dependencies. Original error: ...`**: importing the searcher's package failed, for example with `YOLO_AUTOINSTALL=false`. Install the package from the [Search Algorithms](#search-algorithms) table.
- **`RuntimeError: Dataset 'coco8.yaml' error ❌ [Errno 2] No such file or directory: '<datasets_dir>/coco8.zip'` in one trial**: on the first search with a dataset that is not on disk yet, trials that start together download it into the same directory, and one trial can fail. Run one short training or validation on the dataset before tuning, for example `yolo val model=yolo26n.pt data=coco8.yaml`.
- **`AttributeError: 'dict' object has no attribute 'results_dict'`**: a trial given several GPUs through `device`, for example `gpu_per_trial=2, device="0,1"`, trains with DDP and then fails. Give each trial one GPU.
- **``ValueError: BayesOpt does not support parameters of type `Integer` ``**: `search_alg="bayesopt"` takes only continuous ranges: the default space's `close_mosaic` is an integer. Pass a `space` of `tune.uniform()` ranges.
- **`[zoopt] parameter.py: budget too small` and `SystemExit: 1`**: ZOOpt exits the Python process when `iterations` is below 3. Use `iterations=3` or more.
- **`AssertionError: HEBO must be installed!`**: HEBO requires `numpy<1.25`, for which pip found no Python 3.12 wheel and failed to build one. On Python 3.11 the install succeeded but replaced NumPy 2, and the search failed with `AttributeError: module 'numpy' has no attribute '_no_nep50_warning'`. Choose another `search_alg`.
- **`AttributeError: 'Objective' object has no attribute 'objectives'`**: `search_alg="ax"` failed with ax-platform 1.3.1 and Ray 2.61.0. Choose another `search_alg`.
- **`ValueError: Unsupported Ray Tune search_alg 'foo'. Supported values: ax, bayesopt, bohb, hebo, hyperopt, nevergrad, optuna, random, zoopt.`**: `search_alg` accepts only these names, in any case, or a searcher object.
- **`Exception ignored in: <function WeakSet.__init__.<locals>._remove ...>` followed by `SystemExit: 1`**: Ray can print this when the scheduler stops a trial. The search continues.
- For other training errors, see the [Common Issues guide](../guides/yolo-common-issues.md).

## About Ray Tune

[Ray Tune](https://docs.ray.io/en/latest/tune/index.html) is part of [Ray](https://github.com/ray-project/ray), an open-source framework for distributed Python released under the Apache 2.0 license. It provides search algorithms for [machine learning](https://www.ultralytics.com/glossary/machine-learning-ml) training, trial [schedulers](https://docs.ray.io/en/latest/tune/api/schedulers.html) such as ASHA, and the `ResultGrid` API for the results.

## FAQ

### How do I tune Ultralytics YOLO26 hyperparameters with Ray Tune?

Ultralytics YOLO26 runs a Ray Tune search when you call `model.tune(data=..., epochs=..., iterations=..., use_ray=True)`. The [Quickstart](#quickstart) shows a complete run and how to read the best trial from the returned `ResultGrid`.

### Where are the weights of each Ultralytics YOLO Ray Tune trial saved?

Ultralytics YOLO saves each trial's training run, with `weights/best.pt`, under an absolute `project` or `runs_dir`, and inside Ray's temporary session directory otherwise; [Where Trial Files Are Saved](#where-trial-files-are-saved) gives both paths and the setting that changes it.

### How do I run Ultralytics YOLO Ray Tune trials on GPUs?

Pass `gpu_per_trial=1` to give each Ultralytics YOLO Ray Tune trial its own GPU; [Parallel Trials, CPUs and GPUs](#parallel-trials-cpus-and-gpus) covers what happens without it on each Ray version.

### How does Ray Tune differ from the built-in Ultralytics YOLO tuner?

The built-in Ultralytics YOLO tuner (`use_ray=False`) mutates hyperparameters from its best results so far and trains each candidate to the last epoch, while `use_ray=True` runs parallel Ray Tune trials chosen by a searcher such as Optuna and stops weak ones early with ASHA. The [Hyperparameter Tuning guide](../guides/hyperparameter-tuning.md) describes the built-in tuner.
