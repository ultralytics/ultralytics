---
plans: [free, pro, enterprise]
title: Train YOLO Models on Cloud GPUs
comments: true
description: Train custom YOLO models on cloud GPUs with Ultralytics Platform. Pick a GPU, see the cost upfront, watch live metrics, or stream local runs.
keywords: Ultralytics Platform, YOLO cloud training, train YOLO in the cloud, cloud GPU training, remote training, custom YOLO model, model training
---

# Cloud Training

[Ultralytics Platform](https://platform.ultralytics.com) Cloud Training runs YOLO training jobs on cloud GPUs from a single dialog, with no local environment to set up. Runs stream metrics in real time and save checkpoints automatically.

```mermaid
flowchart TD
    A([Configure]) --> B[Start training]
    B --> C[Provision a GPU]
    C --> D[Download the dataset]
    D --> E[Train and stream metrics]
    E --> F[Save checkpoints]
    F --> G([Complete])
```

## Training Dialog

Click **New Model** from a project or dataset you can edit. To start from another workspace's public dataset page, [clone the dataset](../data/datasets.md#clone-dataset) and open the copy. The training dialog has two tabs: **Cloud Training** and **Local Training**. When the selected dataset lives on an [On Premise](../integrations/on-premise.md) host, the first tab becomes **On Premise** and the Local Training tab is hidden — that dataset can only be trained on its own host, which requires an Enterprise plan and a connected, online worker.

![Ultralytics Platform Training Dialog Cloud Tab](https://cdn.ul.run/i/platform-quickstart-training-dialog-cloud-tab.avif)

The dialog remembers the base model and any non-default parameters it held when you last closed it, per dataset task and workspace in the current browser, and restores them the next time you open it for that task. The GPU selection is not remembered, and **Retry Training** on a failed run restores that run's own arguments instead.

### Step 1: Select Base Model

Choose an official Ultralytics model or one of your own completed models:

| Tab           | Description                                                                                                            |
| ------------- | ---------------------------------------------------------------------------------------------------------------------- |
| **Official**  | [YOLO26](https://platform.ultralytics.com/ultralytics/yolo26) (recommended), YOLO11, YOLOv8, and YOLOv5 project models |
| **My Models** | Your completed or uploaded models, grouped by project, for fine-tuning                                                 |

![Ultralytics Platform Training Dialog Base Model Picker](https://cdn.ul.run/i/platform-training-dialog-base-model-picker.avif)

Within each tab, models are grouped by task in canonical order and sorted by size. Both tabs list only models whose task can train the selected dataset. YOLO26 includes [Detect](../../tasks/detect.md), [Segment](../../tasks/segment.md), [Semantic](../../tasks/semantic.md), [Depth](../../tasks/depth.md), [Classify](../../tasks/classify.md), [Pose](../../tasks/pose.md), and [OBB](../../tasks/obb.md) variants in sizes from nano to xlarge. The [API](../api/index.md#start-training), SDK, and CLI also train other official YOLO and RT-DETR weights by file name, such as `rtdetr-x.pt`.

!!! note "Depth Training"

    Depth datasets can be uploaded with float NPY targets in meters or uint16 PNG targets using the dataset's
    `depth_scale`. See the [depth dataset format](../../datasets/depth/index.md#depth-map-format). Depth models
    default to a [fine-tuning](https://www.ultralytics.com/glossary/fine-tuning) recipe (`optimizer: AdamW`, `lr0: 0.0001`, `warmup_bias_lr: 0.0001`) unless you set
    those parameters yourself.

### Step 2: Select Dataset

Choose a dataset to train on (see [Datasets](../data/datasets.md)):

| Option          | Description                       |
| --------------- | --------------------------------- |
| **Official**    | Curated datasets from Ultralytics |
| **My Datasets** | Datasets in your workspace        |

!!! note "Dataset Requirements"

    Datasets must be in `ready` status with at least 1 image in the train split, 1 image in the validation or test
    split, at least 1 train image labeled for the dataset's task, and at least one class name. Classification datasets
    additionally require labeled images in both of those splits, and pose datasets must define a keypoint shape. Depth
    datasets instead require one paired map in `train` and two in `val`; unpaired images are excluded.

!!! warning "Task Mismatch"

    A task mismatch warning appears when the selected model cannot train the dataset task, and **Start Training** remains disabled until you choose a compatible model. A segment dataset accepts detect, segment, semantic, or OBB models; other dataset tasks require the matching model task. Ultralytics derives boxes for detect models and minimum-area rotated boxes for OBB models from the polygon labels. See the [task guides](../../tasks/index.md).

### Step 3: Configure Parameters

Set core training parameters:

| Parameter      | Description                                                                                              | Default   |
| -------------- | -------------------------------------------------------------------------------------------------------- | --------- |
| **Epochs**     | Number of passes over the training data (1-10000)                                                        | 100       |
| **Batch Size** | Samples per iteration (`-1` auto-fits available VRAM, smaller on small datasets, or a fixed image count) | -1 (auto) |
| **Image Size** | Input resolution slider, 32-1280 in steps of 32                                                          | 640       |
| **Name**       | Optional name for the training run                                                                       | auto      |

Values typed outside a parameter's range are clamped when the field loses focus.

!!! tip "Image Sizes Above 1280"

    The slider stops at 1280, but the YAML editor accepts sizes up to 4096. A warning appears above 1280
    because larger resolutions substantially increase GPU memory use, training time, and cost.

### Step 4: Advanced Settings (Optional)

Expand **Advanced Settings** to access the YAML-based parameter editor with 50+ training parameters under **Training Settings** and **Image Augmentations** sections (see [configuration reference](../../usage/cfg.md)):

| Group                       | Parameters                                                                                                                                                                         |
| --------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Learning Rate**           | lr0, lrf, momentum, weight_decay, warmup_epochs, warmup_momentum, warmup_bias_lr                                                                                                   |
| **Optimizer**               | auto (default), SGD, MuSGD, Adam, AdamW, NAdam, RAdam, RMSProp, Adamax                                                                                                             |
| **Loss Weights**            | box, cls, cls_pw, dfl, pose, kobj, rle, angle, dlog, dgrad, dlam                                                                                                                   |
| **Color Augmentation**      | hsv_h, hsv_s, hsv_v                                                                                                                                                                |
| **Geometric Augmentation**  | degrees, translate, scale, shear, perspective                                                                                                                                      |
| **Flip & Mix Augmentation** | flipud, fliplr, mosaic, mixup, copy_paste, bgr, cutmix, copy_paste_mode, auto_augment, erasing                                                                                     |
| **Training Control**        | epochs, batch, imgsz, pretrained, patience, seed, deterministic, amp, cos_lr, compile, close_mosaic, save_period, nbs, cls_remap, channels_last, profile, overlap_mask, mask_ratio |
| **Dataset**                 | fraction, freeze, single_cls, rect, multi_scale, resume                                                                                                                            |
| **Validation**              | max_det                                                                                                                                                                            |

To train from scratch with random weights instead of fine-tuning, set `pretrained: false`. The selected model then supplies only the architecture.

Parameters are task-aware (e.g., `copy_paste` only shows for segment, semantic, and OBB tasks, `pose`/`kobj` only for pose tasks, `auto_augment`/`erasing` only for classify). The editor omits `device`, `cache`, `workers`, `iou`, `dropout`, `val`, and `time`, and ignores them in pasted or dropped configurations; set them in your own `yolo train` command when training locally. A **Modified** badge appears when values differ from defaults, and you can reset all to defaults with the reset button. Only non-default advanced values are sent to the training job (the basic epochs, batch, and image size parameters are always included), so the resulting command stays readable.

Training augmentation is on by default: every run applies the **Image Augmentations** defaults, such as mosaic, horizontal flips, scaling, translation and HSV color jitter, so change those values only to make augmentation stronger or weaker. The `augment: false` shown in a model's arguments is [test-time augmentation](../../modes/predict.md#inference-arguments) for prediction and validation, not training augmentation.

??? example "Example: Tuning Augmentation for Small Datasets"

    For small datasets (<1000 images), increase [data augmentation](https://www.ultralytics.com/glossary/data-augmentation) to reduce [overfitting](https://www.ultralytics.com/glossary/overfitting):

    ```yaml
    mosaic: 1.0 # Keep mosaic on
    mixup: 0.3 # Add mixup blending
    copy_paste: 0.3 # Add copy-paste (segment, semantic, OBB)
    fliplr: 0.5 # Horizontal flip
    degrees: 10.0 # Slight rotation
    scale: 0.9 # Aggressive scaling
    ```

### Save Dataset Version (Optional)

Enable **Save Dataset Version** to link the model to an immutable version of a Platform-hosted dataset. The Platform checks whether the dataset contents changed, reuses a matching version when they did not, and creates a new numbered version only when needed. Training then uses that exact NDJSON snapshot and records its version number and content hash on the model.

This preserves the data used for the run even if you later add or remove images, edit annotations, or change dataset splits. You can find the linked version in the dataset's **Models** and **Versions** tabs.

!!! note "Platform-Hosted Datasets Only"

    **Save Dataset Version** is unavailable for connected cloud storage and On Premise datasets. You can also create snapshots manually from the [Versions tab](../data/datasets.md#versions-tab).

### Step 5: Select GPU (Cloud Tab)

[Choose your GPU](https://www.ultralytics.com/blog/how-to-pick-a-cloud-gpu-for-vision-ai-training-on-ultralytics-platform) from Ultralytics Cloud:

![Ultralytics Platform Training Dialog Gpu Selector And Cost](https://cdn.ul.run/i/platform-training-dialog-gpu-selector-and-cost.avif)

{% include "macros/platform-gpu-table.md" %}

!!! tip "GPU Selection"

    - **RTX PRO 6000**: 96 GB Blackwell, recommended default for most jobs
    - **A100 SXM**: 80 GB HBM2e — strong choice for large batch sizes or bigger models
    - **H100 PCIe / H100 SXM / H100 NVL**: 80–94 GB Hopper for time-sensitive training (available on all plans)
    - **H200 NVL / H200 SXM**: 141–143 GB Hopper for high-memory workloads (available on all plans)
    - **B200 / B300**: 180–288 GB NVIDIA Blackwell for the largest workloads — requires [Pro or Enterprise](../account/billing.md#plans)

The dialog shows your current **balance** and a **Top Up** button. The cost card estimates the total duration and price for your configuration (model size, dataset images, epochs, image size, batch size, optimizer, and GPU speed) and also reports the estimated time per epoch and the dataset image count. Durations roll up into hours and days, such as `~5d 19h` total and `~1h 23m` per epoch, and appear once a GPU is selected.

!!! tip "Live Capacity and Automatic Failover"

    The GPU picker reflects live cloud stock and refreshes it every 30 seconds while the **Cloud Training** tab is
    open, without changing your selection. GPUs with no stock can't be selected and show **Unavailable** (on the
    Free plan, Pro-only GPUs show their Pro badge instead); others may show **Low availability** or **Availability
    unknown**. If your selected GPU runs out, pick another to start. If a job still cannot be placed on the GPU you
    picked, the Platform reports the shortage and switches your selection to the closest available GPU — matching
    VRAM first, then speed, then price — and tells you the new VRAM and hourly rate so you can start immediately or
    choose differently.

!!! tip "Free GPU Upgrades"

    Selecting a GPU that costs at least $1 per hour but less than the RTX PRO 6000 makes your job eligible for
    Ultralytics-managed infrastructure. When that capacity is free, the run executes on an RTX PRO 6000 but is still
    billed at your selected GPU's rate, so a run can finish faster and cost less than it would have on your selected
    GPU — the upgrade itself never makes a run slower or more expensive.

### Step 6: Start Training

Click **Start Training** to launch your job. The Platform:

1. Resolves the immutable dataset version when **Save Dataset Version** is enabled
2. Provisions a GPU instance
3. Downloads your dataset
4. Begins training
5. Streams metrics in real time

Retraining an existing model reuses the same model page and clears the previous run's charts, console output, system metrics, and error state once the new job is created. A run that fails before compute is provisioned leaves the earlier results untouched.

### Training Job Lifecycle

Training jobs progress through the following statuses:

| Status        | Description                                                    |
| ------------- | -------------------------------------------------------------- |
| **Starting**  | Job submitted, provisioning GPU, downloading dataset and model |
| **Running**   | Training in progress, metrics streaming in real time           |
| **Completed** | Training finished successfully                                 |
| **Failed**    | Training failed (see console logs for details)                 |
| **Cancelled** | Training was cancelled by the user                             |

A fatal Python error in the console stream — a traceback, a CUDA out-of-memory error, or a failed CUDA initialization — ends the run immediately rather than waiting for a timeout, and the extracted message appears in an error banner on the model page with a **View full console logs** action, plus **Diagnose with AI** and **Retry Training** (Editor role or higher, or an add-on that allows training). Runs that stop reporting activity for 4 hours are automatically marked failed, and their compute is released.

**Retry Training** appears only on failed runs. To run a cancelled training again, open **New Model**, choose the same base model and dataset, then [copy the cancelled model's Training Configuration](#can-i-use-custom-training-arguments) into the **Advanced Settings** editor.

To receive the completed and failed results without keeping this page open, connect [Slack alerts](../integrations/slack.md).

!!! success "Free Credits"

    New accounts receive signup credits — $5 for personal emails and $25 for company emails. [Check your balance](../account/billing.md) in Settings > Billing.

## Monitor Training

View real-time training progress on the model page's **Train** tab:

### Metrics Subtab

![Ultralytics Platform Train tab with metric cards and precision, recall, and mAP curves for each epoch](https://cdn.ul.run/i/platform-training-progress-with-charts.avif)

Charts are grouped by metric family, and the groups that appear depend on what the run reports:

| Group             | Contents                                                                                                                                        |
| ----------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| **Metrics**       | Task metrics — mAP<sub>50</sub>, mAP<sub>50-95</sub>, precision, and recall for detection; see [Models](models.md#model-header) for other tasks |
| **Loss**          | One chart per loss component, with the training series solid and the validation series dashed                                                   |
| **Learning Rate** | lr/pg0, lr/pg1, lr/pg2                                                                                                                          |

Each group can be collapsed, individual charts can be hidden or shown from the group menu, and charts can be dragged and resized — the layout is remembered for next time.

The **Validation** subtab shows [validation results](models.md#validation-plots) when available.

### Console Subtab

Live console output with ANSI color support, progress bars, and fatal-error detection. The last 2000 lines are retained, timestamps can be toggled on, and the whole log can be copied as plain text.

### System Subtab

A live host card (hostname, CPU, GPU, RAM, and disk totals) plus per-epoch charts for CPU and RAM usage, GPU utilization and memory, GPU temperature, network I/O, and disk I/O.

### Checkpoints

The best checkpoint (`best.pt`) is uploaded to the Platform periodically **during** training and again when the run ends, so download, export, and deployment always use the best epoch produced so far. If the run is cancelled, the checkpoint uploaded before cancellation is kept.

## Cancel Training

Click **Cancel** in the Run Information card on the model page and confirm the action. For cloud training, the Platform
stops the job, releases its compute, and charges the elapsed GPU time used before cancellation. For local training,
cancellation signals the process to stop at the next epoch boundary and preserves partial results — the run uploads
what it has before exiting.

## Remote Training

```mermaid
flowchart TD
    A([Your own GPU]) --> B[ultralytics package]
    B --> C[Train]
    C --> D[Stream metrics]
    D --> E([Platform dashboard])
```

Train on your own hardware while streaming metrics to the platform.

!!! warning "Package Version Requirement"

    Platform integration requires **Python>=3.11** and **ultralytics>=8.4.233**. Lower versions will not work with Platform.

    ```bash
    pip install -U ultralytics
    ```

### Set Up API Key

1. Go to [`Settings > API Keys`](../account/api-keys.md)
2. Create a new key (or the platform auto-creates one when you open the Local Training tab)
3. Save the key once with `yolo login`, which works in any terminal on Linux, macOS, and Windows:

```bash
yolo login YOUR_API_KEY
```

Or set the `ULTRALYTICS_API_KEY` environment variable for the current terminal session, with the [command for your shell](../account/api-keys.md#environment-variable) (`export` on Linux and macOS, `$env:` in PowerShell, `set` in Command Prompt).

The **Local Training** tab's command starts with this `yolo login` line. Paste both lines into a Linux or macOS terminal, or into PowerShell on Windows; Command Prompt doesn't understand the single quotes the command puts around values with spaces or brackets.

### Train with Streaming

Use the `project` and `name` parameters to stream metrics:

=== "CLI"

    ```bash
    yolo train model=yolo26n.pt data=coco.yaml epochs=100 project=username/my-project name=experiment-1
    ```

=== "Python"

    ```python
    from ultralytics import YOLO

    model = YOLO("yolo26n.pt")
    model.train(
        data="coco.yaml",
        epochs=100,
        project="username/my-project",
        name="experiment-1",
    )
    ```

`project` names the Platform project and `name` names the model. If the project doesn't exist, the first run creates it
with the workspace's [default visibility](../account/settings.md#default-visibility). When `project` is a local
directory, such as `/home/me/runs` or `C:\runs\detect`, the run still saves there, and from `ultralytics` 8.4.213 the
Platform project is named after its last folder (`runs`, `detect`) instead of the whole path.

The **Local Training** tab in the training dialog shows a pre-configured command with your API key, selected parameters, and advanced arguments included.

![Ultralytics Platform Training Dialog Local Training Tab](https://cdn.ul.run/i/platform-training-dialog-local-training-tab.avif)

### Resume Remote Training

Resume an interrupted remote run from its last checkpoint as usual (see [Resuming Interrupted Trainings](../../modes/train.md#resuming-interrupted-trainings)):

```bash
yolo train resume model=path/to/last.pt
```

The resumed run continues the same Platform model, so its epochs, console output, and final weights land on the original model instead of a new one. The model ID is stored in `platform_model_id.txt` in the run directory. If that model was deleted, or has already completed, failed, or been cancelled, the resumed run is tracked as a new model. Platform marks a remote run failed after 4 hours without activity, so resume within that window to continue the original model.

### Using Platform Datasets

Train with datasets stored on the platform using the [`ul://` URI format](../data/datasets.md#dataset-uri):

=== "CLI"

    ```bash
    yolo train model=yolo26n.pt data=ul://username/datasets/my-dataset epochs=100 project=username/my-project name=exp1
    ```

=== "Python"

    ```python
    from ultralytics import YOLO

    model = YOLO("yolo26n.pt")
    model.train(
        data="ul://username/datasets/my-dataset",
        epochs=100,
        project="username/my-project",
        name="exp1",
    )
    ```

The `ul://` URI format automatically downloads and configures your dataset. The model is automatically linked to the dataset on the platform (see [Using Platform Datasets](../api/index.md#using-platform-datasets)).

## Billing

Training costs are based on GPU usage:

### Cost Estimation

Before training starts, the platform estimates the total duration and cost from your dataset size, model size,
image size, batch size, epochs, and selected GPU. Estimates are approximate; actual usage is what gets billed.

**Factors affecting cost:**

| Factor               | Impact                                                                                            |
| -------------------- | ------------------------------------------------------------------------------------------------- |
| **Dataset Size**     | More images = longer training time (compute scales roughly linearly with dataset size)            |
| **Model Size**       | Larger models (m, l, x) train more slowly than smaller ones (n, s)                                |
| **Number of Epochs** | Direct multiplier on training time                                                                |
| **Image Size**       | Larger imgsz substantially increases computation — 1280px costs several times more than 640px     |
| **Batch Size**       | Larger batches train more efficiently than small ones                                             |
| **GPU Speed**        | Faster GPUs reduce training time, partially offsetting their higher hourly rate                   |
| **Optimizer**        | `MuSGD` takes roughly twice as long as the other optimizers                                       |
| **Startup Overhead** | Up to 5 minutes for instance initialization, data download, and warmup (scales with dataset size) |

Estimates are based on real cloud training runs, and the estimate always uses the GPU you selected — so a job routed to faster Ultralytics infrastructure finishes ahead of its estimate.

### Billing Flow

```mermaid
flowchart TD
    A([Estimate cost]) --> B[Check balance]
    B --> C[Train and meter GPU time]
    C --> D([Settle when the run ends])
```

Cloud training billing flow:

1. **Estimate**: Cost calculated before training starts
2. **Balance Check**: Available credits are checked before launch
3. **Train and Meter**: The job runs on the selected compute, and accrued GPU time is debited from your balance in steps while it runs
4. **Settle**: At the terminal state the remaining tail is debited and a single **Training** transaction is written for the whole run

!!! success "Consumer Protection"

    Billing tracks actual GPU time, including partial runs that are cancelled or fail after a cloud GPU has started.

### Billing by Job Status

| Status        | Charged?                                                |
| ------------- | ------------------------------------------------------- |
| **Completed** | Yes — actual GPU time used                              |
| **Cancelled** | Yes — GPU time from start to cancellation               |
| **Failed**    | Yes, when cloud compute started — elapsed GPU time used |
| **Stuck**     | Yes — elapsed GPU time until automatic termination      |

A run that stops reporting activity for 4 hours is automatically marked failed; the instance is terminated and the elapsed GPU time settled. Remote runs on your own hardware are simply marked failed with nothing to charge.

!!! note "Failures Before Compute Starts"

    A validation or launch failure before a cloud GPU starts has no compute usage to charge. Once a GPU is running,
    completed, cancelled, failed, and automatically terminated jobs are settled from elapsed wall-clock GPU time.

### Payment Methods

Cloud training is paid from your Platform credit balance.

!!! note "Minimum Balance"

    Training start requires a positive available balance and enough credits for the estimated job cost, where every
    estimate reserves at least 15 minutes of GPU time. With several runs active at once, the check also accounts for
    the unbilled remainder of those runs.

### View Training Costs

Before starting a cloud job, the training dialog shows your current credit balance and estimates the job duration and cost from the selected model, dataset, epochs, image size, and GPU. The estimate is informational; actual usage is charged for the GPU time consumed. Afterward, review the resulting credit transaction in **Settings > Billing**.

## Training Tips

### Choose the Right Model Size

| Model                                                                  | Parameters | Best For                |
| ---------------------------------------------------------------------- | ---------- | ----------------------- |
| [YOLO26n](https://platform.ultralytics.com/ultralytics/yolo26/yolo26n) | 2.4M       | Real-time, edge devices |
| [YOLO26s](https://platform.ultralytics.com/ultralytics/yolo26/yolo26s) | 9.5M       | Balanced speed/accuracy |
| [YOLO26m](https://platform.ultralytics.com/ultralytics/yolo26/yolo26m) | 20.4M      | Higher accuracy         |
| [YOLO26l](https://platform.ultralytics.com/ultralytics/yolo26/yolo26l) | 24.8M      | Production accuracy     |
| [YOLO26x](https://platform.ultralytics.com/ultralytics/yolo26/yolo26x) | 55.7M      | Maximum accuracy        |

### Optimize Training Time

!!! tip "Cost-Saving Strategies"

    1. **Start small**: Test with 10-20 epochs on a budget GPU to verify your dataset and config work
    2. **Use appropriate GPU**: RTX PRO 6000 handles most workloads well
    3. **Validate dataset**: Fix labeling issues before spending on training
    4. **Monitor early**: Cancel training if loss plateaus — you only pay for compute time used

### Troubleshooting

| Issue                | Solution                             |
| -------------------- | ------------------------------------ |
| Training stuck at 0% | Check dataset format, retry          |
| Out of memory        | Reduce batch size or use larger GPU  |
| Poor accuracy        | Increase epochs, check data quality  |
| Training slow        | Consider faster GPU                  |
| Task mismatch error  | Use a model task the dataset accepts |

## Training Parameters Reference

=== "Core"

    | Parameter       | Type      | Default   | Range                     | Description                                                                                          |
    | --------------- | --------- | --------- | ------------------------- | ---------------------------------------------------------------------------------------------------- |
    | `epochs`        | int       | 100       | 1-10000                   | Number of training epochs                                                                            |
    | `batch`         | int/float | -1 (auto) | -1, 0-1, or >=1           | Batch size (`-1` = auto-fit to available VRAM, smaller on small datasets; 0-1 = GPU memory fraction) |
    | `imgsz`         | int       | 640       | 32-4096                   | Input image size                                                                                     |
    | `pretrained`    | bool      | True      | -                         | Start from pretrained weights instead of random init                                                 |
    | `patience`      | int       | 100       | 0-1000                    | Early stopping patience (`0` disables)                                                               |
    | `time`          | float     | null      | 0.1-720                   | Wall-clock training limit in hours, overrides epochs                                                 |
    | `seed`          | int       | 0         | 0-2147483647              | Random seed for reproducibility                                                                      |
    | `deterministic` | bool      | True      | -                         | Deterministic training mode                                                                          |
    | `amp`           | bool/str  | True      | true/false/fp16/bf16/fp32 | Training precision                                                                                   |
    | `compile`       | bool      | False     | -                         | Compile with `torch.compile` (slower first epoch)                                                    |
    | `close_mosaic`  | int       | 10        | >=0                       | Disable mosaic in final N epochs                                                                     |
    | `save_period`   | int       | -1        | >=-1                      | Save checkpoint every N epochs                                                                       |
    | `device`        | select    | auto      | auto/0/cpu/mps            | Training device                                                                                      |
    | `workers`       | int       | 8         | 0-64                      | Dataloader workers                                                                                   |
    | `cache`         | select    | false     | ram/disk/false            | Cache images                                                                                         |
    | `dropout`       | float     | 0.0       | 0.0-1.0                   | Classification head dropout (classify only)                                                          |
    | `iou`           | float     | 0.7       | 0.1-0.9                   | IoU threshold for NMS during validation                                                              |
    | `max_det`       | int       | 300       | 1-10000                   | Maximum detections per image                                                                         |

=== "Learning Rate"

    | Parameter         | Type  | Default | Range       | Description           |
    | ----------------- | ----- | ------- | ----------- | --------------------- |
    | `lr0`             | float | 0.01    | 0.00001-0.1 | Initial learning rate |
    | `lrf`             | float | 0.01    | 0.01-1.0    | Final LR factor       |
    | `momentum`        | float | 0.937   | 0.6-0.98    | SGD momentum          |
    | `weight_decay`    | float | 0.0005  | 0.0-0.001   | L2 regularization     |
    | `warmup_epochs`   | float | 3.0     | 0-5         | Warmup epochs         |
    | `warmup_momentum` | float | 0.8     | 0.0-0.95    | Warmup momentum       |
    | `warmup_bias_lr`  | float | 0.1     | 0.0-0.2     | Warmup bias LR        |
    | `cos_lr`          | bool  | False   | -           | Cosine LR scheduler   |

=== "Augmentation"

    | Parameter     | Type  | Default | Range     | Description                         |
    | ------------- | ----- | ------- | --------- | ----------------------------------- |
    | `hsv_h`       | float | 0.015   | 0.0-1.0   | HSV hue augmentation                |
    | `hsv_s`       | float | 0.7     | 0.0-1.0   | HSV saturation                      |
    | `hsv_v`       | float | 0.4     | 0.0-1.0   | HSV value                           |
    | `degrees`     | float | 0.0     | 0.0-180   | Rotation degrees                    |
    | `translate`   | float | 0.1     | 0.0-1.0   | Translation fraction                |
    | `scale`       | float | 0.5     | 0.0-1.0   | Scale factor                        |
    | `shear`       | float | 0.0     | -180-180  | Shear degrees                       |
    | `perspective` | float | 0.0     | 0.0-0.001 | Perspective transform               |
    | `fliplr`      | float | 0.5     | 0.0-1.0   | Horizontal flip prob                |
    | `flipud`      | float | 0.0     | 0.0-1.0   | Vertical flip prob                  |
    | `mosaic`      | float | 1.0     | 0.0-1.0   | Mosaic augmentation                 |
    | `mixup`       | float | 0.0     | 0.0-1.0   | Mixup augmentation                  |
    | `copy_paste`  | float | 0.0     | 0.0-1.0   | Copy-paste (segment, semantic, OBB) |

=== "Dataset"

    | Parameter     | Type                | Default | Range        | Description                                                                                          |
    | ------------- | ------------------- | ------- | ------------ | ---------------------------------------------------------------------------------------------------- |
    | `fraction`    | float, int, or list | 1.0     | >0, test >=0 | Training ratio/count or split values; `1` is all, integers >1 are counts, and test `0`/`0.0` is none |
    | `freeze`      | int or list         | null    | >=0          | Number of first layers to freeze, or a list of layer indices or module names                         |
    | `single_cls`  | bool                | False   | -            | Treat all classes as one class                                                                       |
    | `rect`        | bool                | False   | -            | Rectangular training                                                                                 |
    | `multi_scale` | float               | 0.0     | 0.0-0.9      | Multi-scale training range                                                                           |
    | `val`         | bool                | True    | -            | Run validation during training                                                                       |
    | `resume`      | bool                | False   | -            | Resume training from checkpoint                                                                      |

=== "Optimizer"

    | Value     | Description                   |
    | --------- | ----------------------------- |
    | `auto`    | Automatic selection (default) |
    | `SGD`     | Stochastic Gradient Descent   |
    | `MuSGD`   | Muon SGD optimizer            |
    | `Adam`    | Adam optimizer                |
    | `AdamW`   | Adam with weight decay        |
    | `NAdam`   | NAdam optimizer               |
    | `RAdam`   | RAdam optimizer               |
    | `RMSProp` | RMSProp optimizer             |
    | `Adamax`  | Adamax optimizer              |

=== "Loss Weights"

    | Parameter | Type  | Default | Range  | Description                                    |
    | --------- | ----- | ------- | ------ | ---------------------------------------------- |
    | `box`     | float | 7.5     | 1-50   | Box loss weight                                |
    | `cls`     | float | 0.5     | 0.1-4  | Classification loss weight                     |
    | `cls_pw`  | float | 0.0     | 0-1    | Class-frequency weighting power (`0` disables) |
    | `dfl`     | float | 1.5     | 0.4-12 | Box-distance loss weight                       |
    | `pose`    | float | 12.0    | 1-50   | Pose loss weight (pose only)                   |
    | `kobj`    | float | 1.0     | 0.5-10 | Keypoint objectness (pose)                     |
    | `rle`     | float | 1.0     | >=0    | RLE keypoint loss weight (pose)                |
    | `angle`   | float | 1.0     | >=0    | Rotation angle loss weight (OBB)               |
    | `dlog`    | float | 1.0     | >=0    | SILog depth loss weight (depth)                |
    | `dgrad`   | float | 0.5     | >=0    | Depth gradient loss weight (depth)             |
    | `dlam`    | float | 1.0     | 0-1    | SILog variance focus (depth)                   |

!!! tip "Task-Specific Parameters"

    Some parameters only apply to specific tasks:

    - **Detect, segment, pose, and OBB**: `box`, `cls`, `dfl`, `single_cls`, `iou`, `max_det`
    - **Every task except depth and classify** (detect, segment, semantic, pose, obb): `mosaic`, `mixup`, `close_mosaic`
    - **Every task except classify** (detect, segment, semantic, depth, pose, obb): `degrees`, `translate`, `shear`, `perspective`
    - **Segment, semantic, and OBB**: `copy_paste`
    - **Depth only**: `dlog`, `dgrad`, `dlam`
    - **Classify only**: `dropout`
    - **Pose only**: `pose` (loss weight), `kobj` (keypoint objectness), `rle`
    - **OBB only**: `angle`

## FAQ

### How long does training take?

Training time depends on:

- Dataset size
- Model size
- Number of epochs
- GPU selected

Typical times (1000 images, 100 epochs):

| Model   | RTX PRO 6000 | A100 SXM |
| ------- | ------------ | -------- |
| YOLO26n | ~6 min       | ~5 min   |
| YOLO26m | ~15 min      | ~12 min  |
| YOLO26x | ~30 min      | ~25 min  |

!!! note "Approximate Times"

    Training times are approximate and vary with dataset complexity, augmentation settings, and batch size. Use the training dialog's cost estimate for more accurate predictions.

### Can I train overnight?

Yes. Training can run unattended while it remains funded, and the Platform records a completion or failure event. If
metering drives the balance below zero, active paid cloud runs stop and settle the GPU time already used.

### What happens if I run out of credits?

Cloud usage is metered as training progresses. If a charge pushes your balance below zero, active paid cloud training
runs are stopped and settled for the GPU time already used. Add credits or enable auto top-up to keep long-running jobs
funded.

!!! note "Negative Balance"

    A zero or negative balance prevents new paid cloud training jobs. A negative metered balance also triggers shutdown
    of active paid cloud training runs.

### What happens if my training costs more than the estimate?

Cost estimates are approximate — actual training time may vary due to factors like data loading speed, GPU warmup, and
model convergence behavior. If actual usage exhausts the available balance, the Platform stops active paid cloud runs
after the balance goes negative.

To manage costs:

- Monitor training progress in real time and cancel early if needed
- Enable [auto top-up](../account/billing.md#auto-top-up) to automatically replenish credits
- Start with shorter runs (fewer epochs) to calibrate expectations

### Can I use custom training arguments?

Yes, expand the **Advanced Settings** section in the training dialog to access a YAML editor with 50+ configurable parameters. Non-default values are included in both cloud and local training commands. You can also add `classes`, or `distill_model` and `dis` for [knowledge distillation from a teacher model](../../guides/knowledge-distillation.md#distill-on-ultralytics-platform-cloud-training). The editor ignores any other argument it doesn't list, such as `tile`, `plots`, or `save`.

The YAML editor also supports **importing configurations from previous training runs**:

- **Copy from existing model**: On a model's page, the Training Configuration card has an **Export data** menu with **Copy JSON**. Paste the JSON directly into the YAML editor — it auto-detects JSON format and imports all parameters. The same menu downloads the configuration as CSV or JSON.
- **Paste YAML or JSON**: Paste any valid YAML or JSON training configuration into the editor. Parameters are validated automatically, with out-of-range values clamped and warnings displayed.
- **Drag and drop files**: Drag a `.yaml` or `.json` file directly into the editor to import its parameters.

![Ultralytics Platform Training Dialog Copy Training Config JSON](https://cdn.ul.run/i/platform-training-dialog-copy-training-config-json.avif)

This makes it easy to reproduce or iterate on previous training configurations without manually re-entering each parameter.

### Why didn't my learning rate setting take effect?

With the default `optimizer: auto`, training picks the optimizer and initial [learning rate](https://www.ultralytics.com/glossary/learning-rate) for you and ignores your
`lr0`. To use your own `lr0`, choose a specific optimizer such as `SGD` or `AdamW` in **Advanced Settings**. The
training console logs the optimizer and learning rate the run selected; the **Training Configuration** card shows the
arguments you submitted, so with `auto` it can still list your `lr0`.

### Can I retry a failed run?

Yes. A failed model shows an error banner with a **Retry Training** action (Editor role or higher, or an add-on that allows training) that reopens the training dialog with the same base model, dataset, and parameters, so you can adjust one value and start again. **Diagnose with AI**, next to it, asks [Ask AI](autotrain.md) to find the error behind the failure and suggest the smallest fix before you retry. Retrying reuses the same model page: the previous run's charts, console output, system metrics, and error are cleared once the new job is created, and its weights are replaced when the new run produces a better checkpoint.

### Can I train from a dataset page?

Yes. On a dataset you can edit, **New Model** opens the training dialog with that dataset preselected and locked. You then select a project and model to begin training.
