---
plans: [free, pro, enterprise]
title: "Train YOLO Models on Ultralytics Platform"
comments: true
description: Model training on Ultralytics Platform. Organize projects, train YOLO models on cloud GPUs or your own hardware, monitor live metrics, and export results.
keywords: Ultralytics Platform, model training, cloud training, YOLO, GPU training, machine learning, deep learning
---

# Model Training

In [Ultralytics Platform](https://platform.ultralytics.com), organize runs in a [project](projects.md), start [cloud training](cloud-training.md) with a dataset version, then compare [models](models.md) on the same validation split. Use [AutoTrain](autotrain.md) to explore training configurations.

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/bajkq0NrSN8"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> Get Started with Ultralytics Platform - Train
</p>

## Overview

The Training section helps you:

- **Organize** models into [projects](projects.md) for easier management
- **Train** on cloud GPUs with a single click
- **Monitor** real-time metrics during training
- **Compare** model performance across experiments
- **Export** to 26 deployment formats (see [supported formats](models.md#supported-formats))

![Ultralytics Platform Project Page Sidebar And Charts](https://cdn.ul.run/i/c766bbdfc9653da2d74a4fb1a6639cfc.avif)<!-- screenshot -->

## Workflow

```mermaid
flowchart TD
    A([Project]) --> B[Configure]
    B --> C[Train]
    C --> D[Monitor]
    D --> E([Export])
```

| Stage         | Description                                                                |
| ------------- | -------------------------------------------------------------------------- |
| **Project**   | Create a workspace to organize related models                              |
| **Configure** | Select [dataset](../data/datasets.md), base model, and training parameters |
| **Train**     | Run on cloud GPUs or your local hardware                                   |
| **Monitor**   | View real-time loss curves and metrics                                     |
| **Export**    | Convert to 26 deployment formats ([details](models.md#supported-formats))  |

## Training Options

Choose where the training process runs. The [Platform walkthrough](https://www.ultralytics.com/blog/train-yolo-models-faster-with-ultralytics-platform) covers hosted jobs. For local Python and CLI settings, see [Train mode](../../modes/train.md).

| Method                                                  | Description                                   | Best For                   |
| ------------------------------------------------------- | --------------------------------------------- | -------------------------- |
| **[Cloud Training](cloud-training.md)**                 | Train on Ultralytics Cloud GPUs               | No local GPU, scalability  |
| **[Local Training](cloud-training.md#remote-training)** | Train locally, stream metrics to the platform | Existing hardware, privacy |
| **[Colab Training](cloud-training.md#remote-training)** | Use Google Colab with platform integration    | Free GPU access            |

!!! tip "Automatic GPU Routing"

    When you select a GPU that costs at least $1 per hour but less than the RTX PRO 6000, and Ultralytics-managed
    capacity is free, the Platform runs your job on an RTX PRO 6000 while still billing your selected GPU's hourly rate.
    Runs can finish sooner and cost less than they would have on the selected GPU — the upgrade never adds time or cost.
    GPUs under $1 per hour are never upgraded.

## GPU Options

Choose a GPU available on your [plan](../account/billing.md#plans).

{% include "macros/platform-gpu-table.md" %}

!!! tip "Signup Credits"

    New accounts receive signup credits for training. Check [Billing](../account/billing.md) for details.

## Real-Time Metrics

On the model's **Train** tab, view live metrics and available validation results:

| Subtab         | Metrics                                                                                                                                                                                      |
| -------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Metrics**    | Task metrics (mAP<sub>50</sub>, mAP<sub>50-95</sub>, precision, recall for detection), train/val losses, learning rate, and the first three training batch images when the run uploaded them |
| **Validation** | Recorded validation plots and per-image analysis, when available                                                                                                                             |
| **Console**    | Live training logs with ANSI color and automatic error detection                                                                                                                             |
| **System**     | GPU utilization, GPU memory and temperature, CPU, RAM, network and disk I/O                                                                                                                  |

!!! info "Automatic Checkpoints"

    The best checkpoint (`best.pt`, the highest-fitness epoch) is uploaded to the Platform periodically **while
    training runs** and again when the run ends, so download, export, and deployment always use the best epoch
    produced so far. Cancelled runs keep the last checkpoint that finished uploading.

## Quick Start

Get started with cloud training in under a minute:

=== "Cloud (UI)"

    1. Create a project in the sidebar
    2. Click **New Model**
    3. Select a model, dataset, and GPU
    4. Click **Start Training**

=== "Remote (CLI)"

    ```bash
    yolo login YOUR_API_KEY # once, on any OS
    yolo train model=yolo26n.pt data=ul://username/datasets/my-dataset epochs=100 project=username/my-project name=exp1
    ```

=== "Remote (Python)"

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

## Quick Links

- [**Projects**](projects.md): Organize your models and experiments
- [**Models**](models.md): Manage trained checkpoints
- [**Cloud Training**](cloud-training.md): Train on cloud GPUs
- [**AutoTrain**](autotrain.md): Use Ask AI to run experiments and compare models

## FAQ

### How long does training take?

Training time depends on:

- Dataset size (number of images)
- Model size (n, s, m, l, x)
- Number of epochs
- GPU type selected

The current estimator predicts about 6 minutes for 1000 images, YOLO26n, 100 epochs on RTX PRO 6000, and about 2
minutes for 500 images, YOLO26n, 50 epochs on RTX 4090. Actual duration varies; use the live estimate in the training
dialog for the selected dataset and configuration.

### Can I train multiple models simultaneously?

Yes. Concurrent cloud training limits depend on your plan: Free allows 3, Pro allows 10, and Enterprise is unlimited. For additional parallel training, use remote training from multiple machines.

### What happens if training fails?

If training fails:

1. The model is marked failed and the compute instance is terminated
2. The model page shows an error banner with the captured error, a link to the console output, and **Diagnose with
   AI** and a **Retry Training** action (Editor role or higher, or an add-on that allows training) that reopens the training dialog with the same
   configuration
3. A run that stops reporting activity for 4 hours is automatically marked failed and its compute released
4. If cloud compute had started, elapsed GPU time is charged; failures before compute starts have no GPU usage charge

### How do I choose the right GPU?

| Scenario                      | Recommended GPU  |
| ----------------------------- | ---------------- |
| Most training jobs            | RTX PRO 6000     |
| Large datasets or batch sizes | H100 SXM or H200 |
| Budget-conscious              | RTX 4090         |
