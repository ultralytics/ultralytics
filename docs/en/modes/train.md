---
title: "Train YOLO Models on Custom Data with Python or CLI"
comments: true
description: "Fine-tune a YOLO model, choose training settings, use multiple GPUs, resume interrupted runs, and find your best.pt and last.pt checkpoints."
keywords: Ultralytics, YOLO26, model training, deep learning, object detection, GPU training, AMD ROCm, Huawei Ascend NPU, data augmentation, hyperparameter tuning, model performance, Apple silicon training, quantization-aware training, QAT, INT8, resume training, early stopping, patience, best.pt, last.pt, results.csv, runs directory, save directory
---

# Model Training with Ultralytics YOLO

[Install Ultralytics](../quickstart.md), then fine-tune a pretrained model on labeled images. Training saves checkpoints, validation metrics, and sample predictions in the [run directory](#where-training-results-are-saved).

## Usage Examples

[Try training in Colab](https://colab.research.google.com/github/ultralytics/ultralytics/blob/main/examples/tutorial.ipynb) or run one epoch on [COCO8](../datasets/detect/coco8.md) with [YOLO26n](https://platform.ultralytics.com/ultralytics/yolo26/yolo26n). The four training images are enough to check your setup. Switch to your own data before judging [accuracy](https://www.ultralytics.com/glossary/accuracy). Without a device argument, training uses the first available CUDA GPU or falls back to CPU.

=== "Python"

    ```python
    from ultralytics import YOLO

    if __name__ == "__main__":
        model = YOLO("yolo26n.pt")
        model.train(data="coco8.yaml", epochs=1, imgsz=640)
        print(model.trainer.best)
    ```

=== "CLI"

    ```bash
    yolo train model=yolo26n.pt data=coco8.yaml epochs=1 imgsz=640
    ```

The Python main guard prevents worker processes from starting another training run on Windows. After validation, look for `weights/best.pt` in the [run directory](#where-training-results-are-saved).

For [your own detector](https://academy.ultralytics.com/courses/train-your-first-yolo/train-your-first-model), replace `coco8.yaml` with your [dataset YAML](../datasets/detect/index.md) and increase `epochs`.

## Prepare a training run

- **Check the data.** [COCO8](../datasets/detect/coco8.md) downloads on first use because its YAML includes a download source. For larger runs, review the class lists in [COCO](https://platform.ultralytics.com/ultralytics/datasets/coco2017) or [VOC](https://platform.ultralytics.com/ultralytics/datasets/voc). For local data, check that the training and validation paths resolve and that class IDs match the names in your YAML.
- **Choose a starting point.** Use `yolo26n.pt` to fine-tune pretrained weights. Use `yolo26n.yaml` to train from scratch. To initialize a modified architecture with matching pretrained layers, use `YOLO("custom.yaml").load("yolo26n.pt")` in Python or `model=custom.yaml pretrained=yolo26n.pt` on the CLI. The [YOLO27 training example](../models/yolo27.md#usage-examples) requires unreleased weights.
- **Choose a device.** Use `device=cpu`, [`device=mps` on Apple silicon](#apple-silicon-mps-training), `device=0` for one CUDA GPU, or [multiple GPU IDs](#multi-gpu-training). If you need a remote GPU, see [cloud training](../platform/train/cloud-training.md).
- **Record the configuration.** Pass [training settings](#train-settings) as arguments or load a YAML file with `cfg=experiment.yaml`. For a parameter search, see [hyperparameter tuning](../guides/hyperparameter-tuning.md). To change how batches are processed or losses are computed, [customize the trainer](../guides/custom-trainer.md).

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/LNwODJXcvt4?si=7n1UvGRLSd9p5wKs"
    title="Train a YOLO model on a custom dataset in Google Colab" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> How to Train a YOLO model on Your Custom Dataset in Google Colab.
</p>

### Multi-GPU Training

Set `device` to the GPU IDs that should share a training run. Choose a batch size divisible by the number of GPUs. The example splits a batch of four images across two GPUs, giving each GPU two images per step.

=== "Python"

    ```python
    from ultralytics import YOLO

    model = YOLO("yolo26n.pt")
    model.train(data="coco8.yaml", epochs=1, batch=4, device=[0, 1])
    ```

=== "CLI"

    ```bash
    yolo train model=yolo26n.pt data=coco8.yaml epochs=1 batch=4 device=0,1
    ```

To let Ultralytics choose the devices, use [idle GPU selection](#idle-gpu-training).

!!! warning "Windows Multi-GPU Support"

    Multi-GPU training does not work on Windows with the official PyTorch wheels for `torch>=2.4`. Ultralytics launches DDP through `torch.distributed.run`, whose rendezvous step builds a `TCPStore` that has defaulted to the libuv backend since PyTorch 2.4, and the official Windows wheels are built without libuv. Training exits immediately with:

    ```
    RuntimeError: use_libuv was requested but PyTorch was built without libuv support
    ```

    Setting `USE_LIBUV=0` does not resolve this, because the rendezvous constructs the `TCPStore` directly and that code path never reads the variable. Train on Linux or [WSL2](https://learn.microsoft.com/windows/wsl/install) to use multiple GPUs, or train on a single GPU with `device=0` on Windows.

!!! note "Multi-GPU Training with Custom Code"

    When you specify multiple devices (e.g., `device=[0, 1]`), Ultralytics internally spawns a new trainer instance and executes `torch.distributed.run` under the hood. This works for standard CLI usage and unmodified Python scripts.

    However, if your script contains custom components—such as a custom trainer, validator, dataset, or augmentation pipeline—these objects cannot be automatically serialized and transferred to the DDP subprocesses. In this case, you must launch your script directly with `torch.distributed.run`:

    ```bash
    python -m torch.distributed.run --nproc_per_node 2 your_training_script.py
    ```

Multi-GPU training uses the GPUs of one machine. Training across several machines (multi-node DDP) is not supported: the trainer sizes the distributed process group from the GPUs listed in `device` on each machine, so a `torch.distributed.run --nnodes 2` launch fails. The multi-machine commands in the [YOLOv5 Multi-GPU tutorial](../yolov5/tutorials/multi-gpu-training.md) apply to the YOLOv5 repository only.

AMD GPU training uses a PyTorch ROCm build with the standard `device=0` or `device=cuda:0` syntax. See the [AMD integration guide](../integrations/amd.md) for ROCm installation, multi-GPU training, AMP notes, and [MIGraphX inference](../integrations/amd.md#export-and-inference-with-migraphx) of exported models.

Intel GPU training uses `device=xpu:0` with [PyTorch built for Intel GPUs](../integrations/intel.md#train-on-the-intel-gpu-with-pytorch-xpu), or multiple XPU IDs with a PyTorch build that provides XCCL. To run trained models on Intel CPUs, GPUs, and NPUs, export them to [OpenVINO](../integrations/openvino.md); the [inference devices table](predict.md#inference-devices) lists the `device` names per format.

### Huawei Ascend NPU Training

Ultralytics supports training and validation on Huawei Ascend NPUs through [`torch_npu`](https://github.com/Ascend/pytorch). Install mutually compatible CANN, PyTorch, and `torch_npu` versions by following the [Ascend Extension for PyTorch installation guide](https://github.com/Ascend/pytorch#installation), then source the CANN environment before starting Ultralytics:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

For one NPU, add `device="npu:0"` to [`model.train()`](#usage-examples) or run the following command.

```bash
yolo train model=yolo26n.pt data=coco8.yaml epochs=1 device=npu:0
```

For two Ascend NPUs with HCCL, use `device="npu:0,1"` in Python or `device=npu:0,1` on the CLI. The standard training features, including AMP, validation, checkpointing, and resume, use the active NPU. AutoBatch is available for single-NPU training, while multiple NPU IDs launch [distributed training](https://www.ultralytics.com/glossary/distributed-training) through HCCL. See the [Huawei Ascend integration guide](../integrations/ascend.md) for model export and deployment after training.

### Idle GPU Training

On a shared CUDA machine, pass `device=-1` to select one GPU at launch. Ultralytics ranks candidates by low utilization and then by free VRAM. To request two GPUs, use `device=[-1, -1]` in Python or `device=-1,-1` on the CLI.

```bash
yolo train model=yolo26n.pt data=coco8.yaml epochs=1 device=-1
```

### Apple Silicon MPS Training

On Apple silicon, request the GPU explicitly through [Metal Performance Shaders (MPS)](https://docs.pytorch.org/docs/stable/notes/mps.html). Add `device="mps"` to [`model.train()`](#usage-examples) or run the following command.

```bash
yolo train model=yolo26n.pt data=coco8.yaml epochs=1 device=mps
```

On MPS, the [MuSGD optimizer](#musgd-optimizer) needs PyTorch 2.4 or newer and [RT-DETR](../models/rtdetr.md) training needs 2.13, because older releases lack operations they use. Train the original [YOLOv8-World](../models/yolo-world.md) models with PyTorch 2.14 or newer, because older releases compute wrong gradients for them. YOLOv8-Worldv2 is not affected.

If training stops with `view size is not compatible with input tensor's size and stride`, run `pip install -U ultralytics`: earlier Ultralytics releases hit this error with PyTorch 2.5.

### Quantization-Aware Training

If you will deploy in INT8 with ONNX or TensorRT and the exported model loses accuracy, fine-tune your trained checkpoint with `quantize=8`. The weights adapt to INT8 rounding, and the export needs no calibration data:

```bash
yolo train model=path/to/best.pt data=path/to/data.yaml quantize=8 epochs=5
```

See the [Quantization-Aware Training guide](../guides/quantization-aware-training.md) for the full recipe, COCO results, and supported export formats.

### Resuming Interrupted Trainings

If a session ends unexpectedly, resume from the run's `weights/last.pt`. With the default `save=True`, training writes this checkpoint after each completed [epoch](https://www.ultralytics.com/glossary/epoch). If the first epoch never finished, restart the original command.

Replace the path below with your interrupted run's [checkpoint path](#where-training-results-are-saved).

=== "Python"

    ```python
    from ultralytics import YOLO

    model = YOLO("runs/detect/train/weights/last.pt")
    model.train(resume=True)
    ```

=== "CLI"

    ```bash
    yolo train resume model=runs/detect/train/weights/last.pt
    ```

Training restores the optimizer state and resumes the [learning rate](https://www.ultralytics.com/glossary/learning-rate) schedule at the next epoch. The checkpoint supplies the dataset unless you pass `data=`. A run that streams to [Ultralytics Platform](../platform/train/cloud-training.md#resume-remote-training) continues the same Platform model.

#### Continue Training After Early Stopping

A run that [`patience`](../usage/cfg.md#train-settings) stopped early, with `EarlyStopping: Training stopped early as no improvement observed in last N epochs` in the log, is finished, not interrupted. Like any finished run, its `last.pt` no longer holds the optimizer state, so `resume=True` can't continue it: it logs `model '.../last.pt' is not a resumable training checkpoint` and starts a new training instead, from those weights, with default values for most arguments you don't pass, such as `epochs=100` and, for a detection model, `data=coco8.yaml` (the checkpoint's `imgsz` and `single_cls` carry over). Resume also keeps the checkpoint's `epochs`, so passing a new `epochs` can't extend a run past its original target.

To keep training a finished model, start a new run from its `best.pt` with the epochs you want and a higher `patience`, or `patience=0` to turn early stopping off:

!!! example "Continue Training After Early Stopping"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Start a new run from the best weights of the finished run
        model = YOLO("path/to/best.pt")
        results = model.train(data="coco8.yaml", epochs=100, patience=0)
        ```

    === "CLI"

        ```bash
        # Start a new run from the best weights of the finished run
        yolo train model=path/to/best.pt data=coco8.yaml epochs=100 patience=0
        ```

The new run counts epochs from 1 and starts a fresh learning-rate schedule, saving to its own folder.

## Where Training Results Are Saved

Each training run writes its weights, metrics and plots to its own folder, `runs/<task>/<name>`: the first detection run saves to `runs/detect/train`. By default a new run never overwrites an earlier one; the next goes to `train-2`, then `train-3`. The log prints the folder when training starts (`Logging results to ...`), and in Python `model.trainer.save_dir` holds it after `model.train()`.

A detection run writes:

| Path                                           | Contents                                                                                                          |
| ---------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| `weights/best.pt`                              | Checkpoint with the best validation fitness; use it to validate, predict and [export](export.md)                  |
| `weights/last.pt`                              | Checkpoint from the latest epoch; an interrupted run [resumes](#resuming-interrupted-trainings) from it           |
| `weights/epoch<N>.pt`                          | Extra checkpoints every `save_period` epochs, written only when `save_period` is set; `N` counts epochs from 0    |
| `args.yaml`                                    | Every argument the run used                                                                                       |
| `results.csv`                                  | One row per epoch: training and validation losses, precision, recall, mAP50, mAP50-95 and learning rates          |
| `results.svg`                                  | The loss and metric columns of `results.csv` plotted per epoch                                                    |
| `labels.jpg`                                   | Class counts and box size and position histograms of the training labels                                          |
| `train_batch*.jpg`                             | The first three training batches, augmented, with their labels drawn, plus three more when `close_mosaic` starts  |
| `val_batch*_labels.jpg`, `val_batch*_pred.jpg` | Labels and predictions on validation images                                                                       |
| `confusion_matrix*.svg`, `*_curve.svg`         | Confusion matrices and precision, recall, F1 and precision-recall curves from the final validation with `best.pt` |

Open the SVG charts in a browser to zoom in. Older releases use the same filenames with a `.png` extension. Comet and MLflow log the SVG files directly. ClearML, DVCLive, and Weights & Biases share an in-memory image on demand, so they add no PNG files to the run folder.

For Arabic vowel marks and mixed Arabic and English labels in raster images, use Pillow with Raqm. On Debian or Ubuntu, install `libfribidi0`, restart Python, and check that `python -c "from PIL import features; print(features.check('raqm'))"` prints `True`.

Other tasks write the same weights, `args.yaml` and `results.csv`, with their own metric columns and plots: segmentation adds `Mask*_curve.svg`, semantic segmentation writes `iou_bar_chart.svg`, and classification writes no `labels.jpg` or curves, and no confusion matrix if it is [multi-label](../tasks/classify.md#multi-label-classification). `plots=False` skips the images and plots. Validation and prediction runs follow the same folder rule under their own names, such as `runs/detect/val` and `runs/detect/predict`.

To save somewhere else, set these [arguments](../usage/cfg.md#logging-checkpoints-and-plotting-settings):

- **`name`** names the run folder: `name="exp"` saves to `runs/detect/exp`.
- **`project`** adds a folder above it. A relative path stays under `runs/<task>`, so `project="my_project"` saves to `runs/detect/my_project/exp`; an absolute path such as `/data/experiments` is used as-is and saves to `/data/experiments/exp`.
- **`exist_ok=True`** reuses an existing folder of the same name instead of creating `exp-2`, replacing its weights and `results.csv`.
- The **`runs_dir`** [setting](../usage/settings.md#settings-reference) moves `runs` itself, for example `yolo settings runs_dir=/data/runs`. The default, `runs`, is relative to the current working directory. A settings file created by an earlier version may hold an absolute path; run `yolo settings runs_dir=runs` to switch. `yolo settings` shows the value in use.

!!! example "Choose the Run Folder"

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n.pt")
        model.train(data="coco8.yaml", epochs=100, imgsz=640, project="my_project", name="exp")
        print(model.trainer.save_dir)  # full path ending in runs/detect/my_project/exp
        ```

    === "CLI"

        ```bash
        yolo train model=yolo26n.pt data=coco8.yaml epochs=100 imgsz=640 project=my_project name=exp # saves to runs/detect/my_project/exp
        ```

## Train Settings

Keep the validation split fixed when comparing runs. If you run out of GPU memory, reduce `batch` first so the input resolution stays the same. To test a different learning rate, set both `optimizer` and `lr0`. The default `optimizer=auto` chooses its own learning rate.

### MuSGD Optimizer

In YOLO26, **MuSGD** is a [hybrid optimizer](https://www.ultralytics.com/blog/how-ultralytics-yolo26-trains-smarter-with-progloss-stal-and-musgd) that combines standard **SGD** updates with **Muon-style orthogonalized updates**.

Linear weights (2D) and convolutional filters (4D, reshaped to 2D) receive both updates. Other parameters, including biases and batch normalization weights, use SGD.

[`BaseTrainer.build_optimizer`](../reference/engine/trainer.md#ultralytics.engine.trainer.BaseTrainer.build_optimizer) with `optimizer=auto` selects MuSGD above 10,000 estimated iterations and AdamW otherwise. For [quantization-aware training](../guides/quantization-aware-training.md), `optimizer=auto` always selects AdamW. To use MuSGD on a short run, set `optimizer=MuSGD`.

Since Ultralytics 8.4.251, MuSGD replays its orthogonalized update as a CUDA graph when it trains on a CUDA GPU with PyTorch 2.14 or newer. On an NVIDIA RTX PRO 6000 Blackwell with PyTorch 2.16 and CUDA 13.2, this cut the median warm optimizer step from 7.15 ms to 2.12 ms, at the cost of about 12 ms of setup on the first step and 50 MiB more reserved CUDA memory. Only the optimizer step gets faster, not the forward and backward passes.

{% include "macros/train-args.md" %}

!!! info "Note on Batch-size Settings"

    The `batch` argument accepts three kinds of values, and the trainer adds two safeguards:

    - **Fixed [Batch Size](https://www.ultralytics.com/glossary/batch-size)**: Set an integer value (e.g., `batch=16`), specifying the number of images per batch directly. Multi-GPU training splits this global batch evenly across GPUs, so it must be at least the GPU count; a remainder is dropped (e.g., `batch=15` on 2 GPUs trains 7 images per GPU).
    - **Auto Mode (60% GPU Memory)**: Use `batch=-1` to automatically adjust batch size for approximately 60% of the CUDA memory available to training. On small datasets, batches above 64 are limited to keep at least 16 steps per epoch. In releases after 8.4.272, batches above 8 are also limited to keep at least 400 steps per run, unless `time` is set.
    - **Auto Mode with Utilization Fraction**: Set a fraction value (e.g., `batch=0.70`) to adjust batch size based on the specified fraction of available GPU memory.
    - **OOM Auto-Retry**: If a CUDA out-of-memory error occurs during the first epoch, the trainer automatically halves the batch size and retries (up to 3 times). This only applies to single-GPU training; multi-GPU (DDP) training will raise the error immediately.
    - **No Fit Found**: If no candidate batch size produces a usable profile, AutoBatch raises a clear `RuntimeError` instead of silently falling back to an unrelated default.

## Augmentation Settings and Hyperparameters

Inspect `train_batch*.jpg` to check whether [data augmentation](https://www.ultralytics.com/glossary/data-augmentation) preserves the labels' meaning. For example, set `fliplr=0.0` if mirrored text or logos would get the wrong class. `fliplr` already swaps classes whose names differ only in `left` and `right`, such as `left_hand` and `right_hand`, except in image classification. Compare the [augmentation examples](../guides/yolo-data-augmentation.md) or inspect the [transform implementations](../reference/data/augment.md).

{% include "macros/augmentation-args.md" %}

## Logging

Every run records per-epoch metrics in [`results.csv`](#where-training-results-are-saved). To compare runs in a dashboard, configure a logger before training. For existing projects, see the setup guides for [ClearML](../integrations/clearml.md), [Comet](../integrations/comet.md), [DVCLive](../integrations/dvc.md), and [MLflow](../integrations/mlflow.md).

### Ultralytics Platform

To [track local training on Ultralytics Platform](../platform/train/cloud-training.md#remote-training), use Python 3.11 or later and [save your API key](../platform/account/api-keys.md#yolo-cli) with `yolo login YOUR_API_KEY` or set [`ULTRALYTICS_API_KEY`](../platform/account/api-keys.md#environment-variable). Pass `project` to enable streaming and `name` to identify the model. New projects use your workspace's [default visibility](../platform/account/settings.md#default-visibility).

```bash
yolo train model=yolo26n.pt data=coco8.yaml epochs=1 project=yolo26-demo name=coco8
```

Open the model link printed in the terminal to follow metrics and logs. Platform uploads `best.pt` when training finishes.

[![Precision, recall, and mAP charts of a detection training run on Ultralytics Platform](https://cdn.ul.run/i/platform-training-progress-with-charts.avif)](https://platform.ultralytics.com/ultralytics/yolo26/yolo26n?tab=train)

### Weights & Biases (W&B)

[W&B](../integrations/weights-biases.md) logging is off by default. Install the client, sign in, and enable the integration.

```bash
pip install wandb
wandb login
yolo settings wandb=True
```

Start [training](#usage-examples) and open the W&B run link to compare losses, learning rates, and validation metrics. W&B saves `best.pt` as a model artifact. To log locally and upload later, use [offline mode](../integrations/weights-biases.md#offline-mode-and-sync).

[![Weights & Biases run showing precision, recall and mAP during training](https://cdn.ul.run/i/e6b1a4c0682420f626a153dcedcd3af9.avif)](https://wandb.ai)

### TensorBoard

[TensorBoard](../integrations/tensorboard.md) logging is off by default. Enable it **before training** so the run writes event files for the [TensorBoard dashboard](https://www.tensorflow.org/tensorboard).

```bash
pip install tensorboard
yolo settings tensorboard=True
```

Start training, then run `tensorboard --logdir runs` in a second terminal and open `http://localhost:6006`. Replace `runs` with your configured [runs directory](../usage/settings.md) if it differs. In [Colab](https://colab.research.google.com/github/ultralytics/ultralytics/blob/main/examples/tutorial.ipynb), use `%load_ext tensorboard` and `%tensorboard --logdir runs` on separate lines.

## What's Next

[Validate](val.md) your trained model against held-out data to check its real-world accuracy, then [export](export.md) it to ONNX, TensorRT, or another deployment format. Training on your own data instead of COCO8? Format it first with the [Datasets guide](../datasets/index.md).

## FAQ

### What are the common training settings, and how do I configure them?

Pass these settings to `model.train()` or use `key=value` after `yolo train`. For example, use `batch=8` in either interface to train on eight images per batch. See [Train Settings](#train-settings) for the full argument list.

| Argument | Example      | What to check                                                                                              |
| -------- | ------------ | ---------------------------------------------------------------------------------------------------------- |
| `model`  | `yolo26n.pt` | Load a checkpoint with the same task as your labels.                                                       |
| `data`   | `coco8.yaml` | Check paths and class names in the [dataset](https://platform.ultralytics.com/ultralytics/datasets/coco8). |
| `epochs` | `1`          | Run one epoch to verify training, validation and checkpoint creation.                                      |
| `batch`  | `8`          | Reduce this first if you run out of GPU memory.                                                            |
| `imgsz`  | `640`        | Use one integer for training. Larger images can help with small objects and require more memory.           |
| `device` | `0`          | Select the first CUDA GPU. Use `cpu` for a CPU-only check.                                                 |
| `save`   | `True`       | Look for `weights/last.pt` and `weights/best.pt` in the run directory.                                     |

### Should I load best.pt or last.pt?

Use `best.pt` for inference or to start a new fine-tuning run. To [continue an interrupted run](#resuming-interrupted-trainings) with its optimizer and epoch state, load `last.pt` and set `resume=True`.

### Can I train without a local GPU?

Yes. [Ultralytics Platform cloud training](../platform/train/cloud-training.md) includes free credits to get started. Upload your dataset, select a model and GPU, and train directly from the browser.

### How can I tell whether my training data loaded correctly?

Check the number of images and classes in the startup log. Open the `train_batch*.jpg` previews in the [run directory](#where-training-results-are-saved) and check that labels follow their objects after augmentation. If the names or positions are wrong, fix the [dataset](../datasets/index.md) before starting a longer run.

### Why did training restart at epoch 1?

Check that you passed `resume=True` and loaded the interrupted run's `last.pt`. [Completed runs](#continue-training-after-early-stopping) have their optimizer state removed. Loading their weights starts a new schedule.

### What license applies to a model I train on my own dataset?

Ultralytics YOLO code and the resulting weights, including [`best.pt`](#where-training-results-are-saved), are AGPL-3.0 by default. This applies when you train on your own images, whether you start from scratch or fine-tune pretrained weights. Keeping a project that uses the model closed source requires an [Ultralytics Enterprise License](https://www.ultralytics.com/license), unless a separate agreement with Ultralytics or an authorized licensee grants you those rights. Use the [license checker for trained models](https://www.ultralytics.com/license#license-qualification-survey) to review your use case.

### How do I train a model on an imbalanced dataset?

Class imbalance occurs when some classes have significantly fewer examples than others in your [training data](https://www.ultralytics.com/glossary/training-data). This can cause the model to perform poorly on rare classes. Ultralytics YOLO supports class weighting through the `cls_pw` argument to address this issue. Loss weighting works best as the last step, after collecting and oversampling the rare classes, as described in [Handling Class Imbalance](../guides/preprocessing-annotated-data.md#handling-class-imbalance).

The `cls_pw` argument controls class weighting power based on inverse class frequency:

- `cls_pw=0.0` (default): Disables class weighting
- `cls_pw=1.0`: Applies full inverse frequency weighting
- Values between `0.0` and `1.0`: Provide partial weighting for moderate imbalance

The class weights are computed as `(1.0 / class_counts) ^ cls_pw` and normalized so their mean equals 1.0. `class_counts` is the number of labeled objects per class, or the number of training images per class for classification, and classes without training labels, such as those excluded by `classes=`, get a weight of 1.0. Semantic segmentation computes its weights from pixel frequency instead, as `(1.0 / ln(1.02 + p)) ^ cls_pw`, where `p` is the share of labeled training pixels in each class, so a class without labeled pixels gets the largest weight.

Try `cls_pw=0.25` and compare per-class precision and recall with an unweighted run on the same validation split. Check the training log for the computed weights.

```bash
yolo train model=yolo26n.pt data=coco8.yaml epochs=1 cls_pw=0.25
```
