---
comments: true
description: Subclass the Ultralytics YOLO26 task trainer and pass it to model.train(trainer=...) to log per-class F1, set class weights, pick best.pt by mAP50, unfreeze the backbone, set per-layer learning rates, use SyncBatchNorm, and clip gradients.
keywords: Ultralytics, YOLO, Custom Trainer, DetectionTrainer, BaseTrainer, Custom Metrics, F1 Score, Class Weights, Backbone Freezing, Per-Layer Learning Rate, SyncBatchNorm, Gradient Clipping, Multi-GPU Training, Fine-Tuning, Transfer Learning, YOLO26, SegmentationTrainer, build_optimizer, optimizer_step
---

# Customizing Trainer

The Ultralytics training pipeline is built around `BaseTrainer` and task-specific trainers like `DetectionTrainer`, which handle the training loop, validation, checkpointing, and logging. To change behavior that no [training argument](../usage/cfg.md#train-settings) exposes, subclass the trainer for your model's task, override one method, and pass the class to `model.train(trainer=...)`. Check the arguments first: class weighting (`cls_pw`), layer freezing (`freeze`), loss gains (`box`, `cls`, `dfl`), and the optimizer (`optimizer`, `lr0`) need no subclass. The [Advanced Customization](../usage/engine.md) page explains the `BaseTrainer` architecture, and the [`BaseTrainer` reference](../reference/engine/trainer.md) lists every method you can override.

This guide walks through eight common customizations of Ultralytics YOLO and RT-DETR training:

1. [Logging custom metrics (F1 score)](#logging-custom-metrics) at the end of each [epoch](https://www.ultralytics.com/glossary/epoch)
2. [Adding class weights](#adding-class-weights) to handle class imbalance
3. [Saving the best model](#saving-the-best-model-by-custom-metric) based on a different metric
4. [Freezing the backbone](#freezing-and-unfreezing-the-backbone) for the first N epochs, then unfreezing
5. [Specifying per-layer learning rates](#per-layer-learning-rates)
6. [Synchronizing BatchNorm across GPUs](#synchronized-batchnorm-for-multi-gpu-training) for multi-GPU training
7. [Configuring gradient clipping](#configurable-gradient-clipping) for stability tuning
8. [Training with partial class annotations](#training-with-partial-class-annotations) when datasets cover different classes

## How Custom Trainers Work

The Ultralytics `YOLO` model class accepts a `trainer` parameter in the `train()` method. This allows you to pass your own trainer class that extends the default behavior:

```python
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer


class CustomTrainer(DetectionTrainer):
    """A custom trainer that extends DetectionTrainer with additional functionality."""

    # Add your customizations here


model = YOLO("yolo26n.pt")
model.train(data="coco8.yaml", epochs=10, trainer=CustomTrainer)
```

Pass the class, not an instance; `train()` builds the trainer itself. Your custom trainer inherits all functionality from `DetectionTrainer`, so you only need to override the specific methods you want to customize.

Subclass the trainer your model trains with by default: `DetectionTrainer` for YOLO detection models, and `SegmentationTrainer`, `SemanticSegmentationTrainer`, `DepthTrainer`, `ClassificationTrainer`, `PoseTrainer`, or `OBBTrainer` from `ultralytics.models.yolo.<task>` for the other tasks; RT-DETR, YOLO-World, and YOLOE models use `RTDETRTrainer`, `WorldTrainer`, and `YOLOETrainer` (`YOLOESegTrainer` for YOLOE segmentation). A `DetectionTrainer` subclass passed to a `yolo26n-seg.pt` model trains without the mask loss and then fails at the first validation with `AttributeError`; with a `yolo26n-cls.pt` model it stops with `No labels found`.

## Logging Custom Metrics

The [validation](../modes/val.md) step computes [precision](https://www.ultralytics.com/glossary/precision), [recall](https://www.ultralytics.com/glossary/recall), and [mAP](https://www.ultralytics.com/glossary/mean-average-precision-map). If you need additional metrics like per-class [F1 score](https://www.ultralytics.com/glossary/f1-score), override `validate()`:

```python
import numpy as np

from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import LOGGER


class MetricsTrainer(DetectionTrainer):
    """Custom trainer that computes and logs F1 score at the end of each epoch."""

    def validate(self):
        """Run validation and compute per-class F1 scores."""
        metrics, fitness = super().validate()
        if metrics is None:
            return metrics, fitness

        if hasattr(self.validator, "metrics") and hasattr(self.validator.metrics, "box"):
            box = self.validator.metrics.box
            f1_per_class = box.f1
            class_indices = box.ap_class_index
            names = self.validator.names

            mean_f1 = float(np.mean(f1_per_class)) if len(f1_per_class) else 0.0

            LOGGER.info(f"Mean F1 Score: {mean_f1:.4f}")
            per_class_str = [f"{names[i]}: {f1_per_class[j]:.3f}" for j, i in enumerate(class_indices)]
            LOGGER.info(f"Per-class F1: {per_class_str}")

        return metrics, fitness


model = YOLO("yolo26n.pt")
model.train(data="coco8.yaml", epochs=5, trainer=MetricsTrainer)
```

This logs the mean F1 score across all classes represented in validation and a per-class breakdown after each epoch's validation; the final evaluation of `best.pt` does not call `validate()` and logs no F1. The same override works for segment, pose, and OBB trainers, where `metrics.box` holds the box F1 and `metrics.seg` or `metrics.pose` the mask or keypoint metrics.

!!! note "Available Metrics"

    The validator provides access to many metrics through `self.validator.metrics.box`:

    | Attribute       | Description                                                             |
    | --------------- | ----------------------------------------------------------------------- |
    | `f1`            | F1 score per class                                                      |
    | `image_metrics` | Per-image metrics dictionary with precision, recall, F1, TP, FP, and FN |
    | `p`             | Precision per class                                                     |
    | `r`             | Recall per class                                                        |
    | `ap50`          | AP at IoU 0.5 per class                                                 |
    | `ap`            | AP at IoU 0.5:0.95 per class                                            |
    | `mp`, `mr`      | Mean precision and recall                                               |
    | `map50`, `map`  | Mean AP metrics                                                         |

## Adding Class Weights

Setting `cls_pw` above `0` already applies [frequency-based class weights](../modes/train.md#how-do-i-train-a-model-on-an-imbalanced-dataset) to the classification loss. Override `compute_class_weights()` only when you need hand-picked ratios:

```python
import numpy as np

from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer


class WeightedTrainer(DetectionTrainer):
    """Detection trainer with hand-picked class-weight ratios."""

    def compute_class_weights(self, class_counts):
        """Return custom per-class weights that the detection loss applies."""
        weights = np.ones_like(class_counts)
        weights[0] = 2.0
        weights[1] = 3.0
        return weights


model = YOLO("yolo26n.pt")
model.train(data="coco8.yaml", epochs=10, cls_pw=1.0, trainer=WeightedTrainer)
```

`set_class_weights()` normalizes these values to a mean of 1.0, logs them as `Class weights:`, and stores them on the model, where the existing loss applies them. The override runs only with `cls_pw` above `0` (the default `0.0` skips class weighting) and is never called by the RT-DETR, YOLO-World, and YOLOE trainers. The indices above require a dataset with at least two classes.

## Training with Partial Class Annotations

When merging detection datasets with different class coverage, unannotated classes in an image act as false negatives under standard binary cross-entropy. A custom `DetectionTrainer` can attach an image-level boolean class coverage mask and mask out unknown negative targets while keeping classification loss for covered classes and assigned positives.

The external [yolo-annotation-coverage repository](https://github.com/adventcavalier/yolo-annotation-coverage) provides a complete `CoverageTrainer` example, unit tests, and a reproducible 3-seed benchmark training `yolo26n` from random initialization on 8,726 LVIS v1 training images with natural federated class gaps and evaluating on all 5,000 exhaustively annotated COCO `val2017` images (`person`, `chair`, `cup`, `bottle`), improving paired COCO mAP<sub>50-95</sub> across all three seeds (+3.92 ± 0.35 pp at epoch 100 and +2.14 ± 0.39 pp at `best.pt`). The implementation adapts Chapter 3 of Jonathan Hart's [_Machine Learning for Digital Appraisal of Book Conditions_](https://proquest.com/docview/3419190957) and targets whole-class gaps per image rather than missing instances within an annotated class.

## Saving the Best Model by Custom Metric

The trainer saves `best.pt` based on fitness, which for detection defaults to mAP<sub>50-95</sub> (weights `[0.0, 0.0, 0.0, 1.0]` for [P, R, mAP<sub>50</sub>, mAP<sub>50-95</sub>]). To use a different metric (like mAP<sub>50</sub> or recall), override `validate()` and return your chosen metric as the fitness value. The built-in `save_model()` will then use it automatically:

```python
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer


class CustomSaveTrainer(DetectionTrainer):
    """Trainer that saves the best model based on mAP50 instead of default fitness."""

    def validate(self):
        """Override fitness to use mAP50 for best model selection."""
        previous_best = self.best_fitness
        metrics, fitness = super().validate()
        if metrics is None:
            return metrics, fitness
        fitness = metrics["metrics/mAP50(B)"]
        self.best_fitness = fitness if previous_best is None else max(previous_best, fitness)
        return metrics, fitness


model = YOLO("yolo26n.pt")
model.train(data="coco8.yaml", epochs=20, trainer=CustomSaveTrainer)
```

`BaseTrainer.validate()` updates `best_fitness` using the default metric, so capture its previous value before calling it. [Early stopping](../modes/train.md#train-settings) (`patience`) follows the returned fitness too. For detection, the other keys are `metrics/precision(B)`, `metrics/recall(B)`, and `metrics/mAP50-95(B)`; segment and pose runs add `(M)` and `(P)` keys.

## Freezing and Unfreezing the Backbone

[Transfer learning](https://www.ultralytics.com/glossary/transfer-learning) workflows often benefit from freezing the pretrained [backbone](https://www.ultralytics.com/glossary/backbone) for the first N epochs, allowing the detection head to adapt before [fine-tuning](https://www.ultralytics.com/glossary/fine-tuning) the entire network. Ultralytics provides a `freeze` parameter to freeze layers at the start of training, and you can use a [callback](../usage/callbacks.md) to unfreeze them after N epochs:

```python
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import LOGGER

FREEZE_EPOCHS = 5


def unfreeze_backbone(trainer):
    """Callback to unfreeze the user-requested layers after FREEZE_EPOCHS."""
    if trainer.epoch == FREEZE_EPOCHS:
        user_freeze = [x for x in trainer.freeze_layer_names if x not in {".dfl", "teacher_model."}]
        LOGGER.info(f"Epoch {trainer.epoch}: Unfreezing requested layers for fine-tuning")
        for name, param in trainer.model.named_parameters():
            if (
                not param.requires_grad
                and ".dfl" not in name
                and "teacher_model." not in name
                and any(x in name for x in user_freeze)
            ):
                param.requires_grad = True
                LOGGER.info(f"  Unfroze: {name}")
        trainer.freeze_layer_names = [x for x in trainer.freeze_layer_names if x not in user_freeze]


class FreezingTrainer(DetectionTrainer):
    """Trainer with backbone freezing for first N epochs."""

    def __init__(self, *args, **kwargs):
        """Initialize and register the unfreeze callback."""
        super().__init__(*args, **kwargs)
        self.add_callback("on_train_epoch_start", unfreeze_backbone)


model = YOLO("yolo26n.pt")
model.train(data="coco8.yaml", epochs=20, freeze=10, trainer=FreezingTrainer)
```

`freeze=10` freezes layers 0-9 at training start; see [Freezing Layers](finetuning-guide.md#freezing-layers) for the YOLO26 backbone depth and the other `freeze` forms. The [`on_train_epoch_start`](../usage/callbacks.md#trainer-callbacks) callback fires at the beginning of each epoch and, once `FREEZE_EPOCHS` have passed, unfreezes the requested layers and returns their BatchNorm layers to training mode. A run resumed after that epoch never reaches the check and keeps the layers frozen. Layers the trainer always freezes stay frozen: `.dfl` on heads with `reg_max > 1` and the teacher in [knowledge distillation](knowledge-distillation.md).

The callback works on a single GPU only. With multiple GPUs, DistributedDataParallel is built while the layers are still frozen, so the gradients of the unfrozen layers are not synchronized and each GPU's copy of the model drifts apart. For multi-GPU training, run the two phases as separate `train()` calls, as in [Two-Stage Fine-Tuning](finetuning-guide.md#two-stage-fine-tuning).

## Per-Layer Learning Rates

Different parts of the network can benefit from different [learning rates](https://www.ultralytics.com/glossary/learning-rate). A common strategy is to use a lower learning rate for the pretrained backbone to preserve learned features, while allowing the detection head to adapt more quickly with a higher rate:

```python
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import LOGGER
from ultralytics.utils.torch_utils import unwrap_model


class PerLayerLRTrainer(DetectionTrainer):
    """Trainer with different learning rates for backbone and head."""

    backbone_lr_ratio = 0.1

    def build_optimizer(self, model, name="auto", lr=0.001, momentum=0.9, decay=1e-5, iterations=1e5):
        """Reuse the trainer optimizer and lower its backbone parameter-group rates."""
        optimizer = super().build_optimizer(model, name, lr, momentum, decay, iterations)
        unwrapped = unwrap_model(model)
        backbone_len = len(unwrapped.yaml["backbone"])
        backbone = {
            id(p)
            for name, p in unwrapped.named_parameters()
            if any(name.startswith(f"model.{i}.") for i in range(backbone_len))
        }

        groups = []
        for group in optimizer.param_groups:
            head_params = [p for p in group["params"] if id(p) not in backbone]
            backbone_params = [p for p in group["params"] if id(p) in backbone]
            if head_params:
                groups.append({**group, "params": head_params})
            if backbone_params:
                groups.append({**group, "params": backbone_params, "lr": group["lr"] * self.backbone_lr_ratio})
        optimizer.param_groups = groups

        LOGGER.info(f"PerLayerLR: {len(backbone)} backbone params at {self.backbone_lr_ratio}x the head rate")
        return optimizer


model = YOLO("yolo26n.pt")
model.train(data="coco8.yaml", epochs=20, trainer=PerLayerLRTrainer)
```

For RT-DETR, use the same override with `RTDETRTrainer` as the parent and load the checkpoint with `RTDETR("rtdetr-l.pt")`.

In both variants the checkpoint stores the split parameter groups, so [resume](../modes/train.md#resuming-interrupted-trainings) the run with the same trainer, `YOLO("path/to/last.pt").train(resume=True, trainer=PerLayerLRTrainer)`; resuming without it raises `ValueError: loaded state dict has a different number of parameter groups`.

## Synchronized BatchNorm for Multi-GPU Training

When [training on multiple GPUs](https://www.ultralytics.com/glossary/distributed-training) with DistributedDataParallel, the default `BatchNorm2d` layers compute statistics independently on each GPU. For RT-DETR fine-tuning and other recipes that use small per-GPU batch sizes, per-GPU batch statistics can be noisy. PyTorch's `SyncBatchNorm` synchronizes mean and variance across all ranks for a single global batch statistic, at the cost of inter-GPU communication in every BatchNorm layer.

The conversion has to happen after the model is on the GPU but before DDP wraps it. The cleanest hook for this is `set_model_attributes()`, which `BaseTrainer` calls in exactly that window:

```python
from torch import nn

from ultralytics import RTDETR
from ultralytics.models.rtdetr.train import RTDETRTrainer


class SyncBNTrainer(RTDETRTrainer):
    """RT-DETR trainer that converts BatchNorm to SyncBatchNorm for multi-GPU training."""

    def set_model_attributes(self):
        """Run the parent setup, then convert BN to SyncBatchNorm when training on multiple GPUs."""
        super().set_model_attributes()
        if self.world_size > 1:
            self.model = nn.SyncBatchNorm.convert_sync_batchnorm(self.model)


model = RTDETR("rtdetr-l.pt")
model.train(data="coco8.yaml", epochs=20, device=[0, 1], trainer=SyncBNTrainer)
```

The `world_size > 1` guard ensures the trainer is safe to use in single-GPU runs as well; on a single GPU the conversion is skipped and training proceeds with regular `BatchNorm2d`. The same pattern works for YOLO by switching the parent class to `DetectionTrainer`. The saved RT-DETR checkpoint keeps the `SyncBatchNorm` layers and loads for prediction and validation on a single GPU or CPU.

## Configurable Gradient Clipping

The default trainer clips the total gradient norm to `max_norm=10.0` in `optimizer_step()`, and this limit is active on nearly every step: training on COCO128 at the default `batch=16` with Ultralytics 8.4.244, the unclipped norm ran 120-300 for YOLO26n, whose detection loss is multiplied by the batch size, and 48-106 for RT-DETR-l. The [original RT-DETR recipe](https://github.com/lyuwenyu/RT-DETR/blob/main/rtdetr_pytorch/configs/rtdetr/include/optimizer.yml) clips at `0.1`, about 800 times below the RT-DETR-l median, so measure the norm on your own run before choosing a value. To override the clip value, subclass the trainer and override `optimizer_step()`:

```python
import torch

from ultralytics import RTDETR
from ultralytics.models.rtdetr.train import RTDETRTrainer
from ultralytics.utils.torch_utils import TORCH_2_0


class CustomClipTrainer(RTDETRTrainer):
    """RT-DETR trainer with configurable gradient clipping."""

    clip_grad_norm = 0.1  # max gradient norm; set to 0 to disable clipping

    def optimizer_step(self):
        """Run an optimizer step with a configurable gradient-norm clip."""
        self.scaler.unscale_(self.optimizer)
        if self.clip_grad_norm > 0:
            kwargs = {"foreach": False} if self.device.type == "npu" and TORCH_2_0 else {}
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.clip_grad_norm, **kwargs)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad()
        if self.ema:
            self.ema.update(self.model)


model = RTDETR("rtdetr-l.pt")
model.train(data="coco8.yaml", epochs=20, trainer=CustomClipTrainer)
```

The same trainer works for YOLO by switching the parent class to `DetectionTrainer` (`from ultralytics.models.yolo.detect import DetectionTrainer`) and loading a YOLO checkpoint with `YOLO("yolo26n.pt")`. The `optimizer_step` body is unchanged.

## FAQ

### Does a custom trainer work with multi-GPU training?

Yes, a custom trainer works with Ultralytics YOLO multi-GPU training: with `device=[0, 1]`, the trainer class is sent to each DistributedDataParallel worker with `cloudpickle`, so a class defined in the training script needs no separate module. Each worker builds the trainer again from the class and the callbacks already registered, so a callback added in `__init__` is registered twice in every worker and must be safe to run twice, as `unfreeze_backbone` is, though [unfreezing the backbone](#freezing-and-unfreezing-the-backbone) needs a single GPU.

### Do I need the custom trainer to use the trained weights?

No, an Ultralytics YOLO checkpoint stores the model and its training arguments (and, until training finishes, the optimizer state), not the trainer class, so `YOLO("runs/detect/train/weights/best.pt")` predicts and validates in any script without it. The exception is a `get_model()` override that returns your own model class: that class must be importable when the checkpoint is loaded. To resume an interrupted run, pass the same trainer again, as [Per-Layer Learning Rates](#per-layer-learning-rates) shows.
