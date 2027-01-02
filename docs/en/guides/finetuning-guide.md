---
title: Fine-Tune YOLO on Custom Data
comments: true
description: Fine-tune YOLO26 on custom data with pretrained weights. Covers transfer learning, layer freezing, optimizers, two-stage training, forgetting, and low mAP.
keywords: fine-tune YOLO, finetune YOLO custom dataset, YOLO transfer learning, YOLO26 fine-tuning, freeze layers YOLO, pretrained YOLO custom data, YOLO training from scratch vs fine-tuning, catastrophic forgetting YOLO, fine-tune one class YOLO, add new class to trained YOLO model, two-stage fine-tuning, YOLO optimizer selection, fine-tune object detection model, custom object detection training, YOLO freeze backbone, how to finetune YOLO26
---

# How to Fine-Tune YOLO on a Custom Dataset

[Fine-tuning](https://www.ultralytics.com/glossary/fine-tuning) adapts a pretrained model to recognize new classes by starting from learned weights rather than random initialization. Instead of training from scratch for hundreds of epochs, fine-tuning reuses pretrained [COCO](../datasets/detect/coco.md) features and converges on custom data in a fraction of the time.

This guide covers fine-tuning [YOLO26](../models/yolo26.md) on custom datasets, from basic usage to advanced techniques like [layer freezing](#freezing-layers) and [two-stage training](#two-stage-fine-tuning).

## Fine-Tuning vs Training from Scratch

A pretrained model has already learned general visual features - edge detection, texture recognition, shape understanding - from millions of images. [Transfer learning](https://www.ultralytics.com/glossary/transfer-learning) through fine-tuning reuses that knowledge and only teaches the model what the new classes look like, which is why it converges faster and requires less data. Training from scratch discards all of that and forces the model to learn everything from pixel-level patterns up, which demands significantly more resources. See [Model YAML Configuration Guide](model-yaml-config.md) to learn how architecture-only `.yaml` files differ from checkpoints.

|                       | Fine-Tuning                                          | Training from Scratch                                                 |
| --------------------- | ---------------------------------------------------- | --------------------------------------------------------------------- |
| **Starting weights**  | Pretrained on COCO (80 classes)                      | Random initialization                                                 |
| **Command**           | `YOLO("yolo26n.pt")`                                 | `YOLO("yolo26n.yaml")`                                                |
| **Convergence**       | Faster - backbone is already trained                 | Slower - all layers learn from zero                                   |
| **Data requirements** | Lower - pretrained features compensate for less data | Higher - model must learn all features from the dataset alone         |
| **When to use**       | Custom classes with natural images                   | Domains fundamentally different from COCO (medical, satellite, radar) |

!!! tip "Fine-tuning requires no extra code"

    When a `.pt` file is loaded with `YOLO("yolo26n.pt")`, the pretrained weights are stored in the model. Calling `.train(data="custom.yaml")` after that automatically transfers all compatible weights to the new model architecture, reinitializes any layers that don't match (such as the final classification layer when the number of classes differs), and begins training. No manual weight loading, layer manipulation, or custom transfer learning code is required.

### How Pretrained Weight Transfer Works

When a pretrained model is fine-tuned on a dataset with a different number of classes (for example, COCO's 80 classes to 5 custom classes), Ultralytics performs shape-aware weight transfer:

1. **Backbone and neck transfer fully** - these layers extract general visual features and their shapes are independent of the number of classes.
2. **Detection head is partially reinitialized** - only the final convolution of each classification branch (`cv3`, `one2one_cv3`) has a shape tied to the class count (80 vs 5); the branch's hidden layers transfer when both models share a scale. Compatible rows whose class names match are remapped before unmatched rows are initialized. Box regression layers (`cv2`, `one2one_cv2`) in the head have fixed shapes regardless of class count, so they transfer normally.
3. **The vast majority of weights transfer** when changing class count. For example, fine-tuning YOLO26n from COCO (80 classes) onto a 5-class dataset transfers 696 of 708 weight tensors, plus any compatible classification rows matched by name.

For datasets with the same number of classes as the pretrained model (for example, fine-tuning COCO-pretrained weights on another 80-class dataset), 100% of weights transfer including the detection head.

### Transfer Classes with Name Aliases

Ultralytics transfers matching classification-head rows by class name across datasets, ignoring case and surrounding whitespace. When equivalent classes use different names, rename the source checkpoint classes in memory before loading. This preserves pretrained classification weights for shared concepts that would otherwise be treated as unmatched and initialized randomly.

This [Objects365](../datasets/detect/objects365.md) v2-to-COCO example renames the source classes on the loaded checkpoint, which `train()` then passes through as the pretrained weights:

```python
from ultralytics import YOLO

# Source Objects365 v2 name (lowercased) -> target COCO name
ALIASES = {
    "wild bird": "bird",
    "handbag/satchel": "handbag",
    "luggage": "suitcase",
    "bowl/basin": "bowl",
    "orange/tangerine": "orange",
    "monitor/tv": "tv",
    "stuffed toy": "teddy bear",
    "hair dryer": "hair drier",
}

model = YOLO("path/to/yolo26s-objects365.pt")
# Objects365 class names are Title-Cased, so match on the lowercased name
model.model.names = {i: ALIASES.get(name.lower(), name) for i, name in model.model.names.items()}
model.train(data="coco.yaml", epochs=100, imgsz=640)
```

The `cls_remap` setting enables this name-based transfer by default. Training prints `Remapped N/M cls head rows from pretrained weights by class name` when compatible rows are copied; set `cls_remap=False` to disable it.

## Basic Fine-Tuning Example

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n.pt")  # load pretrained model
        model.train(data="custom.yaml", epochs=50, imgsz=640)
        ```

    === "CLI"

        ```bash
        yolo detect train model=yolo26n.pt data=custom.yaml epochs=50 imgsz=640
        ```

### Choosing a Model Size

Larger models have more capacity but also more parameters to update, which can increase the risk of overfitting when training data is limited. Starting with a smaller model ([YOLO26n](https://platform.ultralytics.com/ultralytics/yolo26/yolo26n) or [YOLO26s](https://platform.ultralytics.com/ultralytics/yolo26/yolo26s)) and scaling up only if validation metrics plateau is a practical approach. The optimal [model size](../models/yolo26.md#performance-metrics) depends on the complexity of the task, the number of classes, the diversity of the dataset, and the hardware available for deployment.

## Optimizer and Learning Rate Selection

The default `optimizer=auto` setting selects the optimizer and learning rate based on the number of training iterations, counted as ⌈images / max(`batch`, `nbs`)⌉ × epochs (`nbs` is 64 by default):

- **10,000 iterations or fewer** (small datasets or few epochs): AdamW with lr=0.01/(4 + number of classes), and, in releases after 8.4.272, lowered when a short run accumulates fewer batches per step to reach 400 optimizer steps
- **More than 10,000 iterations** (large datasets): [MuSGD](../reference/optim/muon.md) (a [hybrid Muon+SGD optimizer](https://www.ultralytics.com/blog/how-ultralytics-yolo26-trains-smarter-with-progloss-stal-and-musgd)) with lr=0.01
- **Any length with `quantize=8`** ([quantization-aware training](quantization-aware-training.md)): AdamW with lr=0.000001

For most fine-tuning tasks, the default setting works well without any manual tuning. Consider setting the optimizer explicitly when:

- **Training is unstable** (loss spikes or diverges): set the optimizer explicitly with a lower `lr0`
- **Fine-tuning a large model on a small dataset**: an explicit optimizer with a lower learning rate can help preserve pretrained features

!!! warning "Auto optimizer overrides manual lr0"

    When `optimizer=auto`, the `lr0` value is ignored. To control the learning rate manually, set the optimizer explicitly: `optimizer=SGD lr0=0.005`.

## Freezing Layers

Freezing prevents specific layers from updating during training. This speeds up training and reduces [overfitting](https://www.ultralytics.com/glossary/overfitting) when the dataset is small relative to the model capacity.

The `freeze` parameter accepts either an integer or a list. An integer `freeze=10` freezes the first 10 layers (indices 0-9), which covers most of the YOLO26 backbone. The backbone spans layers 0-10, so `freeze=10` leaves the final C2PSA block (layer 10) trainable; use `freeze=11` to freeze the entire backbone. A list can contain layer indices like `freeze=[0, 3, 5]` for partial backbone freezing, or module name strings like `freeze=["23.cv2", "23.one2one_cv2"]` for fine-grained control over specific branches within a layer (here, both box regression branches of the detection head).

!!! example

    === "Freeze backbone"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n.pt")
        model.train(data="custom.yaml", epochs=50, freeze=10)
        ```

    === "Freeze specific layers"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n.pt")
        model.train(data="custom.yaml", epochs=50, freeze=[0, 1, 2, 3, 4])
        ```

    === "Freeze by module name"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n.pt")

        # Freeze both box regression branches (one-to-many and end-to-end) of the detection head
        model.train(data="custom.yaml", epochs=50, freeze=["23.cv2", "23.one2one_cv2"])
        ```

The right freeze depth depends on how similar the target domain is to the pretrained data and how much training data is available:

| Scenario                      | Recommendation          | Rationale                                                   |
| ----------------------------- | ----------------------- | ----------------------------------------------------------- |
| Large dataset, similar domain | `freeze=None` (default) | Enough data to adapt all layers without overfitting         |
| Small dataset, similar domain | `freeze=10`             | Preserves backbone features, reduces trainable parameters   |
| Very small dataset            | `freeze=23`             | Only the detection head trains, minimizing overfitting risk |
| Domain far from COCO          | `freeze=None`           | Backbone features may not transfer well and need retraining |

Freeze depth can also be treated as a [hyperparameter](hyperparameter-tuning.md) - trying a few values (0, 5, 10) and comparing validation mAP is a practical way to find the best setting for a specific dataset.

## Key Hyperparameters for Fine-Tuning

Fine-tuning generally requires fewer hyperparameter adjustments than training from scratch. The parameters that matter most are:

- **`epochs`**: Fine-tuning converges faster than training from scratch. Start with a moderate value and use `patience` to stop early when validation metrics plateau.
- **`patience`**: The default of 100 is designed for long training runs. Reducing this to 10-20 avoids wasting time on runs that have already converged.
- **`warmup_epochs`**: Warmup eases the learning rate into its scheduled value over the first epochs, so early batches are less likely to disturb pretrained features. Keep it non-zero when fine-tuning, but the full 3-epoch default is not required: the evolutionary search behind the [official YOLO26 COCO fine-tune](yolo26-training-recipe.md#optimizer-and-learning-rate) — a multi-epoch continuation from Objects365 weights — settled on about one epoch for every model size.

The saved `best.pt` and `last.pt` hold an average of the weights over about the last 1/17 of the training updates up to that checkpoint, with the decay capped at 0.9999. There is nothing to set, and it adds no training time. Before Ultralytics 8.4.267, the average covered far fewer updates during the first 10,000, so short runs saved weights with little averaging. In [100-epoch detection fine-tuning](https://github.com/ultralytics/ultralytics/pull/28097) on datasets of up to 1,000 images, the change raised YOLO26s `best.pt` from 40.38 to 40.97 mAP50-95 on average over 10 datasets, and YOLO26n `last.pt` from 45.36 to 45.67 over 35 datasets. The YOLO26n `best.pt` gain was not conclusive, and results on other tasks were mixed.

For the full list of training parameters, see the [training configuration reference](../usage/cfg.md). For behavior the parameters do not expose — per-layer learning rates, gradient clipping, or custom validation metrics — [subclass the trainer](custom-trainer.md).

## Two-Stage Fine-Tuning

Two-stage fine-tuning splits training into two phases. The first stage freezes most of the backbone and trains the rest, allowing the detection layers to adapt to the new classes without disrupting pretrained features. The second stage unfreezes all layers and trains the full model to refine the backbone for the target domain.

This approach is particularly useful when the target domain differs significantly from COCO (medical images, aerial imagery, microscopy), where the backbone may need adaptation but training everything at once causes instability. For automatic unfreezing with a callback-based approach, see [Freezing and Unfreezing the Backbone](custom-trainer.md#freezing-and-unfreezing-the-backbone).

!!! example "Two-stage fine-tuning"

    ```python
    from ultralytics import YOLO

    # Stage 1: freeze most of the backbone
    model = YOLO("yolo26n.pt")
    model.train(data="custom.yaml", epochs=20, freeze=10, name="stage1")

    # Stage 2: unfreeze all layers (model now holds stage 1's best.pt)
    model.train(data="custom.yaml", epochs=30, optimizer="AdamW", lr0=0.001, name="stage2")
    ```

## Fine-Tuning for INT8 Deployment

If your fine-tuned model loses accuracy when you export it to INT8 with ONNX or TensorRT, add one more short stage with `quantize=8`. This [quantization-aware training](quantization-aware-training.md) starts from your `best.pt`, uses the same dataset, and adapts the weights to INT8. Keep the original `best.pt` for every other export format.

## Common Pitfalls

### Model produces no predictions

- **Insufficient training data**: training with very few samples is the most common cause - the model cannot learn or generalize from too little data. Ensure enough diverse examples per class before investigating other causes.
- **Check dataset paths**: invalid image paths raise a dataset error. Individual missing or empty label files are treated as background images and reported during scanning; a training split with no labels raises an error. Check the validation split before training:

    ```bash
    yolo detect val model=yolo26n.pt data=custom.yaml
    ```

- **Lower confidence threshold**: if predictions exist but are filtered out, try `conf=0.1` during inference.
- **Verify class ids**: label ids must be below the number of `names` in `custom.yaml`; images with an id at or above that number are skipped as corrupt.

### Validation mAP plateaus early

- **Add more data**: fine-tuning benefits significantly from additional training data, especially diverse examples with varied angles, lighting, and backgrounds.
- **Check class balance**: underrepresented classes will have low AP. Add more examples or tune `cls_pw` on the validation set.
- **Reduce augmentation**: for very small datasets, heavy augmentation can hurt more than it helps. Try `mosaic=0.5` or `mosaic=0.0`.
- **Increase resolution**: for datasets with small objects, try `imgsz=1280` to preserve detail.

### Performance degrades on original classes after fine-tuning

This is known as [catastrophic forgetting](https://www.ultralytics.com/glossary/catastrophic-forgetting) - the model loses previously learned knowledge when fine-tuned exclusively on new data. Forgetting is mostly unavoidable without including original dataset images alongside new data. To mitigate this:

- **Merge datasets**: include examples of the original classes alongside the new classes during fine-tuning. This is the only reliable way to prevent forgetting; see [Fine-tune one class without losing the others](#fine-tune-one-class-without-losing-the-others).
- **Freeze backbone and neck**: freezing both the backbone and neck so only the detection head trains (`freeze=23` on standard YOLO26 detect, segment, pose, and OBB models, `freeze=29` on the P2 variant and `freeze=31` on the P6 variant) helps for short fine-tuning runs with a very low learning rate, set with an explicit optimizer such as `optimizer="AdamW", lr0=0.0005`. It slows forgetting but does not prevent it.
- **Train for fewer epochs**: the longer the model trains on new data exclusively, the more forgetting increases.

#### Fine-tune one class without losing the others

To improve one class of a trained detect, segment, pose, or OBB model with new images, or to add a class, fine-tune on a dataset that still covers every class:

1. **Keep every class in `data.yaml`.** List all class names in their original order and append any new class at the end. With unchanged names and order, every weight transfers, including the detection head; when a class is appended, [`cls_remap`](#transfer-classes-with-name-aliases) carries the existing classes' head rows over by name.
2. **Label every class in the new images.** A visible object of another class that has no label is trained as background, which teaches the model to ignore that class.
3. **Replay the original data.** Train on the original images, or a labeled sample of every class, next to the new ones. `train` in `data.yaml` accepts a list of image directories.
4. **Validate on every class.** Keep a validation split that covers all classes. The per-class table printed after training, or by `yolo val` on `last.pt` at any point, shows whether a class lost mAP.

!!! example "Fine-tune class 0 of a three-class model"

    === "data.yaml"

        ```yaml
        path: parts # dataset root dir
        train:
            - images/train # original images, all three classes labeled
            - images/train_bolt # new bolt images, every visible class labeled
        val: images/val # all three classes
        names:
            0: bolt
            1: nut
            2: washer
        ```

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("path/to/best.pt")  # your trained three-class model
        model.train(data="data.yaml", epochs=30, imgsz=640)
        ```

    === "CLI"

        ```bash
        yolo detect train model=path/to/best.pt data=data.yaml epochs=30 imgsz=640
        ```

!!! warning "Don't train with `classes=[0]`"

    The `classes` argument drops every label of the other classes from the training images, so their objects are trained as background and the model forgets them. Use it to filter predictions, not to fine-tune one class.

If the original images are gone, fall back to freezing everything but the head, as described above.

## FAQ

### How many images do I need to fine-tune YOLO?

There is no fixed minimum - results depend on the complexity of the task, the number of classes, and how similar the domain is to COCO. More diverse images (varied lighting, angles, backgrounds) matter more than raw quantity. Start with what you have and scale up if validation metrics are insufficient.

### How do I fine-tune YOLO26 on a custom dataset?

Load a pretrained `.pt` file and call `.train()` with the path to a custom `data.yaml`. Ultralytics automatically handles [weight transfer](https://www.ultralytics.com/glossary/transfer-learning), classification layer reinitialization, and optimizer selection. See the [Basic Fine-Tuning](#basic-fine-tuning-example) section for the complete code example.

### Why is my fine-tuned YOLO model not detecting anything?

Check the amount of training data, image paths, label class ids, and the confidence threshold. See [Common Pitfalls](#model-produces-no-predictions) for a full troubleshooting checklist.

### Which YOLO layers should I freeze for fine-tuning?

It depends on the dataset size and domain similarity. For small datasets with a domain similar to COCO, freezing most of the backbone (`freeze=10`) can reduce overfitting. For domains very different from COCO, leaving all layers unfrozen (`freeze=None`) allows the backbone to adapt. See [Freezing Layers](#freezing-layers) for detailed recommendations.

### How do I prevent catastrophic forgetting when fine-tuning YOLO on new classes?

Keep every class name in `data.yaml`, label every class in the new images, and include examples of the original classes in the training data alongside the new ones. If that is not possible, freeze everything but the head and lower `lr0` with an explicit optimizer, which slows forgetting but does not prevent it. See [Fine-tune one class without losing the others](#fine-tune-one-class-without-losing-the-others) for a worked example.
