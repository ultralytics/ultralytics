---
title: Image classification with YOLO26 in Python and the CLI
comments: true
description: Image classification with Ultralytics YOLO26. Explore ImageNet-pretrained models, then train, validate, predict, and export classifiers in Python or CLI.
keywords: YOLO26, image classification, AI, machine learning, pretrained models, ImageNet, model export, predict, train, validate
model_name: yolo26n-cls
---

# Image Classification with Ultralytics YOLO {#image-classification}

<img width="1024" src="https://cdn.ul.run/i/1ff17b7d9d07996856499011f44e8a54.avif" alt="Ultralytics YOLO image classification of leaves as healthy, rust, or powdery mildew">

An [image classifier](https://academy.ultralytics.com/courses/beyond-detection/train-an-image-classifier) assigns probabilities to the whole image. Use it for a single leaf or a cropped product. To label several objects in one photo, [detect](detect.md) and crop them first, or train a [multi-label classifier](#multi-label-classification) if you only need to know what is present.

```bash
yolo predict model=yolo26n-cls.pt source=https://ultralytics.com/images/bus.jpg
```

[Compare models](#models), [train on your data](#train), [read Python predictions](#predict), or [export weights](#export).

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/5BO0Il_YYAg"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> Explore Ultralytics YOLO Tasks: Image Classification using Ultralytics Platform
</p>

!!! tip

    YOLO26 Classify models use the `-cls` suffix, e.g., `yolo26n-cls.pt`, and are pretrained on [ImageNet](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/ImageNet.yaml).

## Models

The classifiers below use [ImageNet](../datasets/classify/imagenet.md) weights. When [comparing classifiers](https://www.ultralytics.com/blog/best-image-classification-models), measure [accuracy](https://www.ultralytics.com/glossary/accuracy) and latency at the resolution you plan to use.

[Models](https://github.com/ultralytics/ultralytics/tree/main/ultralytics/cfg/models) download automatically from the latest Ultralytics [release](https://github.com/ultralytics/assets/releases) on first use.

{% include "macros/yolo-cls-perf.md" %}

- **Top-1** and **top-5** accuracy measure how often the correct class ranks first or among the first five predictions on the [ImageNet](https://www.image-net.org/) validation set. <br>Reproduce with `yolo classify val data=path/to/ImageNet device=0`
- Latency is the average time per image. The ± value shows how much it varies between runs (one standard deviation, 1σ). We timed single images after warmup on 8 EPYC 9655 cores (ONNX Runtime 1.32 FP32) and an RTX PRO 6000 (TensorRT 11.5 FP16), excluding preprocessing and external postprocessing.
- **Params** and **FLOPs** values are for the fused model after `model.fuse()`, which merges Conv and BatchNorm layers. Pretrained checkpoints retain the full training architecture and may show higher counts.

See the [unreleased YOLO27 preview](../models/yolo27.md#performance-metrics) for preliminary classification speed and model sizes.

## Train

[Train](../usage/cfg.md#train-settings) a [YOLO26n-cls](https://platform.ultralytics.com/ultralytics/yolo26/yolo26n-cls) model on the [MNIST160](../datasets/classify/mnist.md) dataset for 100 [epochs](https://www.ultralytics.com/glossary/epoch) at image size 64. Put each image in its class folder under the appropriate split. Check that the crop used for training keeps the part of the image that identifies the class.

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n-cls.pt")

        # Train the model
        results = model.train(data="mnist160", epochs=100, imgsz=64)
        ```

    === "CLI"

        ```bash
        yolo classify train data=mnist160 model=yolo26n-cls.pt epochs=100 imgsz=64
        ```

To [train from scratch](../modes/train.md#prepare-a-training-run), replace `yolo26n-cls.pt` with `yolo26n-cls.yaml`. Classification models can also be trained with [Ultralytics Platform cloud training](../platform/train/cloud-training.md).

### Dataset format

YOLO classification dataset format can be found in detail in the [Dataset Guide](../datasets/classify/index.md). Classification datasets can also be managed and labeled with [Ultralytics Platform annotation tools](../platform/data/annotation.md).

### Multi-label classification

A multi-label classifier scores every class on its own, so one image can have several labels, one, or none. Use it to check, for example, whether a worker wears a helmet, gloves, and a vest when you don't need to know where each item is.

Pass a [detection dataset](../datasets/detect/index.md) YAML as `data` instead of a directory of class folders. An image's labels are the classes in its label file, and the box coordinates are ignored. If your images have tags but no boxes, see [multi-label datasets](../datasets/classify/index.md#multi-label-datasets).

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n-cls.pt")

        # Train on a detection dataset YAML
        model.train(data="construction-ppe.yaml", epochs=100, imgsz=224)

        # Validate the model
        metrics = model.val()
        metrics.map  # mean of the average precision of each class

        # List every class that scores above 0.5
        result = model("https://ultralytics.com/images/bus.jpg")[0]
        labels = [result.names[i] for i in (result.probs.data > 0.5).nonzero().flatten().tolist()]
        ```

    === "CLI"

        ```bash
        yolo classify train data=construction-ppe.yaml model=yolo26n-cls.pt epochs=100 imgsz=224
        ```

- `result.probs.data` holds one score from 0 to 1 for each class. The scores are independent and don't add up to 1, so [choose a threshold for each label](https://www.ultralytics.com/blog/multi-label-image-classification) on your own validation images.
- `result.probs.top5`, printed results, `summary()`, `save_txt()`, and `plot()` cover only the five highest scores.
- Validation reports [mAP](https://www.ultralytics.com/glossary/mean-average-precision-map) instead of top-1 and top-5 accuracy, and draws no confusion matrix, because a matrix counts one class per image.
- The trained weights remember that they are multi-label, so prediction and [export](#export) need no extra argument, and exported models return the same independent scores.
- Validation and prediction see the center square of each image, as for every classifier here. If labeled items sit near the edges of wide photos, pad the photos to a square first.

### Custom transforms

Ultralytics YOLO classification uses [`torchvision.transforms.RandomResizedCrop`](https://docs.pytorch.org/vision/stable/generated/torchvision.transforms.RandomResizedCrop.html) for training and [`torchvision.transforms.CenterCrop`](https://docs.pytorch.org/vision/stable/generated/torchvision.transforms.CenterCrop.html) for validation and inference.
These cropping-based transforms assume square inputs and can crop out important regions of images with extreme aspect ratios. To keep the whole image without stretching it, replace the crops with the existing [`ClassifyLetterBox`](../reference/data/augment.md#ultralytics.data.augment.ClassifyLetterBox) transform, which resizes each image to fit within `imgsz` × `imgsz` and pads the remaining area while preserving its aspect ratio. Use it in the PIL-based torchvision pipeline through a custom `ClassificationDataset`, `ClassificationTrainer`, and `ClassificationValidator`:

```python
import numpy as np
import torch
import torchvision.transforms as T

from ultralytics import YOLO
from ultralytics.data.augment import ClassifyLetterBox
from ultralytics.data.dataset import ClassificationDataset
from ultralytics.models.yolo.classify import ClassificationTrainer, ClassificationValidator


class CustomizedDataset(ClassificationDataset):
    """A customized dataset class for image classification with enhanced data augmentation transforms."""

    def __init__(self, root: str, args, augment: bool = False, prefix: str = "", names=None, data=None):
        """Initialize a customized classification dataset with enhanced data augmentation transforms."""
        super().__init__(root, args, augment, prefix, names, data)
        letterbox = T.Compose([np.asarray, ClassifyLetterBox(args.imgsz), T.ToPILImage()])

        # Add your custom training transforms here
        train_transforms = T.Compose(
            [
                letterbox,
                T.RandomHorizontalFlip(p=args.fliplr),
                T.RandomVerticalFlip(p=args.flipud),
                T.RandAugment(interpolation=T.InterpolationMode.BILINEAR),
                T.ColorJitter(brightness=args.hsv_v, contrast=args.hsv_v, saturation=args.hsv_s, hue=args.hsv_h),
                T.ToTensor(),
                T.Normalize(mean=torch.tensor(0), std=torch.tensor(1)),
                T.RandomErasing(p=args.erasing, inplace=True),
            ]
        )

        # Add your custom validation transforms here
        val_transforms = T.Compose(
            [
                letterbox,
                T.ToTensor(),
                T.Normalize(mean=torch.tensor(0), std=torch.tensor(1)),
            ]
        )
        self.torch_transforms = train_transforms if augment else val_transforms


class CustomizedTrainer(ClassificationTrainer):
    """A customized trainer class for YOLO classification models with enhanced dataset handling."""

    def build_dataset(self, img_path: str, mode: str = "train", batch=None):
        """Build a customized dataset for classification training and the validation during training."""
        return CustomizedDataset(
            root=img_path,
            args=self.args,
            augment=mode == "train",
            prefix="train" if mode == "train" else self.args.split,
            names=self.data["names"],
            data=self.data,
        )


class CustomizedValidator(ClassificationValidator):
    """A customized validator class for YOLO classification models with enhanced dataset handling."""

    def build_dataset(self, img_path: str):
        """Build a customized dataset for classification standalone validation (no augmentation)."""
        return CustomizedDataset(
            root=img_path, args=self.args, prefix=self.args.split, names=self.names, data=self.data
        )


model = YOLO("yolo26n-cls.pt")
model.train(data="imagenet", trainer=CustomizedTrainer, epochs=10, imgsz=224, batch=64)
model.val(data="imagenet", validator=CustomizedValidator, imgsz=224, batch=64)
```

## Val

Top-1 accuracy measures how often the first choice is correct. Top-5 counts an image as correct if its label appears among the five highest scores. Check the class mapping before comparing a custom classifier with pretrained weights. This example uses `imagenet10`. For your own model, replace `yolo26n-cls.pt` with the path to [`best.pt`](../modes/train.md#where-training-results-are-saved) in Val, Predict, and Export. Validate with the dataset you trained on.

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n-cls.pt")

        # Validate the model
        metrics = model.val(data="imagenet10")
        metrics.top1  # top1 accuracy
        metrics.top5  # top5 accuracy
        ```

    === "CLI"

        ```bash
        yolo classify val model=yolo26n-cls.pt data=imagenet10
        ```

!!! tip

    A model trained with [custom transforms](#custom-transforms) needs the matching `ClassificationValidator` passed to `val()`, otherwise validation crops where training resized.

## Predict

Use `result.names[result.probs.top1]` to look up the predicted label. Inspect `result.probs.top5` when several classes look similar.

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n-cls.pt")

        # Predict with the model
        results = model("https://ultralytics.com/images/bus.jpg")  # predict on an image

        # Access the results
        for result in results:
            top1 = result.probs.top1  # top predicted class ID
            top1_conf = result.probs.top1conf  # top prediction confidence
            top1_name = result.names[top1]  # top predicted class name
        ```

    === "CLI"

        ```bash
        yolo classify predict model=yolo26n-cls.pt source='https://ultralytics.com/images/bus.jpg'
        ```

See full `predict` mode details in the [Predict](../modes/predict.md) page.

### Results Output

[Image classification](https://www.ultralytics.com/glossary/image-classification) returns one `Results` object per image. The primary prediction field is `result.probs`, which
contains the class probability vector and helpers for top predictions.

| Attribute               | Type            | Shape   | Description            |
| ----------------------- | --------------- | ------- | ---------------------- |
| `result.probs`          | `Probs`         | `(C,)`  | Class probabilities.   |
| `result.probs.data`     | `torch.float32` | `(C,)`  | Probability per class. |
| `result.probs.top1`     | `int`           | `()`    | Top class ID.          |
| `result.probs.top1conf` | `torch.float32` | `()`    | Top confidence.        |
| `result.probs.top5`     | `list[int]`     | `(<=5)` | Top-5 class IDs.       |

For task-specific `Results` fields across every task, see the [Predict Results by Task](../modes/predict.md#results-by-task) section.

## Export

Export `yolo26n-cls.pt` to ONNX, then run a comparison against the original checkpoint. Check that the runtime applies the same resize, crop, and normalization steps and uses the same class order.

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n-cls.pt")

        # Export the model
        model.export(format="onnx")
        ```

    === "CLI"

        ```bash
        yolo export model=yolo26n-cls.pt format=onnx
        ```

Available YOLO26-cls export formats are in the table below. You can export to any format using the `format` argument, e.g., `format='onnx'` or `format='engine'`. You can predict or validate directly on exported models, e.g., `yolo predict model=yolo26n-cls.onnx`. Usage examples are shown for your model after export completes.

{% include "macros/export-table.md" %}

See full `export` details in the [Export](../modes/export.md) page.

## FAQ

### Can I assign several labels to one image?

Yes. Train a [multi-label classifier](#multi-label-classification) by passing a detection dataset YAML as `data`, and it scores every class independently. If you need to locate or count several products in a photo, use [object detection](detect.md). To distinguish similar variants, classify the individual crops.

### How do I train a YOLO26 model for image classification?

To train a YOLO26 model, you can use either Python or CLI commands. For example, to train a `yolo26n-cls` model on the MNIST160 dataset for 100 epochs at an image size of 64:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a model
        model = YOLO("yolo26n-cls.pt")  # load a pretrained model (recommended for training)

        # Train the model
        results = model.train(data="mnist160", epochs=100, imgsz=64)
        ```

    === "CLI"

        ```bash
        yolo classify train data=mnist160 model=yolo26n-cls.pt epochs=100 imgsz=64
        ```

For more configuration options, visit the [Configuration](../usage/cfg.md) page.

### Where can I find pretrained YOLO26 classification models?

You can browse, test, and download pretrained YOLO26 classification models on [Ultralytics Platform](https://platform.ultralytics.com/ultralytics/yolo26). Models like `yolo26n-cls.pt`, `yolo26s-cls.pt`, and `yolo26m-cls.pt` are pretrained on the [ImageNet](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/ImageNet.yaml) dataset and download automatically on first use.

### How do I validate a trained YOLO26 classification model?

To validate a trained model's accuracy on a dataset like MNIST160, you can use the following Python or CLI commands:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a model
        model = YOLO("path/to/best.pt")  # load the trained model

        # Validate the model
        metrics = model.val()  # no arguments needed, uses the dataset and settings from training
        metrics.top1  # top1 accuracy
        metrics.top5  # top5 accuracy
        ```

    === "CLI"

        ```bash
        yolo classify val model=path/to/best.pt data=mnist160 # validate the trained model
        ```

For more information, visit the [Validate](#val) section.

### How can I export a trained YOLO26 model to different formats?

You can export a trained YOLO26 model to various formats using Python or CLI commands. For instance, to export a model to ONNX format:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a model
        model = YOLO("yolo26n-cls.pt")  # load the trained model

        # Export the model to ONNX
        model.export(format="onnx")
        ```

    === "CLI"

        ```bash
        yolo export model=yolo26n-cls.pt format=onnx # export the trained model to ONNX format
        ```

For detailed export options, refer to the [Export](../modes/export.md) page.

### Can I use a YOLO26 classifier in a commercial application?

Yes, with the right license. YOLO26 classification models are available under AGPL-3.0 and the Ultralytics Enterprise License, and classifiers you train on your own data are AGPL-3.0 by default. If you use a classifier in a commercial application or an internal tool and keep the project closed-source, you need an Ultralytics Enterprise License. This applies unless you hold rights to use Ultralytics YOLO under a separate agreement with Ultralytics or one of its authorized licensees. The AGPL-3.0 route means open-sourcing your entire project under AGPL-3.0. The [license checker for image classification](https://www.ultralytics.com/license#license-qualification-survey) recommends a license for your use case in a few questions.
