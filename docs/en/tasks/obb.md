---
title: Oriented bounding box detection with YOLO26 in Python and the CLI
comments: true
description: Oriented bounding box (OBB) detection with Ultralytics YOLO26. Explore DOTAv1-pretrained models, then train, validate, predict, and export OBB models.
keywords: Oriented Bounding Boxes, OBB, Object Detection, YOLO26, Ultralytics, DOTAv1, Model Training, Model Export, AI, Machine Learning
model_name: yolo26n-obb
---

# Oriented Bounding Box Detection with Ultralytics YOLO {#oriented-bounding-boxes-object-detection}

<img width="1024" src="https://cdn.ul.run/i/5358256c7e6abec4c69ca11be99143ba.avif" alt="Ultralytics YOLO oriented bounding box detection of boats in aerial imagery">

An [oriented bounding box](https://www.ultralytics.com/blog/what-is-oriented-bounding-box-obb-detection-a-quick-guide) rotates to fit an object. For ships moored side by side, a rotated box can exclude much of the water and neighboring vessels inside an [axis-aligned box](detect.md). In satellite and drone imagery, [object detection](https://www.ultralytics.com/glossary/object-detection) with rotated boxes can also separate buildings for urban planning, crop rows, solar panels, and wind turbines.

```bash
yolo predict model=yolo26n-obb.pt source=https://ultralytics.com/images/boats.jpg
```

[Compare models](#models), [train on your data](#train), [read Python predictions](#predict), or [export weights](#export).

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/128JhhR2DlM"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> How to Detect & Track Objects with Ultralytics YOLO26 Oriented Bounding Boxes (OBB) | Ship Tracking 🚢
</p>

!!! tip

    YOLO26 OBB models use the `-obb` suffix, e.g., `yolo26n-obb.pt`, and are pretrained on [DOTAv1](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/DOTAv1.yaml).

|                                Ships Detection using OBB                                 |                                Vehicle Detection using OBB                                 |
| :--------------------------------------------------------------------------------------: | :----------------------------------------------------------------------------------------: |
| ![Ships Detection using OBB](https://cdn.ul.run/i/c6591549a27062e19a12e83e6c139728.avif) | ![Vehicle Detection using OBB](https://cdn.ul.run/i/bdc446c744810812060cea58a16d9065.avif) |

## Models

YOLO26 OBB models pretrained on the [DOTAv1](../datasets/obb/dota-v2.md#dota-v10) dataset are shown below.

[Models](https://github.com/ultralytics/ultralytics/tree/main/ultralytics/cfg/models) download automatically from the latest Ultralytics [release](https://github.com/ultralytics/assets/releases) on first use.

!!! note "Licensing and dataset provenance"

    DOTAv1 images and annotations are limited to academic use and prohibit commercial use. Ultralytics interprets those restrictions as applying to the source dataset rather than to pretrained or fine-tuned model weights. Review the [DOTA terms](https://captain-whu.github.io/DOTA/dataset.html) for your intended use.

{% include "macros/yolo-obb-perf.md" %}

- **mAP<sup>test</sup>** values are for single-model multiscale on [DOTAv1](https://captain-whu.github.io/DOTA/index.html) dataset. <br>Prepare [multiscale test tiles](../datasets/obb/dota-v2.md#split-dota-images) with `split_test()` and point the dataset YAML to their output directory. Reproduce with `yolo obb val data=path/to/DOTAv1-split.yaml device=0 split=test nms=False save_json=True` and submit merged results to [DOTA evaluation](https://captain-whu.github.io/DOTA/evaluation.html).
- Latency is the average time per image. The ± value shows how much it varies between runs (one standard deviation, 1σ). We timed single images after warmup on 8 EPYC 9655 cores (ONNX Runtime 1.32 FP32) and an RTX PRO 6000 (TensorRT 11.5 FP16), excluding preprocessing and external postprocessing such as NMS.
- **Params** and **FLOPs** values are for fused models after Conv/BatchNorm folding and removal of the unused detection branch. Pretrained checkpoints retain the full training architecture and may show higher counts.

See the [unreleased YOLO27 preview](../models/yolo27.md#performance-metrics) for preliminary DOTAv1 results.

## Train

[Train](../usage/cfg.md#train-settings) a [YOLO26n-obb](https://platform.ultralytics.com/ultralytics/yolo26/yolo26n-obb) model on the [DOTA8](https://platform.ultralytics.com/ultralytics/datasets/dota8) dataset for 100 [epochs](https://www.ultralytics.com/glossary/epoch) at image size 640. Label each object with four corners in perimeter order. Check that the edges do not cross when you draw the polygon.

!!! note

    An OBB and its 180° rotation are identical, so rotation is defined modulo 180° and the box has no direction. Training labels are canonicalized to a long-edge form: the box width `w` is the longer side, the angle is measured clockwise from the positive x-axis to the orientation of the `w` edge, and it is stored in radians in **`[-π/4, 3π/4)`** (`[-45°, 135°)`). Predictions are not canonicalized, so a predicted box may report the short edge as `w`; see [Results Output](#results-output). The `[0°, 90°)` form is the regularized DOTA-style convention and is not applied at training or inference.

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n-obb.pt")

        # Train the model
        results = model.train(data="dota8.yaml", epochs=100, imgsz=640)
        ```

    === "CLI"

        ```bash
        yolo obb train data=dota8.yaml model=yolo26n-obb.pt epochs=100 imgsz=640
        ```

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/uZ7SymQfqKI"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> How to Train Ultralytics YOLO-OBB (Oriented Bounding Boxes) Models on DOTA Dataset using Ultralytics Platform
</p>

To [train from scratch](../modes/train.md#prepare-a-training-run), replace `yolo26n-obb.pt` with `yolo26n-obb.yaml`. OBB models can also be trained with [Ultralytics Platform cloud training](../platform/train/cloud-training.md).

### Dataset format

OBB dataset format can be found in detail in the [Dataset Guide](../datasets/obb/index.md). The YOLO OBB format designates bounding boxes by their four corner points with coordinates normalized between 0 and 1, following this structure. [Ultralytics Platform annotation](../platform/data/annotation.md) supports OBB labels with a dedicated oriented [bounding box](https://www.ultralytics.com/glossary/bounding-box) drawing tool:

```text
class_index x1 y1 x2 y2 x3 y3 x4 y4
```

Internally, YOLO processes losses and outputs in the `xywhr` format, which represents the bounding box's center point (xy), width, height, and rotation.

## Val

Validate on rotated labels. Use the same Ultralytics version for both runs because the OBB matching metric changed in 8.4.227. This example uses `dota8.yaml`. For your own model, replace `yolo26n-obb.pt` with the path to [`best.pt`](../modes/train.md#where-training-results-are-saved) in Val, Predict, and Export. Validate with the dataset you trained on.

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n-obb.pt")

        # Validate the model
        metrics = model.val(data="dota8.yaml")  # validate on the DOTA8 dataset
        metrics.box.map  # map50-95(B)
        metrics.box.map50  # map50(B)
        metrics.box.map75  # map75(B)
        metrics.box.maps  # mAP50-95(B) per class; classes absent from the val set hold the overall mAP(B)
        metrics.box.ap_class_index  # class indices that were actually evaluated
        metrics.box.image_metrics  # per-image metrics dictionary with precision, recall, F1, TP, FP, and FN
        ```

    === "CLI"

        ```bash
        yolo obb val model=yolo26n-obb.pt data=dota8.yaml
        ```

OBB validation matches predictions to labels by the exact IoU of the two rotated rectangles (polygon IoU), as the DOTA evaluation does. Before Ultralytics 8.4.227 it used ProbIoU, which is lenient on size and offset errors and cannot see the rotation of a square object, so the same weights now score lower: on DOTAv1 val, about 0.04 lower mAP50 and 0.12 to 0.13 lower mAP50-95 for every YOLO26 OBB model. Compare OBB val numbers only between runs on the same side of 8.4.227, and finish or [resume](../modes/train.md#resuming-interrupted-trainings) an OBB training run on the version it started on, because `best.pt` and early stopping follow val mAP50-95. Training itself is unchanged, and the [mAP](https://www.ultralytics.com/glossary/mean-average-precision-map)<sup>test</sup> values in the [Models](#models) table come from the DOTA evaluation server, not from `val`.

## Predict

The sample uses an aerial photo of boats. Read the four corners from `result.obb.xyxyxyxy` or the center, dimensions, and angle in radians from `result.obb.xywhr`.

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n-obb.pt")

        # Predict with the model
        results = model("https://ultralytics.com/images/boats.jpg")  # predict on an image

        # Access the results
        for result in results:
            xywhr = result.obb.xywhr  # center-x, center-y, width, height, angle (radians)
            xyxyxyxy = result.obb.xyxyxyxy  # polygon format with 4-points
            names = [result.names[cls.item()] for cls in result.obb.cls.int()]  # class name of each box
            confs = result.obb.conf  # confidence score of each box
        ```

    === "CLI"

        ```bash
        yolo obb predict model=yolo26n-obb.pt source='https://ultralytics.com/images/boats.jpg'
        ```

See full `predict` mode details in the [Predict](../modes/predict.md) page.

Pass `save_crop=True` to save a rotation-aligned crop of each OBB at its box size, as `ObjectCropper` also does.

### Results Output

Oriented bounding box detection returns one `Results` object per image. The primary prediction field is `result.obb`,
which contains rotated boxes, class IDs, and confidence scores for each detected object.

| Attribute             | Type            | Shape     | Description                              |
| --------------------- | --------------- | --------- | ---------------------------------------- |
| `result.obb`          | `OBB`           | `(N)`     | Oriented boxes.                          |
| `result.obb.data`     | `torch.float32` | `(N,7/8)` | Raw rotated boxes with confidence/class. |
| `result.obb.xywhr`    | `torch.float32` | `(N,5)`   | `xywhr` rotated boxes.                   |
| `result.obb.xyxyxyxy` | `torch.float32` | `(N,4,2)` | Four corner points.                      |
| `result.obb.conf`     | `torch.float32` | `(N,)`    | Confidence scores.                       |

Labels are canonicalized to the long-edge convention but predictions are not. `result.obb.xywhr` may report `w` smaller than `h` with the rotation measured from the short edge, as the pretrained models do for more than half of their boxes on DOTAv1, so the rotations of two parallel objects can differ by 90°. Both forms describe the same rectangle, so `result.obb.xyxyxyxy` is correct either way. When tracking, each track keeps the half-turn form (θ or θ ± π) nearest its previous angle, so track angles do not flip by π between frames and may leave `[-π/4, 3π/4)`. Convert the corners back before comparing rotations or when downstream code needs the long-edge form, keeping in mind that rewriting the box parameters may cyclically shift the corner order:

```python
from ultralytics.utils.ops import xyxyxyxy2xywhr

xywhr = xyxyxyxy2xywhr(result.obb.xyxyxyxy)  # w >= h, rotation in [-pi/4, 3pi/4)
```

For task-specific `Results` fields across every task, see the [Predict Results by Task](../modes/predict.md#results-by-task) section.

## Export

Export `yolo26n-obb.pt` to ONNX, then run a comparison against the original checkpoint. Compare the four corners after rescaling to the original image. Check angle units if the boxes appear rotated incorrectly.

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n-obb.pt")

        # Export the model
        model.export(format="onnx")
        ```

    === "CLI"

        ```bash
        yolo export model=yolo26n-obb.pt format=onnx
        ```

Available YOLO26-obb export formats are in the table below. You can export to any format using the `format` argument, e.g., `format='onnx'` or `format='engine'`. You can predict or validate directly on exported models, e.g., `yolo predict model=yolo26n-obb.onnx`. Usage examples are shown for your model after export completes.

{% include "macros/export-table.md" %}

See full `export` details in the [Export](../modes/export.md) page.

## FAQ

### What are Oriented Bounding Boxes (OBB) and how do they differ from regular bounding boxes?

Oriented Bounding Boxes (OBB) include an additional angle to enhance object localization accuracy in images. Unlike regular bounding boxes, which are axis-aligned rectangles, OBBs can rotate to fit the orientation of the object better. This is particularly useful for applications requiring precise object placement, such as aerial or satellite imagery ([Dataset Guide](../datasets/obb/index.md)).

### How do I train a YOLO26n-obb model using a custom dataset?

To train a YOLO26n-obb model with a custom dataset, follow the example below using Python or CLI:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a pretrained model
        model = YOLO("yolo26n-obb.pt")

        # Train the model
        results = model.train(data="path/to/custom_dataset.yaml", epochs=100, imgsz=640)
        ```

    === "CLI"

        ```bash
        yolo obb train data=path/to/custom_dataset.yaml model=yolo26n-obb.pt epochs=100 imgsz=640
        ```

For more training arguments, check the [Configuration](../usage/cfg.md) section.

### What datasets can I use for training YOLO26-OBB models?

YOLO26-OBB models are pretrained on datasets like [DOTAv1](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/DOTAv1.yaml) but you can use any dataset formatted for OBB. Detailed information on OBB dataset formats can be found in the [Dataset Guide](../datasets/obb/index.md).

### How do I validate the accuracy of a YOLO26n-obb model?

To validate a YOLO26n-obb model, you can use Python or CLI commands as shown below:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a model
        model = YOLO("yolo26n-obb.pt")

        # Validate the model
        metrics = model.val(data="dota8.yaml")
        ```

    === "CLI"

        ```bash
        yolo obb val model=yolo26n-obb.pt data=dota8.yaml
        ```

See full validation details in the [Val](../modes/val.md) section.

### How can I export a YOLO26-OBB model to ONNX format?

Exporting a YOLO26-OBB model to ONNX format is straightforward using either Python or CLI:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a model
        model = YOLO("yolo26n-obb.pt")

        # Export the model
        model.export(format="onnx")
        ```

    === "CLI"

        ```bash
        yolo export model=yolo26n-obb.pt format=onnx
        ```

For more export formats and details, refer to the [Export](../modes/export.md) page.

### How do I predict an object's heading over the full 360°?

An OBB has no front or rear, so 0° and 180° are the same box. When the heading matters, train a [pose](pose.md) model on the four box corners as [keypoints](../datasets/pose/index.md) in a fixed order that starts at the front. The corners then give both the rotated box and its direction. Trained this way on DOTAv1 airplanes, YOLO26n-pose predicted headings with a median error of 3.1°, while YOLO26n-obb gave tighter boxes (median IoU of 0.86 against 0.78).

!!! example

    === "dataset.yaml"

        ```yaml
        kpt_shape: [4, 2] # front-left, front-right, rear-right, rear-left
        flip_idx: [1, 0, 3, 2] # left and right swap in a flipped image
        ```

    === "Python"

        ```python
        import cv2
        import numpy as np

        from ultralytics import YOLO

        model = YOLO("path/to/best.pt")  # pose model trained on ordered corners
        result = model("path/to/image.jpg")[0]

        for corners in result.keypoints.xy.cpu().numpy():  # (4, 2)
            dx, dy = corners[:2].mean(0) - corners[2:].mean(0)  # rear center to front center
            heading = np.degrees(np.arctan2(dy, dx)) % 360  # clockwise from the positive x-axis
            box = cv2.boxPoints(cv2.minAreaRect(corners))  # rotated box, (4, 2)
        ```

### Can I use YOLO26-OBB models commercially?

YOLO26-OBB code and models are available under AGPL-3.0 and the Ultralytics Enterprise License. If you use an OBB model in a project you keep closed-source, such as an aerial or satellite monitoring product, you need an Ultralytics Enterprise License. This applies unless you hold rights to use Ultralytics YOLO under a separate agreement with Ultralytics or one of its authorized licensees. The AGPL-3.0 route means open-sourcing your entire project under AGPL-3.0. For the DOTAv1 dataset terms, see the licensing and dataset provenance note near the top of this page. The [license checker for OBB models](https://www.ultralytics.com/license#license-qualification-survey) recommends a license for your use case in a few questions.
