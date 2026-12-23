---
title: Instance segmentation with YOLO26 in Python and the CLI
comments: true
description: Instance segmentation with Ultralytics YOLO26. Explore COCO-pretrained models, then train, validate, predict, and export per-object mask models in Python or CLI.
keywords: instance segmentation, YOLO26, object detection, image segmentation, machine learning, deep learning, computer vision, COCO dataset, Ultralytics
model_name: yolo26n-seg
---

# Instance Segmentation with Ultralytics YOLO {#instance-segmentation}

<img width="1024" src="https://cdn.ul.run/i/cf52e30c0986666e4e850b17e0514a54.avif" alt="Ultralytics YOLO instance segmentation examples">

[Instance segmentation](https://academy.ultralytics.com/courses/computer-vision-foundations/instance-segmentation) returns a separate mask for each object, even when two objects have the same class. Use [semantic segmentation](semantic.md) to assign one class to each pixel.

```bash
yolo predict model=yolo26n-seg.pt source=https://ultralytics.com/images/bus.jpg
```

[Compare models](#models), [train on your data](#train), [read Python predictions](#predict), or [export weights](#export).

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/o4Zd-IeMlSY?si=37nusCzDTd74Obsp"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> Run Segmentation with Pretrained Ultralytics YOLO Model in Python.
</p>

!!! tip

    YOLO26 Segment models use the `-seg` suffix, e.g., `yolo26n-seg.pt`, and are pretrained on [COCO](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco.yaml).

## Models

YOLO26 Segment models pretrained on the [COCO](../datasets/segment/coco.md) dataset are shown below.

[Models](https://github.com/ultralytics/ultralytics/tree/main/ultralytics/cfg/models) download automatically from the latest Ultralytics [release](https://github.com/ultralytics/assets/releases) on first use.

{% include "macros/yolo-seg-perf.md" %}

- **mAP<sup>val</sup>** values are for single-model single-scale on [COCO val2017](https://cocodataset.org/) dataset. <br>Reproduce with `yolo segment val data=coco.yaml device=0 nms=False`
- Latency is the average time per image. The ± value shows how much it varies between runs (one standard deviation, 1σ). We timed single images after warmup on 8 EPYC 9655 cores (ONNX Runtime 1.32 FP32) and an RTX PRO 6000 (TensorRT 11.5 FP16), excluding preprocessing and external postprocessing such as NMS.
- **Params** and **FLOPs** values are for fused models after Conv/BatchNorm folding and removal of the unused detection branch. Pretrained checkpoints retain the full training architecture and may show higher counts.

These checkpoints segment the 80 COCO classes. To segment categories outside that list without retraining, see [YOLOE](../models/yoloe.md), which takes the classes as a text prompt, a visual example, or a built-in vocabulary.

See the [unreleased YOLO27 preview](../models/yolo27.md#performance-metrics) for preliminary COCO box and mask results.

## Train

[Train](../usage/cfg.md#train-settings) a [YOLO26n-seg](https://platform.ultralytics.com/ultralytics/yolo26/yolo26n-seg) model on the [COCO8-seg](https://platform.ultralytics.com/ultralytics/datasets/coco8-seg) dataset for 100 [epochs](https://www.ultralytics.com/glossary/epoch) at image size 640. Draw a separate polygon for each instance, even when two objects have the same class.

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n-seg.pt")

        # Train the model
        results = model.train(data="coco8-seg.yaml", epochs=100, imgsz=640)
        ```

    === "CLI"

        ```bash
        yolo segment train data=coco8-seg.yaml model=yolo26n-seg.pt epochs=100 imgsz=640
        ```

To [train from scratch](../modes/train.md#prepare-a-training-run), replace `yolo26n-seg.pt` with `yolo26n-seg.yaml`. Segmentation models can also be trained with [Ultralytics Platform cloud training](../platform/train/cloud-training.md).

### Dataset format

YOLO segmentation dataset format can be found in detail in the [Dataset Guide](../datasets/segment/index.md). To convert an existing COCO JSON dataset to YOLO format, use the built-in `convert_coco` function with `use_segments=True`, as described in the [COCO to YOLO guide](../guides/coco-to-yolo.md). You can also create segmentation masks with [Ultralytics Platform annotation](../platform/data/annotation.md) using polygon tools and SAM-powered smart annotation.

## Val

Compare mask [mAP](https://www.ultralytics.com/glossary/mean-average-precision-map) with box mAP. If boxes are accurate but masks are poor, inspect the label polygons around boundaries and overlapping objects. This example uses `coco8-seg.yaml`. For your own model, replace `yolo26n-seg.pt` with the path to [`best.pt`](../modes/train.md#where-training-results-are-saved) in Val, Predict, and Export. Validate with the dataset you trained on.

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n-seg.pt")

        # Validate the model
        metrics = model.val(data="coco8-seg.yaml")
        metrics.box.map  # map50-95(B)
        metrics.box.map50  # map50(B)
        metrics.box.map75  # map75(B)
        metrics.box.maps  # mAP50-95(B) per class; classes absent from the val set hold the overall mAP(B)
        metrics.box.ap_class_index  # class indices that were actually evaluated
        metrics.box.image_metrics  # per-image metrics dictionary for det with precision, recall, F1, TP, FP, and FN
        metrics.seg.map  # map50-95(M)
        metrics.seg.map50  # map50(M)
        metrics.seg.map75  # map75(M)
        metrics.seg.maps  # mAP50-95(M) per class; classes absent from the val set hold the overall mAP(M)
        metrics.seg.ap_class_index  # class indices that were actually evaluated
        metrics.seg.image_metrics  # per-image metrics dictionary for seg with precision, recall, F1, TP, FP, and FN
        ```

    === "CLI"

        ```bash
        yolo segment val model=yolo26n-seg.pt data=coco8-seg.yaml
        ```

## Predict

Use `result.masks.xy` for polygons and `result.masks.data` for binary masks. Index the matching row in `result.boxes` to get the class and score.

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n-seg.pt")

        # Predict with the model
        results = model("https://ultralytics.com/images/bus.jpg")  # predict on an image

        # Access the results
        for result in results:
            if result.masks is None:
                continue
            xy = result.masks.xy  # mask polygons in pixel coordinates
            xyn = result.masks.xyn  # normalized mask polygons
            masks = result.masks.data  # binary masks, shape (N,H,W), dtype torch.uint8
        ```

    === "CLI"

        ```bash
        yolo segment predict model=yolo26n-seg.pt source='https://ultralytics.com/images/bus.jpg'
        ```

See full `predict` mode details in the [Predict](../modes/predict.md) page.

### Results Output

YOLO [instance segmentation](https://www.ultralytics.com/glossary/instance-segmentation) returns one `Results` object per image. Each result stores object-level predictions, where
each detected instance has its own binary mask, class, confidence, and box.

| Attribute           | Type            | Shape         | Description                         |
| ------------------- | --------------- | ------------- | ----------------------------------- |
| `result.masks`      | `Masks`         | `(N)`         | Instance masks.                     |
| `result.masks.data` | `torch.uint8`   | `(N,H,W)`     | Binary masks, values `0` or `1`.    |
| `result.masks.xy`   | `np.float32`    | `list[(P,2)]` | Pixel polygons.                     |
| `result.masks.xyn`  | `np.float32`    | `list[(P,2)]` | Normalized polygons.                |
| `result.boxes`      | `Boxes`         | `(N)`         | Instance boxes/classes/confidences. |
| `result.boxes.cls`  | `torch.float32` | `(N,)`        | Class IDs; cast to `int` for names. |

For task-specific `Results` fields across every task, see the [Predict Results by Task](../modes/predict.md#results-by-task) section.

### Instance vs Semantic Segmentation

Instance segmentation is object-level segmentation: two cars produce two masks, two boxes, and two confidence scores.
[Semantic segmentation](semantic.md) is pixel-level classification: those same cars become pixels with the same class ID
in one image-sized class map, with no per-object boxes, confidences, or default polygon list. See the
[field-by-field comparison](semantic.md#instance-vs-semantic-segmentation) on the semantic segmentation page.

## Export

Export `yolo26n-seg.pt` to ONNX, then run a comparison against the original checkpoint. Compare mask contours as well as box locations. A correct box alone cannot verify the mask decoding step.

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n-seg.pt")

        # Export the model
        model.export(format="onnx")
        ```

    === "CLI"

        ```bash
        yolo export model=yolo26n-seg.pt format=onnx
        ```

Available YOLO26-seg export formats are in the table below. You can export to any format using the `format` argument, e.g., `format='onnx'` or `format='engine'`. You can predict or validate directly on exported models, e.g., `yolo predict model=yolo26n-seg.onnx`. Usage examples are shown for your model after export completes.

!!! note

    CoreML supports embedded NMS (`nms=True`) for detection, instance segmentation and pose with static shapes. Default segmentation exports (`nms=None`) leave NMS to the consumer.

{% include "macros/export-table.md" %}

See full `export` details in the [Export](../modes/export.md) page.

## FAQ

### Why does loading YOLO26 segmentation weights fail with a Segment26 error?

An older package may lack the segmentation head used by the checkpoint. Run `yolo checks` in the same environment as your application, [update Ultralytics](../quickstart.md), and restart any running Python or notebook session.

### Why is result.masks empty?

Check that you loaded a segmentation checkpoint such as `yolo26n-seg.pt`. If no objects are detected, `result.masks` can be `None`. Check it before reading [mask polygons](../modes/predict.md#masks) with `result.masks.xy`.

### How do I train a YOLO26 segmentation model on a custom dataset?

To [train a YOLO26 segmentation model on a custom dataset](https://www.ultralytics.com/blog/how-to-custom-train-ultralytics-yolo26-for-instance-segmentation), you first need to prepare your dataset in the YOLO segmentation format. You can use the built-in [`convert_coco`](../guides/coco-to-yolo.md) utility to convert COCO JSON datasets. Once your dataset is ready, you can train the model using Python or CLI commands:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a pretrained YOLO26 segment model
        model = YOLO("yolo26n-seg.pt")

        # Train the model
        results = model.train(data="path/to/your_dataset.yaml", epochs=100, imgsz=640)
        ```

    === "CLI"

        ```bash
        yolo segment train data=path/to/your_dataset.yaml model=yolo26n-seg.pt epochs=100 imgsz=640
        ```

Check the [Configuration](../usage/cfg.md) page for more available arguments.

### What is the difference between object detection and instance segmentation in YOLO26?

[Object detection](https://www.ultralytics.com/glossary/object-detection) identifies and localizes objects within an image by drawing bounding boxes around them, whereas instance segmentation not only identifies the bounding boxes but also delineates the exact shape of each object. YOLO26 instance segmentation models provide masks or contours that outline each detected object, which is particularly useful for tasks where knowing the precise shape of objects is important, such as medical imaging or autonomous driving.

### How do I measure the fraction of an image covered by one object?

Pass `retina_masks=True` to [Predict](../modes/predict.md#inference-arguments) to get masks at the original image size. When the result contains masks, `result.masks.data[0].float().mean().item()` gives the fraction of pixels covered by the first mask.

### How do I load and validate a pretrained YOLO segmentation model?

Run a short check on COCO8-seg. To reproduce the full validation results, switch `data` to [`coco.yaml`](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco.yaml).

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a pretrained model
        model = YOLO("yolo26n-seg.pt")

        # Validate the model
        metrics = model.val(data="coco8-seg.yaml")
        print("Mean Average Precision for boxes:", metrics.box.map)
        print("Mean Average Precision for masks:", metrics.seg.map)
        ```

    === "CLI"

        ```bash
        yolo segment val model=yolo26n-seg.pt data=coco8-seg.yaml
        ```

These steps will provide you with validation metrics like mean average precision (mAP), the standard measure of segmentation performance.

### How can I export a YOLO segmentation model to ONNX format?

Exporting a YOLO segmentation model to ONNX format is simple and can be done using Python or CLI commands:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a pretrained model
        model = YOLO("yolo26n-seg.pt")

        # Export the model to ONNX format
        model.export(format="onnx")
        ```

    === "CLI"

        ```bash
        yolo export model=yolo26n-seg.pt format=onnx
        ```

For more details on exporting to various formats, refer to the [Export](../modes/export.md) page.

### Do I need a license to use YOLO26 segmentation models?

YOLO26 segmentation models, including the pretrained models on this page, are available under AGPL-3.0 and the Ultralytics Enterprise License, and segmentation models you train on your own data are AGPL-3.0 by default. If you use them in a project you keep closed-source, such as a product that analyzes masks on video streams or edge devices, you need an Ultralytics Enterprise License. This applies unless you hold rights to use Ultralytics YOLO under a separate agreement with Ultralytics or one of its authorized licensees. The AGPL-3.0 route means open-sourcing your entire project under AGPL-3.0. The [license checker for segmentation models](https://www.ultralytics.com/license#license-qualification-survey) recommends a license for your use case in a few questions.
