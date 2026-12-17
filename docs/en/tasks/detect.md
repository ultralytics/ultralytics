---
title: Object detection with YOLO26 in Python and the CLI
comments: true
description: Object detection with Ultralytics YOLO26. Explore COCO-pretrained models and benchmarks, then train, validate, predict, and export detectors in Python or CLI.
keywords: object detection, Ultralytics YOLO, YOLO26, pretrained models, training, validation, prediction, export, machine learning, computer vision
model_name: yolo26n
---

# Object Detection with Ultralytics YOLO {#object-detection}

<img width="1024" src="https://cdn.ul.run/i/e0d2cbeb1a1421b134a38986df7ee7c9.avif" alt="Ultralytics YOLO object detection with bounding boxes">

An [object detector](https://academy.ultralytics.com/courses/computer-vision-foundations/object-detection) returns a [bounding box](https://www.ultralytics.com/glossary/bounding-box), class, and confidence score for each detection. For [real-time inference](https://www.ultralytics.com/glossary/real-time-inference), measure latency on your target device. For precise outlines, use [instance segmentation](segment.md).

```bash
yolo predict model=yolo26n.pt source=https://ultralytics.com/images/bus.jpg
```

[Compare models](#models), [train on your data](#train), [read Python predictions](#predict), or [export weights](#export).

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/5ku7npMrW40?si=6HQO1dDXunV8gekh"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> Object Detection with Pretrained Ultralytics YOLO Model.
</p>

!!! tip

    YOLO26 Detect models are the default YOLO26 models, e.g., `yolo26n.pt`, and are pretrained on [COCO](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco.yaml).

## Models

The [YOLO26 detectors](https://www.ultralytics.com/blog/meet-ultralytics-yolo26-a-better-faster-smaller-yolo-model) below recognize 80 [COCO](../datasets/detect/coco.md) classes.

[Models](https://github.com/ultralytics/ultralytics/tree/main/ultralytics/cfg/models) download automatically from the latest Ultralytics [release](https://github.com/ultralytics/assets/releases) on first use.

{% include "macros/yolo-det-perf.md" %}

- **mAP<sup>val</sup>** values are for single-model single-scale on [COCO val2017](https://cocodataset.org/) dataset. <br>Reproduce with `yolo detect val data=coco.yaml device=0`. Add `nms=False` to reproduce the E2E column.
- Latency is the average time per image. The ± value shows how much it varies between runs (one standard deviation, 1σ). We timed single images after warmup on 8 EPYC 9655 cores (ONNX Runtime 1.32 FP32) and an RTX PRO 6000 (TensorRT 11.5 FP16), excluding preprocessing and external postprocessing such as NMS.
- **Params** and **FLOPs** values are for fused models after Conv/BatchNorm folding and removal of the unused detection branch. Pretrained checkpoints retain the full training architecture and may show higher counts.

See the [unreleased YOLO27 preview](../models/yolo27.md#performance-metrics) for preliminary COCO detection results.

## Train

[Train](../usage/cfg.md#train-settings) a [YOLO26n](https://platform.ultralytics.com/ultralytics/yolo26/yolo26n) model on the [COCO8](https://platform.ultralytics.com/ultralytics/datasets/coco8) dataset for 100 [epochs](https://www.ultralytics.com/glossary/epoch) at image size 640. Check that class IDs start at zero and the box coordinates are normalized to the image dimensions.

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n.pt")

        # Train the model
        results = model.train(data="coco8.yaml", epochs=100, imgsz=640)
        ```

    === "CLI"

        ```bash
        yolo detect train data=coco8.yaml model=yolo26n.pt epochs=100 imgsz=640
        ```

To [train from scratch](../modes/train.md#prepare-a-training-run), replace `yolo26n.pt` with `yolo26n.yaml`. Detection models can also be trained with [Ultralytics Platform cloud training](../platform/train/cloud-training.md).

### Dataset format

YOLO detection dataset format can be found in detail in the [Dataset Guide](../datasets/detect/index.md). To convert an existing COCO JSON dataset to YOLO format, use the built-in `convert_coco` function described in the [COCO to YOLO guide](../guides/coco-to-yolo.md). You can also annotate and manage detection datasets with [Ultralytics Platform's AI-assisted annotation tools](../platform/data/annotation.md).

## Val

Compare [mAP50 and mAP50-95](../guides/yolo-performance-metrics.md) to see how much accuracy drops when boxes must fit more tightly. This example uses `coco8.yaml`. For your own model, replace `yolo26n.pt` with the path to [`best.pt`](../modes/train.md#where-training-results-are-saved) in Val, Predict, and Export. Validate with the dataset you trained on.

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n.pt")

        # Validate the model
        metrics = model.val(data="coco8.yaml")
        metrics.box.map  # map50-95
        metrics.box.map50  # map50
        metrics.box.map75  # map75
        metrics.box.maps  # mAP50-95 per class; classes absent from the val set hold the overall mAP
        metrics.box.ap_class_index  # class indices that were actually evaluated
        metrics.box.image_metrics  # per-image metrics dictionary with precision, recall, F1, TP, FP, and FN
        ```

    === "CLI"

        ```bash
        yolo detect val model=yolo26n.pt data=coco8.yaml
        ```

## Predict

Each box has a class ID and a confidence score. Use `xyxy` to crop a detection or `xywhn` to get its normalized center and size.

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n.pt")

        # Predict with the model
        results = model("https://ultralytics.com/images/bus.jpg")  # predict on an image

        # Access the results
        for result in results:
            xywh = result.boxes.xywh  # center-x, center-y, width, height
            xywhn = result.boxes.xywhn  # normalized
            xyxy = result.boxes.xyxy  # top-left-x, top-left-y, bottom-right-x, bottom-right-y
            xyxyn = result.boxes.xyxyn  # normalized
            names = [result.names[cls.item()] for cls in result.boxes.cls.int()]  # class name of each box
            confs = result.boxes.conf  # confidence score of each box
        ```

    === "CLI"

        ```bash
        yolo detect predict model=yolo26n.pt source='https://ultralytics.com/images/bus.jpg'
        ```

See full `predict` mode details in the [Predict](../modes/predict.md) page.

### Results Output

[Object detection](https://www.ultralytics.com/glossary/object-detection) returns one `Results` object per image. The primary prediction field is `result.boxes`, which contains
box coordinates, class IDs, and confidence scores for each detected object.

| Attribute           | Type            | Shape     | Description                                           |
| ------------------- | --------------- | --------- | ----------------------------------------------------- |
| `result.boxes`      | `Boxes`         | `(N)`     | Detection boxes.                                      |
| `result.boxes.data` | `torch.float32` | `(N,6/7)` | Raw `[x1,y1,x2,y2,conf,cls]`, plus optional track ID. |
| `result.boxes.xyxy` | `torch.float32` | `(N,4)`   | `xyxy` pixel boxes.                                   |
| `result.boxes.conf` | `torch.float32` | `(N,)`    | Confidence scores.                                    |
| `result.boxes.cls`  | `torch.float32` | `(N,)`    | Class IDs; cast to `int` for names.                   |

For task-specific `Results` fields across every task, see the [Predict Results by Task](../modes/predict.md#results-by-task) section.

## Export

Export `yolo26n.pt` to ONNX, then run a comparison against the original checkpoint. Compare class scores and box coordinates on the same image, using the same input shape and thresholds.

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n.pt")

        # Export the model
        model.export(format="onnx")
        ```

    === "CLI"

        ```bash
        yolo export model=yolo26n.pt format=onnx
        ```

Available YOLO26 export formats are in the table below. You can export to any format using the `format` argument, e.g., `format='onnx'` or `format='engine'`. You can predict or validate directly on exported models, e.g., `yolo predict model=yolo26n.onnx`. Usage examples are shown for your model after export completes.

{% include "macros/export-table.md" %}

See full `export` details in the [Export](../modes/export.md) page.

## FAQ

### How do I read bounding box coordinates in Python?

For one image, use `result = model(image)[0]`. Read pixel coordinates from `result.boxes.xyxy`, confidence scores from `result.boxes.conf`, and class IDs from `result.boxes.cls`. See [Boxes](../modes/predict.md#boxes) for normalized coordinates.

### Can I train and deploy detection models without coding?

Yes. The [Ultralytics Platform quickstart](../platform/quickstart.md) covers a browser-based workflow for annotating datasets, training detection models on cloud GPUs, and deploying them to inference endpoints.

### How do I train a YOLO26 model on my custom dataset?

Training a YOLO26 model on a custom dataset involves a few steps:

1. **Prepare the Dataset**: Ensure your dataset is in the YOLO format. For guidance, refer to our [Dataset Guide](../datasets/detect/index.md).
2. **Load the Model**: Use the Ultralytics YOLO library to load a pretrained model or create a new model from a YAML file.
3. **Train the Model**: Execute the `train` method in Python or the `yolo detect train` command in CLI.

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a pretrained model
        model = YOLO("yolo26n.pt")

        # Train the model on your custom dataset
        model.train(data="my_custom_dataset.yaml", epochs=100, imgsz=640)
        ```

    === "CLI"

        ```bash
        yolo detect train data=my_custom_dataset.yaml model=yolo26n.pt epochs=100 imgsz=640
        ```

For detailed configuration options, visit the [Configuration](../usage/cfg.md) page.

### What pretrained models are available in YOLO26?

Ultralytics YOLO26 offers various pretrained models for object detection, [instance segmentation](segment.md), [semantic segmentation](semantic.md), [depth estimation](depth.md), [classification](classify.md), [pose estimation](pose.md), and [oriented bounding boxes](obb.md). These models are pretrained on the COCO dataset, Cityscapes for semantic segmentation, a multi-dataset mix for depth estimation, [ImageNet](../datasets/classify/imagenet.md) for classification, or DOTAv1 for OBB. Choose a detection checkpoint by size.

- [YOLO26n](https://platform.ultralytics.com/ultralytics/yolo26/yolo26n)
- [YOLO26s](https://platform.ultralytics.com/ultralytics/yolo26/yolo26s)
- [YOLO26m](https://platform.ultralytics.com/ultralytics/yolo26/yolo26m)
- [YOLO26l](https://platform.ultralytics.com/ultralytics/yolo26/yolo26l)
- [YOLO26x](https://platform.ultralytics.com/ultralytics/yolo26/yolo26x)

### How can I validate the accuracy of my trained YOLO model?

To validate the accuracy of your trained YOLO26 model, you can use the `.val()` method in Python or the `yolo detect val` command in CLI. This will provide metrics like [mAP](https://www.ultralytics.com/glossary/mean-average-precision-map)<sub>50-95</sub>, mAP<sub>50</sub>, and more.

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load the model
        model = YOLO("path/to/best.pt")

        # Validate the model
        metrics = model.val()
        print(metrics.box.map)  # mAP50-95
        ```

    === "CLI"

        ```bash
        yolo detect val model=path/to/best.pt data=path/to/data.yaml
        ```

For more validation details, visit the [Val](../modes/val.md) page.

### What formats can I export a YOLO26 model to?

Ultralytics YOLO26 allows exporting models to various formats such as [ONNX](https://www.ultralytics.com/glossary/onnx-open-neural-network-exchange), [TensorRT](https://www.ultralytics.com/glossary/tensorrt), [CoreML](../integrations/coreml.md), and more to ensure compatibility across different platforms and devices.

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load the model
        model = YOLO("yolo26n.pt")

        # Export the model to ONNX format
        model.export(format="onnx")
        ```

    === "CLI"

        ```bash
        yolo export model=yolo26n.pt format=onnx
        ```

Check the full list of supported formats and instructions on the [Export](../modes/export.md) page.

### Why are small objects missing from predictions?

Inspect the image at the inference resolution. If objects shrink to a few pixels, test a larger `imgsz` or [tiled inference](../guides/sahi-tiled-inference.md). If the boxes appear only at a lower `conf`, compare precision and recall on a labeled split before changing the threshold.

### Can I use YOLO26 object detection in a commercial product?

Yes, with the right license. YOLO26 detection models, including the COCO-pretrained detectors on this page, are available under AGPL-3.0 and the Ultralytics Enterprise License, and detectors you train on your own data are AGPL-3.0 by default. If you use a detector in a commercial product or an internal system and keep the project closed-source, you need an Ultralytics Enterprise License. This applies unless you hold rights to use Ultralytics YOLO under a separate agreement with Ultralytics or one of its authorized licensees. The AGPL-3.0 route means open-sourcing your entire project under AGPL-3.0. The [license checker for object detection](https://www.ultralytics.com/license#license-qualification-survey) recommends a license for your use case in a few questions.
