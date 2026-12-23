---
title: Pose estimation with YOLO26 in Python and the CLI
comments: true
description: Pose estimation with Ultralytics YOLO26. Explore COCO keypoint-pretrained models, then train, validate, predict, and export keypoint models in Python or CLI.
keywords: pose estimation, YOLO26, Ultralytics, keypoints, model training, image recognition, deep learning, human pose detection, computer vision, real-time tracking
model_name: yolo26n-pose
---

# Pose Estimation with Ultralytics YOLO {#pose-estimation}

<img width="1024" src="https://cdn.ul.run/i/477e6f71d8227d8edf9f240147bc03fe.avif" alt="Ultralytics YOLO pose estimation with human body keypoint detection">

[Pose estimation](https://www.ultralytics.com/glossary/pose-estimation) locates landmarks on each detected object. The pretrained COCO model returns [17 keypoints](#keypoint-index-map) per person. Use [detection](detect.md) if a box around each person is enough.

```bash
yolo predict model=yolo26n-pose.pt source=https://ultralytics.com/images/bus.jpg
```

[Compare models](#models), [train on your data](#train), [read Python predictions](#predict), or [export weights](#export).

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/4VTuqfrOIws"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> How to Run Real-Time Pose Estimation with Ultralytics YOLO26 | Tracking & Keypoints Extraction 🕺
</p>

!!! tip

    YOLO26 Pose models use the `-pose` suffix, e.g., `yolo26n-pose.pt`, and are pretrained on [COCO keypoints](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco-pose.yaml).

## Models

YOLO26 Pose models pretrained on the [COCO keypoints](https://platform.ultralytics.com/ultralytics/datasets/coco2017-pose) dataset are shown below.

[Models](https://github.com/ultralytics/ultralytics/tree/main/ultralytics/cfg/models) download automatically from the latest Ultralytics [release](https://github.com/ultralytics/assets/releases) on first use.

{% include "macros/yolo-pose-perf.md" %}

- **mAP<sup>val</sup>** values are for single-model single-scale on [COCO Keypoints val2017](https://cocodataset.org/) dataset. <br>Reproduce with `yolo pose val data=coco-pose.yaml device=0 nms=False`
- Latency is the average time per image. The ± value shows how much it varies between runs (one standard deviation, 1σ). We timed single images after warmup on 8 EPYC 9655 cores (ONNX Runtime 1.32 FP32) and an RTX PRO 6000 (TensorRT 11.5 FP16), excluding preprocessing and external postprocessing such as NMS.
- **Params** and **FLOPs** values are for fused models after Conv/BatchNorm folding and removal of the unused detection branch. Pretrained checkpoints retain the full training architecture and may show higher counts.

See the [unreleased YOLO27 preview](../models/yolo27.md#performance-metrics) for preliminary COCO keypoint results.

## Train

[Train](../usage/cfg.md#train-settings) a [YOLO26n-pose](https://platform.ultralytics.com/ultralytics/yolo26/yolo26n-pose) model on the [COCO8-pose](https://platform.ultralytics.com/ultralytics/datasets/coco8-pose) dataset for 100 [epochs](https://www.ultralytics.com/glossary/epoch) at image size 640. Use the same landmark order in every label. Set `kpt_shape` to match the number of landmarks and coordinates, and check left and right pairs in `flip_idx` before using horizontal flips.

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n-pose.pt")

        # Train the model
        results = model.train(data="coco8-pose.yaml", epochs=100, imgsz=640)
        ```

    === "CLI"

        ```bash
        yolo pose train data=coco8-pose.yaml model=yolo26n-pose.pt epochs=100 imgsz=640
        ```

To [train from scratch](../modes/train.md#prepare-a-training-run), replace `yolo26n-pose.pt` with `yolo26n-pose.yaml`. Pose models can also be trained with [Ultralytics Platform cloud training](../platform/train/cloud-training.md).

### Dataset format

YOLO pose dataset format can be found in detail in the [Dataset Guide](../datasets/pose/index.md). To convert an existing [COCO keypoints](../datasets/pose/coco.md) JSON dataset to YOLO format, use the built-in `convert_coco` function with `use_keypoints=True`, as described in the [COCO to YOLO guide](../guides/coco-to-yolo.md). [Ultralytics Platform annotation](../platform/data/annotation.md) also supports pose labels with built-in skeleton templates for person, hand, face, and custom keypoint layouts.

For custom pose estimation tasks, you can also explore specialized datasets like [Tiger-Pose](../datasets/pose/tiger-pose.md) for animal pose estimation, [Hand Keypoints](../datasets/pose/hand-keypoints.md) for hand tracking, or [Dog-Pose](../datasets/pose/dog-pose.md) for canine pose analysis.

## Val

Compare pose [mAP](https://www.ultralytics.com/glossary/mean-average-precision-map) and box mAP separately. A high box score with a low pose score can indicate inconsistent landmark order or visibility labels. This example uses `coco8-pose.yaml`. For your own model, replace `yolo26n-pose.pt` with the path to [`best.pt`](../modes/train.md#where-training-results-are-saved) in Val, Predict, and Export. Validate with the dataset you trained on.

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n-pose.pt")

        # Validate the model
        metrics = model.val(data="coco8-pose.yaml")
        metrics.box.map  # map50-95
        metrics.box.map50  # map50
        metrics.box.map75  # map75
        metrics.box.maps  # mAP50-95 per class; classes absent from the val set hold the overall mAP
        metrics.box.ap_class_index  # class indices that were actually evaluated
        metrics.box.image_metrics  # per-image metrics dictionary for box with precision, recall, F1, TP, FP, and FN
        metrics.pose.map  # map50-95(P)
        metrics.pose.map50  # map50(P)
        metrics.pose.map75  # map75(P)
        metrics.pose.maps  # mAP50-95(P) per class; classes absent from the val set hold the overall mAP(P)
        metrics.pose.ap_class_index  # class indices that were actually evaluated
        metrics.pose.image_metrics  # per-image metrics dictionary for pose with precision, recall, F1, TP, FP, and FN
        ```

    === "CLI"

        ```bash
        yolo pose val model=yolo26n-pose.pt data=coco8-pose.yaml
        ```

## Predict

Use `result.keypoints.xy` for pixel coordinates. Index the same person in `result.boxes` and `result.keypoints` to associate a pose with its box.

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n-pose.pt")

        # Predict with the model
        results = model("https://ultralytics.com/images/bus.jpg")  # predict on an image

        # Access the results
        for result in results:
            xy = result.keypoints.xy  # x and y coordinates
            xyn = result.keypoints.xyn  # normalized
            kpts = result.keypoints.data  # x, y, visibility (if available)
        ```

    === "CLI"

        ```bash
        yolo pose predict model=yolo26n-pose.pt source='https://ultralytics.com/images/bus.jpg'
        ```

See full `predict` mode details in the [Predict](../modes/predict.md) page.

### Results Output

Pose estimation returns one `Results` object per image. The primary prediction fields are `result.keypoints` for pose
coordinates and `result.boxes` for the detected instances that those [keypoints](https://www.ultralytics.com/glossary/keypoints) belong to.

| Attribute               | Type            | Shape       | Description                                |
| ----------------------- | --------------- | ----------- | ------------------------------------------ |
| `result.keypoints`      | `Keypoints`     | `(N)`       | Keypoints.                                 |
| `result.keypoints.data` | `torch.float32` | `(N,K,2/3)` | `x,y` plus optional visibility/confidence. |
| `result.keypoints.xy`   | `torch.float32` | `(N,K,2)`   | Pixel keypoints.                           |
| `result.keypoints.xyn`  | `torch.float32` | `(N,K,2)`   | Normalized keypoints.                      |
| `result.boxes`          | `Boxes`         | `(N)`       | Instance boxes.                            |

For task-specific `Results` fields across every task, see the [Predict Results by Task](../modes/predict.md#results-by-task) section.

### Keypoint index map

The default YOLO26 Pose models predict the 17 COCO keypoints, so index `k` in `result.keypoints.xy[:, k]` is:

0. Nose
1. Left Eye
2. Right Eye
3. Left Ear
4. Right Ear
5. Left Shoulder
6. Right Shoulder
7. Left Elbow
8. Right Elbow
9. Left Wrist
10. Right Wrist
11. Left Hip
12. Right Hip
13. Left Knee
14. Right Knee
15. Left Ankle
16. Right Ankle

## Export

Export `yolo26n-pose.pt` to ONNX, then run a comparison against the original checkpoint. Verify landmark order, confidence values, and the conversion from model coordinates back to the original image.

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n-pose.pt")

        # Export the model
        model.export(format="onnx")
        ```

    === "CLI"

        ```bash
        yolo export model=yolo26n-pose.pt format=onnx
        ```

Available YOLO26-pose export formats are in the table below. You can export to any format using the `format` argument, e.g., `format='onnx'` or `format='engine'`. You can predict or validate directly on exported models, e.g., `yolo predict model=yolo26n-pose.onnx`. Usage examples are shown for your model after export completes.

{% include "macros/export-table.md" %}

See full `export` details in the [Export](../modes/export.md) page.

## FAQ

### Can I train a pose model for landmarks other than human joints?

Yes. Define the keypoint count and dimensions in your [dataset YAML](../datasets/pose/index.md) and annotate every instance with the same landmark order. See [COCO-Pose](../datasets/pose/coco.md) for a complete example.

### How can I train a YOLO26-pose model on a custom dataset?

Replace the example YAML with your own [pose dataset](../datasets/pose/index.md). To fine-tune, load pretrained weights. To start from scratch, follow the [training setup](../modes/train.md#prepare-a-training-run).

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a model
        model = YOLO("yolo26n-pose.pt")  # load a pretrained model (recommended for training)

        # Train the model
        results = model.train(data="your-dataset.yaml", epochs=100, imgsz=640)
        ```

    === "CLI"

        ```bash
        yolo pose train data=your-dataset.yaml model=yolo26n-pose.pt epochs=100 imgsz=640
        ```

For comprehensive details on training, refer to the [Train Section](#train). You can also use [Ultralytics Platform cloud training](../platform/train/cloud-training.md) for a no-code approach to training custom pose estimation models.

### How do I validate a trained YOLO26-pose model?

Validate the pose checkpoint on COCO8-pose and inspect the keypoint mAP. For a custom checkpoint, pass your own pose dataset YAML.

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n-pose.pt")

        # Validate the model
        metrics = model.val(data="coco8-pose.yaml")
        print(metrics.pose.map)
        ```

    === "CLI"

        ```bash
        yolo pose val model=yolo26n-pose.pt data=coco8-pose.yaml
        ```

For more information, visit the [Val Section](#val).

### Can I export a YOLO26-pose model to other formats, and how?

Yes, you can export a YOLO26-pose model to various formats like ONNX, CoreML, TensorRT, and more. This can be done using either Python or the Command Line Interface (CLI).

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n-pose.pt")

        # Export the model
        model.export(format="onnx")
        ```

    === "CLI"

        ```bash
        yolo export model=yolo26n-pose.pt format=onnx
        ```

Refer to the [Export Section](#export) for more details. Exported models can be deployed on edge devices for [real-time applications](https://www.ultralytics.com/blog/real-time-inferences-in-vision-ai-solutions-are-making-an-impact) like fitness tracking, sports analysis, or [robotics](https://www.ultralytics.com/blog/from-algorithms-to-automation-ais-role-in-robotics).

### What are the available Ultralytics YOLO26-pose models and their performance metrics?

Ultralytics YOLO26 offers various pretrained pose models such as YOLO26n-pose, YOLO26s-pose, YOLO26m-pose, among others. These models differ in size, accuracy (mAP), and speed. For the complete list with COCO keypoint mAP, speed, parameters, and FLOPs per model, see the [Models](#models) section.

### Can I use YOLO26-pose in a commercial fitness app?

Yes, with the right license. If your app uses [YOLO26-pose keypoints](#predict) to track body movements and you keep the project closed-source, you need an Ultralytics Enterprise License. This applies unless you hold rights to use Ultralytics YOLO under a separate agreement with Ultralytics or one of its authorized licensees. The AGPL-3.0 route means open-sourcing your entire project under AGPL-3.0. The [license checker for pose estimation apps](https://www.ultralytics.com/license#license-qualification-survey) recommends a license for your use case in a few questions.
