---
title: Validate YOLO Models and Interpret Detection Metrics
comments: true
description: "Validate Ultralytics YOLO26 models with Val mode: mAP metrics, per-image precision and recall, validation arguments, and result export via Python or CLI."
keywords: Ultralytics, YOLO26, model validation, machine learning, object detection, mAP metrics, Python API, CLI
---

# Model Validation with Ultralytics YOLO

## Introduction

Use `val` to evaluate a checkpoint against labeled images. For detection, [inspect precision and recall](https://academy.ultralytics.com/courses/train-your-first-yolo/validate-and-diagnose) alongside [mAP](https://www.ultralytics.com/glossary/mean-average-precision-map) to see which classes produce false positives or missed objects.

## Compare checkpoints

Keep the dataset, split, class IDs, image size, and device fixed. Change only the weights. For example, compare [YOLO26n](https://platform.ultralytics.com/ultralytics/yolo26/yolo26n) with a larger checkpoint trained on the same classes. A model trained on your own classes needs a validation set with the same class mapping. The [preliminary YOLO27 metrics](../models/yolo27.md#performance-metrics) come from unreleased models.

- **Low precision** means many predictions are false positives. Check for duplicate detections, missing annotations, or confusion between similar classes.
- **Low recall** means the model misses labeled objects. Inspect small, distant, or partly hidden objects in the validation previews.
- **High mAP50 with lower mAP75** suggests a localization problem. Check whether the predicted boxes fit the objects tightly. See [detection metrics](../guides/yolo-performance-metrics.md) for formulas and plots.

With `plots=True`, validation saves charts as SVGs and batch images as JPEGs. Above 30 classes, the confusion matrix hides classes with neither predictions nor labels. Classes with only false positives or only missed objects stay visible. The underlying counts in `results.confusion_matrix.matrix` include all classes.

See [validation plots in Platform](../platform/train/models.md#validation-plots) for a normalized confusion matrix. In this example, the diagonal shows correct predictions. Off-diagonal cells show which classes the model confuses.

[![Confusion matrix for a construction safety equipment detector in Ultralytics Platform](https://cdn.ul.run/i/578132787afd9108482b18aed26cbbd2.avif)](https://platform.ultralytics.com)

## Usage Examples

A custom checkpoint can reuse its training dataset and image size with `model.val()` if the original data is available. Pass `data` explicitly when comparing checkpoints or moving to another machine. The example uses COCO8 to verify the setup.

!!! warning "Windows Multi-Processing Error"

    On Windows, you may receive a `RuntimeError` when launching the validation as a script. Add an `if __name__ == "__main__":` block before your validation code to resolve it.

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

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/j8uQc0qB91s?start=47"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> Ultralytics Modes Tutorial: Validation
</p>

## Arguments for YOLO Model Validation

When validating YOLO models, several arguments can be adjusted to tailor the evaluation process. These arguments control aspects such as input image size, batch processing, and performance thresholds. Each argument is described below.

{% include "macros/validation-args.md" %}

Adjusting these settings to your specific needs and resources helps you strike the right balance between evaluation [accuracy](https://www.ultralytics.com/glossary/accuracy) and speed.

### Rectangular validation geometry (`rect`)

Static exports use their recorded `(height, width)` input shape, including non-square exports, for validation. For example,
`YOLO("yolo26n.onnx").val(data="coco8.yaml")` uses a `384×640` input if the model was exported with `imgsz=(384, 640)`.

For detection, instance segmentation, pose, and OBB, rectangular validation (`rect=True`) rounds each batch dimension up using `ceil(shape * imgsz / stride + 0.5) * stride`, where `shape` is the batch's normalized height or width. The resulting padding is split between opposite sides. For example, a square 640×640 image validated at `imgsz=640` with stride 32 uses a 672×672 input with 16 px of padding on each side, while `predict()` uses 640×640 without padding.

This difference can affect validation metrics. For square, stride-aligned inputs, `model.val(rect=False)` matches the geometry of `predict()` and square fixed-shape exports. During training, these YOLO tasks use rectangular validation batches regardless of the training `rect` setting, so `model.train(rect=False)` still selects `best.pt` using rectangular validation. Other tasks differ: semantic segmentation adds no extra validation padding, depth disables rectangular validation, classification ignores `rect`, and RT-DETR uses its own dataset builder with `rect=False`.

### Example Validation with Arguments

The examples below run YOLO model validation with custom arguments in Python and the CLI.

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a model
        model = YOLO("yolo26n.pt")

        # Customize validation settings
        metrics = model.val(data="coco8.yaml", imgsz=640, batch=16, conf=0.25, iou=0.7, device="0")
        ```

    === "CLI"

        ```bash
        yolo val model=yolo26n.pt data=coco8.yaml imgsz=640 batch=16 conf=0.25 iou=0.7 device=0
        ```

!!! tip "Export ConfusionMatrix"

    You can also export [confusion matrix](https://www.ultralytics.com/glossary/confusion-matrix) results as a table:

    ```python
    from ultralytics import YOLO

    model = YOLO("yolo26n.pt")

    results = model.val(data="coco8.yaml", plots=True)
    print(results.confusion_matrix.to_df())
    ```

!!! tip "Per-Image Precision, Recall, and F1"

    Validation stores per-image [precision](https://www.ultralytics.com/glossary/precision), [recall](https://www.ultralytics.com/glossary/recall), F1, TP, FP, and FN metrics (at IoU threshold 0.5). Access them through `results.box.image_metrics` for detection and OBB, `results.seg.image_metrics`
    for segmentation, and `results.pose.image_metrics` for pose after validation completes.

    ```python
    from ultralytics import YOLO

    # Load a model
    model = YOLO("yolo26n.pt")

    # Validate and access per-image metrics
    results = model.val(data="coco8.yaml")

    # Keys are paths relative to the common image directory, e.g. 'image1.jpg' or 'a/image1.jpg'
    print(results.box.image_metrics)
    # Output: {'image1.jpg': {'precision': 0.85, 'recall': 0.92, 'f1': 0.88, 'tp': 17, 'fp': 3, 'fn': 1}, ...}

    # Access metrics for a specific image
    results.box.image_metrics["image1.jpg"]  # {'precision': 0.85, 'recall': 0.92, 'f1': 0.88, 'tp': 17, 'fp': 3, 'fn': 1}
    ```

    Each entry in `image_metrics` contains the following keys:

    | Key         | Description                                       |
    | ----------- | ------------------------------------------------- |
    | `precision` | Precision score for the image (`tp / (tp + fp)`). |
    | `recall`    | Recall score for the image (`tp / (tp + fn)`).    |
    | `f1`        | Harmonic mean of precision and recall.            |
    | `tp`        | Number of true positives for the image.           |
    | `fp`        | Number of false positives for the image.          |
    | `fn`        | Number of false negatives for the image.          |

    This feature is available for detection, segmentation, pose, and OBB tasks.

### Export validation results

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/zHxwDkYShNc"
    title="Export YOLO validation results" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> How to Export Model Validation Results in CSV, JSON, SQL, Polars DataFrame & More
</p>

[![Open the validation export notebook in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ultralytics/notebooks/blob/main/notebooks/how-to-export-the-validation-results-into-dataframe-csv-sql-and-other-formats.ipynb)

Download the [notebook from GitHub](https://github.com/ultralytics/notebooks/blob/main/notebooks/how-to-export-the-validation-results-into-dataframe-csv-sql-and-other-formats.ipynb) or open it in Colab to save class metrics and a confusion matrix as CSV and JSON, or use pandas to write SQLite, HTML, and XML.

The returned metrics object also exposes export helpers from [`DataExportMixin`](../reference/utils/__init__.md#ultralytics.utils.__init__.DataExportMixin) for downstream analysis:

| Method      | Return Type            | Description                                                                |
| ----------- | ---------------------- | -------------------------------------------------------------------------- |
| `summary()` | `List[Dict[str, Any]]` | Returns the validation results as a list of dictionaries, one per row.     |
| `to_df()`   | `Polars`               | Returns a built-in table of row dictionaries with column access by name.   |
| `to_csv()`  | `str`                  | Exports the validation results in CSV format and returns the CSV string.   |
| `to_json()` | `str`                  | Exports the validation results in JSON format and returns the JSON string. |

To use the third-party Polars API, install Polars and call `polars.DataFrame(results.to_df())`.

Detection, segmentation, semantic segmentation, pose, and OBB results have one row per class in the validation labels,
so `to_csv()` and `to_json()` export per-class metrics:

| Task     | Columns per class                                                                                   |
| -------- | --------------------------------------------------------------------------------------------------- |
| detect   | `Class`, `Images`, `Instances`, `Box-P`, `Box-R`, `Box-F1`, `mAP50`, `mAP75`, `mAP50-95`            |
| segment  | The detect columns, then `Mask-P`, `Mask-R`, `Mask-F1`, `Mask-mAP50`, `Mask-mAP75`, `Mask-mAP50-95` |
| semantic | `Class`, `Images`, `Pixels`, `IoU`, `mIoU` and `pixel_acc` (both global), `class_pixel_acc`         |
| pose     | The detect columns, then `Pose-P`, `Pose-R`, `Pose-F1`, `Pose-mAP50`, `Pose-mAP75`, `Pose-mAP50-95` |
| obb      | The detect columns                                                                                  |

Depth estimation returns a single row with `delta1`, `delta2`, `delta3`, `abs_rel`, `rmse`, and `silog`, and
classification a single row with `top1_acc` and `top5_acc`, or with `mAP` for
[multi-label](../tasks/classify.md#multi-label-classification) data.

```python
from ultralytics import YOLO

model = YOLO("yolo26n-seg.pt")
metrics = model.val(data="coco8-seg.yaml")
print(metrics.to_csv())  # one row per class, with box and mask metrics
```

## What's Next

Happy with the metrics? [Export the model](export.md) to a deployment format. If accuracy is off, [go back and retrain](train.md) with different [hyperparameters](../guides/hyperparameter-tuning.md) or more training data.

## FAQ

### How do I validate my YOLO26 model with Ultralytics?

To validate your YOLO26 model, you can use the Val mode provided by Ultralytics. For example, using the Python API, you can load a model and run validation with:

```python
from ultralytics import YOLO

# Load a model
model = YOLO("yolo26n.pt")

# Validate the model
metrics = model.val()
print(metrics.box.map)  # map50-95
```

Alternatively, you can use the command-line interface (CLI):

```bash
yolo detect val model=yolo26n.pt data=coco8.yaml
```

For further customization, you can adjust various arguments like `imgsz`, `batch`, and `conf` in both Python and CLI modes. Check the [Arguments for YOLO Model Validation](#arguments-for-yolo-model-validation) section for the full list of parameters.

### What metrics can I get from YOLO26 model validation?

YOLO26 model validation provides several key metrics to assess model performance. These include:

- mAP<sub>50</sub> ([mean Average Precision](https://www.ultralytics.com/blog/mean-average-precision-map-in-object-detection) at [IoU](https://www.ultralytics.com/glossary/intersection-over-union-iou) threshold 0.5)
- mAP<sub>75</sub> (mean Average Precision at IoU threshold 0.75)
- mAP<sub>50-95</sub> (mean Average Precision across multiple IoU thresholds from 0.5 to 0.95)

Using the Python API, you can access these metrics as follows:

```python
metrics = model.val()  # assumes `model` has been loaded
print(metrics.box.map)  # mAP50-95
print(metrics.box.map50)  # mAP50
print(metrics.box.map75)  # mAP75
print(metrics.box.maps)  # mAP50-95 per class; classes absent from the val set hold the overall mAP
print(metrics.box.ap_class_index)  # class indices that were actually evaluated
print(metrics.box.image_metrics)  # per-image metrics dictionary with precision, recall, F1, TP, FP, and FN
```

Review all of these metrics for a complete performance evaluation.

### Why are some classes missing from the validation report?

Check whether the split contains labels for those classes. For detection, use `metrics.box.ap_class_index` to identify the evaluated classes. Entries for absent classes in `metrics.box.maps` contain the overall mAP.

### Can I validate my YOLO26 model using a custom dataset?

Yes, you can validate your YOLO26 model using a [custom dataset](../datasets/index.md). Specify the `data` argument with the path to your dataset YAML, which should include the path to the [validation data](https://www.ultralytics.com/glossary/validation-data). Classification instead takes a dataset directory or a built-in dataset name (e.g., `imagenet10`), or a detection dataset YAML for [multi-label](../tasks/classify.md#multi-label-classification) models.

!!! note

    Validation is performed using the model's own class names, which you can view using `model.names`, and which may differ from those the dataset defines.

Example in Python:

```python
from ultralytics import YOLO

# Load a model
model = YOLO("yolo26n.pt")

# Validate with a custom dataset
metrics = model.val(data="path/to/your/custom_dataset.yaml")
print(metrics.box.map)  # map50-95
```

Example using CLI:

```bash
yolo val model=yolo26n.pt data=path/to/your/custom_dataset.yaml
```

For more customizable options during validation, see the [Example Validation with Arguments](#example-validation-with-arguments) section.

### How do I save validation results to a JSON file in YOLO26?

To save the validation results to a JSON file, you can set the `save_json` argument to `True` when running validation. This can be done in both the Python API and CLI.

Example in Python:

```python
from ultralytics import YOLO

# Load a model
model = YOLO("yolo26n.pt")

# Save validation results to JSON
metrics = model.val(save_json=True)
```

Example using CLI:

```bash
yolo val model=yolo26n.pt save_json=True
```

On detection datasets, `save_json=True` also reports small-, medium-, and large-object mAP through `faster-coco-eval`. Check the [Arguments for YOLO Model Validation](#arguments-for-yolo-model-validation) for more details.
