---
comments: true
description: Import an existing Roboflow dataset into Ultralytics Platform or use a YOLO export to train and validate an Ultralytics YOLO26 model locally.
keywords: Roboflow, Ultralytics Platform, Ultralytics YOLO, YOLO26, dataset import, dataset export, data.yaml
title: Train Ultralytics YOLO on Roboflow Datasets
---

# Train Ultralytics YOLO on Roboflow Datasets

If your images and labels are already in Roboflow, you can import a dataset version into [Ultralytics Platform](../platform/integrations/roboflow.md) or train locally from a YOLO export. For a new dataset, [annotate your images in Platform](../platform/data/annotation.md) and train on the same dataset without exporting it.

!!! question "Licensing"

    Ultralytics offers two licensing options to accommodate different use cases:

    - **AGPL-3.0 License**: This [OSI-approved open-source license](https://www.ultralytics.com/legal/agpl-3-0-software-license) is ideal for students and enthusiasts, promoting open collaboration and knowledge sharing. See the [LICENSE](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) file for more details.
    - **Enterprise License**: For development and production use, this license enables integration of Ultralytics software and AI models into business products and services, including internal tools, automated workflows, and production deployments, bypassing the open-source requirements of AGPL-3.0. To get started, please contact us via [Ultralytics Licensing](https://www.ultralytics.com/license).

    For more details see the [Ultralytics Licensing page](https://www.ultralytics.com/license).

## Import a Roboflow Dataset into Ultralytics Platform

1. Open **Settings > Integrations > Roboflow** in Platform. Connect your workspace and [select the datasets to import](../platform/integrations/roboflow.md#import-from-roboflow).
2. Open the imported dataset under **Datasets**. When processing finishes, check the class names, sample annotations, and training and validation splits.
3. Correct any labels in the [annotation editor](../platform/data/annotation.md), then start a [training run](../platform/train/cloud-training.md#training-dialog) with a model that matches the dataset task.

Platform imports the latest generated version of each selected project. To reproduce an experiment with an older version, use that version's export.

## Train Locally from a Roboflow Export

For an object detection project, open the dataset version in Roboflow, click **Export Dataset**, and download the YOLO-format archive. Extract it and check that the `train` and `val` paths in [data.yaml](../datasets/detect/index.md#ultralytics-yolo-format) point to the extracted image folders. The class IDs in the label files must match the order of the class names in the YAML file.

Run the following command from the folder containing `data.yaml` after [installing Ultralytics](../quickstart.md).

```bash
yolo detect train model=yolo26n.pt data=data.yaml epochs=50 imgsz=640
```

Use the [validation metrics](../guides/yolo-performance-metrics.md) to check performance by class. Inspect images from classes the model often confuses before collecting more data.

## FAQ

### Do I need to relabel images when moving from Roboflow to Ultralytics Platform?

No. The [Roboflow import](../platform/integrations/roboflow.md#supported-task-types) transfers images and annotations for object detection, instance segmentation, single-label classification, and keypoint detection. Verify a sample of each class after import.

### Why is my Roboflow project missing from the import preview?

Check that the project has a generated version and a supported task type. If the preview could not determine the archive size, retry after the export finishes. See [Roboflow import troubleshooting](../platform/integrations/roboflow.md#faq).

### How do I export my YOLO26 dataset from Roboflow?

Select the dataset version, click **Export Dataset**, and choose the YOLO format for your task. For detection, [check the exported paths and train locally](#train-locally-from-a-roboflow-export). If you already have the archive, you can also [upload it directly to Platform](../platform/data/datasets.md#upload-dataset).

### Can I deploy a YOLO26 model trained on a Roboflow dataset?

Yes. The dataset source does not determine the deployment target. Use [Platform inference or dedicated endpoints](../platform/deploy/index.md#deployment-options) for a model in your workspace, or [export your trained model](../modes/export.md) for your target runtime.
