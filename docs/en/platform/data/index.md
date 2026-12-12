---
plans: [free, pro, enterprise]
comments: true
description: Prepare computer vision data in Ultralytics Platform. Upload, import, annotate, analyze, version, and export datasets for YOLO model training.
keywords: Ultralytics Platform, data management, datasets, annotation, YOLO, computer vision, data preparation, labeling
---

# Data Preparation

[Data preparation](https://academy.ultralytics.com/courses/dataset-readiness-for-yolo) is the foundation of successful [computer vision](https://www.ultralytics.com/glossary/computer-vision-cv) models. [Ultralytics Platform](https://platform.ultralytics.com) provides tools for managing your [training data](https://www.ultralytics.com/glossary/training-data), from upload through annotation to analysis.

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/kA09zsjZGdA"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> Get Started with Ultralytics Platform - Data
</p>

## Overview

The Data section of Ultralytics Platform helps you:

- **Upload** images, videos, and dataset files (ZIP, TAR including `.tar.gz`/`.tgz`, NDJSON)
- **Import from a URL** by pasting a direct link to an archive or NDJSON export, or from [Roboflow](../integrations/roboflow.md) and hosted [Label Studio](../integrations/label-studio.md)
- **Connect** [Google Cloud Storage](../integrations/google-cloud-storage.md), [Amazon S3](../integrations/amazon-s3.md), or [Azure Blob Storage](../integrations/azure-blob-storage.md) and use your data in place without uploading a copy
- **Keep pixels on premise** with Enterprise [On Premise](../integrations/on-premise.md) CPU/GPU workers
- **Annotate** with manual drawing tools and Smart annotation with SAM ([SAM 2.1](../../models/sam-2.md), [SAM 3](../../models/sam-3.md), or the default [SAM 3.1](../../models/sam-3.md#sam-31)), YOLO models, or [class-prompted models](https://platform.ultralytics.com/models) on datasets with 1–200 classes: [Ultralytics VLM1](annotation.md#ultralytics-vlm1) by default on detect, segment, and OBB datasets, and other hosted models or paid provider models on detection datasets
- **Manage classes** by renaming, recoloring, merging, and deleting them across the whole dataset
- **Expand** datasets with [Find Similar Images](datasets.md#find-similar-images) or [Generate Similar Images](datasets.md#generate-similar-images), then annotate the images you keep
- **Blur faces** in [existing images or future uploads](datasets.md#blur-faces)
- **Analyze** your data with statistics, visualizations, and clustering based on image [embeddings](https://www.ultralytics.com/glossary/embeddings)
- **Export** in [NDJSON format](../../datasets/detect/index.md#ultralytics-ndjson-format) for local training

![Ultralytics Platform Data Overview Sidebar Datasets](https://cdn.ul.run/i/a349cc731c3f6ac36ccac5617ab02d61.avif)<!-- screenshot -->

## Workflow

```mermaid
flowchart TD
    A([Upload]) --> B[Annotate]
    B --> C[Analyze]
    B --> D([Train])
```

| Stage        | Description                                                                                                                                                                                                                                                       |
| ------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Upload**   | Import images, videos, or archives with automatic processing                                                                                                                                                                                                      |
| **Annotate** | Label data with manual tools, or use Smart annotation with SAM (detect, segment, semantic, and OBB), YOLO, or class-prompted models on datasets with 1–200 classes — Ultralytics VLM1 on detect, segment, and OBB, other hosted or paid provider models on detect |
| **Analyze**  | View class distributions, spatial heatmaps, dimension statistics, and embedding clusters                                                                                                                                                                          |
| **Export**   | Download in [NDJSON format](../../datasets/detect/index.md#ultralytics-ndjson-format) for offline use                                                                                                                                                             |

## Supported Tasks

Ultralytics Platform datasets support all 7 YOLO task types:

| Task                                             | Description                                                     | Annotation Tool   |
| ------------------------------------------------ | --------------------------------------------------------------- | ----------------- |
| **[Detect](../../datasets/detect/index.md)**     | Object detection with bounding boxes                            | Rectangle tool    |
| **[Segment](../../datasets/segment/index.md)**   | Instance segmentation with pixel masks                          | Polygon tool      |
| **[Semantic](../../datasets/semantic/index.md)** | Semantic segmentation with per-class pixel regions              | Polygon tool      |
| **[Depth](../../datasets/depth/index.md)**       | Per-pixel metric depth maps                                     | Imported targets  |
| **[Classify](../../datasets/classify/index.md)** | Image-level classification                                      | Class selector    |
| **[Pose](../../datasets/pose/index.md)**         | Keypoint estimation with built-in and custom skeleton templates | Keypoint tool     |
| **[OBB](../../datasets/obb/index.md)**           | Oriented bounding boxes for rotated objects                     | Oriented box tool |

!!! info "Task Type Selection"

    The task type is set when creating a dataset and determines which annotation tools are available. You can change it later from the dataset header task selector, but incompatible annotations won't be displayed after switching. Switching to or from depth is only allowed while the dataset is empty — see [Edit Dataset](datasets.md#edit-dataset).

## Key Features

### Smart Storage

Ultralytics Platform manages storage efficiently:

- **Deduplication**: Identical images in the same data region are stored once
- **Integrity**: Uploads are verified for data integrity
- **Efficiency**: Clones reuse stored images instead of copying them, while still counting toward the destination workspace's storage quota

### Dataset URIs

Reference datasets using the `ul://` URI format (see [Using Platform Datasets](../api/index.md#using-platform-datasets)):

```bash
yolo train model=yolo26n.pt data=ul://username/datasets/my-dataset
```

This allows training on the platform's datasets from any machine with your [API key](../account/api-keys.md) configured.

!!! example "Use Platform Data from Python"

    ```python
    from ultralytics import YOLO

    model = YOLO("yolo26n.pt")
    model.train(data="ul://username/datasets/my-dataset", epochs=100)
    ```

### Dataset Versioning

Create immutable NDJSON snapshots of your dataset for reproducible training. Each version captures image counts, class counts, and annotation counts at the time of creation. See [Versions Tab](datasets.md#versions-tab) for details.

### Dataset Tabs

Dataset pages can show up to seven tabs, depending on the dataset state and your permissions:

| Tab          | Description                                                                  |
| ------------ | ---------------------------------------------------------------------------- |
| **Images**   | Browse images in grid, compact, or table view with annotation overlays       |
| **Classes**  | View, rename, recolor, merge, and delete classes with per-class label counts |
| **Charts**   | Automatic statistics: split distribution, class counts, heatmaps             |
| **Models**   | [Models](../train/models.md) trained on this dataset with metrics and status |
| **Comments** | Discussion thread                                                            |
| **Versions** | Create, compare, download, and restore immutable NDJSON snapshots            |
| **Errors**   | Images that failed processing with error details and fix guidance            |

`Classes` appears when the dataset has images and its task has classes, while `Charts` appears whenever it has images. `Comments` appears on public datasets. `Errors` appears only when processing failures exist. `Versions` appears when you have edit access, or in read-only mode when versions already exist.

### Clustering

Explore your dataset as an interactive 2D scatter plot where visually similar images sit close together — useful for surfacing clusters, duplicates, and outliers, and for inspecting how splits or classes are distributed across your data. Lasso a region or click a point to filter the gallery to those images. Analysis needs between 20 and 200,000 non-errored images. The same embeddings let you [find similar images](datasets.md#find-similar-images) in public, your own, and team datasets and add them to yours. See [Clustering](datasets.md#clustering) for details.

### Statistics and Visualization

The `Charts` tab provides automatic analysis including:

- **Split Distribution**: Donut chart of train/val/test image counts
- **Top Classes**: Donut chart of the 10 most frequent annotation classes
- **Image Dimensions**: Histogram of image width and height distribution (in pixels)
- **Image Dimensions 2D**: 2D heatmap of width vs height with aspect ratio guide lines
- **Annotation Locations**: 2D heatmap of bounding box center positions
- **Points per Instance**: Polygon vertex or keypoint count distribution (segment/pose datasets)

See the [Charts tab](datasets.md#charts-tab) for the full list.

## Quick Links

- [**Datasets**](datasets.md): Upload, manage, and export your training data
- [**Annotation**](annotation.md): Label data with manual and AI-assisted tools
- [**Cloud Training**](../train/cloud-training.md): Train models on your annotated datasets
- [**Dataset URI**](datasets.md#dataset-uri): Use `ul://` URIs to train from anywhere

## FAQ

### What file formats are supported for upload?

Ultralytics Platform supports:

**Images:** JPEG, PNG, WebP, BMP, TIFF, HEIC, AVIF, JP2, DNG, MPO (max 50MB each)

**Videos:** MP4, WebM, MOV, MKV, M4V (max 1GB, frames extracted at 1 FPS, max 100 frames)

**Dataset files:** ZIP or TAR archives including `.tar.gz` and `.tgz` (max 10GB on Free, 20GB on Pro, 50GB on Enterprise) containing images with optional [YOLO-format](../../datasets/detect/index.md#ultralytics-yolo-format), COCO JSON, or [LabelMe](../integrations/labelme.md) JSON labels, [semantic PNG masks](datasets.md#preparing-your-dataset), or [depth maps](../../datasets/depth/index.md#depth-map-format), plus [Ultralytics NDJSON](../../datasets/detect/index.md#ultralytics-ndjson-format) or [Labelbox](../integrations/labelbox.md) NDJSON exports

Any of these archive or NDJSON formats can also be imported by pasting a direct HTTP(S) link in the `URL` tab of the `New Dataset` dialog. Pascal VOC XML labels are detected but not imported.

### What is the maximum dataset size?

Storage limits depend on your plan:

| Plan       | Storage Limit |
| ---------- | ------------- |
| Free       | 100 GB        |
| Pro        | 500 GB        |
| Enterprise | Unlimited     |

Individual file limits: Images 50MB, Videos 1GB, datasets 10GB on Free / 20GB on Pro / 50GB on Enterprise

### Can I use my Platform datasets for local training?

Yes. Use the dataset URI format to train locally:

=== "CLI"

    ```bash
    yolo login YOUR_API_KEY # once, on any OS
    yolo train model=yolo26n.pt data=ul://username/datasets/my-dataset epochs=100
    ```

=== "Python"

    ```python
    import os

    os.environ["ULTRALYTICS_API_KEY"] = "YOUR_API_KEY"

    from ultralytics import YOLO

    model = YOLO("yolo26n.pt")
    model.train(data="ul://username/datasets/my-dataset", epochs=100)
    ```

Or export your dataset in [NDJSON format](../../datasets/detect/index.md#ultralytics-ndjson-format) to transfer its metadata, splits, annotations, and signed image URLs.
