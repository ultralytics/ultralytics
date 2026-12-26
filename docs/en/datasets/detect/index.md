---
title: "YOLO Object Detection Dataset Format"
comments: true
description: Learn the Ultralytics YOLO and NDJSON object detection dataset formats, browse supported datasets such as COCO and VisDrone, and convert COCO labels to YOLO.
keywords: Ultralytics, YOLO, object detection datasets, dataset formats, COCO, dataset conversion, training datasets
---

# Object Detection Datasets Overview

For [object detection](../../tasks/detect.md), store one row per object in a text file. Each row has a zero-based class ID followed by normalized box center coordinates, width, and height. Start with the [YOLO format](#ultralytics-yolo-format) or [convert COCO annotations](#port-or-convert-label-formats).

## Supported Dataset Formats

### Ultralytics YOLO format

The Ultralytics YOLO format is a dataset configuration format that allows you to define the dataset root directory, the relative paths to training/validation/testing image directories or `*.txt` files containing image paths, and a dictionary of class names. Here is an example:

!!! example "ultralytics/cfg/datasets/coco8.yaml"

    ```yaml
    --8<-- "ultralytics/cfg/datasets/coco8.yaml"
    ```

Each of `train`, `val`, and `test` accepts a directory, an image file, a list of directories or image files, or a UTF-8 `*.txt` file listing one image path per line (paths starting with `./` resolve relative to the `*.txt` file). A `*.txt` file is useful to train on a subset of a directory, skip unlabeled images, or combine images from multiple sources into one split.

!!! example "Image paths as a `*.txt` file"

    === "dataset.yaml"

        ```yaml
        path: datasets/coco8 # dataset root
        train: train.txt # a directory, an image, a list e.g. [images/a, images/b], or a *.txt file
        val: val.txt
        names:
            0: person
        ```

    === "train.txt"

        ```text
        ./images/im0.jpg
        ./images/im1.jpg
        /data/shared/im2.jpg
        ```

(Optional) `colors` gives each class a display color as a quoted `"#rrggbb"` string indexed by class id, e.g. `colors: ["#042aff", "#ff0000"]`. Trained and exported models keep these colors for their predictions; classes without one use the default [palette](../../reference/utils/plotting.md#ultralytics.utils.plotting.Colors). An NDJSON dataset record can carry the same `colors` field.

Labels for this format should be exported to YOLO format with one `*.txt` file per image. If there are no objects in an image, no `*.txt` file is required. The `*.txt` file should be formatted with one row per object in `class x_center y_center width height` format. [Bounding box](https://www.ultralytics.com/glossary/bounding-box) coordinates must be in **normalized xywh** format (from 0 to 1). If your boxes are in pixels, you should divide `x_center` and `width` by image width, and `y_center` and `height` by image height. Coordinates refer to the image as viewers display it, with its EXIF orientation applied, which is how Ultralytics reads every image. Class numbers should be zero-indexed (start with 0).

<p align="center"><img width="750" src="https://cdn.ul.run/i/19e1e6d0c5d85a19d97d5f3f731cdf83.avif" alt="YOLO labeled image with bounding boxes on persons and tie"></p>

The label file corresponding to the above image contains 2 persons (class `0`) and a tie (class `27`):

<p align="center"><img width="428" src="https://cdn.ul.run/i/f83deecdabe2c1c3131e718ae6040cb6.avif" alt="YOLO format label file with normalized coordinates"></p>

When using the Ultralytics YOLO format, organize your training and validation images and labels as shown in the [COCO8 dataset](coco8.md) example below.

<p align="center"><img width="800" src="https://cdn.ul.run/i/c83b6ccea4400a053c9e0a86d98e3517.avif" alt="YOLO dataset directory structure with train and val folders"></p>

#### Usage Example

Here's how you can use YOLO format datasets to train your model:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a model
        model = YOLO("yolo26n.pt")  # load a pretrained model (recommended for training)

        # Train the model
        results = model.train(data="coco8.yaml", epochs=100, imgsz=640)
        ```

    === "CLI"

        ```bash
        # Start training from a pretrained *.pt model
        yolo detect train data=coco8.yaml model=yolo26n.pt epochs=100 imgsz=640
        ```

### Ultralytics NDJSON format

The NDJSON (Newline Delimited JSON) format provides an alternative way to define datasets for Ultralytics YOLO models. This format stores dataset metadata and annotations in a single file where each line contains a separate JSON object.

An NDJSON dataset file contains:

1. **Dataset record** (first line): Contains dataset metadata including task type, class names, and general information
2. **Image records** (subsequent lines): Contains individual image data including dimensions, annotations, and file paths

!!! example "NDJSON Example"

    === "Dataset record (line 1)"

        ```json
        {
            "type": "dataset",
            "task": "detect",
            "name": "Example",
            "description": "COCO NDJSON example dataset",
            "url": "https://platform.ultralytics.com/user/datasets/example",
            "class_names": { "0": "person", "1": "bicycle", "2": "car" },
            "bytes": 426342,
            "version": 0,
            "created_at": "2024-01-01T00:00:00Z",
            "updated_at": "2025-01-01T00:00:00Z"
        }
        ```

    === "Detect"

        ```json
        {
            "type": "image",
            "file": "image1.jpg",
            "url": "https://www.url.com/path/to/image1.jpg",
            "width": 640,
            "height": 480,
            "split": "train",
            "metadata": {
                "aircraft": { "family": "A350", "section": "wing" },
                "inspectionStatus": "reviewed"
            },
            "annotations": {
                "boxes": [
                    [0, 0.525, 0.376, 0.284, 0.418],
                    [1, 0.735, 0.298, 0.193, 0.337]
                ]
            }
        }
        ```

        Format: `[class_id, x_center, y_center, width, height]`

    === "Segment"

        ```json
        {
            "type": "image",
            "file": "image1.jpg",
            "url": "https://www.url.com/path/to/image1.jpg",
            "width": 640,
            "height": 480,
            "split": "train",
            "annotations": {
                "segments": [
                    [0, 0.681, 0.485, 0.67, 0.487, 0.676, 0.487, 0.688, 0.515],
                    [1, 0.422, 0.315, 0.438, 0.33, 0.445, 0.328, 0.45, 0.32]
                ]
            }
        }
        ```

        Format: `[class_id, x1, y1, x2, y2, x3, y3, ...]`

    === "Depth"

        The dataset record declares the PNG scale once:

        ```json
        { "type": "dataset", "task": "depth", "depth_scale": 1000 }
        ```

        Each image record adds the URL of its paired uint16 depth PNG:

        ```json
        {
            "type": "image",
            "file": "image1.jpg",
            "url": "https://www.url.com/path/to/image1.jpg",
            "width": 640,
            "height": 480,
            "split": "train",
            "depth": { "url": "https://www.url.com/path/to/image1.png" }
        }
        ```

        `depth_scale` is optional and defaults to `1000`; see the [depth map format](../depth/index.md#depth-map-format).

    === "Classify"

        ```json
        {
            "type": "image",
            "file": "image1.jpg",
            "url": "https://www.url.com/path/to/image1.jpg",
            "width": 640,
            "height": 480,
            "split": "train",
            "annotations": {
                "classification": [0]
            }
        }
        ```

        Format: `[class_id]`

    === "Pose"

        ```json
        {
            "type": "image",
            "file": "image1.jpg",
            "url": "https://www.url.com/path/to/image1.jpg",
            "width": 640,
            "height": 480,
            "split": "train",
            "annotations": {
                "pose": [
                    [0, 0.523, 0.376, 0.283, 0.418, 0.374, 0.169, 2, 0.364, 0.178, 2],
                    [0, 0.735, 0.298, 0.193, 0.337, 0.412, 0.225, 2, 0.408, 0.231, 2]
                ]
            }
        }
        ```

        Format: `[class_id, x_center, y_center, width, height, x1, y1, v1, x2, y2, v2, ...]`

        Keypoints follow bbox as repeated `(x, y, v)` triplets where `v` is visibility: 0=not labeled, 1=labeled but occluded, 2=labeled and visible. The keypoint count is dataset-specific (e.g., COCO pose has 17 keypoints = 51 values after bbox).

    === "OBB"

        ```json
        {
            "type": "image",
            "file": "image1.jpg",
            "url": "https://www.url.com/path/to/image1.jpg",
            "width": 640,
            "height": 480,
            "split": "train",
            "annotations": {
                "obb": [
                    [0, 0.48, 0.352, 0.568, 0.356, 0.572, 0.4, 0.484, 0.396],
                    [1, 0.711, 0.274, 0.759, 0.278, 0.755, 0.322, 0.707, 0.318]
                ]
            }
        }
        ```

        Format: `[class_id, x1, y1, x2, y2, x3, y3, x4, y4]`

        The four corner points define the oriented bounding box in clockwise order starting from the top-left corner. All coordinates are normalized (0-1).

#### Custom image metadata

Each image record may include a `metadata` JSON object for application-specific context such as capture conditions, equipment identifiers, or review status. Nested values are supported. When imported into Ultralytics Platform, the metadata is stored with that image and can be viewed or edited from its fullscreen information panel.

```json
{
    "type": "image",
    "file": "airbus-wing.jpg",
    "url": "https://example.com/airbus-wing.jpg",
    "split": "train",
    "metadata": {
        "aircraft": { "family": "A350", "section": "wing" },
        "inspectionStatus": "reviewed"
    }
}
```

Platform limits top-level metadata keys to 128 characters, each image's serialized metadata object to 500,000 characters, and the combined effective metadata in one NDJSON import to 500,000 characters.

#### Usage Example

To use an NDJSON dataset with YOLO26, simply specify the path to the `.ndjson` file:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a model
        model = YOLO("yolo26n.pt")

        # Train using NDJSON dataset
        results = model.train(data="path/to/dataset.ndjson", epochs=100, imgsz=640)
        ```

    === "CLI"

        ```bash
        # Start training with NDJSON dataset
        yolo detect train data=path/to/dataset.ndjson model=yolo26n.pt epochs=100 imgsz=640
        ```

#### Advantages of NDJSON format

- **Single file**: All dataset information contained in one file
- **Streaming**: Can process large datasets line-by-line without loading everything into memory
- **Cloud integration**: Supports remote image URLs for cloud-based training
- **Extensible**: Easy to add custom metadata fields
- **Version control**: Single file format works well with git and version control systems

## Supported Datasets

Here is a list of the supported datasets and a brief description for each. Most of these datasets are also hosted on [Ultralytics Platform](https://platform.ultralytics.com), where you can browse the images and annotations, view dataset statistics, and clone them for cloud training.

- [African-wildlife](african-wildlife.md): A dataset featuring images of African wildlife, including buffalo, elephant, rhino, and zebra.
- [Argoverse](argoverse.md): The Argoverse-HD 2D detection dataset of 54,446 urban autonomous-driving images across 8 road-object classes.
- [Brain-tumor](brain-tumor.md): A dataset for detecting brain tumors in brain MRI images, labeled with tumor bounding boxes in a single class.
- [COCO](coco.md): Common Objects in Context (COCO) is a large-scale object detection, segmentation, and captioning dataset with 80 object categories.
- [COCO8](coco8.md): A smaller subset of the first 8 images from COCO train2017, 4 for training and 4 for validation, suitable for quick tests.
- [COCO8-Grayscale](coco8-grayscale.md): A grayscale version of COCO8 created by converting RGB to grayscale, useful for single-channel model evaluation.
- [COCO8-Multispectral](coco8-multispectral.md): A 10-channel multispectral version of COCO8 created by interpolating RGB wavelengths, useful for spectral-aware model evaluation.
- [COCO12-Formats](coco12-formats.md): A test dataset with 12 images covering 12 supported image formats (AVIF, BMP, DNG, HEIC, JP2, JPEG, JPG, MPO, PNG, TIF, TIFF, WebP) for validating image loading pipelines.
- [COCO16](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco16.zip): A subset of the first 16 images from COCO train2017 (8 train + 8 val), suitable for quick tests.
- [COCO32](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco32.zip): A subset of the first 32 images from COCO train2017 (16 train + 16 val), suitable for quick tests.
- [COCO64](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco64.zip): A subset of the first 64 images from COCO train2017 (32 train + 32 val), suitable for quick tests.
- [COCO128](coco128.md): A smaller subset of the first 128 images from COCO train2017, suitable for tests.
- [Construction-PPE](construction-ppe.md): A dataset featuring construction site workers with labeled safety gear such as helmets, vests, gloves, boots, and goggles, including missing-equipment annotations like `no_helmet` and `no_goggle` for real-world compliance monitoring.
- [Global Wheat 2020](globalwheat2020.md): A dataset containing images of wheat heads for the Global Wheat Challenge 2020.
- [HomeObjects-3K](homeobjects-3k.md): A dataset of indoor household items including beds, chairs, TVs, and more—ideal for applications in smart home automation, robotics, augmented reality, and room layout analysis.
- [KITTI](kitti.md): A dataset featuring real-world driving scenes with stereo, LiDAR, and GPS/IMU data, used here for **2D object detection** tasks such as identifying cars, pedestrians, and cyclists in urban, rural, and highway environments.
- [KITTI Stereo 3D](kitti-stereo.md): A specialized format for **stereo-based 3D object detection** using the KITTI dataset, with an 18-value label format including stereo 2D boxes, 3D dimensions, orientation, camera coordinates, and occlusion attributes.
- [LVIS](lvis.md): A large-scale object detection and instance segmentation dataset with 1,203 object categories.
- [Medical-pills](medical-pills.md): A dataset featuring images of medical pills, annotated for applications such as pharmaceutical quality assurance, pill sorting, and regulatory compliance.
- [Objects365](objects365.md): A high-quality, large-scale dataset for object detection with 365 object categories and over 1.7M training images.
- [OpenImagesV7](open-images-v7.md): A comprehensive dataset by Google with 1.7M train images and 42k validation images.
- [Roboflow 100](roboflow-100.md): A diverse object detection benchmark with 100 datasets spanning seven imagery domains for comprehensive model evaluation.
- [Signature](signature.md): A dataset featuring images of various documents with annotated signatures, supporting document verification and fraud detection research.
- [SKU-110K](sku-110k.md): A dataset featuring dense object detection in retail environments with over 11K images and 1.7 million bounding boxes.
- [Songdo Vision](songdo-vision.md): A dataset of 5,419 4K bird's-eye-view drone images with 274,190 vehicle boxes in 4 classes for high-altitude traffic monitoring.
- [TT100K](tt100k.md): The Tsinghua-Tencent 100K (TT100K) traffic sign dataset with 16,817 street-view images across 221 sign categories for detection and classification.
- [Ultralytics Benchmark](ultralytics-benchmark.md): A first-party benchmark suite of 37 curated detection datasets across medical, aerial, industrial, retail, and other domains, with a fixed protocol for measuring real-world model generalization.
- [VisDrone](visdrone.md): A dataset containing object detection and multi-object tracking data from drone-captured imagery with over 10K images and video sequences.
- [VOC](voc.md): The Pascal Visual Object Classes (VOC) dataset for object detection and segmentation with 20 object classes and over 21K images.
- [xView](xview.md): A dataset for object detection in overhead imagery with 60 object categories and over 1 million annotated objects.

### Adding your own dataset

If you have your own dataset and would like to use it for training detection models with Ultralytics YOLO format, ensure that it follows the format specified above under "Ultralytics YOLO format". Convert your annotations to the required format and specify the paths, number of classes, and class names in the YAML configuration file.

## Port or Convert Label Formats

### COCO Dataset Format to YOLO Format

You can convert labels from the popular [COCO dataset](coco.md) format to the YOLO format using the following code snippet:

!!! example

    === "Python"

        ```python
        from ultralytics.data.converter import convert_coco

        convert_coco(labels_dir="path/to/coco/annotations/")
        ```

This conversion tool can be used to convert the COCO dataset or any dataset in the COCO format to the Ultralytics YOLO format. The process transforms the JSON-based COCO annotations into the simpler text-based YOLO format, making it compatible with [Ultralytics YOLO models](../../models/yolo26.md). For the full workflow — including class ID mapping, directory layout, and segmentation or pose annotations — see [Convert COCO Annotations to YOLO](../../guides/coco-to-yolo.md).

Remember to double-check if the dataset you want to use is compatible with your model and follows the necessary format conventions. Properly formatted datasets are crucial for training successful [object detection](https://www.ultralytics.com/glossary/object-detection) models.

## What's Next

With your dataset formatted, [start training your model](../../modes/train.md). Not sure which pretrained model to start from? Compare options in the [YOLO26 model family](../../models/yolo26.md).

## FAQ

### What is the Ultralytics YOLO dataset format and how to structure it?

The Ultralytics YOLO format is a structured configuration for defining datasets in your training projects. It involves setting paths to your training, validation, and testing images and corresponding labels. For example:

```yaml
--8<-- "ultralytics/cfg/datasets/coco8.yaml"
```

Labels are saved in `*.txt` files with one file per image, formatted as `class x_center y_center width height` with normalized coordinates. For a detailed guide, see the [COCO8 dataset example](coco8.md).

### How do I convert a COCO dataset to the YOLO format?

You can convert a COCO dataset to the YOLO format using the [Ultralytics conversion tools](../../reference/data/converter.md). Here's a quick method:

```python
from ultralytics.data.converter import convert_coco

convert_coco(labels_dir="path/to/coco/annotations/")
```

This code [converts your COCO annotations to YOLO format](#port-or-convert-label-formats) so you can train Ultralytics YOLO models on them.

### Which datasets are supported by Ultralytics YOLO for object detection?

Ultralytics YOLO supports a wide range of datasets, including:

- [Argoverse](argoverse.md)
- [COCO](coco.md)
- [LVIS](lvis.md)
- [COCO8](coco8.md)
- [Global Wheat 2020](globalwheat2020.md)
- [Objects365](objects365.md)
- [OpenImagesV7](open-images-v7.md)

Each dataset page provides detailed information on the structure and usage tailored for efficient YOLO26 training. Explore the full list in the [Supported Datasets](#supported-datasets) section.

### How do I start training a YOLO26 model using my dataset?

To start training a YOLO26 model, ensure your dataset is formatted correctly and the paths are defined in a YAML file. Use the following script to begin training:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n.pt")  # Load a pretrained model
        results = model.train(data="path/to/your_dataset.yaml", epochs=100, imgsz=640)
        ```

    === "CLI"

        ```bash
        yolo detect train data=path/to/your_dataset.yaml model=yolo26n.pt epochs=100 imgsz=640
        ```

### Where can I find practical examples of using Ultralytics YOLO for object detection?

Ultralytics provides many examples and practical guides for using YOLO in diverse applications. Visit the [Ultralytics Blog](https://www.ultralytics.com/blog) for case studies, detailed tutorials, and community stories covering object detection, segmentation, and more. For specific examples, check the [Predict mode](../../modes/predict.md) page in the documentation.

### Can I use these detection datasets in a commercial product?

Commercial use depends on the dataset. Check the dataset's documentation and the original source for applicable terms. If the terms are unclear, ask the dataset provider before commercial use. The dataset's terms are separate from the license of the Ultralytics YOLO models you train on it, which are AGPL-3.0 by default. If you use those models in a project you keep closed-source, you need an Ultralytics Enterprise License. This applies unless you hold rights to use Ultralytics YOLO under a separate agreement with Ultralytics or one of its authorized licensees. The AGPL-3.0 route means open-sourcing your entire project under AGPL-3.0. The [license checker for detection models](https://www.ultralytics.com/license#license-qualification-survey) recommends a license for your use case in a few questions.
