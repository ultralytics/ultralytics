---
title: "YOLO Oriented Bounding Box Dataset Format"
comments: true
description: Learn the YOLO OBB label format, dataset YAML setup, DOTA-to-YOLO conversion, and supported oriented bounding box datasets such as DOTA for Ultralytics YOLO.
keywords: Oriented Bounding Box, OBB Datasets, YOLO, Ultralytics, Object Detection, Dataset Formats
---

# Oriented Bounding Box (OBB) Datasets Overview

For [oriented detection](../../tasks/obb.md), label each object with a class ID and the four corners of its rotated box. See the [normalized coordinates](#yolo-obb-format) or [convert DOTA annotations](#convert-label-formats). The [Academy lesson on oriented boxes](https://academy.ultralytics.com/courses/beyond-detection/oriented-bounding-boxes) shows when rotation matters.

## Supported OBB Dataset Formats

### YOLO OBB Format

The YOLO OBB format designates bounding boxes by their four corner points with coordinates normalized between 0 and 1. It follows this format:

```text
class_index x1 y1 x2 y2 x3 y3 x4 y4
```

List the corners in order around the object, starting at any of them. For training, YOLO converts them to the smallest rotated [bounding box](https://www.ultralytics.com/glossary/bounding-box) in `xywhr` format: center point (xy), width, height, and rotation, with the [longer side as the width](../../tasks/obb.md#train). The first corner does not mark the front of an object. To predict a direction, see [how to predict the heading](../../tasks/obb.md#how-do-i-predict-an-objects-heading-over-the-full-360).

<p align="center"><img width="800" src="https://cdn.ul.run/i/d8afded69a70a2bd2a033a6064dd4900.avif" alt="Oriented bounding box annotation format examples"></p>

An example of a `*.txt` label file for the above image, which contains an object of class `0` in OBB format, could look like:

```text
0 0.780811 0.743961 0.782371 0.74686 0.777691 0.752174 0.776131 0.749758
```

### Dataset YAML format

The Ultralytics framework uses a YAML file format to define the dataset and model configuration for training OBB models. Here is an example of the YAML format used for defining an OBB dataset:

!!! example "ultralytics/cfg/datasets/dota8.yaml"

    ```yaml
    --8<-- "ultralytics/cfg/datasets/dota8.yaml"
    ```

Each of `train`, `val`, and `test` accepts a directory, an image file, a list of directories or image files, or a UTF-8 `*.txt` file listing one image path per line (paths starting with `./` resolve relative to the `*.txt` file). A `*.txt` file is useful to train on a subset of a directory, skip unlabeled images, or combine images from multiple sources into one split.

!!! example "Image paths as a `*.txt` file"

    === "dataset.yaml"

        ```yaml
        path: datasets/dota8 # dataset root
        train: train.txt # a directory, an image, a list e.g. [images/a, images/b], or a *.txt file
        val: val.txt
        names:
            0: plane
        ```

    === "train.txt"

        ```text
        ./images/im0.jpg
        ./images/im1.jpg
        /data/shared/im2.jpg
        ```

## Usage

To train a model using these OBB formats:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a pretrained YOLO26n-OBB model
        model = YOLO("yolo26n-obb.pt")

        # Train the model on the DOTAv1 dataset
        results = model.train(data="DOTAv1.yaml", epochs=100, imgsz=1024)
        ```

    === "CLI"

        ```bash
        # Train a pretrained YOLO26n-OBB model on the DOTAv1 dataset
        yolo obb train data=DOTAv1.yaml model=yolo26n-obb.pt epochs=100 imgsz=1024
        ```

## Supported Datasets

Currently, the following datasets with oriented bounding boxes are supported. Most of these datasets are also hosted on [Ultralytics Platform](https://platform.ultralytics.com), where you can browse the images and annotations, view dataset statistics, and clone them for cloud training.

- [DOTA-v1](dota-v2.md#dota-v10): The first version of the DOTA dataset, providing a comprehensive set of aerial images with oriented bounding boxes for object detection.
- [DOTA-v1.5](dota-v2.md#dota-v15): An intermediate version of the DOTA dataset, offering additional annotations and improvements over DOTA-v1 for enhanced object detection tasks.
- [DOTA-v2](dota-v2.md#dota-v20): DOTA (A Large-scale Dataset for Object Detection in Aerial Images) version 2, emphasizes detection from aerial perspectives and contains oriented bounding boxes with 1.7 million instances and 11,268 images.
- [DOTA8](dota8.md): A small, 8-image subset of the full DOTA dataset suitable for testing workflows and Continuous Integration (CI) checks of OBB training in the `ultralytics` repository.
- [DOTA8 Multispectral](https://platform.ultralytics.com/ultralytics/datasets/dota8-multispectral): An 8-image, 10-channel TIFF subset for testing multispectral OBB training on Ultralytics Platform.
- [DOTA128](dota128.md): A 128-image subset of the DOTA dataset with all images in the train folder (used for both train and val), providing a good balance between size and diversity for testing OBB models.
- [Scene Text](scene-text.md): A 65,325-image dataset combining COCO-Text and HierText with 1.29 million legible word polygons for scene-text OBB training.
- [Songdo Vision OBB](songdo-vision-obb.md): The Songdo Vision drone images with 274,190 oriented vehicle boxes, for rotated vehicle detection in high-altitude traffic scenes.

### Incorporating your own OBB dataset

For those looking to introduce their own datasets with oriented bounding boxes, ensure compatibility with the "YOLO OBB format" mentioned above. Convert your annotations to this required format and detail the paths, classes, and class names in a corresponding YAML configuration file.

## Convert Label Formats

### DOTA Dataset Format to YOLO OBB Format

Transitioning labels from the DOTA dataset format to the YOLO OBB format can be achieved with this script:

!!! example

    === "Python"

        ```python
        from ultralytics.data.converter import convert_dota_to_yolo_obb

        convert_dota_to_yolo_obb("path/to/DOTA")
        ```

This conversion makes DOTA-format datasets compatible with the [Ultralytics YOLO](../../models/yolo26.md) OBB format.

Validate that the converted dataset follows the YOLO OBB format conventions before training; a correctly structured dataset is essential for training accurate [object detection](https://www.ultralytics.com/glossary/object-detection) models with oriented bounding boxes.

## FAQ

### What are Oriented Bounding Boxes (OBB) and how are they used in Ultralytics YOLO models?

[Oriented Bounding Boxes (OBB)](https://www.ultralytics.com/blog/what-is-oriented-bounding-box-obb-detection-a-quick-guide) are a type of bounding box annotation where the box can be rotated to align more closely with the object being detected, rather than just being axis-aligned. This is particularly useful in aerial or satellite imagery where objects might not be aligned with the image axes. In [Ultralytics YOLO](../../tasks/obb.md) models, OBBs are represented by their four corner points in the YOLO OBB format. This allows for more accurate object detection since the bounding boxes can rotate to fit the objects better.

### How do I convert my existing DOTA dataset labels to YOLO OBB format for use with Ultralytics YOLO26?

You can convert DOTA dataset labels to YOLO OBB format using the [`convert_dota_to_yolo_obb`](../../reference/data/converter.md) function from Ultralytics. This conversion makes the labels compatible with Ultralytics YOLO OBB models. Here's a quick example:

```python
from ultralytics.data.converter import convert_dota_to_yolo_obb

convert_dota_to_yolo_obb("path/to/DOTA")
```

This script will reformat your DOTA annotations into a YOLO-compatible format.

### How do I train a YOLO26 model with oriented bounding boxes (OBB) on my dataset?

Training a YOLO26 model with OBBs involves ensuring your dataset is in the YOLO OBB format and then using the [Ultralytics API](../../usage/python.md) to train the model. Here's an example in both Python and CLI:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Create a new YOLO26n-OBB model from scratch
        model = YOLO("yolo26n-obb.yaml")

        # Train the model on the custom dataset
        results = model.train(data="your_dataset.yaml", epochs=100, imgsz=640)
        ```

    === "CLI"

        ```bash
        # Train a new YOLO26n-OBB model on the custom dataset
        yolo obb train data=your_dataset.yaml model=yolo26n-obb.yaml epochs=100 imgsz=640
        ```

Training on OBB annotations lets the model fit rotated objects more tightly, improving detection [accuracy](https://www.ultralytics.com/glossary/accuracy).

### What datasets are currently supported for OBB training in Ultralytics YOLO models?

Currently, Ultralytics supports the following datasets for OBB training:

- [DOTA-v1](dota-v2.md#dota-v10): The first version of the DOTA dataset, providing a comprehensive set of aerial images with oriented bounding boxes for object detection.
- [DOTA-v1.5](dota-v2.md#dota-v15): An intermediate version of the DOTA dataset, offering additional annotations and improvements over DOTA-v1 for enhanced object detection tasks.
- [DOTA-v2](dota-v2.md#dota-v20): This dataset includes 1.7 million instances with oriented bounding boxes and 11,268 images, primarily focusing on aerial object detection.
- [DOTA8](dota8.md): A smaller, 8-image subset of the DOTA dataset used for testing and [continuous integration](../../help/CI.md) (CI) checks.
- [DOTA128](dota128.md): A 128-image subset with all images in the train folder (used for both train and val), offering more diversity than DOTA8 while remaining manageable for initial OBB model development and experimentation.
- [Scene Text](scene-text.md): COCO-Text and HierText combined into a single-class scene-text dataset with rotated and multi-point word annotations.
- [Songdo Vision OBB](songdo-vision-obb.md): 5,419 4K bird's-eye-view drone images of urban traffic with oriented boxes for cars, buses, trucks, and motorcycles.

These datasets are tailored for scenarios where OBBs offer a significant advantage, such as aerial and [satellite image analysis](https://www.ultralytics.com/glossary/satellite-image-analysis).

### Can I use my own dataset with oriented bounding boxes for YOLO26 training, and if so, how?

Yes, you can use your own dataset with oriented bounding boxes for YOLO26 training. Ensure your dataset annotations are converted to the YOLO OBB format, which involves defining bounding boxes by their four corner points. You can then create a [YAML configuration file](../../usage/cfg.md) specifying the dataset paths, classes, and other necessary details. For more information on creating and configuring your datasets, refer to the [Supported Datasets](#supported-datasets) section.
