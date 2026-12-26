---
title: African Wildlife Detection Dataset
comments: true
creator:
    name: Bianca Ferreira
    type: Person
    url: https://www.kaggle.com/datasets/biancaferreira/african-wildlife
license:
    name: CC-BY-4.0
    url: https://creativecommons.org/licenses/by/4.0/
description: Train YOLO object detection models on the African Wildlife Dataset — 1,463 images across 4 classes (buffalo, elephant, rhino, zebra) with automatic download.
keywords: African Wildlife Dataset, object detection, computer vision, YOLO26, buffalo, elephant, rhino, zebra, wildlife conservation, animal detection
---

# African Wildlife Dataset

The Ultralytics African Wildlife Dataset is an [object detection](../../tasks/detect.md) dataset of 1,463 images across 4 animal classes — buffalo, elephant, rhino, and zebra — commonly found in South African nature reserves. The images are pre-split into 1,027 training, 220 validation, and 216 test images, and the dataset downloads automatically (~100 MB) the first time you train. It is a compact, ready-to-use benchmark for training [computer vision](https://www.ultralytics.com/glossary/computer-vision-cv) models for wildlife monitoring, conservation, and ecological research.

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/EXYB-dbgJjY"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> How to Train Ultralytics YOLO26 on the African Wildlife Dataset | Inference, Metrics & ONNX Export 🐘
</p>

## Dataset Structure

The dataset keeps one copy of each identical image and groups close crops of the same wildlife photograph in one split. If you previously downloaded this dataset, rename the local `african-wildlife` folder under `datasets_dir` (see `yolo settings`). The next training run with `data=african-wildlife.yaml` downloads the updated splits and annotations.

The Ultralytics African Wildlife Dataset contains **1,463 images** across **4 classes** (buffalo, elephant, rhino, and zebra), pre-split into three subsets:

- **Training set**: 1,027 images, each with corresponding annotations.
- **Validation set**: 220 images, each with paired annotations.
- **Testing set**: 216 images, each with paired annotations.

!!! tip "Automatic download"

    The African Wildlife Dataset (~100 MB) downloads automatically the first time you start training, so no manual download or preparation is required.

Explore [African Wildlife on Ultralytics Platform](https://platform.ultralytics.com/ultralytics/datasets/african-wildlife) to browse the images with their annotation overlays, view the class distribution and bounding-box heatmaps in the **Charts** tab, and clone it to train your own model in the cloud.

## Applications

The Ultralytics African Wildlife Dataset supports a range of object detection applications:

- **Wildlife conservation** — detect and count buffalo, elephant, rhino, and zebra to support [animal population monitoring](https://www.ultralytics.com/blog/ai-in-wildlife-conservation) in nature reserves and protected areas.
- **Ecological research** — study species distribution and behavior across different habitats.
- **Anti-poaching surveillance** — flag animals in camera-trap or drone footage over large protected areas.
- **Education and prototyping** — a compact four-class dataset for learning [model training](../../modes/train.md) and [prediction](../../modes/predict.md).

## Dataset YAML

A YAML file defines the dataset configuration, including paths, classes, and other pertinent details. For the African Wildlife Dataset, the `african-wildlife.yaml` file is located at [https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/african-wildlife.yaml](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/african-wildlife.yaml).

!!! example "ultralytics/cfg/datasets/african-wildlife.yaml"

    ```yaml
    --8<-- "ultralytics/cfg/datasets/african-wildlife.yaml"
    ```

## Usage

To [train](../../modes/train.md) a [YOLO26n](https://platform.ultralytics.com/ultralytics/yolo26/yolo26n) model on the African Wildlife Dataset for 100 [epochs](https://www.ultralytics.com/glossary/epoch) with an image size of 640, use the provided code samples.

!!! example "Train Example"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a model
        model = YOLO("yolo26n.pt")  # load a pretrained model (recommended for training)

        # Train the model
        results = model.train(data="african-wildlife.yaml", epochs=100, imgsz=640)
        ```

    === "CLI"

        ```bash
        # Start training from a pretrained *.pt model
        yolo detect train data=african-wildlife.yaml model=yolo26n.pt epochs=100 imgsz=640
        ```

Once trained, run inference with the fine-tuned model on new images:

!!! example "Inference Example"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a model
        model = YOLO("path/to/best.pt")  # load an African wildlife fine-tuned model

        # Inference using the model
        results = model.predict("https://ultralytics.com/assets/african-wildlife-sample.jpg")
        ```

    === "CLI"

        ```bash
        # Start prediction with a finetuned *.pt model
        yolo detect predict model='path/to/best.pt' imgsz=640 source="https://ultralytics.com/assets/african-wildlife-sample.jpg"
        ```

## Sample Images and Annotations

The African Wildlife Dataset comprises a wide variety of images showing diverse animal species and their natural habitats. Below are examples of images from the dataset, each accompanied by its corresponding annotations.

![African wildlife dataset sample image](https://cdn.ul.run/i/8ff389dba1e205ab981da75cfe2f25d9.avif)

- **Mosaiced Image**: This training batch combines multiple dataset images into one through mosaicing, a [data augmentation](https://www.ultralytics.com/glossary/data-augmentation) technique that increases batch diversity and helps the model generalize across different object sizes, aspect ratios, and contexts.

## Citations, License and Acknowledgments

We'd like to thank the original dataset author, [Bianca Ferreira](https://www.kaggle.com/datasets/biancaferreira/african-wildlife), for releasing this dataset to the community. The Ultralytics team has updated and adapted it internally for use with [Ultralytics YOLO](https://www.ultralytics.com/yolo) models. The updated Ultralytics release is available under CC BY 4.0.

If you use this dataset in your research, please cite it using the mentioned details:

!!! quote "Citation"

    === "BibTeX"

        ```bibtex
        @dataset{Ferreira_African_Wildlife_Ultralytics_Adaptation_2024,
            author  = {Ferreira, Bianca},
            title   = {African Wildlife Detection Dataset (Ultralytics YOLO Adaptation)},
            url     = {https://docs.ultralytics.com/datasets/detect/african-wildlife},
            note    = {Original dataset by Bianca Ferreira; adapted for Ultralytics YOLO by Glenn Jocher and Muhammad Rizwan Munawar},
            license = {CC BY 4.0},
            version = {1.0.0},
            year    = {2024}
        }
        ```

## FAQ

### What is the African Wildlife Dataset, and how can it be used in computer vision projects?

The African Wildlife Dataset is an [object detection](../../tasks/detect.md) dataset of 1,463 images across 4 animal classes — buffalo, elephant, rhino, and zebra — found in South African nature reserves. It is used to train and evaluate models for identifying African wildlife in images, which supports wildlife conservation, ecological research, and monitoring in natural reserves. It also serves as an accessible resource for students and researchers studying computer vision.

### How many images and classes are in the African Wildlife Dataset?

The Ultralytics African Wildlife Dataset contains 1,463 images across 4 classes: buffalo, elephant, rhino, and zebra. The images are pre-split into 1,027 training, 220 validation, and 216 test images, and the dataset downloads automatically (~100 MB) the first time you train.

### How do I train a YOLO26 model using the African Wildlife Dataset?

You can train a YOLO26 model on the African Wildlife Dataset by using the `african-wildlife.yaml` configuration file. Below is an example of how to train the YOLO26n model for 100 epochs with an image size of 640:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a model
        model = YOLO("yolo26n.pt")  # load a pretrained model (recommended for training)

        # Train the model
        results = model.train(data="african-wildlife.yaml", epochs=100, imgsz=640)
        ```

    === "CLI"

        ```bash
        # Start training from a pretrained *.pt model
        yolo detect train data=african-wildlife.yaml model=yolo26n.pt epochs=100 imgsz=640
        ```

For additional training parameters and options, refer to the [Training](../../modes/train.md) documentation.

### Where can I find the YAML configuration file for the African Wildlife Dataset?

The African Wildlife Dataset's YAML configuration file, [`african-wildlife.yaml`](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/african-wildlife.yaml), defines the dataset configuration, including paths, classes, and other details crucial for training [machine learning](https://www.ultralytics.com/glossary/machine-learning-ml) models.

### What license is the African Wildlife Dataset released under?

The Ultralytics release is available under CC BY 4.0. It was originally published on Kaggle by Bianca Ferreira and adapted by Ultralytics for use with Ultralytics YOLO models. If you use the dataset in your research, please cite it using the BibTeX entry in the [Citations](#citations-license-and-acknowledgments) section.
