---
title: "COCO Detection Dataset: 80 Classes, Download and YOLO Training"
comments: true
creator:
    name: COCO Consortium
    url: https://cocodataset.org/
license:
    name: CC-BY-4.0
    url: https://cocodataset.org/#termsofuse
description: COCO is the standard object detection benchmark, with 118K training and 5K validation images across 80 classes. Download it automatically and train YOLO26 on every class or only the ones you need.
keywords: COCO dataset, COCO dataset download, COCO classes, object detection, train on specific classes, COCO subset, segmentation, benchmarking, computer vision, pose estimation, YOLO models, COCO annotations
---

# COCO Dataset

The [COCO](https://cocodataset.org/#home) (Common Objects in Context) dataset is a large-scale [object detection](https://www.ultralytics.com/glossary/object-detection), segmentation, and captioning dataset. It is designed to encourage research on a wide variety of object categories and is commonly used for benchmarking [computer vision](https://www.ultralytics.com/glossary/computer-vision-cv) models. It is an essential dataset for researchers and developers working on object detection, [segmentation](../segment/coco.md), and [pose estimation](../pose/coco.md) tasks.

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/uDrn9QZJ2lk"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> Ultralytics COCO Dataset Overview
</p>

## COCO Pretrained Models

{% include "macros/yolo-det-perf.md" %}

## Key Features

- COCO contains 330K images, with 200K images having annotations for object detection, segmentation, and captioning tasks.
- The dataset comprises 80 object categories, including common objects like cars, bicycles, and animals, as well as more specific categories such as umbrellas, handbags, and sports equipment.
- Annotations include object bounding boxes, segmentation masks, and captions for each image.
- COCO provides standardized evaluation metrics like [mean Average Precision](https://www.ultralytics.com/glossary/mean-average-precision-map) (mAP) and Average [Recall](https://www.ultralytics.com/glossary/recall) (AR) for object detection and segmentation, making it suitable for comparing model performance.

## Dataset Structure

The COCO dataset is split into three subsets:

1. **Train2017**: 118,287 images for training object detection, segmentation, and captioning models.
2. **Val2017**: 5,000 images used for validation during model training.
3. **Test2017**: 20,288 test-dev images used for benchmarking trained models. Ground truth annotations for this subset are not publicly available, and results are submitted to the [COCO evaluation server](https://cocodataset.org/#upload) for performance evaluation.

## Applications

The COCO dataset is widely used for training and evaluating [deep learning](https://www.ultralytics.com/glossary/deep-learning-dl) models in object detection (such as [Ultralytics YOLO](../../models/yolo26.md), [Faster R-CNN](https://arxiv.org/abs/1506.01497), and [SSD](https://arxiv.org/abs/1512.02325)), [instance segmentation](https://www.ultralytics.com/glossary/instance-segmentation) (such as [Mask R-CNN](https://arxiv.org/abs/1703.06870)), and keypoint detection (such as [OpenPose](https://arxiv.org/abs/1812.08008)). The dataset's diverse set of object categories, large number of annotated images, and standardized evaluation metrics make it an essential resource for computer vision researchers and practitioners.

Annotations exported from labeling tools in COCO JSON follow this same structure. To train on your own COCO-format data, see [Convert COCO Annotations to YOLO](../../guides/coco-to-yolo.md).

## Dataset YAML

A YAML file is used to define the dataset configuration. It contains information about the dataset's paths, classes, and other relevant information. In the case of the COCO dataset, the `coco.yaml` file is maintained at [https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco.yaml](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco.yaml).

!!! example "ultralytics/cfg/datasets/coco.yaml"

    ```yaml
    --8<-- "ultralytics/cfg/datasets/coco.yaml"
    ```

## Usage

The COCO2017 training and validation data (20.3 GB) downloads automatically into the `coco` folder of your [`datasets_dir`](../../usage/settings.md) the first time you train or validate with `data=coco.yaml`. To [train](../../modes/train.md) a YOLO26n model on COCO for 100 [epochs](https://www.ultralytics.com/glossary/epoch) with an image size of 640, you can use the following code snippets. You can also run COCO training in the cloud with [Ultralytics Platform](https://platform.ultralytics.com/ultralytics/datasets/coco2017).

!!! example "Train Example"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a model
        model = YOLO("yolo26n.pt")  # load a pretrained model (recommended for training)

        # Train the model
        results = model.train(data="coco.yaml", epochs=100, imgsz=640)
        ```

    === "CLI"

        ```bash
        # Start training from a pretrained *.pt model
        yolo detect train data=coco.yaml model=yolo26n.pt epochs=100 imgsz=640
        ```

## Train on Selected COCO Classes

To train on only some of the 80 COCO classes, pass their IDs with the `classes` [train argument](../../modes/train.md#train-settings). Class IDs come from the `names` list in the [dataset YAML](#dataset-yaml) above; for example, `67` is `cell phone`.

!!! example "Train on One COCO Class"

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n.pt")
        results = model.train(data="coco.yaml", classes=[67], epochs=100, imgsz=640)  # 67 = cell phone
        ```

    === "CLI"

        ```bash
        yolo detect train data=coco.yaml model=yolo26n.pt classes=[67] epochs=100 imgsz=640
        ```

`classes` filters labels, not images:

- The full 20.3 GB still downloads, and every training image is still used. Only 4,803 of the 118,287 `train2017` images contain a cell phone; the rest lose their labels and train as background images.
- The model keeps all 80 class outputs, so `67` stays the class ID in predictions, the same as in COCO-pretrained models.
- Validation filters labels and predictions the same way, so mAP is reported for the selected classes only.

### Download Only the Images for Selected Classes

To skip the 20.3 GB download, build a smaller dataset from the COCO2017 labels in YOLO format (49 MB). This script finds the images that contain the selected class, downloads only those from the COCO image server, and writes a dataset YAML that lists them:

!!! example "Build a COCO Subset for One Class"

    === "Python"

        ```python
        from pathlib import Path

        from ultralytics import YOLO
        from ultralytics.utils import ASSETS_URL, YAML
        from ultralytics.utils.checks import check_yaml
        from ultralytics.utils.downloads import download

        class_id = 67  # cell phone, from the names list in coco.yaml
        root = Path("datasets/coco-cell-phone/coco").resolve()

        # YOLO-format labels only
        download(f"{ASSETS_URL}/coco2017labels.zip", dir=root.parent, delete=True)

        for split in ("train2017", "val2017"):
            # Download only the images that contain the selected class
            stems = [
                f.stem
                for f in sorted((root / "labels" / split).glob("*.txt"))
                if any(line.split()[0] == str(class_id) for line in f.read_text().splitlines())
            ]
            download([f"http://images.cocodataset.org/{split}/{s}.jpg" for s in stems], dir=root / "images" / split, threads=8)
            (root / f"{split}-subset.txt").write_text("".join(f"./images/{split}/{s}.jpg\n" for s in stems))

        # Keep all 80 COCO names so class IDs match coco.yaml and COCO-pretrained models
        names = YAML.load(check_yaml("coco.yaml"))["names"]
        data = {"path": str(root), "train": "train2017-subset.txt", "val": "val2017-subset.txt", "names": names}
        YAML.save(root / "coco-cell-phone.yaml", data)

        # Train on the subset, dropping labels of the other classes in these images
        model = YOLO("yolo26n.pt")
        results = model.train(data=root / "coco-cell-phone.yaml", classes=[class_id], epochs=100, imgsz=640)
        ```

For `cell phone`, the subset is 4,803 training and 214 validation images, about 720 MB, and the script downloads it in a few minutes. Every image in it contains the class, so the model never trains or validates on scenes without one; expect more false positives on such images than after training with `data=coco.yaml`.

!!! warning "Use a separate folder"

    Keep the subset out of your full `coco` folder. The labels archive also contains `train2017.txt` and `val2017.txt`, so if it is unpacked there, `data=coco.yaml` finds those lists, skips its image download, and trains only on the subset images, logging every missing image as corrupt.

## Sample Images and Annotations

The COCO dataset contains a diverse set of images with various object categories and complex scenes. Here are some examples of images from the dataset, along with their corresponding annotations:

![COCO dataset mosaic training batch with object detection](https://cdn.ul.run/i/f9843f887d8186a8b43fdec6f570dcba.avif)

- **Mosaiced Image**: This image demonstrates a training batch composed of mosaiced dataset images. Mosaicing is a technique used during training that combines multiple images into a single image to increase the variety of objects and scenes within each training batch. This helps improve the model's ability to generalize to different object sizes, aspect ratios, and contexts.

The example shows the variety and complexity of the images in the COCO dataset and the benefits of using mosaicing during the training process.

## Citations and Acknowledgments

If you use the COCO dataset in your research or development work, please cite the following paper:

!!! quote "Citation"

    === "BibTeX"

        ```bibtex
        @misc{lin2015microsoft,
              title={Microsoft COCO: Common Objects in Context},
              author={Tsung-Yi Lin and Michael Maire and Serge Belongie and Lubomir Bourdev and Ross Girshick and James Hays and Pietro Perona and Deva Ramanan and C. Lawrence Zitnick and Piotr Dollár},
              year={2015},
              eprint={1405.0312},
              archivePrefix={arXiv},
              primaryClass={cs.CV}
        }
        ```

We would like to acknowledge the COCO Consortium for creating and maintaining this valuable resource for the computer vision community. For more information about the COCO dataset and its creators, visit the [COCO dataset website](https://cocodataset.org/#home).

## FAQ

### What is the COCO dataset and why is it important for computer vision?

The [COCO dataset](https://cocodataset.org/#home) (Common Objects in Context) is a large-scale dataset used for [object detection](https://www.ultralytics.com/glossary/object-detection), segmentation, and captioning. It contains 330K images with detailed annotations for 80 object categories, making it essential for benchmarking and training computer vision models. Researchers use COCO due to its diverse categories and standardized evaluation metrics like mean Average Precision (mAP).

### How can I train a YOLO model using the COCO dataset?

To train a YOLO26 model using the COCO dataset, you can use the following code snippets:

!!! example "Train Example"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a model
        model = YOLO("yolo26n.pt")  # load a pretrained model (recommended for training)

        # Train the model
        results = model.train(data="coco.yaml", epochs=100, imgsz=640)
        ```

    === "CLI"

        ```bash
        # Start training from a pretrained *.pt model
        yolo detect train data=coco.yaml model=yolo26n.pt epochs=100 imgsz=640
        ```

Refer to the [Training page](../../modes/train.md) for more details on available arguments.

### What are the key features of the COCO dataset?

The COCO dataset includes:

- 330K images, with 200K annotated for object detection, segmentation, and captioning.
- 80 object categories ranging from common items like cars and animals to specific ones like handbags and sports equipment.
- Standardized evaluation metrics (mAP and Average Recall) for object detection and segmentation.
- **Mosaicing** technique in training batches to enhance model generalization across various object sizes and contexts.

### Where can I find pretrained YOLO26 models trained on the COCO dataset?

Pretrained YOLO26 models trained on COCO are available on Ultralytics Platform and download automatically on first use:

- [YOLO26n](https://platform.ultralytics.com/ultralytics/yolo26/yolo26n)
- [YOLO26s](https://platform.ultralytics.com/ultralytics/yolo26/yolo26s)
- [YOLO26m](https://platform.ultralytics.com/ultralytics/yolo26/yolo26m)
- [YOLO26l](https://platform.ultralytics.com/ultralytics/yolo26/yolo26l)
- [YOLO26x](https://platform.ultralytics.com/ultralytics/yolo26/yolo26x)

These models vary in size, mAP, and inference speed, providing options for different performance and resource requirements.

### How is the COCO dataset structured and how do I use it?

The COCO dataset is split into three subsets:

1. **Train2017**: 118,287 images for training.
2. **Val2017**: 5,000 images for validation during training.
3. **Test2017**: 20,288 test-dev images for benchmarking trained models. Results need to be submitted to the [COCO evaluation server](https://cocodataset.org/#upload) for performance evaluation.

The dataset's YAML configuration file is available at [coco.yaml](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco.yaml), which defines paths, classes, and dataset details.

### Can I use the COCO dataset commercially?

According to the [COCO terms of use](https://cocodataset.org/#termsofuse), the annotations are licensed under CC BY 4.0, while the COCO Consortium does not own the copyright of the images, and use of the images must follow the Flickr Terms of Use. Review those terms before any commercial use. YOLO26 models trained on COCO, including the pretrained models on this page, are licensed separately under AGPL-3.0 and the Ultralytics Enterprise License. If you use them in a project you keep closed-source, you need an Ultralytics Enterprise License. This applies unless you hold rights to use Ultralytics YOLO under a separate agreement with Ultralytics or one of its authorized licensees. The [license checker for COCO-trained models](https://www.ultralytics.com/license#license-qualification-survey) recommends a license for your use case in a few questions.
