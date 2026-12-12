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

[COCO](https://cocodataset.org/#home) (Common Objects in Context) is the benchmark for the [pretrained YOLO26 detectors](#coco-pretrained-models) below. They recognize 80 classes, from people and vehicles to cell phones. COCO contains about 330,000 images, over 200,000 of them labeled. Annotations include bounding boxes, [instance masks](../segment/coco.md), [human keypoints](../pose/coco.md), and captions.

- **Try a pretrained model** on a photo without downloading COCO.

    ```bash
    yolo predict model=yolo26n.pt source=https://ultralytics.com/images/bus.jpg
    ```

- **Check training** with [COCO8](coco8.md) first. It uses four training and four validation images.
- **Measure detection accuracy** on the full validation split with `yolo val model=yolo26n.pt data=coco.yaml`. The first run can download **20.3 GB** because the [dataset YAML](#dataset-yaml) fetches both training and validation images.

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/uDrn9QZJ2lk"
    title="Ultralytics COCO dataset overview" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> Ultralytics COCO Dataset Overview
</p>

## COCO Pretrained Models

Use this table to compare [YOLO26](../../models/yolo26.md) detection checkpoints on the same validation split. For comparisons with [Faster R-CNN](https://arxiv.org/abs/1506.01497) or [SSD](https://arxiv.org/abs/1512.02325), use box AP. [Mask R-CNN](https://arxiv.org/abs/1703.06870) also reports mask AP for [instance segmentation](../../tasks/segment.md), while [OpenPose](https://arxiv.org/abs/1812.08008) evaluates [keypoints](../pose/coco.md). These scores measure different outputs.

{% include "macros/yolo-det-perf.md" %}

The [COCO evaluation protocol](https://cocodataset.org/#detection-eval) reports average precision (AP) and average recall (AR). The table shows mean AP across classes at IoU thresholds from 0.50 to 0.95.

## Dataset Structure

| COCO 2017 split    |  Images | Use                                                                                 |
| ------------------ | ------: | ----------------------------------------------------------------------------------- |
| `train2017.txt`    | 118,287 | Fit model weights                                                                   |
| `val2017.txt`      |   5,000 | Compare checkpoints using [mAP50-95](../../guides/yolo-performance-metrics.md)      |
| `test-dev2017.txt` |  20,288 | Submit predictions to the [COCO evaluation server](https://cocodataset.org/#upload) |

The automatic download excludes test images. Test labels are private, so use the validation split to compute metrics locally.

## Dataset YAML

[`coco.yaml`](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco.yaml) maps each split to a list of image paths and each zero-based class ID to a name. If your own labels are in COCO JSON, [convert the annotations to YOLO format](../../guides/coco-to-yolo.md) and point a separate YAML file at your data.

!!! example "ultralytics/cfg/datasets/coco.yaml"

    ```yaml
    --8<-- "ultralytics/cfg/datasets/coco.yaml"
    ```

## Usage

[Train](../../modes/train.md) on all 80 classes locally or use [Ultralytics Platform](https://platform.ultralytics.com/ultralytics/datasets/coco2017). Local training downloads missing data to the `coco` folder under [`datasets_dir`](../../usage/settings.md).

!!! example "Train on All COCO Classes"

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n.pt")
        model.train(data="coco.yaml", epochs=100, imgsz=640)
        ```

    === "CLI"

        ```bash
        yolo train model=yolo26n.pt data=coco.yaml epochs=100 imgsz=640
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
        yolo detect train data=coco.yaml model=yolo26n.pt "classes=[67]" epochs=100 imgsz=640
        ```

`classes` filters labels, not images:

- The full 20.3 GB still downloads, and every training image is still used. Only 4,803 of the 118,287 `train2017` images contain a cell phone; the rest lose their labels and train as background images.
- The model keeps all 80 class outputs, so `67` stays the class ID in predictions, the same as in COCO-pretrained models.
- Validation filters labels and predictions the same way, so [mAP](https://www.ultralytics.com/glossary/mean-average-precision-map) is reported for the selected classes only.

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

The preview below shows a training batch after [mosaic augmentation](../../guides/yolo-data-augmentation.md). Mosaic combines multiple source images into one training example. Check the boxes in `train_batch*.jpg` for alignment after cropping and resizing. To inspect batches without mosaic, set `mosaic=0.0`.

![COCO dataset mosaic training batch with object detection](https://cdn.ul.run/i/f9843f887d8186a8b43fdec6f570dcba.avif)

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

We would like to acknowledge the COCO Consortium for creating and maintaining this valuable resource for the [computer vision](https://www.ultralytics.com/glossary/computer-vision-cv) community. For more information about the COCO dataset and its creators, visit the [COCO dataset website](https://cocodataset.org/#home).

## FAQ

### Why does the cell phone class have two different IDs?

The original COCO JSON uses category ID `77` for cell phones. YOLO uses contiguous indices from 0 to 79, so the [dataset YAML](#dataset-yaml) lists `cell phone` at index `67`. Use `classes=[67]` for training or prediction. The [COCO validator](../../reference/models/yolo/detect/val.md) maps predictions back to the original category IDs for COCO evaluation.

### Can I train on one class without downloading all of COCO?

Yes. [Build a subset](#download-only-the-images-for-selected-classes) before training. Passing `classes=[67]` with the full `coco.yaml` still downloads every training image. Include some scenes without phones if the model needs to reject false alarms.

### Do I need the COCO dataset to use a pretrained detector?

No. [Prediction](../../modes/predict.md) only needs the model weights and your input. Use labeled images for [validation](../../modes/val.md) or to fine-tune on your own classes.

### Can I use the COCO dataset commercially?

According to the [COCO terms of use](https://cocodataset.org/#termsofuse), the annotations are licensed under CC BY 4.0, while the COCO Consortium does not own the copyright of the images, and use of the images must follow the Flickr Terms of Use. Review those terms before any commercial use. The YOLO26 models on this page are available under AGPL-3.0 and the Ultralytics Enterprise License, and models you train on COCO are AGPL-3.0 by default. If you use them in a project you keep closed-source, you need an Ultralytics Enterprise License. This applies unless you hold rights to use Ultralytics YOLO under a separate agreement with Ultralytics or one of its authorized licensees. The [license checker for COCO-trained models](https://www.ultralytics.com/license#license-qualification-survey) recommends a license for your use case in a few questions.
