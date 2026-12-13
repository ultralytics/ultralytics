---
title: Songdo Vision Dataset
comments: true
creator:
    name: Robert Fonod, Haechan Cho, Hwasoo Yeo, and Nikolas Geroliminis
    url: https://doi.org/10.5281/zenodo.13828407
license:
    name: CC-BY-4.0
    url: https://creativecommons.org/licenses/by/4.0/
description: Train Ultralytics YOLO on Songdo Vision, 5,419 4K bird's-eye-view drone frames with 274,190 human-verified vehicle boxes in 4 classes, downloaded automatically from Zenodo.
keywords: Songdo Vision, drone dataset, aerial vehicle detection, bird's-eye view, BEV, UAV imagery, traffic monitoring, small object detection, 4K images, Ultralytics YOLO
---

# Songdo Vision Dataset

The [Songdo Vision](https://doi.org/10.5281/zenodo.13828407) dataset contains 5,419 4K bird's-eye-view (BEV) drone frames with 274,190 vehicle bounding boxes in four classes, for [object detection](../../tasks/detect.md) in high-altitude aerial imagery. The frames come from a multi-drone traffic monitoring experiment over the Songdo International Business District, South Korea, in which a fleet of 10 drones hovered at 140 to 150 m, mainly over 20 intersections, from October 4 to 7, 2022. It was created by researchers at EPFL and KAIST and released together with the [Geo-trax](https://github.com/rfonod/geo-trax) trajectory extraction pipeline.

## Key Features

- **Native 4K, top-down frames**: 3840 × 2160 images taken from 140 to 150 m, where vehicles are small and densely packed, a viewpoint that ground-level and oblique datasets do not cover.
- **274,190 human-verified boxes**: expert annotations in which every correction of version 2 was confirmed by a human reviewer, with YOLO, COCO, and Pascal VOC labels generated from one source so that they agree exactly.
- **Four vehicle classes**: car (including vans), bus, truck, and motorcycle.
- **Ready-to-train YOLO labels**: the archives already contain normalized YOLO labels next to the images, so the download needs no conversion.
- **Oriented boxes available**: the same frames are also released with rotated boxes as the [Songdo Vision OBB](../obb/songdo-vision-obb.md) dataset.

## Dataset Structure

The dataset has an official 80/20 train/test split. The Ultralytics configuration uses the test split for validation.

| Split | Images |     Car |   Bus |  Truck | Motorcycle | Instances |
| ----- | -----: | ------: | ----: | -----: | ---------: | --------: |
| Train |  4,335 | 196,719 | 7,052 | 11,861 |      3,030 |   218,662 |
| Test  |  1,084 |  49,862 | 1,766 |  3,080 |        820 |    55,528 |
| Total |  5,419 | 246,581 | 8,818 | 14,941 |      3,850 |   274,190 |

All frames are 3840 × 2160 except 8 that were recorded in portrait orientation (2160 × 3840). After download, the dataset directory has this layout:

```text
datasets/
└── songdo-vision/
    ├── train/
    │   ├── images/
    │   ├── labels/
    │   └── coco_annotations.json
    └── test/
        ├── images/
        ├── labels/
        └── coco_annotations.json
```

The `labels/` directories also hold Pascal VOC `.xml` files, which Ultralytics ignores.

## Dataset YAML

The `songdo-vision.yaml` file defines the dataset paths, class names, and the download script. It is maintained in the Ultralytics repository at [https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/songdo-vision.yaml](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/songdo-vision.yaml).

!!! example "ultralytics/cfg/datasets/songdo-vision.yaml"

    ```yaml
    --8<-- "ultralytics/cfg/datasets/songdo-vision.yaml"
    ```

## Usage

Browse the training and validation frames on [Ultralytics Platform](https://platform.ultralytics.com/ultralytics/datasets/songdo-vision) to inspect the vehicle boxes on each image.

!!! note "16.1 GB download"

    Songdo Vision downloads automatically from its [Zenodo record](https://doi.org/10.5281/zenodo.13828407) the first time you train, as two archives totaling about 16.1 GB. Allow about 35 GB of free disk space during extraction; the archives are deleted afterwards.

To [train](../../modes/train.md) a [YOLO26n](https://platform.ultralytics.com/ultralytics/yolo26/yolo26n) model on Songdo Vision for 100 [epochs](https://www.ultralytics.com/glossary/epoch) at an image size of 1280, use the following code snippets. The vehicles are small in 4K frames, so a larger `imgsz` than the default 640 keeps more of them detectable.

!!! example "Train Example"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a model
        model = YOLO("yolo26n.pt")  # load a pretrained model (recommended for training)

        # Train the model - dataset will auto-download on first run
        results = model.train(data="songdo-vision.yaml", epochs=100, imgsz=1280)
        ```

    === "CLI"

        ```bash
        # Start training from a pretrained *.pt model
        # Dataset will auto-download on first run
        yolo detect train data=songdo-vision.yaml model=yolo26n.pt epochs=100 imgsz=1280
        ```

## Applications

Songdo Vision targets vehicle detection from high-altitude drones, where vehicles are small relative to the 4K frame. Common uses include:

- Traffic monitoring, vehicle counting, and intersection analysis from UAVs
- Extracting vehicle trajectories from drone video, as in the [Geo-trax](https://github.com/rfonod/geo-trax) pipeline and its [Songdo Traffic](https://doi.org/10.5281/zenodo.13828383) trajectory dataset
- [Small object detection](https://www.ultralytics.com/blog/exploring-small-object-detection-with-ultralytics-yolo11) research on large, dense aerial images, including [high resolution tiling](../../guides/high-resolution-tiling.md)

For other aerial datasets, see the drone-focused [VisDrone dataset](visdrone.md) or the satellite-focused [xView dataset](xview.md).

## Citations and Acknowledgments

If you use the Songdo Vision dataset in your research or development work, please cite the following paper:

!!! quote "Citation"

    === "BibTeX"

        ```bibtex
        @article{fonod2025advanced,
          title={Advanced computer vision for extracting georeferenced vehicle trajectories from drone imagery},
          author={Fonod, Robert and Cho, Haechan and Yeo, Hwasoo and Geroliminis, Nikolas},
          journal={Transportation Research Part C: Emerging Technologies},
          volume={178},
          pages={105205},
          year={2025},
          doi={10.1016/j.trc.2025.105205}
        }
        ```

We would like to thank the authors at EPFL and KAIST for creating and maintaining the Songdo Vision dataset. The dataset is hosted on [Zenodo](https://doi.org/10.5281/zenodo.13828407), and the detection model trained on it is available on [Hugging Face](https://huggingface.co/rfonod/geo-trax).

## FAQ

### What is the Songdo Vision dataset used for?

Songdo Vision is used to train and evaluate vehicle detectors on high-altitude, top-down drone imagery. Its 4K frames with small, densely packed vehicles make it suitable for UAV traffic monitoring, trajectory extraction, and small object detection research.

### How many images and classes does Songdo Vision have?

Songdo Vision contains 5,419 images, 4,335 for training and 1,084 for testing, with 274,190 vehicle instances in four classes: car (including vans), bus, truck, and motorcycle. See [Dataset Structure](#dataset-structure) for the per-class counts.

### How do I download the Songdo Vision dataset?

The dataset downloads automatically the first time you train with `data="songdo-vision.yaml"`. The script fetches the `train.zip` and `test.zip` archives (about 16.1 GB) of version 2 from Zenodo, where the dataset is permanently archived under the DOI [10.5281/zenodo.13828407](https://doi.org/10.5281/zenodo.13828407).

### Does Songdo Vision have a separate validation split?

No. The dataset has official train and test splits only, and `songdo-vision.yaml` uses the test split as `val`. To tune hyperparameters without touching the test images, hold out part of the training images in your own YAML.

### How do I cite Songdo Vision in my research?

Cite the paper "Advanced computer vision for extracting georeferenced vehicle trajectories from drone imagery" (Transportation Research Part C, vol. 178, 2025, DOI 10.1016/j.trc.2025.105205); the full BibTeX entry is in the [Citations and Acknowledgments](#citations-and-acknowledgments) section above.
