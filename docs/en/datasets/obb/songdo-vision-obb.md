---
title: Songdo Vision OBB Dataset
comments: true
creator:
    name: Robert Fonod and Nikolas Geroliminis
    url: https://doi.org/10.5281/zenodo.15050577
license:
    name: CC-BY-4.0
    url: https://creativecommons.org/licenses/by/4.0/
description: Train Ultralytics YOLO OBB models on Songdo Vision OBB, 5,419 4K bird's-eye-view drone frames with 274,190 oriented vehicle boxes in 4 classes, downloaded automatically from Zenodo.
keywords: Songdo Vision OBB, oriented bounding boxes, OBB, rotated object detection, drone dataset, aerial vehicle detection, bird's-eye view, UAV imagery, vehicle orientation, Ultralytics YOLO
---

# Songdo Vision OBB Dataset

The [Songdo Vision OBB](https://doi.org/10.5281/zenodo.15050577) dataset is the [Oriented Bounding Box (OBB)](index.md) version of the [Songdo Vision](../detect/songdo-vision.md) dataset. It provides the same 5,419 4K bird's-eye-view (BEV) drone frames of urban traffic in the Songdo International Business District, South Korea, with each of the 274,190 vehicle annotations given as a rotated rectangle instead of an axis-aligned box.

In top-down drone imagery, vehicles appear at any in-plane angle. A vehicle traveling or parked diagonally fills only part of its axis-aligned box, and the rest is road surface or a neighboring vehicle. Oriented boxes fit the vehicle itself, and their angle gives the vehicle's orientation, but not [which end is the front](../../tasks/obb.md#how-do-i-predict-an-objects-heading-over-the-full-360).

## Key Features

- **274,190 oriented vehicle boxes**: one for every box of Songdo Vision version 2, with the same four classes (car including vans, bus, truck, and motorcycle) and nothing dropped or re-classified.
- **Native 4K, top-down frames**: 3840 × 2160 images taken from 140 to 150 m by a fleet of 10 drones.
- **Measured accuracy**: on 50 separate frames with 4,245 hand-drawn oriented boxes, used to tune the conversion, the boxes reach a mean IoU of 0.887 and a 90th-percentile orientation error of 3.5°.
- **Per-box confidence scores**: a side-car file rates how well each box fits, so low-confidence boxes can be filtered out.
- **Ready-to-train YOLO OBB labels**: the archives already contain normalized YOLO OBB labels next to the images, so the download needs no conversion. DOTA and COCO files are included for other toolkits.

## Dataset Structure

The dataset uses the official 80/20 train/test split of Songdo Vision. The Ultralytics configuration uses the test split for validation.

| Split | Images |     Car |   Bus |  Truck | Motorcycle | Instances |
| ----- | -----: | ------: | ----: | -----: | ---------: | --------: |
| Train |  4,335 | 196,719 | 7,052 | 11,861 |      3,030 |   218,662 |
| Test  |  1,084 |  49,862 | 1,766 |  3,080 |        820 |    55,528 |
| Total |  5,419 | 246,581 | 8,818 | 14,941 |      3,850 |   274,190 |

All frames are 3840 × 2160 except 8 that were recorded in portrait orientation (2160 × 3840). After download, the dataset directory has this layout:

```text
datasets/
└── songdo-vision-obb/
    ├── train/
    │   ├── images/
    │   ├── labels/              # YOLO OBB .txt (used by Ultralytics) and DOTA .dota files
    │   ├── labels_confidence/   # one fit score per box, row-aligned with labels/
    │   ├── labels_polygon/      # segmentation contour each box was fitted to
    │   └── coco_annotations.json
    └── test/
        └── ...
```

Each label row contains the class index followed by the four corner points, normalized to `[0, 1]`, as described in the [YOLO OBB format](index.md#yolo-obb-format).

## How the Oriented Boxes Were Produced

The oriented boxes were converted from the human-verified axis-aligned boxes of Songdo Vision rather than drawn by hand. Each axis-aligned box served as a prompt for a [SAM](../../models/sam.md) segmentation model, and the minimum-area rotated rectangle of the resulting mask became the oriented box. The conversion tool, [HBB2OBB](https://github.com/rfonod/hbb2obb), is open source, and its settings were selected on 50 manually annotated frames that share no image with the dataset.

!!! tip "Filter on the confidence scores"

    No human inspected the orientation of the train and test boxes. If orientation accuracy matters, use the scores in `labels_confidence/`: a threshold of 0.80 flags 5.25% of the boxes, which are also marked as `difficult` in the DOTA files. Motorcycles convert less accurately than cars because riders and machines do not always segment as one object.

## Dataset YAML

The `songdo-vision-obb.yaml` file defines the dataset paths, class names, and the download script. It is maintained in the Ultralytics repository at [https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/songdo-vision-obb.yaml](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/songdo-vision-obb.yaml).

!!! example "ultralytics/cfg/datasets/songdo-vision-obb.yaml"

    ```yaml
    --8<-- "ultralytics/cfg/datasets/songdo-vision-obb.yaml"
    ```

## Usage

Browse the training and validation frames on [Ultralytics Platform](https://platform.ultralytics.com/ultralytics/datasets/songdo-vision-obb) to inspect the oriented vehicle boxes on each image.

!!! note "16.2 GB download"

    Songdo Vision OBB downloads automatically from its [Zenodo record](https://doi.org/10.5281/zenodo.15050577) the first time you train, as two archives totaling about 16.2 GB. Allow about 35 GB of free disk space during extraction; the archives are deleted afterwards.

To train a YOLO26n-OBB model on Songdo Vision OBB for 100 epochs at an image size of 1280, use the following code snippets. The vehicles are small in 4K frames, so a larger `imgsz` than the default 640 keeps more of them detectable.

!!! example "Train Example"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a model
        model = YOLO("yolo26n-obb.pt")  # load a pretrained model (recommended for training)

        # Train the model - dataset will auto-download on first run
        results = model.train(data="songdo-vision-obb.yaml", epochs=100, imgsz=1280)
        ```

    === "CLI"

        ```bash
        # Start training from a pretrained *.pt model
        # Dataset will auto-download on first run
        yolo obb train data=songdo-vision-obb.yaml model=yolo26n-obb.pt epochs=100 imgsz=1280
        ```

## Applications

Songdo Vision OBB targets oriented vehicle detection from high-altitude drones. Common uses include:

- Benchmarking oriented object detectors on dense urban traffic scenes
- Estimating vehicle orientation for traffic analysis
- Masking vehicles in drone video, for example to exclude moving objects from video stabilization

For other OBB datasets, see the aerial [DOTA-v2 dataset](dota-v2.md).

## Citations and Acknowledgments

If you use the Songdo Vision OBB dataset in your research or development work, please cite the paper that introduces it and the paper behind the source annotations:

!!! quote "Citation"

    === "BibTeX"

        ```bibtex
        @article{fonod2026benchmark,
          title={Consensus Capture in Reference-Based UAV Video Stabilization: A Benchmark on Dynamic Urban Scenes},
          author={Fonod, Robert and Geroliminis, Nikolas},
          journal={arXiv preprint arXiv:2611.17190},
          year={2026},
          doi={10.48550/arXiv.2611.17190}
        }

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

We would like to thank the authors for creating and maintaining the Songdo Vision OBB dataset. The dataset is hosted on [Zenodo](https://doi.org/10.5281/zenodo.15050577), together with the 50 manually annotated frames and the full tuning study behind the conversion.

## FAQ

### How is Songdo Vision OBB different from Songdo Vision?

Both datasets share the same images, splits, classes, and vehicle instances. [Songdo Vision](../detect/songdo-vision.md) provides axis-aligned boxes for the `detect` task, and Songdo Vision OBB provides rotated boxes for the `obb` task. COCO annotation IDs are preserved, so each oriented box can be joined to its source box. Ultralytics can train a `detect` model on the OBB labels by taking each rotated box's axis-aligned envelope, but for diagonal vehicles that envelope is looser than the human-verified Songdo Vision box, so use `songdo-vision.yaml` when comparing detection results with the published Songdo Vision benchmark.

### Were the oriented boxes drawn by hand?

No. They were converted from the human-verified axis-aligned boxes with SAM segmentation, using the [HBB2OBB](https://github.com/rfonod/hbb2obb) tool. The conversion was tuned and measured on 4,245 hand-drawn oriented boxes from 50 separate frames (mean IoU 0.887), and a per-box confidence score is provided for filtering.

### How do I download the Songdo Vision OBB dataset?

The dataset downloads automatically the first time you train with `data="songdo-vision-obb.yaml"`. The script fetches the `train.zip` and `test.zip` archives (about 16.2 GB) of version 1 from Zenodo, where the dataset is permanently archived under the DOI [10.5281/zenodo.15050577](https://doi.org/10.5281/zenodo.15050577).

### Does Songdo Vision OBB have a separate validation split?

No. The dataset has official train and test splits only, and `songdo-vision-obb.yaml` uses the test split as `val`. To tune hyperparameters without touching the test images, hold out part of the training images in your own YAML.
