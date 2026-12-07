---
comments: true
description: Prepare semantic segmentation datasets for Ultralytics YOLO from PNG masks, polygon labels, or a Pascal VOC-style layout, with the dataset YAML fields, ignore label, and supported datasets.
keywords: Ultralytics, YOLO, semantic segmentation, semantic, dataset format, pixel masks, masks_dir, Pascal VOC, SegmentationClass, palette PNG, Cityscapes, ADE20K
title: Semantic Segmentation Datasets
---

# Semantic Segmentation Datasets Overview

[Semantic segmentation](https://www.ultralytics.com/glossary/semantic-segmentation) assigns one class label to every pixel in an image. Unlike [instance segmentation](../segment/index.md), semantic segmentation does not separate individual objects of the same class. The training target is a dense class map where each pixel stores a class ID.

This guide explains the dataset format used by Ultralytics YOLO semantic segmentation models and lists the built-in dataset configurations available for training and validation.

## Supported Dataset Formats

Two label formats are supported. The dataset loader picks PNG masks when the dataset YAML defines a `masks_dir` key, or when a `masks/` folder already exists next to your images at the dataset root; otherwise it falls back to YOLO polygon labels.

### PNG mask format

Semantic segmentation datasets use one image file and one mask file per sample. The mask is a single-channel image, usually PNG, where each pixel value is the class index for the corresponding image pixel.

- Pixel values `0`, `1`, `2`, ... represent class IDs from the dataset `names` mapping.
- Pixel value `255` is treated as the ignore label and is excluded from loss and metric computation.
- Mask files should use the same stem as their matching image file, for example `frankfurt_000000_000294.png`.
- Masks are resolved as `.png` by default; if missing, other supported image extensions are also accepted. Use lossless formats such as `.png` or `.tiff`, since lossy compression (e.g. `.jpg`) corrupts the class ID pixel values.

The default layout keeps images and masks in parallel folders. The `masks_dir` value from the dataset YAML replaces the `images` path component to find masks.

```text
dataset/
├── images/
│   ├── train/
│   └── val/
└── masks/
    ├── train/
    └── val/
```

For example, an image at `images/train/aachen_000000_000019.png` is paired with a mask at `masks/train/aachen_000000_000019.png` when `masks_dir: masks`.

### YOLO polygon label format

If your dataset already has Ultralytics YOLO polygon labels (one `.txt` per image with `<class-index> <x1> <y1> <x2> <y2> ...` rows), you can train semantic segmentation directly from them — no PNG mask conversion needed. See the [instance segmentation dataset format](../segment/index.md#ultralytics-yolo-format) for the row-level layout.

This path is selected automatically when the dataset YAML **omits** `masks_dir` **and** no `masks/` folder exists next to your images at the dataset root — remove or rename any leftover `masks/` folder, or the loader falls back to PNG-mask mode and looks for masks there instead. Behavior:

- Polygons are converted to a per-image semantic mask at load time, sorted by area so smaller objects override larger ones in overlap regions.
- **Multi-class** (`N > 1` in `names`): an extra `background` class is appended after your declared classes for pixels not covered by any polygon. The model is built with `N + 1` output channels and the last channel is background. Filtering with `classes=[...]` keeps this background class, so training learns the selected classes against background.
- **Single-class** (`N == 1` in `names`): still trained as 1 class. The mask is binary, with your declared class shown as `1` and pixels not covered by any polygon as `0`. No extra background class is added to `names`.
- Pixels added by augmentation padding (e.g. random crop) still use `255` as the ignore label.

Use this path when your data is already labeled as instance polygons and you want a semantic segmentation model from the same files.

### Dataset YAML format

Semantic segmentation datasets are configured with YAML files. The main fields are:

| Key             | Description                                                                                                                                     |
| --------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| `path`          | Dataset root directory.                                                                                                                         |
| `train`         | Training image path relative to `path`, or an absolute path.                                                                                    |
| `val`           | Validation image path relative to `path`, or an absolute path.                                                                                  |
| `test`          | Optional test image path.                                                                                                                       |
| `masks_dir`     | Directory name used for semantic masks. Omit this key (with no `masks/` folder at the dataset root) to switch to the YOLO polygon label format. |
| `names`         | Class ID to class name mapping.                                                                                                                 |
| `label_mapping` | Optional mapping from source dataset IDs to training IDs or `ignore_label`.                                                                     |

!!! example "ultralytics/cfg/datasets/cityscapes8.yaml"

    ```yaml
    --8<-- "ultralytics/cfg/datasets/cityscapes8.yaml"
    ```

Use `label_mapping` when the source mask IDs do not already match contiguous training class IDs. Cityscapes and ADE20K include mappings that convert original label IDs into YOLO semantic segmentation train IDs and ignore unused labels.

## Usage

Train a YOLO26 semantic segmentation model with Python or CLI:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a pretrained semantic segmentation model
        model = YOLO("yolo26n-sem.pt")

        # Train on the Cityscapes8 semantic segmentation dataset
        results = model.train(data="cityscapes8.yaml", epochs=100, imgsz=1024)
        ```

    === "CLI"

        ```bash
        yolo semantic train data=cityscapes8.yaml model=yolo26n-sem.pt epochs=100 imgsz=1024
        ```

## Supported Datasets

Ultralytics provides semantic segmentation dataset YAML files for these datasets. See the [semantic segmentation task page](../../tasks/semantic.md) for the full pretrained-model benchmark table.

- [Cityscapes](cityscapes.md): Urban street-scene semantic segmentation dataset with 19 train classes.
- [Cityscapes8](cityscapes8.md): An 8-image Cityscapes subset for quick tests and CI checks.
- [ADE20K](ade20k.md): Scene parsing dataset with 150 semantic classes.

## Adding Your Own Dataset

### Option A — PNG masks

1. Save your images under split folders such as `images/train` and `images/val`.
2. Save one single-channel mask per image under the mirrored mask folders, such as `masks/train` and `masks/val`.
3. Ensure mask pixel values are class IDs. Use `255` for pixels that should be ignored.
4. Create a dataset YAML with `path`, `train`, `val`, `masks_dir`, and `names`.
5. Add `label_mapping` only when your mask IDs need conversion to contiguous train IDs.

```yaml
path: path/to/my-semantic-dataset
train: images/train
val: images/val
masks_dir: masks

names:
    0: background
    1: road
    2: building
```

### Option B — Polygon labels

1. Lay out images and `.txt` polygon files exactly as for [instance segmentation](../segment/index.md).
2. Create a dataset YAML with `path`, `train`, `val`, and `names` — **omit** `masks_dir`.
3. Make sure no `masks/` folder exists next to your images at the dataset root — its presence alone switches the loader to PNG-mask mode even without `masks_dir` in the YAML.
4. Do not add a "background" entry to `names`. For multi-class datasets the loader appends one automatically; for single-class datasets training stays at 1 class — your declared class becomes `1` in the mask and uncovered pixels become `0`.

```yaml
path: path/to/my-polygon-dataset
train: images/train
val: images/val

names:
    0: person
    1: car
```

[Ultralytics Platform](https://platform.ultralytics.com) provides a polygon annotation tool for the semantic task, plus SAM-assisted smart annotation — annotate directly in the browser and export or train on the resulting polygon-labeled dataset without preparing masks or label files by hand.

### Option C — Pascal VOC-style layout

Pascal VOC and many datasets exported in its layout keep images in `JPEGImages/`, one palette PNG mask per image in `SegmentationClass/`, and the split lists in `ImageSets/Segmentation/`. For VOC itself, start from the original `VOCtrainval_11-May-2012` archive: the built-in `VOC.yaml` download moves the 2012 images out of `JPEGImages/` into its detection layout.

```text
VOCdevkit/VOC2012/
├── JPEGImages/              # 17,125 images, including the 2,913 with masks
├── SegmentationClass/       # palette PNG masks, e.g. 2007_000032.png
└── ImageSets/Segmentation/
    ├── train.txt            # 1,464 image IDs, one per line, e.g. 2007_000032
    └── val.txt              # 1,449 image IDs
```

The masks need no conversion. A palette PNG with a colored palette, such as VOC's, is read as class indices, so VOC's pixel values `0` (background) to `20` are the class IDs and its `255` object borders are ignored. Two things do need changing, because Ultralytics finds each mask by replacing the last `images` folder in the image path with `masks_dir`, and reads a split `.txt` file as a list of image paths, not IDs:

1. Rename `JPEGImages` to `images`, so `images/2007_000032.jpg` pairs with `SegmentationClass/2007_000032.png`.
2. Write the IDs in each `ImageSets/Segmentation` list as image paths. A path that starts with `./` resolves relative to the list file.

```python
from pathlib import Path

voc = Path("path/to/VOCdevkit/VOC2012")
(voc / "JPEGImages").rename(voc / "images")
for split in ("train", "val"):
    ids = (voc / "ImageSets" / "Segmentation" / f"{split}.txt").read_text().split()
    (voc / f"{split}.txt").write_text("".join(f"./images/{i}.jpg\n" for i in ids))
```

Then save a dataset YAML, here `voc-semantic.yaml`, that points at the new lists and sets `masks_dir` to the mask folder:

```yaml
path: path/to/VOCdevkit/VOC2012
train: train.txt # 1,464 images
val: val.txt # 1,449 images
masks_dir: SegmentationClass

names:
    0: background
    1: aeroplane
    2: bicycle
    3: bird
    4: boat
    5: bottle
    6: bus
    7: car
    8: cat
    9: chair
    10: cow
    11: diningtable
    12: dog
    13: horse
    14: motorbike
    15: person
    16: pottedplant
    17: sheep
    18: sofa
    19: train
    20: tvmonitor
```

Train on it as on any semantic dataset, for example `yolo semantic train data=voc-semantic.yaml model=yolo26n-sem.pt imgsz=512`. Keep `background` as class `0`: VOC labels it in every mask, unlike the polygon format, which adds its own. The [PASCAL VOC detection page](../detect/voc.md) covers the built-in `VOC.yaml`, which trains detection from the same dataset's boxes.

## FAQ

### What is the difference between semantic segmentation masks and instance segmentation labels?

Semantic segmentation masks are dense pixel maps. Each pixel stores a class ID, and there is one mask image per training image. Instance segmentation labels in Ultralytics YOLO use text files with polygon coordinates, one row per object instance.

### What pixel value is ignored during training?

Pixel value `255` is used as the ignore label. These pixels are skipped during loss and metric computation, which is useful for void regions, unlabeled pixels, or classes outside the training label set.

### Do mask file names need to match image file names?

Yes. Each semantic mask should have the same file stem as the corresponding image. The dataset loader replaces the `images` directory component with `masks_dir` and searches for matching mask files, falling back to other supported image extensions (`.jpg`, `.tiff`, etc.) if a `.png` mask isn't found — though only lossless formats are recommended, since the fallback doesn't enforce this.

### Can I use original dataset label IDs directly?

Yes, if they already match your `names` class IDs. If the source dataset uses non-contiguous IDs or includes labels that should be ignored, add a `label_mapping` section to convert source pixel values to training IDs.

### Can I use my instance segmentation dataset to train semantic segmentation?

Yes. Instance segmentation datasets use Ultralytics YOLO polygon labels (one `.txt` per image with `<class-index> <x1> <y1> <x2> <y2> ...` rows), and the same files can be reused for semantic segmentation — just **omit** `masks_dir` from the dataset YAML, and make sure no `masks/` folder exists next to your images at the dataset root (its presence alone triggers PNG-mask mode even without `masks_dir` set). The loader then converts polygons to per-image masks on the fly. For multi-class datasets (`N > 1`) an extra `background` class is appended, and the model is built with `N + 1` output channels. For single-class datasets (`N == 1`) training stays at 1 class — the mask shows your declared class as `1` and uncovered pixels as `0`.

### Which datasets ship with Ultralytics for semantic segmentation?

Ultralytics includes ready-to-use dataset YAML files for [Cityscapes](cityscapes.md) (19 urban-scene classes), the lightweight [Cityscapes8](cityscapes8.md) subset for pipeline testing, and [ADE20K](ade20k.md) (150 scene-parsing classes). Each page documents the exact class list, download steps, and a verified training example.
