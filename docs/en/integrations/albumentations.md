---
title: Albumentations Augmentation for YOLO26
comments: true
description: Ultralytics YOLO26 applies Albumentations transforms during training once albumentations is installed. Covers the default set, the augmentations argument, labels per task, versions and resume.
keywords: YOLO26, Albumentations, Ultralytics, data augmentation, augmentations argument, custom transforms, albumentations log line, spatial transforms, RandomGridShuffle, flip_idx
---

# Enhance Your Dataset to Train YOLO26 Using Albumentations

<img width="1024" src="https://cdn.ul.run/i/4b2e7699e6c61f597b2f0abf7e4dd53d.avif" alt="Blur, MedianBlur, ToGray and CLAHE, the Ultralytics default Albumentations set, each applied to the same construction site image">

[Albumentations](https://albumentations.ai/) is an open-source Python library of image augmentations. When `albumentations` 1.4.4 or later is installed, [Ultralytics YOLO26](../models/yolo26.md) training applies four of its transforms, each to about one training image in a hundred, with no code change, and the `augmentations` training argument replaces them with your own list.

## At a Glance

| Property    | Details                                                                                                                                                    |
| ----------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Switch      | Installing `albumentations`; no setting or argument turns it on                                                                                            |
| Package     | [`albumentations`](https://pypi.org/project/albumentations/) 1.0.3 or later; the default set needs 1.4.4, and `ultralytics[extra]` requires 1.4.6 or later |
| Default set | `Blur`, `MedianBlur`, `ToGray` and `CLAHE`, each at `p=0.01`, see [What Gets Applied](#what-gets-applied)                                                  |
| Custom set  | `augmentations=[...]` replaces the default set, `augmentations=[]` removes it, see [Custom Transforms](#custom-transforms)                                 |
| Tasks       | Detect, segment, semantic, depth, pose and OBB training; classification uses its own torchvision pipeline                                                  |
| Scope       | Training images only: validation, prediction and export never apply Albumentations                                                                         |

!!! tip "Train on Ultralytics Platform"

    Cloud training on [Ultralytics Platform](https://platform.ultralytics.com) runs in the [Ultralytics Docker image](../guides/docker-quickstart.md), which installs `albumentations`, so the default set applies there too. See [Cloud Training](../platform/train/cloud-training.md).

## Quickstart

Install Ultralytics ([installation guide](../quickstart.md)) and Albumentations in one environment:

```bash
pip install ultralytics albumentations
```

| Requirement      | Version                                                                                                                             |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| Python           | 3.8 or later; `albumentations` 1.4.19 and later need 3.9; ran with 3.12.3 and 3.8.20                                                |
| `albumentations` | 1.0.3 or later, 1.4.4 for the default set; ran with 2.0.8, plus the versions in [Albumentations Versions](#albumentations-versions) |
| `ultralytics`    | Ran with 8.4.230                                                                                                                    |
| OS               | Ran on Linux x86-64 and macOS on Apple silicon                                                                                      |

Train Ultralytics YOLO26 [as usual](../modes/train.md); the default set applies with no extra argument:

!!! example "Train with the default Albumentations set"

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n.pt")
        model.train(data="coco8.yaml", epochs=3, imgsz=640)
        ```

    === "CLI"

        ```bash
        yolo train model=yolo26n.pt data=coco8.yaml epochs=3 imgsz=640
        ```

With `albumentations` 2.0.8, the Ultralytics training log lists the transforms that run, those with `p` above 0, when the training images load:

```text
albumentations: Blur(p=0.01, blur_limit=(3, 7)), MedianBlur(p=0.01, blur_limit=(3, 7)), ToGray(p=0.01, method='weighted_average', num_output_channels=3), CLAHE(p=0.01, clip_limit=(1.0, 4.0), tile_grid_size=(8, 8))
```

The same line appears again when [`close_mosaic`](../usage/cfg.md#train-settings) rebuilds the training transforms for the last epochs. No `albumentations:` line means no Albumentations transform runs, see [Limitations](#limitations-and-troubleshooting).

## What Gets Applied

Ultralytics builds this default set in the [`Albumentations` class](../reference/data/augment.md#ultralytics.data.augment.Albumentations):

| Transform    | `p`  | Arguments, as logged by 2.0.8                        | Effect                                                              |
| ------------ | ---- | ---------------------------------------------------- | ------------------------------------------------------------------- |
| `Blur`       | 0.01 | `blur_limit=(3, 7)`                                  | Mean filter with a random odd kernel size                           |
| `MedianBlur` | 0.01 | `blur_limit=(3, 7)`                                  | Median filter with a random odd kernel size                         |
| `ToGray`     | 0.01 | `method='weighted_average'`, `num_output_channels=3` | Grayscale image, kept as 3 channels                                 |
| `CLAHE`      | 0.01 | `clip_limit=(1.0, 4.0)`, `tile_grid_size=(8, 8)`     | Contrast Limited Adaptive Histogram Equalization on a grid of tiles |

Each transform is drawn on its own for every training image, so about 3.9% of the images get at least one of the four. Ultralytics also builds `RandomBrightnessContrast`, `RandomGamma` and `ImageCompression` with `p=0.0`; they never run, and the log line leaves them out.

Albumentations runs after `mosaic`, `copy_paste`, `mixup`, `cutmix` and the geometric warp of `degrees`, `translate`, `scale`, `shear` and `perspective`, and before the `hsv_h`, `hsv_s` and `hsv_v` color jitter and the `flipud` and `fliplr` flips, as in the [augmentation guide](../guides/yolo-data-augmentation.md). It receives the image as the training loader holds it: a BGR array, or a single-channel array for grayscale datasets. It skips images with another channel count, such as multispectral images, while the log line still lists the set. By task:

| Task                             | Albumentations | Labels a spatial transform moves                          |
| -------------------------------- | -------------- | --------------------------------------------------------- |
| [Detect](../tasks/detect.md)     | Applied        | Boxes                                                     |
| [Segment](../tasks/segment.md)   | Applied        | Boxes and polygons                                        |
| [Semantic](../tasks/semantic.md) | Applied        | The class mask                                            |
| [Depth](../tasks/depth.md)       | Applied        | The depth map                                             |
| [Classify](../tasks/classify.md) | Not applied    | -                                                         |
| [Pose](../tasks/pose.md)         | Applied        | Boxes and keypoints, left and right swapped by `flip_idx` |
| [OBB](../tasks/obb.md)           | Applied        | Rotated boxes                                             |

The label column comes from a `HorizontalFlip(p=1.0)` list run through each task's 8-image dataset at `imgsz=320`, comparing one sample before and after Albumentations. Boxes, polygons and keypoints matched the mirrored labels within 1.2 pixels, and the class masks and depth maps were mirrored exactly. All ran on Linux x86-64; segment and pose also ran on macOS.

## Custom Transforms

### Replace the Default Set

Pass a list of Albumentations transforms to the `augmentations` training argument. Ultralytics YOLO26 then applies your list instead of the default set, and every other [augmentation argument](../guides/yolo-data-augmentation.md), such as `mosaic`, `hsv_h` or `degrees`, keeps its value. The transform arguments in this example need `albumentations` 1.4.22 or later, which needs Python 3.9 or later:

```python
import albumentations as A

from ultralytics import YOLO

model = YOLO("yolo26n.pt")
model.train(
    data="coco8.yaml",
    epochs=3,
    imgsz=640,
    augmentations=[
        A.Blur(blur_limit=7, p=0.5),
        A.GaussNoise(std_range=(0.0124, 0.0277), p=0.3),
        A.CLAHE(clip_limit=4.0, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
    ],
)
```

Many transforms, or expensive ones, slow training, so start with a small set and watch the epoch time. The [augmentation guide](../guides/yolo-data-augmentation.md#custom-albumentations-transforms-augmentations) has a longer example with `A.OneOf` groups, and the [Albumentations documentation](https://albumentations.ai/docs/) lists every transform.

### Use the CLI or a YAML File

Ultralytics stores the list in the run's `args.yaml` in the serialized form that `A.to_dict()` returns, and accepts that form from the CLI and from a configuration file. An Ultralytics YOLO26 CLI training with one transform:

```bash
yolo train model=yolo26n.pt data=coco8.yaml epochs=3 imgsz=640 \
  "augmentations=[{'transform': {'__class_fullname__': 'CLAHE', 'p': 0.5}}]"
```

The same list in a configuration file, passed with `cfg=`:

```yaml
# custom_aug.yaml
augmentations:
    - transform:
          __class_fullname__: CLAHE
          p: 0.5
```

```bash
yolo train model=yolo26n.pt data=coco8.yaml epochs=3 imgsz=640 cfg=custom_aug.yaml
```

Each entry needs the `transform` key: with an entry that lacks it, Ultralytics restores none of the list and trains without Albumentations, see [Limitations](#limitations-and-troubleshooting).

### Turn Albumentations Off

An empty list removes the default set, and the log line then reads `albumentations:` with nothing after it. Turn off Ultralytics Albumentations transforms for one training:

!!! example "Train without Albumentations"

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n.pt")
        model.train(data="coco8.yaml", epochs=3, imgsz=640, augmentations=[])
        ```

    === "CLI"

        ```bash
        yolo train model=yolo26n.pt data=coco8.yaml epochs=3 imgsz=640 'augmentations=[]'
        ```

Uninstalling `albumentations` turns them off for every training.

### Spatial Transforms and Labels

A transform that moves pixels, such as a crop, flip, rotation or affine warp, also moves the labels, including when it sits inside `A.OneOf`, `A.SomeOf` or `A.Compose`. Ultralytics YOLO26 detection training with a random crop:

```python
import albumentations as A

from ultralytics import YOLO

model = YOLO("yolo26n.pt")
model.train(
    data="coco8.yaml",
    epochs=3,
    imgsz=640,
    augmentations=[A.RandomResizedCrop(size=(640, 640), scale=(0.5, 1.0), p=0.5)],
)
```

Set `size` to the training `imgsz`; see [Limitations](#limitations-and-troubleshooting) for the error any other `size` causes when `p` is below 1.

<img width="1024" src="https://cdn.ul.run/i/cac9a5f3531fd13f9c141f9e398ee120.avif" alt="A construction PPE image before and after RandomResizedCrop: the dashed square marks the crop, and the boxes inside it are scaled with the image while boxes outside it are dropped">

This image comes from the Ultralytics training transforms run on one construction PPE image at `imgsz=1280`, with `mosaic` and the geometric warp off and `RandomResizedCrop(scale=(0.3, 0.3), ratio=(1.0, 1.0), p=1.0)`. The crop kept 16 of the 27 boxes: boxes inside the crop are scaled with the image, boxes cut by its edge are clipped, and boxes outside it are dropped. Two cases differ:

- **Pose**: a reflection such as `A.HorizontalFlip` swaps left and right keypoints by the dataset's `flip_idx`. Without `flip_idx` in the dataset YAML, the keypoints are mirrored but keep their left and right names.
- **`A.RandomGridShuffle`**: shuffles tiles, which no polygon or keypoint can follow, so it raises `NotImplementedError` on segment, pose and OBB data, and on detect or semantic data labeled with polygons. It works on box-labeled detect data, semantic data with mask images, and depth data.

### Your Own Transform Class

Ultralytics saves the list in checkpoints with `A.to_dict()`, which cannot store a function. An `A.Lambda` at the top of the list raises `TypeError` when training starts; inside `A.OneOf` or `A.Compose`, an `A.Lambda` without `name` raises `ValueError`, and one with `name` makes Ultralytics drop the whole list and train without Albumentations. Write a subclass of `A.ImageOnlyTransform` (or `A.DualTransform` for a spatial transform) in a module of its own:

```python
# my_transforms.py
import albumentations as A


class Darken(A.ImageOnlyTransform):
    """Scale pixel values by a fixed factor."""

    def __init__(self, factor=0.7, p=0.5):
        """Store the scale factor and the probability of applying the transform."""
        super().__init__(p=p)
        self.factor = factor

    def apply(self, img, **params):
        """Return the image scaled by the factor."""
        return (img * self.factor).astype(img.dtype)

    def get_transform_init_args_names(self):
        """Name the arguments that A.to_dict() saves."""
        return ("factor",)
```

Then train Ultralytics YOLO26 with it from a script next to that module:

```python
from my_transforms import Darken

from ultralytics import YOLO

model = YOLO("yolo26n.pt")
model.train(data="coco8.yaml", epochs=3, imgsz=640, augmentations=[Darken(factor=0.7, p=0.5)])
```

Albumentations finds the class again only in a process that has imported its module. Import it before you [resume](#resume-and-multi-gpu) such a training, which rules out `yolo train resume` from the CLI; multi-GPU training cannot use it, because its processes import only Ultralytics before they rebuild the list.

## Albumentations Versions

Ultralytics accepts `albumentations` 1.0.3 or later. Each version below trained YOLO26n on 8-image datasets with the default set and with a `HorizontalFlip` list, for every task except classification (1.4.22: detect only; 1.4.18: detect and pose), with `ultralytics` 8.4.230 on Python 3.12, and 1.4.18 on Python 3.8:

| `albumentations`                                      | Default set                                                                                                        | Custom list |
| ----------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ | ----------- |
| 1.0.2                                                 | Not applied, no message                                                                                            | Not applied |
| 1.0.3, 1.3.1, 1.4.3                                   | Not applied, logs `albumentations: ImageCompression.__init__() got an unexpected keyword argument 'quality_range'` | Applied     |
| 1.4.4, 1.4.6, 1.4.18, 1.4.20 to 1.4.22, 1.4.24, 2.0.8 | Applied                                                                                                            | Applied     |

- **Argument names**: Albumentations renamed constructor arguments between versions, for example `var_limit` of `GaussNoise` became `std_range`. Use the names that the documentation of your installed version shows. For `A.GaussNoise`:
    - 2.0.8: `var_limit=(10.0, 50.0)` warns `Argument(s) 'var_limit' are not valid for transform GaussNoise`, and the default `std_range=(0.2, 0.44)` runs.
    - 1.4.24: accepts `var_limit` with the warning `` `var_limit` deprecated. Use `std_range` instead. ``
    - 1.4.4, 1.4.6, 1.4.18, 1.4.20 and 1.4.21: `std_range` is ignored, with a warning from 1.4.6.
    - 1.4.3 and earlier: `std_range` raises `TypeError`.
- **Randomness**: From `albumentations` 1.4.21, which has its own random generator, Ultralytics seeds it in each DataLoader worker from that worker's seed; earlier versions draw from Python's and NumPy's global generators, which Ultralytics seeds per worker the same way. In a training DataLoader with 2 workers, the workers drew different values, and a second run with the same seed drew the same values in each worker, on 1.0.3, 1.3.1, 1.4.3, 1.4.4, 1.4.6, 1.4.20, 1.4.21, 1.4.24 and 2.0.8. On CPU and Apple MPS, Ultralytics trains with `workers=0`, so the transforms run in the main process.

## Resume and Multi-GPU

- **Resume**: `last.pt` holds the `augmentations` list while training runs, and `resume` restores it; the `albumentations:` line of the resumed training shows the restored list. Pass `augmentations=` together with `resume=True` to train the remaining epochs with another list. A new training started from a finished `best.pt` or `last.pt` uses the default set unless you pass `augmentations=` again; the run's `args.yaml` keeps the list.
- **Multi-GPU**: the list reaches each GPU process in the serialized form of `A.to_dict()`, so built-in transforms are rebuilt there; your own class is not, see [Your Own Transform Class](#your-own-transform-class).

## Limitations and Troubleshooting

- **No `albumentations:` line in the log of a detect, segment, semantic, depth, pose or OBB training**: `albumentations` is not installed in the environment that trains, and Ultralytics prints no message about it. Install it with `pip install albumentations`. `albumentations` 1.0.2 and earlier are skipped the same way.
- **`albumentations: ImageCompression.__init__() got an unexpected keyword argument 'quality_range'`**: `albumentations` 1.0.3 to 1.4.3 cannot build the default set, so the training runs without any Albumentations transform. Upgrade with `pip install -U albumentations`.
- **`albumentations: '...'` with a quoted name, for example `albumentations: 'my_transforms.Darken'` or `albumentations: 'transform'`, or `albumentations: To deserialize a non-serializable transform with name ...`**: Ultralytics could not rebuild a serialized list, because the module of a custom class was not imported, an entry lacks the `transform` key, or the list holds a named `A.Lambda`. The training continues without any Albumentations transform; import the module, or fix the entry.
- **`TypeError: A.Lambda augmentations can't be saved in checkpoints. Subclass A.ImageOnlyTransform or A.DualTransform in an importable module instead.`**: see [Your Own Transform Class](#your-own-transform-class).
- **`RuntimeError: stack expects each tensor to be equal size`**: the `size` of a spatial transform such as `A.RandomResizedCrop` differs from `imgsz`, and the transform runs on some images of a batch only. Set `size=(imgsz, imgsz)`.
- **`NotImplementedError: RandomGridShuffle cannot preserve polygon or keypoint topology`**: remove `A.RandomGridShuffle` from trainings whose labels are polygons or keypoints: segment, pose and OBB, and detect or semantic datasets labeled with polygons.
- **`UserWarning: Argument(s) 'var_limit' are not valid for transform GaussNoise`** or **`UserWarning: Argument 'std_range' is not valid and will be ignored`**: the argument name belongs to another `albumentations` version, and the transform runs with its default value; see [Albumentations Versions](#albumentations-versions).

For other errors, see the [Common Issues guide](../guides/yolo-common-issues.md).

## About Albumentations

[Albumentations](https://github.com/albumentations-team/albumentations/) is an open-source image augmentation library, introduced in a [2018 paper](https://arxiv.org/pdf/1809.06839), with [more than 70 transforms](https://github.com/albumentations-team/albumentations?tab=readme-ov-file#list-of-augmentations) for images, masks, bounding boxes and keypoints, and [published speed benchmarks](https://albumentations.ai/docs/benchmarks/image-benchmarks/). Its [documentation](https://albumentations.ai/docs/) describes each transform and its arguments.

## FAQ

### How do I add custom Albumentations transforms to Ultralytics YOLO26 training?

Ultralytics YOLO26 takes a list of Albumentations transforms in the `augmentations` training argument and applies it in place of the default set, as in [Replace the Default Set](#replace-the-default-set); the CLI and YAML files take the serialized form shown in [Use the CLI or a YAML File](#use-the-cli-or-a-yaml-file).

### How do I turn off Albumentations in Ultralytics YOLO training?

Ultralytics YOLO applies no Albumentations transform when you pass `augmentations=[]`, or when `albumentations` is not installed; see [Turn Albumentations Off](#turn-albumentations-off).

### Why does my Ultralytics YOLO training log no `albumentations:` line?

Ultralytics YOLO prints an `albumentations:` line whenever `albumentations` 1.0.3 or later imports, listing the set or the error that stopped it, so a missing line usually means `albumentations` is not installed in the training environment; see [Limitations](#limitations-and-troubleshooting).

### Does Ultralytics apply Albumentations to classification training?

No: Ultralytics YOLO classification training uses its own torchvision pipeline and ignores `augmentations`; change it through a custom dataset class, as in the [classification custom transforms example](../tasks/classify.md#custom-transforms).
