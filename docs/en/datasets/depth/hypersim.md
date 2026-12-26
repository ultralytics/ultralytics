---
comments: true
license:
    name: CC-BY-SA-3.0
    url: https://creativecommons.org/licenses/by-sa/3.0/
description: Hypersim is a photorealistic synthetic indoor dataset with exact per-pixel depth, used to train Ultralytics YOLO26-Depth. Download, convert, and train on it.
keywords: Ultralytics, YOLO, depth estimation, Hypersim, synthetic indoor dataset, photorealistic, dense depth, monocular depth
---

# Hypersim Depth Dataset

[Hypersim](https://github.com/apple/ml-hypersim) is a photorealistic synthetic dataset of indoor scenes designed for holistic indoor scene understanding. Its images are ray-traced from professionally created Evermotion 3D interiors, producing highly realistic renderings paired with perfect, dense per-pixel depth ground truth.

Because Hypersim is fully synthetic, every pixel has an exact depth value with no sensor noise, missing returns, or measurement artifacts. This makes it an excellent source of clean, dense indoor geometry for training monocular [depth estimation](https://www.ultralytics.com/glossary/depth-estimation) models.

## Key Features

- Photorealistic **synthetic** indoor scenes, ray-traced from professional Evermotion 3D interiors.
- **Indoor** environments only.
- Dense, perfect **per-pixel depth** ground truth with no sensor noise or missing values.
- Depth range mostly **≤10 m** (with some larger distances).
- Contributes **74,619** images (68,242 train / 6,377 val) to the Ultralytics depth training mix.

## Dataset Structure

The Hypersim depth dataset is split into two subsets:

1. **Train**: 68,242 images with paired dense depth maps for training.
2. **Val**: 6,377 images with paired dense depth maps for validation during training.

Each RGB image is paired with a scaled uint16 depth PNG, following the [Ultralytics depth dataset format](index.md).

## Obtain the Data

Hypersim has no autodownload — the dataset (~1.9 TB of per-scene ZIPs) is distributed by Apple under the [CC BY-SA 3.0 license](https://creativecommons.org/licenses/by-sa/3.0/) and downloaded with the official script from the [ml-hypersim repository](https://github.com/apple/ml-hypersim) (a selective downloader is available in `contrib/99991`):

```bash
git clone https://github.com/apple/ml-hypersim && cd ml-hypersim
python code/python/tools/dataset_download_images.py --downloads_dir ./downloads --decompress_dir ./scenes
```

RGB frames are the `frame.*.tonemap.jpg` previews and depth lives in `frame.*.depth_meters.hdf5`. The stored values are **ray distances to the camera center, not planar depth** — convert before saving, and map the NaN pixels (windows, sky) to 0 (invalid). The published split uses all 74,619 public images and holds out the 42 whole scenes in `VAL_SCENES` below for val. It does not follow the official `metadata_images_split_scene_v1.csv` split. Reference conversion to the Ultralytics depth dataset format:

```python
import shutil
from pathlib import Path

import h5py
import numpy as np

from ultralytics.data.utils import save_depth_png

W, H, FOCAL = 1024, 768, 886.81  # Hypersim camera intrinsics
x, y = np.meshgrid(np.linspace(-W / 2, W / 2, W), np.linspace(-H / 2, H / 2, H))
ray2plane = (FOCAL / np.sqrt(x**2 + y**2 + FOCAL**2)).astype(np.float32)  # distance → planar depth

VAL_SCENES = {
    "ai_001_003",
    "ai_001_008",
    "ai_002_005",
    "ai_007_001",
    "ai_007_005",
    "ai_008_008",
    "ai_010_005",
    "ai_011_006",
    "ai_013_009",
    "ai_017_004",
    "ai_017_006",
    "ai_017_010",
    "ai_018_006",
    "ai_019_001",
    "ai_019_003",
    "ai_019_007",
    "ai_022_010",
    "ai_024_008",
    "ai_024_014",
    "ai_026_006",
    "ai_026_014",
    "ai_027_007",
    "ai_027_008",
    "ai_028_003",
    "ai_031_004",
    "ai_032_002",
    "ai_033_009",
    "ai_034_002",
    "ai_034_003",
    "ai_036_003",
    "ai_036_006",
    "ai_036_007",
    "ai_038_004",
    "ai_043_006",
    "ai_044_007",
    "ai_044_009",
    "ai_052_008",
    "ai_053_002",
    "ai_053_005",
    "ai_053_009",
    "ai_053_016",
    "ai_053_017",
}
src, dst = Path("scenes"), Path("datasets/depth-hypersim")
for h5 in sorted(src.rglob("*.depth_meters.hdf5")):
    scene, cam, frame = h5.parts[-4], h5.parent.name.split("_geometry")[0], h5.name.split(".")[1]
    out = "val" if scene in VAL_SCENES else "train"
    (dst / f"images/{out}").mkdir(parents=True, exist_ok=True)
    (dst / f"depth/{out}").mkdir(parents=True, exist_ok=True)
    rgb = h5.parents[1] / f"{cam}_final_preview" / f"frame.{frame}.tonemap.jpg"
    with h5py.File(h5, "r") as f:
        dist = np.asarray(f["dataset"], np.float32)
    depth = np.nan_to_num(dist * ray2plane, nan=0.0, posinf=0.0, neginf=0.0)  # NaN/inf (sky, glass) → 0 = invalid
    name = f"{scene}_{cam}_{frame}"
    save_depth_png(dst / f"depth/{out}/{name}.png", depth)
    shutil.copy(rgb, dst / f"images/{out}/{name}.jpg")
```

## Role in YOLO26-Depth

Hypersim is one of the **training sources** in the broad multi-dataset mixture (~2.19M images) used to pretrain the Ultralytics YOLO26-Depth models. Within this mix, Hypersim contributes clean, dense indoor geometry that complements noisier real-world sensor data.

There is no standalone held-out Hypersim benchmark in this setup. Instead, the resulting models are evaluated on the standard monocular depth benchmarks: NYU Depth V2, KITTI, Make3D, ETH3D, and iBims-1.

## Dataset YAML

A YAML file is used to define the dataset configuration. It contains information about the dataset's paths, classes, and other relevant information. For Hypersim, the `depth-hypersim.yaml` file defines the paths and the single `depth` class.

!!! example "ultralytics/cfg/datasets/depth-hypersim.yaml"

    ```yaml
    --8<-- "ultralytics/cfg/datasets/depth-hypersim.yaml"
    ```

## Usage

To [train](../../modes/train.md) a [YOLO26n-depth](https://platform.ultralytics.com/ultralytics/yolo26/yolo26n-depth) model on the Hypersim dataset with an image size of 640, you can use the following code snippets.

!!! example "Train Example"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a model
        model = YOLO("yolo26n-depth.pt")  # load a pretrained model (recommended for training)

        # Train the model
        results = model.train(data="depth-hypersim.yaml", epochs=100, imgsz=640)
        ```

    === "CLI"

        ```bash
        # Start training from a pretrained *.pt model
        yolo depth train data=depth-hypersim.yaml model=yolo26n-depth.pt epochs=100 imgsz=640
        ```

## Pretrained Models

The YOLO26 depth family (`yolo26n-depth.pt`, `yolo26s-depth.pt`, `yolo26m-depth.pt`, `yolo26l-depth.pt`, `yolo26x-depth.pt`) auto-downloads from Ultralytics releases and is trained on the broad multi-dataset mix that Hypersim is part of. Explore [YOLO26x-depth](https://platform.ultralytics.com/ultralytics/yolo26/yolo26x-depth) on Ultralytics Platform.

## Citations and Acknowledgments

If you use the Hypersim dataset in your research or development work, please cite the following paper:

!!! quote "Citation"

    === "BibTeX"

        ```bibtex
        @inproceedings{roberts2021hypersim,
              title={Hypersim: A Photorealistic Synthetic Dataset for Holistic Indoor Scene Understanding},
              author={Mike Roberts and Jason Ramapuram and Anurag Ranjan and Atulit Kumar and Miguel Angel Bautista and Nathan Paczan and Russ Webb and Joshua M. Susskind},
              booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
              year={2021}
        }
        ```

We would like to acknowledge the creators of Hypersim for making this photorealistic synthetic indoor dataset available to the computer vision community.

## FAQ

### What is the Hypersim dataset and why is it used for depth training?

Hypersim is a photorealistic synthetic indoor dataset from Apple, ray-traced from professional Evermotion 3D interiors. Because every pixel has an exact depth value with no sensor noise or missing returns, its 74,619 images (68,242 train, 6,377 val) supply clean, dense indoor geometry that complements the noisier real-world sensor data in the YOLO26-Depth training mix.

### How do I obtain and convert Hypersim?

Hypersim has no automatic download. Fetch the scenes (~1.9 TB) with the official script from the [ml-hypersim repository](https://github.com/apple/ml-hypersim), then convert the `depth_meters.hdf5` ray distances to planar depth and write millimeter PNGs with the script in [Obtain the Data](#obtain-the-data). Map NaN pixels such as windows and sky to `0` so they are treated as invalid.

### How do I train a YOLO26 depth model on Hypersim?

Run `yolo depth train data=depth-hypersim.yaml model=yolo26n-depth.pt epochs=100 imgsz=640`, or use the Python example in the [Usage](#usage) section. The [Training](../../modes/train.md) page lists every available argument.
