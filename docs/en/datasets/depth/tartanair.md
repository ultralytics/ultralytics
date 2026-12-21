---
comments: true
license:
    name: CC-BY-4.0
    url: https://creativecommons.org/licenses/by/4.0/
description: Explore the TartanAir depth dataset, a large synthetic AirSim dataset with diverse environments and dense ground truth for training Ultralytics YOLO26-Depth models.
keywords: Ultralytics, YOLO, depth estimation, TartanAir, synthetic dataset, AirSim, visual SLAM, dense depth, monocular depth
---

# TartanAir Depth Dataset

[TartanAir](https://theairlab.org/tartanair-dataset/) is a large-scale synthetic dataset generated in the [AirSim](https://github.com/microsoft/AirSim) simulator. It was created to push the limits of [visual SLAM](https://www.ultralytics.com/glossary/visual-slam-simultaneous-localization-and-mapping) and spans a wide variety of environments — indoor, outdoor, urban, and nature scenes — along with seasonal, weather, and lighting variation, and challenging conditions.

Because TartanAir is rendered in simulation, it provides dense depth ground truth across this diverse set of scenes, making it a strong source of environmental diversity and long-range geometry for training monocular [depth estimation](https://www.ultralytics.com/glossary/depth-estimation) models.

## Key Features

- **Synthetic** data generated in the AirSim simulator.
- Diverse **indoor and outdoor** environments (urban, nature) with seasonal, weather, and lighting variation, plus challenging conditions.
- **Dense** depth ground truth across all scenes.
- Depth range to **~80 m**.
- Contributes **61,470** images (55,660 train / 5,810 val) to the Ultralytics depth training mix.

## Dataset Structure

The TartanAir depth dataset is split into two subsets:

1. **Train**: 55,660 images with paired dense depth maps for training.
2. **Val**: 5,810 images with paired dense depth maps for validation during training.

Each RGB image is paired with a scaled uint16 depth PNG with 256 units per meter (`depth_scale: 256`), following the [Ultralytics depth dataset format](index.md). This represents the full 80 m range at 3.90625 mm resolution.

## Obtain the Data

TartanAir has no autodownload — the data is distributed by CMU's AirLab (see the [dataset page](https://theairlab.org/tartanair-dataset/) for terms) and downloaded with the [tartanair_tools](https://github.com/castacks/tartanair_tools) scripts:

```bash
git clone https://github.com/castacks/tartanair_tools && cd tartanair_tools
python download_training.py --output-dir ./data --rgb --depth --only-left --unzip
```

Depth is already stored as float32 `.npy` in meters (`depth_left/*_left_depth.npy` next to `image_left/*_left.png`), so conversion is just re-arranging and invalidating the sky (rendered as extreme distances; the released mix clips at 80 m to match the [dataset YAML](#dataset-yaml)). TartanAir ships no official val split. The published split holds out the `endofworld` and `seasonsforest_winter` environments, both Easy and Hard with all trajectories, for val and keeps every 5th frame of each trajectory. Reference conversion to the Ultralytics depth dataset format:

```python
import shutil
from pathlib import Path

import numpy as np

from ultralytics.data.utils import save_depth_png

VAL_ENVS = {"endofworld", "seasonsforest_winter"}  # environments held out for validation
src, dst = Path("data"), Path("datasets/depth-tartanair")
for depth_file in sorted(src.rglob("depth_left/*_left_depth.npy")):
    if int(depth_file.name[:6]) % 5:
        continue  # keep every 5th frame
    env, level, traj = depth_file.parts[-5:-2]  # e.g. neighborhood, Easy, P000
    out = "val" if env.lower() in VAL_ENVS else "train"
    (dst / f"images/{out}").mkdir(parents=True, exist_ok=True)
    (dst / f"depth/{out}").mkdir(parents=True, exist_ok=True)
    depth = np.load(depth_file)
    depth[depth > 80.0] = 0.0  # sky/extreme range → 0 = invalid
    frame = depth_file.name.replace("_depth.npy", "")  # e.g. 000000_left
    name = f"{env}_{level}_{traj}_{frame}"  # Easy and Hard reuse trajectory names such as P000
    save_depth_png(dst / f"depth/{out}/{name}.png", depth, scale=256)
    shutil.copy(depth_file.parents[1] / "image_left" / f"{frame}.png", dst / f"images/{out}/{name}.png")
```

## Role in YOLO26-Depth

TartanAir is one of the **training sources** in the broad multi-dataset mixture (~2.19M images) used to pretrain the Ultralytics YOLO26-Depth models. Within this mix, TartanAir contributes synthetic environmental diversity and long-range outdoor geometry that complement indoor and real-world sources.

There is no standalone held-out TartanAir benchmark in this setup. Instead, the resulting models are evaluated on the standard monocular depth benchmarks: NYU Depth V2, KITTI, Make3D, ETH3D, and iBims-1.

## Dataset YAML

A YAML file is used to define the dataset configuration. It contains information about the dataset's paths, classes, and other relevant information. For TartanAir, the `depth-tartanair.yaml` file defines the paths and the single `depth` class.

!!! example "ultralytics/cfg/datasets/depth-tartanair.yaml"

    ```yaml
    --8<-- "ultralytics/cfg/datasets/depth-tartanair.yaml"
    ```

## Usage

To [train](../../modes/train.md) a [YOLO26n-depth](https://platform.ultralytics.com/ultralytics/yolo26/yolo26n-depth) model on the TartanAir dataset with an image size of 640, you can use the following code snippets.

!!! example "Train Example"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a model
        model = YOLO("yolo26n-depth.pt")  # load a pretrained model (recommended for training)

        # Train the model
        results = model.train(data="depth-tartanair.yaml", epochs=100, imgsz=640)
        ```

    === "CLI"

        ```bash
        # Start training from a pretrained *.pt model
        yolo depth train data=depth-tartanair.yaml model=yolo26n-depth.pt epochs=100 imgsz=640
        ```

## Pretrained Models

The YOLO26 depth family (`yolo26n-depth.pt`, `yolo26s-depth.pt`, `yolo26m-depth.pt`, `yolo26l-depth.pt`, `yolo26x-depth.pt`) auto-downloads from Ultralytics releases and is trained on the broad multi-dataset mix that TartanAir is part of. Explore [YOLO26x-depth](https://platform.ultralytics.com/ultralytics/yolo26/yolo26x-depth) on Ultralytics Platform.

## Citations and Acknowledgments

If you use the TartanAir dataset in your research or development work, please cite the following paper:

!!! quote "Citation"

    === "BibTeX"

        ```bibtex
        @inproceedings{wang2020tartanair,
              title={TartanAir: A Dataset to Push the Limits of Visual SLAM},
              author={Wenshan Wang and Delong Zhu and Xiangwei Wang and Yaoyu Hu and Yuheng Qiu and Chen Wang and Yafei Hu and Ashish Kapoor and Sebastian Scherer},
              booktitle={IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
              year={2020}
        }
        ```

We would like to acknowledge the creators of TartanAir for making this diverse synthetic dataset available to the computer vision community.

## FAQ

### What is the TartanAir dataset?

TartanAir is a large synthetic dataset rendered in the AirSim simulator, originally built to stress visual SLAM. It spans indoor, outdoor, urban, and natural environments under varied season, weather, and lighting conditions, and contributes 61,470 images (55,660 train, 5,810 val) with dense depth to roughly 80 m to the YOLO26-Depth training mix.

### How do I obtain and convert TartanAir?

TartanAir has no automatic download. Fetch the RGB and depth data with the [tartanair_tools](https://github.com/castacks/tartanair_tools) scripts, then convert the float32 `.npy` depth in meters to uint16 PNGs with `depth_scale: 256`, clipping sky pixels beyond 80 m to `0`. The published split holds out `endofworld` and `seasonsforest_winter` for validation and keeps every 5th frame, as shown in [Obtain the Data](#obtain-the-data).

### How do I train a YOLO26 depth model on TartanAir?

Run `yolo depth train data=depth-tartanair.yaml model=yolo26n-depth.pt epochs=100 imgsz=640`, or use the Python example in the [Usage](#usage) section. The [Training](../../modes/train.md) page lists every available argument.
