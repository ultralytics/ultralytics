---
comments: true
description: Monocular depth estimation with Ultralytics YOLO26. Predict metric depth maps from single RGB images, fine-tune on custom data, calibrate scale, and export.
keywords: monocular depth estimation, YOLO26, depth map, per-pixel depth, NYU Depth V2, DPT, dense prediction, Depth Anything V2, Ultralytics
model_name: yolo26n-depth
---

# Monocular Depth Estimation with Ultralytics YOLO

<img width="1024" src="https://cdn.ul.run/i/7a53b502cdffcaa1bbf61ca1690a2dde.avif" alt="Monocular depth estimation examples">

Monocular [depth estimation](https://www.ultralytics.com/glossary/depth-estimation) predicts a per-pixel depth map from a single RGB image. Each output pixel holds a depth value in meters representing the estimated distance from the camera to that surface point.

The output of a depth model is a dense float map of shape `(H, W)` aligned to the input image. This per-pixel representation makes monocular depth estimation well-suited for [3D scene reconstruction](https://www.ultralytics.com/glossary/3d-reconstruction), robot navigation, AR/VR content creation, and any application that requires spatial layout from a single camera.

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/i-V1kRCJD0M"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> Monocular Depth Estimation with Ultralytics YOLO26 | Python Tutorial | Vision AI 🚀
</p>

!!! tip

    Use `task=depth` or the `yolo depth` CLI task for monocular depth estimation. YOLO26 depth model files use the `-depth` suffix, such as `yolo26n-depth.pt`.

## Models

[YOLO26 depth models](https://www.ultralytics.com/blog/ultralytics-yolo26-now-supports-monocular-depth-estimation) pretrained on a broad multi-dataset mix (indoor + outdoor, ~2.19M images) are shown below. The metrics columns are reported on the [NYU Depth V2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html) Eigen test split.

[Models](https://github.com/ultralytics/ultralytics/tree/main/ultralytics/cfg/models) download automatically from the latest Ultralytics [release](https://github.com/ultralytics/assets/releases) on first use.

{% include "macros/yolo-depth-perf.md" %}

- **δ<sup>NYU</sup><sub>1</sub>** is the fraction of pixels where the predicted depth is within a factor of 1.25 of the ground truth, on the NYU Depth V2 Eigen test split (654 images) with multi-scale + horizontal-flip TTA and log-least-squares alignment.
- Single-scale accuracy without TTA is reproducible with `yolo depth val model=yolo26n-depth.pt data=nyu-depth.yaml imgsz=768 device=0` (substitute `model=` for each size), which uses median (scale-only) alignment and scores lower: δ<sub>1</sub> 0.783 (n), 0.793 (s), 0.840 (m), 0.853 (l), 0.860 (x).
- **abs_rel** is the mean absolute relative error between predicted and ground-truth depth values.
- **rmse** is the root mean squared error in meters.
- **Speed** is inference-only latency (pre/post-processing excluded) at `imgsz=768`, `batch=1`, reported as mean ± std over timed runs after warmup. **CPU ONNX** is ONNX Runtime fp32 on a 32-core Intel Xeon (Skylake); **T4 TensorRT10** is TensorRT fp16 on a Tesla T4.
- **params** and **FLOPs** are measured at 768×768, the training resolution of the released weights.

See the [unreleased YOLO27 preview](../models/yolo27.md#performance-metrics) for preliminary NYU Depth V2 results.

### Speed compared to Depth Anything V2

Depth Anything V2 is a [widely used open baseline](https://www.ultralytics.com/blog/best-depth-estimation-models) for monocular depth. Its DINOv2 [vision transformer](https://www.ultralytics.com/glossary/vision-transformer-vit) backbone and DPT decoder are compute-heavy, so on the same Tesla T4 under TensorRT fp16 the smallest released Depth Anything V2 model is slower than every YOLO26 depth model — including YOLO26x-depth, which carries more than twice the parameters.

At ~768 px — `imgsz=768` for YOLO26, the resolution its released weights are trained at, and 770 px for Depth Anything V2, whose DINOv2 backbone requires a multiple of its patch size of 14:

{% include "macros/yolo-depth-speed-comparison.md" %}

At ~640 px — `imgsz=640` and 644 px respectively — the ordering is unchanged, and YOLO26n-depth is 5.9× faster than Depth Anything V2 Small:

| Model                   | T4 TensorRT10 (ms) |   FPS |
| ----------------------- | -----------------: | ----: |
| Depth Anything V2 Base  |              35.10 |  28.5 |
| Depth Anything V2 Small |              13.62 |  73.4 |
| YOLO26x-depth           |              10.26 |  97.5 |
| YOLO26l-depth           |               6.14 | 162.8 |
| YOLO26m-depth           |               4.71 | 212.1 |
| YOLO26s-depth           |               3.08 | 324.4 |
| YOLO26n-depth           |               2.29 | 436.9 |

- Latency is inference-only, `batch=1`, TensorRT fp16 on a Tesla T4 — the same harness as the model table above, shown here to two decimals; FPS is the reciprocal of the unrounded latency. The **Speedup** columns divide the Depth Anything V2 Small (20.99 ms) and Base (55.40 ms) latency by the YOLO26 latency.
- Depth Anything V2 Small and Base are the released ViT-S and ViT-B checkpoints.
- The comparison covers latency only — the two model families are not evaluated here under a shared accuracy protocol.

### Depth range and the log-depth head

The depth head predicts `exp(logit)` — **unbounded** (~0.02–150 m) — and **decouples scene shape from absolute scale**: the network predicts a relative log-depth field, and absolute meters are set by a separate two-parameter transform (`exp(a·log d + b)`) recovered at evaluation, by lightweight calibration, or by fine-tuning. The common alternative, a bounded `sigmoid × max_depth` head, instead bakes a fixed ceiling into the architecture, so any depth beyond `max_depth` is clipped — which prevents training on, and predicting, longer-range scenes.

**Controlled A/B — same data, same schedule, only the head differs.** Training both heads from scratch on an identical mix of indoor (≤10 m) and outdoor (≤80 m) data:

| Head                         | Output range   | Mixed-range val δ<sub>1</sub> | Training behavior       |
| ---------------------------- | -------------- | ----------------------------: | ----------------------- |
| `sigmoid × max_depth` (10 m) | bounded 0–10 m |                         0.221 | **plateaus at epoch 1** |
| `log` (unbounded)            | 0–~150 m       |              **0.367** (+66%) | improves throughout     |

The bounded head cannot represent the >10 m majority of outdoor pixels, so it stops improving almost immediately; the `log` head learns from the full range.

**The failure mode it fixes — single-dataset fine-tuning, stratified by range.** Fine-tuning a bounded (10 m) head on individual datasets works when the data fits the cap and collapses when it exceeds it:

| Dataset   | Depth range  |                         Bounded-head δ<sub>1</sub> |
| --------- | ------------ | -------------------------------------------------: |
| SUN RGB-D | ≤10 m        |                                            0.78 ✅ |
| Hypersim  | mostly ≤10 m |                                            0.74 ✅ |
| KITTI     | ~80 m        | 0.08 ❌ (abs_rel ≈ 7.0 — the 80/10 scale mismatch) |
| vKITTI2   | 80 m         |                                            0.04 ❌ |

The collapse lands exactly at the cap boundary. The `log` head has no such boundary.

**Released models — cross-range performance.** The shipped `log`-head family, evaluated across benchmarks spanning 10 m (NYU, iBims-1) to 80 m (KITTI), with scale-aligned δ<sub>1</sub>:

| Benchmark   | Range | YOLO26x-depth (`log`) | prior bounded release |
| ----------- | ----- | --------------------: | --------------------: |
| NYU Eigen   | 10 m  |                 0.933 |                 0.934 |
| iBims-1     | 10 m  |                 0.961 |                 0.945 |
| ETH3D       | ~60 m |                 0.959 |                 0.931 |
| Make3D      | ~70 m |                 0.302 |                 0.296 |
| KITTI Eigen | 80 m  |             **0.942** |                 0.891 |
| **Mean**    | —     |             **0.819** |                 0.799 |

Both columns are as published. The other rows are scored with the TTA and log-least-squares protocol described on their dataset pages, which the validator in this repo does not implement, so the KITTI row cannot be re-measured on the same footing; the [KITTI page](../datasets/depth/kitti.md) carries numbers measured on the canonical 652-frame Eigen split instead.

The largest gains are on the longer-range outdoor benchmarks (KITTI, ETH3D) — exactly where a fixed 10 m ceiling hurts most — while indoor performance is retained.

## Train

[Train](../usage/cfg.md#train-settings) a [YOLO26n-depth](https://platform.ultralytics.com/ultralytics/yolo26/yolo26n-depth) model on the [Depth8](https://platform.ultralytics.com/ultralytics/datasets/depth8) dataset for 100 [epochs](https://www.ultralytics.com/glossary/epoch) at image size 640.

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a model
        model = YOLO("yolo26n-depth.yaml")  # build a new model from YAML
        model = YOLO("yolo26n-depth.pt")  # load a pretrained model (recommended for training)
        model = YOLO("yolo26n-depth.yaml").load("yolo26n-depth.pt")  # build from YAML and transfer weights

        # Train the model
        results = model.train(data="depth8.yaml", epochs=100, imgsz=640)
        ```

    === "CLI"

        ```bash
        # Build a new model from YAML and start training from scratch
        yolo depth train data=depth8.yaml model=yolo26n-depth.yaml epochs=100 imgsz=640

        # Start training from a pretrained *.pt model
        yolo depth train data=depth8.yaml model=yolo26n-depth.pt epochs=100 imgsz=640

        # Build a new model from YAML, transfer pretrained weights to it and start training
        yolo depth train data=depth8.yaml model=yolo26n-depth.yaml pretrained=yolo26n-depth.pt epochs=100 imgsz=640
        ```

See full `train` mode details in the [Train](../modes/train.md) page. Depth models can also be trained with [Ultralytics Platform cloud training](../platform/train/cloud-training.md).

### Dataset format

Depth estimation datasets pair each RGB image with a scaled uint16 depth PNG or floating-point NPY depth map in meters. PNG values use millimeters by default; datasets with another convention set `depth_scale` in their YAML. The loader derives the depth path by replacing the `images` component with `depth`, preferring `.png` and falling back to `.npy`.

```text
dataset/
├── images/
│   ├── train/
│   └── val/
└── depth/
    ├── train/
    └── val/
```

For example, an image at `images/train/scene_001.jpg` is paired with a depth map at `depth/train/scene_001.png`. See the [Depth Estimation Dataset Guide](../datasets/depth/index.md) for the full format specification.

### Fine-tuning on your own data

When adapting a pretrained depth model to a custom dataset, **lower the learning rate and use the AdamW optimizer**. The default optimizer settings are tuned for training from scratch; applied to an already-converged depth model they can overwrite the pretrained knowledge and degrade results — especially when [fine-tuning](https://www.ultralytics.com/glossary/fine-tuning) on a single domain.

!!! example "Recommended fine-tuning recipe"

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26s-depth.pt")  # start from pretrained weights

        model.train(
            data="path/to/your_dataset.yaml",
            epochs=20,
            imgsz=640,
            optimizer="AdamW",
            lr0=1e-4,  # ~100x below the from-scratch default
            warmup_bias_lr=1e-4,  # keep warmup gentle too
        )
        ```

    === "CLI"

        ```bash
        yolo depth train data=path/to/your_dataset.yaml model=yolo26s-depth.pt \
          epochs=20 imgsz=640 optimizer=AdamW lr0=1e-4 warmup_bias_lr=1e-4
        ```

Additional tips:

- **Augmentation is controlled by the standard args** (`degrees`, `translate`, `scale`, `shear`, `perspective`, `flipud`, `fliplr`, `hsv_h`, `hsv_s`, `hsv_v`); the geometric warp and flips are applied identically to the paired depth map. To see the exact recipe used for the released YOLO26-Depth weights, inspect the `train_args` stored in the checkpoint — see [Inspecting YOLO26 Checkpoint Training Args](../guides/yolo26-training-recipe.md#inspecting-yolo26-checkpoint-training-args).
- **`mosaic`, `mixup`, `cutmix`, and `copy_paste` are not implemented for depth.** The depth dataset loader automatically sets these probabilities to 0, so passing them has no effect. These augmentations are not supported because they combine multiple images, which would produce invalid paired depth maps.
- **Any depth range works out of the box.** The `log`-head models predict unbounded depth, so they adapt to short-range (macro) or long-range (outdoor/driving) data without changes. Setting `max_depth:` in your dataset YAML (in meters) bounds which GT pixels count toward validation metrics.
- **Retain general performance.** If you need the model to stay accurate on scenes beyond your training set, mix a small fraction (~5–10%) of diverse general-purpose images into your training data; this substantially reduces [forgetting](https://www.ultralytics.com/glossary/catastrophic-forgetting) during fine-tuning.
- **Train from scratch** (`model=yolo26s-depth.yaml`) only if your domain is very different and you have a large dataset — there the default `optimizer=auto` is appropriate, since there are no pretrained weights to preserve.

### Calibrating the depth scale

The depth head separates **shape** (relative scene structure) from **scale** (absolute meters). If a model already produces good relative depth on your scenes but the absolute values are off for your camera, you can correct the scale in seconds with `model.calibrate()` — a closed-form, scale-only fit of the head's log-affine transform against a small labeled set, applied only when it scores best on cross-validated held-out δ<sub>1</sub>, with **no gradient training and no change to the network weights**, so it cannot degrade the relative structure.

!!! example "Scale calibration"

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26s-depth.pt")

        # Fit scale on a labeled split (~100+ images is enough), then persist it
        model.calibrate(data="path/to/your_dataset.yaml")
        model.save("yolo26s-depth-calibrated.pt")
        ```

Calibration needs ground-truth depth to fit against, so it runs on a labeled split — it is not something that can happen at blind inference. It fits and scores on the same pixels the val metrics evaluate: GT at or beyond the dataset YAML's `max_depth` (default 100 m) is excluded. Use it when relative depth is already good and only the scale/range is wrong; if the relative structure itself needs to change for your domain, [fine-tune](#fine-tuning-on-your-own-data) instead.

`model.calibrate()` scores three candidates by raw-scale δ<sub>1</sub> on held-out images, using two-fold cross-validation over up to about 200 images from the labeled split, and writes the winner into the model:

- **identity**: the raw head output, with no calibration.
- **current**: the calibration the model already carries, such as the one baked into the released checkpoints.
- **scale-only**: a new global scale, refit on all of those images when selected.

Identity is kept unless current or scale-only beats it by more than 0.002 δ<sub>1</sub>; otherwise the higher-scoring of the two wins, and a tie keeps current. A model therefore keeps its existing calibration unless the new scale scores higher, or unless neither calibration beats the raw output by that margin.

Training runs the same selection for you automatically: after `model.train(...)` completes, the best and last checkpoints are calibrated on the validation set so they output metric-scaled depth out of the box. A model trained from a YAML starts without calibration, so current equals identity. A model fine-tuned from a released checkpoint inherits that checkpoint's calibration, which competes as current.

The released `yolo26*-depth.pt` checkpoints ship with this calibration already baked in, fit on the pretraining validation mix. It is a single global scale across all domains, so for the most accurate absolute depth on a specific camera or scene type, run `model.calibrate()` on a small labeled split from your own data.

#### Getting ground-truth depth without a depth camera

If your camera has no depth sensor, you can still calibrate for it. Calibration fits one global scale and ignores pixels with 0 depth, so a few measured points per image are enough.

1.  **Collect images.** Take 50 to 150 images with your camera at the resolution and lens settings you will deploy with, and put them in `dataset/images/val/`. Calibration reads the `val` split.

2.  **Label depth.** Use one of the two methods below. Both write one depth map per image to `dataset/depth/val/` in the [dataset format](#dataset-format).

    === "Measured points"

        Measure the distance to a few points in each image with a laser rangefinder or a tape measure, on flat surfaces away from object edges, and record the pixel location of each point in `points.csv`:

        ```text
        image,x,y,meters
        img_0001.jpg,352,453,3.15
        img_0001.jpg,28,300,2.672
        ```

        Then write the depth maps, leaving every unmeasured pixel at 0. Each point is drawn as a small dot so it survives the resize to `imgsz`:

        ```python
        import csv
        from collections import defaultdict
        from pathlib import Path

        import cv2
        import numpy as np

        points = defaultdict(list)
        with open("points.csv") as f:  # columns: image, x, y, meters
            for row in csv.DictReader(f):
                points[row["image"]].append((int(row["x"]), int(row["y"]), float(row["meters"])))

        for name, pts in points.items():
            h, w = cv2.imread(f"dataset/images/val/{name}").shape[:2]
            depth = np.zeros((h, w), np.uint16)  # 0 means no label
            r = max(h, w) // 768 + 1  # dot radius that survives the resize to imgsz=768
            for x, y, meters in pts:
                cv2.circle(depth, (x, y), r, round(meters * 100), -1)  # centimeters, matching depth_scale: 100
            out = Path("dataset/depth/val") / f"{Path(name).stem}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out), depth)
        ```

        A rangefinder measures the straight-line distance to a point, while depth maps store distance along the camera's viewing axis. The two match at the image center and differ by about 3.5% at 15° off-center, so measure points near the center or convert each reading with `meters / sqrt(1 + ((x - cx) / fx) ** 2 + ((y - cy) / fy) ** 2)` using your camera intrinsics.

    === "Metric depth model"

        Label every pixel with a larger monocular model that outputs **metric** depth from your camera's focal length. Relative-depth models such as Marigold do not work, and metric models that ignore the focal length, such as Depth Anything V2 Metric, were off by up to 22% in Ultralytics tests. This example uses [DA3METRIC-LARGE](https://huggingface.co/depth-anything/DA3METRIC-LARGE). Install it with Python 3.12 or older:

        ```bash
        git clone https://github.com/ByteDance-Seed/depth-anything-3
        pip install -e depth-anything-3 addict
        ```

        Then write the depth maps:

        ```python
        from pathlib import Path

        import cv2
        import numpy as np
        from depth_anything_3.api import DepthAnything3

        focal = 519.2  # focal length in pixels, (fx + fy) / 2 from your camera intrinsics
        model = DepthAnything3.from_pretrained("depth-anything/da3metric-large").to("cuda")

        for f in sorted(Path("dataset/images/val").iterdir()):
            h, w = cv2.imread(str(f)).shape[:2]
            depth = model.inference([str(f)]).depth[0]  # at the model's processing resolution
            depth = focal * (depth.shape[1] / w) * depth / 300  # meters, with focal scaled to that resolution
            out = Path("dataset/depth/val") / f"{f.stem}.npy"
            out.parent.mkdir(parents=True, exist_ok=True)
            np.save(out, cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR))
        ```

        If you only know the horizontal field of view, use `focal = w / (2 * tan(hfov / 2))`. The labels are only as accurate as the labeling model, so check a few against measured distances before calibrating.

3.  **Write the dataset YAML** as `calib.yaml`. `depth_scale: 100` reads the centimeter PNGs from measured points and is ignored for NPY maps:

    ```yaml
    path: dataset
    train: images/val
    val: images/val
    depth_scale: 100 # PNG value 100 = 1 meter
    names:
        0: depth
    ```

4.  **Calibrate and save**, then load `yolo26s-depth-calibrated.pt` for prediction or export:

    ```python
    from ultralytics import YOLO

    model = YOLO("yolo26s-depth.pt")
    model.calibrate(data="calib.yaml", imgsz=768)
    model.save("yolo26s-depth-calibrated.pt")
    ```

In tests with `yolo26s-depth.pt` and 150 images per camera, the released calibration was 4% to 46% off the scale fit on full ground truth for NYU, KITTI and a narrow-lens camera. Calibrating on 5 measured points per image came within 1% of that fit, and on DA3METRIC-LARGE labels within 7%. More images help more than more points per image: 150 images with 1 point each came within about 3%, while 20 images with 5 points each varied by up to 9%.

## Val

Validate the accuracy of a trained YOLO26n-depth model on a depth estimation dataset. Pass `data` explicitly so validation uses the intended dataset YAML. The released weights are trained at `imgsz=768` on images stretched to a square rather than letterboxed with padding, so validate and predict at that size for best accuracy. Prediction, validation and `model.calibrate()` all stretch the input the same way.

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a model
        model = YOLO("yolo26n-depth.pt")  # load an official model
        model = YOLO("path/to/best.pt")  # load a custom model

        # Validate the model
        metrics = model.val(data="nyu-depth.yaml")
        metrics.delta1  # fraction of pixels within threshold δ=1.25
        metrics.abs_rel  # mean absolute relative error
        metrics.rmse  # root mean squared error (meters)
        metrics.silog  # scale-invariant logarithmic error
        ```

    === "CLI"

        ```bash
        yolo depth val model=yolo26n-depth.pt data=nyu-depth.yaml   # val official model
        yolo depth val model=path/to/best.pt data=path/to/data.yaml # val custom model
        ```

## Predict

Use a trained YOLO26n-depth model to run predictions on images.

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a model
        model = YOLO("yolo26n-depth.pt")  # load an official model
        model = YOLO("path/to/best.pt")  # load a custom model

        # Predict with the model
        results = model("https://ultralytics.com/images/bus.jpg")  # predict on an image

        # Access the results
        for result in results:
            depth_map = result.depth.data.cpu().numpy()  # torch.Tensor -> NumPy float32, shape (H, W), meters
        ```

    === "CLI"

        ```bash
        yolo depth predict model=yolo26n-depth.pt source='https://ultralytics.com/images/bus.jpg' # predict with official model
        yolo depth predict model=path/to/best.pt source='https://ultralytics.com/images/bus.jpg'  # predict with custom model
        ```

See full `predict` mode details in the [Predict](../modes/predict.md) page.

### Results Output

YOLO depth estimation returns one `Results` object per image. Each result stores one dense float depth map for the full image.

| Attribute           | Type           | Shape   | Description                                              |
| ------------------- | -------------- | ------- | -------------------------------------------------------- |
| `result.depth`      | `DepthMap`     | `(H,W)` | Dense per-pixel depth map.                               |
| `result.depth.data` | `torch.Tensor` | `(H,W)` | Depth values in meters; call `.cpu().numpy()` for NumPy. |
| `result.boxes`      | -              | -       | No instance boxes.                                       |
| `result.masks`      | -              | -       | No instance masks.                                       |

For task-specific `Results` fields across every task, see the [Predict Results by Task](../modes/predict.md#results-by-task) section.

### Per-object depth with instance segmentation

Combine [instance segmentation](segment.md) with depth to estimate how far away each detected object is. Run both models on the same image with `retina_masks=True` so the masks share the depth map's original-image resolution, then take the median of the valid depth pixels inside each mask.

!!! example "Median depth per segmented object"

    === "Python"

        ```python
        from ultralytics import YOLO

        image = "https://ultralytics.com/images/bus.jpg"
        seg = YOLO("yolo26n-seg.pt")(image, retina_masks=True)[0]
        depth = YOLO("yolo26n-depth.pt")(image)[0].depth.data  # (H, W) meters

        if seg.masks is not None:
            for mask, cls in zip(seg.masks.data.bool(), seg.boxes.cls):
                values = depth[mask & (depth > 0)]  # valid depth pixels inside this mask
                if values.numel():
                    print(f"{seg.names[int(cls)]}: {values.median():.2f} m")
        ```

The median is robust to background pixels at mask edges, but it describes the object's visible surface rather than its center, and its accuracy follows the model's depth scale (see [Calibrating the depth scale](#calibrating-the-depth-scale)).

### Camera-frame 3D position and observed bounds per object

Because `result.depth.data` stores optical-axis **Z** depth in meters rather than Euclidean ray distance, backprojecting `(u, v)` pixels with pinhole camera intrinsics `(fx, fy, cx, cy)` aligned to the original-image coordinates yields 3D points in camera coordinates (`+X` right, `+Y` down, `+Z` forward along the optical axis): `X = (u - cx) * Z / fx` and `Y = (v - cy) * Z / fy`.

!!! example "Camera-frame position and observed 3D bounds"

    === "Python"

        ```python
        import torch

        from ultralytics import YOLO

        image = "https://ultralytics.com/images/bus.jpg"
        seg = YOLO("yolo26n-seg.pt")(image, retina_masks=True)[0]
        depth = YOLO("yolo26n-depth.pt")(image)[0].depth.data  # (H, W) optical-axis Z depth in meters

        h, w = depth.shape
        fx, fy, cx, cy = 1000.0, 1000.0, w / 2.0, h / 2.0  # replace with calibrated original-image intrinsics
        valid = torch.isfinite(depth) & (depth > 0)

        if seg.masks is not None:
            for mask, cls in zip(seg.masks.data.bool(), seg.boxes.cls):
                ys, xs = torch.where(mask & valid)
                if ys.numel() == 0:
                    continue
                z = depth[ys, xs]
                q_low, q_high = torch.quantile(z, torch.tensor([0.05, 0.95], device=z.device))
                keep = (z >= q_low) & (z <= q_high)
                z, xs, ys = z[keep], xs[keep].to(z.dtype), ys[keep].to(z.dtype)
                pts = torch.stack([(xs - cx) * z / fx, (ys - cy) * z / fy, z], dim=-1)  # (+X, +Y, +Z) meters
                pos = pts.median(dim=0).values
                lo, hi = pts.min(dim=0).values, pts.max(dim=0).values
                print(
                    f"{seg.names[int(cls)]}: pos=({pos[0]:+.2f}, {pos[1]:+.2f}, {pos[2]:.2f}) m, "
                    f"bounds X[{lo[0]:+.2f}, {hi[0]:+.2f}] Y[{lo[1]:+.2f}, {hi[1]:+.2f}] Z[{lo[2]:.2f}, {hi[2]:.2f}] m"
                )
        ```

The median `(X, Y, Z)` point summarizes the object's visible surface, and the `[min, max]` ranges after trimming the outer 5% depth tails are **camera-axis-aligned bounds of retained visible points** — they are not the object's physical center, orientation, or full hidden 3D dimensions.

### Colorizing the depth map

The raw depth map is a single-channel float array in meters — useful for computation, but hard to read directly. To turn it into a color image, use the `colorize_depth` helper in `ultralytics.utils.plotting`, which maps the `(H, W)` depth array to a `(H, W, 3)` BGR `uint8` image (invalid pixels `<= 0` are rendered black).

`result.plot()` already blends this colorization over the input image using the defaults (`cmap="jet"`, `mode="disparity"`); call `colorize_depth` directly when you want a standalone colored depth image or a different colormap or normalization.

!!! example "Colorize a predicted depth map"

    === "Python"

        ```python
        import cv2

        from ultralytics import YOLO
        from ultralytics.utils.plotting import colorize_depth

        model = YOLO("yolo26n-depth.pt")
        result = model("https://ultralytics.com/images/bus.jpg")[0]

        depth = result.depth.data.cpu().numpy()  # (H, W) float32, meters

        # Colorize with near = warm and save
        cv2.imwrite("depth_colored.png", colorize_depth(depth, cmap="spectral"))  # (H, W, 3) BGR uint8

        # Fix the range to 0-20 m so the same color means the same distance across frames
        cv2.imwrite("depth_metric.png", colorize_depth(depth, vmin=0.0, vmax=20.0, cmap="inferno", mode="metric"))

        # Blended overlay straight from the Results object (uses cmap="jet", mode="disparity")
        result.save("depth_overlay.png")
        ```

Every colormap runs cool/dark → warm/bright. The `mode` decides which end is near, and `vmin`/`vmax` lock the range across frames so a color always means the same distance.

| Argument | Value                 | Description                                                                                                           |
| -------- | --------------------- | --------------------------------------------------------------------------------------------------------------------- |
| `cmap`   | `jet` (default)       | High-contrast blue → green → red, the palette `result.plot()` uses.                                                   |
| `cmap`   | `inferno`             | Black → purple → orange → yellow. Perceptually uniform, colorblind-friendly, readable in grayscale.                   |
| `cmap`   | `spectral`            | Red → yellow → green → blue (matplotlib `Spectral_r`).                                                                |
| `mode`   | `disparity` (default) | Normalizes inverse depth (`1/d`) between the 2nd and 98th percentiles; warm marks near and far outliers are absorbed. |
| `mode`   | `metric`              | Normalizes depth in meters linearly between `vmin` and `vmax`; warm marks far, so colors track true distance.         |

## Export

Export a YOLO26n-depth model to a different format like ONNX, CoreML, etc.

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a model
        model = YOLO("yolo26n-depth.pt")  # load an official model
        model = YOLO("path/to/best.pt")  # load a custom model

        # Export the model
        model.export(format="onnx")
        ```

    === "CLI"

        ```bash
        yolo export model=yolo26n-depth.pt format=onnx # export official model
        yolo export model=path/to/best.pt format=onnx  # export custom model
        ```

Available YOLO26 depth estimation export formats are in the table below. You can export to any format using the `format` argument, e.g., `format='onnx'` or `format='engine'`. You can predict or validate directly on exported models, e.g., `yolo predict model=yolo26n-depth.onnx`. Usage examples are shown for your model after export completes.

{% include "macros/export-table.md" %}

See full `export` details in the [Export](../modes/export.md) page.

## FAQ

### How do I train a YOLO26 depth estimation model on a custom dataset?

Prepare paired RGB images and either 16-bit depth PNGs or floating-point NPY depth maps in meters, then create a dataset YAML pointing to your `images/` directory. The loader finds depth files automatically by replacing `images` with `depth` in the path, preferring `.png` and falling back to `.npy`.

Start from pretrained weights and use a low learning rate with AdamW so the fine-tune retains what the model already knows (see [Fine-tuning on your own data](#fine-tuning-on-your-own-data) for why):

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a pretrained YOLO26 depth model
        model = YOLO("yolo26s-depth.pt")

        # Fine-tune on a custom depth dataset
        results = model.train(
            data="path/to/your_dataset.yaml",
            epochs=20,
            imgsz=640,
            optimizer="AdamW",
            lr0=1e-4,
            warmup_bias_lr=1e-4,
        )
        ```

    === "CLI"

        ```bash
        yolo depth train data=path/to/your_dataset.yaml model=yolo26s-depth.pt \
          epochs=20 imgsz=640 optimizer=AdamW lr0=1e-4 warmup_bias_lr=1e-4
        ```

Check the [Configuration](../usage/cfg.md) page for more available arguments.

### What metrics does YOLO26 depth estimation report?

Depth estimation validation reports the metric set used by Depth Anything and related monocular-depth work:

- **δ<sub>1</sub> / δ<sub>2</sub> / δ<sub>3</sub>** — fraction of pixels where the ratio of predicted to ground-truth depth (or its inverse) is below 1.25, 1.25², and 1.25³ respectively. Higher is better.
- **abs_rel** — mean absolute relative error. Lower is better.
- **rmse** — root mean squared error in meters. Lower is better.
- **silog** — scale-invariant logarithmic error. Lower is better.

Each prediction is median-aligned to its ground truth per image, each metric is finalized on that image, and those per-image results are averaged over the validation set, so every image weighs the same regardless of how many valid depth pixels it holds. Images with fewer than 10 valid ground-truth pixels are skipped and do not enter that average, since aligning the median of a handful of pixels is meaningless; non-finite predictions are instead scored at the depth bounds. This matches the per-sample averaging and the 10-pixel floor used by Depth Anything V2.

### What is the depth map output format?

The depth map is stored as a `torch.Tensor` of shape `(H, W)` where each value is the predicted depth in meters (use `result.depth.data.cpu().numpy()` for a NumPy `float32` array). Access it through `result.depth.data` after running prediction. The map is aligned to the input image resolution.

### What datasets are supported for depth estimation?

Ultralytics YOLO26 provides built-in dataset YAML configurations for [several depth estimation datasets](../datasets/depth/index.md) including [NYU Depth V2](../datasets/depth/nyu-depth-v2.md), [KITTI](../datasets/depth/kitti.md), [Hypersim](../datasets/depth/hypersim.md), [SUN RGB-D](../datasets/depth/sunrgbd.md), and [ARKitScenes](../datasets/depth/arkitscenes.md).

### How do I validate a pretrained YOLO26 depth estimation model?

Validate a pretrained YOLO26 depth model by supplying the dataset YAML used for evaluation:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a pretrained model
        model = YOLO("yolo26n-depth.pt")

        # Validate the model
        metrics = model.val(data="nyu-depth.yaml")
        print("delta1:", metrics.delta1)
        print("abs_rel:", metrics.abs_rel)
        print("rmse:", metrics.rmse)
        ```

    === "CLI"

        ```bash
        yolo depth val model=yolo26n-depth.pt data=nyu-depth.yaml
        ```

### How can I export a YOLO26 depth estimation model to ONNX format?

Export a YOLO26 depth model to ONNX with Python or CLI:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a pretrained model
        model = YOLO("yolo26n-depth.pt")

        # Export the model to ONNX format
        model.export(format="onnx")
        ```

    === "CLI"

        ```bash
        yolo export model=yolo26n-depth.pt format=onnx
        ```

For more details on exporting to various formats, refer to the [Export](../modes/export.md) page.

### Can I use YOLO26 depth estimation in a commercial product?

Yes, with the right license. YOLO26 depth models are available under AGPL-3.0 and the Ultralytics Enterprise License, and depth models you train on your own data are AGPL-3.0 by default. If you use depth estimation in a product, device or internal system and keep the project closed-source, you need an Ultralytics Enterprise License. This applies unless you hold rights to use Ultralytics YOLO under a separate agreement with Ultralytics or one of its authorized licensees. The AGPL-3.0 route means open-sourcing your entire project under AGPL-3.0. The [license checker for depth estimation](https://www.ultralytics.com/license#license-qualification-survey) recommends a license for your use case in a few questions.
