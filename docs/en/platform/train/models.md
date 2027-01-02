---
plans: [free, pro, enterprise]
title: Trained Model Management
comments: true
description: Manage trained YOLO models on Ultralytics Platform. Upload weights, review metrics and validation plots, export to 26 formats, clone, move, and deploy.
keywords: Ultralytics Platform, models, model management, export, ONNX, TensorRT, CoreML, Core AI, YOLO
---

# Models

[Ultralytics Platform](https://platform.ultralytics.com) provides model management for training, analyzing, and deploying YOLO models. Upload pretrained models or train new ones directly on the platform.

![Ultralytics Platform Model Page Overview Tab](https://cdn.ul.run/i/platform-model-page-overview-tab.avif)

## Upload Model

Upload existing model weights to the platform:

1. Navigate to your project
2. **Drag and drop** `.pt` files onto the project page or models sidebar, or click the **Upload models** icon
3. Model metadata is parsed automatically from the file

Multiple files can be uploaded simultaneously (up to 3 concurrent).

To import existing W&B checkpoints without downloading them manually, use the [Weights & Biases integration](../integrations/weights-biases.md). Imported models use the same upload flow and model pages.

![Ultralytics Platform Model Drag Drop Upload](https://cdn.ul.run/i/platform-model-drag-drop-upload.avif)

Supported model formats:

| Format  | Extension | Description               |
| ------- | --------- | ------------------------- |
| PyTorch | `.pt`     | Native Ultralytics format |

After upload, the platform parses model metadata:

- Task type ([detect](../../tasks/detect.md), [segment](../../tasks/segment.md), [semantic](../../tasks/semantic.md), [depth](../../tasks/depth.md), [classify](../../tasks/classify.md), [pose](../../tasks/pose.md), [OBB](../../tasks/obb.md))
- Architecture (YOLO26n, YOLO26s, etc.)
- Class names and count
- Input size and parameters
- Training results and metrics (if present in checkpoint)

## Train Model

Train a new model directly on the platform:

1. Navigate to your project
2. Click **New Model**
3. Select base model and dataset
4. Configure training parameters
5. Choose cloud or local training
6. Start training

See [Cloud Training](cloud-training.md) for detailed instructions.

## Model Lifecycle

```mermaid
flowchart TD
    A([Upload .pt]) --> C[Overview]
    B([Train]) --> C
    C --> D[Predict]
    C --> E[Export]
    C --> F[Deploy]
    E --> G[26 formats]
```

## Model Page Tabs

Each model page has the following tabs:

| Tab          | Content                                       |
| ------------ | --------------------------------------------- |
| **Overview** | Model metadata, key metrics, dataset link     |
| **Train**    | Training charts, console output, system stats |
| **Predict**  | Interactive browser inference                 |
| **Export**   | Format conversion with GPU selection          |
| **Deploy**   | Endpoint creation and management              |
| **Comments** | Discussion thread on public models            |

### Model Header

Above the tabs, the header shows the model color (editable), the name (click to rename), the task badge, the checkpoint's `ultralytics` version, a [license](projects.md#create-project) selector, and the description, which editors click to write in [Markdown](../data/datasets.md#edit-dataset). Its actions are **Clone Model** (on completed models with weights that you don't already own), **Download**, **Star**, **Share** (public models), and a **More actions** menu holding **Information**, **Refresh**, and **Delete Model**.

Directly below, one card per task metric shows the final value over a sparkline of its training progression — click any card to jump to the charts — alongside a card linking the dataset the model was trained on.

| Task         | Summary metrics                                                |
| ------------ | -------------------------------------------------------------- |
| **Detect**   | mAP<sub>50</sub>, mAP<sub>50-95</sub>, precision, recall       |
| **Segment**  | The same four metrics, mask (M) variants                       |
| **Semantic** | mIoU, pixel accuracy                                           |
| **Depth**    | δ<sub>1</sub>, AbsRel ↓, RMSE ↓, SILog ↓ (↓ = lower is better) |
| **Classify** | Top-1 accuracy, Top-5 accuracy                                 |
| **Pose**     | The four Detect metrics, keypoint (P) variants                 |
| **OBB**      | mAP<sub>50</sub>, mAP<sub>50-95</sub>, precision, recall       |

### Overview Tab

The **Run Information** card records how the run executed: status, start time, runtime, compute cost with the GPU and hourly rate, the `ultralytics` version, host details (hostname, environment, OS, Python, CPU, GPU), the parent model, the pinned dataset version, Git repository, branch and commit when the run reported them, and a reproducible `yolo train` command you can copy.

While a run is active the card shows live progress — epoch counter, progress bar, elapsed time, ETA, accruing cost — and a **Cancel** button. If a run fails, an error banner replaces it with the captured error and a **View full console logs** action, plus **Diagnose with AI** and **Retry Training** (Editor role or higher, or an add-on that allows training).

Below it, **Training Configuration** lists every hyperparameter used and **Performance Metrics** lists the final evaluation results. Both tables are searchable and have an **Export data** menu (Copy JSON, Download CSV, Download JSON).

![Ultralytics Platform Model Overview Metrics And Args](https://cdn.ul.run/i/platform-model-overview-metrics-and-args.avif)

### Train Tab

The Train tab has **Metrics**, **Console**, and **System** subtabs, plus **Validation** when validation results are available. For signed-in viewers, a button at the right of the subtab row asks [Ask AI](autotrain.md) about the open subtab: **Explain with AI** on **Metrics** explains the per-epoch results in plain words, whether more training would help, and the best next step; **Improve with AI** on **Validation**, once [per-image diagnostics](#per-image-diagnostics) have loaded, names the objects and kinds of images the model gets wrong and the simplest fixes with **Find similar**, [Batch Annotation](../data/annotation.md#batch-annotation), or a new model. **Console** and **System** have no button.

#### Metrics Subtab

Interactive metric charts over epochs. The chart groups follow the metrics the run reported:

| Chart Group       | Charts                                                                           |
| ----------------- | -------------------------------------------------------------------------------- |
| **Metrics**       | The task metrics listed under [Model Header](#model-header)                      |
| **Loss**          | One chart per loss component (box, cls, …), training solid and validation dashed |
| **Learning Rate** | lr/pg0, lr/pg1, lr/pg2                                                           |

Each group collapses, its menu hides or shows individual charts (and, for losses, the train or validation series), and charts can be dragged and resized into a layout that persists across sessions.

Above the charts, a **Visuals** group shows the run's first three training batches as images with their labels and [augmentations](../../guides/yolo-data-augmentation.md#preview-augmentations-on-your-own-images) applied, when the run uploaded them. They are AVIF copies of the `train_batch0.jpg` to `train_batch2.jpg` files a local run saves. Click one to open it full size and check that boxes line up with objects and that augmented images still look like your deployment scene.

![Ultralytics Platform Model Train Metrics Subtab](https://cdn.ul.run/i/platform-training-progress-with-charts.avif)

#### Console Subtab

Live console output from the training process:

- Real-time log streaming during training, retaining the last 2000 lines
- Epoch progress bars and validation results
- Fatal-error detection that ends the run and surfaces the message in a banner
- ANSI color support, an optional timestamp column, and one-click copy as plain text

![Ultralytics Platform Model Train Console Subtab](https://cdn.ul.run/i/platform-model-train-console-subtab.avif)

#### System Subtab

A host card summarizing the training instance (hostname, CPU, GPU, RAM and disk totals, and when it was last seen), followed by per-epoch charts:

| Chart                        | Description                            |
| ---------------------------- | -------------------------------------- |
| **CPU & RAM Usage**          | CPU and system memory utilization      |
| **GPU Utilization & Memory** | GPU compute and GPU memory utilization |
| **GPU Temperature**          | Average temperature across GPUs        |
| **Network I/O**              | Download and upload throughput         |
| **Disk I/O**                 | Read and write throughput              |

GPU, network, and disk charts appear only when the run reported those counters.

![Ultralytics Platform Model Train System Subtab](https://cdn.ul.run/i/platform-model-train-system-subtab.avif)

### Predict Tab

Run interactive inference directly in the browser:

- Upload an image, use example images, or use webcam
- Results display with bounding boxes, masks, semantic class maps, or keypoints
- Auto-inference when an image is provided
- Supports all task types ([detect](../../tasks/detect.md), [segment](../../tasks/segment.md), [semantic](../../tasks/semantic.md), [depth](../../tasks/depth.md), [classify](../../tasks/classify.md), [pose](../../tasks/pose.md), [OBB](../../tasks/obb.md))
- [OCR models](../deploy/inference.md#ocr-models) list the text they read

!!! tip "Quick Testing"

    The Predict tab runs inference on Ultralytics Cloud, so you don't need a local GPU. Results are displayed with interactive overlays matching the model's task type.

### Export Tab

Export your model to 26 deployment formats. See [Export Model](#export-model) below and the core [Export mode guide](../../modes/export.md) for full details. OCR models export to OpenVINO and TensorRT only; the other formats are grayed out with the reason.

### Deploy Tab

Create and manage dedicated inference endpoints. See [Deployments](../deploy/index.md) for details.

## Validation Plots

The **Validation** subtab of the **Train** tab shows a detailed analysis when validation results are available. The results are for the dataset's validation split. If it has none, training holds out about 10% of the training images instead, or uses the test split for classification. To score a model on the test split, download its weights and run [`yolo val`](../../modes/val.md) with `split=test` and the dataset's [`ul://` URI](../data/datasets.md#dataset-uri) as `data`.

### Confusion Matrix

The [confusion matrix](https://www.ultralytics.com/glossary/confusion-matrix) compares predicted classes (rows) with true classes (columns). Hover over a cell to see what it means, such as `horse mistaken for dog`, and its count. **Normalize** switches between raw counts and each cell's share of its true class.

For models with more than 30 classes, the default view shows up to 30 classes with the most errors and leaves out classes with no predictions and no labels. **Show all classes** shows up to 100. When a model has more, these are the ones with the most errors, or the first 100 if it was trained with Ultralytics 8.4.209 to 8.4.253. Platform draws the chart from validation counts, so the controls also work on older runs that saved local PNG charts.

Open **Fullscreen** to fit more class names and values. The **More options** menu shows the data as a table and downloads the chart as a PNG image, or its values as CSV or JSON.

![Ultralytics Platform Model Confusion Matrix](https://cdn.ul.run/i/platform-model-confusion-matrix.avif)

### PR/F1 Curves

When the training run provides them, the **Validation** view also displays performance curves at different confidence thresholds. Available validation plots depend on the artifacts produced by the run. Hover over a curve and open its **More options** menu to download it as a PNG image, or its values as CSV or JSON.

![Ultralytics Platform Model Pr F1 Curves](https://cdn.ul.run/i/platform-model-pr-f1-curves.avif)

| Curve                    | Description                              |
| ------------------------ | ---------------------------------------- |
| **Precision-Recall**     | Trade-off between precision and recall   |
| **F1-Confidence**        | F1 score at different confidence levels  |
| **Precision-Confidence** | Precision at different confidence levels |
| **Recall-Confidence**    | Recall at different confidence levels    |

### Per-Image Diagnostics

Detection models trained with a [saved dataset version](cloud-training.md#save-dataset-version-optional) also get per-image validation analysis under **Validation insights** in the **Validation** view, which points at the data behind a disappointing score:

- **Worst- and best-performing images**, ranked by per-image [F1 score](https://www.ultralytics.com/glossary/f1-score) and drawn with their ground-truth boxes
- **Characteristic explorer**, correlating F1 against image width, height, pixel count, aspect ratio, and instance count, with the strongest relationship selected by default
- **Classes associated with failures**, ranking which classes appear most often in the weakest images
- **Find similar**, on the worst-performing gallery, on a single image in its fullscreen view, and on a class row, which searches public datasets and your own and team datasets for images like the captured failures and adds the ones you select to the training dataset as unlabeled `train` images (see [Find Similar Images](../data/datasets.md#find-similar-images)); shown when you can edit the project and the training dataset is a non-connected dataset of the same workspace

!!! note "Requirements"

    Per-image diagnostics need a signed-in viewer, a completed [detection](../../tasks/detect.md) run, and a linked
    dataset version — the immutable snapshot is what makes each image's ground truth recoverable. Runs that did not
    record per-image metrics show a short notice instead.

## Export Model

```mermaid
flowchart TD
    A([Select a format]) --> B[Configure arguments]
    B --> C[Click Start Export]
    C --> D{GPU required?}
    D -->|yes| E[Cloud GPU export]
    D -->|no| F[CPU export]
    E --> G([Download])
    F --> G
```

[Export your model](https://www.ultralytics.com/blog/how-to-export-ultralytics-yolo-models-using-ultralytics-platform) to 26 deployment formats:

1. Navigate to the **Export** tab. Existing exports are listed under **Exports**, with one card per format
2. Under **New export**, select a format. The list is grouped by hardware, and **Search by device** finds formats for a device such as `iPhone` or `Jetson`. Formats your model can't use are grayed out with the reason
3. Configure export arguments: image size and precision for every format, plus batch, dynamic, and NMS (**Post-processing**) where the format supports them, and format-specific options such as **Simplify** and **Opset** for ONNX (opset 9–23; leave it on auto unless your runtime needs a specific version) and **Workspace (GB)** and **Optimize** for TensorRT
4. For GPU-required formats (TensorRT), select a GPU type
5. Click **Start Export**
6. Download the file from its card when complete. If an export fails, click **Try again** on its card to reopen the settings and start it again

**TF Edge TPU**, **NXP**, **Qualcomm**, and **ST Edge AI** downloads keep the file suffix Ultralytics uses to choose a
runtime (`yolo26n_edgetpu.tflite`, `_nxp.tflite`, `_qnn.onnx`, `_stedgeai.onnx`), so `YOLO()` loads them as downloaded.
If an Edge TPU download ends in a plain `.tflite`, export again or add `_edgetpu` to the file name before loading it.

While the model's source dataset exists, each export carries the dataset's current [class colors](../data/annotation.md#class-colors), so a color you change after training also reaches later exports.

Connect [Slack alerts](../integrations/slack.md) to receive a message when an export is ready or fails.

![Ultralytics Platform Model Export Tab Format List](https://cdn.ul.run/i/platform-model-export-tab-format-list.avif)

### Supported Formats

The Platform supports export to [26 deployment formats](../../modes/export.md#export-formats): TorchScript, ONNX, OpenVINO, TensorRT, CoreML, Apple Core AI, TF SavedModel, TF GraphDef, TF Edge TPU, LiteRT, [NXP i.MX95](../../integrations/nxp.md), PaddlePaddle, MNN, NCNN, IMX500, RKNN, [D-Robotics RDK](../../integrations/rdk.md), ExecuTorch, Axelera, DEEPX, Qualcomm (QNN), Hailo, Huawei Ascend, AMD Xilinx, [ST Edge AI](../../integrations/stedgeai.md), and [AXERA](../../integrations/axera.md).

### Format Selection Guide

| Target             | Recommended Format  | Notes                                                                                                                                                                             |
| ------------------ | ------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **NVIDIA GPUs**    | TensorRT            | Select the same GPU family as the deployment device                                                                                                                               |
| **NVIDIA Jetson**  | TensorRT            | Select the intended target and check its validation status                                                                                                                        |
| **Intel Hardware** | OpenVINO            | CPUs, GPUs, and NPUs                                                                                                                                                              |
| **Apple Devices**  | CoreML or Core AI   | iOS, macOS, Apple Silicon. Core AI exports at FP32, FP16 (default), INT8, or W8A16                                                                                                |
| **Android**        | LiteRT or NCNN      | LiteRT exports at FP32, INT8 (default), W8A16, or W8A32; INT8 runs on Snapdragon and [MediaTek Dimensity 9500](../../integrations/mediatek.md) NPUs, GPUs, and CPUs. NCNN for ARM |
| **NXP i.MX95**     | NXP                 | Neutron SDK 3.3.0; requires a compatible board runtime                                                                                                                            |
| **Web Browsers**   | LiteRT.js or ONNX   | LiteRT.js or ONNX via ONNX Runtime Web                                                                                                                                            |
| **Edge Devices**   | TF Edge TPU or RKNN | Coral and Rockchip (see [supported chips](#rknn-chip-support))                                                                                                                    |
| **D-Robotics RDK** | D-Robotics          | RDK X5 BPU, compiled with `hb_mapper`; detect, segment, pose and OBB add a CPU `tail.onnx`                                                                                        |
| **AMD Versal**     | AMD Xilinx          | Versal AI Edge Series Gen 2 NPUs, compiled with AMD Vitis AI                                                                                                                      |
| **STM32**          | ST Edge AI          | STM32 MCUs and STM32N6 NPU, compiled with ST Edge AI Core                                                                                                                         |
| **AXERA NPUs**     | AXERA               | AX650 and AX8860 support INT8. AX8860 also supports BF16.                                                                                                                         |
| **General**        | ONNX                | Works with most runtimes                                                                                                                                                          |

### NVIDIA Jetson TensorRT Targets

Ultralytics Platform offers the following Jetson target selections for TensorRT `.engine` exports. The July 2026 validation measurements below used JetPack 7.2 / L4T r39.2, Python 3.12.3, NVIDIA PyTorch 2.12.0a0 (26.04 build), CUDA 13.2, and TensorRT 10.16.1.11. They describe that tested environment; verify the current worker and deployment-device runtimes before reusing an exported engine.

| Target selection           | API `gpuType`          | Memory | GPU architecture   | Python | CUDA | TensorRT   | Measured YOLO26n FP16 export | Physical build/load validation                |
| -------------------------- | ---------------------- | -----: | ------------------ | ------ | ---- | ---------- | ---------------------------: | --------------------------------------------- |
| Jetson Thor T5000          | `jetson-thor-t5000`    | 128 GB | Blackwell, CC 11.0 | 3.12.3 | 13.2 | 10.16.1.11 |                      ~1m 46s | Thor in NVIDIA T4000 profile; T5000 candidate |
| Jetson Thor T4000          | `jetson-thor-t4000`    |  64 GB | Blackwell, CC 11.0 | 3.12.3 | 13.2 | 10.16.1.11 |                      ~1m 46s | Thor in NVIDIA T4000 profile                  |
| Jetson AGX Orin 64GB       | `jetson-agx-orin-64gb` |  64 GB | Ampere, CC 8.7     | 3.12.3 | 13.2 | 10.16.1.11 |                       7m 15s | Built, loaded, and inferred on AGX Orin 64GB  |
| Jetson AGX Orin 32GB       | `jetson-agx-orin-32gb` |  32 GB | Ampere, CC 8.7     | 3.12.3 | 13.2 | 10.16.1.11 |                       5m 34s | AGX Orin 64GB build/load; 32GB SKU pending    |
| Jetson Orin NX 16GB        | `jetson-orin-nx-16gb`  |  16 GB | Ampere, CC 8.7     | 3.12.3 | 13.2 | 10.16.1.11 |                       5m 09s | AGX Orin 64GB build/load; NX SKU pending      |
| Jetson Orin NX 8GB         | `jetson-orin-nx-8gb`   |   8 GB | Ampere, CC 8.7     | 3.12.3 | 13.2 | 10.16.1.11 |                       5m 01s | AGX Orin 64GB build/load; NX SKU pending      |
| Jetson Orin Nano 8GB Super | `jetson-orin-nano-8gb` |   8 GB | Ampere, CC 8.7     | 3.12.3 | 13.2 | 10.16.1.11 |                       4m 59s | AGX Orin 64GB build/load; Nano SKU pending    |
| Jetson Orin Nano 4GB       | `jetson-orin-nano-4gb` |   4 GB | Ampere, CC 8.7     | 3.12.3 | 13.2 | 10.16.1.11 |                       5m 01s | AGX Orin 64GB build/load; Nano SKU pending    |

The timings are single observed end-to-end production routing tests from July 2026, rounded to the nearest second; they are reference measurements, not an SLA or per-SKU performance benchmark. Both Thor selections are built on a T5000 Developer Kit in NVIDIA's T4000 compatibility profile. The six Orin routes are built on an AGX Orin 64GB, where every resulting engine was loaded and run.

!!! warning "Match the TensorRT engine build environment"

    Downloaded engines are tied to their build platform, GPU family, TensorRT version, and a compatible CUDA runtime. The table above records the measured deployment environment, which can differ from newer `latest-nvidia-arm64` Docker images. Check the actual target runtime before reusing an engine. Validate each engine and its memory fit on the deployment device, and perform INT8 calibration there for best results. If the environments do not match, export the engine locally instead. See the [NVIDIA Jetson guide](../../guides/nvidia-jetson.md) and [TensorRT integration guide](../../integrations/tensorrt.md) for local deployment details.

### RKNN Chip Support

When exporting to RKNN format, select your target Rockchip device:

| Chip    | Description          |
| ------- | -------------------- |
| RK3588  | High-end edge SoC    |
| RK3576  | Mid-range edge SoC   |
| RK3566  | Mid-range edge SoC   |
| RK3568  | Mid-range edge SoC   |
| RK3562  | Entry-level edge SoC |
| RV1103  | Vision processor     |
| RV1106  | Vision processor     |
| RV1103B | Vision processor     |
| RV1106B | Vision processor     |
| RK2118  | AI processor         |
| RV1126B | Vision processor     |

### Export Job Lifecycle

Export jobs progress through the following statuses:

| Status        | Description                          |
| ------------- | ------------------------------------ |
| **Queued**    | Export job is waiting to start       |
| **Starting**  | Export job is initializing           |
| **Running**   | Export is in progress                |
| **Completed** | Export finished — download available |
| **Failed**    | Export failed (see error message)    |
| **Cancelled** | Export was cancelled by the user     |

!!! tip "Export Time"

    Export time varies by format and build host. TensorRT exports may take several minutes because TensorRT profiles and tunes the engine on the physical GPU shown in the [Jetson validation table](#nvidia-jetson-tensorrt-targets) or the selected cloud GPU.

### Bulk Export Actions

- **Export All**: Click `Export All` to start export jobs for all CPU-based formats with default settings. Formats that need a GPU selection, are unavailable for this model, or already have an export are skipped and listed for you.
- **Delete Listed Exports**: Click the trash icon and confirm **Delete** to permanently remove the exports listed in the tab.

### Open on iPhone or Android

Run CoreML, Core AI, and LiteRT exports on your phone in the free Ultralytics YOLO app ([App Store](https://apps.apple.com/app/ultralytics-yolo/id1452689527), [Google Play](https://play.google.com/store/apps/details?id=com.ultralytics.yolo)):

1. Open the export dialog for **CoreML**, **Core AI**, or **LiteRT**. The app box shows a green check when the settings work in the app, or a yellow warning that names the setting to change. Click **Use iPhone app defaults** or **Use Android app defaults** to apply settings that run in the app: INT8 CoreML (NMS-free for YOLO26) and INT8 LiteRT, as the official app models, or FP16 Core AI, at batch 1 and 640 px (224 px for classification). The official Core AI app models are INT8, which takes longer to export than FP16.
2. Click **Start Export** and wait for the export to complete.
3. Click the QR button on the completed export.
4. In the Ultralytics YOLO app, tap the QR button in the bottom bar and point the camera at the code.
5. Confirm the model name, task, and download size. The app installs the model in the **Custom** section of its model picker, and it works offline.

![Ultralytics Platform CoreML Export Dialog iPhone App Box](https://cdn.ul.run/i/platform-coreml-export-dialog-iphone-app-box.avif)

![Ultralytics Platform Open on iPhone QR Code Dialog](https://cdn.ul.run/i/platform-open-on-iphone-qr-code-dialog.avif)

QR codes expire after 24 hours; click **Refresh code** to create a new one. Anyone with the code can download the export until it expires. Without the app, scanning the code with the phone's camera opens a page with App Store and Google Play links.

The app is also available for Macs with Apple silicon and macOS 13 or later from the same App Store page; the steps above are for phones.

### Format Restrictions

Some export formats have architecture or task restrictions:

| Format         | Restriction                                                                                                                                                                                               |
| -------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **IMX500**     | Available only for `YOLOv8n` and `YOLO11n` detect, segment, classify, and pose models; INT8 only                                                                                                          |
| **D-Robotics** | INT8 `.bin` for the RDK X5 BPU, zipped with `metadata.yaml`, plus a [`tail.onnx` to run on the CPU](../../integrations/rdk.md#output-format) for detect, segment, pose, and OBB; no batch or embedded NMS |
| **Axelera**    | INT8 only; select [Metis or Europa](../../integrations/axelera.md#choose-your-chip)                                                                                                                       |
| **DEEPX**      | INT8 only; runs on [DX-RT 3.5.0 or newer](../../integrations/deepx.md#runtime-installation)                                                                                                               |
| **Qualcomm**   | Fixed W8A16 quantization; select a [supported HTP target](../../integrations/qnn.md#supported-htp-targets). Dragonwing IQ-8275 is supported with `name=iq-8275`; IQ-615 is unsupported                    |
| **Hailo**      | INT8 HEF output; select Hailo-8, Hailo-8L, Hailo-10H, Hailo-15H, or Hailo-15L. YOLOv8, YOLO11, and YOLO26 only; for YOLO26, detect, semantic, depth, and classify                                         |
| **Huawei**     | FP16 .om output; Ascend310P1, Ascend310P3, Ascend310B1, and Ascend310B4 targets                                                                                                                           |
| **Xilinx**     | INT8 Vitis AI output; select a [Versal AI Edge Series Gen 2 device](../../integrations/xilinx.md) and compile it to `.rai` with AMD Vitis AI                                                              |
| **ST Edge AI** | FP32 (default) or whole-graph INT8 `.onnx` output to [compile with ST Edge AI Core](../../integrations/stedgeai.md#deploy-to-stm32); no batch, dynamic, or NMS options                                    |
| **AXERA**      | [Compiled `.axmodel`](../../integrations/axera.md#output-format) zipped with metadata and, for INT8 detect, segment, pose and OBB models, `tail.onnx`. Fixed input size and batch 1.                      |

!!! note "Additional Export Rules"

    - Semantic segmentation, depth, and classification exports do not include NMS. CoreML embeds NMS only for detect, segment, and pose, and MNN only for detect and pose.
    - TF SavedModel, TF GraphDef, and PaddlePaddle export at FP32 only. For an INT8 `.tflite` model, export LiteRT.
    - ExecuTorch exports at FP32 (default) or FP16. FP16 runs YOLO26 about 2x faster than FP32 on a [Raspberry Pi 5](../../guides/raspberry-pi.md#raspberry-pi-5-yolo26-benchmarks). For INT8, export with Python or the CLI.
    - CoreML exports with batch sizes greater than `1` use `dynamic=true`.
    - Only one export per format can run at a time for a given model.
    - INT8 and W8A16 exports that use calibration data (every format except CoreML, MNN, and Core AI W8A16, which quantize weights only) calibrate on Ultralytics' default dataset for the model's task (for example `coco8.yaml` or `coco128.yaml` for detection), not on your dataset. To calibrate on your own images, export with Python or the CLI and pass `data`.

## Move Models Between Projects

Move models you can edit into another project of the same workspace without copying them:

1. Open the source project and select one or more models in the model list
2. Right-click and choose **Cut** (`Cmd/Ctrl+X`)
3. Open the destination project, right-click the model list, and choose **Paste** (`Cmd/Ctrl+V`), or drag the selected models onto the destination project in the sidebar

![Ultralytics Platform Project Models Cut Context Menu](https://cdn.ul.run/i/platform-project-models-cut-context-menu.avif)

Moved models keep their weights, metrics, exports, and deployments and take the destination project's URL. A model whose URL name is already used in the destination is renamed on arrival, models that are still training cannot be moved, and `Esc` cancels a pending cut. To copy a model you do not own into one of your projects, use **Clone Model**.

## Clone Model

Clone a model to a different project:

1. Open the model page
2. Click **Clone Model**
3. Select the destination project, or choose **New Project** to create one inline
4. Optionally give the clone a different name
5. Click **Clone Model**

The model and its weights are copied to the target project. **Clone Model** appears on completed models with weights that you do not already own.

## Download Model

Download your model weights:

1. Open the model page
2. Click the **download icon** in the model header (available from any tab)
3. The model's primary `.pt` checkpoint downloads automatically, named after the model (`{model}.pt`)

Exported formats can be downloaded from the **Export** tab after export completes.

## Dataset Linking

Models can be linked to their source dataset:

- View which dataset was used for training
- Click the dataset card on the Overview tab to navigate to it
- Track [data lineage](https://www.ultralytics.com/glossary/data-provenance)

When training with Platform datasets using the [`ul://` URI format](../data/datasets.md#dataset-uri), linking is automatic.

!!! example "Dataset URI Format"

    ```bash
    # Train with a Platform dataset — linking is automatic
    yolo train model=yolo26n.pt data=ul://username/datasets/my-dataset epochs=100
    ```

    The `ul://` scheme resolves to your Platform dataset. The trained model's Overview tab will show a link back to this dataset (see [Using Platform Datasets](../api/index.md#using-platform-datasets)).

## Custom Metadata

Open **More actions** and select **Information** to review two sections:

- **Ultralytics Metadata**: Read-only Platform details such as the model ID, project, source dataset, task, status, and timestamps
- **Custom Metadata**: Your own JSON object for evaluation context, release tracking, governance, or other model-specific data

Custom metadata is separate from training-owned model information, environment details, and training arguments. Workspace viewers can inspect it, while members with edit access can replace the object. The serialized metadata object is limited to 500,000 characters, and each top-level key is limited to 128 characters. Save an empty object (`{}`) to clear custom metadata.

## Visibility Settings

Control who can see your model:

| Setting     | Description                                                                              |
| ----------- | ---------------------------------------------------------------------------------------- |
| **Private** | Only you and workspace members can access                                                |
| **Public**  | Anyone can view, including from [Explore](../explore.md#find-models-by-what-they-detect) |

Visibility is set at the project level, so it controls every model in the project. To change it, click the visibility badge (`private` or `public`) beside the project name in the breadcrumb at the top of the page. Switching to private takes effect immediately. Switching to public shows a confirmation dialog before applying.

## Delete Model

Remove a model you no longer need:

1. Open the **More actions** menu in the model header and select **Delete Model**
2. Confirm deletion

!!! note "Trash and Restore"

    Deleted models go to Trash for 30 days. Restore from [Settings > Trash](../account/trash.md).

## See Also

- [**Inference**](../deploy/inference.md): Test models in the browser with the Predict tab
- [**Endpoints**](../deploy/endpoints.md): Deploy models to production with dedicated endpoints
- [**Cloud Training**](cloud-training.md): Configure and run training jobs on cloud GPUs
- [**Export Formats**](../../modes/export.md): Full guide to every export format

## FAQ

### What model architectures are supported?

Ultralytics Platform supports the following YOLO architectures, each with an official project:

- [**YOLO26**](../../models/yolo26.md): n, s, m, l, x variants (latest, recommended) — [platform.ultralytics.com/ultralytics/yolo26](https://platform.ultralytics.com/ultralytics/yolo26)
- [**YOLO11**](../../models/yolo11.md): n, s, m, l, x variants — [platform.ultralytics.com/ultralytics/yolo11](https://platform.ultralytics.com/ultralytics/yolo11)
- [**YOLOv8**](../../models/yolov8.md): n, s, m, l, x variants — [platform.ultralytics.com/ultralytics/yolov8](https://platform.ultralytics.com/ultralytics/yolov8)
- [**YOLOv5**](../../models/yolov5.md): n, s, m, l, x variants — [platform.ultralytics.com/ultralytics/yolov5](https://platform.ultralytics.com/ultralytics/yolov5)

YOLO26 supports 7 task types: [detect](../../tasks/detect.md), [segment](../../tasks/segment.md), [semantic](../../tasks/semantic.md), [depth](../../tasks/depth.md), [classify](../../tasks/classify.md), [pose](../../tasks/pose.md), and [OBB](../../tasks/obb.md). YOLO11 and YOLOv8 support the same set except semantic segmentation and depth, while YOLOv5 supports detect only.

The YOLO26 project also has [YOLO26-OCR](../../guides/ocr.md) models, which read text. See [OCR models in the Predict tab](../deploy/inference.md#ocr-models).

### Can I download my trained model?

Yes, download your model weights from the model page:

1. Click the download icon in the model header
2. The model's primary `.pt` checkpoint downloads automatically
3. Exported formats can be downloaded from the Export tab

### How do I compare models across projects?

Model comparison works within a project. To compare across projects:

1. [Move](#move-models-between-projects) or [clone](#clone-model) the models into a single project, or
2. Export metrics and compare externally

### What's the maximum model size?

Uploaded `.pt` model files are limited to 1 GB, and models near that limit may take longer to upload and process.

### How do I keep training a model with new images or classes?

Add the new images to your dataset (and any new classes), then click **New Model** and pick your existing model from
**My Models** in the training dialog as the starting point. This [fine-tunes](https://www.ultralytics.com/glossary/fine-tuning) a new model from your checkpoint; it does
not continue the old run, which stays unchanged. The class list can change: the new model reuses the features your
model has already learned and learns the new classes during training. You can also start from any official YOLO26,
YOLO11, YOLOv8 or YOLOv5 model, or from a `.pt` file you [uploaded](#upload-model).
