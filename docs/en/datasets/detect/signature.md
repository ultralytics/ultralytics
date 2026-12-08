---
title: Signature Detection Dataset
comments: true
creator:
    name: Ultralytics
    url: https://www.ultralytics.com
license:
    name: AGPL-3.0
    url: https://www.ultralytics.com/license
description: Train YOLO on 581 images for signature detection, including 106 independent validation images. Explore the image sources, annotations and split counts.
keywords: Signature Detection Dataset, signature detection, document verification, fraud detection, object detection, computer vision, YOLO26, Ultralytics, annotated signatures, document analysis
---

# Signature Detection Dataset

The Ultralytics Signature Detection Dataset is an [object detection](../../tasks/detect.md) dataset of 581 images with a single `signature` class, pre-split into 475 training and 106 validation images. The dataset downloads automatically (27.6 MB) the first time you train, making it a compact starting point for [computer vision](https://www.ultralytics.com/glossary/computer-vision-cv) applications such as document verification, fraud detection, and digital document processing.

## Dataset Structure

Each box identifies a signed name or signed initials. Images include signed letters, certificates, checks, archival manuscripts, and photographed forms. Candidate boxes from SAM 3 and Ultralytics VLM1 4B were compared and visually reviewed on every image. COCO background images have empty labels.

| Split      | Images | Boxes | Original frames | Real images | Generated images | COCO backgrounds |
| ---------- | -----: | ----: | --------------: | ----------: | ---------------: | ---------------: |
| Train      |    475 |   626 |               9 |         349 |               93 |               24 |
| Validation |    106 |   142 |               0 |          63 |               37 |                6 |

Nine representative frames from the original videos are in training. Near-identical and incomplete frames were removed. Validation uses separate source groups and generation prompt families. No training–validation pair had a 64-bit dHash distance of 8 or less or a CLIP ViT-B/32 cosine similarity of 0.95 or higher.

!!! tip "Refresh an existing download"

    If you have an earlier copy of the dataset, rename the local `signature` folder under `datasets_dir` (see `yolo settings`). The next training run with `data=signature.yaml` downloads the rebuilt archive.

Explore [Signature on Ultralytics Platform](https://platform.ultralytics.com/ultralytics/datasets/signature) to browse the images with their annotation overlays, view the class distribution and bounding-box heatmaps in the **Charts** tab, and clone it to train your own model in the cloud.

## Applications

A model trained on this dataset can identify and [track](../../modes/track.md) signatures in scanned documents and video, supporting:

- **Document Verification**: Automating signature checks in legal and financial documents
- **Fraud Detection**: Identifying potentially forged or unauthorized signatures
- **Digital Document Processing**: Streamlining workflows in administrative and legal sectors
- **Banking and Finance**: Enhancing security in check processing and loan document verification
- **Archival Research**: Supporting historical document analysis and cataloging
- **Education and Research**: Studying signature characteristics across document types in computer vision courses

## Dataset YAML

The `signature.yaml` file defines the dataset configuration — the dataset paths, class names, and other metadata. It is maintained in the Ultralytics repository at [https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/signature.yaml](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/signature.yaml).

!!! example "ultralytics/cfg/datasets/signature.yaml"

    ```yaml
    --8<-- "ultralytics/cfg/datasets/signature.yaml"
    ```

## Usage

To [train](../../modes/train.md) a [YOLO26n](https://platform.ultralytics.com/ultralytics/yolo26/yolo26n) model on the Signature Detection Dataset for 100 [epochs](https://www.ultralytics.com/glossary/epoch) with an image size of 640, use the provided code samples.

!!! example "Train Example"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a model
        model = YOLO("yolo26n.pt")  # load a pretrained model (recommended for training)

        # Train the model
        results = model.train(data="signature.yaml", epochs=100, imgsz=640)
        ```

    === "CLI"

        ```bash
        # Start training from a pretrained *.pt model
        yolo detect train data=signature.yaml model=yolo26n.pt epochs=100 imgsz=640
        ```

On a shared set of 137 images held out from training, YOLO26n trained on the original release scored 0.047 mAP50 and 0.015 mAP50–95. Training on the current release increased those scores to 0.854 and 0.607. Both runs used 100 epochs and 640-pixel images.

Once trained, you can run [inference](../../modes/predict.md) on documents or video with the fine-tuned model. The example below runs prediction on a sample video with a confidence threshold of 0.75:

!!! example "Inference Example"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a model
        model = YOLO("path/to/best.pt")  # load a signature-detection fine-tuned model

        # Inference using the model
        results = model.predict("https://ultralytics.com/assets/signature-s.mp4", conf=0.75)
        ```

    === "CLI"

        ```bash
        # Start prediction with a fine-tuned *.pt model
        yolo detect predict model='path/to/best.pt' imgsz=640 source="https://ultralytics.com/assets/signature-s.mp4" conf=0.75
        ```

## Sample Images and Annotations

The dataset covers a variety of document formats, helping trained models generalize across contracts, forms, and letters. The training batch below illustrates the original video frames. Browse the [current Platform gallery](https://platform.ultralytics.com/ultralytics/datasets/signature) to see the additional documents and their labels.

![Signature detection dataset mosaiced training batch of annotated documents](https://cdn.ul.run/i/371b8e9022c575e19d92d66bbe261941.avif)

- **Mosaiced Image**: This training batch combines multiple dataset images through mosaicing, a training technique that enriches batch diversity and helps the model generalize across different signature sizes, aspect ratios, and contexts.

## Citations and Acknowledgments

The Ultralytics compilation and annotations use the [AGPL-3.0 License](https://github.com/ultralytics/ultralytics/blob/main/LICENSE). Third-party images retain their individual licenses. To find an image’s author, source and license, open the matching filename on [Ultralytics Platform](https://platform.ultralytics.com/ultralytics/datasets/signature) and view **Image Information**.

If you use the Signature Detection Dataset in your research or development work, please cite it appropriately:

!!! quote "Citation"

    === "BibTeX"

        ```bibtex
        @dataset{Ultralytics_Signature_Detection_Dataset_2024,
            author = {Ultralytics},
            title = {Signature Detection Dataset},
            year = {2024},
            publisher = {Ultralytics},
            url = {https://docs.ultralytics.com/datasets/detect/signature}
        }
        ```

## FAQ

### What is the Signature Detection Dataset used for?

The Signature Detection Dataset is a collection of 581 images for training models to [detect handwritten signatures](https://platform.ultralytics.com/ultralytics/solutions/document-signature-detection-yolo26n). It supports document verification, fraud detection, and archival research, and is a practical base for building [smart document analysis](https://www.ultralytics.com/blog/using-ultralytics-yolo11-for-smart-document-analysis) systems with [machine learning](https://www.ultralytics.com/glossary/machine-learning-ml).

### How do I download the Signature Detection Dataset?

The dataset downloads automatically (27.6 MB) from Ultralytics GitHub assets the first time you train with `data="signature.yaml"` — no manual download is required. To explore other datasets, browse the [detection datasets overview](index.md).

### How many images and classes are in the Signature Detection Dataset?

The Signature Detection Dataset contains 475 training and 106 validation images — 581 in total — with one target class, `signature`. There is no separate test split. See the [Dataset Structure](#dataset-structure) section and the [`signature.yaml`](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/signature.yaml) configuration for details.

### How do I train a YOLO26n model on the Signature Detection Dataset?

You can train a YOLO26n model for 100 epochs with an image size of 640 using Python or the CLI:

!!! example "Train Example"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a pretrained model
        model = YOLO("yolo26n.pt")

        # Train the model
        results = model.train(data="signature.yaml", epochs=100, imgsz=640)
        ```

    === "CLI"

        ```bash
        yolo detect train data=signature.yaml model=yolo26n.pt epochs=100 imgsz=640
        ```

For more details, refer to the [Training](../../modes/train.md) page and [model training tips](../../guides/model-training-tips.md).

### How can I run inference with a model trained on the Signature Detection Dataset?

Load your fine-tuned weights and run [prediction](../../modes/predict.md):

!!! example "Inference Example"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load the fine-tuned model
        model = YOLO("path/to/best.pt")

        # Perform inference
        results = model.predict("https://ultralytics.com/assets/signature-s.mp4", conf=0.75)
        ```

    === "CLI"

        ```bash
        yolo detect predict model='path/to/best.pt' imgsz=640 source="https://ultralytics.com/assets/signature-s.mp4" conf=0.75
        ```

### Can I use the Signature Detection Dataset in commercial projects?

See [Ultralytics Licensing](https://www.ultralytics.com/license) for the compilation and annotations. See [image credits and licenses](#citations-and-acknowledgments) for third-party images.
