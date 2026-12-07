---
title: Medical Pills Detection Dataset
comments: true
creator:
    name: Ultralytics
    url: https://www.ultralytics.com
license:
    name: AGPL-3.0 (compilation and annotations), per-image terms in SOURCES.csv
    url: https://docs.ultralytics.com/datasets/detect/medical-pills/#citations-and-acknowledgments
description: Train YOLO on 507 images for pill detection, including 112 independent validation images. Explore the image sources, annotations and split counts.
keywords: Medical Pills dataset, pill detection, pharmaceutical imaging, AI in healthcare, computer vision, object detection, YOLO26, medical automation
---

# Medical Pills Dataset

<a href="https://colab.research.google.com/github/ultralytics/notebooks/blob/main/notebooks/how-to-train-ultralytics-yolo-on-medical-pills-dataset.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open Medical Pills Dataset In Colab"></a>

The Ultralytics **Medical Pills** dataset is a compact [object detection](../../tasks/detect.md) dataset of 507 images with 5,594 [bounding boxes](https://www.ultralytics.com/glossary/bounding-box) in a single class, `pill`: 395 for training and 112 for validation. It covers tablets, capsules, softgels and blister packs on many backgrounds and is built to demonstrate [computer vision](https://www.ultralytics.com/glossary/computer-vision-cv) models for [pharmaceutical applications](https://www.ultralytics.com/blog/using-computer-vision-in-the-pharmaceutical-industry) such as quality control, packaging automation, and sorting.

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/8gePl_Zcs5c"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> How to train an Ultralytics YOLO Model on the Medical Pills Detection Dataset in <a href="https://colab.research.google.com/github/ultralytics/notebooks/blob/main/notebooks/how-to-train-ultralytics-yolo-on-medical-pills-dataset.ipynb">Google Colab</a>
</p>

## Dataset Structure

Each box identifies one visible tablet or capsule, including individual pills inside transparent blister packs. Ultralytics VLM1 4B produced candidate boxes, which were visually reviewed and corrected. COCO background images have empty labels.

| Split      | Images | Boxes | Original frames | Real images | Generated images | COCO backgrounds |
| ---------- | -----: | ----: | --------------: | ----------: | ---------------: | ---------------: |
| Train      |    395 | 4,704 |             115 |         186 |               74 |               20 |
| Validation |    112 |   890 |               0 |          80 |               26 |                6 |

All 115 video frames from the original release are in training. Validation uses separate source groups and generation prompt families. No training–validation pair had a 64-bit dHash distance of 8 or less or a CLIP ViT-B/32 cosine similarity of 0.95 or higher.

!!! tip "Refresh an existing download"

    If you have the original 115-image dataset, rename the local `medical-pills` folder under `datasets_dir` (see `yolo settings`). The next training run with `data=medical-pills.yaml` downloads the rebuilt archive.

Explore [Medical Pills on Ultralytics Platform](https://platform.ultralytics.com/ultralytics/datasets/medical-pills) to browse the images with their annotation overlays, view the class distribution and bounding-box heatmaps in the **Charts** tab, and clone it to train your own model in the cloud.

## Applications

Using computer vision for [medical pill detection](https://www.ultralytics.com/blog/a-deep-dive-into-detecting-pills-using-ultralytics-yolo11) enables automation in the pharmaceutical industry, supporting tasks like:

- **Pharmaceutical Sorting**: Automating the sorting of pills based on size, shape, or color to enhance production efficiency.
- **AI Research and Development**: Serving as a benchmark for developing and testing computer vision algorithms in pharmaceutical use cases.
- **Digital Inventory Systems**: Powering smart inventory solutions by integrating automated pill recognition for real-time stock monitoring and replenishment planning.
- **Quality Control**: Ensuring consistency in pill production by identifying defects, irregularities, or contamination.
- **Counterfeit Detection**: Helping identify potentially counterfeit medications by analyzing visual characteristics against known standards.

## Dataset YAML

The `medical-pills.yaml` file defines the dataset configuration — the dataset paths, class names, and other metadata. It is maintained in the Ultralytics repository at [https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/medical-pills.yaml](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/medical-pills.yaml).

!!! example "ultralytics/cfg/datasets/medical-pills.yaml"

    ```yaml
    --8<-- "ultralytics/cfg/datasets/medical-pills.yaml"
    ```

## Usage

To train a [YOLO26n](https://platform.ultralytics.com/ultralytics/yolo26/yolo26n) model on the Medical Pills dataset for 100 [epochs](https://www.ultralytics.com/glossary/epoch) with an image size of 640, use the following examples. For detailed arguments, refer to the model's [Training](../../modes/train.md) page.

!!! example "Train Example"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a model
        model = YOLO("yolo26n.pt")  # load a pretrained model (recommended for training)

        # Train the model
        results = model.train(data="medical-pills.yaml", epochs=100, imgsz=640)
        ```

    === "CLI"

        ```bash
        # Start training from a pretrained *.pt model
        yolo detect train data=medical-pills.yaml model=yolo26n.pt epochs=100 imgsz=640
        ```

On the same 112 validation images, training YOLO26n on the rebuilt dataset increased mAP50 from 0.848 to 0.989 and mAP50–95 from 0.595 to 0.891 compared with training on the original release. Both runs used 100 epochs and 640-pixel images.

!!! example "Inference Example"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a model
        model = YOLO("path/to/best.pt")  # load a fine-tuned model

        # Inference using the model
        results = model.predict("https://ultralytics.com/assets/medical-pills-sample.jpg")
        ```

    === "CLI"

        ```bash
        # Start prediction with a fine-tuned *.pt model
        yolo detect predict model='path/to/best.pt' imgsz=640 source="https://ultralytics.com/assets/medical-pills-sample.jpg"
        ```

## Sample Images and Annotations

The Medical Pills dataset features labeled images showcasing the diversity of pills. The training batch below illustrates the original video frames. The [current Platform gallery](https://platform.ultralytics.com/ultralytics/datasets/medical-pills) also shows the additional photographs and generated scenes.

![Medical Pills dataset mosaiced training batch with labeled pills](https://cdn.ul.run/i/70a06a40bd512ead35b4f4fb8bcd7966.avif)

- **Mosaiced Image**: Displayed is a training batch comprising mosaiced dataset images. Mosaicing enhances training diversity by consolidating multiple images into one, improving model generalization.

## Integration with Other Datasets

For more comprehensive pharmaceutical analysis, consider combining the Medical Pills dataset with other related datasets like [Package Segmentation](../segment/package-seg.md) for packaging identification or medical imaging datasets like [Brain Tumor](brain-tumor.md) to develop end-to-end healthcare AI solutions.

## Citations and Acknowledgments

The Ultralytics compilation and annotations use the [AGPL-3.0 License](https://github.com/ultralytics/ultralytics/blob/main/LICENSE). Third-party images retain their individual licenses. The archive’s `SOURCES.csv` lists the source, author and license for each image, including COCO photographs.

If you use the Medical Pills dataset in your research or development work, please cite it using the mentioned details:

!!! quote "Citation"

    === "BibTeX"

        ```bibtex
        @dataset{Jocher_Ultralytics_Datasets_2024,
            author = {Jocher, Glenn and Rizwan, Muhammad},
            license = {AGPL-3.0},
            month = {Dec},
            title = {Ultralytics Datasets: Medical-pills Detection Dataset},
            url = {https://docs.ultralytics.com/datasets/detect/medical-pills},
            version = {1.0.0},
            year = {2024}
        }
        ```

## FAQ

### How many images and classes are in the Medical Pills dataset?

The Medical Pills dataset contains 507 images total — 395 for training and 112 for validation — with 5,594 bounding boxes and no separate test split. Every box has the single class `pill`. It ships as a 30.0 MB automatic download defined in the [`medical-pills.yaml`](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/medical-pills.yaml) configuration.

### How can I train a YOLO26 model on the Medical Pills dataset?

You can train a YOLO26 model for 100 epochs with an image size of 640px using the Python or CLI methods provided. Refer to the [Training Example](#usage) section for detailed instructions and check the [YOLO26 documentation](../../models/yolo26.md) for more information on model capabilities.

### What are the benefits of using the Medical Pills dataset in AI projects?

The dataset demonstrates automated pill detection for counterfeit prevention, quality assurance, and pharmaceutical process optimization. Its small size makes it a fast starting point for prototyping applications that improve medication safety and supply chain efficiency.

### How do I perform inference on the Medical Pills dataset?

Inference can be done using Python or CLI methods with a fine-tuned YOLO26 model. Refer to the [Inference Example](#usage) section for code snippets and the [Predict mode documentation](../../modes/predict.md) for additional options.

### Where can I find the YAML configuration file for the Medical Pills dataset?

The YAML file is available at [medical-pills.yaml](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/medical-pills.yaml), containing dataset paths, classes, and additional configuration details essential for training models on this dataset.
