---
title: YOLO How-To Guides
comments: true
description: Ultralytics YOLO how-to guides grouped by project stage, covering setup, data preparation, training, evaluation, deployment, optimization, and edge hardware.
keywords: Ultralytics, YOLO, tutorials, guides, object detection, deep learning, PyTorch, training, deployment, optimization, computer vision
---

# Comprehensive Tutorials for Ultralytics YOLO

Browse the [full guide list](#guides), [run an example notebook](https://github.com/ultralytics/notebooks), or [follow a guided course](https://academy.ultralytics.com).

<div class="grid cards" markdown>

- [Install YOLO](../quickstart.md)

    Set up Python and run your first prediction.

- [Prepare labels](../datasets/index.md)

    Match annotations to your model’s task.

- [Train a model](../modes/train.md)

    Fine-tune weights and review validation results.

- [Troubleshoot a run](yolo-common-issues.md)

    Diagnose installation, training, and inference errors.

</div>

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/96NkhsV-W1U"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> Ultralytics YOLO26 Guides Overview
</p>

## Guides

Guides are grouped by project stage — from environment setup and data preparation through training, evaluation, and deployment — so you can jump straight to the step you're working on.

### Get started & plan

- [Conda Quickstart](conda-quickstart.md): Step-by-step guide to setting up a [Conda](https://anaconda.org/conda-forge/ultralytics) environment for Ultralytics. Learn how to install and start using the Ultralytics package efficiently with Conda.
- [Docker Quickstart](docker-quickstart.md): Complete guide to setting up and using Ultralytics YOLO models with [Docker](https://hub.docker.com/r/ultralytics/ultralytics). Learn how to install Docker, manage GPU support, and run YOLO models in isolated containers for consistent development and deployment.
- [Defining A Computer Vision Project's Goals](defining-project-goals.md): Walk through how to effectively define clear and measurable goals for your computer vision project. Learn the importance of a well-defined problem statement and how it creates a roadmap for your project.
- [Steps of a Computer Vision Project](steps-of-a-cv-project.md): Learn about the key steps involved in a computer vision project, including defining goals, selecting models, preparing data, and evaluating results.
- [YOLO Architecture Explained](yolo-architecture.md): Trace how the YOLO architecture evolved from YOLOv3 to YOLO26 across backbone, neck, and detection head, covering C2f, C3k2, C2PSA attention, anchor-free, and NMS-free design.

### Prepare your data

- [Data Collection and Annotation](data-collection-and-annotation.md): Explore the tools, techniques, and best practices for collecting and annotating data to create high-quality inputs for your computer vision models.
- [Preprocessing Annotated Data](preprocessing-annotated-data.md): Learn data preprocessing for computer vision with YOLO26, including image resizing, normalization, dataset splitting, data augmentation, and exploratory data analysis (EDA).
- [t-SNE Visualization of Image Embeddings](tsne-embedding-visualization.md): Embed every image with `model.embed()` and plot a t-SNE map with scikit-learn to check train and val coverage, see what each cluster holds, and spot outliers.
- [YOLO Data Augmentation](yolo-data-augmentation.md): Explore the full range of data augmentation techniques in YOLO, from basic transformations to advanced strategies for improving model robustness and performance.
- [COCO to YOLO Conversion](coco-to-yolo.md): Complete guide to converting COCO JSON annotations to YOLO format for training. Covers detection, segmentation, and keypoints, including class ID mapping and common conversion pitfalls.
- [COCO JSON Training](coco-json-training.md): Train YOLO directly on COCO JSON annotations without converting to YOLO format, using a custom dataset class and trainer.

### Train & fine-tune

- [High Resolution Tiling](high-resolution-tiling.md): Train, validate, and predict on high-resolution images with fixed tiling across every vision task.
- [Tips for Model Training](model-training-tips.md): Explore tips on optimizing [batch sizes](https://www.ultralytics.com/glossary/batch-size), using [mixed precision](https://www.ultralytics.com/glossary/mixed-precision), applying pretrained weights, and more to train computer vision models more effectively.
- [Fine-Tuning YOLO on Custom Data](finetuning-guide.md): Complete guide to fine-tuning YOLO26 on custom datasets with pretrained weights, covering transfer learning, layer freezing, optimizer selection, two-stage training, and troubleshooting.
- [YOLO26 Training Recipe](yolo26-training-recipe.md): Full documentation of the hyperparameters, augmentation pipelines, and optimizer settings used to train the official YOLO26 base checkpoints on COCO, with practical fine-tuning guidance.
- [Hyperparameter Tuning](hyperparameter-tuning.md): Discover how to optimize your YOLO models by fine-tuning hyperparameters using the Tuner class and genetic evolution algorithms.
- [Knowledge Distillation](knowledge-distillation.md): Learn how to improve model performance by transferring knowledge from a larger teacher model to a smaller student model using feature-based distillation.
- [Quantization-Aware Training](quantization-aware-training.md): Fine-tune YOLO models with `quantize=8` to keep more accuracy in INT8 ONNX and TensorRT exports, with the training recipe and COCO results.
- [K-Fold Cross Validation](kfold-cross-validation.md): Learn how to estimate how well a model generalizes using the K-Fold [cross-validation](https://www.ultralytics.com/glossary/cross-validation) technique.
- [Customizing Trainer](custom-trainer.md): Learn how to subclass the YOLO trainer to log custom metrics, set class weights, customize model saving, unfreeze the backbone, set per-layer learning rates, sync BatchNorm, and clip gradients.
- [Model YAML Configuration Guide](model-yaml-config.md): A deep dive into Ultralytics model architecture definitions. Explore the YAML format, understand the module resolution system, and learn how to integrate custom modules.

### Evaluate & troubleshoot

- [YOLO Performance Metrics](yolo-performance-metrics.md) ⭐ ESSENTIAL: Understand the key metrics like mAP, IoU, and [F1 score](https://www.ultralytics.com/glossary/f1-score) used to evaluate the performance of your YOLO models. Includes practical examples and tips on how to improve detection accuracy and speed.
- [Insights on Model Evaluation and Fine-Tuning](model-evaluation-insights.md): Evaluate computer vision models with metrics like mAP and IoU, then act on what the metrics expose to improve detection accuracy.
- [Model Testing](model-testing.md): Learn how to test computer vision models on unseen data, validate YOLO26 models, and catch overfitting, underfitting, and data leakage before deployment.
- [YOLO Common Issues](yolo-common-issues.md) ⭐ RECOMMENDED: Practical solutions and troubleshooting tips to the most frequently encountered issues when working with Ultralytics YOLO models.
- [Maintaining Your Computer Vision Model](model-monitoring-and-maintenance.md): Understand the key practices for monitoring, maintaining, and documenting computer vision models to maintain accuracy, spot anomalies, and mitigate data drift.

### Deploy & serve

- [Model Deployment Options](model-deployment-options.md): Overview of YOLO [model deployment](https://www.ultralytics.com/glossary/model-deployment) formats like ONNX, OpenVINO, and TensorRT, with pros and cons for each to inform your deployment strategy.
- [Best Practices for Model Deployment](model-deployment-practices.md): Walk through tips and best practices for efficiently deploying models in computer vision projects, with a focus on optimization, troubleshooting, and security.
- [Export Non-YOLO Models](export-non-yolo-models.md): Use Ultralytics standalone export utilities to convert any `torch.nn.Module` (timm, torchvision, custom) to TorchScript, ExportedProgram, ONNX, OpenVINO, CoreML, Core AI, TensorFlow SavedModel, PaddlePaddle, MNN, NCNN, and ExecuTorch.
- [End-to-End Detection](end2end-detection.md): Choose NMS or NMS-free inference and understand output formats and export compatibility.
- [YOLO-OCR & Document Parsing](ocr.md): Read scene text across 9 global scripts and lazily parse full documents into structured blocks, tables, LaTeX formulas, and Markdown with unified crop-free YOLO26-OCR models.
- [YOLO Thread-Safe Inference](yolo-thread-safe-inference.md): Guidelines for performing inference with YOLO models in a thread-safe manner. Learn the importance of thread safety and best practices to prevent race conditions and ensure consistent predictions.
- [OpenVINO Latency vs Throughput Modes](optimizing-openvino-latency-vs-throughput-modes.md): Learn latency and throughput optimization techniques for peak YOLO inference performance.
- [Isolating Segmentation Objects](isolating-segmentation-objects.md): Step-by-step recipe for extracting and isolating objects from images with Ultralytics segmentation models.
- [View Inference Images in a Terminal](view-results-in-terminal.md): Use VS Code's integrated terminal to view inference results when using Remote Tunnel or SSH sessions.

Guides for specific hardware, serving stacks, and cloud platforms, such as NVIDIA Jetson, Raspberry Pi, NVIDIA Triton, and Google Vertex AI, are listed under [Integrations](../integrations/index.md).

## Contribute to Our Guides

We welcome contributions from the community! If you've mastered a particular aspect of Ultralytics YOLO that's not yet covered in our guides, we encourage you to share your expertise. Writing a guide is a great way to give back to the community and help us make our documentation more comprehensive and user-friendly.

To get started, please read our [Contributing Guide](../help/contributing.md) for guidelines on how to open a Pull Request (PR). When adding a new guide, place it under the category above that matches its project stage and keep it to a single page type — a step-by-step tutorial, a task-focused how-to, or a reference — so the collection stays easy to browse as it grows. We look forward to your contributions.

## FAQ

### How do I train a custom object detection model using Ultralytics YOLO?

Training a custom [object detection](https://www.ultralytics.com/glossary/object-detection) model with Ultralytics YOLO is straightforward. Start by preparing your dataset in the [correct format](../datasets/detect/index.md) and installing the Ultralytics package. Use the following code to initiate training:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n.pt")  # Load a pretrained YOLO model
        model.train(data="path/to/dataset.yaml", epochs=50)  # Train on custom dataset
        ```

    === "CLI"

        ```bash
        yolo detect train model=yolo26n.pt data=path/to/dataset.yaml epochs=50
        ```

### What performance metrics should I use to evaluate my YOLO model?

Evaluating your YOLO model performance is crucial to understanding its efficacy. Key metrics include [Mean Average Precision](https://www.ultralytics.com/glossary/mean-average-precision-map) (mAP), [Intersection over Union](https://www.ultralytics.com/glossary/intersection-over-union-iou) (IoU), and F1 score. These metrics help assess the accuracy and [precision](https://www.ultralytics.com/glossary/precision) of object detection tasks. You can learn more about these metrics and how to improve your model in our [YOLO Performance Metrics](yolo-performance-metrics.md) guide.

### Why should I use Ultralytics Platform for my computer vision projects?

[Ultralytics Platform](../platform/index.md) is an end-to-end, no-code workspace for dataset annotation, experiment tracking, cloud training, export, and dedicated inference endpoints for YOLO models, suited to both beginners and professionals.

### What are the common issues faced during YOLO model training, and how can I resolve them?

Common issues during YOLO model training include data formatting errors, model architecture mismatches, and insufficient [training data](https://www.ultralytics.com/glossary/training-data). To address these, ensure your dataset is correctly formatted, check for compatible model versions, and augment your training data. For a comprehensive list of solutions, refer to our [YOLO Common Issues](yolo-common-issues.md) guide.

### How can I deploy my YOLO model for real-time object detection on edge devices?

Deploying YOLO models on edge devices like NVIDIA Jetson and Raspberry Pi requires converting the model to a compatible format such as TensorRT or LiteRT. Follow our step-by-step guides for [NVIDIA Jetson](nvidia-jetson.md) and [Raspberry Pi](raspberry-pi.md) deployments to get started with real-time object detection on edge hardware. These guides cover installation, configuration, and performance optimization.
