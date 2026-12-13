---
title: "YOLOv5 Training, Inference and Export Tutorials"
comments: true
description: Ultralytics YOLOv5 documentation with tutorials on custom training, multi-GPU, export to ONNX, TensorRT and CoreML, pruning, hyperparameter evolution and cloud setup.
keywords: YOLOv5, Ultralytics, object detection, computer vision, deep learning, AI, tutorials, PyTorch, model optimization, machine learning, neural networks, YOLOv5 tutorial
---

<div align="center">
  <p>
    <a href="https://www.ultralytics.com/yolo" target="_blank">
      <img width="100%" src="https://cdn.ul.run/i/76b943ef63f00f48350f0afddcbd15f9.avif" alt="Ultralytics YOLOv5 v7.0 banner">
    </a>
  </p>
    <a href="https://github.com/ultralytics/yolov5/actions/workflows/ci-testing.yml"><img src="https://github.com/ultralytics/yolov5/actions/workflows/ci-testing.yml/badge.svg" alt="YOLOv5 CI"></a>
    <a href="https://clickpy.clickhouse.com/dashboard/ultralytics"><img src="https://img.shields.io/pypi/dm/ultralytics?logo=pypi&logoColor=white" alt="Ultralytics monthly downloads"></a>
    <a href="https://discord.com/invite/ultralytics"><img alt="Ultralytics Discord" src="https://img.shields.io/discord/1089800235347353640?logo=discord&logoColor=white&label=Discord&color=blue"></a>
    <a href="https://community.ultralytics.com"><img alt="Ultralytics Forums" src="https://img.shields.io/discourse/users?server=https%3A%2F%2Fcommunity.ultralytics.com&logo=discourse&label=Forums&color=blue"></a>
    <a href="https://www.reddit.com/r/ultralytics/"><img alt="Ultralytics Reddit" src="https://img.shields.io/reddit/subreddit-subscribers/ultralytics?style=flat&logo=reddit&logoColor=white&label=Reddit&color=blue"></a>
    <br>
    <a href="https://console.paperspace.com/github/ultralytics/yolov5/blob/master/tutorial.ipynb"><img src="https://assets.paperspace.io/img/gradient-badge.svg" alt="Run YOLOv5 on Gradient"></a>
    <a href="https://colab.research.google.com/github/ultralytics/yolov5/blob/master/tutorial.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open YOLOv5 in Colab"></a>
    <a href="https://kaggle.com/kernels/welcome?src=https://github.com/ultralytics/yolov5/blob/master/tutorial.ipynb"><img src="https://kaggle.com/static/images/open-in-kaggle.svg" alt="Open YOLOv5 in Kaggle"></a>
    <a href="https://mybinder.org/v2/gh/ultralytics/yolov5/HEAD?labpath=tutorial.ipynb"><img src="https://mybinder.org/badge_logo.svg" alt="Open YOLOv5 in Binder"></a>
</div>

# Comprehensive Guide to Ultralytics YOLOv5

These tutorials use the original [YOLOv5 repository](https://github.com/ultralytics/yolov5). Start with [custom training](tutorials/train-custom-data.md), [PyTorch Hub inference](tutorials/pytorch-hub-model-loading.md), or [model export](tutorials/model-export.md). For YOLOv5u in the current Python package, see the [YOLOv5 model guide](../models/yolov5.md). We recommend [YOLO26](../models/yolo26.md) for new projects. The same Python API supports [YOLO11](../models/yolo11.md) and [YOLOv8](../models/yolov8.md).

## Explore and Learn

These tutorials guide you through different aspects of YOLOv5:

- [Train Custom Data](tutorials/train-custom-data.md) (recommended): Learn how to train the YOLOv5 model on your custom dataset.
- [Tips for Best Training Results](tutorials/tips-for-best-training-results.md): Uncover practical tips to optimize your model training process.
- [Multi-GPU Training](tutorials/multi-gpu-training.md): Understand how to use multiple GPUs to speed up training.
- [PyTorch Hub](tutorials/pytorch-hub-model-loading.md): Learn to load pretrained models via PyTorch Hub.
- [TFLite, ONNX, CoreML, TensorRT Export](tutorials/model-export.md): Understand how to export your model to different formats.
- [Test-Time Augmentation (TTA)](tutorials/test-time-augmentation.md): Explore how to use TTA to improve your model's prediction accuracy.
- [Model Ensembling](tutorials/model-ensembling.md): Learn the strategy of combining multiple models for improved performance.
- [Model Pruning/Sparsity](tutorials/model-pruning-and-sparsity.md): Understand pruning and sparsity concepts, and how to create a more efficient model.
- [Hyperparameter Evolution](tutorials/hyperparameter-evolution.md): Discover the process of automated [hyperparameter tuning](https://www.ultralytics.com/glossary/hyperparameter-tuning) for better model performance.
- [Transfer Learning with Frozen Layers](tutorials/transfer-learning-with-frozen-layers.md): Learn how to implement [transfer learning](https://www.ultralytics.com/glossary/transfer-learning) by freezing layers in YOLOv5.
- [Architecture Summary](tutorials/architecture-description.md): Delve into the structural details of the YOLOv5 model.
- [ClearML Logging Integration](tutorials/clearml-logging-integration.md): Learn how to integrate [ClearML](https://clear.ml/) for logging during model training.
- [Comet Logging Integration](tutorials/comet-logging-integration.md): Learn how to use [Comet](https://www.comet.com/site/) to log and visualize training runs.

## Supported Environments

Ultralytics provides a range of ready-to-use environments, each pre-installed with essential dependencies such as [CUDA](https://developer.nvidia.com/cuda), [cuDNN](https://developer.nvidia.com/cuda/cuda-x-libraries/cudnn), [Python](https://www.python.org/), and [PyTorch](https://pytorch.org/), so you can start projects quickly. You can also manage your models and datasets using [Ultralytics Platform](https://platform.ultralytics.com).

- **GPU Notebooks**: <a href="https://console.paperspace.com/github/ultralytics/yolov5/blob/master/tutorial.ipynb"><img src="https://assets.paperspace.io/img/gradient-badge.svg" alt="Run YOLOv5 on Gradient"></a> <a href="https://colab.research.google.com/github/ultralytics/yolov5/blob/master/tutorial.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open YOLOv5 in Colab"></a> <a href="https://kaggle.com/kernels/welcome?src=https://github.com/ultralytics/yolov5/blob/master/tutorial.ipynb"><img src="https://kaggle.com/static/images/open-in-kaggle.svg" alt="Open YOLOv5 in Kaggle"></a>
- **Google Cloud**: [GCP Quickstart Guide](environments/google-cloud-quickstart-tutorial.md)
- **Amazon**: [AWS Quickstart Guide](environments/aws-quickstart-tutorial.md)
- **Azure**: [AzureML Quickstart Guide](environments/azureml-quickstart-tutorial.md)
- **Docker**: [Docker Quickstart Guide](environments/docker-image-quickstart-tutorial.md) <a href="https://hub.docker.com/r/ultralytics/yolov5"><img src="https://img.shields.io/docker/pulls/ultralytics/yolov5?logo=docker" alt="Docker Pulls"></a>

## Project Status

<a href="https://github.com/ultralytics/yolov5/actions/workflows/ci-testing.yml"><img src="https://github.com/ultralytics/yolov5/actions/workflows/ci-testing.yml/badge.svg" alt="YOLOv5 CI"></a>

This badge indicates that all [YOLOv5 GitHub Actions](https://github.com/ultralytics/yolov5/actions) Continuous Integration (CI) tests are successfully passing. These CI tests rigorously check the functionality and performance of YOLOv5 across various key aspects: [training](https://github.com/ultralytics/yolov5/blob/master/train.py), [validation](https://github.com/ultralytics/yolov5/blob/master/val.py), [inference](https://github.com/ultralytics/yolov5/blob/master/detect.py), [export](https://github.com/ultralytics/yolov5/blob/master/export.py), and [benchmarks](https://github.com/ultralytics/yolov5/blob/master/benchmarks.py). They ensure consistent and reliable operation on macOS, Windows, and Ubuntu, with tests conducted every 24 hours and upon each new commit.

## Connect and Contribute

Join the Ultralytics community on [GitHub](https://github.com/ultralytics/yolov5), connect with professionals on [LinkedIn](https://www.linkedin.com/company/ultralytics/), share your results on [Twitter](https://twitter.com/ultralytics), and find educational resources on [YouTube](https://www.youtube.com/ultralytics?sub_confirmation=1). Follow us on [TikTok](https://www.tiktok.com/@ultralytics) and [BiliBili](https://www.ultralytics.com/bilibili) for more content.

Interested in contributing? We welcome contributions of all forms, from code improvements and bug reports to documentation updates. Check out our [contributing guidelines](../help/contributing.md) for more information.

## FAQ

### What are the key features of Ultralytics YOLOv5?

Ultralytics YOLOv5 is known for fast, high-[accuracy](https://www.ultralytics.com/glossary/accuracy) [object detection](https://www.ultralytics.com/glossary/object-detection). Built on [PyTorch](https://www.ultralytics.com/glossary/pytorch), it is versatile and user-friendly, making it suitable for various computer vision projects. Key features include real-time inference, support for inference techniques like Test-Time Augmentation (TTA) and Model Ensembling, and compatibility with [export formats](tutorials/model-export.md) such as TFLite, ONNX, CoreML, and TensorRT.

### How can I train a custom YOLOv5 model on my dataset?

[Training a custom YOLOv5 model](tutorials/train-custom-data.md) on your dataset involves a few key steps. First, prepare your dataset in the required format, annotated with labels. Then, configure the YOLOv5 training parameters and start the training process using the `train.py` script.

### Why should I use Ultralytics YOLOv5 over other object detection models like RCNN?

Ultralytics YOLOv5 is often chosen over models like [R-CNN](https://www.ultralytics.com/blog/what-is-r-cnn-a-quick-overview) for its speed and accuracy in real-time object detection. As a [one-stage detector](https://www.ultralytics.com/glossary/one-stage-object-detectors), YOLOv5 processes the entire image in a [single pass](tutorials/architecture-description.md), making it significantly faster than the region-based approach of R-CNN, which involves multiple passes. Its support for many export formats and extensive documentation also make it a good choice for both beginners and professionals.

### How can I optimize YOLOv5 model performance during training?

Optimizing YOLOv5 model performance involves tuning various hyperparameters and incorporating techniques like [data augmentation](https://www.ultralytics.com/glossary/data-augmentation) and transfer learning. Ultralytics provides guides on [hyperparameter evolution](tutorials/hyperparameter-evolution.md) and [pruning/sparsity](tutorials/model-pruning-and-sparsity.md) to improve model efficiency, and the [Tips for Best Training Results guide](tutorials/tips-for-best-training-results.md) collects practical training advice.

### What environments are supported for running YOLOv5 applications?

Ultralytics YOLOv5 runs in hosted notebooks on [Gradient](https://console.paperspace.com/github/ultralytics/yolov5/blob/master/tutorial.ipynb), [Google Colab](https://colab.research.google.com/github/ultralytics/yolov5/blob/master/tutorial.ipynb), and [Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/ultralytics/yolov5/blob/master/tutorial.ipynb), and on cloud platforms including [Google Cloud](environments/google-cloud-quickstart-tutorial.md), [Amazon AWS](environments/aws-quickstart-tutorial.md), and [Azure](environments/azureml-quickstart-tutorial.md). Free GPU availability depends on the provider and your plan. You can also download [YOLOv5 weights on Kaggle](https://www.kaggle.com/models/ultralytics/yolov5) or use a [Docker image](https://hub.docker.com/r/ultralytics/yolov5). For a detailed guide on setting up these environments, check our [Supported Environments](#supported-environments) section, which includes step-by-step instructions for each platform.
