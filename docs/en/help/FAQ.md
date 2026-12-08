---
title: Frequently Asked Questions about YOLO
comments: true
description: Answers to common Ultralytics YOLO questions, from installation and system requirements to training, pretrained YOLO26 models, deployment, and tuning.
keywords: Ultralytics, YOLO, FAQ, object detection, hardware requirements, fine-tuning, ONNX, TensorFlow, real-time detection, model accuracy
---

# Ultralytics YOLO Frequently Asked Questions (FAQ)

This FAQ section addresses common questions and issues users might encounter while working with [Ultralytics](https://www.ultralytics.com) YOLO repositories.

## FAQ

### What is Ultralytics and what does it offer?

Ultralytics is a [computer vision](https://www.ultralytics.com/glossary/computer-vision-cv) AI company specializing in state-of-the-art object detection and [image segmentation](https://www.ultralytics.com/glossary/image-segmentation) models, with a focus on the YOLO (You Only Look Once) family. Its offerings include:

- Open-source implementations of [YOLO26](../models/yolo26.md) (latest) and [YOLO11](../models/yolo11.md) (previous generation)
- A wide range of [pretrained models](../models/index.md) for various computer vision tasks
- A comprehensive [Python package](../usage/python.md) for integrating YOLO models into projects
- Versatile [tools](../modes/index.md) for training, testing, and deploying models
- [Ultralytics Platform](../platform/index.md) for annotating data, training models in the cloud, and deploying them
- [Extensive documentation](../index.md) and a supportive community

### Is YOLO27 available yet?

No. [YOLO27](../models/yolo27.md) is undergoing final R&D for an anticipated launch in early 2027, with no set launch date. The documentation previews its features, preliminary benchmarks, and examples for use after release. Continue using [YOLO26](../models/yolo26.md) for current projects.

### How do I install the Ultralytics package?

Installing the Ultralytics package is straightforward using pip:

```bash
pip install ultralytics
```

For the latest development version, install directly from the GitHub repository:

```bash
pip install git+https://github.com/ultralytics/ultralytics.git
```

Detailed installation instructions can be found in the [quickstart guide](../quickstart.md).

### What are the system requirements for running Ultralytics models?

Minimum requirements:

- Python 3.8+
- [PyTorch](https://www.ultralytics.com/glossary/pytorch) 1.8+
- CUDA-compatible GPU (for GPU acceleration)

Recommended setup:

- NVIDIA GPU
- 8GB+ RAM
- 50GB+ free disk space (for dataset storage and model training)

For troubleshooting common issues, visit the [YOLO Common Issues](../guides/yolo-common-issues.md) page.

### How can I train a custom YOLO model on my own dataset?

To train a custom YOLO model:

1. Prepare your dataset in [YOLO format](../datasets/detect/index.md#ultralytics-yolo-format) (images and corresponding label txt files).
2. Create a YAML file describing your dataset structure and classes (see [dataset YAML example](../datasets/detect/index.md#ultralytics-yolo-format)).
3. Use the following Python code to start training:

    ```python
    from ultralytics import YOLO

    # Load a model
    model = YOLO("yolo26n.yaml")  # build a new model from scratch
    model = YOLO("yolo26n.pt")  # load a pretrained model (recommended for training)

    # Train the model
    results = model.train(data="path/to/your/data.yaml", epochs=100, imgsz=640)
    ```

For a more in-depth guide, including data preparation and advanced training options, refer to the comprehensive [training guide](../modes/train.md).

### What pretrained models are available in Ultralytics?

Ultralytics offers a diverse range of [pretrained YOLO26 models](https://platform.ultralytics.com/ultralytics/yolo26) for various tasks:

- [Object Detection](../tasks/detect.md): YOLO26n, YOLO26s, YOLO26m, YOLO26l, YOLO26x
- [Instance Segmentation](../tasks/segment.md): YOLO26n-seg, YOLO26s-seg, YOLO26m-seg, YOLO26l-seg, YOLO26x-seg
- [Semantic Segmentation](../tasks/semantic.md): YOLO26n-sem, YOLO26s-sem, YOLO26m-sem, YOLO26l-sem, YOLO26x-sem
- [Depth Estimation](../tasks/depth.md): YOLO26n-depth, YOLO26s-depth, YOLO26m-depth, YOLO26l-depth, YOLO26x-depth
- [Classification](../tasks/classify.md): YOLO26n-cls, YOLO26s-cls, YOLO26m-cls, YOLO26l-cls, YOLO26x-cls
- [Pose Estimation](../tasks/pose.md): YOLO26n-pose, YOLO26s-pose, YOLO26m-pose, YOLO26l-pose, YOLO26x-pose
- [Oriented Detection (OBB)](../tasks/obb.md): YOLO26n-obb, YOLO26s-obb, YOLO26m-obb, YOLO26l-obb, YOLO26x-obb

These models vary in size and complexity, offering different trade-offs between speed and [accuracy](https://www.ultralytics.com/glossary/accuracy). Explore the full range of [pretrained models](../models/index.md) to find the best fit for your project.

### How do I perform inference using a trained Ultralytics model?

To perform inference with a trained model:

```python
from ultralytics import YOLO

# Load a model
model = YOLO("path/to/your/model.pt")

# Perform inference
results = model("path/to/image.jpg")

# Process results
for r in results:
    print(r.boxes)  # print bbox predictions
    print(r.masks)  # print mask predictions
    print(r.probs)  # print class probabilities
```

For advanced inference options, including batch processing and video inference, check out the detailed [prediction guide](../modes/predict.md).

### Can Ultralytics models be deployed on edge devices or in production environments?

Yes. Ultralytics models support deployment across various platforms:

- Edge devices: Optimize inference on devices like [NVIDIA Jetson](../guides/nvidia-jetson.md) or [Raspberry Pi](../guides/raspberry-pi.md) using TensorRT, ONNX, or OpenVINO.
- Mobile: Deploy on Android or iOS devices by converting models to [LiteRT](../integrations/litert.md) or [CoreML](../integrations/coreml.md).
- Cloud: Leverage frameworks like [TensorFlow](https://www.ultralytics.com/glossary/tensorflow) Serving or TorchServe for scalable cloud deployments.
- Web: Implement in-browser inference using ONNX Runtime Web.

Ultralytics provides export functions to convert models to various formats for deployment. Explore the wide range of [deployment options](../guides/model-deployment-options.md) to find the best solution for your use case.

### What's the difference between YOLO11 and YOLO26?

Key distinctions include:

- [End-to-End NMS-Free Inference](../guides/end2end-detection.md): YOLO26 offers NMS-free inference with `nms=False`. Its default one-to-many path uses NMS for accuracy.
- DFL Removal: YOLO26 removes the Distribution Focal Loss module, simplifying export and improving compatibility with edge and low-power devices.
- MuSGD Optimizer: A hybrid of SGD and Muon (inspired by Moonshot AI's Kimi K2) for more stable training and faster convergence.
- CPU Performance: YOLO26n runs up to 43% faster than YOLO11n on CPU ONNX inference (Intel Xeon CPU @ 2.00 GHz), making it well suited to devices without GPUs.
- Task-Specific Optimizations: Enhanced segmentation with semantic loss and multi-scale protos, Residual Log-Likelihood Estimation (RLE) for more accurate pose estimation, and improved OBB decoding with angle loss.
- Tasks: Both models support [object detection](https://www.ultralytics.com/glossary/object-detection) and [instance segmentation](https://www.ultralytics.com/glossary/instance-segmentation), while YOLO26 also adds [semantic segmentation](../tasks/semantic.md) for dense pixel-level prediction and [monocular depth estimation](../tasks/depth.md) for per-pixel depth. Both models also support classification, pose estimation, and oriented object detection (OBB) in a unified framework.

For an in-depth comparison of features and performance metrics, visit the [YOLO26 documentation page](../models/yolo26.md).

### How can I contribute to the Ultralytics open-source project?

Contributing to Ultralytics is a great way to improve the project and expand your skills. Here's how you can get involved:

1. Fork the Ultralytics repository on GitHub.
2. Create a new branch for your feature or bug fix.
3. Make your changes and ensure all tests pass.
4. Submit a pull request with a clear description of your changes.
5. Participate in the code review process.

You can also contribute by reporting bugs, suggesting features, or improving documentation. For detailed guidelines and best practices, refer to the [contributing guide](contributing.md).

### What are the main features of Ultralytics YOLO?

Ultralytics YOLO offers a rich set of features for advanced computer vision tasks:

- Real-Time Detection: Efficiently detect and classify objects in real-time scenarios.
- Multi-Task Capabilities: Perform object detection, instance segmentation, [semantic segmentation](../tasks/semantic.md), [monocular depth estimation](../tasks/depth.md), classification, pose estimation, and oriented object detection (OBB) with a unified framework.
- Pretrained Models: Access a variety of [pretrained models](../models/index.md) that balance speed and accuracy for different use cases.
- Custom Training: Easily fine-tune models on custom datasets with the flexible [training pipeline](../modes/train.md).
- Wide [Deployment Options](../guides/model-deployment-options.md): Export models to various formats like TensorRT, ONNX, and CoreML for deployment across different platforms.
- Extensive Documentation: Benefit from comprehensive [documentation](../index.md) and a supportive community for your computer vision workflows.

### How can I improve the performance of my YOLO model?

Several techniques can improve your YOLO model's performance:

1. [Hyperparameter Tuning](https://www.ultralytics.com/glossary/hyperparameter-tuning): Experiment with different hyperparameters using the [Hyperparameter Tuning Guide](../guides/hyperparameter-tuning.md) to optimize model performance.
2. [Data Augmentation](https://www.ultralytics.com/glossary/data-augmentation): Implement techniques like flip, scale, rotate, and color adjustments to enhance your training dataset and improve model generalization.
3. [Transfer Learning](https://www.ultralytics.com/glossary/transfer-learning): Leverage pretrained models and fine-tune them on your specific dataset using the [Train guide](../modes/train.md).
4. Export to Efficient Formats: Convert your model to optimized formats like TensorRT or ONNX for faster inference using the [Export guide](../modes/export.md).
5. Benchmarking: Utilize the [Benchmark Mode](../modes/benchmark.md) to measure and improve inference speed and accuracy systematically.

### Where can I find examples and tutorials for using Ultralytics?

Ultralytics provides many resources to help you get started with its tools:

- [Official documentation](../index.md): Comprehensive guides, API references, and best practices.
- [GitHub repository](https://github.com/ultralytics/ultralytics): Source code, example scripts, and community contributions.
- [Ultralytics blog](https://www.ultralytics.com/blog): In-depth articles, use cases, and technical insights.
- [Ultralytics Academy](https://academy.ultralytics.com/): Free courses on computer vision foundations, training your first YOLO model, and running YOLO in production.
- [Community forums](https://community.ultralytics.com): Connect with other users, ask questions, and share your experiences.
- [YouTube channel](https://www.youtube.com/ultralytics?sub_confirmation=1): Video tutorials, demos, and webinars on various Ultralytics topics.

These resources provide code examples, real-world use cases, and step-by-step guides for various tasks using Ultralytics models.

If you need further assistance, consult the Ultralytics documentation or reach out to the community through [GitHub Issues](https://github.com/ultralytics/ultralytics/issues) or the official [discussion forum](https://github.com/orgs/ultralytics/discussions).

### Is Ultralytics YOLO free for commercial use?

Yes, under AGPL-3.0, if you publicly release the complete source code of your entire project under that license. That route suits academic research and open-source applications. If you use Ultralytics YOLO in a commercial product, internal business tool, SaaS platform, API, or embedded edge deployment and keep the project closed-source, you need an Ultralytics Enterprise License. This applies unless you hold rights to use Ultralytics YOLO under a separate agreement with Ultralytics or one of its authorized licensees. See the [YOLO licensing overview](../index.md#yolo-licenses-how-is-ultralytics-yolo-licensed), or use the [commercial license checker for Ultralytics YOLO](https://www.ultralytics.com/license#license-qualification-survey) to get a recommendation for your project. For a full walkthrough of internal tools, SaaS and embedded use, read [Is YOLO free for commercial use?](https://www.ultralytics.com/blog/is-yolo-free-for-commercial-use).
