---
title: "YOLO Integrations for Training and Deployment"
comments: true
description: Explore Ultralytics YOLO integrations for training, experiment tracking, dataset management, and deployment to ONNX, TensorRT, OpenVINO, Core ML, and edge NPUs.
keywords: Ultralytics, machine learning, ML workflows, dataset management, model training, model deployment, Roboflow, ClearML, Comet ML, DVC, MLflow, Ultralytics Platform, Ray Tune, TensorBoard, Weights & Biases, Amazon SageMaker, Paperspace Gradient, Google Colab, Gradio, TorchScript, ONNX, OpenVINO, TensorRT, CoreML, TF SavedModel, TF GraphDef, TFLite Edge TPU, LiteRT, MediaTek, Luxonis, PaddlePaddle, NCNN, Hailo, Hailo HEF, Ambarella, CVflow, Qualcomm QNN, RKNN, edge AI, Apple Core ML, Apple Core AI, Google Coral Edge TPU, ExecuTorch, MNN, Sony IMX500, Axelera AI, DEEPX, Huawei Ascend, AMD Xilinx, NXP i.MX95, ST Edge AI, AXERA, NVIDIA Jetson, NVIDIA DGX Spark, Raspberry Pi, AMD GPUs, Seeed Studio reCamera, Intel DL Streamer, NVIDIA DeepStream, NVIDIA Triton, ROS, Kaggle, JupyterLab, IBM watsonx, Google Vertex AI, Microsoft AzureML, Agent Skills, VS Code, TF Edge TPU, DVCLive, YAML2ModelGraph
---

# Ultralytics Integrations

Choose an integration for your runtime, hardware, or development workflow.

<div class="grid cards" markdown>

- [Export formats](#export-formats)

    Find the format your inference runtime accepts.

- [Hardware](#hardware-devices)

    Set up GPUs, edge accelerators, and embedded boards.

- [Serving and pipelines](#serving-pipelines)

    Serve models or process streams of video frames.

- [Data and training](#data-training)

    Connect datasets and track experiments.

- [Cloud and notebooks](#cloud-notebooks)

    Run examples in Colab or train and deploy on cloud GPUs.

- [Developer tools](#developer-tools)

    Work with editor extensions and AI assistants.

</div>

[![Ultralytics Platform lifecycle: annotate with SAM smart annotation, train on cloud GPUs, and deploy across global regions, with integration partner logos](https://github.com/ultralytics/assets/raw/main/yolov8/banner-integrations.png)](https://platform.ultralytics.com)

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/ZzUSXQkLbNw"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> Ultralytics YOLO Deployment and Integrations
</p>

## Export Formats

- [Alibaba MNN](mnn.md): Developed by [Alibaba](https://www.alibabagroup.com/), MNN is a lightweight deep learning framework for on-device inference and training on mobile and embedded hardware.

- [Apple Core AI](coreai.md): Learn about Apple's new `.aimodel` format, how Core AI compares with Core ML, its current limitations, and how to export YOLO26 models with `format="coreai"` for the iOS 27 and macOS 27 generation.

- [Apple Core ML](coreml.md): Developed by [Apple](https://www.apple.com/), Core ML is a framework designed for efficiently integrating machine learning models into applications across iOS, macOS, watchOS, and tvOS, using Apple's hardware for effective and secure [model deployment](https://www.ultralytics.com/glossary/model-deployment).

- [Baidu PaddlePaddle](paddlepaddle.md): An open-source deep learning framework by [Baidu](https://www.baidu.com/). Ultralytics exports YOLO models to Paddle Inference for CPUs and NVIDIA GPUs.

- [ExecuTorch](executorch.md): Developed by [Meta](https://about.meta.com/), ExecuTorch is PyTorch's unified solution for deploying Ultralytics YOLO models on edge devices.

- [ExportedProgram](pt2.md): The `.pt2` file of PyTorch's `torch.export`, which replaces TorchScript. It runs Ultralytics YOLO models in PyTorch without their Python code and compiles ahead of time with AOTInductor.

- [Google LiteRT](litert.md): Developed by [Google](https://www.google.com/), LiteRT (formerly TensorFlow Lite) is the on-device runtime for the `.tflite` format, deploying a single model across mobile, embedded, edge, and the browser (via LiteRT.js).

- [Intel OpenVINO](openvino.md): Intel's toolkit for optimizing and deploying [computer vision](https://www.ultralytics.com/glossary/computer-vision-cv) models on Intel CPUs, GPUs, and NPUs.

- [NVIDIA TensorRT](tensorrt.md): Developed by [NVIDIA](https://www.nvidia.com/), this high-performance [deep learning](https://www.ultralytics.com/glossary/deep-learning-dl) inference framework and model format optimizes AI models for speed and efficiency on NVIDIA GPUs.

- [ONNX](onnx.md): An open-source format originally developed by [Microsoft](https://www.microsoft.com/) and Facebook for transferring AI models between frameworks, making Ultralytics models portable across runtimes and hardware.

- [Tencent NCNN](ncnn.md): Developed by [Tencent](https://www.tencent.com/), NCNN is a [neural network](https://www.ultralytics.com/glossary/neural-network-nn) inference framework optimized for mobile devices. It runs AI models directly inside apps across various mobile platforms.

- [TF GraphDef](tf-graphdef.md): Developed by [Google](https://www.google.com/), GraphDef is TensorFlow's graph format; the export writes one frozen `.pb` file with FP32 weights that TensorFlow and `YOLO()` load.

- [TF SavedModel](tf-savedmodel.md): Developed by [Google](https://www.google.com/), TF SavedModel is the standard serialization format of [TensorFlow](https://www.ultralytics.com/glossary/tensorflow), a directory that TensorFlow loads in Python and [TensorFlow Serving](https://www.tensorflow.org/tfx/guide/serving) serves on servers. For mobile and edge devices, export [LiteRT](litert.md) instead.

- [TorchScript](torchscript.md): Part of the [PyTorch](https://pytorch.org/) framework, TorchScript runs models from C++ without Python. PyTorch has deprecated it, so Ultralytics keeps it for existing C++ applications; use [ExportedProgram](pt2.md) for new Python projects and [ExecuTorch](executorch.md) for new mobile and edge deployments.

The table below lists every export format with its `format` argument:

{% include "macros/export-table.md" %}

Explore the links to learn more about each integration and how to get the most out of them with Ultralytics. See full `export` details in the [Export](../modes/export.md) page.

## Hardware & Devices

- [Ambarella](ambarella.md): Train, compress, and export Ultralytics YOLO models for Ambarella CVflow® SoCs such as the CV72 with Ambarella's Ultralytics fork, with optional SpongeTorch compression-aware training and Ambarella's SDK compilation tools.

- [AMD GPUs](amd.md): Export Ultralytics YOLO to ONNX and run GPU-accelerated inference on AMD Instinct and Radeon GPUs through the ONNX Runtime MIGraphX execution provider on ROCm, with native PyTorch ROCm training also supported.

- [AMD Xilinx](xilinx.md): Export Ultralytics YOLO with `format="xilinx"` for AMD Versal AI Edge Series Gen 2 NPUs using AMD Quark INT8 quantization and Vitis AI compilation, with notes on Zynq, Kria and VEK280 targets.

- [Axelera AI](axelera.md): Explore Metis and Europa accelerators and the Voyager SDK for running Ultralytics models with efficient edge inference.

- [AXERA](axera.md): Compile Ultralytics YOLO models to the AXERA `.axmodel` format with the Pulsar2 compiler for INT8 inference on AXERA NPUs such as the AX650, or BF16 on the AX8860.

- [DEEPX](deepx.md): Export Ultralytics YOLO models to the DEEPX `.dxnn` format for power-efficient INT8 inference on DEEPX NPU hardware, targeting embedded and edge AI applications.

- [Google Coral Edge TPU](edge-tpu.md): Export YOLO models to INT8 [LiteRT](litert.md) models compiled for [Google Coral](https://developers.google.com/coral) Edge TPU accelerators, for fast, low-power [edge computing](https://www.ultralytics.com/glossary/edge-computing). To run them on a Raspberry Pi, see the [Coral Edge TPU on Raspberry Pi](../guides/coral-edge-tpu-on-raspberry-pi.md) guide.

- [Hailo](hailo.md): Export Ultralytics YOLO models directly to Hailo HEF for Hailo-8, 8L, 10H, and 15: detection and classification for YOLOv8, YOLO11, and YOLO26; segmentation, pose, and OBB for YOLOv8 and YOLO11; and semantic segmentation and depth estimation for YOLO26. See the integration guide for validated models and targets.

- [Huawei Ascend](ascend.md): Compile Ultralytics YOLO models to the Huawei Ascend `.om` offline format with the CANN ATC compiler for FP16 inference on Atlas and Orange Pi AIpro devices.

- [Luxonis OAK](luxonis.md): Convert Ultralytics YOLO models with Luxonis Hub or local Luxonis tooling and run them on-device on Luxonis OAK `RVC2` and `RVC4` cameras.

- [MediaTek Dimensity](mediatek.md): Deploy Ultralytics YOLO on MediaTek Dimensity Android phones with the [LiteRT](litert.md) export and the official Flutter plugin, with measured CPU and Dimensity 9500 NPU results for all seven YOLO26 tasks.

- [NVIDIA DGX Spark](../guides/nvidia-dgx-spark.md): Set up Ultralytics YOLO on NVIDIA DGX Spark with Docker or a native install, export TensorRT engines, and compare FP16 and INT8 results.

- [NVIDIA Jetson](../guides/nvidia-jetson.md): Set up Ultralytics YOLO on Jetson with JetPack, export TensorRT engines for the GPU or DLA, and compare export formats on Thor and Orin devices.

- [NXP i.MX95](nxp.md): Compile calibrated INT8 YOLO models for the i.MX95 Neutron NPU with Neutron SDK 3.3.0.

- [Qualcomm QNN](qnn.md): Compile Ultralytics YOLO models locally into the QNN (AI Engine Direct) context-binary format with the [ONNX Runtime](https://onnxruntime.ai/) QNN Execution Provider for inference on the Hexagon NPU of Snapdragon and Dragonwing devices.

- [Raspberry Pi](../guides/raspberry-pi.md): Run YOLO26 models on Raspberry Pi 4 and 5, with ExecuTorch and NCNN export and Raspberry Pi 5 benchmarks across eight formats.

- [Rockchip RKNN](rockchip-rknn.md): Developed by [Rockchip](https://www.rock-chips.com/), RKNN is a neural network inference framework optimized for Rockchip's hardware platforms, particularly their NPUs, for real-time AI inference on edge devices.

- [D-Robotics RDK](rdk.md): Compile Ultralytics YOLO models to INT8 `.bin` models for the BPU of the D-Robotics RDK X5 robotics board with the `hb_mapper` compiler.

- [Seeed Studio reCamera](seeedstudio-recamera.md): Developed by [Seeed Studio](https://www.seeedstudio.com/), the reCamera is an edge AI device for real-time computer vision applications. Powered by the RISC-V-based SG200X processor, it runs energy-efficient AI inference, and its modular design and video processing capabilities suit use cases such as safety monitoring, environmental applications, and manufacturing.

- [Sony IMX500](sony-imx500.md): Optimize and deploy Ultralytics YOLOv8n and YOLO11n models on Raspberry Pi AI Cameras with the IMX500 sensor for fast, low-power performance.

- [ST Edge AI](stedgeai.md): Export Ultralytics YOLO with `format="stedgeai"` to float or INT8 ONNX models for [STMicroelectronics](https://www.st.com/) STM32 devices, check accuracy on your computer, and compile with ST Edge AI Core.

- [TI Edge AI](ti-edge-ai.md): Developed by [Texas Instruments](https://www.ti.com/), the TIDL toolchain compiles YOLO models into INT8 artifacts for accelerated inference on the C7x NPU in TDA4x and AM6xA edge AI processors used in automotive, industrial, and robotics applications.

## Serving & Pipelines

- [Intel DL Streamer](../guides/dlstreamer-intel.md): Run exported YOLO26 OpenVINO™ models in GStreamer video analytics pipelines on Intel CPUs, GPUs, and NPUs, including multi-stream setups.

- [NVIDIA DALI](../guides/nvidia-dali.md): Decode and preprocess images for YOLO on the GPU with NVIDIA DALI, matching Ultralytics preprocessing for every task, and serve DALI with a TensorRT engine in a Triton Inference Server ensemble.

- [NVIDIA DeepStream](../guides/deepstream-nvidia-jetson.md): Run YOLO in DeepStream video pipelines on Jetson with DeepStream-Yolo, including INT8 calibration and multi-stream setup.

- [NVIDIA Triton](../guides/triton-inference-server.md): Integrate Ultralytics YOLO26 with NVIDIA Triton Inference Server for scalable, efficient deep learning inference deployments.

- [ROS](../guides/ros-quickstart.md): Learn how to integrate YOLO with the Robot Operating System (ROS) for real-time object detection in robotics applications, including point cloud and depth images.

## Data & Training

- [Albumentations](albumentations.md): Apply additional image [augmentations](https://www.ultralytics.com/glossary/data-augmentation) during Ultralytics training to improve model robustness and generalization.

- [ClearML](clearml.md): Automate your Ultralytics ML workflows, [track experiments](https://www.ultralytics.com/glossary/experiment-tracking), and collaborate as a team.

- [Comet](comet.md): Enhance your model development with Ultralytics by tracking, comparing, and optimizing your machine learning experiments.

- [DVC](dvc.md): Track Ultralytics experiments with DVCLive, logging metrics, plots, and models automatically and comparing runs with DVC plots.

- [Hugging Face](hugging-face.md): Load YOLO models from public Hugging Face repositories with an `hf://` path, and upload your own models to share them.

- [MLflow](mlflow.md): Streamline the entire ML lifecycle of Ultralytics models, from experimentation and reproducibility to deployment.

- [Ray Tune](ray-tune.md): Run [hyperparameter tuning](https://www.ultralytics.com/glossary/hyperparameter-tuning) for your Ultralytics models at any scale.

- [Roboflow](roboflow.md): Import existing datasets into Ultralytics Platform or train locally from a YOLO export.

- [TensorBoard](tensorboard.md): Visualize your Ultralytics training runs and monitor model metrics.

- [Weights & Biases (W&B)](weights-biases.md): Monitor experiments, visualize metrics, and foster reproducibility and collaboration on Ultralytics projects.

## Cloud & Notebooks

- [Amazon SageMaker](amazon-sagemaker.md): Deploy Ultralytics YOLO26 models to Amazon SageMaker Endpoints with AWS CDK and CloudFormation, from environment setup to endpoint testing and monitoring.

- [Google Colab](google-colab.md): Use Google Colab to train and evaluate Ultralytics models in a cloud-based environment that supports collaboration and sharing.

- [Google Vertex AI](../guides/vertex-ai-deployment-with-docker.md): Streamlined guide to containerizing YOLO models with Docker and deploying them on Google Cloud Vertex AI—covering build, push, autoscaling, and monitoring.

- [IBM watsonx](ibm-watsonx.md): Train and evaluate Ultralytics models in IBM watsonx.ai notebooks, alongside IBM tools for data management and model governance.

- [JupyterLab](jupyterlab.md): Use JupyterLab's interactive, customizable environment to train and evaluate Ultralytics models.

- [Kaggle](kaggle.md): Explore how you can use Kaggle to train and evaluate Ultralytics models in a cloud-based environment with pre-installed libraries, GPU support, and an active community for collaboration and sharing.

- [Microsoft AzureML](../guides/azureml-quickstart.md): Get up and running with Ultralytics YOLO models on Microsoft's Azure [Machine Learning](https://www.ultralytics.com/glossary/machine-learning-ml) platform. Learn how to train, deploy, and scale your object detection projects in the cloud.

- [Modal](../guides/modal-quickstart.md): Run Ultralytics models on Modal's serverless cloud platform with automatic GPU provisioning, pay-per-second pricing, and automatic scaling for inference and training workloads.

- [Paperspace Gradient](paperspace.md): Use Paperspace Gradient cloud GPUs and notebooks to train, test, and deploy YOLO26 models.

- [Ultralytics Platform](https://platform.ultralytics.com): Train, manage, and deploy Ultralytics models in the browser, and download [official pretrained models](https://platform.ultralytics.com/ultralytics/yolo26) and datasets.

## Developer Tools

- [Agent Skills](agent-skills.md): Teach AI agents like ChatGPT, Claude, Codex, Cursor, and Antigravity CLI the complete Ultralytics YOLO workflow with official skills covering datasets, training, inference, and export.

- [MCP Server](../platform/mcp.md): Connect an assistant to your Platform account to inspect datasets, compare runs, and launch training with your permission.

- [Gradio](gradio.md): Deploy Ultralytics models with Gradio for real-time, interactive object detection demos.

- [VS Code](vscode.md): An extension for VS Code that provides code snippets to accelerate Ultralytics development workflows and offers examples to help anyone learn or get started.

- [YAML2ModelGraph](yaml2modelgraph.md): A community tool that generates SVG architecture diagrams directly from Ultralytics YOLO YAML configuration files.

## Contribute to Our Integrations

We welcome community guides on integrating Ultralytics YOLO with other technologies, tools, and platforms. If you have successfully integrated YOLO with a new system or have valuable insights to share, consider [contributing to our Integrations Docs](../help/contributing.md).

By writing a guide or tutorial, you can help expand our documentation and provide real-world examples that benefit the community.

To contribute, follow the instructions in our contributing guide on how to submit a Pull Request (PR).

## FAQ

### What is Ultralytics Platform, and how does it streamline the ML workflow?

[Ultralytics Platform](../platform/index.md) is a cloud-based platform for end-to-end machine learning workflows with Ultralytics models. You can upload and annotate datasets, train models on cloud GPUs, track experiments, and deploy YOLO models without extensive coding. The platform serves as a centralized workspace for your entire ML pipeline, from data preparation to deployment.

### Can I track the performance of my Ultralytics models using MLflow?

Yes, you can. Integrating [MLflow](https://mlflow.org/) with Ultralytics models allows you to track experiments, improve reproducibility, and streamline the entire ML lifecycle. Detailed instructions for setting up this integration can be found on the [MLflow](mlflow.md) integration page. This integration is particularly useful for monitoring model metrics, comparing different training runs, and managing the ML workflow efficiently. MLflow provides a centralized platform to log parameters, metrics, and artifacts, making it easier to understand model behavior and make data-driven improvements.

### How do I deploy Ultralytics YOLO models with Gradio for interactive demos?

To deploy Ultralytics YOLO models with [Gradio](https://gradio.app/) for interactive [object detection](https://www.ultralytics.com/glossary/object-detection) demos, you can follow the steps outlined on the [Gradio](gradio.md) integration page. Gradio creates web interfaces for real-time model inference, which makes it useful for showcasing your YOLO model to both developers and end users. With a few lines of code, you can build interactive applications that demonstrate your model's performance on custom inputs.
