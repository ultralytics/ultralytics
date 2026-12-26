---
title: "YOLO Datasets and Label Formats"
comments: true
description: Ultralytics datasets for detection, instance and semantic segmentation, depth estimation, classification, pose, and OBB, plus how to contribute a new dataset.
keywords: Ultralytics, datasets, computer vision, object detection, instance segmentation, semantic segmentation, depth estimation, image classification, pose estimation, multi-object tracking
---

# Datasets Overview

Choose the format that matches your labels. Start with a small built-in dataset to check your training pipeline before adding your own data. [Tracking](../modes/track.md) uses detection, instance segmentation, pose, or OBB weights directly. It needs no tracker-specific training or dataset.

<div class="grid cards" markdown>

- [Detection](detect/index.md)

    One box per object with a class and normalized center, width, and height.

- [Instance segmentation](segment/index.md)

    One polygon per object, with normalized vertex coordinates.

- [Semantic segmentation](semantic/index.md)

    Class masks or polygon labels for pixel classification.

- [Depth estimation](depth/index.md)

    An RGB image paired with a scaled PNG or a depth array in meters.

- [Classification](classify/index.md)

    One folder per class within each dataset split.

- [Pose estimation](pose/index.md)

    A bounding box and an ordered set of keypoints per instance.

- [Oriented boxes](obb/index.md)

    Four normalized corner points per object.

- [Tracking](track/index.md)

    Follow objects across video frames using a pretrained model.

</div>

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/YDXKa1EljmU"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> Ultralytics Datasets Overview
</p>

## [Object Detection](detect/index.md)

[Bounding box](https://www.ultralytics.com/glossary/bounding-box) object detection is a [computer vision](https://www.ultralytics.com/glossary/computer-vision-cv) technique that involves detecting and localizing objects in an image by drawing a bounding box around each object.

- [African-wildlife](detect/african-wildlife.md): A dataset featuring images of African wildlife, including buffalo, elephants, rhinos, and zebras.
- [Argoverse](detect/argoverse.md): A 2D autonomous driving object detection dataset (Argoverse-HD) with 54,446 urban road images across 8 classes.
- [Brain-tumor](detect/brain-tumor.md): A dataset for detecting brain tumors in brain MRI images, with tumors labeled by bounding boxes in a single class.
- [COCO](detect/coco.md): Common Objects in Context (COCO) is a large-scale object detection, segmentation, and captioning dataset with 80 object categories.
- [COCO8](detect/coco8.md): A smaller subset of the first 8 images from COCO train2017, 4 for training and 4 for validation, suitable for quick tests.
- [COCO8-Grayscale](detect/coco8-grayscale.md): A grayscale version of COCO8 created by converting RGB to grayscale, useful for single-channel model evaluation.
- [COCO8-Multispectral](detect/coco8-multispectral.md): A 10-channel multispectral version of COCO8 created by interpolating RGB wavelengths, useful for spectral-aware model evaluation.
- [COCO12-Formats](detect/coco12-formats.md): A 12-image test dataset covering 12 supported image formats (AVIF, BMP, DNG, HEIC, JP2, JPEG, JPG, MPO, PNG, TIF, TIFF, WebP) for validating image loading pipelines.
- [COCO128](detect/coco128.md): A smaller subset of the first 128 images from COCO train2017, suitable for tests.
- [Construction-PPE](detect/construction-ppe.md): A dataset of construction site imagery annotated with key safety gear such as helmets, vests, gloves, boots, and goggles, along with labels for missing equipment, supporting the development of AI models for compliance and worker protection.
- [Global Wheat 2020](detect/globalwheat2020.md): A dataset containing images of wheat heads for the Global Wheat Challenge 2020.
- [HomeObjects-3K](detect/homeobjects-3k.md): A dataset of annotated indoor scenes featuring 12 common household items, ideal for developing and testing computer vision models in smart home systems, robotics, and augmented reality.
- [KITTI](detect/kitti.md): A well-known autonomous driving dataset featuring stereo, LiDAR, and GPS/IMU inputs, used for 2D object detection in varied road scenes.
- [LVIS](detect/lvis.md): A large-scale object detection and instance segmentation dataset with 1,203 object categories.
- [Medical-pills](detect/medical-pills.md): A dataset containing labeled images of medical pills, designed to aid in tasks like pharmaceutical quality control, sorting, and ensuring compliance with industry standards.
- [Objects365](detect/objects365.md): A high-quality, large-scale dataset for object detection with 365 object categories and over 1.7 million annotated images.
- [Open Images V7](detect/open-images-v7.md): A large-scale Google dataset with 601 classes, 1.7M train images, and 42K validation images.
- [RF100](detect/roboflow-100.md): A diverse object detection benchmark with 100 datasets spanning seven imagery domains for comprehensive model evaluation.
- [Signature](detect/signature.md): A dataset featuring images of various documents with annotated signatures, supporting document verification and fraud detection research.
- [SKU-110K](detect/sku-110k.md): A dataset featuring dense object detection in retail environments with over 11K images and 1.7 million bounding boxes.
- [Songdo Vision](detect/songdo-vision.md): A dataset of 5,419 4K bird's-eye-view drone images with 274,190 vehicle boxes in 4 classes for high-altitude traffic monitoring.
- [TT100K](detect/tt100k.md): The Tsinghua-Tencent 100K traffic sign dataset with 16,817 street-view images across 221 sign categories.
- [Ultralytics Benchmark](detect/ultralytics-benchmark.md): A first-party benchmark suite of 37 curated detection datasets across medical, aerial, industrial, retail, and other domains, with a fixed protocol for measuring real-world model generalization.
- [VisDrone](detect/visdrone.md): A dataset containing object detection and multi-object tracking data from drone-captured imagery with over 10K images and video sequences.
- [VOC](detect/voc.md): The Pascal Visual Object Classes (VOC) dataset for object detection and segmentation with 20 object classes and over 21K images.
- [xView](detect/xview.md): A dataset for object detection in overhead imagery with 60 object categories and over 1 million annotated objects.

## [Instance Segmentation](segment/index.md)

Instance segmentation is a computer vision technique that involves identifying and localizing objects in an image at the pixel level. Unlike semantic segmentation which only classifies each pixel, [instance segmentation](https://www.ultralytics.com/glossary/instance-segmentation) distinguishes between different instances of the same class.

- [Carparts-seg](segment/carparts-seg.md): Purpose-built dataset for identifying vehicle parts, catering to design, manufacturing, and research needs. It serves for both object detection and segmentation tasks.
- [COCO](segment/coco.md): A large-scale dataset designed for object detection, segmentation, and captioning tasks with over 200K labeled images.
- [COCO8-seg](segment/coco8-seg.md): A smaller dataset for instance segmentation tasks, containing a subset of 8 COCO images with segmentation annotations.
- [COCO128-seg](segment/coco128-seg.md): A smaller dataset for instance segmentation tasks, containing a subset of 128 COCO images with segmentation annotations.
- [Crack-seg](segment/crack-seg.md): Specifically crafted dataset for detecting cracks on roads and walls, applicable for both object detection and segmentation tasks.
- [Package-seg](segment/package-seg.md): Tailored dataset for identifying packages in warehouses or industrial settings, suitable for both object detection and segmentation applications.

## [Semantic Segmentation](semantic/index.md)

[Semantic segmentation](https://www.ultralytics.com/glossary/semantic-segmentation) assigns a class label to every pixel in an image, producing dense scene maps for applications such as autonomous driving, scene parsing, and land-cover mapping.

- [Cityscapes](semantic/cityscapes.md): Urban street-scene semantic segmentation dataset with 19 train classes.
- [Cityscapes8](semantic/cityscapes8.md): A compact 8-image Cityscapes subset for quick semantic segmentation pipeline checks.
- [ADE20K](semantic/ade20k.md): Scene parsing dataset with 150 semantic classes.

## [Depth Estimation](depth/index.md)

Monocular [depth estimation](https://www.ultralytics.com/glossary/depth-estimation) predicts a per-pixel depth map in meters from a single RGB image, supporting 3D scene reconstruction, robot navigation, and AR/VR applications.

- [Depth8](depth/depth8.md): A compact 8-image SUN RGB-D subset for quick pipeline checks.
- [ARKitScenes](depth/arkitscenes.md): Real indoor RGB-D captured with Apple ARKit LiDAR, the largest real training source.
- [SUN RGB-D](depth/sunrgbd.md): Real indoor scenes captured with four different RGB-D sensors.
- [DIODE](depth/diode.md): Dense indoor and outdoor depth from a survey-grade laser scanner.
- [Hypersim](depth/hypersim.md): Photorealistic synthetic indoor scenes with perfect per-pixel depth.
- [TartanAir](depth/tartanair.md): Synthetic AirSim environments with dense depth to ~80 m.
- [Virtual KITTI 2](depth/vkitti2.md): Synthetic recreation of KITTI driving scenes with dense depth.
- [KITTI](depth/kitti.md): Real-world outdoor autonomous-driving scenes with Velodyne LiDAR depth, also the KITTI Eigen benchmark.
- [ImageNet (pseudo-labeled)](depth/imagenet-pseudo.md): ImageNet-1K images with Depth Anything 3 pseudo labels for distillation.
- [NYU Depth V2](depth/nyu-depth-v2.md): Standard indoor depth benchmark captured with a Microsoft Kinect v1.
- [ETH3D](depth/eth3d.md): High-precision indoor and outdoor laser-scanner benchmark.
- [Make3D](depth/make3d.md): Out-of-distribution outdoor campus benchmark.
- [iBims-1](depth/ibims-1.md): High-quality indoor benchmark for depth edges and planar surfaces.

## [Classification](classify/index.md)

[Image classification](https://www.ultralytics.com/glossary/image-classification) is a computer vision task that involves categorizing an image into one or more predefined classes or categories based on its visual content.

- [Caltech 101](classify/caltech101.md): A dataset containing images of 101 object categories for image classification tasks.
- [Caltech 256](classify/caltech256.md): An extended version of Caltech 101 with 256 object categories and more challenging images.
- [CIFAR-10](classify/cifar10.md): A dataset of 60K 32x32 color images in 10 classes, with 6K images per class.
- [CIFAR-100](classify/cifar100.md): An extended version of CIFAR-10 with 100 object categories and 600 images per class.
- [Fashion-MNIST](classify/fashion-mnist.md): A dataset consisting of 70,000 grayscale images of 10 fashion categories for image classification tasks.
- [ImageNet](classify/imagenet.md): The ImageNet-1k (ILSVRC-2012) image classification benchmark with 1,000 classes, 1.28 million training images, and 50,000 validation images.
- [ImageNet-10](classify/imagenet10.md): A smaller subset of ImageNet with 10 categories for faster experimentation and testing.
- [Imagenette](classify/imagenette.md): A smaller subset of ImageNet that contains 10 easily distinguishable classes for quicker training and testing.
- [Imagewoof](classify/imagewoof.md): A more challenging subset of ImageNet containing 10 dog breed categories for image classification tasks.
- [MNIST](classify/mnist.md): A dataset of 70,000 grayscale images of handwritten digits for image classification tasks.
- [MNIST160](classify/mnist.md): First 8 images of each digit (0-9) from both the MNIST train and test splits. Dataset contains 160 images total.

## [Pose Estimation](pose/index.md)

[Pose estimation](https://www.ultralytics.com/glossary/pose-estimation) is a technique used to determine the pose of an object relative to the camera or the world coordinate system. This involves identifying keypoints or joints on objects, particularly humans or animals.

- [COCO](pose/coco.md): A large-scale dataset with human pose annotations designed for pose estimation tasks.
- [COCO8-pose](pose/coco8-pose.md): A smaller dataset for pose estimation tasks, containing a subset of 8 COCO images with human pose annotations.
- [Dog-pose](pose/dog-pose.md): A comprehensive dataset featuring approximately 8,500 images focused on dogs, annotated with 24 keypoints per dog, tailored for pose estimation tasks.
- [Hand-Keypoints](pose/hand-keypoints.md): A dataset featuring over 26,000 images centered on human hands, annotated with 21 keypoints per hand, designed for pose estimation tasks.
- [Tiger-pose](pose/tiger-pose.md): A compact dataset consisting of 263 images focused on tigers, annotated with 12 keypoints per tiger for pose estimation tasks.

## [Oriented Bounding Boxes (OBB)](obb/index.md)

Oriented Bounding Boxes (OBB) is a method in computer vision for detecting angled objects in images using rotated bounding boxes, often applied to aerial and satellite imagery. Unlike traditional bounding boxes, OBB can better fit objects at various orientations.

- [DOTA-v2](obb/dota-v2.md): A popular OBB aerial imagery dataset with 1.7 million instances and 11,268 images.
- [DOTA8](obb/dota8.md): A smaller subset of the first 8 images from the DOTAv1 split set, 4 for training and 4 for validation, suitable for quick tests.
- [DOTA128](obb/dota128.md): A 128-image subset of DOTAv1 used for both training and validation, providing a good balance between size and diversity for testing OBB models.
- [Scene Text](obb/scene-text.md): A 65,325-image dataset combining COCO-Text and HierText with 1.29 million legible word polygons for scene-text OBB training.
- [Songdo Vision OBB](obb/songdo-vision-obb.md): The Songdo Vision drone images with 274,190 oriented vehicle boxes, for rotated vehicle detection in high-altitude traffic scenes.

## Contribute New Datasets

Contributing a new dataset involves several steps to ensure that it aligns well with the existing infrastructure. Below are the necessary steps:

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/yMR7BgwHQ3g?start=427"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> How to Contribute to Ultralytics Datasets
</p>

### Steps to Contribute a New Dataset

1. **Collect Images**: [Gather the images](https://academy.ultralytics.com/courses/dataset-readiness-for-yolo/collect-representative-data) that belong to the dataset. These could be collected from various sources, such as public databases or your own collection.
2. **Annotate Images**: [Annotate these images](../platform/data/annotation.md) with bounding boxes, segments, or keypoints, depending on the task.
3. **Export Annotations**: Convert these annotations into the YOLO `*.txt` file format which Ultralytics supports.
4. **Organize Dataset**: Arrange your dataset into the correct folder structure. You should have `images/` and `labels/` top-level directories, and within each, a `train/` and `val/` subdirectory.

    ```text
    dataset/
    ├── images/
    │   ├── train/
    │   └── val/
    └── labels/
        ├── train/
        └── val/
    ```

5. **Create a `data.yaml` File**: In your dataset's root directory, create a `data.yaml` file that describes the dataset, classes, and other necessary information.
6. **Optimize Images (Optional)**: If you want to reduce the size of the dataset for more efficient processing, you can optimize the images using the code below. This is not required, but recommended for smaller dataset sizes and faster download speeds.
7. **Zip Dataset**: Compress the entire dataset folder into a zip file.
8. **Document and PR**: Create a documentation page describing your dataset and how it fits into the existing framework. After that, submit a Pull Request (PR). Refer to [Ultralytics Contribution Guidelines](../help/contributing.md) for more details on how to submit a PR.

### Example Code to Optimize and Zip a Dataset

!!! example "Optimize and Zip a Dataset"

    === "Python"

        ```python
        from pathlib import Path

        from ultralytics.data.utils import compress_one_image
        from ultralytics.utils.downloads import zip_directory

        # Define dataset directory
        path = Path("path/to/dataset")

        # Optimize images in dataset (optional)
        for f in path.rglob("*.jpg"):
            compress_one_image(f)

        # Zip dataset into 'path/to/dataset.zip'
        zip_directory(path)
        ```

By following these steps, you can contribute a new dataset that integrates well with Ultralytics' existing structure.

## FAQ

### Do all YOLO datasets need a YAML file?

For [classification](classify/index.md), pass the dataset directory directly, or a detection dataset YAML if images have [several labels](classify/index.md#multi-label-datasets). For [object detection](detect/index.md), instance segmentation, semantic segmentation, depth estimation, pose estimation, and OBB, use the task’s dataset YAML to specify the splits and label format. [Tracking](track/index.md) can run on a video with pretrained weights.

### What datasets does Ultralytics support for object detection?

Ultralytics supports a wide variety of datasets for [object detection](https://www.ultralytics.com/glossary/object-detection), including:

- [COCO](detect/coco.md): A large-scale object detection, segmentation, and captioning dataset with 80 object categories.
- [LVIS](detect/lvis.md): An extensive dataset with 1,203 object categories, designed for more fine-grained object detection and segmentation.
- [Argoverse](detect/argoverse.md): A 2D autonomous driving object detection dataset (Argoverse-HD) with 54,446 urban road images across 8 classes.
- [VisDrone](detect/visdrone.md): A dataset with object detection and multi-object tracking data from drone-captured imagery.
- [SKU-110K](detect/sku-110k.md): Featuring dense object detection in retail environments with over 11K images.

These datasets support training robust [Ultralytics YOLO](../models/index.md) models for various object detection applications.

### How do I contribute a new dataset to Ultralytics?

Contributing a new dataset involves several steps:

1. **Collect Images**: Gather images from public databases or personal collections.
2. **Annotate Images**: Apply bounding boxes, segments, or keypoints, depending on the task.
3. **Export Annotations**: Convert annotations into the YOLO `*.txt` format.
4. **Organize Dataset**: Use the folder structure with `images/` and `labels/` directories, each containing `train/` and `val/` subdirectories.
5. **Create a `data.yaml` File**: Include dataset descriptions, classes, and other relevant information.
6. **Optimize Images (Optional)**: Reduce dataset size for efficiency.
7. **Zip Dataset**: Compress the dataset into a zip file.
8. **Document and PR**: Describe your dataset and submit a Pull Request following [Ultralytics Contribution Guidelines](../help/contributing.md).

Visit [Contribute New Datasets](#contribute-new-datasets) for a comprehensive guide.

### Why should I use Ultralytics Platform for my dataset?

[Ultralytics Platform](https://platform.ultralytics.com) offers [dataset management and analysis features](../platform/data/index.md), including:

- **Dataset Management**: Upload, organize, and manage your datasets in one place.
- **Immediate Training Integration**: Use uploaded datasets directly for model training without additional setup.
- **Visualization Tools**: Explore and visualize your dataset images and annotations.
- **Dataset Analysis**: Get insights into your dataset distribution and characteristics.

Datasets move straight from management to model training on the same platform.

### What are the unique features of Ultralytics YOLO models for computer vision?

Ultralytics YOLO models provide several unique features for computer vision tasks:

- **Real-time Performance**: High-speed inference and training capabilities for time-sensitive applications.
- **Versatility**: Support for detection, instance segmentation, semantic segmentation, depth estimation, classification, pose estimation, and oriented bounding box (OBB) tasks in a unified framework.
- **Pretrained Models**: Access to high-performing, [pretrained models](../models/yolo26.md) for various applications, reducing training time.
- **Extensive Community Support**: Active community and comprehensive documentation for troubleshooting and development.
- **Easy Integration**: Simple API for integrating with existing projects and workflows.

### How can I optimize and zip a dataset using Ultralytics tools?

To [optimize and zip a dataset](#example-code-to-optimize-and-zip-a-dataset) using Ultralytics tools, follow this example code:

!!! example "Optimize and Zip a Dataset"

    === "Python"

        ```python
        from pathlib import Path

        from ultralytics.data.utils import compress_one_image
        from ultralytics.utils.downloads import zip_directory

        # Define dataset directory
        path = Path("path/to/dataset")

        # Optimize images in dataset (optional)
        for f in path.rglob("*.jpg"):
            compress_one_image(f)

        # Zip dataset into 'path/to/dataset.zip'
        zip_directory(path)
        ```

This process helps reduce dataset size for more efficient storage and faster download speeds.

### Can I use these datasets commercially?

Commercial use depends on the dataset. Check the dataset's documentation and the original source for applicable terms. If the terms are unclear, ask the dataset provider before commercial use. The dataset's terms are separate from the license of the Ultralytics YOLO models you train on it, which are AGPL-3.0 by default. If you use those models in a project you keep closed-source, you need an Ultralytics Enterprise License. This applies unless you hold rights to use Ultralytics YOLO under a separate agreement with Ultralytics or one of its authorized licensees. The AGPL-3.0 route means open-sourcing your entire project under AGPL-3.0. The [license checker for your trained model](https://www.ultralytics.com/license#license-qualification-survey) recommends a license for your use case in a few questions.
