---
title: "YOLO Modes for Training, Inference and Export"
comments: true
description: Ultralytics YOLO26 modes for training, validation, prediction, export, tracking, and benchmarking, with what each mode does and Python and CLI examples.
keywords: Ultralytics, YOLO26, machine learning, model training, validation, prediction, export, tracking, benchmarking, object detection
---

# Ultralytics YOLO26 Modes

## Introduction

A **mode** tells YOLO what to do. The [task](../tasks/index.md) determines the output. For example, use `predict` with a detection model for boxes or a segmentation model for masks.

### Modes at a Glance

<div class="grid cards" markdown>

- [Predict](predict.md)

    Run a model on images, video, or a live stream.

- [Train](train.md)

    Fine-tune a checkpoint on labeled examples.

- [Val](val.md)

    Measure accuracy on a held-out dataset.

- [Track](track.md)

    Follow individual objects across video frames.

- [Export](export.md)

    Convert weights for your target runtime.

- [Benchmark](benchmark.md)

    Compare speed and accuracy across formats.

</div>

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/j8uQc0qB91s?si=dhnGKgqvs7nPgeaM"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> Ultralytics Modes Tutorial: Train, Validate, Predict, Export & Benchmark.
</p>

## Train

Start with pretrained weights and a [dataset YAML](../datasets/detect/index.md). Run a short [training session](https://academy.ultralytics.com/courses/train-your-first-yolo) on COCO8 to check your setup before switching to your data.

```bash
yolo train model=yolo26n.pt data=coco8.yaml epochs=1
```

[Train Examples](train.md){ .md-button }

## Val

Use the same class mapping and validation split for every model you compare. For detection, review [mean average precision](https://www.ultralytics.com/glossary/mean-average-precision-map) and per-class scores to spot classes the model misses.

[Val Examples](val.md){ .md-button }

## Predict

After [installation](../quickstart.md), try this image. The CLI prints the directory containing the annotated result.

```bash
yolo predict model=yolo26n.pt source=https://ultralytics.com/images/bus.jpg
```

[Predict Examples](predict.md){ .md-button }

## Export

Choose a runtime first. For example, `yolo export model=yolo26n.pt format=onnx` creates an ONNX file. Check its predictions on representative inputs before shipping.

[Export Examples](export.md){ .md-button }

## Track

Use `yolo track model=yolo26n.pt source=video.mp4` with your own video. The tracker associates detections between frames and assigns each track an ID.

[Track Examples](track.md){ .md-button }

## Benchmark

Run on the device you plan to deploy to. Compare model size, inference time, and task metrics such as detection mAP at the same image size.

[Benchmark Examples](benchmark.md){ .md-button }

## FAQ

### Can I use the same checkpoint in different modes?

Yes. Use `best.pt` from a training run to [validate](val.md), [predict](predict.md), or [export](export.md). To [resume an interrupted run](train.md#resuming-interrupted-trainings), load `last.pt` with `resume=True`.

### How do I train a custom object detection model with Ultralytics YOLO26?

Training a custom object detection model with Ultralytics YOLO26 involves using the train mode. You need a dataset formatted in [YOLO format](../datasets/detect/index.md#ultralytics-yolo-format), containing images and corresponding annotation files. Use the following command to start the training process:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a pretrained YOLO model (you can choose n, s, m, l, or x versions)
        model = YOLO("yolo26n.pt")

        # Start training on your custom dataset
        model.train(data="path/to/dataset.yaml", epochs=100, imgsz=640)
        ```

    === "CLI"

        ```bash
        # Train a YOLO model from the command line
        yolo detect train data=path/to/dataset.yaml model=yolo26n.pt epochs=100 imgsz=640
        ```

For more detailed instructions, you can refer to the [Ultralytics Train Guide](../modes/train.md).

### What metrics does Ultralytics YOLO26 use to validate the model's performance?

Ultralytics YOLO26 uses various metrics during the validation process to assess model performance. These include:

- **mAP (mean Average Precision)**: This evaluates the accuracy of object detection.
- **[IoU (Intersection over Union)](https://www.ultralytics.com/glossary/intersection-over-union-iou)**: Measures the overlap between predicted and ground truth bounding boxes.
- **[Precision](https://www.ultralytics.com/glossary/precision) and [Recall](https://www.ultralytics.com/glossary/recall)**: Precision measures the ratio of true positive detections to the total detected positives, while recall measures the ratio of true positive detections to the total actual positives.

You can run the following command to start the validation:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a pretrained or custom YOLO model
        model = YOLO("yolo26n.pt")

        # Run validation on your dataset
        model.val(data="path/to/validation.yaml")
        ```

    === "CLI"

        ```bash
        # Validate a YOLO model from the command line
        yolo val model=yolo26n.pt data=path/to/validation.yaml
        ```

Refer to the [Validation Guide](../modes/val.md) for further details.

### How can I export my YOLO26 model for deployment?

Ultralytics YOLO26 offers export functionality to convert your trained model into various deployment formats such as ONNX, TensorRT, CoreML, and more. Use the following example to export your model:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load your trained YOLO model
        model = YOLO("yolo26n.pt")

        # Export the model to ONNX format (you can specify other formats as needed)
        model.export(format="onnx")
        ```

    === "CLI"

        ```bash
        # Export a YOLO model to ONNX format from the command line
        yolo export model=yolo26n.pt format=onnx
        ```

Detailed steps for each export format can be found in the [Export Guide](../modes/export.md).

### What is the purpose of the benchmark mode in Ultralytics YOLO26?

Benchmark mode in Ultralytics YOLO26 is used to analyze the speed and [accuracy](https://www.ultralytics.com/glossary/accuracy) of various export formats such as ONNX, TensorRT, and OpenVINO. It provides metrics like model size, mAP<sub>50-95</sub> for object detection, and inference time across different hardware setups, helping you choose the most suitable format for your deployment needs.

!!! example

    === "Python"

        ```python
        from ultralytics.utils.benchmarks import benchmark

        # Run benchmark on GPU (device 0)
        # You can adjust parameters like model, dataset, image size, and precision as needed
        benchmark(model="yolo26n.pt", data="coco8.yaml", imgsz=640, device=0)
        ```

    === "CLI"

        ```bash
        # Benchmark a YOLO model from the command line
        # Adjust parameters as needed for your specific use case
        yolo benchmark model=yolo26n.pt data='coco8.yaml' imgsz=640 device=0
        ```

For more details, refer to the [Benchmark Guide](../modes/benchmark.md).

### How can I perform real-time object tracking using Ultralytics YOLO26?

Real-time object tracking can be achieved using the track mode in Ultralytics YOLO26. This mode extends object detection capabilities to track objects across video frames or live feeds. Use the following example to enable tracking:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a pretrained YOLO model
        model = YOLO("yolo26n.pt")

        # Start tracking objects in a video
        # You can also use live video streams or webcam input
        model.track(source="path/to/video.mp4")
        ```

    === "CLI"

        ```bash
        # Perform object tracking on a video from the command line
        # You can specify different sources like webcam (0) or RTSP streams
        yolo track model=yolo26n.pt source=path/to/video.mp4
        ```

For in-depth instructions, visit the [Track Guide](../modes/track.md).
