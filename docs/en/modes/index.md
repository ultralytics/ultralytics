---
title: YOLO Modes in Python and the CLI
comments: true
description: Choose between train, val, predict, export, track, and benchmark. Run YOLO26 on a sample image, fine-tune on COCO8, and validate your saved checkpoint.
keywords: Ultralytics, YOLO26, machine learning, model training, validation, prediction, export, tracking, benchmarking, object detection
---

# Ultralytics YOLO26 Modes

A **mode** is an operation you run on a model. Start with [Predict](predict.md) if you have an image and want to see results. The model determines the [task](../tasks/index.md), such as detection or segmentation.

## Choose a mode

<div class="grid cards" markdown>

- [Train](train.md)

    Teach a model new classes using labeled data. Save the learned weights.

- [Val](val.md)

    Measure accuracy on labeled examples held out of training. Find classes the model misses.

- [Predict](predict.md)

    Run inference on an image, video, or stream. Get predictions for each frame.

- [Export](export.md)

    Convert a checkpoint to a format your target runtime can load, such as ONNX.

- [Track](track.md)

    Follow objects through video. Get an ID for each track across frames.

- [Benchmark](benchmark.md)

    Compare inference time, accuracy, and file size across formats on your hardware.

</div>

[![Ultralytics Platform lifecycle: annotate with SAM smart annotation, train on cloud GPUs, and deploy across global regions, with integration partner logos](https://github.com/ultralytics/assets/raw/main/yolov8/banner-integrations.png)](https://platform.ultralytics.com)

## Run your first prediction

[Install Ultralytics](../quickstart.md), then run the pretrained YOLO26 nano detector. The weights and image download automatically. The [YOLO27 examples](../models/yolo27.md#usage-examples) are for use after release.

=== "CLI"

    ```bash
    yolo predict model=yolo26n.pt source=https://ultralytics.com/images/bus.jpg
    ```

=== "Python"

    ```python
    from ultralytics import YOLO

    model = YOLO("yolo26n.pt")
    results = model.predict("https://ultralytics.com/images/bus.jpg", save=True)
    ```

Open the annotated image in the directory printed by the command. In Python, `results[0].boxes.xyxy` gives the corners in pixels. Match each row with its class ID in `boxes.cls` and score in `boxes.conf`.

## Follow objects across frames

[Track](track.md) uses [Ultralytics Tracker](https://arxiv.org/abs/2612.14102) by default to assign the same ID to detections of an object across frames. Try this short video. In Python, `stream=True` yields one frame at a time.

=== "CLI"

    ```bash
    yolo track model=yolo26n.pt source=https://ultralytics.com/assets/solutions_ci_demo.mp4
    ```

=== "Python"

    ```python
    from ultralytics import YOLO

    model = YOLO("yolo26n.pt")
    video = "https://ultralytics.com/assets/solutions_ci_demo.mp4"
    for result in model.track(video, stream=True):
        if result.boxes.id is not None:
            print(result.boxes.id.int().tolist())
    ```

The same ID can appear in many frames. Count unique IDs to count tracks within a clip. An object that leaves and reappears may receive a new ID. For a fixed [security camera](https://www.ultralytics.com/blog/shattering-the-surveillance-status-quo-with-vision-ai) or a moving [vehicle camera](https://www.ultralytics.com/solutions/computer-vision-in-automotive), check how often IDs change after an occlusion. For counting crossings, see [Object Counting](../guides/object-counting.md).

<p align="center">
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/j8uQc0qB91s?si=dhnGKgqvs7nPgeaM"
    title="Ultralytics YOLO modes tutorial" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> Train, validate, predict, export, and benchmark Ultralytics YOLO models.
</p>

## Train and validate a detector

The [Academy training course](https://academy.ultralytics.com/courses/train-your-first-yolo) walks through dataset preparation, training, and validation. For a shorter example, follow the [workflow from training to export](https://www.ultralytics.com/blog/how-to-train-validate-predict-export-benchmark-with-ultralytics-yolo-models).

Use [COCO8](../datasets/detect/coco8.md) to check the workflow with four training images and four validation images. One epoch is enough to test the setup. For your own images, prepare [YOLO detection labels](../datasets/detect/index.md#ultralytics-yolo-format). Use a larger dataset to judge [accuracy](https://www.ultralytics.com/glossary/accuracy).

=== "CLI"

    ```bash
    yolo train model=yolo26n.pt data=coco8.yaml epochs=1
    ```

    Copy the path to `best.pt` from the training output. This example uses the default path for a first run.

    ```bash
    yolo val model=runs/detect/train/weights/best.pt data=coco8.yaml
    ```

=== "Python"

    ```python
    from ultralytics import YOLO

    if __name__ == "__main__":
        model = YOLO("yolo26n.pt")
        model.train(data="coco8.yaml", epochs=1)
        metrics = model.val(data="coco8.yaml")
        print(metrics.box.map)
    ```

Training validates the model by default. For detection, `metrics.box.map` reports [mean average precision](https://www.ultralytics.com/glossary/mean-average-precision-map) across [IoU](https://www.ultralytics.com/glossary/intersection-over-union-iou) thresholds from 0.50 to 0.95. [Check precision and recall](../guides/yolo-performance-metrics.md) to distinguish false alarms from missed objects. Run [Val](val.md) separately to evaluate a saved checkpoint on another split or compare two models under the same settings.

## Prepare for deployment

If you know the target runtime, [export](export.md) to the format it accepts, such as [OpenVINO](../integrations/openvino.md) for an Intel CPU. If you are still choosing, [benchmark](benchmark.md) on the device that will run inference. These examples use pretrained weights so you can try them independently. Substitute your own `best.pt` and dataset for a deployment decision.

=== "CLI"

    ```bash
    yolo export model=yolo26n.pt format=onnx
    yolo benchmark model=yolo26n.pt data=coco8.yaml format=onnx
    ```

=== "Python"

    ```python
    from ultralytics import YOLO

    model = YOLO("yolo26n.pt")
    model.export(format="onnx")
    model.benchmark(data="coco8.yaml", format="onnx")
    ```

An export produces a model file. Benchmarking checks how an exported model runs. Compare the ONNX row with a PyTorch run at the same image size, batch size, and precision. If accuracy drops, compare [input shapes and preprocessing](export.md#why-do-exported-model-predictions-differ-from-pytorch-on-non-square-images) before changing the model.

## FAQ

### Do I need to train before I can predict?

No. A pretrained detector already recognizes the [COCO classes](../datasets/detect/coco.md). [Fine-tune a model](train.md) when you need different classes or better performance on your own images.

### When should I use Val instead of Benchmark?

Use [Val](val.md) to study prediction quality, including per-class [precision](https://www.ultralytics.com/glossary/precision) and [recall](https://www.ultralytics.com/glossary/recall) for detection. Use [Benchmark](benchmark.md) to compare deployment formats on the same data and hardware.

### Should I use best.pt or last.pt?

Use `best.pt` for inference, validation, or export. To [resume an interrupted training run](train.md#resuming-interrupted-trainings), load `last.pt` and set `resume=True`.

### How do I switch from Predict to Track?

For a webcam, run `yolo track model=yolo26n.pt source=0 show=True`. In Python, use `model.track(source=0, stream=True)` and iterate over the results. For a sequence of individual frames, [persist tracks](../datasets/track/index.md#persisting-tracks-between-frames) between calls.
