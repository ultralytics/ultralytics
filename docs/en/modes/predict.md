---
title: "YOLO Inference on Images, Video and Live Streams"
comments: true
description: Run Ultralytics YOLO26 inference on images, videos, streams, and webcams with predict mode, and learn its sources, arguments, Results objects, and plotting.
keywords: Ultralytics, YOLO26, model prediction, inference, predict mode, real-time inference, computer vision, machine learning, streaming, Results object
---

# Model Prediction with Ultralytics YOLO

## Introduction

Run a pretrained YOLO detector from the [CLI](../quickstart.md#use-ultralytics-with-cli). The command downloads the model and image, then prints where it saved the annotated image. Use the released YOLO26 weights for this example. The [YOLO27 prediction example](../models/yolo27.md#usage-examples) is a preview.

```bash
yolo predict model=yolo26n.pt source=https://ultralytics.com/images/bus.jpg
```

Replace the URL with a [video, webcam, or stream](#inference-sources). In Python, [read the results](#working-with-results) directly or set [inference arguments](#inference-arguments) such as `conf` and `imgsz`.

## Read predictions in Python

Use a list for a small batch. For video or a large directory, set `stream=True` and process each [Results object](#working-with-results) as it arrives. Collecting the generator into a list keeps all frames in memory again.

=== "Image"

    ```python
    from ultralytics import YOLO

    model = YOLO("yolo26n.pt")
    result = model("https://ultralytics.com/images/bus.jpg")[0]
    for cls, score in zip(result.boxes.cls, result.boxes.conf):
        print(result.names[int(cls)], float(score))
    ```

=== "Video"

    ```python
    from ultralytics import YOLO

    model = YOLO("yolo26n.pt")
    video = "https://ultralytics.com/assets/solutions_ci_demo.mp4"
    for frame, result in enumerate(model(video, stream=True)):
        print(frame, len(result.boxes))
    ```

From Ultralytics 8.4.268, you can read two videos in turn with `zip(model(left, stream=True), model(right, stream=True))`. You can also pair a prediction with [tracking](track.md#multithreaded-tracking). Each open stream needs its own copy of the weights. Process the videos one at a time to reuse the same predictor, and call `.close()` on any generator you keep after stopping early.

For [batch inference](https://www.ultralytics.com/blog/using-ultralytics-yolo11-to-run-batch-inferences), pass a list of images and iterate over the results in input order. For a hosted API, see [Platform endpoints](../platform/deploy/endpoints.md).

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/bEkPBwqrIkg"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> Extract Bounding Boxes, Masks, Keypoints, OBB, Depth & More with Ultralytics YOLO26 in Python 🚀
</p>

## Real-world Applications

|                                                                       Manufacturing                                                                        |                                                                         Sports                                                                         |                                                                       Safety                                                                       |
| :--------------------------------------------------------------------------------------------------------------------------------------------------------: | :----------------------------------------------------------------------------------------------------------------------------------------------------: | :------------------------------------------------------------------------------------------------------------------------------------------------: |
| <video src="https://cdn.ul.run/v/8d51dbecda9c18cb76881aecc63869de.mp4" autoplay loop muted playsinline aria-label="Vehicle Spare Parts Detection"></video> | <video src="https://cdn.ul.run/v/592d7c8102fbf2ea8fa76560a757d476.mp4" autoplay loop muted playsinline aria-label="Football Player Detection"></video> | <video src="https://cdn.ul.run/v/3257bdeaf9a10c56220491608c1582f0.mp4" autoplay loop muted playsinline aria-label="People Fall Detection"></video> |
|                                                               Vehicle Spare Parts Detection                                                                |                                                               Football Player Detection                                                                |                                                               People Fall Detection                                                                |

To test images without writing code, open the [Predict tab in Ultralytics Platform](../platform/deploy/inference.md). Adjust the confidence threshold and compare the boxes with the per-class scores.

[![Ultralytics Platform showing fruit and vegetable detections with the confidence of each one and the inference time](https://cdn.ul.run/i/platform-model-predict-tab-with-detections-overlay.avif)](https://platform.ultralytics.com)

## Inference Sources

Predict reads images only from `source`; `data` and `split` choose images for [validation](val.md), not here. To predict on one split of a dataset, pass its image directory, for example `source=path/to/dataset/images/test`. The table marks sources that load step by step with ✅. Use `stream=True` to iterate over them without retaining every result.

| Source                                                | Example                                    | Type            | Notes                                                                                          |
| ----------------------------------------------------- | ------------------------------------------ | --------------- | ---------------------------------------------------------------------------------------------- |
| image                                                 | `'image.jpg'`                              | `str` or `Path` | Single image file.                                                                             |
| URL                                                   | `'https://ultralytics.com/images/bus.jpg'` | `str`           | URL to an image, PDF, or video file.                                                           |
| screenshot ✅                                         | `'screen'`                                 | `str`           | Capture the screen continuously until stopped.                                                 |
| PIL                                                   | `Image.open('image.jpg')`                  | `PIL.Image`     | HWC format with RGB channels. Open raw image bytes with `Image.open(io.BytesIO(data))`.        |
| [OpenCV](https://www.ultralytics.com/glossary/opencv) | `cv2.imread('image.jpg')`                  | `np.ndarray`    | HWC format with BGR channels `uint8 (0-255)`.                                                  |
| NumPy                                                 | `np.zeros((640, 1280, 3), dtype=np.uint8)` | `np.ndarray`    | HWC format with BGR channels `uint8 (0-255)`.                                                  |
| torch                                                 | `torch.zeros(16,3,320,640)`                | `torch.Tensor`  | BCHW format with RGB channels `float32 (0.0-1.0)`.                                             |
| list                                                  | `['image1.jpg', 'image2.jpg']`             | `list`          | Images run as one batch: paths, URLs, PIL, or arrays. PDFs, videos, and directories fail.      |
| CSV                                                   | `'sources.csv'`                            | `str` or `Path` | CSV or TXT file with local paths, not links, to images, PDFs, videos, or directories.          |
| PDF ✅                                                | `'document.pdf'`                           | `str` or `Path` | [PDF file](#documents) from Ultralytics 8.4.253, one result per page.                          |
| video ✅                                              | `'video.mp4'`                              | `str` or `Path` | Video file in formats like MP4, AVI, etc.                                                      |
| directory ✅                                          | `'path/'`                                  | `str` or `Path` | Path to a directory containing images or videos. PDFs in it are skipped.                       |
| glob ✅                                               | `'path/*.jpg'`                             | `str`           | Glob pattern to match multiple files. Use the `*` character as a wildcard.                     |
| YouTube ✅                                            | `'https://youtu.be/LNwODJXcvt4'`           | `str`           | URL to a YouTube video.                                                                        |
| stream ✅                                             | `'rtsp://example.com/media.mp4'`           | `str`           | URL for streaming protocols such as RTSP, RTSPS, RTMP, RTMPS, TCP, UDP, RTP, or an IP address. |
| multi-stream ✅                                       | `'list.streams'`                           | `str` or `Path` | `*.streams` text file with one stream URL per row, i.e., 8 streams will run at batch-size 8.   |
| webcam ✅                                             | `0`                                        | `int`           | Index of the connected camera device to run inference on.                                      |

Below are code examples for using each source type:

!!! example "Prediction sources"

    === "image"

        [Run inference on an image file](https://academy.ultralytics.com/courses/train-your-first-yolo/predict-on-image).
        ```python
        from ultralytics import YOLO

        # Load a pretrained YOLO26n model
        model = YOLO("yolo26n.pt")

        # Define path to the image file
        source = "path/to/image.jpg"

        # Run inference on the source
        results = model(source)  # list of Results objects
        ```

    === "screenshot"

        Run inference on the screen. This source captures continuously until stopped, so use `stream=True` to get a generator of results.
        ```python
        from ultralytics import YOLO

        # Load a pretrained YOLO26n model
        model = YOLO("yolo26n.pt")

        # Define the screen as source
        source = "screen"

        # Run inference on the source
        results = model(source, stream=True)  # generator of Results objects
        ```

    === "URL"

        Run inference on an image or video hosted remotely via URL.
        ```python
        from ultralytics import YOLO

        # Load a pretrained YOLO26n model
        model = YOLO("yolo26n.pt")

        # Define remote image or video URL
        source = "https://ultralytics.com/images/bus.jpg"

        # Run inference on the source
        results = model(source)  # list of Results objects
        ```

    === "PIL"

        Run inference on an image opened with Python Imaging Library (PIL).
        ```python
        from PIL import Image

        from ultralytics import YOLO

        # Load a pretrained YOLO26n model
        model = YOLO("yolo26n.pt")

        # Open an image using PIL
        source = Image.open("path/to/image.jpg")

        # Run inference on the source
        results = model(source)  # list of Results objects
        ```

    === "OpenCV"

        Run inference on an image read with OpenCV.
        ```python
        import cv2

        from ultralytics import YOLO

        # Load a pretrained YOLO26n model
        model = YOLO("yolo26n.pt")

        # Read an image using OpenCV
        source = cv2.imread("path/to/image.jpg")

        # Run inference on the source
        results = model(source)  # list of Results objects
        ```

    === "NumPy"

        Run inference on an image represented as a NumPy array.
        ```python
        import numpy as np

        from ultralytics import YOLO

        # Load a pretrained YOLO26n model
        model = YOLO("yolo26n.pt")

        # Create a random numpy array of HWC shape (640, 640, 3) with values in range [0, 255] and type uint8
        source = np.random.randint(low=0, high=255, size=(640, 640, 3), dtype="uint8")

        # Run inference on the source
        results = model(source)  # list of Results objects
        ```

    === "torch"

        Run inference on an image represented as a [PyTorch](https://www.ultralytics.com/glossary/pytorch) tensor.
        ```python
        import torch

        from ultralytics import YOLO

        # Load a pretrained YOLO26n model
        model = YOLO("yolo26n.pt")

        # Create a random torch tensor of BCHW shape (1, 3, 640, 640) with values in range [0, 1] and type float32
        source = torch.rand(1, 3, 640, 640, dtype=torch.float32)

        # Run inference on the source
        results = model(source)  # list of Results objects
        ```

    === "CSV"

        Run inference on a collection of images, videos, and directories listed in a CSV file.
        ```python
        from ultralytics import YOLO

        # Load a pretrained YOLO26n model
        model = YOLO("yolo26n.pt")

        # Define a path to a CSV file with images, videos and directories
        source = "path/to/file.csv"

        # Run inference on the source
        results = model(source)  # list of Results objects
        ```

    === "video"

        Run inference on a video file. By using `stream=True`, you can create a generator of Results objects to reduce memory usage.
        ```python
        from ultralytics import YOLO

        # Load a pretrained YOLO26n model
        model = YOLO("yolo26n.pt")

        # Define path to video file
        source = "path/to/video.mp4"

        # Run inference on the source
        results = model(source, stream=True)  # generator of Results objects
        ```

    === "directory"

        Run inference on all images and videos in a directory. To include assets in subdirectories, use a glob pattern such as `path/to/dir/**/*`.
        ```python
        from ultralytics import YOLO

        # Load a pretrained YOLO26n model
        model = YOLO("yolo26n.pt")

        # Define path to directory containing images and videos for inference
        source = "path/to/dir"

        # Run inference on the source
        results = model(source, stream=True)  # generator of Results objects
        ```

    === "glob"

        Run inference on all images and videos that match a glob expression with `*` characters.
        ```python
        from ultralytics import YOLO

        # Load a pretrained YOLO26n model
        model = YOLO("yolo26n.pt")

        # Define a glob search for all JPG files in a directory
        source = "path/to/dir/*.jpg"

        # OR define a recursive glob search for all JPG files including subdirectories
        source = "path/to/dir/**/*.jpg"

        # Run inference on the source
        results = model(source, stream=True)  # generator of Results objects
        ```

    === "YouTube"

        Run inference on a YouTube video. By using `stream=True`, you can create a generator of Results objects to reduce memory usage for long videos.
        ```python
        from ultralytics import YOLO

        # Load a pretrained YOLO26n model
        model = YOLO("yolo26n.pt")

        # Define source as YouTube video URL
        source = "https://youtu.be/LNwODJXcvt4"

        # Run inference on the source
        results = model(source, stream=True)  # generator of Results objects
        ```

    === "Stream"

        Use the stream mode to run inference on live video streams using RTSP, RTSPS, RTMP, RTMPS, TCP, UDP, RTP, or IP address protocols. If a single stream is provided, the model runs inference with a [batch size](https://www.ultralytics.com/glossary/batch-size) of 1. For multiple streams, a `.streams` text file can be used to perform batched inference, where the batch size is determined by the number of streams provided (e.g., batch-size 8 for 8 streams).

        ```python
        from ultralytics import YOLO

        # Load a pretrained YOLO26n model
        model = YOLO("yolo26n.pt")

        # Single stream with batch-size 1 inference
        source = "rtsp://example.com/media.mp4"  # RTSP, RTSPS, RTMP, RTMPS, TCP, UDP, RTP, or IP streaming address

        # Run inference on the source
        results = model(source, stream=True)  # generator of Results objects
        ```

        For single stream usage, the batch size is set to 1 by default, allowing efficient real-time processing of the video feed.

    === "Multi-Stream"

        To handle multiple video streams simultaneously, use a `.streams` text file containing one source per line. The model will run batched inference where the batch size equals the number of streams. This setup enables efficient processing of multiple feeds concurrently.

        ```python
        from ultralytics import YOLO

        # Load a pretrained YOLO26n model
        model = YOLO("yolo26n.pt")

        # Multiple streams with batched inference (e.g., batch-size 8 for 8 streams)
        source = "path/to/list.streams"  # *.streams text file with one streaming address per line

        # Run inference on the source
        results = model(source, stream=True)  # generator of Results objects
        ```

        Example `.streams` text file:

        ```text
        rtsp://example.com/media1.mp4
        rtsp://example.com/media2.mp4
        rtmp://example2.com/live
        tcp://192.168.1.100:554
        ...
        ```

        Each row in the file represents a streaming source, allowing you to monitor and perform inference on several video streams at once.

    === "Webcam"

        You can run inference on a connected camera device by passing the index of that particular camera to `source`.

        ```python
        from ultralytics import YOLO

        # Load a pretrained YOLO26n model
        model = YOLO("yolo26n.pt")

        # Run inference on the source
        results = model(source=0, stream=True)  # generator of Results objects
        ```

!!! note "When a live camera drops"

    From Ultralytics 8.4.266, a live stream or webcam that stops responding is reopened automatically. While other cameras are live, blank frames stand in for the lost one, so they can appear in saved video, and its [tracks](track.md) age as if nothing were detected. A single camera, or a batch with every camera down, waits for a real frame instead. After ten consecutive failed attempts on one camera, inference ends for every stream in the batch, so restart it from your own code if it must keep running.

## Inference Arguments

`model.predict()` accepts multiple arguments that can be passed at inference time to override defaults:

### Fixed shape vs minimum rectangle (`rect`)

By default, predict uses **`rect=True`**, which enables **minimum-rectangle** padding when possible. The image is scaled to fit inside `imgsz` and padded only to the nearest stride multiple, so the final tensor may be **smaller** than `imgsz`. Minimum-rectangle padding is only used when **all images in the batch have the same shape** and the backend supports it (PyTorch `.pt`, or a dynamic-shape export such as dynamic ONNX). Otherwise, images are padded to the **full** `imgsz` target. Depth and RT-DETR models ignore `rect` and stretch every image to the full `imgsz` without padding.

Use **`rect=False`** to always use the full `imgsz` target. This is recommended when you need a fixed input size to match exported models (ONNX, TensorRT, etc.).

**Integer vs tuple `imgsz`**

- An **integer** `imgsz=640` becomes a square target `(640, 640)` after stride rounding.
- A **tuple** `imgsz=(384, 672)` sets a rectangular target. With `rect=True`, the actual tensor can be smaller than this target.

**Training vs predict/export**

Training accepts only a single integer `imgsz` (a `[h, w]` list is coerced to the largest value). Predict and export accept either an integer or a `(height, width)` tuple.

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a pretrained YOLO26n model
        model = YOLO("yolo26n.pt")

        # Run inference on 'bus.jpg' with arguments
        model.predict("https://ultralytics.com/images/bus.jpg", save=True, imgsz=320, conf=0.25)
        ```

    === "CLI"

        ```bash
        # Run inference on 'bus.jpg'
        yolo predict model=yolo26n.pt source='https://ultralytics.com/images/bus.jpg'
        ```

Inference arguments:

{% include "macros/predict-args.md" %}

Visualization arguments:

{% from "macros/visualization-args.md" import param_table %}
{{ param_table() }}

## Inference Devices

`device` takes PyTorch device names for every model format, so the same value selects the same hardware whether you run a `.pt` checkpoint or an exported model. Leave it unset to use the best available device. Each runtime maps the name onto its own hardware, and [validation](val.md) and [benchmarking](benchmark.md) take the same values:

| Format                                                       | unset              | `cpu`      | `0` or `cuda:0`                       | `mps`     | `xpu`                                   | `npu`                                 |
| ------------------------------------------------------------ | ------------------ | ---------- | ------------------------------------- | --------- | --------------------------------------- | ------------------------------------- |
| PyTorch `.pt`, [TorchScript](../integrations/torchscript.md) | CUDA GPU, else CPU | CPU        | NVIDIA GPU                            | Apple GPU | Intel GPU                               | Huawei Ascend NPU                     |
| [ExportedProgram](../integrations/pt2.md)                    | CUDA GPU, else CPU | CPU        | NVIDIA GPU                            | Apple GPU | Intel GPU                               | Huawei Ascend NPU                     |
| [ONNX](../integrations/onnx.md)                              | CUDA GPU, else CPU | CPU        | NVIDIA GPU (CUDA), AMD GPU (MIGraphX) | Core ML   | -                                       | -                                     |
| [TensorRT](../integrations/tensorrt.md)                      | NVIDIA GPU         | NVIDIA GPU | NVIDIA GPU                            | -         | -                                       | -                                     |
| [OpenVINO](../integrations/openvino.md)                      | OpenVINO AUTO      | Intel CPU  | -                                     | -         | Intel GPU (`xpu:1` is OpenVINO `GPU.1`) | Intel NPU                             |
| [LiteRT](../integrations/litert.md)                          | CPU                | CPU        | -                                     | -         | Intel GPU through the OpenVINO plugin   | Intel NPU through the OpenVINO plugin |
| [PaddlePaddle](../integrations/paddlepaddle.md)              | CUDA GPU, else CPU | CPU        | NVIDIA GPU                            | -         | -                                       | -                                     |

`-` means the runtime has no backend for that device. TorchScript exports of YOLO26 and YOLO11 fail on `mps` at the first prediction, see [TorchScript limitations](../integrations/torchscript.md#limitations-and-troubleshooting). ONNX, TensorRT and PaddlePaddle check the name with PyTorch first, so they reject a device PyTorch cannot see and otherwise run on their default hardware. OpenVINO warns and falls back to AUTO when a requested Intel device is missing, and the LiteRT Intel plugin falls back to CPU. Other formats choose their own hardware: [CoreML](../integrations/coreml.md) runs on the Apple Neural Engine and CPU, [Edge TPU](../integrations/edge-tpu.md) takes `tpu:0`, [NCNN](../integrations/ncnn.md) takes `vulkan:0` for its Vulkan GPU path, and the remaining formats run on their target's CPU or accelerator. The older `intel:cpu`, `intel:gpu` and `intel:npu` names still work as deprecated aliases for `cpu`, `xpu` and `npu`.

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n_openvino_model/")
        results = model("https://ultralytics.com/images/bus.jpg", device="npu")  # Intel NPU
        ```

    === "CLI"

        ```bash
        yolo predict model=yolo26n_openvino_model/ source='https://ultralytics.com/images/bus.jpg' device=npu
        ```

## Image and Video Formats

YOLO26 supports various image and video formats, as specified in [ultralytics/data/utils.py](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/data/utils.py). See the tables below for the valid suffixes and example predict commands.

### Images

The below table contains valid Ultralytics image formats.

!!! note

    HEIC/HEIF formats require `pillow-heif`, which is installed automatically on first use. AVIF is supported natively by Pillow.

| Image Suffixes | Example Predict Command          | Reference                                                                  |
| -------------- | -------------------------------- | -------------------------------------------------------------------------- |
| `.avif`        | `yolo predict source=image.avif` | [AV1 Image File Format](https://en.wikipedia.org/wiki/AVIF)                |
| `.bmp`         | `yolo predict source=image.bmp`  | [Microsoft BMP File Format](https://en.wikipedia.org/wiki/BMP_file_format) |
| `.dng`         | `yolo predict source=image.dng`  | [Adobe DNG](https://en.wikipedia.org/wiki/Digital_Negative)                |
| `.heic`        | `yolo predict source=image.heic` | [High Efficiency Image Format](https://en.wikipedia.org/wiki/HEIF)         |
| `.heif`        | `yolo predict source=image.heif` | [High Efficiency Image Format](https://en.wikipedia.org/wiki/HEIF)         |
| `.jp2`         | `yolo predict source=image.jp2`  | [JPEG 2000](https://en.wikipedia.org/wiki/JPEG_2000)                       |
| `.jpeg`        | `yolo predict source=image.jpeg` | [JPEG](https://en.wikipedia.org/wiki/JPEG)                                 |
| `.jpg`         | `yolo predict source=image.jpg`  | [JPEG](https://en.wikipedia.org/wiki/JPEG)                                 |
| `.mpo`         | `yolo predict source=image.mpo`  | [Multi Picture Object](https://fileinfo.com/extension/mpo)                 |
| `.png`         | `yolo predict source=image.png`  | [Portable Network Graphics](https://en.wikipedia.org/wiki/PNG)             |
| `.tif`         | `yolo predict source=image.tif`  | [Tag Image File Format](https://en.wikipedia.org/wiki/TIFF)                |
| `.tiff`        | `yolo predict source=image.tiff` | [Tag Image File Format](https://en.wikipedia.org/wiki/TIFF)                |
| `.webp`        | `yolo predict source=image.webp` | [WebP](https://en.wikipedia.org/wiki/WebP)                                 |

### Videos

The below table contains valid Ultralytics video formats.

| Video Suffixes | Example Predict Command          | Reference                                                                        |
| -------------- | -------------------------------- | -------------------------------------------------------------------------------- |
| `.asf`         | `yolo predict source=video.asf`  | [Advanced Systems Format](https://en.wikipedia.org/wiki/Advanced_Systems_Format) |
| `.avi`         | `yolo predict source=video.avi`  | [Audio Video Interleave](https://en.wikipedia.org/wiki/Audio_Video_Interleave)   |
| `.gif`         | `yolo predict source=video.gif`  | [Graphics Interchange Format](https://en.wikipedia.org/wiki/GIF)                 |
| `.m4v`         | `yolo predict source=video.m4v`  | [MPEG-4 Part 14](https://en.wikipedia.org/wiki/M4V)                              |
| `.mkv`         | `yolo predict source=video.mkv`  | [Matroska](https://en.wikipedia.org/wiki/Matroska)                               |
| `.mov`         | `yolo predict source=video.mov`  | [QuickTime File Format](https://en.wikipedia.org/wiki/QuickTime_File_Format)     |
| `.mp4`         | `yolo predict source=video.mp4`  | [MPEG-4 Part 14 - Wikipedia](https://en.wikipedia.org/wiki/MPEG-4_Part_14)       |
| `.mpeg`        | `yolo predict source=video.mpeg` | [MPEG-1 Part 2](https://en.wikipedia.org/wiki/MPEG-1)                            |
| `.mpg`         | `yolo predict source=video.mpg`  | [MPEG-1 Part 2](https://en.wikipedia.org/wiki/MPEG-1)                            |
| `.ts`          | `yolo predict source=video.ts`   | [MPEG Transport Stream](https://en.wikipedia.org/wiki/MPEG_transport_stream)     |
| `.wmv`         | `yolo predict source=video.wmv`  | [Windows Media Video](https://en.wikipedia.org/wiki/Windows_Media_Video)         |
| `.webm`        | `yolo predict source=video.webm` | [WebM Project](https://en.wikipedia.org/wiki/WebM)                               |

### Documents

From Ultralytics 8.4.253, every YOLO task accepts a `.pdf` path or URL, for example
`yolo predict source=document.pdf`. Each page is rendered at 150 dpi and returns one `Results` object, so use
`stream=True` for long files. If OCR misses small print,
[render the page at 300 dpi](../guides/ocr.md#why-are-words-missing-on-dense-pages) first. The first PDF installs
`pypdfium2`.

Pass a PDF by its path, its URL, or a glob such as `'path/*.pdf'`. A directory source skips the PDFs in it, and a
directory with only PDFs raises `FileNotFoundError`. PDF paths in a Python list are not supported. To extract text,
tables, formulas, or Markdown from each page, use [YOLO26-OCR](../guides/ocr.md#document-blocks-and-markdown).

## Working with Results

All Ultralytics `predict()` calls will return a list of `Results` objects:

!!! example "Results"

    ```python
    from ultralytics import YOLO

    # Load a pretrained YOLO26n model
    model = YOLO("yolo26n.pt")

    # Run inference on an image
    results = model("https://ultralytics.com/images/bus.jpg")
    results = model(
        [
            "https://ultralytics.com/images/bus.jpg",
            "https://ultralytics.com/images/zidane.jpg",
        ]
    )  # batch inference
    ```

`Results` objects have the following attributes:

| Attribute       | Type                     | Description                                                                                                                  |
| --------------- | ------------------------ | ---------------------------------------------------------------------------------------------------------------------------- |
| `orig_img`      | `np.ndarray`             | The original image as a NumPy array.                                                                                         |
| `orig_shape`    | `tuple`                  | The original image shape in (height, width) format.                                                                          |
| `boxes`         | `Boxes, optional`        | [Detection](../tasks/detect.md) boxes, class IDs, and confidence scores.                                                     |
| `masks`         | `Masks, optional`        | One binary mask per object from [instance segmentation](../tasks/segment.md).                                                |
| `semantic_mask` | `SemanticMask, optional` | One class ID per pixel from [semantic segmentation](../tasks/semantic.md).                                                   |
| `depth`         | `DepthMap, optional`     | Estimated distances in meters from [depth estimation](../tasks/depth.md).                                                    |
| `probs`         | `Probs, optional`        | Whole-image [classification](../tasks/classify.md) probabilities.                                                            |
| `keypoints`     | `Keypoints, optional`    | Landmarks for each object from [pose estimation](../tasks/pose.md).                                                          |
| `obb`           | `OBB, optional`          | [Oriented bounding boxes](../tasks/obb.md), class IDs, and confidence scores.                                                |
| `texts`         | `list[dict], optional`   | Text read by [YOLO26-OCR](../guides/ocr.md#ocr-results) models, in reading order.                                            |
| `blocks`        | `list[dict], optional`   | Lazily parsed document blocks (headings, tables, formulas) from [YOLO26-OCR](../guides/ocr.md#document-blocks-and-markdown). |
| `speed`         | `dict`                   | A dictionary of preprocess, inference, and postprocess speeds in milliseconds per image.                                     |
| `names`         | `dict`                   | A dictionary mapping class indices to class names.                                                                           |
| `path`          | `str`                    | The path to the image file.                                                                                                  |
| `save_dir`      | `str, optional`          | Directory to save results.                                                                                                   |

### Results by Task

Which fields below populate depends on your model's task — [compare detection, segmentation, semantic segmentation, depth estimation, classification, pose, and OBB](../tasks/index.md) if you haven't picked one yet. Each prediction returns one `Results` object per image or frame. The common fields above are always available, while the
task-specific prediction data is stored in the fields below. YOLO coordinate and confidence tensors are
`torch.float32`; probability tensors are `torch.float32` unless the model runs in FP16 (`quantize=16` with a PyTorch or TorchScript model off CPU, an FP16 ExportedProgram, or an ONNX model with FP16 inputs), then `torch.float16`. After `result.numpy()`, tensors become NumPy arrays with matching NumPy dtypes.
Instance masks are `torch.uint8` binary tensors, while semantic masks use the smallest practical integer dtype for class
IDs: `torch.uint8`, `torch.int16`, or `torch.int32`, depending on class count.

=== "Detect"

    | Attribute           | Type            | Shape     | Description                                           |
    | ------------------- | --------------- | --------- | ----------------------------------------------------- |
    | `result.boxes`      | `Boxes`         | `(N)`     | Detection boxes.                                      |
    | `result.boxes.data` | `torch.float32` | `(N,6/7)` | Raw `[x1,y1,x2,y2,conf,cls]`, plus optional track ID. |
    | `result.boxes.xyxy` | `torch.float32` | `(N,4)`   | `xyxy` pixel boxes.                                   |
    | `result.boxes.conf` | `torch.float32` | `(N,)`    | Confidence scores.                                    |
    | `result.boxes.cls`  | `torch.float32` | `(N,)`    | Class IDs; cast to `int` for names.                   |

=== "Segment"

    | Attribute           | Type            | Shape         | Description                         |
    | ------------------- | --------------- | ------------- | ----------------------------------- |
    | `result.masks`      | `Masks`         | `(N)`         | Instance masks.                     |
    | `result.masks.data` | `torch.uint8`   | `(N,H,W)`     | Binary masks, values `0` or `1`.    |
    | `result.masks.xy`   | `np.float32`    | `list[(P,2)]` | Pixel polygons.                     |
    | `result.masks.xyn`  | `np.float32`    | `list[(P,2)]` | Normalized polygons.                |
    | `result.boxes`      | `Boxes`         | `(N)`         | Instance boxes/classes/confidences. |
    | `result.boxes.cls`  | `torch.float32` | `(N,)`        | Class IDs; cast to `int` for names. |

=== "Semantic"

    | Attribute                   | Type                                            | Shape   | Description                               |
    | --------------------------- | ----------------------------------------------- | ------- | ----------------------------------------- |
    | `result.semantic_mask`      | `SemanticMask`                                  | `(H,W)` | Dense class map.                          |
    | `result.semantic_mask.data` | `torch.uint8`<br>`torch.int16`<br>`torch.int32` | `(H,W)` | Class IDs; dtype selected by class count. |
    | `result.masks`              | -                                               | -       | No instance masks.                        |
    | `result.boxes`              | -                                               | -       | No instance boxes/confidences.            |

=== "Depth"

    | Attribute           | Type           | Shape   | Description                                              |
    | ------------------- | -------------- | ------- | -------------------------------------------------------- |
    | `result.depth`      | `DepthMap`     | `(H,W)` | Dense per-pixel depth map.                               |
    | `result.depth.data` | `torch.Tensor` | `(H,W)` | Depth values in meters; call `.cpu().numpy()` for NumPy. |
    | `result.boxes`      | -              | -       | No instance boxes.                                       |
    | `result.masks`      | -              | -       | No instance masks.                                       |

=== "Classify"

    | Attribute               | Type            | Shape   | Description            |
    | ----------------------- | --------------- | ------- | ---------------------- |
    | `result.probs`          | `Probs`         | `(C,)`  | Class probabilities.   |
    | `result.probs.data`     | `torch.float32` | `(C,)`  | Probability per class. |
    | `result.probs.top1`     | `int`           | `()`    | Top class ID.          |
    | `result.probs.top1conf` | `torch.float32` | `()`    | Top confidence.        |
    | `result.probs.top5`     | `list[int]`     | `(<=5)` | Top-5 class IDs.       |

=== "Pose"

    | Attribute               | Type            | Shape       | Description                                |
    | ----------------------- | --------------- | ----------- | ------------------------------------------ |
    | `result.keypoints`      | `Keypoints`     | `(N)`       | Keypoints.                                 |
    | `result.keypoints.data` | `torch.float32` | `(N,K,2/3)` | `x,y` plus optional visibility/confidence. |
    | `result.keypoints.xy`   | `torch.float32` | `(N,K,2)`   | Pixel keypoints.                           |
    | `result.keypoints.xyn`  | `torch.float32` | `(N,K,2)`   | Normalized keypoints.                      |
    | `result.boxes`          | `Boxes`         | `(N)`       | Instance boxes.                            |

=== "OBB"

    | Attribute             | Type            | Shape     | Description                              |
    | --------------------- | --------------- | --------- | ---------------------------------------- |
    | `result.obb`          | `OBB`           | `(N)`     | Oriented boxes.                          |
    | `result.obb.data`     | `torch.float32` | `(N,7/8)` | Raw rotated boxes with confidence/class. |
    | `result.obb.xywhr`    | `torch.float32` | `(N,5)`   | Center, width, height, and angle (rad).  |
    | `result.obb.xyxyxyxy` | `torch.float32` | `(N,4,2)` | Four corner points.                      |
    | `result.obb.conf`     | `torch.float32` | `(N,)`    | Confidence scores.                       |

`Results` objects have the following methods:

| Method          | Return Type            | Description                                                                                                         |
| --------------- | ---------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `update()`      | `None`                 | Updates the Results object with new data such as boxes, masks, probs, obb, keypoints, semantic masks, or depth.     |
| `cpu()`         | `Results`              | Returns a copy of the Results object with all tensors moved to CPU memory.                                          |
| `numpy()`       | `Results`              | Returns a copy of the Results object with all tensors converted to NumPy arrays.                                    |
| `cuda()`        | `Results`              | Returns a copy of the Results object with all tensors moved to GPU memory.                                          |
| `to()`          | `Results`              | Returns a copy of the Results object with tensors moved to specified device and dtype.                              |
| `new()`         | `Results`              | Creates a new Results object with the same image, path, names, and speed attributes.                                |
| `plot()`        | `np.ndarray`           | Plots detection results on an input BGR image and returns the annotated image.                                      |
| `show()`        | `None`                 | Displays the image with annotated inference results.                                                                |
| `save()`        | `str`                  | Saves annotated inference results image to file and returns the filename.                                           |
| `verbose()`     | `str`                  | Returns a log string for each task, detailing detection and classification outcomes.                                |
| `save_txt()`    | `str`                  | Saves detection results to a text file and returns the path to the saved file.                                      |
| `save_crop()`   | `None`                 | Saves cropped detection images to specified directory.                                                              |
| `summary()`     | `List[Dict[str, Any]]` | Converts inference results to a summarized dictionary with optional normalization.                                  |
| `to_df()`       | `Polars`               | Returns a built-in table of row dictionaries. Select a column with `table["confidence"]`.                           |
| `to_csv()`      | `str`                  | Converts detection results to CSV format.                                                                           |
| `to_json()`     | `str`                  | Converts detection results to JSON format.                                                                          |
| `to_markdown()` | `str`                  | Renders [YOLO26-OCR](../guides/ocr.md#document-blocks-and-markdown) document blocks or plain OCR lines as Markdown. |

For a third-party Polars DataFrame, use `polars.DataFrame(result.to_df())` with Polars installed.

For more details see the [`Results` class documentation](../reference/engine/results.md).

### Boxes

`Boxes` object can be used to index, manipulate, and convert bounding boxes to different formats.

!!! example "Boxes"

    ```python
    from ultralytics import YOLO

    # Load a pretrained YOLO26n model
    model = YOLO("yolo26n.pt")

    # Run inference on an image
    results = model("https://ultralytics.com/images/bus.jpg")  # results list

    # View results
    for r in results:
        print(r.boxes)  # print the Boxes object containing the detection bounding boxes
    ```

Here is a table for the `Boxes` class methods and properties, including their name, type, and description:

| Name      | Type                      | Description                                                        |
| --------- | ------------------------- | ------------------------------------------------------------------ |
| `cpu()`   | Method                    | Move the object to CPU memory.                                     |
| `numpy()` | Method                    | Convert the object to a NumPy array.                               |
| `cuda()`  | Method                    | Move the object to CUDA memory.                                    |
| `to()`    | Method                    | Move the object to the specified device.                           |
| `xyxy`    | Property (`torch.Tensor`) | Return the boxes in xyxy format.                                   |
| `conf`    | Property (`torch.Tensor`) | Return the confidence values of the boxes.                         |
| `cls`     | Property (`torch.Tensor`) | Return the class values of the boxes.                              |
| `id`      | Property (`torch.Tensor`) | Return the track IDs of the boxes (if available).                  |
| `xywh`    | Property (`torch.Tensor`) | Return the boxes in xywh format.                                   |
| `xyxyn`   | Property (`torch.Tensor`) | Return the boxes in xyxy format normalized by original image size. |
| `xywhn`   | Property (`torch.Tensor`) | Return the boxes in xywh format normalized by original image size. |

For more details see the [`Boxes` class documentation](../reference/engine/results.md#ultralytics.engine.results.Boxes).

### Masks

`Masks` object can be used to index, manipulate and convert masks to segments.

!!! example "Masks"

    ```python
    from ultralytics import YOLO

    # Load a pretrained YOLO26n-seg Segment model
    model = YOLO("yolo26n-seg.pt")

    # Run inference on an image
    results = model("https://ultralytics.com/images/bus.jpg")  # results list

    # View results
    for r in results:
        print(r.masks)  # print the Masks object containing the detected instance masks
    ```

Here is a table for the `Masks` class methods and properties, including their name, type, and description:

| Name      | Type                          | Description                                                                  |
| --------- | ----------------------------- | ---------------------------------------------------------------------------- |
| `data`    | Property (`torch.Tensor`)     | `torch.uint8` binary mask tensor with shape `(N,H,W)` and values `0` or `1`. |
| `cpu()`   | Method                        | Returns the masks tensor on CPU memory.                                      |
| `numpy()` | Method                        | Returns the masks tensor as a NumPy array.                                   |
| `cuda()`  | Method                        | Returns the masks tensor on GPU memory.                                      |
| `to()`    | Method                        | Returns the masks tensor with the specified device and dtype.                |
| `xyn`     | Property (`list[np.ndarray]`) | A list of normalized mask polygons.                                          |
| `xy`      | Property (`list[np.ndarray]`) | A list of mask polygons in pixel coordinates.                                |

For more details see the [`Masks` class documentation](../reference/engine/results.md#ultralytics.engine.results.Masks).

### SemanticMask

`SemanticMask` stores one dense class map for semantic segmentation results. Unlike `Masks`, it does not contain one
binary mask per object and does not provide polygon helpers.

!!! example "SemanticMask"

    ```python
    from ultralytics import YOLO

    # Load a pretrained YOLO26n-sem Semantic model
    model = YOLO("yolo26n-sem.pt")

    # Run inference on an image
    results = model("https://ultralytics.com/images/bus.jpg")  # results list

    # View results
    for r in results:
        print(r.semantic_mask.data)  # print the H x W class-ID map
    ```

| Name      | Type                      | Description                                                                                                        |
| --------- | ------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| `data`    | Property (`torch.Tensor`) | Class-ID map with shape `(H,W)`. Dtype is `torch.uint8`, `torch.int16`, or `torch.int32`, selected by class count. |
| `shape`   | Property (`tuple`)        | Shape of the class map, usually matching `result.orig_shape`.                                                      |
| `cpu()`   | Method                    | Returns the semantic mask tensor on CPU memory.                                                                    |
| `numpy()` | Method                    | Returns the semantic mask tensor as a NumPy array.                                                                 |
| `cuda()`  | Method                    | Returns the semantic mask tensor on GPU memory.                                                                    |
| `to()`    | Method                    | Returns the semantic mask tensor with the specified device and dtype.                                              |

### Keypoints

`Keypoints` object can be used to index, manipulate and normalize coordinates.

!!! example "Keypoints"

    ```python
    from ultralytics import YOLO

    # Load a pretrained YOLO26n-pose Pose model
    model = YOLO("yolo26n-pose.pt")

    # Run inference on an image
    results = model("https://ultralytics.com/images/bus.jpg")  # results list

    # View results
    for r in results:
        print(r.keypoints)  # print the Keypoints object containing the detected keypoints
    ```

Here is a table for the `Keypoints` class methods and properties, including their name, type, and description:

| Name      | Type                      | Description                                                       |
| --------- | ------------------------- | ----------------------------------------------------------------- |
| `cpu()`   | Method                    | Returns the keypoints tensor on CPU memory.                       |
| `numpy()` | Method                    | Returns the keypoints tensor as a NumPy array.                    |
| `cuda()`  | Method                    | Returns the keypoints tensor on GPU memory.                       |
| `to()`    | Method                    | Returns the keypoints tensor with the specified device and dtype. |
| `xyn`     | Property (`torch.Tensor`) | Normalized keypoint coordinates with shape `(N,K,2)`.             |
| `xy`      | Property (`torch.Tensor`) | Keypoint coordinates in pixels with shape `(N,K,2)`.              |
| `conf`    | Property (`torch.Tensor`) | Returns confidence values of keypoints if available, else None.   |

For more details see the [`Keypoints` class documentation](../reference/engine/results.md#ultralytics.engine.results.Keypoints).

### Probs

`Probs` object can be used to obtain `top1` and `top5` classification indices and scores.

!!! example "Probs"

    ```python
    from ultralytics import YOLO

    # Load a pretrained YOLO26n-cls Classify model
    model = YOLO("yolo26n-cls.pt")

    # Run inference on an image
    results = model("https://ultralytics.com/images/bus.jpg")  # results list

    # View results
    for r in results:
        print(r.probs)  # print the Probs object containing the detected class probabilities
    ```

Here's a table summarizing the methods and properties for the `Probs` class:

| Name       | Type                      | Description                                                             |
| ---------- | ------------------------- | ----------------------------------------------------------------------- |
| `cpu()`    | Method                    | Returns a copy of the probs tensor on CPU memory.                       |
| `numpy()`  | Method                    | Returns a copy of the probs tensor as a NumPy array.                    |
| `cuda()`   | Method                    | Returns a copy of the probs tensor on GPU memory.                       |
| `to()`     | Method                    | Returns a copy of the probs tensor with the specified device and dtype. |
| `top1`     | Property (`int`)          | Index of the top 1 class.                                               |
| `top5`     | Property (`list[int]`)    | Indices of the top 5 classes.                                           |
| `top1conf` | Property (`torch.Tensor`) | Confidence of the top 1 class.                                          |
| `top5conf` | Property (`torch.Tensor`) | Confidences of the top 5 classes.                                       |

For more details see the [`Probs` class documentation](../reference/engine/results.md#ultralytics.engine.results.Probs).

### OBB

`OBB` object can be used to index, manipulate, and convert oriented bounding boxes to different formats.

!!! example "OBB"

    ```python
    from ultralytics import YOLO

    # Load a pretrained YOLO26n model
    model = YOLO("yolo26n-obb.pt")

    # Run inference on an image
    results = model("https://ultralytics.com/images/boats.jpg")  # results list

    # View results
    for r in results:
        print(r.obb)  # print the OBB object containing the oriented detection bounding boxes
    ```

Here is a table for the `OBB` class methods and properties, including their name, type, and description:

| Name        | Type                      | Description                                                           |
| ----------- | ------------------------- | --------------------------------------------------------------------- |
| `cpu()`     | Method                    | Move the object to CPU memory.                                        |
| `numpy()`   | Method                    | Convert the object to a NumPy array.                                  |
| `cuda()`    | Method                    | Move the object to CUDA memory.                                       |
| `to()`      | Method                    | Move the object to the specified device.                              |
| `conf`      | Property (`torch.Tensor`) | Return the confidence values of the boxes.                            |
| `cls`       | Property (`torch.Tensor`) | Return the class values of the boxes.                                 |
| `id`        | Property (`torch.Tensor`) | Return the track IDs of the boxes (if available).                     |
| `xyxy`      | Property (`torch.Tensor`) | Return the horizontal boxes in xyxy format.                           |
| `xywhr`     | Property (`torch.Tensor`) | Return the rotated boxes in xywhr format.                             |
| `xyxyxyxy`  | Property (`torch.Tensor`) | Return the rotated boxes in xyxyxyxy format.                          |
| `xyxyxyxyn` | Property (`torch.Tensor`) | Return the rotated boxes in xyxyxyxy format normalized by image size. |

In `xywhr`, the width can be the shorter side, so [convert the boxes](../tasks/obb.md#results-output) before you compare their angles. For more details see the [`OBB` class documentation](../reference/engine/results.md#ultralytics.engine.results.OBB).

## Plotting Results

The `plot()` method in `Results` objects facilitates visualization of predictions by overlaying detected objects (such as bounding boxes, masks, keypoints, and probabilities) onto the original image. This method returns the annotated image as a NumPy array, allowing for easy display or saving.

!!! example "Plotting"

    ```python
    from PIL import Image

    from ultralytics import YOLO

    # Load a pretrained YOLO26n model
    model = YOLO("yolo26n.pt")

    # Run inference on 'bus.jpg'
    results = model(["https://ultralytics.com/images/bus.jpg", "https://ultralytics.com/images/zidane.jpg"])  # results list

    # Visualize the results
    for i, r in enumerate(results):
        # Plot results image
        im_bgr = r.plot()  # BGR-order numpy array
        im_rgb = Image.fromarray(im_bgr[..., ::-1])  # RGB-order PIL image

        # Show results to screen (in supported environments)
        r.show()

        # Save results to disk
        r.save(filename=f"results{i}.jpg")
    ```

### `plot()` Method Parameters

The `plot()` method supports various arguments to customize the output:

| Argument     | Type                         | Description                                                                | Default           |
| ------------ | ---------------------------- | -------------------------------------------------------------------------- | ----------------- |
| `conf`       | `bool`                       | Include detection confidence scores.                                       | `True`            |
| `line_width` | `int`                        | Line width of bounding boxes. Scales with image size if `None`.            | `None`            |
| `font_size`  | `float`                      | Text font size. Scales with image size if `None`.                          | `None`            |
| `font`       | `str`                        | Font name for text annotations.                                            | `'Arial.ttf'`     |
| `pil`        | `bool`                       | Return image as a PIL Image object.                                        | `False`           |
| `img`        | `np.ndarray \| torch.Tensor` | Alternative image. Tensors must be contiguous HWC BGR uint8.               | `None`            |
| `kpt_radius` | `int`                        | Radius for drawn keypoints.                                                | `5`               |
| `kpt_line`   | `bool`                       | Connect keypoints with lines.                                              | `True`            |
| `labels`     | `bool`                       | Include class labels in annotations.                                       | `True`            |
| `boxes`      | `bool`                       | Overlay bounding boxes on the image.                                       | `True`            |
| `masks`      | `bool`                       | Overlay masks on the image.                                                | `True`            |
| `probs`      | `bool`                       | Include classification probabilities.                                      | `True`            |
| `show`       | `bool`                       | Display the annotated image directly using the default image viewer.       | `False`           |
| `save`       | `bool`                       | Save the annotated image to a file specified by `filename`.                | `False`           |
| `filename`   | `str`                        | Path and name of the file to save the annotated image if `save` is `True`. | `None`            |
| `color_mode` | `str`                        | Specify the color mode, e.g., 'instance' or 'class'.                       | `'class'`         |
| `txt_color`  | `tuple[int, int, int]`       | BGR text color for classification labels.                                  | `(255, 255, 255)` |

### Custom Class Colors

`plot()` has no `colors` argument: with the default `color_mode='class'`, each class's color comes from the model. To choose them, add a `colors` list of quoted `"#rrggbb"` strings, indexed by class id, to your [dataset YAML](../datasets/detect/index.md#ultralytics-yolo-format) before training. The trained model saves the list, so `plot()`, `show=True` and `save=True` draw that class's boxes, oriented boxes, masks and labels in it, and exported models keep it. Classes beyond the end of the list use the default palette, and a list with any malformed entry is ignored with a warning. On [Ultralytics Platform](../platform/data/annotation.md#class-colors), the colors you pick on a dataset's **Classes** tab reach models trained on it the same way.

!!! example "Class colors from the dataset YAML"

    === "dataset.yaml"

        ```yaml
        path: datasets/ppe
        train: images/train
        val: images/val
        names:
            0: helmet
            1: no-helmet
        colors: ["#00c853", "#ff1744"] # helmet green, no-helmet red
        ```

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n.pt")
        model.train(data="dataset.yaml", epochs=100)  # the trained model stores the colors

        results = model("site.jpg")
        results[0].plot()  # helmets green, missing helmets red
        ```

## Thread-Safe Inference

Ensuring [thread safety during inference](../guides/yolo-thread-safe-inference.md) is crucial when you are running multiple YOLO models in parallel across different threads. Thread-safe inference guarantees that each thread's predictions are isolated and do not interfere with one another, avoiding race conditions and ensuring consistent and reliable outputs.

When using YOLO models in a multi-threaded application, it's important to instantiate separate model objects for each thread or employ thread-local storage to prevent conflicts:

!!! example "Thread-Safe Inference"

    Instantiate a single model inside each thread for thread-safe inference:
    ```python
    from threading import Thread

    from ultralytics import YOLO


    def thread_safe_predict(model, image_path):
        """Performs thread-safe prediction on an image using a locally instantiated YOLO model."""
        model = YOLO(model)
        results = model.predict(image_path)
        # Process results


    # Starting threads that each have their own model instance
    Thread(target=thread_safe_predict, args=("yolo26n.pt", "image1.jpg")).start()
    Thread(target=thread_safe_predict, args=("yolo26n.pt", "image2.jpg")).start()
    ```

## Streaming Source `for`-loop

Here's a Python script using OpenCV (`cv2`) and YOLO to run inference on video frames. This script assumes you have already installed the necessary packages (`opencv-python` and `ultralytics`).

!!! example "Streaming for-loop"

    ```python
    import cv2

    from ultralytics import YOLO

    # Load the YOLO model
    model = YOLO("yolo26n.pt")

    # Open the video file
    video_path = "path/to/your/video/file.mp4"
    cap = cv2.VideoCapture(video_path)

    # Loop through the video frames
    while cap.isOpened():
        # Read a frame from the video
        success, frame = cap.read()

        if success:
            # Run YOLO inference on the frame
            results = model(frame)

            # Visualize the results on the frame
            annotated_frame = results[0].plot()

            # Display the annotated frame
            cv2.imshow("YOLO Inference", annotated_frame)

            # Break the loop if 'q' is pressed
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        else:
            # Break the loop if the end of the video is reached
            break

    # Release the video capture object and close the display window
    cap.release()
    cv2.destroyAllWindows()
    ```

This script will run predictions on each frame of the video, visualize the results, and display them in a window. The loop can be exited by pressing 'q'.

## What's Next

Ready to move past a pretrained model? [Confirm your task fits your problem](../tasks/index.md), format your own data with the [Datasets guide](../datasets/index.md), then [train on it](train.md).

## FAQ

### Why did my Python prediction save no image?

Python returns [Results objects](#working-with-results) by default. Pass `save=True` to write annotated images, or call `result.save(filename="output.jpg")` on an individual result. The CLI saves images by default.

### What is Ultralytics YOLO and its predict mode for real-time inference?

Predict mode applies a trained model to new inputs. For video, use `stream=True` in Python to process results one frame at a time. Use [Track mode](track.md) if you need persistent IDs across frames.

### How can I run inference using Ultralytics YOLO on different data sources?

Ultralytics YOLO can process a wide range of data sources, including individual images, videos, directories, URLs, and streams. You can specify the data source in the `model.predict()` call. For example, use `'image.jpg'` for a local image or `'https://ultralytics.com/images/bus.jpg'` for a URL. Check out the detailed examples for various [inference sources](#inference-sources) in the documentation.

### How do I control memory use during prediction?

Use [streaming](#read-predictions-in-python) for long videos. Save or extract the values you need inside the loop. If a batch exceeds GPU memory, pass fewer images at a time for list inputs or reduce `batch` for a directory or video. Reducing `imgsz` also saves memory, but can affect [accuracy](https://www.ultralytics.com/glossary/accuracy).

### What inference arguments does Ultralytics YOLO support?

The `model.predict()` method in YOLO supports various arguments such as `conf`, `iou`, `imgsz`, `device`, and more. These arguments allow you to customize the inference process, setting parameters like confidence thresholds, image size, and the device used for computation. Detailed descriptions of these arguments can be found in the [inference arguments](#inference-arguments) section.

### How do I extract embeddings from a YOLO model?

Use `model.embed(source)` to extract feature embeddings from the second-to-last layer, or pass `embed=[layer_index]` to `model.predict()` to choose specific layers.

```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
source = "https://ultralytics.com/images/bus.jpg"

results = model.predict(source)  # Results objects
embeddings = model.embed(source)  # list of torch.Tensor embeddings
```

To plot a whole dataset's embeddings on a 2D map, see [t-SNE Visualization of Image Embeddings](../guides/tsne-embedding-visualization.md).

### How can I visualize and save the results of YOLO predictions?

After running inference with YOLO, the `Results` objects contain methods for displaying and saving annotated images. You can use methods like `result.show()` and `result.save(filename="result.jpg")` to visualize and save the results. Any missing parent directories in the filename path are created automatically (e.g., `result.save("path/to/result.jpg")`). For a comprehensive list of these methods, refer to the [working with results](#working-with-results) section.

### What license do I need to run Ultralytics YOLO inference in production?

If you use [predict mode](#inference-sources) in a private production workflow, such as detecting vehicle spare parts on a manufacturing line, you need an Ultralytics Enterprise License unless you open-source your entire project under AGPL-3.0. This requirement does not apply if you hold rights to use Ultralytics YOLO under a separate agreement with Ultralytics or one of its authorized licensees. For a closed-source project, the licensing options are the same whether inference runs on-premises, at a customer site or behind a product, SaaS platform or API. The [license checker for production inference](https://www.ultralytics.com/license#license-qualification-survey) recommends a license for your use case in a few questions.
