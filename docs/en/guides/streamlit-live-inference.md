---
title: YOLO26 Live Inference in Your Browser
comments: true
description: Run Ultralytics YOLO26 live inference in your browser on webcam, video, or image input, with one command and no extra packages to install.
keywords: YOLO26, live inference, real-time object detection, web app, browser, webcam object detection, video inference, Ultralytics Solutions
---

# Live Inference in Your Browser using Ultralytics YOLO26

## Introduction

Ultralytics ships a small web page for trying [YOLO26](../models/yolo26.md) models on your webcam, videos, and images. One command starts it, it runs on your own machine, and it needs no packages beyond `ultralytics`. Every task is supported, from [object detection](https://www.ultralytics.com/glossary/object-detection) and segmentation to depth estimation, classification, pose, and oriented bounding boxes.

|                                              Aquaculture                                               |                                             Animal Husbandry                                              |
| :----------------------------------------------------------------------------------------------------: | :-------------------------------------------------------------------------------------------------------: |
| ![Fish Detection using Ultralytics YOLO26](https://cdn.ul.run/i/bc7f3d6a3540c0b6e4b7fbd559d4cd54.avif) | ![Animals Detection using Ultralytics YOLO26](https://cdn.ul.run/i/88f6470efef82fd4195c3a0507e2d739.avif) |
|                                Fish Detection using Ultralytics YOLO26                                 |                                Animals Detection using Ultralytics YOLO26                                 |

## Start the Live Inference App

!!! example "Live inference with Ultralytics YOLO"

    === "CLI"

        ```bash
        yolo solutions inference

        yolo solutions inference model="path/to/model.pt"

        yolo solutions help # list the available solution commands and arguments
        ```

    === "Python"

        ```python
        from ultralytics import solutions

        inf = solutions.Inference(
            model="yolo26n.pt",  # you can use any model that Ultralytics supports, e.g., YOLO26, or a custom-trained model
        )

        inf.inference()
        ```

Open the address printed in the terminal, `http://127.0.0.1:8501` by default, in your browser. Another port is used if 8501 is taken. Press `CTRL+C` in the terminal to quit.

### Arguments

| Argument | Type    | Default       | Description                                                                                    |
| -------- | ------- | ------------- | ---------------------------------------------------------------------------------------------- |
| `model`  | `str`   | `None`        | Path to your own model, offered first in the model list next to the YOLO26 models.             |
| `imgsz`  | `int`   | `640`         | Inference image size.                                                                          |
| `conf`   | `float` | `0.25`        | Initial confidence threshold.                                                                  |
| `iou`    | `float` | `0.5`         | Initial [NMS](https://www.ultralytics.com/glossary/non-maximum-suppression-nms) IoU threshold. |
| `host`   | `str`   | `'127.0.0.1'` | Address to listen on, Python only.                                                             |
| `port`   | `int`   | `8501`        | Port to listen on, Python only.                                                                |

## Use the Page

1. **Source**: choose `webcam`, `video`, or `image`. Upload one video or several images, up to 200 MB per file. The webcam is the first camera of the machine that runs the command.
2. **Thresholds**: set the confidence and IoU thresholds.
3. **Model**: choose a YOLO26 model or your own. Weights download on first use.
4. **Tracking**: turn [object tracking](../modes/track.md) on or off for webcam and video sources with detect, segment, pose, and OBB models.
5. **Classes**: the first three classes are selected at first. Tick **all**, or hold `CTRL` (`CMD` on macOS) to select several.
6. Press **Start**. The original appears on the left and the prediction on the right. Press **Stop** to end a video or webcam run and change the settings.

## Access and Privacy

The page only accepts connections from your own machine by default, and rejects requests sent by other websites. Uploaded files are deleted as soon as they are processed.

To open the page from another machine, such as when running in a container or on a server, pass `host="0.0.0.0"` in Python. The page has no login, so anyone who can reach the port can then use your models and webcam. An SSH tunnel such as `ssh -L 8501:127.0.0.1:8501 user@server` avoids this.

## FAQ

### How can I run real-time object detection in my browser with Ultralytics YOLO26?

Install the package with `pip install ultralytics`, run `yolo solutions inference`, and open the printed address. Choose a source and a model, then press **Start**. See [Start the Live Inference App](#start-the-live-inference-app).

### Can I use my own trained model?

Yes. Pass it with `yolo solutions inference model="path/to/model.pt"` and it is offered first in the model list. For safety, the page only loads that model and the listed YOLO26 models.

### Do I still need Streamlit?

No. Earlier versions of this app used Streamlit. It now runs on the Python standard library, so there is no `streamlit run` command and nothing extra to install.

### What are some use cases for live inference?

- **Security**: Real-time monitoring for unauthorized access and [security alarm systems](security-alarm-system.md).
- **Retail**: Customer counting, shelf management, and [inventory tracking](https://www.ultralytics.com/blog/from-shelves-to-sales-exploring-yolov8s-impact-on-inventory-management).
- **Wildlife and Agriculture**: Monitoring animals and crop conditions for [conservation efforts](https://www.ultralytics.com/blog/ai-in-wildlife-conservation).

For more in-depth use cases and examples, explore [Ultralytics Solutions](../solutions/index.md).

### How does Ultralytics YOLO26 compare to other object detection models like YOLOv5 and RCNNs?

[Ultralytics YOLO26](../models/yolo26.md) provides several enhancements over prior models like YOLOv5 and R-CNN-family detectors:

- **Higher Speed and Accuracy**: Improved performance for real-time applications.
- **Ease of Use**: Simplified interfaces and deployment.
- **Resource Efficiency**: Optimized for better speed with minimal computational requirements.
