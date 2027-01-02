---
plans: [free, pro, enterprise]
title: Test YOLO Model Inference in the Browser and via API
comments: true
description: Test YOLO model inference in the Ultralytics Platform Predict tab on images, PDFs, or webcam, then call shared or dedicated endpoints over REST.
keywords: Ultralytics Platform, YOLO inference, inference API, predict, object detection, prediction, testing, PDF, webcam
---

# YOLO Model Inference

[Ultralytics Platform](https://platform.ultralytics.com) lets you test a trained YOLO model on your own images from its
`Predict` tab, then call it over REST from shared or dedicated endpoints.

![Ultralytics Platform Model Predict Tab With Detections Overlay](https://cdn.ul.run/i/platform-model-predict-tab-with-detections-overlay.avif)

## Predict Tab

Every model with weights includes a `Predict` tab for browser-based inference:

1. Navigate to your model
2. Click the **Predict** tab
3. Upload an image, use an example, or open your webcam
4. Review the task-specific overlay, prediction summary, timing, and raw response

Models without weights show an empty state instead — train the model or upload weights first.

![Ultralytics Platform Predict Tab Image Upload Dropzone](https://cdn.ul.run/i/platform-predict-tab-image-upload-dropzone.avif)

### Input Methods

The predict panel supports multiple input methods:

| Method             | Description                                          |
| ------------------ | ---------------------------------------------------- |
| **Image upload**   | Drag and drop or click to upload an image or a PDF   |
| **Example images** | Click built-in examples (dataset images or defaults) |
| **Webcam capture** | Live camera feed with single-frame capture           |
| **IP camera**      | RTSP or RTSPS stream on your own deployment          |

```mermaid
flowchart TD
    A([Upload]) --> D[Automatic inference]
    B([Example]) --> D
    C([Webcam]) --> D
    D --> E([Results with overlays])
```

### Upload Image

Drag and drop or click to upload. When an image is already open, use **Drop or upload** next to the examples, or click
**Clear image** to bring back the full drop zone:

- **Supported formats**: JPEG, PNG, WebP, AVIF, HEIC, JP2, TIFF, BMP, and PDF (the first page is rendered as an image and predicted like one)
- **Max size**: 10 MB
- **Auto-inference**: Results appear automatically after upload

!!! info "Auto-Inference"

    The predict panel runs inference automatically when you upload an image, select an example, or capture a webcam frame. No button click is needed.

!!! note "Client-Side Resize"

    Before uploading, the panel shrinks images whose longest side exceeds the selected `Image Size` to that size, sends a JPEG instead of the original when that is smaller (a PNG screenshot, for example), and requests normalized coordinates. This keeps browser testing fast; requests you send yourself are not resized. Formats the browser can't display itself, such as iPhone HEIC photos or TIFF in Chrome, are converted in the browser, so they preview like any other image and are resized the same way. HEIC, HEIF, and BMP are always sent as JPEG.

### Example Images

The predict panel shows up to four example images from your model's linked dataset, preferring the `val` split, then
`test`, then `train`. If no dataset is linked, default examples are used:

| Image        | Content                    |
| ------------ | -------------------------- |
| `bus.jpg`    | Street scene with vehicles |
| `zidane.jpg` | Sports scene with people   |

For OBB models, aerial images of boats and an airport are shown instead. OCR models show an invoice, a parcel, a toll
plaza, and a menu.

On a model page, the first example runs automatically when the panel comes into view. On a deployment page, no
example runs automatically. If the deployment has a [background camera](#background-camera), the tab opens on its live
stream for the workspace owner.

!!! tip "Preloaded Images"

    Example images are preloaded when you point to them, so clicking an example usually starts inference with no download wait.

### Webcam

Select **Webcam** above the image area to start a live camera feed:

1. Grant camera permission when prompted
2. Click the video preview to capture a frame
3. Inference runs automatically on the captured frame
4. Click **Back to webcam** to return to the live feed

On your own deployment's `Predict` tab, the webcam runs inference continuously instead. See
[Live Camera Inference](#live-camera-inference).

### View Results

Inference results display the output appropriate to the model task: boxes, masks, semantic coverage, a depth map,
classification scores, keypoints, or oriented boxes. Object results use the dataset class colors when available.
The panel also shows preprocess, inference, postprocess, and network timing.

![Ultralytics Platform Predict Tab Segmentation Masks](https://cdn.ul.run/i/platform-predict-tab-segmentation-masks.avif)

The results panel shows:

| Field               | Description                                                                     |
| ------------------- | ------------------------------------------------------------------------------- |
| **Results summary** | Per-detection list, or the top 5 classes for classification and semantic models |
| **Speed stats**     | Preprocess, inference, postprocess, and network (ms)                            |
| **Versions**        | Ultralytics and PyTorch versions, plus the depth range for depth models         |

Switch between three views at the top right of the panel:

- **Results**: the summary, timing, and versions above
- **Response**: the raw JSON response, with base64 map data elided
- **Code**: Python, JavaScript, and cURL [request examples](#dedicated-endpoint-api)

Click the active view again, or **Hide panel**, to see the whole image. The icons beside the views are **Download
annotated image**, which saves a JPEG of the current result, **Enlarge**, which opens the image with its overlays
intact, and **Clear image**. Clicking the image also enlarges it.

Hover a detection's row to highlight its box, or hover a box on the image to highlight its row and scroll it into view
in the list. With more than 10 results, the image shows boxes without labels so labels don't cover the objects; the
list names each result. The enlarged image also opens without labels; turn them on in its visibility menu. Long lists,
such as a crowded retail shelf, scroll inside the panel.

A model's Predict tab returns up to 1,000 results per image. RT-DETR models return at most 300, the number of queries in
their decoder.

### OCR Models

[YOLO26-OCR](../../guides/ocr.md) models such as
[yolo26l-ocr](https://platform.ultralytics.com/ultralytics/yolo26/yolo26l-ocr) read text instead of finding objects.
Their `Predict` tab differs in a few ways:

- **Results** lists the recognized text lines with their mean detection confidence and one total OCR time.
  In the **Response** view, `name` holds the text and `box` its four corners.
- **Image Size** starts at 1920, which is also its maximum.
- There is no **Code** view, and the model page has no `Deploy` tab. To read text in your own application or keep
  private documents on your machine, [run YOLO26-OCR locally](../../guides/ocr.md#run-scene-and-document-ocr-with-yolo26).
  For tables, formulas, or Markdown, use [document parsing](../../guides/ocr.md#document-blocks-and-markdown) in Python.

## Inference Parameters

Click the settings button at the top of the panel, which shows the current values such as `0.25 · 0.50 · 640`, to open
three sliders (depth models show only **Image Size**):

![Ultralytics Platform Predict Tab Parameters Sliders](https://cdn.ul.run/i/platform-predict-tab-parameters-sliders.avif)

| Parameter      | Range                     | Default | Description                  |
| -------------- | ------------------------- | ------- | ---------------------------- |
| **Confidence** | 0.01 – 1.0, steps of 0.01 | 0.25    | Minimum confidence threshold |
| **IoU**        | 0.0 – 0.95, steps of 0.01 | 0.5     | NMS IoU threshold            |
| **Image Size** | 32 – 1280, steps of 32    | 640     | Input resize dimension       |

[OCR models](#ocr-models) have a higher **Image Size** default and limit.

!!! note "Auto-Rerun"

    Changing any parameter automatically re-runs inference on the current image with a 500ms debounce. No need to re-upload.

### Confidence Threshold

Filter predictions by [confidence](https://www.ultralytics.com/glossary/confidence) score:

- **Higher (0.5+)**: Fewer, more certain predictions
- **Lower (0.1-0.25)**: More predictions, some noise
- **Default (0.25)**: Balanced for most use cases

### IoU Threshold

Control [Non-Maximum Suppression (NMS)](https://www.ultralytics.com/glossary/non-maximum-suppression-nms), which removes boxes whose [Intersection over Union (IoU)](https://www.ultralytics.com/glossary/intersection-over-union-iou) with a higher-confidence box exceeds this threshold:

- **Higher (0.6+)**: Allow more overlapping boxes
- **Lower (0.3-0.4)**: Suppress overlapping detections more aggressively
- **Default (0.5)**: Balanced NMS behavior for most use cases

## Deployment Predict

Each running [dedicated endpoint](endpoints.md) includes a `Predict` tab on its deployment page. This uses the deployment's own inference service rather than the shared predict service, letting you test your deployed endpoint from the browser.

On a ready endpoint, processed images also contribute to the [Monitoring tab](monitoring.md#monitoring-tab). Its examples and aggregate charts are lightweight, temporary data held in memory; stopping, restarting, redeploying, resizing, or replacing the model can clear them. Save examples to a dataset to keep them.

## Live Camera Inference

On the `Predict` tab of a deployment you own, select **Webcam** or **IP camera** to run the endpoint on live video:

| Source        | How it works                                                                                                                                       |
| ------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Webcam**    | The browser sends frames to the endpoint one at a time and draws each result over the live feed                                                    |
| **IP camera** | Enter an `rtsp://` or `rtsps://` URL, including any credentials, and click **Connect**; the endpoint reads the camera and streams each result back |

Live inference uses the endpoint's bound API key, which only a workspace owner can load; for other team members the
webcam captures single frames and **IP camera** is unavailable, as on a model's `Predict` tab. The IP camera must be
reachable from the internet: the endpoint refuses local network addresses such as `192.168.x.x`. Each result is for the
newest frame, so frames are skipped when inference falls behind. Slider changes apply to the next webcam frame and
restart an IP camera stream. Live inference pauses while the browser tab is hidden. Click the preview to capture a
frame, or **Disconnect** to stop viewing the IP camera.

### Background Camera

An endpoint with a [custom CPU and memory size](endpoints.md#update-cpu-and-memory) can keep watching one IP camera
after you disconnect or close the page. Once the connected camera shows results, turn on **Keep running in the
background**. The deployment header shows **Camera on**, and results go to the
[Monitoring tab](monitoring.md#monitoring-tab) as temporary examples and prediction statistics.

- **Settings:** The background camera always uses the default confidence (0.25), IoU (0.5), and the model's training
  image size; the sliders do not apply to it.
- **Cost:** It runs on the endpoint's warm instance at no extra charge; the hourly uptime rate applies whether the
  camera is on or off.
- **Changes:** Turning the camera on, off, or to another camera restarts the endpoint's instance, which keeps the
  endpoint ready but clears its temporary monitoring data.
- **Stopping:** Turn the switch off. Disconnecting or closing the page does not stop it, and resizing the endpoint to
  the default size removes it. If the camera goes offline, the endpoint keeps reconnecting.
- **Endpoint lifecycle:** Stopping the endpoint stops the camera and the charges; starting it again resumes the saved
  camera.

Default-size endpoints offer live webcam and IP camera inference without the background option. To save a background
camera from the API, use the deployment [`camera` action](../api/index.md#update-a-deployment).

### Stream Results from the API

Send an RTSP or RTSPS URL as `source` with the `Accept: text/event-stream` header to a dedicated endpoint URL to
receive results as server-sent events:

```bash
curl -N -X POST \
  "https://YOUR_DEPLOYMENT_URL.run.app/predict" \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -H "Accept: text/event-stream" \
  -F "source=rtsp://user:password@camera.example.com:554/stream" \
  -F "conf=0.25"
```

Each frame event carries `images` in the [response](#response) shape with normalized (0-1) coordinates, a `preview`
JPEG data URL of the frame, and `metadata` with the task and class names. Only `conf`, `iou`, and `imgsz` apply, and
streaming the endpoint's background camera URL uses its default settings. Events with only a `status` carry no frame,
and an event with an `error` message (the camera could not be read, or the endpoint cannot run the model) ends the
stream. The stream also closes when the endpoint restarts or the request reaches its time limit, so reconnect with a
backoff when it ends without an error. The Platform API's deployment predict route and SDK do not stream; send camera
requests to the endpoint URL with its bound API key. A camera `source` without the header returns `400`.

## Dedicated Endpoint API

The **Code** view in the model `Predict` tab contains example Python, JavaScript, and cURL requests, pre-filled with
the confidence, IoU, and image size currently set on the sliders. The URL and key are placeholders until you deploy the
model. If you can edit the model, a **Deploy** button next to the code tabs jumps to its `Deploy` tab. After
deployment, the **Code** view in the deployment page's `Predict` tab fills in that endpoint's URL and, for workspace
owners, its bound API key, ready to copy and run.

### Authentication

Include your API key in requests:

```http
Authorization: Bearer YOUR_API_KEY
```

!!! warning "API Key Required"

    To run inference from your own scripts, notebooks, or apps, include an API key. Generate one in [`Settings > API Keys`](../account/api-keys.md). A dedicated endpoint accepts only the single key it was created with; the shared model API accepts any active key in the workspace, and public models also accept anonymous requests.

### Endpoint

Dedicated endpoints take requests on their own URL:

```http
POST https://YOUR_DEPLOYMENT_URL.run.app/predict
```

Shared inference uses the Platform API with the model's full path:

```http
POST https://api.ultralytics.com/v1/models/{owner}/{project}/{model}/predict
```

Both accept the same `multipart/form-data` body and return the same response shape. With the
[Python SDK](../api/index.md#python-sdk), use `client.models.predict(owner, project, model, body=...)` for shared
inference or `client.deployments.predict(owner, deployment, body=...)` for a dedicated deployment. Both SDK methods call
the Platform API, so its [rate limits](#rate-limits) and request size limit apply. To avoid them, post directly to a
dedicated endpoint URL as shown under [Request](#request). Shared inference example:

```python
from ultralytics_platform import Platform

client = Platform()  # reads ULTRALYTICS_API_KEY
with open("image.jpg", "rb") as f:
    results = client.models.predict("acme-vision", "inspection", "v3", body={"file": f, "conf": 0.25})
```

### Request

=== "Python"

    ```python
    import requests

    url = "https://YOUR_DEPLOYMENT_URL.run.app/predict"
    headers = {"Authorization": "Bearer YOUR_API_KEY"}
    data = {"conf": 0.25, "iou": 0.5, "imgsz": 640}

    with open("image.jpg", "rb") as image_file:
        response = requests.post(url, headers=headers, files={"file": image_file}, data=data)
    print(response.json())
    ```

=== "cURL"

    ```bash
    curl -X POST \
      "https://YOUR_DEPLOYMENT_URL.run.app/predict" \
      -H "Authorization: Bearer YOUR_API_KEY" \
      -F "file=@image.jpg" \
      -F "conf=0.25" \
      -F "iou=0.5" \
      -F "imgsz=640"
    ```

=== "JavaScript"

    ```javascript
    const formData = new FormData();
    formData.append("file", fileInput.files[0]);
    formData.append("conf", "0.25");
    formData.append("iou", "0.5");
    formData.append("imgsz", "640");

    const response = await fetch("https://YOUR_DEPLOYMENT_URL.run.app/predict", {
        method: "POST",
        headers: { Authorization: "Bearer YOUR_API_KEY" },
        body: formData,
    });

    const result = await response.json();
    console.log(result);
    ```

![Ultralytics Platform Predict Tab Code Examples Python Tab](https://cdn.ul.run/i/platform-predict-tab-code-examples-python-tab.avif)

### Request Parameters

{% include "macros/platform-inference-parameters.md" %}

### Response

```json
{
    "images": [
        {
            "shape": [1080, 1920],
            "results": [
                {
                    "class": 0,
                    "name": "person",
                    "confidence": 0.92,
                    "box": { "x1": 100, "y1": 50, "x2": 300, "y2": 400 }
                },
                {
                    "class": 2,
                    "name": "car",
                    "confidence": 0.87,
                    "box": { "x1": 400, "y1": 200, "x2": 600, "y2": 350 }
                }
            ],
            "speed": {
                "preprocess": 1.2,
                "inference": 12.5,
                "postprocess": 2.3
            }
        }
    ],
    "metadata": {
        "imageCount": 1,
        "functionTimeAlive": 1284.51,
        "functionTimeCall": 0.018,
        "task": "detect",
        "version": {
            "ultralytics": "8.x.x",
            "torch": "2.6.0",
            "torchvision": "0.21.0",
            "python": "3.13.0"
        }
    }
}
```

![Ultralytics Platform Predict Tab Json Response View](https://cdn.ul.run/i/platform-predict-tab-json-response-view.avif)

### Response Fields

| Field                           | Type   | Description                                                   |
| ------------------------------- | ------ | ------------------------------------------------------------- |
| `images`                        | array  | List of processed images, one entry per processed video frame |
| `images[].shape`                | array  | Image dimensions [height, width]                              |
| `images[].results`              | array  | List of detections                                            |
| `images[].results[].class`      | int    | Class index (integer ID)                                      |
| `images[].results[].name`       | string | Class name                                                    |
| `images[].results[].confidence` | float  | Detection confidence (0-1)                                    |
| `images[].results[].box`        | object | Bounding box coordinates                                      |
| `images[].semantic_mask`        | object | Per-pixel class map (semantic models only)                    |
| `images[].depth`                | object | Per-pixel depth map (depth models only)                       |
| `images[].speed`                | object | Processing times in milliseconds                              |
| `metadata`                      | object | Image count, service timings, task, and versions              |

### Task-Specific Responses

Response format varies by task:

=== "Detection"

    ```json
    {
        "class": 0,
        "name": "person",
        "confidence": 0.92,
        "box": { "x1": 100, "y1": 50, "x2": 300, "y2": 400 }
    }
    ```

=== "Segmentation"

    ```json
    {
        "name": "person",
        "class": 0,
        "confidence": 0.65,
        "box": { "x1": 1, "y1": 550, "x2": 74, "y2": 872 },
        "segments": { "x": [14, 27, 46, 57, 74, 1], "y": [872, 756, 753, 795, 768, 551] }
    }
    ```

=== "Semantic"

    ```json
    {
        "results": [
            { "class": 0, "name": "road", "pixel_ratio": 0.42 },
            { "class": 1, "name": "building", "pixel_ratio": 0.23 }
        ],
        "semantic_mask": {
            "shape": [1080, 1920],
            "encoding": "png",
            "data": "<base64 PNG>"
        }
    }
    ```

    [Semantic segmentation](../../tasks/semantic.md) returns per-class pixel coverage (`pixel_ratio`, the fraction of image pixels assigned to each class) instead of per-object boxes, alongside `semantic_mask`: a base64-encoded PNG whose pixel values are class indices. Unlike the depth map, the mask is returned at the original image resolution (matching `images[].shape`), so it aligns per-pixel without resizing.

=== "Depth"

    ```json
    {
        "results": [],
        "depth": {
            "shape": [480, 640],
            "encoding": "png",
            "data": "<base64 grayscale PNG>",
            "min": 0.31,
            "max": 79.9,
            "bits": 8
        }
    }
    ```

    [Depth estimation](../../tasks/depth.md) returns a dense per-pixel map instead of per-object results: a base64-encoded grayscale PNG where `depth = pixel × max / divisor` and a pixel value of `0` means no depth. The optional `bits` request parameter selects the quantization — `8` (default, uint8 PNG, divisor 255), `12`, or `16` (uint16 PNG, divisor 65535). The map is returned at model inference resolution (`imgsz`), so resize it to the image dimensions if you need per-pixel alignment. Decode it with any image library:

    ```python
    import base64
    import io

    import numpy as np
    from PIL import Image

    depth = response["images"][0]["depth"]
    pixels = np.asarray(Image.open(io.BytesIO(base64.b64decode(depth["data"]))))
    meters = pixels * depth["max"] / (255.0 if depth["bits"] == 8 else 65535.0)  # 0 = no depth
    ```

=== "Classification"

    ```json
    {
        "results": [
            { "class": 0, "name": "cat", "confidence": 0.95 },
            { "class": 1, "name": "dog", "confidence": 0.03 }
        ]
    }
    ```

    [Classification](../../tasks/classify.md) returns the top 5 classes by confidence, without boxes.

=== "Pose"

    ```json
    {
        "name": "person",
        "class": 0,
        "confidence": 0.86,
        "box": { "x1": 49, "y1": 396, "x2": 239, "y2": 907 },
        "keypoints": {
            "x": [141, 148, 131, 152, 108, 159, 87, 185, 117, 162, 164, 153, 98, 168, 86, 189, 73],
            "y": [445, 436, 436, 440, 439, 491, 492, 568, 567, 568, 551, 641, 643, 752, 753, 860, 862],
            "visible": [0.99, 0.91, 1.0, 0.13, 0.98, 0.99, 1.0, 0.91, 0.96, 0.85, 0.93, 1.0, 1.0, 0.99, 0.99, 1.0, 0.99]
        }
    }
    ```

    The `visible` array contains per-keypoint confidence scores (0-1 floats), not COCO-style 0-2 visibility flags.

=== "OBB"

    ```json
    {
        "class": 0,
        "name": "ship",
        "confidence": 0.89,
        "box": {
            "x1": 105,
            "y1": 48,
            "x2": 295,
            "y2": 55,
            "x3": 290,
            "y3": 395,
            "x4": 110,
            "y4": 402
        }
    }
    ```

## Rate Limits

The shared model API is limited to **300 requests/minute** for each account (shared by all of its API keys), and anonymous requests to a public model to **100 requests/minute** per IP address. The
Platform deployment predict route (`POST /v1/deployments/{owner}/{deployment}/predict`) shares the account limit. When
throttled, the API returns `429` with a `Retry-After` header. See the full
[rate-limit reference](../api/index.md#rate-limits) for all endpoint categories.

!!! tip "Need More Throughput?"

    Requests sent directly to a [dedicated endpoint](endpoints.md) do not pass through the Platform API rate limiter. The endpoint still sheds load with `429` and a `Retry-After` header when it is temporarily at capacity. For high-volume local inference, see the [Predict mode guide](../../modes/predict.md).

## Error Handling

Common error responses:

| Code | Message             | Solution                                                                                                                                                   |
| ---- | ------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 400  | Invalid image       | Check file format, or that the model has trained weights                                                                                                   |
| 401  | Unauthorized        | Verify API key                                                                                                                                             |
| 404  | Model not found     | Check the owner, project, and model names                                                                                                                  |
| 413  | Input too large     | Reduce the file size below the endpoint limit; for a [video](#can-i-run-inference-on-video) that takes too long, send a shorter clip or raise `vid_stride` |
| 429  | Rate limited        | Wait and retry, or send requests directly to a [dedicated endpoint](endpoints.md)                                                                          |
| 500  | Server error        | Retry request                                                                                                                                              |
| 503  | Service unavailable | Predict service starting up or unreachable; wait briefly and retry                                                                                         |

## FAQ

### Can I run inference on video?

Both inference methods accept video files:

- **Dedicated endpoints** accept video files directly. Supported formats (up to 32 MB per request): ASF, AVI, GIF, M4V, MKV, MOV, MP4, MPEG, MPG, TS, WEBM, WMV. Results are returned per processed frame, and a request may run for up to 1 hour. See [dedicated endpoints](endpoints.md#request-parameters) for details.
- **Shared inference** (`POST /v1/models/{owner}/{project}/{model}/predict`) uses the same predict service and accepts
  the same video formats, but it suits only short clips: requests are limited to about 4.5 MB, and a video that takes
  more than 25 seconds to process returns `413`. Send a shorter clip, or raise `vid_stride` (up to 3600) to process only
  every Nth frame. The browser **Predict** tab uploads images only, so use a [dedicated endpoint](endpoints.md) for
  video files, or [Live Camera Inference](#live-camera-inference) for a webcam or IP camera.

Depth models do not accept video files.

### How do I get the annotated image?

In the **Predict** tab, the download button over the preview saves the current result as an annotated JPEG. The API
itself returns JSON predictions. To visualize those:

1. Use predictions to draw boxes locally
2. Run the model locally with Ultralytics and save the annotated result with `save()` (or get an array with `plot()`):

```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
results = model("image.jpg")
results[0].save("annotated.jpg")
```

See the [Predict mode documentation](../../modes/predict.md) for the full results API and visualization options.

### What's the maximum image size?

- **Predict tab limit**: 10 MB
- **Shared inference API limit**: about 4.5 MB per request, including through the Python SDK
- **Dedicated endpoint limit**: 32 MB per request sent directly to the endpoint URL

Images whose longest side exceeds the selected `Image Size` are shrunk in the browser while preserving aspect ratio, unless the browser cannot decode them ([Upload Image](#upload-image)). Requests you send yourself are not resized, so requests above the limit are rejected with `413`.

### Can I run batch inference?

The current API processes one image per request. For batch:

1. Send separate requests for each image
2. Distribute requests across dedicated endpoints when appropriate
3. Use [local inference for large batches](https://www.ultralytics.com/blog/using-ultralytics-yolo11-to-run-batch-inferences)

!!! example "Batch Inference with Python"

    ```python
    import concurrent.futures

    import requests

    url = "https://YOUR_DEPLOYMENT_URL.run.app/predict"
    headers = {"Authorization": "Bearer YOUR_API_KEY"}
    images = ["img1.jpg", "img2.jpg", "img3.jpg"]


    def predict(image_path):
        with open(image_path, "rb") as f:
            return requests.post(url, headers=headers, files={"file": f}).json()


    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(predict, images))
    ```
