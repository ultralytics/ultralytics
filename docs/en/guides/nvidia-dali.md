---
title: NVIDIA DALI GPU Preprocessing for YOLO
comments: true
description: Decode and preprocess images for Ultralytics YOLO26 on the GPU with NVIDIA DALI. Pipelines that match Ultralytics preprocessing for all seven tasks, video frames, speed against CPU preprocessing, and a DALI and TensorRT ensemble on Triton.
keywords: YOLO26, NVIDIA DALI, Ultralytics, GPU preprocessing, letterbox, nvJPEG, DALIGenericIterator, TensorRT, Triton Inference Server, ensemble, trtexec, video inference
---

# GPU-Accelerated Preprocessing with NVIDIA DALI

[NVIDIA DALI](https://docs.nvidia.com/deeplearning/dali/user-guide/docs/index.html) (Data Loading Library) decodes and [preprocesses](https://www.ultralytics.com/glossary/data-preprocessing) images on NVIDIA GPUs. Ultralytics YOLO26 accepts the result as a GPU `torch.Tensor`: [`model.predict(tensor)`](../modes/predict.md) skips its own resize, padding and normalization and runs the model on the tensor as it is. This page gives a DALI pipeline that prepares images the way [Ultralytics YOLO26](../models/yolo26.md) does for each task, measures when it is faster than the CPU path, and serves it in front of a [TensorRT](../integrations/tensorrt.md) engine in [Triton Inference Server](triton-inference-server.md).

## At a Glance

| Property         | Details                                                                                                                                                                                     |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Pipeline         | `fn.readers.file` or `fn.external_source` → `fn.decoders.image` (nvJPEG) → `fn.resize` → `fn.crop` → `fn.crop_mirror_normalize`, returning a BCHW float32 RGB tensor in `[0, 1]` on the GPU |
| Model artifact   | Any Ultralytics YOLO26 model that `YOLO()` loads, such as `yolo26n.pt` or a [TensorRT](../integrations/tensorrt.md) `.engine`; on Triton, an FP16 ONNX export built into a TensorRT plan    |
| Ultralytics code | `model.predict(tensor)`; results are in the pixels of the preprocessed tensor, and `scale_boxes` maps boxes back to the original image                                                      |
| Runs on          | Linux with an NVIDIA GPU (ran on x86-64 with an RTX PRO 6000 Blackwell); DALI has no Windows or macOS packages; see [Limitations](#limitations-and-troubleshooting) for Jetson              |
| Vendor stack     | `nvidia-dali-cuda130` 2.4.0; `nvcr.io/nvidia/tritonserver:26.11-py3` for the Triton ensemble, versions in the [Quickstart](#quickstart)                                                     |
| Tasks            | All seven with `model.predict()`, each with its own resize; see [Supported Tasks](#supported-tasks). The Triton ensemble ran detect                                                         |

## Quickstart

Install Ultralytics and DALI in a virtual environment:

```bash
pip install ultralytics nvidia-dali-cuda130
```

`nvidia-dali-cuda130` needs a Turing or newer GPU and an NVIDIA driver r580 or newer. For older GPUs (Maxwell to Volta on x86-64, Volta on aarch64) or drivers r525 to r575, install `nvidia-dali-cuda120` instead. Both packages are on PyPI; NVIDIA's [support matrix](https://docs.nvidia.com/deeplearning/dali/user-guide/docs/support_matrix.html) lists the GPU and driver requirements.

| Requirement                         | Version                                                                                                                                                                                           |
| ----------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Operating system                    | Linux x86-64 or aarch64 SBSA (`manylinux_2_28` wheels); ran Ubuntu 24.04 on x86-64                                                                                                                |
| NVIDIA GPU and driver               | `cuda130`: compute capability 7.5 or newer, driver r580 or newer; `cuda120`: 5.0 or newer on x86-64 and 7.0 or newer on aarch64, r525 or newer; ran an RTX PRO 6000 Blackwell with driver 595.84  |
| Python                              | DALI 2.4.0: `>=3.10,<3.16`; ran 3.10, 3.12 and 3.15. On Python 3.9, DALI 1.53.0 ran the detect pipeline on `bus.jpg`                                                                              |
| `nvidia-dali-cuda130` or `-cuda120` | ran 2.4.0 of both; `cuda120` ran next to PyTorch built for CUDA 13.2                                                                                                                              |
| `ultralytics`                       | ran 8.4.231 with PyTorch 2.15.0+cu132                                                                                                                                                             |
| Triton (optional)                   | `nvcr.io/nvidia/tritonserver:26.11-py3` (`sha256:cdd351866b6dfbbae6abefee8bab47f2808cd0be33b6fb7825c6f591e5cb11e9`): Triton 2.75.0, TensorRT 11.5.0.61, DALI backend 2.4.0; `tritonclient` 2.75.0 |

Save the DALI pipeline for Ultralytics YOLO below as `yolo_dali.py`. `yolo_file_pipeline` reads image files, decodes them on the GPU, and returns each batch as YOLO input together with the original image shapes:

```python
from nvidia import dali
from nvidia.dali import fn, types


def yolo_preprocess(images, size=640, task="detect"):
    """Resize, pad and normalize decoded RGB images on the GPU the way Ultralytics YOLO prepares them for a task."""
    if task == "classify":  # resize the shorter side to size, then center crop size x size
        images = fn.resize(images, resize_shorter=size)
        images = fn.crop(images, crop=(size, size))
    elif task == "depth":  # stretch to size x size, no padding
        images = fn.resize(images, resize_x=size, resize_y=size, antialias=False)
    else:  # letterbox: keep the aspect ratio, then pad both sides with 114
        images = fn.resize(
            images, resize_x=size, resize_y=size, mode="not_larger", antialias=False, subpixel_scale=False
        )
        images = fn.crop(images, crop=(size, size), out_of_bounds_policy="pad", fill_values=114, rounding="truncate")
    return fn.crop_mirror_normalize(images, dtype=types.FLOAT, output_layout="CHW", std=[255.0, 255.0, 255.0])


@dali.pipeline_def(batch_size=8, num_threads=4, device_id=0)
def yolo_file_pipeline(files, size=640, task="detect"):
    """Read image files, decode them on the GPU, and return YOLO input tensors with each original (h, w, c) shape."""
    encoded, _ = fn.readers.file(files=files, name="Reader")
    images = fn.decoders.image(encoded, device="mixed", output_type=types.RGB, jpeg_fancy_upsampling=True)
    return yolo_preprocess(images, size, task), fn.peek_image_shape(encoded)
```

Run Ultralytics YOLO26 on images that DALI decodes and preprocesses on the GPU:

```python
from nvidia.dali.plugin.base_iterator import LastBatchPolicy
from nvidia.dali.plugin.pytorch import DALIGenericIterator
from yolo_dali import yolo_file_pipeline

from ultralytics import YOLO
from ultralytics.utils import ASSETS
from ultralytics.utils.ops import scale_boxes

model = YOLO("yolo26n.pt")
files = [str(ASSETS / "bus.jpg"), str(ASSETS / "zidane.jpg")]  # your image paths

pipe = yolo_file_pipeline(files=files, size=640)
pipe.build()
loader = DALIGenericIterator(
    pipe, ["images", "shapes"], reader_name="Reader", last_batch_policy=LastBatchPolicy.PARTIAL
)
for batch in loader:
    results = model.predict(batch[0]["images"], verbose=False)
    for result, (h, w, _) in zip(results, batch[0]["shapes"].tolist()):
        boxes = scale_boxes((640, 640), result.boxes.xyxy.clone(), (h, w))  # letterbox pixels to original pixels
        print(result.verbose(), boxes[0].round().tolist())
```

The model reports `4 persons, 1 bus` for `bus.jpg` and `2 persons, 1 tie` for `zidane.jpg`, the same objects as `YOLO("yolo26n.pt").predict("bus.jpg", rect=False)`. `LastBatchPolicy.PARTIAL` returns the two images once; see [Limitations](#limitations-and-troubleshooting) for the default.

## Supported Tasks

Every Ultralytics YOLO26 task runs on DALI input when `size` is the model's training `imgsz` and `task` selects the resize that Ultralytics uses for it. The last column compares each prediction with the same image preprocessed by Ultralytics on the CPU, both sent to `model.predict()` as tensors on the same GPU:

| Task                             | Model              | `size` | `task`       | DALI vs Ultralytics preprocessing                                  |
| -------------------------------- | ------------------ | ------ | ------------ | ------------------------------------------------------------------ |
| [Detect](../tasks/detect.md)     | `yolo26n.pt`       | 640    | `"detect"`   | same 4 persons and 1 bus; box IoU ≥ 0.998, confidence within 0.001 |
| [Segment](../tasks/segment.md)   | `yolo26n-seg.pt`   | 640    | `"segment"`  | same objects; mask IoU ≥ 0.998                                     |
| [Semantic](../tasks/semantic.md) | `yolo26n-sem.pt`   | 1024   | `"semantic"` | 99.9% of pixels in the same class                                  |
| [Depth](../tasks/depth.md)       | `yolo26n-depth.pt` | 768    | `"depth"`    | mean relative depth difference 0.1%; with the letterbox branch 24% |
| [Classify](../tasks/classify.md) | `yolo26n-cls.pt`   | 224    | `"classify"` | same top-1 class on all 12 test images; probabilities within 0.12  |
| [Pose](../tasks/pose.md)         | `yolo26n-pose.pt`  | 640    | `"pose"`     | same 4 persons; keypoints within 0.4 px                            |
| [OBB](../tasks/obb.md)           | `yolo26n-obb.pt`   | 1024   | `"obb"`      | same 164 ships and 1 harbor; box IoU ≥ 0.993                       |

The comparison used `bus.jpg`, and `boats.jpg` for OBB. With `size=640`, the OBB model trained at 1024 found 168 objects on `boats.jpg` instead of 165. YOLO11n detection matched as YOLO26n did (box IoU ≥ 0.998). The classify branch resizes with DALI's filter instead of PIL's: its input differed from Ultralytics' by up to 158/255, the top-1 class stayed the same, and the fifth class on `bus.jpg` changed.

## Export for DALI

DALI's output is the input tensor of the model: BCHW, RGB, float32 in `[0, 1]`, on the GPU, with height and width equal to `size`. Ultralytics YOLO26 takes it with a `.pt` model or an exported model; this page ran `.pt` models, TensorRT `.engine` files and, on Triton, an ONNX export built into a TensorRT plan. The export's `imgsz` must match the pipeline, its `batch` need not:

- **`imgsz`**: export at the `size` the pipeline produces, which is the model's training size from [Supported Tasks](#supported-tasks). A TensorRT engine exported without `dynamic=True` stops with `AssertionError: input size torch.Size([1, 3, 1024, 1024]) not equal to max model size (1, 3, 640, 640)` on another size. A `.pt` model or a `dynamic=True` engine accepts it without an error and predicts differently: 30 objects instead of 36 on 8 COCO images at `size=1024`.
- **`batch`**: the [batch size](https://www.ultralytics.com/glossary/batch-size) of the export does not limit DALI's; a TensorRT engine exported with the default `batch=1` ran DALI batches of 8, which Ultralytics splits into runs of one image; an engine exported with `batch=8, dynamic=True` ran each batch of 8 in one call.

For Triton, export Ultralytics YOLO26 with `nms=False` so the TensorRT plan returns `(batch, max_det, 6)`, `(batch, 1000, 6)` by default; see [Step 2](#step-2-build-the-tensorrt-engine). [TensorRT](../integrations/tensorrt.md) covers the other export arguments and precisions.

## Match Ultralytics Preprocessing

The letterbox branch of `yolo_preprocess` reproduces [`LetterBox`](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/data/augment.py) with its default `center=True`, as [`predictor.py`](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/engine/predictor.py) uses it: scale by `r = min(640 / h, 640 / w)`, resize to `(round(w * r), round(h * r))` with OpenCV's bilinear filter, and pad both sides with gray `114`. Four DALI arguments differ from their defaults to match it:

| Argument                                    | Without it, on the 12 test images                                                                                                                                                         |
| ------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `jpeg_fancy_upsampling=True` in the decoder | nvJPEG upsamples JPEG color differently from OpenCV: the input differed by up to 34/255. PNG and grayscale JPEG were the same either way                                                  |
| `antialias=False` in `fn.resize`            | DALI filters an image it shrinks, OpenCV's `INTER_LINEAR` does not: up to 176/255 on a 3000-pixel-wide, 20-pixel-high image                                                               |
| `subpixel_scale=False` in `fn.resize`       | DALI samples with the exact scale instead of the rounded output size: up to 96/255 on the same image                                                                                      |
| `rounding="truncate"` in `fn.crop`          | with odd padding, DALI puts the extra pixel on the left or top: a 333-pixel-wide, 1001-pixel-high image moved one pixel to the right (202/255), and one of its 3 persons was not detected |

With all four, DALI's input differs from `LetterBox` by at most 1/255 on every test image, including odd sizes, upscaled, grayscale, and PNG with alpha. Without the first, third and fourth, it differed by up to 202/255.

With a `.pt` model or a `dynamic=True` export, `predict()` uses `rect=True` by default: when all images in a batch have the same shape, it letterboxes them to the smallest rectangle that fits, 640 pixels high and 480 wide for `bus.jpg`. DALI's 640x640 tensor matches `rect=False`, which exports without `dynamic=True` always use. Against the default `rect=True`, the boxes on `bus.jpg` differed with IoU down to 0.976 and confidence by up to 0.10.

### Map Results Back to the Original Image

Ultralytics treats the tensor as the original image, so `result.orig_shape` is `(640, 640)` and boxes, masks and keypoints are in the pixels of the letterboxed tensor. [`scale_boxes`](../reference/utils/ops.md) maps boxes back with the rounding that `LetterBox` uses, as in the Quickstart; use `scale_coords` for keypoints, and pass `xywh=True` for OBB `xywhr` boxes. `fn.peek_image_shape` gives each original `(h, w, 3)` without decoding the image. On `bus.jpg`, the mapped boxes matched `YOLO("yolo26n.pt").predict("bus.jpg", rect=False)` with IoU ≥ 0.997. For depth, resize the depth map to the original size; the `"depth"` branch stretches the image instead of padding it.

## Video Streams

DALI can preprocess frames that [OpenCV](https://www.ultralytics.com/glossary/opencv), GStreamer or a camera SDK has already decoded. Run Ultralytics YOLO26 on video frames that DALI letterboxes on the GPU:

```python
import cv2
from nvidia import dali
from nvidia.dali import fn, types
from nvidia.dali.plugin.pytorch import DALIGenericIterator
from yolo_dali import yolo_preprocess

from ultralytics import YOLO


def read_frames(source):
    """Yield BGR frames from a video file, camera index, or stream URL until it ends."""
    cap = cv2.VideoCapture(source)
    while True:
        ok, frame = cap.read()
        if not ok:
            cap.release()
            return
        yield frame


@dali.pipeline_def(batch_size=1, num_threads=4, device_id=0)
def yolo_frame_pipeline(source, size=640):
    """Copy each OpenCV frame to the GPU, convert BGR to RGB, and letterbox it."""
    frames = fn.external_source(source=source, batch=False, layout="HWC")
    frames = fn.color_space_conversion(frames.gpu(), image_type=types.BGR, output_type=types.RGB)
    return yolo_preprocess(frames, size)


model = YOLO("yolo26n.engine")  # yolo export model=yolo26n.pt format=engine
pipe = yolo_frame_pipeline(source=read_frames("video.mp4"))
pipe.build()
for batch in DALIGenericIterator(pipe, ["images"]):
    result = model.predict(batch[0]["images"], verbose=False)[0]
    print(result.verbose())
```

`fn.external_source` pulls frames from the generator, so the loop ends when the video ends, and each frame is copied to the GPU once. On the first frame of a 1080p clip it printed `3 persons, 1 chair`; in an earlier run on another 1080p clip, every frame gave the same boxes as `YOLO("yolo26n.engine").predict(frame)`, within 0.0001 pixels. See [Performance](#performance) before you use DALI for this: on decoded frames it was not faster than Ultralytics' own preprocessing.

## Triton Inference Server with DALI

A Triton ensemble runs DALI and a TensorRT engine on the server: the client sends encoded JPEG or PNG bytes and receives detections, with no image processing on the client. The ensemble below serves Ultralytics YOLO26n detection; [Triton Inference Server](triton-inference-server.md) covers the container, GPU access, and serving Ultralytics models without DALI through `YOLO("http://...")`.

### Model Repository Structure

```text
model_repository/
├── dali_preprocessing/
│   ├── 1/
│   │   └── model.dali
│   └── config.pbtxt
├── yolo_trt/
│   ├── 1/
│   │   └── model.plan
│   └── config.pbtxt
└── ensemble_dali_yolo/
    ├── 1/                  # Empty directory (required by Triton)
    └── config.pbtxt
```

### Step 1: Create the DALI Pipeline

Serialize the Ultralytics YOLO DALI pipeline for the Triton DALI backend from the directory that holds `yolo_dali.py`:

```python
from pathlib import Path

from nvidia import dali
from nvidia.dali import fn, types
from yolo_dali import yolo_preprocess


@dali.pipeline_def(batch_size=8, num_threads=4, device_id=0)
def triton_pipeline():
    """Decode the encoded images that Triton receives and letterbox them to 640x640."""
    encoded = fn.external_source(device="cpu", name="DALI_INPUT_0")
    images = fn.decoders.image(encoded, device="mixed", output_type=types.RGB, jpeg_fancy_upsampling=True)
    return yolo_preprocess(images, size=640)


Path("model_repository/dali_preprocessing/1").mkdir(parents=True, exist_ok=True)
Path("model_repository/ensemble_dali_yolo/1").mkdir(parents=True, exist_ok=True)  # empty version dir
triton_pipeline().serialize(filename="model_repository/dali_preprocessing/1/model.dali")
```

### Step 2: Build the TensorRT Engine

Export Ultralytics YOLO26n to FP16 ONNX with a dynamic batch of up to 8 and the NMS-free YOLO26 output (`nms=False`, `(batch, 1000, 6)`):

```python
from ultralytics import YOLO

YOLO("yolo26n.pt").export(format="onnx", imgsz=640, quantize=16, batch=8, dynamic=True, nms=False)
```

Build the TensorRT plan with `trtexec` from the Triton container itself, so that the plan and the server use the same TensorRT version:

```bash
mkdir -p model_repository/yolo_trt/1
docker run --rm --device nvidia.com/gpu=all --user "$(id -u):$(id -g)" -v "$PWD":/work -w /work \
  nvcr.io/nvidia/tritonserver:26.11-py3 trtexec --onnx=yolo26n.onnx \
  --saveEngine=model_repository/yolo_trt/1/model.plan \
  --minShapes=images:1x3x640x640 --optShapes=images:8x3x640x640 --maxShapes=images:8x3x640x640
```

`trtexec` built the plan from the FP16 ONNX without a precision flag, and its detections matched the ONNX export (see Step 4). An Ultralytics `.engine` file with its [metadata header stripped](../integrations/tensorrt.md#load-the-engine-outside-ultralytics) should also load when it was built with the container's exact TensorRT version; this was not run, and a different patch version fails (see [Limitations](#limitations-and-troubleshooting)).

### Step 3: Configure Triton

**dali_preprocessing/config.pbtxt:**

```protobuf
name: "dali_preprocessing"
backend: "dali"
max_batch_size: 8
input [
  {
    name: "DALI_INPUT_0"
    data_type: TYPE_UINT8
    dims: [ -1 ]
  }
]
output [
  {
    name: "DALI_OUTPUT_0"
    data_type: TYPE_FP32
    dims: [ 3, 640, 640 ]
  }
]
```

**yolo_trt/config.pbtxt:**

```protobuf
name: "yolo_trt"
platform: "tensorrt_plan"
max_batch_size: 8
input [
  {
    name: "images"
    data_type: TYPE_FP32
    dims: [ 3, 640, 640 ]
  }
]
output [
  {
    name: "output0"
    data_type: TYPE_FP32
    dims: [ 1000, 6 ]
  }
]
```

**ensemble_dali_yolo/config.pbtxt:**

```protobuf
name: "ensemble_dali_yolo"
platform: "ensemble"
max_batch_size: 8
input [
  {
    name: "INPUT"
    data_type: TYPE_UINT8
    dims: [ -1 ]
  }
]
output [
  {
    name: "OUTPUT"
    data_type: TYPE_FP32
    dims: [ 1000, 6 ]
  }
]
ensemble_scheduling {
  step [
    {
      model_name: "dali_preprocessing"
      model_version: -1
      input_map {
        key: "DALI_INPUT_0"
        value: "INPUT"
      }
      output_map {
        key: "DALI_OUTPUT_0"
        value: "preprocessed_image"
      }
    },
    {
      model_name: "yolo_trt"
      model_version: -1
      input_map {
        key: "images"
        value: "preprocessed_image"
      }
      output_map {
        key: "output0"
        value: "OUTPUT"
      }
    }
  ]
}
```

!!! info "How Ensemble Mapping Works"

    The ensemble connects models through **virtual tensor names**. The `output_map` value `"preprocessed_image"` in the DALI step matches the `input_map` value `"preprocessed_image"` in the TensorRT step. These are arbitrary names that link one step's output to the next step's input — they don't need to match any model's internal tensor names.

### Step 4: Start Triton and Send Requests

Start Triton Inference Server with the Ultralytics YOLO model repository and wait until the three models are loaded:

```bash
docker run -d --rm --name triton-dali --device nvidia.com/gpu=all -p 8000:8000 \
  -v "$PWD/model_repository":/models nvcr.io/nvidia/tritonserver:26.11-py3 tritonserver --model-repository=/models
until curl -sf localhost:8000/v2/health/ready; do sleep 1; done # wait until all three models are loaded
```

Send an image to the Ultralytics YOLO26 ensemble with the Triton HTTP client, installed with `pip install "tritonclient[http]"`:

```python
import numpy as np
import tritonclient.http as httpclient

from ultralytics.utils import ASSETS
from ultralytics.utils.ops import scale_boxes

client = httpclient.InferenceServerClient(url="localhost:8000")

encoded = np.fromfile(ASSETS / "bus.jpg", dtype=np.uint8)[None]  # JPEG bytes, batch of 1
inputs = [httpclient.InferInput("INPUT", encoded.shape, "UINT8")]
inputs[0].set_data_from_numpy(encoded)
result = client.infer(model_name="ensemble_dali_yolo", inputs=inputs)

detections = result.as_numpy("OUTPUT")[0]  # (1000, 6): x1, y1, x2, y2, confidence, class in 640x640 pixels
detections = detections[detections[:, 4] > 0.25]  # the YOLO26 nms=False head needs no NMS, only a confidence threshold
boxes = scale_boxes((640, 640), detections[:, :4].copy(), (1080, 810))  # bus.jpg is 810x1080 (w x h)
print(f"{len(detections)} objects, classes {detections[:, 5].astype(int).tolist()}, first box {boxes[0].round()}")
```

The client prints 5 objects with classes `[5, 0, 0, 0, 0]` (a bus and four persons) and a first box of about `[5, 229, 807, 749]` in `bus.jpg` pixels. The ensemble's detections matched the same FP16 ONNX export run with `YOLO("yolo26n.onnx")`: the same 5 objects, confidence within 0.002. Stop the server with `docker stop triton-dali`.

`YOLO("http://...")` cannot call this ensemble: Ultralytics sends a letterboxed `(1, 3, 640, 640)` image tensor, while the ensemble expects encoded image bytes. To send several images in one request, pad the encoded byte arrays to the longest one with zeros, because Triton needs one shape per batch; two JPEGs of different length padded this way returned 5 and 3 objects.

## Performance

DALI was faster when it also decoded the images, and not faster on frames that were already decoded. Ultralytics YOLO26n as an FP32 TensorRT engine (exported with `batch=8, dynamic=True` for the file rows and with the defaults for the frame row) on an RTX PRO 6000 Blackwell, with the Python process limited to 8 or 2 cores of an AMD EPYC 9655:

| Input                                                | Ultralytics path                             | DALI path              | DALI vs Ultralytics, 8 cores | 2 cores          |
| ---------------------------------------------------- | -------------------------------------------- | ---------------------- | ---------------------------- | ---------------- |
| 500 COCO val2017 JPEG files (about 640x480), batch 8 | `model.predict(folder, batch=8, rect=False)` | Quickstart pipeline    | 1.3 to 1.4 times             | 2.7 to 3.0 times |
| 300 JPEG files of 1080p frames, batch 8              | `model.predict(folder, batch=8, rect=False)` | Quickstart pipeline    | 2.4 to 2.7 times             | 5.2 to 5.8 times |
| 563 1080p frames decoded by OpenCV, one at a time    | `model.predict(frame)`                       | Video Streams pipeline | 86 to 95% of the frame rate  | 91 to 96%        |

DALI moves JPEG decoding, which OpenCV does on the CPU, to the GPU; the gain grew with the image size and as the CPU cores were cut. On decoded frames, Ultralytics' own preprocessing took 0.54 to 0.59 ms per 1080p frame. The Ultralytics path used `rect=False`, so both paths ran the model at 640x640 and found nearly the same objects: 2,216 against 2,218 on the COCO images and 631 on both for the 1080p files. With the default `rect=True`, the Ultralytics path letterboxed the 1080p files to 640x384 and was 8 to 11% faster with 8 cores; with 2 cores and on the COCO images the difference was within run-to-run variation. Measured with `ultralytics` 8.4.231, DALI 2.4.0, PyTorch 2.15.0+cu132 and `tensorrt-cu13` 11.5.0.63, two passes per case that differed by up to 8%; frames per second exclude the first batch or the first 30 frames.

## Limitations and Troubleshooting

- **`Assert on "SizeImpl() > 0" failed: No files found.`** when the pipeline is built: `fn.readers.file(file_root=...)` expects one subfolder per label and does not read images placed directly in the folder. Pass the image paths with `files=`, as `yolo_file_pipeline` does.
- **`Attempted to peek the data batch that doesn't exist. Add more elements to the DALI input operator.`** on the second `pipe.run()`: a pipeline fed with `pipe.feed_input()` once per `run()` needs `prefetch_queue_depth=1` in `@dali.pipeline_def`, because the default of 2 expects two batches in advance. The generator source in [Video Streams](#video-streams) avoids it.
- **Repeated results at the end of a folder**: `DALIGenericIterator` defaults to `LastBatchPolicy.FILL`, which fills the last batch with copies of earlier images; the Quickstart without `last_batch_policy` printed 8 results for 2 images. Pass `last_batch_policy=LastBatchPolicy.PARTIAL`.
- **`ValueError: torch.Tensor inputs should be BCHW i.e. shape(1, 3, 640, 640) divisible by stride 32. Input shape(2, 3, 650, 650) is incompatible.`**: `size` must be a multiple of 32.
- **`The engine plan file is not compatible with this version of TensorRT, expecting library version 11.5.0.61`** in the Triton log, and `failed to load all models`: the plan was built with another TensorRT version. A `yolo26n.engine` exported with `tensorrt-cu13` 11.5.0.63 from PyPI failed this way in `tritonserver:26.11-py3`, which has TensorRT 11.5.0.61. Build the plan with `trtexec` in the same container, as in [Step 2](#step-2-build-the-tensorrt-engine).
- **Memory with several DALI instances in Triton**: the [DALI backend](https://github.com/triton-inference-server/dali_backend) warns that an `instance_group` with `count` above 1 for the DALI model can use much more memory and recommends the default instance group. This was not run for this page.
- **Windows, macOS and Jetson**: DALI publishes Linux wheels only. NVIDIA's support matrix lists no prebuilt wheel for [NVIDIA Jetson](nvidia-jetson.md) Xavier or Orin, where DALI can be built from source; Jetson Thor uses the `cuda130` aarch64 SBSA wheel. Jetson and aarch64 servers were not run for this page.

For other errors, see the [Common Issues guide](yolo-common-issues.md).

## About NVIDIA DALI

[NVIDIA DALI](https://github.com/NVIDIA/DALI) is an open-source library for GPU-accelerated data loading and augmentation, used for training input pipelines as well as inference preprocessing; it runs with PyTorch, JAX and TensorFlow and as a backend of [Triton Inference Server](https://github.com/triton-inference-server/dali_backend). For per-operator GPU image processing in your own code instead of a pipeline, NVIDIA also publishes [CV-CUDA](https://github.com/CVCUDA/CV-CUDA).

## FAQ

### Is NVIDIA DALI faster than Ultralytics YOLO preprocessing?

Ultralytics YOLO26 with DALI was faster on JPEG files, because DALI decodes them on the GPU, and not faster on video frames that OpenCV had already decoded. See [Performance](#performance) for the numbers and conditions.

### Does DALI preprocessing give the same predictions as Ultralytics YOLO?

Ultralytics YOLO26 gives nearly the same detections, masks, semantic masks, depth, top-1 class, keypoints and oriented boxes on DALI input as on its own preprocessing when the pipeline sets the four arguments in [Match Ultralytics Preprocessing](#match-ultralytics-preprocessing) and uses the task's resize from [Supported Tasks](#supported-tasks). Compare with `rect=False`; see [Match Ultralytics Preprocessing](#match-ultralytics-preprocessing).

### Can I use DALI with PyTorch models, not just TensorRT?

Yes: Ultralytics YOLO runs the DALI tensor with [PyTorch](https://www.ultralytics.com/glossary/pytorch) `.pt` models, as in the Quickstart, and with TensorRT engines, as in [Video Streams](#video-streams). [Export for DALI](#export-for-dali) lists the export arguments that must match the pipeline.

### What is the difference between `fn.pad` and `fn.crop` for padding?

Ultralytics YOLO pads both sides of the image, and DALI's `fn.pad` pads only the end of each axis, the right and bottom of an image. `fn.crop` with `out_of_bounds_policy="pad"` and a crop window larger than the image pads both sides, and `rounding="truncate"` puts an odd extra pixel on the same side as `LetterBox`.
