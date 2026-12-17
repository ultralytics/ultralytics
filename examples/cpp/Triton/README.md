# Ultralytics YOLO Triton Inference in C++

<img alt="C++" src="https://img.shields.io/badge/C%2B%2B-20-00599C.svg?logo=cplusplus&logoColor=white"> <img alt="NVIDIA Triton" src="https://img.shields.io/badge/NVIDIA%20Triton-76B900.svg?logo=nvidia&logoColor=white"> <img alt="OpenCV" src="https://img.shields.io/badge/OpenCV-5C3EE8.svg?logo=opencv&logoColor=white"> <img alt="gRPC" src="https://img.shields.io/badge/gRPC-244c5a.svg?logo=google&logoColor=white">

A C++ gRPC client that runs **every [Ultralytics YOLO](https://docs.ultralytics.com) model generation** against a model served by the [NVIDIA Triton Inference Server](https://github.com/triton-inference-server/server). The client reads the input/output layout from the model metadata, infers the task from the output shapes, and shares its post-processing with the other C++ examples — so the same binary handles detection, segmentation, Ultralytics YOLO26 semantic segmentation, classification, pose, and OBB.

## ✨ Features

- **Tasks:** [detect](https://docs.ultralytics.com/tasks/detect), [segment](https://docs.ultralytics.com/tasks/segment), Ultralytics YOLO26 [semantic segmentation](https://docs.ultralytics.com/tasks/semantic), [classify](https://docs.ultralytics.com/tasks/classify), [pose](https://docs.ultralytics.com/tasks/pose), and [OBB](https://docs.ultralytics.com/tasks/obb) (not [depth](https://docs.ultralytics.com/tasks/depth)).
- **All generations:** [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8), [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11), and [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26). Grid outputs (YOLOv8/11, or a default YOLO26 export) and NMS-free YOLO26 outputs (`nms=False`) are detected automatically from the tensor shape.
- **FP16 and FP32:** the input and output datatypes are read from the model metadata, so half-precision ([FP16](https://www.ultralytics.com/glossary/half-precision)) and full-precision models both work with no flags.
- **Seamless Triton integration:** communicates with the server over gRPC for efficient, scalable model serving.
- **Simple CLI:** choose the server URL, model name, source image, and thresholds at runtime — no recompiling.

## 📋 Dependencies

Ensure you have the following dependencies installed before proceeding:

| Dependency              | Version | Description                                   |
| ----------------------- | ------- | --------------------------------------------- |
| Triton Inference Server | 22.06+  | Running with a deployed YOLO model            |
| Triton Client libraries | 2.75    | Required for communication with Triton Server |
| C++ compiler            | C++ 20  | For compiling the C++ client application      |
| OpenCV library          | >=4.7   | For image processing and visualization        |
| CMake                   | 3.13+   | For building the project                      |

The client libraries below are built for Ubuntu 24.04, whose `libopencv-dev` package is OpenCV 4.6, so build [OpenCV](https://github.com/opencv/opencv) 4.7 or newer from source.

For more information on Triton, see the [NVIDIA Triton Inference Server documentation](https://github.com/triton-inference-server/server) and explore [model deployment options with Ultralytics](https://docs.ultralytics.com/guides/model-deployment-options).

## 📦 Deploying a Model

Export a supported model, then add it to a Triton [model repository](https://github.com/triton-inference-server/server/blob/main/docs/user_guide/model_repository.md). ONNX is a convenient serving format; the client reads the input and output tensor names from the model metadata.

```bash
yolo export model=yolo26n.pt format=onnx opset=12              # detect   (add nms=False for NMS-free output)
yolo export model=yolo26n-seg.pt format=onnx opset=12          # segment
yolo export model=yolo26n-sem.pt format=onnx opset=12          # semantic
yolo export model=yolo26n-cls.pt format=onnx opset=12          # classify
yolo export model=yolo26n-pose.pt format=onnx opset=12         # pose
yolo export model=yolo26n-obb.pt format=onnx opset=12          # obb
yolo export model=yolo11n.pt format=onnx opset=12 dynamic=True # YOLOv8/YOLO11 (grid) work too
```

Add `quantize=16 device=0` to export an FP16 model on a GPU; the client reads the input/output datatype from the metadata and handles FP16 or FP32 automatically.

Place the exported model under `<repository>/<model_name>/1/model.onnx`. Triton's ONNX backend auto-completes the configuration, so a `config.pbtxt` is optional. A minimal repository looks like:

```text
models/
└── yolo26n/
    └── 1/
        └── model.onnx
```

Then start Triton pointing at the repository:

```bash
tritonserver --model-repository=/models
```

The C++ client uses gRPC on port `8001` by default. See the [Triton setup guide](https://docs.ultralytics.com/guides/triton-inference-server#quickstart) or [watch the tutorial](https://www.youtube.com/watch?v=NQDtfSi5QF4).

## 🛠️ Building the Project

1. **Install the Triton Client libraries:**

   ```bash
   wget https://github.com/triton-inference-server/server/releases/download/v2.75.0/v2.75.0_ubuntu2404.clients.tar.gz
   mkdir tritonclient
   tar -xvf v2.75.0_ubuntu2404.clients.tar.gz -C tritonclient
   rm -f v2.75.0_ubuntu2404.clients.tar.gz
   ```

2. **Clone the Ultralytics repository:**

   ```bash
   git clone https://github.com/ultralytics/ultralytics.git
   cd ultralytics/examples/cpp/Triton
   ```

3. **Configure and build the project using CMake:**

   ```bash
   mkdir build
   cd build
   cmake .. -DTRITON_CLIENT_DIR=/path/to/tritonclient
   make
   ```

   The example is x86-64 only: `CMakeLists.txt` compiles with `-mavx2 -mf16c -march=native`, and `inference.cpp` uses x86 F16C intrinsics for FP16 conversion.

The shared helpers in [`../common`](../common) are header-only and added to the include path automatically.

## 🚀 Usage

Start your Triton server with a deployed Ultralytics YOLO model, then run the client. Use the deployed model name for `--model`.

```bash
image=../../../../ultralytics/assets/bus.jpg
# Defaults: --url localhost:8001 --model yolo26n --source bus.jpg --conf 0.25 --iou 0.5 --out result.jpg
./yolo_triton --model yolo26n --source "$image"                                     # detect   (auto)
./yolo_triton --model yolo26n-seg --source "$image" --out seg.jpg                   # segment  (auto)
./yolo_triton --model yolo26n-sem --source "$image" --out sem.jpg                   # semantic (auto)
./yolo_triton --model yolo26n-cls --source "$image" --out cls.jpg                   # classify (auto)
./yolo_triton --model yolo26n-pose --source "$image" --out pose.jpg --task pose     # pose (grid export: needs --task)
./yolo_triton --model yolo26n-obb --source "$image" --out obb.jpg --task obb        # obb  (grid export: needs --task)
./yolo_triton --model yolo11n-pose --source "$image" --task pose                    # legacy grid pose: needs --task
./yolo_triton --url 192.168.1.10:8001 --model yolo26n --source "$image" --show
```

> [!NOTE]
> This client reads tensor metadata without the Ultralytics task or class names, so the task is inferred from the output shapes. With NMS-free **YOLO26** exports (`nms=False`) every supported task — including pose and OBB — is detected automatically. Only **grid** **pose** `[1, 56, 8400]` and **obb** `[1, 20, 21504]` outputs (YOLOv8/11, or a default YOLO26 export, at 640 and 1024 px) are ambiguous with detection (they differ only by the class count, which Triton does not expose), so for those pass `--task pose` or `--task obb`. Class names fall back to COCO, so a non-COCO model (DOTA obb, 1000-class classify) shows COCO names for class ids below 80 and numeric indices above.

| Argument    | Default          | Description                                                                              |
| :---------- | :--------------- | :--------------------------------------------------------------------------------------- |
| `--url`     | `localhost:8001` | Triton server gRPC endpoint.                                                             |
| `--model`   | `yolo26n`        | Model name as deployed in the Triton repository.                                         |
| `--version` | _latest_         | Model version (empty selects the latest).                                                |
| `--source`  | `bus.jpg`        | Input image.                                                                             |
| `--conf`    | `0.25`           | Confidence threshold.                                                                    |
| `--iou`     | `0.5`            | NMS IoU threshold (grid models only; end2end models skip NMS).                           |
| `--imgsz`   | `640`            | Input size used when the model shape is dynamic.                                         |
| `--task`    | _auto_           | Override the inferred task (`detect`, `segment`, `semantic`, `classify`, `pose`, `obb`). |
| `--out`     | `result.jpg`     | Output image path.                                                                       |
| `--show`    | _off_            | Also open a display window.                                                              |

The annotated result is always written to `--out` and the detections are printed to the console.

## 🏷️ Class Names & Task

The example uses the 80 [COCO](https://docs.ultralytics.com/datasets/detect/coco) names from [`../common/coco_names.hpp`](../common/coco_names.hpp). The task is inferred from the output shapes; pass `--task` to override it (required for grid pose/obb, as noted above).

## 🤝 Contributing

Contributions are welcome! If you find an issue or have a suggestion, please open an issue or pull request on the main [Ultralytics repository](https://github.com/ultralytics/ultralytics).
