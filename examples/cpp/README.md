<a href="https://www.ultralytics.com" target="_blank"><img src="https://raw.githubusercontent.com/ultralytics/assets/main/logo/Ultralytics_Logotype_Original.svg" width="320" alt="Ultralytics logo"></a>

# Ultralytics YOLO C++ Examples

<img alt="C++" src="https://img.shields.io/badge/C%2B%2B-17-00599C.svg?logo=cplusplus&logoColor=white"> <a href="https://docs.ultralytics.com" target="_blank"><img alt="Ultralytics Docs" src="https://img.shields.io/badge/Ultralytics-Docs-042AFF.svg?logo=ultralytics&logoColor=white"></a>

This directory groups all of the C++ inference examples for [Ultralytics YOLO](https://docs.ultralytics.com/models) models in one place. Each subfolder is a self-contained project showing how to run [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26), [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11), and [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8) models against a different inference backend, sharing the header-only helpers in [`common`](https://github.com/ultralytics/ultralytics/tree/main/examples/cpp/common).

Every backend supports [detect](https://docs.ultralytics.com/tasks/detect), [segment](https://docs.ultralytics.com/tasks/segment), [Ultralytics YOLO26 semantic segmentation](https://docs.ultralytics.com/tasks/semantic), [classify](https://docs.ultralytics.com/tasks/classify), [pose](https://docs.ultralytics.com/tasks/pose), and [OBB](https://docs.ultralytics.com/tasks/obb) (not [depth](https://docs.ultralytics.com/tasks/depth)), selecting the task from the model metadata or output shapes. All of them handle both grid outputs (YOLOv8/11, or a default YOLO26 export) and NMS-free YOLO26 exports (`nms=False`); **OpenCV-DNN** needs OpenCV 4.11 or newer for the latter.

## 📂 Examples

| Example                                                                                                                                                                           | Backend                                                            | Build target       | Notes                                                    |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ | ------------------ | -------------------------------------------------------- |
| [![OpenCV-DNN](https://img.shields.io/badge/OpenCV--DNN-5C3EE8.svg?logo=opencv&logoColor=white)](https://github.com/ultralytics/ultralytics/tree/main/examples/cpp/OpenCV-DNN)    | [OpenCV DNN](https://docs.opencv.org/4.x/d6/d0f/group__dnn.html)   | `yolo_opencv_dnn`  | Grid models, or `nms=False` with OpenCV 4.11+; CPU/CUDA. |
| [![ONNXRuntime](https://img.shields.io/badge/ONNX%20Runtime-717272.svg?logo=onnx&logoColor=white)](https://github.com/ultralytics/ultralytics/tree/main/examples/cpp/ONNXRuntime) | [ONNX Runtime](https://onnxruntime.ai/)                            | `yolo_onnxruntime` | ONNX FP32/FP16; CPU or CUDA execution provider.          |
| [![LibTorch](https://img.shields.io/badge/LibTorch-EE4C2C.svg?logo=pytorch&logoColor=white)](https://github.com/ultralytics/ultralytics/tree/main/examples/cpp/LibTorch)          | [LibTorch](https://docs.pytorch.org/cppdocs/)                      | `yolo_libtorch`    | TorchScript via the PyTorch C++ API; CPU or CUDA.        |
| [![MNN](https://img.shields.io/badge/MNN-FF6A00.svg?logo=alibabacloud&logoColor=white)](https://github.com/ultralytics/ultralytics/tree/main/examples/cpp/MNN)                    | [Alibaba MNN](https://mnn-docs.readthedocs.io/en/latest/)          | `yolo_mnn`         | MNN models on CPU.                                       |
| [![OpenVINO](https://img.shields.io/badge/OpenVINO-0071C5.svg?logo=intel&logoColor=white)](https://github.com/ultralytics/ultralytics/tree/main/examples/cpp/OpenVINO)            | [Intel OpenVINO](https://docs.openvino.ai/)                        | `yolo_openvino`    | OpenVINO IR or ONNX on Intel hardware.                   |
| [![Triton](https://img.shields.io/badge/NVIDIA%20Triton-76B900.svg?logo=nvidia&logoColor=white)](https://github.com/ultralytics/ultralytics/tree/main/examples/cpp/Triton)        | [NVIDIA Triton](https://github.com/triton-inference-server/server) | `yolo_triton`      | gRPC client for a model served by Triton.                |

## ✅ How to Test

Install the [Ultralytics package](https://docs.ultralytics.com/quickstart) and the dependencies listed in your chosen example. Start each block from the repository root. The commands use the bundled [bus image](../../ultralytics/assets/bus.jpg).

The **ONNXRuntime**, **LibTorch**, and **MNN** examples read the task and class names from the model metadata. **OpenVINO** reads class names from the IR and infers the task from the output shapes, and **OpenCV-DNN** and **Triton** infer the task from the output shapes with COCO class names (pass `--task pose` or `--task obb` for grid pose/OBB models). Every example takes the model and image as `--model` / `--source` arguments.

> [!NOTE]
> Every example detects the output layout automatically, so grid exports (YOLOv8/11, or a default YOLO26 export) and NMS-free YOLO26 exports (`nms=False`) both work out of the box. **OpenCV-DNN** needs OpenCV 4.11 or newer for the TopK operator that `nms=False` exports use.

### OpenCV-DNN

```bash
# 1. Export a grid model for OpenCV DNN
yolo export model=yolo26n.pt format=onnx opset=12

# 2. Build
cd examples/cpp/OpenCV-DNN && mkdir build && cd build && cmake .. && make

# 3. Run (use --task for grid pose/obb; class names fall back to COCO)
./yolo_opencv_dnn --model ../../../../yolo26n.onnx --source ../../../../ultralytics/assets/bus.jpg
```

### ONNXRuntime

```bash
# 1. Export a supported model: the task and class names are read from the metadata
yolo export model=yolo26n.pt format=onnx # or -seg / -sem / -cls / -pose / -obb

# 2. Build (point ONNXRUNTIME_ROOT at your ONNX Runtime install; -DUSE_CUDA=OFF for CPU)
cd examples/cpp/ONNXRuntime && mkdir build && cd build
cmake .. -DONNXRUNTIME_ROOT=/path/to/onnxruntime -DUSE_CUDA=OFF && make

# 3. Run: task auto-detected, result written to the --out path
LD_LIBRARY_PATH=/path/to/onnxruntime/lib ./yolo_onnxruntime --model ../../../../yolo26n.onnx --source ../../../../ultralytics/assets/bus.jpg
```

### LibTorch

```bash
# 1. Export a TorchScript model
yolo export model=yolo26n.pt imgsz=640 format=torchscript

# 2. Build (add CMAKE_PREFIX_PATH if LibTorch/OpenCV are not auto-detected)
cd examples/cpp/LibTorch && mkdir build && cd build
cmake .. -DCMAKE_PREFIX_PATH="/path/to/libtorch;/path/to/opencv" && make

# 3. Run: task auto-detected from the model metadata
LD_LIBRARY_PATH=/path/to/libtorch/lib ./yolo_libtorch --model ../../../../yolo26n.torchscript --source ../../../../ultralytics/assets/bus.jpg
```

### MNN

```bash
# 1. Export an MNN model. Prefer format=mnn over MNNConvert so metadata is kept.
yolo export model=yolo26n.pt imgsz=640 format=mnn

# 2. Build MNN from source, then the example pointing at the MNN headers and library
#    (see MNN/README.md for the full MNN build)
cd examples/cpp/MNN && mkdir build && cd build
cmake .. -DMNN_INCLUDE_DIR=/path/to/MNN/include -DMNN_LIB_DIR=/path/to/MNN/build && make

# 3. Run: task auto-detected from the bizCode metadata
LD_LIBRARY_PATH=/path/to/MNN/build ./yolo_mnn --model ../../../../yolo26n.mnn --source ../../../../ultralytics/assets/bus.jpg
```

### OpenVINO

```bash
# 1. Export an OpenVINO IR (or ONNX) model
yolo export model=yolo26n.pt imgsz=640 format=openvino

# 2. Build
cd examples/cpp/OpenVINO && mkdir build && cd build && cmake .. && make

# 3. Run: class names from the IR, task auto-detected from the output shapes
./yolo_openvino --model ../../../../yolo26n_openvino_model/yolo26n.xml --source ../../../../ultralytics/assets/bus.jpg
```

### Triton

```bash
# 1. Deploy a supported YOLO model on an NVIDIA Triton Inference Server (e.g. model name "yolo26n")

# 2. Build the client (point TRITON_CLIENT_DIR at the Triton client libraries)
cd examples/cpp/Triton && mkdir build && cd build
cmake .. -DTRITON_CLIENT_DIR=/path/to/tritonclient && make

# 3. Run the client - task auto-detected from the model outputs (default URL localhost:8001).
#    Grid pose/obb exports (YOLOv8/11, or a default YOLO26 export) need --task.
./yolo_triton --model yolo26n --source ../../../../ultralytics/assets/bus.jpg
./yolo_triton --model yolo26n-pose --source ../../../../ultralytics/assets/bus.jpg --task pose
```

See each example's own `README.md` for full dependency lists, platform notes, and configuration options.

## 🤝 Contributing

Contributions are welcome! See the [Ultralytics Contributing Guide](https://docs.ultralytics.com/help/contributing) for details. If you find an issue with one of these examples, please open an issue or pull request on the main [Ultralytics repository](https://github.com/ultralytics/ultralytics).
