# Ultralytics YOLO LibTorch Inference in C++

<img alt="C++" src="https://img.shields.io/badge/C%2B%2B-17-00599C.svg?logo=cplusplus&logoColor=white"> <img alt="LibTorch" src="https://img.shields.io/badge/LibTorch-EE4C2C.svg?logo=pytorch&logoColor=white"> <img alt="OpenCV" src="https://img.shields.io/badge/OpenCV-5C3EE8.svg?logo=opencv&logoColor=white">

A C++ application that runs every [Ultralytics YOLO](https://docs.ultralytics.com) model generation as [TorchScript](https://docs.pytorch.org/docs/stable/jit.html) with the [LibTorch (PyTorch C++ API)](https://docs.pytorch.org/cppdocs/) and [OpenCV](https://opencv.org/). Point it at any exported `.torchscript` model; the task, class names, and input size are read from the model metadata, and the right post-processing is selected automatically.

## ✨ Features

- **Tasks:** [detect](https://docs.ultralytics.com/tasks/detect), [segment](https://docs.ultralytics.com/tasks/segment), Ultralytics YOLO26 [semantic segmentation](https://docs.ultralytics.com/tasks/semantic), [classify](https://docs.ultralytics.com/tasks/classify), [pose](https://docs.ultralytics.com/tasks/pose), and [OBB](https://docs.ultralytics.com/tasks/obb) (not [depth](https://docs.ultralytics.com/tasks/depth)).
- **All generations:** [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8), [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11), and [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26). Grid outputs (YOLOv8/11, or a default YOLO26 export) and NMS-free YOLO26 outputs (`nms=False`) are detected automatically.
- **Zero configuration:** task, class names, and `imgsz` come from the TorchScript `config.txt` metadata that Ultralytics embeds on export.

## 📋 Dependencies

Ensure you have the following dependencies installed before proceeding:

| Dependency   | Version  | Resource                                     |
| :----------- | :------- | :------------------------------------------- |
| OpenCV       | >=4.7.0  | [https://opencv.org/](https://opencv.org/)   |
| C++ Standard | >=17     | [https://isocpp.org/](https://isocpp.org/)   |
| CMake        | >=3.18   | [https://cmake.org/](https://cmake.org/)     |
| Libtorch     | >=1.12.1 | [https://pytorch.org/](https://pytorch.org/) |

You can download the required version of LibTorch from the official [PyTorch](https://pytorch.org/) website. Make sure to select the correct version corresponding to your system and CUDA version (if using GPU).

## 📦 Exporting a Model

Ultralytics retains [TorchScript export](https://docs.ultralytics.com/integrations/torchscript#run-with-libtorch) for existing C++ deployments. PyTorch has deprecated TorchScript. For new mobile and edge projects, see [ExecuTorch](https://docs.ultralytics.com/integrations/executorch).

```bash
yolo export model=yolo26n.pt imgsz=640 format=torchscript # detect (also -seg / -sem / -cls / -pose / -obb)
```

[YOLOv8](https://docs.ultralytics.com/models/yolov8) and [YOLO11](https://docs.ultralytics.com/models/yolo11) grid models work too — the output layout is detected automatically.

![TorchScript model serialization and deployment workflow overview](https://cdn.ul.run/i/ad24d0edc6ca8ab83e4e358f91fe1f02.avif)

## 🛠️ Build

```bash
git clone https://github.com/ultralytics/ultralytics.git
cd ultralytics/examples/cpp/LibTorch
mkdir build && cd build

# Add -DCMAKE_PREFIX_PATH="/path/to/libtorch;/path/to/opencv" if they are not auto-detected.
cmake .. && cmake --build . --config Release
```

The shared helpers in [`../common`](../common) are header-only and added to the include path automatically.

## 🚀 Usage

Run from the build directory. Place the exported models there or set `--model` to the path of each export.

```bash
# If LibTorch is not installed system-wide, add its libraries to the loader path:
export LD_LIBRARY_PATH=/path/to/libtorch/lib:$LD_LIBRARY_PATH

image=../../../../ultralytics/assets/bus.jpg
# Defaults: --model yolo26n.torchscript --source bus.jpg --conf 0.25 --iou 0.5 --out result.jpg
./yolo_libtorch --model yolo26n.torchscript --source "$image"
./yolo_libtorch --model yolo26n-seg.torchscript --source "$image" --out seg.jpg
./yolo_libtorch --model yolo26n-pose.torchscript --source "$image" --show
```

| Argument   | Default               | Description                                             |
| :--------- | :-------------------- | :------------------------------------------------------ |
| `--model`  | `yolo26n.torchscript` | Path to the exported TorchScript model (any task).      |
| `--source` | `bus.jpg`             | Input image.                                            |
| `--conf`   | `0.25`                | Confidence threshold.                                   |
| `--iou`    | `0.5`                 | NMS IoU threshold (grid models only).                   |
| `--out`    | `result.jpg`          | Output image path.                                      |
| `--cuda`   | _off_                 | Use CUDA if the LibTorch build and a device support it. |
| `--show`   | _off_                 | Also open a display window.                             |

The annotated result is always written to `--out` and the detections are printed to the console. The detected task is shown at startup, e.g. `Model: yolo26n.torchscript | task: detect | classes: 80`.

## 🤝 Contributing

Contributions are welcome! If you find an issue or have a suggestion, please open an issue or pull request on the main [Ultralytics repository](https://github.com/ultralytics/ultralytics).
