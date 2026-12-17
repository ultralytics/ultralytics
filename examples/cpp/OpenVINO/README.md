# Ultralytics YOLO OpenVINO Inference in C++

<img alt="C++" src="https://img.shields.io/badge/C%2B%2B-17-00599C.svg?logo=cplusplus&logoColor=white"> <img alt="OpenVINO" src="https://img.shields.io/badge/OpenVINO-00C7FD.svg?logo=intel&logoColor=white"> <img alt="OpenCV" src="https://img.shields.io/badge/OpenCV-5C3EE8.svg?logo=opencv&logoColor=white">

A single C++ application that runs **every [Ultralytics YOLO](https://docs.ultralytics.com) model generation** with the [Intel OpenVINO™ toolkit](https://docs.openvino.ai/) and [OpenCV](https://opencv.org/). Point it at an OpenVINO IR (`.xml`) or an `.onnx` file — the program reads the class names from the IR and picks the right post-processing automatically.

## ✨ Features

- **Tasks:** [detect](https://docs.ultralytics.com/tasks/detect), [segment](https://docs.ultralytics.com/tasks/segment), Ultralytics YOLO26 [semantic segmentation](https://docs.ultralytics.com/tasks/semantic), [classify](https://docs.ultralytics.com/tasks/classify), [pose](https://docs.ultralytics.com/tasks/pose), and [OBB](https://docs.ultralytics.com/tasks/obb) (not [depth](https://docs.ultralytics.com/tasks/depth)).
- **All generations:** [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8), [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11), and [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26). Grid outputs (YOLOv8/11, or a default YOLO26 export) and NMS-free YOLO26 outputs (`nms=False`) are detected automatically from the tensor shape.
- **Two formats:** OpenVINO IR (`.xml`/`.bin`) and [ONNX](https://onnx.ai/) — the OpenVINO runtime reads both.
- **Automatic task detection:** the IR carries no `task` field, so the task is inferred from the output shapes and class-label count. Class names come from the IR `rt_info` (`labels`); ONNX models carry none for OpenVINO, so they fall back to the 80 COCO names in [`../common`](../common), and grid pose/OBB ONNX models are then inferred as detect, so run those as IR.
- **Shared post-processing:** the parsing/NMS/mask/keypoint/semantic logic is the same `common/yolo_postprocess.hpp` used by the other examples.

## 📋 Dependencies

| Dependency                                | Version  |
| ----------------------------------------- | -------- |
| [OpenVINO](https://docs.openvino.ai/)     | >=2023.3 |
| [OpenCV](https://opencv.org/)             | >=4.7.0  |
| [C++](https://en.cppreference.com/)       | >=17     |
| [CMake](https://cmake.org/documentation/) | >=3.12.0 |

## 📦 Exporting a Model

```bash
yolo export model=yolo26n.pt imgsz=640 format=openvino # detect IR  (also -seg / -sem / -cls / -pose / -obb)
yolo export model=yolo26n.pt imgsz=640 format=onnx     # or ONNX, read directly by OpenVINO
```

[YOLOv8](https://docs.ultralytics.com/models/yolov8) and [YOLO11](https://docs.ultralytics.com/models/yolo11) grid models work too — the output layout is detected automatically.

The [OpenVINO export](https://docs.ultralytics.com/integrations/openvino#output-format) writes `yolo26n.xml`, `yolo26n.bin`, and `metadata.yaml` to `yolo26n_openvino_model/`. Keep the XML and BIN files together and pass the XML path to `--model`. [Watch the export tutorial](https://www.youtube.com/watch?v=rMllxg8ZLs8).

<img width="100%" src="https://cdn.ul.run/i/c3120a6b5d08e902d20cc1447249c1ac.avif" alt="OpenVINO Intel AI inference toolkit">

## 🛠️ Build

```bash
git clone https://github.com/ultralytics/ultralytics.git
cd ultralytics/examples/cpp/OpenVINO
mkdir build && cd build
cmake .. && cmake --build . --config Release
```

OpenVINO is found via `find_package(OpenVINO)` and the shared helpers in [`../common`](../common) are added to the include path automatically.

## 🚀 Usage

Run from the build directory. Place the exported models there or set `--model` to the path of each export.

```bash
image=../../../../ultralytics/assets/bus.jpg
# Defaults: --model yolo26n.onnx --source bus.jpg --conf 0.25 --iou 0.5 --device AUTO --out result.jpg
./yolo_openvino --model yolo26n_openvino_model/yolo26n.xml --source "$image"
./yolo_openvino --model yolo26n-seg.onnx --source "$image" --out seg.jpg
./yolo_openvino --model yolo26n-pose_openvino_model/yolo26n-pose.xml --source "$image" --show
```

| Argument   | Default        | Description                                    |
| :--------- | :------------- | :--------------------------------------------- |
| `--model`  | `yolo26n.onnx` | OpenVINO IR (`.xml`) or ONNX (`.onnx`) model.  |
| `--source` | `bus.jpg`      | Input image.                                   |
| `--conf`   | `0.25`         | Confidence threshold.                          |
| `--iou`    | `0.5`          | NMS IoU threshold (grid models only).          |
| `--device` | `AUTO`         | OpenVINO device, e.g. `AUTO`, `CPU`, or `GPU`. |
| `--out`    | `result.jpg`   | Output image path.                             |
| `--show`   | _off_          | Also open a display window.                    |

The annotated result is always written to `--out` and the detections are printed to the console. The detected task is shown at startup, e.g. `Model: yolo26n.xml | task: detect | classes: 80`.

## 🤝 Contributing

Contributions are welcome! If you find an issue or have a suggestion, please open an issue or pull request on the main [Ultralytics repository](https://github.com/ultralytics/ultralytics).
