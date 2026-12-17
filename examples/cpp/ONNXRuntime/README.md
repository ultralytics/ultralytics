# Ultralytics YOLO ONNX Runtime Inference in C++

<img alt="C++" src="https://img.shields.io/badge/C%2B%2B-17-00599C.svg?logo=cplusplus&logoColor=white"> <img alt="ONNX Runtime" src="https://img.shields.io/badge/ONNX%20Runtime-717272.svg?logo=onnx&logoColor=white"> <img alt="OpenCV" src="https://img.shields.io/badge/OpenCV-5C3EE8.svg?logo=opencv&logoColor=white">

A single C++ application that runs **every [Ultralytics YOLO](https://docs.ultralytics.com) model generation** with [ONNX Runtime](https://onnxruntime.ai/) and [OpenCV](https://opencv.org/). Point it at any exported `.onnx` model — the program reads the task, class names, and input size from the model metadata and picks the right post-processing automatically.

<img width="100%" src="https://cdn.ul.run/i/f669dc67507d4abd9928fcda9dee73b1.avif" alt="ONNX Runtime cross-platform inference acceleration">

## ✨ Features

- **Tasks:** [detect](https://docs.ultralytics.com/tasks/detect), [segment](https://docs.ultralytics.com/tasks/segment), Ultralytics YOLO26 [semantic segmentation](https://docs.ultralytics.com/tasks/semantic), [classify](https://docs.ultralytics.com/tasks/classify), [pose](https://docs.ultralytics.com/tasks/pose), and [OBB](https://docs.ultralytics.com/tasks/obb) (not [depth](https://docs.ultralytics.com/tasks/depth)).
- **All generations:** [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8), [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11), and [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26). Grid outputs (YOLOv8/11, or a default YOLO26 export) and NMS-free YOLO26 outputs (`nms=False`) are detected automatically from the tensor shape — no flags needed.
- **Zero configuration:** task, class names, and `imgsz` come from the model metadata that Ultralytics bakes into every export. No `coco.yaml` or hard-coded class lists.
- **FP32 and FP16:** half-precision ([FP16](https://www.ultralytics.com/glossary/half-precision)) models are detected automatically from the input type and run with no extra flags.
- **Simple CLI:** choose the model, source image, and thresholds at runtime — no recompiling.

## 📋 Dependencies

| Dependency                                           | Version  | Notes                                                         |
| :--------------------------------------------------- | :------- | :------------------------------------------------------------ |
| [ONNX Runtime](https://onnxruntime.ai/docs/install/) | >=1.14   | Download the pre-built binaries (CPU or GPU).                 |
| [OpenCV](https://opencv.org/releases/)               | >=4.7    | Image I/O, drawing, and batched NMS.                          |
| C++ Compiler                                         | C++17    | For `<filesystem>`.                                           |
| [CMake](https://cmake.org/download/)                 | >=3.5    | Build system (3.25+ on Linux, or pass `-DLINUX=TRUE`).        |
| [CUDA](https://developer.nvidia.com/cuda/toolkit)    | optional | Only for the ONNX Runtime CUDA execution provider (`--cuda`). |

## 📦 Exporting a Model

Export a supported model to [ONNX](https://docs.ultralytics.com/integrations/onnx). Leave `opset` unset unless your runtime requires a specific version.

```bash
yolo export model=yolo26n.pt format=onnx      # detect   (add nms=False for NMS-free output)
yolo export model=yolo26n-seg.pt format=onnx  # segment
yolo export model=yolo26n-sem.pt format=onnx  # semantic
yolo export model=yolo26n-cls.pt format=onnx  # classify
yolo export model=yolo26n-pose.pt format=onnx # pose
yolo export model=yolo26n-obb.pt format=onnx  # obb
```

[YOLOv8](https://docs.ultralytics.com/models/yolov8) and [YOLO11](https://docs.ultralytics.com/models/yolo11) grid models work too — the output layout is detected automatically.

See the [ONNX export arguments](https://docs.ultralytics.com/integrations/onnx#export-arguments) for dynamic input sizes and precision options.

[YOLOE](https://docs.ultralytics.com/models/yoloe) models must have their vocabulary baked in with `set_classes()` before export — see [YOLOE Export Usage](https://docs.ultralytics.com/models/yoloe#export-usage).

To run a half-precision model, export with `quantize=16` **on a GPU** (a CPU export stores FP16 weights but keeps FP32 inputs and outputs). The example detects the FP16 input type and runs it automatically:

```bash
yolo export model=yolo26n.pt format=onnx quantize=16 device=0
```

If you only have a CPU, convert an exported FP32 ONNX to FP16 with ONNX Runtime's converter (it handles the `Resize` op correctly):

```python
import onnx
from onnxruntime.transformers.float16 import convert_float_to_float16

model = onnx.load("yolo26n.onnx")
onnx.save(convert_float_to_float16(model, keep_io_types=False), "yolo26n_fp16.onnx")
```

## 🛠️ Build

```bash
git clone https://github.com/ultralytics/ultralytics.git
cd ultralytics/examples/cpp/ONNXRuntime
mkdir build && cd build

# Point ONNXRUNTIME_ROOT at the extracted ONNX Runtime. Use -DUSE_CUDA=OFF for a CPU-only build.
cmake .. -DONNXRUNTIME_ROOT=/path/to/onnxruntime -DUSE_CUDA=OFF
cmake --build . --config Release
```

The shared helpers in [`../common`](../common) are header-only and added to the include path automatically.

## 🚀 Usage

Run from the build directory. Place the exported models there or set `--model` to the path of each export.

```bash
# If the ONNX Runtime libraries are not installed system-wide, add them to the loader path:
export LD_LIBRARY_PATH=/path/to/onnxruntime/lib:$LD_LIBRARY_PATH

image=../../../../ultralytics/assets/bus.jpg
# Defaults: --model yolo26n.onnx --source bus.jpg --conf 0.25 --iou 0.5 --out result.jpg
./yolo_onnxruntime --model yolo26n.onnx --source "$image"
./yolo_onnxruntime --model yolo26n-seg.onnx --source "$image" --out seg.jpg
./yolo_onnxruntime --model yolo26n-pose.onnx --source "$image" --show
./yolo_onnxruntime --model yolo26n-sem.onnx --source "$image"
```

| Argument   | Default        | Description                                                                                                           |
| :--------- | :------------- | :-------------------------------------------------------------------------------------------------------------------- |
| `--model`  | `yolo26n.onnx` | Path to the exported `.onnx` model (any task/generation).                                                             |
| `--source` | `bus.jpg`      | Input image.                                                                                                          |
| `--conf`   | `0.25`         | Confidence threshold.                                                                                                 |
| `--iou`    | `0.5`          | NMS IoU threshold (grid models only; end2end models skip NMS).                                                        |
| `--out`    | `result.jpg`   | Output image path.                                                                                                    |
| `--cuda`   | _off_          | Use the CUDA execution provider (requires a GPU ONNX Runtime and this example built with `USE_CUDA=ON`, the default). |
| `--show`   | _off_          | Also open a display window.                                                                                           |

The annotated result is always written to `--out` and the detections are printed to the console. The task is shown at startup, e.g. `Model: yolo26n.onnx | task: detect | classes: 80`.

## 🏷️ Class Names & Task

The task type, class `names`, and input `imgsz` are read directly from the model metadata that Ultralytics bakes into every export — so the same binary handles a COCO detector, a 1000-class ImageNet classifier, and a 19-class Cityscapes semantic model with no changes. If a model somehow lacks `names`, the example falls back to the 80 [COCO](https://docs.ultralytics.com/datasets/detect/coco) names from [`../common/coco_names.hpp`](../common/coco_names.hpp).

## 🤝 Contributing

Contributions are welcome! If you find an issue or have a suggestion, please open an issue or pull request on the main [Ultralytics repository](https://github.com/ultralytics/ultralytics).
