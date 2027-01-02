---
title: Export YOLO26 to PyTorch ExportedProgram
comments: true
description: Export Ultralytics YOLO26 models to a PyTorch ExportedProgram (.pt2) with format=pt2. Run it with YOLO() or torch.export.load, in FP32 or FP16, and compile it with AOTInductor.
keywords: YOLO26, ExportedProgram, torch.export, pt2, .pt2 file, PyTorch export, AOTInductor, torch.compile, TorchScript replacement, FP16, CUDA, MPS, Ultralytics
---

# PyTorch ExportedProgram Export

An [ExportedProgram](https://docs.pytorch.org/docs/stable/export.html) is the file that `torch.export` writes: the operations and weights of a [PyTorch](https://www.ultralytics.com/glossary/pytorch) model, without its Python code. PyTorch offers it as a replacement for [TorchScript](torchscript.md), whose Python functions PyTorch 2.16 removed. Exporting an [Ultralytics YOLO26](../models/yolo26.md) model with `format="pt2"` writes one `yolo26n.pt2` file that `YOLO()` runs on CPUs, NVIDIA GPUs, and Apple GPUs, and that other PyTorch programs can load without Ultralytics.

!!! warning "Load only files you trust"

    Loading a `.pt2` file can run code stored inside it, as loading a `.pt` checkpoint can. When the `ULTRALYTICS_SAFE_LOAD=1` environment variable is set, Ultralytics refuses `.pt2` files.

## At a Glance

| Property          | Details                                                                                                                                                                                                            |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `format` argument | `pt2`                                                                                                                                                                                                              |
| Output            | `yolo26n.pt2`, one file with the model metadata inside                                                                                                                                                             |
| Precision         | FP32 (default), and FP16 for GPUs. YOLO26n is 10.4 MB in FP32 and 5.5 MB in FP16                                                                                                                                   |
| Tasks             | [Detect](../tasks/detect.md), [segment](../tasks/segment.md), [semantic](../tasks/semantic.md), [depth](../tasks/depth.md), [classify](../tasks/classify.md), [pose](../tasks/pose.md), and [OBB](../tasks/obb.md) |
| Requirements      | PyTorch 2.9 or newer to export and to run, and no other package                                                                                                                                                    |

## Quickstart

Export a model, then predict or [validate](../modes/val.md) with the exported file as with any other model:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a YOLO26 model
        model = YOLO("yolo26n.pt")

        # Export the model to an ExportedProgram
        model.export(format="pt2")  # creates 'yolo26n.pt2'

        # Load the exported model
        exported_model = YOLO("yolo26n.pt2")

        # Run inference
        results = exported_model("https://ultralytics.com/images/bus.jpg")
        ```

    === "CLI"

        ```bash
        # Export a YOLO26n PyTorch model to an ExportedProgram
        yolo export model=yolo26n.pt format=pt2 # creates 'yolo26n.pt2'

        # Run inference with the exported model
        yolo predict model=yolo26n.pt2 source='https://ultralytics.com/images/bus.jpg'
        ```

On a CPU, the FP32 export of the YOLO26n model of each task returned the same metrics as its `.pt` checkpoint on that task's small test dataset, such as `coco8-seg.yaml`.

## Export Arguments

| Argument   | Type             | Default | Description                                                                                                                                                           |
| ---------- | ---------------- | ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `format`   | `str`            | `'pt2'` | Target format for the exported model, defining compatibility with various deployment environments.                                                                    |
| `imgsz`    | `int` or `tuple` | `640`   | Image size of the model input: an integer for square images or a tuple `(height, width)`. Fixed in the file unless `dynamic=True`.                                    |
| `quantize` | `int` or `str`   | `None`  | `16` (FP16) or `32`/unset (FP32). FP16 needs `device=0` or `device="mps"` for the export. The file sets the precision at inference.                                   |
| `dynamic`  | `bool`           | `False` | Accept any batch size and any image size that is a multiple of the model stride.                                                                                      |
| `batch`    | `int`            | `1`     | Batch size of the model input. Fixed in the file unless `dynamic=True`.                                                                                               |
| `embed`    | `int`            | `None`  | Append the first `n` Detect [feature maps](../modes/export.md#feature-map-outputs) as the last `n` outputs, for appearance matching in [tracking](../modes/track.md). |
| `device`   | `str`            | `None`  | Device used for the export, such as `cpu`, `0`, or `mps`. The file also runs on other devices.                                                                        |

`nms=True` is not supported. The default `nms=None` returns raw outputs, to which Ultralytics applies NMS, and `nms=False` keeps the NMS-free head of YOLO26. For more details about the export process, visit the [Export mode documentation](../modes/export.md).

## Use the File Without Ultralytics

Any program with PyTorch can run the file. The class names, image size, stride, and task are stored inside as JSON:

```python
import json

import torch

files = {"config.txt": ""}
program = torch.export.load("yolo26n.pt2", extra_files=files)
metadata = json.loads(files["config.txt"])
print(metadata["task"], metadata["imgsz"], metadata["names"]["0"])  # detect [640, 640] person

model = program.module()
with torch.inference_mode():
    output = model(torch.rand(1, 3, 640, 640))  # RGB image, scaled to 0-1
print(output.shape)  # torch.Size([1, 84, 8400])
```

For a file exported with `dynamic=True`, use `program.module(check_guards=False)`: the default checks reject a batch of one image.

The program runs on the device that exported it. To run it on another one, move the program before you call `module()`. Calling `.to()` on the module is not enough, because it leaves some tensors behind:

```python
from torch.export.passes import move_to_device_pass

model = move_to_device_pass(program, "cuda").module()  # or "mps"
```

## Compile for Faster Inference

In FP32 on a GPU, a `.pt2` file runs at the speed of the `.pt` model. It is slower on Linux/Windows x86 and Linux/macOS ARM64 CPUs and in FP16 on NVIDIA GPUs, where `.pt` models use the faster channels-last memory layout. Compile the file to run faster than `.pt`:

- **`torch.compile`**: pass `compile=True` to `predict` or `val`. PyTorch compiles the model at the start of every process.
- **[AOTInductor](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_aot_inductor.html)**: compile once, ahead of time, into a package that Python loads without compiling again and that C++ programs can load through LibTorch.

```python
import torch

# Compile for the device and precision that the model was exported with
program = torch.export.load("yolo26n.pt2")
torch._inductor.aoti_compile_and_package(program, package_path="yolo26n_aoti.pt2")

# Load and run the compiled package
model = torch._inductor.aoti_load_package("yolo26n_aoti.pt2")
output = model(torch.rand(1, 3, 640, 640))
```

Compiling needs a C++ compiler and took 10 to 30 seconds for YOLO26n. Milliseconds per 640x640 image for YOLO26n in FP32 with PyTorch 2.16, lower is better:

| Hardware                   | `.pt` | TorchScript | `.pt2` | `.pt2` with `torch.compile` | AOTInductor |
| -------------------------- | ----- | ----------- | ------ | --------------------------- | ----------- |
| NVIDIA RTX 6000D GPU       | 2.6   | 1.8         | 2.6    | 1.7                         | **1.4**     |
| AMD EPYC 9655 CPU, 8 cores | 9.4   | 11.4        | 12.4   | 8.6                         | **7.7**     |

An AOTInductor package also ends in `.pt2`, but it holds compiled code for one device, so `YOLO()` does not load it.

## Limitations

- **No training or further export**: a `.pt2` file holds only the inference graph. Keep the `.pt` checkpoint to train, fine-tune, or export to another format.
- **FP16 on a CPU**: the FP16 export needs a GPU. The file also runs on a CPU, but there YOLO26n takes about 18 times as long as in FP32. Export without `quantize=16` for a CPU.
- **INT8**: `quantize=8` is not supported. Use [ONNX](onnx.md), [OpenVINO](openvino.md), or [TensorRT](tensorrt.md) for INT8 models.
- **PyTorch versions**: files exported with PyTorch 2.9 and 2.16 load in both versions, while PyTorch 2.8 cannot read them. With PyTorch 2.9, dynamic classification models need images larger than 32 pixels.
- **Other compilers**: many PyTorch compilers call `program.run_decompositions()`, which works only for static files: PyTorch cannot decompose a loaded file that was exported with `dynamic=True`. [Apache TVM](https://tvm.apache.org/), for example, imports a static file with `from_exported_program()` and compiles it into a shared library. AOTInductor accepts both kinds of file.
- **C++ without compilation**: LibTorch's `torch::jit::load` reads only [TorchScript](torchscript.md) files. Compile the `.pt2` file with AOTInductor for C++ applications.

## FAQ

### What is the difference between Ultralytics `.pt` and `.pt2` files?

A `.pt` file is an Ultralytics checkpoint: it needs the Ultralytics package to load, and it can be trained, validated, and exported to every format. A `.pt2` file is an exported model for inference: it holds a fixed graph that runs in PyTorch 2.9 or newer without the Ultralytics code, and it cannot be trained.

### Should I use ExportedProgram or TorchScript for an Ultralytics YOLO26 model?

Use ExportedProgram for new Python projects and for models that you compile with AOTInductor. PyTorch develops `torch.export` and has deprecated TorchScript, and an Ultralytics `.pt2` file also runs on Apple GPUs, where YOLO26 TorchScript exports fail. Use [TorchScript](torchscript.md) when an existing C++ application or [NVIDIA Triton](../guides/triton-inference-server.md) loads `.torchscript` files, or when you need `nms=True` inside the model.

### How do I run an Ultralytics `.pt2` model in FP16?

Export it with `quantize=16` on a GPU, and run it on a GPU: pass `device=0` or `device="mps"` both times. The precision is part of the file, so `quantize` has no effect at inference. An FP16 file is very slow on a CPU, so export a second file without `quantize=16` for that.
