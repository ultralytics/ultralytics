---
title: Quantization-Aware Training (QAT) for YOLO
comments: true
description: Fine-tune Ultralytics YOLO models with quantize=8 to keep accuracy in INT8 ONNX and TensorRT exports. Covers when to use QAT, the training recipe, COCO results, and limits.
keywords: quantization-aware training, QAT, YOLO QAT, INT8 training, quantize=8, YOLO26 INT8, TensorRT INT8, ONNX INT8, post-training quantization, PTQ, fake quantization, NVIDIA ModelOpt, INT8 accuracy loss, edge deployment
---

# Quantization-Aware Training (QAT) for INT8 Deployment

[Quantization-aware training](https://www.ultralytics.com/glossary/quantization-aware-training-qat) (QAT) fine-tunes a trained Ultralytics YOLO model so it keeps more of its accuracy in INT8. Add `quantize=8` to `train`, then export the result to [ONNX](../integrations/onnx.md) or [TensorRT](../integrations/tensorrt.md).

## Quickstart

Start from a trained checkpoint, either your own `best.pt` or a pretrained model such as `yolo26s.pt`, and fine-tune it for a few epochs on the same dataset:

!!! example

    === "Python"

        ```python
        from ultralytics import YOLO

        if __name__ == "__main__":
            model = YOLO("path/to/best.pt")  # your trained checkpoint
            model.train(
                data="path/to/data.yaml",
                quantize=8,
                epochs=5,
                batch=64,
                optimizer="AdamW",
                lr0=0.00001,
                lrf=0.1,
                warmup_epochs=0.5,
                warmup_bias_lr=0.0,
                cos_lr=True,
                mosaic=0.0,
            )
            model.export(format="engine", quantize=8)  # or format="onnx"
        ```

    === "CLI"

        ```bash
        yolo train model=path/to/best.pt data=path/to/data.yaml quantize=8 epochs=5 batch=64 optimizer=AdamW lr0=0.00001 lrf=0.1 warmup_epochs=0.5 warmup_bias_lr=0.0 cos_lr=True mosaic=0.0

        # Use the best.pt path that the training run prints
        yolo export model=runs/detect/train/weights/best.pt format=engine quantize=8 # or format=onnx
        ```

The export needs no calibration data because the checkpoint carries its INT8 ranges. [NVIDIA ModelOpt](https://github.com/NVIDIA/Model-Optimizer) is installed on first use.

## When to Use QAT

Exporting with `quantize=8` alone applies post-training quantization (PTQ), which measures value ranges on calibration images and leaves the weights unchanged. Try it first, because it takes minutes and needs no training. Move to QAT when the INT8 model loses more accuracy than you can accept.

|                    | Post-training quantization (PTQ)                                           | Quantization-aware training (QAT)                   |
| ------------------ | -------------------------------------------------------------------------- | --------------------------------------------------- |
| How to run it      | `export` with `quantize=8`                                                 | `train` with `quantize=8`, then `export`            |
| Model weights      | Unchanged                                                                  | Fine-tuned to tolerate INT8 rounding                |
| Data needed        | Calibration images                                                         | Your labeled training dataset                       |
| Time needed        | Minutes                                                                    | A short training run                                |
| Export formats     | Every format that [supports INT8](../modes/export.md#quantization-options) | ONNX (`format=onnx`) and TensorRT (`format=engine`) |
| Start with it when | You export to INT8 for the first time                                      | PTQ loses too much accuracy on ONNX or TensorRT     |

If FP16 is fast enough on your hardware, use `quantize=16` instead. It keeps nearly all FP32 accuracy and needs neither calibration nor retraining.

## Results on COCO

mAP<sub>50-95</sub> on COCO val2017 with TensorRT 10.16 engines at `imgsz=640` and batch 1. Each QAT checkpoint was trained with `epochs=20 patience=3` and the default `warmup_bias_lr=0.1`:

| Model     | FP32 engine | PTQ INT8 engine | QAT INT8 engine | Recovered by QAT |
| --------- | ----------- | --------------- | --------------- | ---------------- |
| `yolo26n` | 0.4032      | 0.3934          | 0.3935          | 0.0001           |
| `yolo26s` | 0.4794      | 0.4412          | 0.4711          | 0.0299           |
| `yolo26m` | 0.5269      | 0.4696          | 0.5137          | 0.0441           |
| `yolo26l` | 0.5440      | 0.4889          | 0.5307          | 0.0418           |
| `yolo26x` | 0.5701      | 0.5138          | 0.5527          | 0.0389           |

QAT bought almost nothing on `yolo26n`, where calibration already worked well, and 0.030 to 0.044 on the larger models. Results differ with the dataset, export format, and TensorRT version, so measure your own.

## How It Works

1. **Calibrate.** Before the first epoch, training runs 8 batches through the model and sets the INT8 range of each quantized activation and weight. An activation range covers 99.995% of the values it sees, so a few extreme peaks do not coarsen all the others.
2. **Fine-tune.** Every forward pass rounds those values to INT8 steps, a technique called fake quantization. The ranges stay fixed while the weights adapt to the rounding error.
3. **Export.** The ranges are saved in the checkpoint. ONNX and TensorRT exports write them into the graph as quantize and dequantize (Q/DQ) nodes.

The output layers of the head stay in floating point, because rounding them costs the most accuracy.

## Recipe Settings

QAT adjusts a model that is already trained, so it needs a short run with a small learning rate. These settings differ from a normal training run:

| Argument                          | Value                 | Why                                                                          |
| --------------------------------- | --------------------- | ---------------------------------------------------------------------------- |
| `quantize`                        | `8`                   | Turns on QAT                                                                 |
| `epochs`                          | `5`                   | The model only needs to adapt to INT8, not learn the task again              |
| `optimizer`                       | `AdamW`               | Must be set explicitly, because `optimizer=auto` ignores `lr0`               |
| `lr0`, `lrf`, `cos_lr`            | `1e-5`, `0.1`, `True` | Small steps keep the trained weights close to where they started             |
| `warmup_epochs`, `warmup_bias_lr` | `0.5`, `0.0`          | The default bias warmup rate is far above `lr0` and would disturb the biases |
| `mosaic`                          | `0.0`                 | Trains and calibrates on images that look like deployment images             |

Lower `batch` if you run out of GPU memory. See [Train settings](../modes/train.md#train-settings) for every argument.

## Check the Result

Scores printed during QAT come from simulated INT8 in PyTorch. Validate the exported file, and compare it with the original model and a PTQ export on the same data:

```python
from ultralytics import YOLO

print(YOLO("path/to/original.pt").val(data="path/to/data.yaml").box.map)  # FP32 baseline
print(YOLO("path/to/ptq.engine").val(data="path/to/data.yaml").box.map)  # original exported with quantize=8
print(YOLO("path/to/qat.engine").val(data="path/to/data.yaml").box.map)  # QAT checkpoint exported with quantize=8
```

INT8 can shift confidence values, so choose the confidence threshold again on the exported model.

## Combine with Other Training Features

- **[Knowledge distillation](knowledge-distillation.md):** add `distill_model` to the same run. Only the student is quantized.
- **[Resume](../modes/train.md#resuming-interrupted-trainings):** an interrupted run continues with `resume=True` and restores its INT8 ranges from the checkpoint.

## Limitations and Troubleshooting

- **Other export formats reject the checkpoint.** You see `cannot export a QAT model: its Q/DQ ranges are only read by the 'onnx' and 'engine' backends`. Keep your original checkpoint and export that one to formats such as OpenVINO, LiteRT, or CoreML.
- **A QAT checkpoint exports in INT8 only.** `quantize=16` and `quantize=32` raise an error. Export the original checkpoint for FP16 or FP32.
- **`compile` must stay `False`.** ModelOpt's quantized layers do not support `torch.compile`.
- **Loading the checkpoint needs ModelOpt.** Install `nvidia-modelopt` and `huggingface_hub` on any machine that loads the `.pt` file. The version may differ from the one used in training. The exported ONNX or TensorRT model does not need them.
- **Loss is NaN from the first batch.** ModelOpt compiles a CUDA extension for the GPU architectures in `TORCH_CUDA_ARCH_LIST`, and a build that does not cover your GPU [can produce NaN losses](https://github.com/ultralytics/ultralytics/issues/26308). Unset that variable, delete `~/.cache/torch_extensions/*/modelopt_cuda_ext`, and train again. If the extension then fails to build, install the CUDA toolkit that matches your PyTorch build.
- **Errors with older Ultralytics releases.** On PyTorch 2.16, training stops with `module 'torch.jit' has no attribute 'script'`. Loading a checkpoint fails with errors such as `validation errors for QuantizeConfig` if another ModelOpt version saved it. Both are fixed: update with `pip install -U ultralytics`, which also opens checkpoints you already have.

## FAQ

### Does Ultralytics YOLO support quantization-aware training?

Yes. Pass `quantize=8` to `train` to fine-tune a trained checkpoint for INT8, then export it with `format=onnx` or `format=engine`. The [Quickstart](#quickstart) has the full recipe.

### What is the difference between `quantize=8` in training and in export?

In `train`, `quantize=8` runs QAT and changes the weights so they tolerate INT8. In `export`, it produces an INT8 model: from the ranges stored in a QAT checkpoint, or from calibration images for any other checkpoint.

### Can I use a QAT checkpoint with OpenVINO, LiteRT, or an NPU format?

No. Only ONNX and TensorRT read the ranges stored in a QAT checkpoint. For other formats, export your original checkpoint with `quantize=8` and calibration images from your own dataset.

### Should I train from scratch with `quantize=8`?

No. Train normally first, then fine-tune the result with `quantize=8`. The ranges are measured once at the start of the run, so they only make sense for a model that is already trained.
