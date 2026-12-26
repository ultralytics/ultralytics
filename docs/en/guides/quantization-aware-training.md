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
                lr0=0.000001,
                warmup_epochs=0,
                mosaic=0.0,
            )
            model.export(format="engine", quantize=8)  # or format="onnx"
        ```

    === "CLI"

        ```bash
        yolo train model=path/to/best.pt data=path/to/data.yaml quantize=8 epochs=5 batch=64 optimizer=AdamW lr0=0.000001 warmup_epochs=0 mosaic=0.0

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

mAP<sup>val</sup> 50-95 on COCO val2017 at `imgsz=640` and batch 1. The PTQ exports were calibrated with `data=coco.yaml fraction=0.1`, and the QAT checkpoints were fine-tuned with the recipe above for one epoch:

| Model     | FP32 | ONNX PTQ | ONNX QAT | TensorRT PTQ | TensorRT QAT |
| --------- | ---- | -------- | -------- | ------------ | ------------ |
| `yolo26n` | 40.9 | 39.0     | @n_o@    | 39.9         | @n_t@        |
| `yolo26s` | 48.5 | 46.5     | @s_o@    | 47.6         | @s_t@        |
| `yolo26m` | 53.2 | 51.5     | @m_o@    | 52.5         | @m_t@        |
| `yolo26l` | 54.9 | 53.0     | @l_o@    | 54.2         | @l_t@        |
| `yolo26x` | 57.5 | 56.1     | @x_o@    | 57.0         | @x_t@        |

@summary@

TensorRT 10 calibrates INT8 less precisely than TensorRT 11, so QAT recovers more there. On YOLO26s to YOLO26x with TensorRT 10.16, PTQ lost 3.8 to 5.7 mAP, and QAT with an earlier recipe recovered 3.0 to 4.4 of it.

Results differ with the dataset, export format, and hardware, so [measure your own](#check-the-result).

??? note "Benchmark setup"

    Ultralytics 8.4.259, PyTorch 2.16, NVIDIA ModelOpt 0.49, ONNX Runtime 1.30, and TensorRT 11.5 on NVIDIA RTX PRO 6000 Blackwell GPUs. Batch size 64, and 32 for YOLO26x. One epoch is 1,849 steps at batch size 64.

## How It Works

1. **Calibrate.** Before the first epoch, training runs 8 batches through the model and sets the INT8 range of each quantized activation and weight. An activation range covers 99.995% of the values it sees, so a few extreme peaks do not coarsen all the others.
2. **Fine-tune.** Every forward pass rounds those values to INT8 steps, a technique called fake quantization. The ranges stay fixed while the weights adapt to the rounding error.
3. **Export.** The ranges are saved in the checkpoint. ONNX and TensorRT exports write them into the graph as quantize and dequantize (Q/DQ) nodes.

The output layers of the head stay in floating point, because rounding them costs the most accuracy.

## Recipe Settings

QAT adjusts a model that is already trained, so it needs a short run with a small learning rate. These settings differ from a normal training run:

| Argument        | Value   | Why                                                                                                                                        |
| --------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| `quantize`      | `8`     | Turns on QAT                                                                                                                               |
| `epochs`        | `5`     | The weights only need to adapt to INT8. On a dataset as large as COCO, one epoch is enough                                                 |
| `optimizer`     | `AdamW` | Must be set explicitly, because `optimizer=auto` ignores `lr0`                                                                             |
| `lr0`           | `1e-6`  | Larger steps move a trained model away from its best weights. With `1e-5`, YOLO26m was 0.5 mAP below its starting accuracy after one epoch |
| `warmup_epochs` | `0`     | Warmup starts the biases at `warmup_bias_lr=0.1`, which is far above `lr0`                                                                 |
| `mosaic`        | `0.0`   | Trains and calibrates on images that look like deployment images                                                                           |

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
- **Errors with older Ultralytics releases.** On PyTorch 2.16, training stops with `module 'torch.jit' has no attribute 'script'`. Loading a checkpoint that another ModelOpt version saved fails with errors such as `validation errors for MaxCalibConfig`. Both are fixed: update with `pip install -U ultralytics`, which also opens checkpoints you already have.

## FAQ

### Does Ultralytics YOLO support quantization-aware training?

Yes. Pass `quantize=8` to `train` to fine-tune a trained checkpoint for INT8, then export it with `format=onnx` or `format=engine`. The [Quickstart](#quickstart) has the full recipe.

### What is the difference between `quantize=8` in training and in export?

In `train`, `quantize=8` runs QAT and changes the weights so they tolerate INT8. In `export`, it produces an INT8 model: from the ranges stored in a QAT checkpoint, or from calibration images for any other checkpoint.

### Can I use a QAT checkpoint with OpenVINO, LiteRT, or an NPU format?

No. Only ONNX and TensorRT read the ranges stored in a QAT checkpoint. For other formats, export your original checkpoint with `quantize=8` and calibration images from your own dataset.

### Should I train from scratch with `quantize=8`?

No. Train normally first, then fine-tune the result with `quantize=8`. The ranges are measured once at the start of the run, so they only make sense for a model that is already trained.
