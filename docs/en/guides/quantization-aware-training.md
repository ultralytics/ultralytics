---
title: Quantization-Aware Training (QAT) for YOLO
comments: true
description: Fine-tune Ultralytics YOLO models with quantize=8 to keep accuracy in INT8 ONNX and TensorRT exports. Covers when to use QAT, the training recipe, COCO results, and limits.
keywords: quantization-aware training, QAT, YOLO QAT, INT8 training, quantize=8, YOLO26 INT8, TensorRT INT8, ONNX INT8, post-training quantization, PTQ, fake quantization, INT8 accuracy loss, edge deployment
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
            model.train(data="path/to/data.yaml", quantize=8, epochs=5)
            model.export(format="engine", quantize=8)  # or format="onnx"
        ```

    === "CLI"

        ```bash
        yolo train model=path/to/best.pt data=path/to/data.yaml quantize=8 epochs=5

        # Use the best.pt path that the training run prints
        yolo export model=runs/detect/train/weights/best.pt format=engine quantize=8 # or format=onnx
        ```

With `quantize=8`, training picks an optimizer and a learning rate that suit QAT, so no other setting has to change. Training needs no packages beyond PyTorch, and the export needs no calibration data because the checkpoint carries its INT8 ranges.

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

mAP<sup>val</sup> 50-95 on COCO val2017 at `imgsz=640` and batch 1. The PTQ exports were calibrated with `data=coco.yaml fraction=0.1`, and the QAT checkpoints were fine-tuned with `quantize=8 epochs=1 batch=64` and otherwise default settings:

| Model     | FP32 | ONNX PTQ | ONNX QAT | TensorRT PTQ | TensorRT QAT |
| --------- | ---- | -------- | -------- | ------------ | ------------ |
| `yolo26n` | 40.9 | 39.7     | 40.7     | 40.3         | 40.7         |
| `yolo26s` | 48.5 | 47.4     | 48.2     | 47.7         | 48.1         |
| `yolo26m` | 53.2 | 52.2     | 52.9     | 52.6         | 52.8         |
| `yolo26l` | 54.9 | 53.8     | 54.7     | 54.3         | 54.6         |
| `yolo26x` | 57.5 | 56.6     | 57.2     | 56.9         | 57.2         |

QAT recovered 0.6 to 1.0 mAP of what calibration lost on ONNX and 0.2 to 0.4 mAP on TensorRT. The QAT models ended 0.2 to 0.4 mAP below FP32.

TensorRT 10 calibrates INT8 less precisely than TensorRT 11, so QAT recovers more there. On YOLO26s to YOLO26x with TensorRT 10.16, PTQ lost 3.8 to 5.7 mAP, and QAT with an earlier recipe recovered 3.0 to 4.4 of it.

Results differ with the dataset, export format, and hardware, so [measure your own](#check-the-result).

??? note "Benchmark setup"

    PyTorch 2.16, ONNX Runtime 1.30, and TensorRT 11.5 on NVIDIA Blackwell GPUs. ONNX PTQ was measured with `ultralytics` 8.4.268 and ONNX Runtime 1.32 on a CPU. One epoch has 1,849 steps at batch size 64. YOLO26x was trained with batch size 32.

## How It Works

1. **Calibrate.** Before the first epoch, training runs 8 batches through the model and measures the range of the values that enter each convolution. A range covers 99.995% of the values it sees, so a few extreme peaks do not coarsen all the others.
2. **Fine-tune.** Every forward pass rounds those inputs and the weights to INT8 steps, a technique called fake quantization. The input ranges and the [batch normalization](https://www.ultralytics.com/glossary/batch-normalization) statistics stay fixed while the weights adapt to the rounding error.
3. **Export.** The input ranges are saved in the checkpoint. ONNX and TensorRT exports write them, with the range of each weight channel, into the graph as quantize and dequantize (Q/DQ) nodes.

The output layers of the head stay in floating point, because rounding them costs the most accuracy. So do linear and transposed convolution layers, which few models have outside the head.

## Recipe Settings

QAT adjusts a model that is already trained, so it needs a short run with a small learning rate:

- **Epochs:** 5 epochs suit most datasets, because the weights only need to adapt to INT8. On a dataset as large as COCO, one epoch is enough.
- **Learning rate:** the default `optimizer=auto` selects AdamW with a learning rate of `1e-6` for QAT. Larger steps move a trained model away from its best weights. On 20% of COCO for 5 epochs, YOLO26n went from 40.3 mAP after calibration to 40.6 with `1e-6`, but fell to 39.9 with `1.2e-4`, the rate that normal training of this length gets.
- **Your own optimizer:** if you set `optimizer` and `lr0` yourself, also set `warmup_bias_lr=0`. Its default of `0.1` starts the bias warmup far above a QAT learning rate and [costs accuracy on small datasets](https://github.com/ultralytics/ultralytics/pull/27748).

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
- **[Resume](../modes/train.md#resuming-interrupted-trainings):** an interrupted run continues with `resume=True`. It measures the input ranges again first.

## Limitations and Troubleshooting

- **Other export formats reject the checkpoint.** You see `cannot export a QAT model: its Q/DQ ranges are only read by the 'onnx' and 'engine' backends`. Keep your original checkpoint and export that one to formats such as OpenVINO, LiteRT, or CoreML.
- **A QAT checkpoint exports in INT8 only.** `quantize=16` and `quantize=32` raise an error. Export the original checkpoint for FP16 or FP32.
- **Errors that mention `modelopt`, or NaN losses from the first batch.** Ultralytics 8.4.260 and earlier ran QAT on NVIDIA ModelOpt, which [produced NaN losses on some GPUs](https://github.com/ultralytics/ultralytics/issues/26308) and stopped on PyTorch 2.16 with `module 'torch.jit' has no attribute 'script'`. Update with `pip install -U ultralytics`.
- **QAT checkpoints from Ultralytics 8.4.260 and earlier load as regular models.** Their weights work as before, but their INT8 ranges are ignored. Run one more epoch with `quantize=8` to get a checkpoint that exports with its own ranges.
- **PyTorch version.** QAT needs PyTorch 1.13 or later.

## FAQ

### Does Ultralytics YOLO support quantization-aware training?

Yes. Pass `quantize=8` to `train` to fine-tune a trained checkpoint for INT8, then export it with `format=onnx` or `format=engine`. The [Quickstart](#quickstart) has the full recipe.

### What is the difference between `quantize=8` in training and in export?

In `train`, `quantize=8` runs QAT and changes the weights so they tolerate INT8. In `export`, it produces an INT8 model: from the ranges stored in a QAT checkpoint, or from calibration images for any other checkpoint.

### Can I use a QAT checkpoint with OpenVINO, LiteRT, or an NPU format?

No. Only ONNX and TensorRT read the ranges stored in a QAT checkpoint. For other formats, export your original checkpoint with `quantize=8` and calibration images from your own dataset.

### Should I train from scratch with `quantize=8`?

No. Train normally first, then fine-tune the result with `quantize=8`. The ranges are measured once at the start of the run, so they only make sense for a model that is already trained.
