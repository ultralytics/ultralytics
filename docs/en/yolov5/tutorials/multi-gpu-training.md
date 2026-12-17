---
comments: true
description: Train Ultralytics YOLOv5 on multiple GPUs with PyTorch DistributedDataParallel on one or several machines, with SyncBatchNorm and A100 scaling results.
keywords: YOLOv5, multiple GPUs, machine learning, deep learning, PyTorch, data parallel, distributed data parallel, DDP, multi-GPU training
---

# Multi-GPU Training with YOLOv5

This guide explains [distributed training](https://www.ultralytics.com/glossary/distributed-training) of [YOLOv5](../../models/yolov5.md) with **multiple** GPUs on a single machine or across multiple machines.

## Before You Start

Clone the repo and install [requirements.txt](https://github.com/ultralytics/yolov5/blob/master/requirements.txt) in a [**Python>=3.8.0**](https://www.python.org/) environment, including [**PyTorch>=1.8**](https://pytorch.org/get-started/locally/). [Models](https://github.com/ultralytics/yolov5/tree/master/models) and [datasets](https://github.com/ultralytics/yolov5/tree/master/data) download automatically from the latest YOLOv5 [release](https://github.com/ultralytics/yolov5/releases).

```bash
git clone https://github.com/ultralytics/yolov5 # clone
cd yolov5
pip install -r requirements.txt # install
```

!!! tip "Use Docker"

    The **Ultralytics Docker image** is recommended for all multi-GPU training runs. See the [Docker Quickstart Guide](../environments/docker-image-quickstart-tutorial.md). <a href="https://hub.docker.com/r/ultralytics/yolov5"><img src="https://img.shields.io/docker/pulls/ultralytics/yolov5?logo=docker" alt="Docker Pulls"></a>

!!! tip "PyTorch >= 1.9"

    `torch.distributed.run` replaces `torch.distributed.launch` in **[PyTorch](https://www.ultralytics.com/glossary/pytorch) >= 1.9**. See the [PyTorch distributed documentation](https://docs.pytorch.org/docs/stable/distributed.html) for details.

## Training

Select a [pretrained model](https://github.com/ultralytics/yolov5#pretrained-checkpoints) to start training from. Here we select [YOLOv5s](https://github.com/ultralytics/yolov5/blob/master/models/yolov5s.yaml), a small and fast model. We will train this model with Multi-GPU on the [COCO](https://github.com/ultralytics/yolov5/blob/master/data/scripts/get_coco.sh) dataset.

The chart measures single-GPU inference at 640 px. YOLOv5s takes 0.367 ms per image. The examples below measure training across different GPU counts.

<p align="center"><img width="700" alt="YOLOv5 model size, speed and mAP comparison chart" src="https://raw.githubusercontent.com/ultralytics/assets/1eee8e7f7a72cf8f2c90b85014b60e999fa62a8a/docs/yolov5-model-comparison.avif"></p>

### Single GPU

```bash
python train.py --batch 64 --data coco.yaml --weights yolov5s.pt --device 0
```

### Multi-GPU DataParallel Mode (⚠️ not recommended)

Pass multiple GPU IDs to `--device` to enable [DataParallel](https://docs.pytorch.org/docs/stable/nn.html#torch.nn.DataParallel) mode:

```bash
python train.py --batch 64 --data coco.yaml --weights yolov5s.pt --device 0,1
```

DataParallel is slow and barely speeds up training compared to using a single GPU.

### Multi-GPU DistributedDataParallel Mode (✅ recommended)

Prefix the training command with `python -m torch.distributed.run --nproc_per_node`, then pass the usual arguments:

```bash
python -m torch.distributed.run --nproc_per_node 2 train.py --batch 64 --data coco.yaml --weights yolov5s.pt --device 0,1
```

- `--nproc_per_node` is the number of GPUs to use. In the example above, it is `2`.
- `--batch` is the total batch size, divided evenly across each GPU. In the example above, that is `64 / 2 = 32` per GPU.

The command above uses GPUs `0...(N-1)`. To control device visibility through environment variables instead, set `CUDA_VISIBLE_DEVICES=2,3` (or any other list) before launching.

<details>
  <summary>Use specific GPUs (click to expand)</summary>

Pass `--device` followed by the specific GPU IDs. The example below uses GPUs `2,3`.

```bash
python -m torch.distributed.run --nproc_per_node 2 train.py --batch 64 --data coco.yaml --cfg yolov5s.yaml --weights '' --device 2,3
```

</details>

<details>
  <summary>Use SyncBatchNorm (click to expand)</summary>

[SyncBatchNorm](https://docs.pytorch.org/docs/master/generated/torch.nn.SyncBatchNorm.html) can increase [accuracy](https://www.ultralytics.com/glossary/accuracy) for multi-GPU training, but it slows training down significantly. It is **only** available for multi-GPU DistributedDataParallel training.

Best used when the batch size on **each** GPU is small (`<= 8`).

To enable SyncBatchNorm, pass `--sync-bn`:

```bash
python -m torch.distributed.run --nproc_per_node 2 train.py --batch 64 --data coco.yaml --cfg yolov5s.yaml --weights '' --sync-bn
```

</details>

<details>
  <summary>Use Multiple machines (click to expand)</summary>

This is **only** available for multi-GPU DistributedDataParallel training.

Before continuing, ensure the dataset, codebase, and any other dependencies match across all machines, then verify that the machines can reach each other on the network.

Choose a master machine (the one the others will connect to), note its address (`master_addr`), and pick a port (`master_port`). The example below uses `master_addr = 192.168.1.1` and `master_port = 1234`.

Then run:

```bash
# On master machine 0
python -m torch.distributed.run --nproc_per_node G --nnodes N --node_rank 0 --master_addr "192.168.1.1" --master_port 1234 train.py --batch 64 --data coco.yaml --cfg yolov5s.yaml --weights ''
```

```bash
# On machine R
python -m torch.distributed.run --nproc_per_node G --nnodes N --node_rank R --master_addr "192.168.1.1" --master_port 1234 train.py --batch 64 --data coco.yaml --cfg yolov5s.yaml --weights ''
```

where `G` is the number of GPUs per machine, `N` is the number of machines, and `R` is the machine rank in `0...(N-1)`. For example, with two machines and two GPUs each, set `G = 2`, `N = 2`, and `R = 1` on the second machine.

Training does not start until **all** `N` machines are connected. Output is only shown on the master machine.

</details>

### Notes

- Windows support is untested; Linux is recommended.
- `--batch` must be a multiple of the number of GPUs.
- GPU 0 uses slightly more memory than the others because it maintains the EMA and handles checkpointing.
- If you get `RuntimeError: Address already in use`, it usually means multiple training runs are using the same port. Specify a different port with `--master_port`:

    ```bash
    python -m torch.distributed.run --master_port 1234 --nproc_per_node 2 ...
    ```

## Results

DDP profiling results on an [AWS EC2 P4d instance](../environments/aws-quickstart-tutorial.md) with 8x A100 SXM4-40GB for YOLOv5l for 1 COCO [epoch](https://www.ultralytics.com/glossary/epoch).

<details>
  <summary>Profiling code</summary>

```bash
# prepare
t=ultralytics/yolov5:latest && sudo docker pull $t && sudo docker run -it --ipc=host --device nvidia.com/gpu=all -v "$(pwd)"/coco:/usr/src/coco $t
pip3 install torch==1.9.0+cu111 torchvision==0.10.0+cu111 -f https://download.pytorch.org/whl/torch_stable.html
cd .. && rm -rf app && git clone https://github.com/ultralytics/yolov5 -b master app && cd app
cp data/coco.yaml data/coco_profile.yaml

# profile
python train.py --batch-size 16 --data coco_profile.yaml --weights yolov5l.pt --epochs 1 --device 0
python -m torch.distributed.run --nproc_per_node 2 train.py --batch-size 32 --data coco_profile.yaml --weights yolov5l.pt --epochs 1 --device 0,1
python -m torch.distributed.run --nproc_per_node 4 train.py --batch-size 64 --data coco_profile.yaml --weights yolov5l.pt --epochs 1 --device 0,1,2,3
python -m torch.distributed.run --nproc_per_node 8 train.py --batch-size 128 --data coco_profile.yaml --weights yolov5l.pt --epochs 1 --device 0,1,2,3,4,5,6,7
```

</details>

| GPUs<br>A100 | batch-size | CUDA_mem<br><sup>device0 (G)</sup> | COCO<br><sup>train</sup> | COCO<br><sup>val</sup> |
| ------------ | ---------- | ---------------------------------- | ------------------------ | ---------------------- |
| 1x           | 16         | 26GB                               | 20:39                    | 0:55                   |
| 2x           | 32         | 26GB                               | 11:43                    | 0:57                   |
| 4x           | 64         | 26GB                               | 5:57                     | 0:55                   |
| 8x           | 128        | 26GB                               | 3:09                     | 0:57                   |

As shown in the results, using [DistributedDataParallel](https://docs.pytorch.org/docs/stable/nn.html#torch.nn.parallel.DistributedDataParallel) with multiple GPUs provides nearly linear scaling in training speed. With 8 GPUs, training completes approximately 6.5 times faster than with a single GPU, while maintaining the same memory usage per device.

## Supported Environments

Ultralytics provides a range of ready-to-use environments, each pre-installed with essential dependencies such as [CUDA](https://developer.nvidia.com/cuda), [cuDNN](https://developer.nvidia.com/cuda/cuda-x-libraries/cudnn), [Python](https://www.python.org/), and [PyTorch](https://pytorch.org/), to kickstart your projects.

- **Free GPU Notebooks**: <a href="https://bit.ly/yolov5-paperspace-notebook"><img src="https://assets.paperspace.io/img/gradient-badge.svg" alt="Run on Gradient"></a> <a href="https://colab.research.google.com/github/ultralytics/yolov5/blob/master/tutorial.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a> <a href="https://www.kaggle.com/models/ultralytics/yolov5"><img src="https://kaggle.com/static/images/open-in-kaggle.svg" alt="Open In Kaggle"></a>
- **Google Cloud**: [GCP Quickstart Guide](../environments/google-cloud-quickstart-tutorial.md)
- **Amazon**: [AWS Quickstart Guide](../environments/aws-quickstart-tutorial.md)
- **Azure**: [AzureML Quickstart Guide](../environments/azureml-quickstart-tutorial.md)
- **Docker**: [Docker Quickstart Guide](../environments/docker-image-quickstart-tutorial.md) <a href="https://hub.docker.com/r/ultralytics/yolov5"><img src="https://img.shields.io/docker/pulls/ultralytics/yolov5?logo=docker" alt="Docker Pulls"></a>

## Project Status

<a href="https://github.com/ultralytics/yolov5/actions/workflows/ci-testing.yml"><img src="https://github.com/ultralytics/yolov5/actions/workflows/ci-testing.yml/badge.svg" alt="YOLOv5 CI"></a>

This badge indicates that all [YOLOv5 GitHub Actions](https://github.com/ultralytics/yolov5/actions) Continuous Integration (CI) tests are successfully passing. These CI tests rigorously check the functionality and performance of YOLOv5 across various key aspects: [training](https://github.com/ultralytics/yolov5/blob/master/train.py), [validation](https://github.com/ultralytics/yolov5/blob/master/val.py), [inference](https://github.com/ultralytics/yolov5/blob/master/detect.py), [export](https://github.com/ultralytics/yolov5/blob/master/export.py), and [benchmarks](https://github.com/ultralytics/yolov5/blob/master/benchmarks.py). They ensure consistent and reliable operation on macOS, Windows, and Ubuntu, with tests conducted every 24 hours and upon each new commit.

## Credits

We would like to thank @MagicFrogSJTU, who did all the heavy lifting, and @glenn-jocher for guiding us along the way.

## See Also

- [Train Mode](../../modes/train.md) - Learn about training YOLO models with Ultralytics
- [Hyperparameter Tuning](../../guides/hyperparameter-tuning.md) - Optimize your model's performance
- [Docker Quickstart Guide](../../guides/docker-quickstart.md) - Set up your Docker environment for training

## FAQ

Read the checklist below before opening an issue — it often saves time.

<details>
  <summary>Checklist (click to expand)</summary>

- Have you read this guide end-to-end?
- Have you re-cloned the codebase? The code changes **daily**.
- Have you searched for the error message? Someone may have already hit the same issue and shared a fix.
- Have you installed all the requirements (including the correct Python and PyTorch versions)?
- Have you tried one of the supported environments listed above?
- Have you tried a standard dataset such as `coco128` or `coco2017` to isolate the root cause?

If all of the above check out, open an Issue with as much detail as possible, following the template.

</details>
