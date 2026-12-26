---
title: Load and Share YOLO Models on Hugging Face
comments: true
description: Load Ultralytics YOLO models from any public Hugging Face repository with an hf:// path, and upload your own trained or exported models to share them.
keywords: Hugging Face, YOLO Hugging Face, hf://, load YOLO from Hugging Face, upload YOLO model, hf upload, huggingface_hub, share YOLO model, Ultralytics YOLO, YOLO26
---

# Use Ultralytics YOLO With Hugging Face

[Hugging Face](https://huggingface.co/) hosts models in public and private repositories. Ultralytics loads YOLO models directly from public repositories, and the Hugging Face client uploads the models you train.

## Load a Model

Pass `hf://owner/repo/file` as the model. This example loads YOLO26n from the [official Ultralytics repository](https://huggingface.co/Ultralytics/YOLO26):

!!! example "Load a model from Hugging Face"

    === "Python"

        ```python
        from ultralytics import YOLO

        # Load a model from a public Hugging Face repository
        model = YOLO("hf://Ultralytics/YOLO26/yolo26n.pt")

        # Run inference
        results = model("https://ultralytics.com/images/bus.jpg")
        ```

    === "CLI"

        ```bash
        yolo predict model=hf://Ultralytics/YOLO26/yolo26n.pt source='https://ultralytics.com/images/bus.jpg'
        ```

You can also paste the address of the file's page, such as `https://huggingface.co/Ultralytics/YOLO26/blob/main/yolo26n.pt`. Both forms work for `.pt` models and for exports that are a single file, such as [ONNX](onnx.md), and you can [train](../modes/train.md), [validate](../modes/val.md), [export](../modes/export.md), or [track](../modes/track.md) with the loaded model as with any other.

The file downloads once, to an `owner/repo` folder in your [`weights_dir`](../usage/settings.md#settings-reference), so files with the same name from different repositories stay separate. Delete the file to download a newer version.

!!! warning "Load only models you trust"

    Loading a `.pt` file can run code stored inside it. With PyTorch 2.6 or newer, set the `ULTRALYTICS_SAFE_LOAD=1` environment variable to refuse files that contain anything other than known Ultralytics and PyTorch model classes.

## Share Your Model

Install the Hugging Face client and log in:

```bash
pip install huggingface_hub
hf auth login
```

Then upload the best checkpoint of a training run:

!!! example "Upload a trained model"

    === "CLI"

        ```bash
        # Creates the repository if needed. Add --private to keep a new repository private
        hf upload your-name/your-model runs/detect/train/weights/best.pt best.pt
        ```

    === "Python"

        ```python
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo("your-name/your-model", exist_ok=True)
        api.upload_file(
            repo_id="your-name/your-model",
            path_or_fileobj="runs/detect/train/weights/best.pt",
            path_in_repo="best.pt",
        )
        ```

Anyone can now load a public model with `YOLO("hf://your-name/your-model/best.pt")`. State the license in the model card: Ultralytics YOLO is available under AGPL-3.0, and commercial use without open-sourcing needs an [Enterprise License](https://www.ultralytics.com/license).

## Folders, Private Models, and Versions

Some [export formats](../modes/export.md#export-formats), such as [OpenVINO](openvino.md) and [Core ML](coreml.md), are folders, and private or gated repositories need your login. Use the client for these, then load the local path:

```bash
# Upload and download an exported folder
hf upload your-name/your-model yolo26n_openvino_model yolo26n_openvino_model
hf download your-name/your-model --include "yolo26n_openvino_model/*" --local-dir .

# Download from a private repository, or a specific branch, tag, or commit
hf download your-name/your-model best.pt --revision v1.0 --local-dir .
```

```python
from ultralytics import YOLO

model = YOLO("yolo26n_openvino_model")
```
