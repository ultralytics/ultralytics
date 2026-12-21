---
title: YOLO-OCR - Unified Scene and Document Text Recognition with YOLO26
comments: true
description: Run unified crop-free YOLO26-OCR directly in YOLO to detect, read, and order text across 9 global scripts at any rotation using PyTorch, presaved OpenVINO CPU checkpoints, or presaved TensorRT GPU engines.
keywords: Ultralytics, YOLO-OCR, YOLO26, OCR, scene text, document OCR, text detection, text recognition, OpenVINO OCR, TensorRT OCR, multilingual OCR, Korean OCR, Cyrillic OCR, Arabic OCR, Devanagari OCR, Thai OCR
---

# Ultralytics YOLO-OCR for Scene and Document Text

[YOLO-OCR](https://www.yolo-ocr.ai/) reads photos, screenshots, and scanned documents with a **single unified crop-free
YOLO26-OCR model** loaded directly through `YOLO("yolo26m-ocr.pt")`. One backbone detects oriented words and reads all
9 global scripts from shared features—no second recognizer model, no crop pipeline, and no ONNX Runtime dependency. Each
`Results` object returns ordered `result.texts` alongside `result.obb`, `result.plot()`, and `result.to_json()`.

## Run Scene and Document OCR with YOLO26

[Install](../quickstart.md) `ultralytics>=8.4.252` to run these examples.
YOLO26-OCR supports Python 3.8+ on CPU and GPU. The first run downloads `yolo26m-ocr.pt` (82 MB). Reuse one `YOLO`
instance across files to load the model once.

!!! example "Read an image, run presaved OpenVINO / TensorRT, scan a PDF, or use the CLI"

    === "Python (`YOLO`)"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26m-ocr.pt")
        results = model("page.jpg")
        for word in results[0].texts:
            print(word["line"], word["text"], word["confidence"])

        results[0].save("ocr.jpg")  # draw recognized words and polygons
        ```

        Pass any local image, PDF document, directory, URL, PIL image, NumPy array, or video stream.

    === "CPU (Presaved OpenVINO)"

        Export once to save a portable OpenVINO checkpoint (`det.xml`, `head.xml`, `metadata.yaml`), then load the
        presaved directory directly in `YOLO` for ~3.8x faster CPU inference:

        ```python
        from ultralytics import YOLO

        # Export once to save yolo26m-ocr_openvino_model/
        YOLO("yolo26m-ocr.pt").export(format="openvino")

        # Run from the presaved OpenVINO checkpoint on CPU
        model = YOLO("yolo26m-ocr_openvino_model")
        results = model("page.jpg", device="cpu")
        for word in results[0].texts:
            print(word["line"], word["text"], word["confidence"])
        ```

    === "GPU (Presaved TensorRT)"

        Export once on your NVIDIA GPU to save a self-contained FP16 TensorRT `.engine` file, then load the presaved
        engine directly for peak GPU throughput:

        ```python
        from ultralytics import YOLO

        # Export once to save yolo26m-ocr.engine for this GPU and TensorRT version
        YOLO("yolo26m-ocr.pt").export(format="engine")

        # Run from the presaved TensorRT checkpoint on GPU
        model = YOLO("yolo26m-ocr.engine")
        results = model("page.jpg", device=0)
        for word in results[0].texts:
            print(word["line"], word["text"], word["confidence"])
        ```

    === "CLI"

        ```bash
        # Predict on an image, directory, or video
        yolo predict model=yolo26m-ocr.pt source="page.jpg"

        # Export presaved checkpoints
        yolo export model=yolo26m-ocr.pt format=openvino
        yolo export model=yolo26m-ocr.pt format=engine

        # Predict with presaved checkpoints
        yolo predict model=yolo26m-ocr_openvino_model source="page.jpg" device=cpu
        yolo predict model=yolo26m-ocr.engine source="page.jpg" device=0
        ```

    === "PDF"

        Pass any `.pdf` path or URL directly to `YOLO`. Digital text layers are extracted directly (skipping neural
        inference when no raster images are present), while scanned pages and embedded raster images automatically run
        through YOLO26-OCR (`pypdfium2` installs lazily on first PDF use):

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26m-ocr.pt")
        for page, result in enumerate(model("document.pdf", stream=True), 1):
            print(page, " ".join(word["text"] for word in result.texts))
        ```

        PDF streaming works with every YOLO task (`detect`, `segment`, `obb`, `ocr`, etc.).

## OCR Results

`result.texts` contains one record per nonempty read in original image coordinates, even on rotated pages. `result.obb`
holds the corresponding oriented bounding boxes, and `result.to_json()` / `result.to_csv()` / `result.to_df()` export
the recognized words directly.

| Key                    | Type                | Description                                                      |
| ---------------------- | ------------------- | ---------------------------------------------------------------- |
| `text`                 | `str`               | Recognized text.                                                 |
| `confidence`           | `float`             | Recognition confidence, kept separate from detection confidence. |
| `detection_confidence` | `float`             | YOLO detector confidence.                                        |
| `detection_index`      | `int`               | Source detection index before reading-order sorting.             |
| `line`                 | `int`               | Zero-based line number in reading order.                         |
| `polygon`              | `list[list[float]]` | Four corners of the oriented word polygon.                       |

To print lines and save high-confidence words as JSON, filter by recognition confidence and group by `line`:

```python
import json
from itertools import groupby

result = model("page.jpg")[0]
words = [text for text in result.texts if text["confidence"] >= 0.8]
lines = [" ".join(text["text"] for text in group) for _, group in groupby(words, key=lambda text: text["line"])]
print("\n".join(lines))
with open("words.json", "w", encoding="utf-8") as f:
    json.dump(words, f, ensure_ascii=False)
```

### Try the Demo

Select the parcel to read its shipping label. The demo shows mean detection confidence for each line.

<yolo-ocr></yolo-ocr>

|                                                         Input                                                          |                                                Example OCR annotations                                                 |
| :--------------------------------------------------------------------------------------------------------------------: | :--------------------------------------------------------------------------------------------------------------------: |
| ![Part of a blank IRS Form 8802 with printed field labels](https://cdn.ul.run/i/65193c38435f0505dbbcd7031e102195.avif) | ![The form with recognized words and their bounding boxes](https://cdn.ul.run/i/39c244f30a97866ac3844bac656ef475.avif) |

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/9icGUXrlcMs"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> How to Extract Text from Images with Ultralytics YOLO-OCR | Python Tutorial | New OCR 🚀
</p>

## Choose a Model and Runtime

Start with `YOLO("yolo26m-ocr.pt")`. The default `imgsz=1600` retains small print without upscaling smaller images.
Export once to OpenVINO for CPU or TensorRT for NVIDIA GPUs and load the presaved checkpoint directly in production.

| Goal                        | Load with `YOLO(...)`                   | Trade-off                                                                                     |
| --------------------------- | --------------------------------------- | --------------------------------------------------------------------------------------------- |
| Balanced accuracy & speed   | `YOLO("yolo26m-ocr.pt")`                | Single 82 MB 9-script checkpoint, FP16 on CUDA, HW BF16 on modern CPUs.                       |
| Smallest download / fastest | `YOLO("yolo26n-ocr.pt")`                | Compact ~22 MB nano checkpoint ideal for CI and edge devices.                                 |
| Fast CPU inference          | `YOLO("yolo26m-ocr_openvino_model")`    | Presaved OpenVINO IR exported via `model.export(format="openvino")` (~3.8x faster on CPU).    |
| Peak NVIDIA GPU throughput  | `YOLO("yolo26m-ocr.engine")`            | Presaved FP16 TensorRT engine exported via `model.export(format="engine")`.                   |
| Read finer print            | `model("page.jpg", imgsz=1920)`         | Helps only with larger source images. More pixels and words cost time.                        |

YOLO26-OCR checkpoints come in five sizes (`yolo26n-ocr.pt`, `yolo26s-ocr.pt`, `yolo26m-ocr.pt`, `yolo26l-ocr.pt`, and
`yolo26x-ocr.pt`), all sharing the same unified 9-script vocabulary and crop-free architecture.

### Why are words missing on dense pages?

Check `len(result.obb)` after reading a page. It includes detections with empty reads.

- **At the limit**, increase `max_det`, for example `model(image, max_det=4096)` (default is `2048`).
- **Below the limit**, small print can disappear when the page is downscaled. Render PDFs at 300 dpi and pass
  `model(image, imgsz=2048, max_det=4096)` (presaved TensorRT engines support up to `2048x2048`).

## How Unified Crop-Free YOLO26-OCR Works

1. **Single-backbone feature extraction**: A fused stride-1 detail stem captures high-resolution `P0` features alongside
   the YOLO26 OBB backbone's `P2` features and word polygon detections in one pass.
2. **Page rotation & orientation**: Elongated word polygons estimate page rotation (mod 180°). Up to 8 widest words are
   read directly from aligned `(P0, P2)` features; when confidence is below 0.84, the opposite 180° orientation is tested
   and the more confident direction wins before reading the remaining words once.
3. **Reading order & RTL support**: Words are grouped by baseline, split at gaps wider than 1.25 text heights, and
   Arabic lines automatically restore logical bidirectional reading order.

## Supported Scripts and Languages

Every `yolo26*-ocr.pt` checkpoint shares a single **21,513-token** vocabulary covering **9 global scripts** in one
model—no per-language model switching required:

| Script              | Example Languages                                                                                               | Coverage    |
| ------------------- | --------------------------------------------------------------------------------------------------------------- | ----------- |
| Latin / European    | English, French, German, Spanish, Portuguese, Italian, Dutch, Polish, Czech, Turkish, Indonesian, Malay, others | ✅ Built-in |
| Simplified Chinese  | Mandarin / Simplified Chinese                                                                                   | ✅ Built-in |
| Traditional Chinese | Traditional Chinese                                                                                             | ✅ Built-in |
| Japanese            | Hiragana, katakana, and kanji                                                                                   | ✅ Built-in |
| Cyrillic            | Russian, Ukrainian, Bulgarian, Serbian, Belarusian, Kazakh                                                      | ✅ Built-in |
| Korean              | Korean Hangul (KS X 1001)                                                                                       | ✅ Built-in |
| Devanagari          | Hindi, Marathi, Nepali, Sanskrit                                                                                | ✅ Built-in |
| Thai                | Thai                                                                                                            | ✅ Built-in |
| Arabic              | Arabic, Persian, Urdu (with automatic bidirectional & RTL line ordering)                                        | ✅ Built-in |

## Benchmarks

Warm mean latency per image (`imgsz=1600`, no plotting) for `yolo26m-ocr.pt` across all three runtimes:

| Runtime                           | Model / Checkpoint               | Device                  | Mean Latency (ms) | Notes                                                          |
| --------------------------------- | -------------------------------- | ----------------------- | ----------------- | -------------------------------------------------------------- |
| PyTorch (default, FP16)           | `yolo26m-ocr.pt`                 | NVIDIA RTX 6000D        | 34.6              | Zero export step, auto-downloads 82 MB checkpoint.             |
| **TensorRT (presaved `.engine`)** | **`yolo26m-ocr.engine`**         | **NVIDIA RTX 6000D**    | **21.8**          | **1.59x faster** on GPU via `model.export(format="engine")`.   |
| PyTorch (HW BF16)                 | `yolo26m-ocr.pt`                 | CPU (AMD EPYC 9655)     | 1085.4            | Pure PyTorch, zero extra runtime packages.                     |
| **OpenVINO (presaved IR)**        | **`yolo26m-ocr_openvino_model`** | **CPU (AMD EPYC 9655)** | **286.5**         | **3.79x faster** on CPU via `model.export(format="openvino")`. |

## Dependencies and Licenses

| Component   | Required                       | Role                                                            | License                                                                       |
| ----------- | ------------------------------ | --------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| Ultralytics | Yes                            | Unified YOLO26-OCR weights, crop-free reader, and line ordering | AGPL-3.0 or [Enterprise](https://www.ultralytics.com/license)                 |
| OpenVINO    | Only for OpenVINO export/load  | Accelerated CPU inference (`openvino>=2024.0.0`)                | [Apache-2.0](https://github.com/openvinotoolkit/openvino/blob/master/LICENSE) |
| TensorRT    | Only for `.engine` export/load | Accelerated FP16 NVIDIA GPU inference (`tensorrt>=10.0.0`)      | NVIDIA proprietary                                                            |
| pypdfium2   | Only for `.pdf` inputs         | Streaming PDF rasterization and digital text-layer extraction   | [Apache-2.0 / BSD-3-Clause](https://github.com/pypdfium2-team/pypdfium2)      |

## FAQ

### How do I export presaved OpenVINO or TensorRT checkpoints?

Call `YOLO("yolo26m-ocr.pt").export(format="openvino")` to save a portable `<stem>_openvino_model/` directory for CPU,
or `YOLO("yolo26m-ocr.pt").export(format="engine")` on an NVIDIA GPU to save a single `<stem>.engine` file. Then pass
that saved path directly to `YOLO(...)` so production processes skip export overhead.

### Can I use YOLO26-OCR in a commercial product?

Ultralytics YOLO26-OCR code and weights are available under AGPL-3.0 and the Ultralytics Enterprise License. If you use
YOLO26-OCR in a closed-source product, you need an Ultralytics Enterprise License unless you hold separate rights from
Ultralytics. The [license checker for OCR products](https://www.ultralytics.com/license#license-qualification-survey)
recommends the right license for your use case in a few questions.
