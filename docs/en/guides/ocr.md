---
title: YOLO-OCR - Unified Scene Text and Document Parsing with YOLO26
comments: true
description: Run unified crop-free YOLO26-OCR directly in YOLO to detect, read, and order text across 9 global scripts—and lazily parse full documents into structured blocks, tables, LaTeX formulas, and Markdown—using PyTorch, OpenVINO, or TensorRT.
keywords: Ultralytics, YOLO-OCR, YOLO26, OCR, scene text, document OCR, document parsing, Markdown OCR, table extraction, formula LaTeX OCR, text detection, text recognition, OpenVINO OCR, TensorRT OCR, multilingual OCR
---

# Ultralytics YOLO-OCR for Scene Text and Document Parsing

[YOLO-OCR](https://www.yolo-ocr.ai) reads photos, screenshots, and scanned documents with a **single unified crop-free
YOLO26-OCR model** loaded directly through `YOLO("yolo26m-ocr.pt")`. One backbone detects oriented words and reads all
9 global scripts from shared features—no second recognizer model, no crop pipeline, and no ONNX Runtime dependency. Each
`Results` object returns ordered `result.texts` alongside `result.obb`, `result.plot()`, and `result.to_json()`, plus
lazy full-document parsing (`result.blocks` and `result.to_markdown()`) for layout, tables, display LaTeX formulas, and
multi-column reading order with zero overhead when only reading `result.texts`.

## Run Scene and Document OCR with YOLO26

[Install](../quickstart.md) `ultralytics>=8.4.269` for full document parsing (`>=8.4.253` for plain OCR).
YOLO26-OCR supports Python 3.8+ on CPU and GPU (`torch>=2.0` required for structured `result.blocks`). The first run
downloads `yolo26m-ocr.pt` (114 MB). Reuse one `YOLO` instance across files to load the model once.

!!! example "Read an image, run presaved OpenVINO / TensorRT, scan a PDF, or use the CLI"

    === "Python (`YOLO`)"

        ```python
        from ultralytics import YOLO

        # Load the model once and reuse it for every file
        model = YOLO("yolo26m-ocr.pt")

        # Pass an image or a PDF; you get one result per image or page
        results = model("page.jpg")

        # Words are in reading order; confidence runs from 0.6 to 1 (lower reads are dropped)
        for word in results[0].texts:
            print(word["line"], word["text"], word["confidence"])

        # Save a copy with the words and their polygons drawn on it
        results[0].save("ocr.jpg")
        ```

        Pass an image, PDF, or video by path or URL, a folder of images, a pattern such as `"scans/*.pdf"`, a list of
        images, a PIL image, a NumPy array (BGR), a tensor, or a CSV file of paths. For several PDFs use a pattern that
        ends in `.pdf`: a folder skips them and a list cannot hold them. Open raw image bytes with PIL first, and save
        PDF bytes to a `.pdf` file. See [every input source](../modes/predict.md#inference-sources).

    === "Document Markdown"

        Call `result.to_markdown()` or `result.blocks` on any PyTorch `.pt` result (`torch>=2.0`) to extract headings,
        paragraphs, tables, and display LaTeX formulas in reading order—sharing the same backbone with zero extra cost
        when you only access `result.texts`:

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26m-ocr.pt")

        # Parse a single page image directly into Markdown
        result = model("page.jpg")[0]
        print(result.to_markdown())

        # Or stream a multi-page PDF into one Markdown document
        pages = [r.to_markdown() for r in model("document.pdf", stream=True)]
        with open("document.md", "w", encoding="utf-8") as f:
            f.write("\n\n---\n\n".join(pages))
        ```

    === "CPU (Presaved OpenVINO)"

        Export once to save a portable OpenVINO checkpoint (`det.xml`, `head.xml`, `metadata.yaml`), then load the
        presaved directory directly in `YOLO` for ~1.9x faster CPU inference (4 pinned threads on a dense form, see
        [Runtime Speedups](#runtime-speedups-yolo26m-ocrpt)):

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
        # Predict on an image, PDF, directory, or video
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
        through YOLO26-OCR. From Ultralytics 8.4.270, filled form fields are read too, as are FreeText annotations (text
        boxes typed onto the page) when the PDF stores their appearance. `pypdfium2` installs lazily on first PDF use:

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26m-ocr.pt")

        # stream=True returns one page at a time, so long files don't fill memory
        for page, result in enumerate(model("document.pdf", stream=True), 1):
            # Join the words of the page in reading order
            print(page, " ".join(word["text"] for word in result.texts))
        ```

        PDF streaming works with every YOLO task (`detect`, `segment`, `obb`, `ocr`, etc.). See
        [PDF sources and limits](../modes/predict.md#documents).

## OCR Results

`result.texts` contains one record per read, of one or more words, in original image coordinates, even on rotated pages.
Reads with a recognition confidence below 0.6 are dropped. `result.obb`
holds the corresponding oriented bounding boxes, and `result.to_json()` / `result.to_csv()` / `result.to_df()` export
the recognized words directly.

| Key                    | Type                | Description                                                      |
| ---------------------- | ------------------- | ---------------------------------------------------------------- |
| `text`                 | `str`               | Recognized text.                                                 |
| `confidence`           | `float`             | Recognition confidence; always `1.0` for a PDF's own text layer. |
| `detection_confidence` | `float`             | YOLO detector confidence.                                        |
| `detection_index`      | `int`               | Source detection index before reading-order sorting.             |
| `line`                 | `int`               | Zero-based line number in reading order.                         |
| `polygon`              | `list[list[float]]` | Four corners of the oriented word polygon.                       |

To print lines and save high-confidence words as JSON, filter by recognition confidence and group by `line`:

```python
import json
from itertools import groupby

from ultralytics import YOLO

model = YOLO("yolo26m-ocr.pt")

# Keep the words read with a confidence of at least 80%
result = model("page.jpg")[0]
words = [text for text in result.texts if text["confidence"] >= 0.8]

# Join the words that share a line number
lines = [" ".join(text["text"] for text in group) for _, group in groupby(words, key=lambda text: text["line"])]
print("\n".join(lines))

# Save each kept word with its position
with open("words.json", "w", encoding="utf-8") as f:
    json.dump(words, f, ensure_ascii=False)
```

### Document Blocks and Markdown

PyTorch `yolo26*-ocr.pt` models also parse full documents into structured reading-order blocks. `result.to_markdown()`
renders the page as Markdown (with headings, lists, Markdown or HTML tables, and `$$...$$` display LaTeX formulas; pass
`headers_footers=False` on `ultralytics>=8.4.270` to omit running page headers and footers), and `result.blocks` returns
the same blocks as a list of dictionaries.
The document heads are built and run lazily on the first access to `result.blocks` or `result.to_markdown()`, so plain
OCR (`result.texts`) pays zero extra load time, GPU memory, or latency:

```python
from ultralytics import YOLO

model = YOLO("yolo26m-ocr.pt")
result = model("page.jpg")[0]

markdown = result.to_markdown()
for block in result.blocks or []:
    print(block["type"], block["bbox"], block["text"][:60])
```

Each entry in `result.blocks` has the following keys:

| Key          | Type          | Description                                                                                                                                                 |
| ------------ | ------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `type`       | `str`         | One of 11 layout types: `title`, `section_header`, `text`, `list_item`, `table`, `formula`, `caption`, `footnote`, `picture`, `page_header`, `page_footer`. |
| `confidence` | `float`       | Layout region confidence (`0.0` for orphan text lines outside detected regions).                                                                            |
| `bbox`       | `list[float]` | Axis-aligned `[x1, y1, x2, y2]` bounding box in original image coordinates.                                                                                 |
| `text`       | `str`         | Block content: joined prose, Markdown table (or HTML table when cells merge), or display LaTeX for `formula` blocks.                                        |
| `html`       | `str \| None` | `<table>...</table>` HTML markup for `table` blocks (`None` for all other block types).                                                                     |
| `level`      | `int \| None` | Heading depth (`1` for `title`, `2`–`6` for `section_header`, `None` for other blocks).                                                                     |

Structured `result.blocks` requires a `.pt` checkpoint with document heads and `torch>=2.0`. Otherwise—such as with
exported OpenVINO or TensorRT models or `torch<2.0`—`result.blocks` is `None` and `result.to_markdown()` returns the
line-grouped plain text. Note that pickling a PyTorch OCR `Results` object resolves pending lazy `result.blocks` before
serialization.

### Read Text Inside Your Own Detections

To read only a label, a license plate, or a screen, find it with your own detector and pass each crop to the OCR model:

```python
from ultralytics import YOLO

detector = YOLO("path/to/best.pt")  # your trained detection model
ocr = YOLO("yolo26m-ocr.pt")

# Find the objects, then cut out each box and read it
result = detector("image.jpg")[0]
for x1, y1, x2, y2 in result.boxes.xyxy.int().tolist():
    crop = result.orig_img[y1:y2, x1:x2]
    print([text["text"] for text in ocr(crop)[0].texts])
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

Start with `YOLO("yolo26m-ocr.pt")`. The default `imgsz=1920` retains small print without upscaling smaller images.
Export once to OpenVINO for CPU or TensorRT for NVIDIA GPUs and load the presaved checkpoint directly in production.

| Goal                         | Load with `YOLO(...)`                | Trade-off                                                                                             |
| ---------------------------- | ------------------------------------ | ----------------------------------------------------------------------------------------------------- |
| Balanced accuracy & speed    | `YOLO("yolo26m-ocr.pt")`             | Single 114 MB 9-script OCR + document checkpoint, FP16 on CUDA, HW BF16 on modern CPUs.               |
| Peak accuracy                | `YOLO("yolo26x-ocr.pt")`             | Highest accuracy across scene text, receipts, and full-page documents (291 MB).                       |
| Smallest download / fastest  | `YOLO("yolo26n-ocr.pt")`             | Compact 30 MB nano checkpoint ideal for CI and edge devices.                                          |
| Fast CPU inference           | `YOLO("yolo26m-ocr_openvino_model")` | Presaved OpenVINO IR exported via `model.export(format="openvino")` (~1.9x faster on CPU, 4 threads). |
| Peak NVIDIA GPU throughput   | `YOLO("yolo26m-ocr.engine")`         | Presaved FP16 TensorRT engine exported via `model.export(format="engine")`.                           |
| Lower latency on clean scans | `model("page.jpg", imgsz=1600)`      | Faster throughput on clean high-DPI scans; pass `imgsz=2048` for very dense pages.                    |

YOLO26-OCR checkpoints come in five sizes (`yolo26n-ocr.pt`, `yolo26s-ocr.pt`, `yolo26m-ocr.pt`, `yolo26l-ocr.pt`, and
`yolo26x-ocr.pt`), all sharing the same unified 9-script vocabulary and crop-free architecture.

### Prediction Defaults and Limits

YOLO26-OCR models use their own prediction defaults, which differ from the general
[inference arguments](../modes/predict.md#inference-arguments): `conf=0.18`, `iou=0.45`, `max_det=2048`, and
`imgsz=1920`.

They support prediction and export only. Training and validation are not available, and the only export formats are
OpenVINO and TensorRT.

### Why are words missing on dense pages?

Check `len(result.obb)` after reading a page. It includes detections with empty reads.

- **At the limit**, increase `max_det`, for example `model(image, max_det=4096)` (default is `2048`).
- **Below the limit**, small print can disappear when a large page is downscaled, or when a scanned PDF is rendered at
  the default 150 dpi. Render the PDF page at 300 dpi and raise `imgsz` (presaved TensorRT engines support up to
  `2048x2048`):

```python
import pypdfium2  # pip install pypdfium2

from ultralytics import YOLO

model = YOLO("yolo26m-ocr.pt")

pdf = pypdfium2.PdfDocument("document.pdf")
pdf.init_forms()  # include filled form fields
image = pdf[0].render(scale=300 / 72).to_pil()  # first page
result = model(image, imgsz=2048, max_det=4096)[0]
```

## How Unified Crop-Free YOLO26-OCR Works

1. **Single-backbone feature extraction**: A fused stride-1 detail stem captures high-resolution `P0` features alongside
   the YOLO26 OBB backbone's `P2` features and word polygon detections in one pass.
2. **Page rotation & orientation**: Elongated word polygons estimate page rotation (mod 180°). All detected words are
   read in one bucketed pass directly from aligned `(P0, P2)` features; only when mean confidence across up to 8 widest
   words falls below 0.84 is the opposite 180° orientation tested, and if more confident, the page is flipped and all
   words are re-read.
3. **Reading order & RTL support**: Words are grouped by baseline, split at gaps wider than 1.25 text heights, and
   Arabic lines automatically restore logical bidirectional reading order.
4. **Lazy shared-backbone document parsing**: When `result.blocks` or `result.to_markdown()` is accessed on a PyTorch
   `.pt` model (`torch>=2.0`), lightweight layout, table-structure (2D axial edge-merge), and syntax-constrained LaTeX
   formula heads tap `(P2, P3, P4)` directly from the same frozen YOLO26 backbone (zero duplicated backbone weights) and
   order all blocks via iterative XY-cut multi-column and vertical-CJK reading order.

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

### Model Family & Competitor Comparison (Held-Out XFUND v1.0)

[![Scatter chart of word F1 against GPU time per page for 15 OCR models, with the five YOLO26-OCR sizes at the top left from 92.94% at 24.6 ms to 96.97% at 69.2 ms](https://cdn.ul.run/i/6afa1ea5487f7c06562049e34a95dc0f.avif)](https://cdn.ul.run/i/6afa1ea5487f7c06562049e34a95dc0f.avif)

All five compound-scaled `YOLO26-OCR` checkpoints share the same unified 21,513-token 9-script vocabulary and are
evaluated at their default `imgsz=1920` on **NVIDIA RTX PRO 6000 Blackwell** (TensorRT FP16) and **AMD EPYC 9655**
(OpenVINO FP16 IR / HW BF16, 4 pinned threads per worker) against official native `PaddleOCR 3.8.0` (`PP-OCRv4`,
`PP-OCRv5`, `PP-OCRv6`, document orientation and unwarping disabled), `RapidOCR`, `docTR`, and `EasyOCR`—each run in
its **default single-checkpoint configuration without per-language switching**—on 350 held-out XFUND v1.0 forms (7
languages) plus public Korean-200K (60 pages) and Arabic `arocrbench` (50 pages, character similarity `1 - NED`; `0.0`
indicates that a baseline's default single checkpoint omits that script):

| Model / System           | 9-Script |  Size (MB) | XFUND Char / Word F1 (%) | GPU Blackwell (ms) | CPU EPYC 4t (ms) | Korean / Arabic Sim (%) |
| ------------------------ | :------: | ---------: | :----------------------: | -----------------: | ---------------: | :---------------------: |
| `yolo26n-ocr.pt`         |    ✅    |      29.94 |      97.55 / 92.94       |           **24.6** |        **677.4** |       88.4 / 95.9       |
| `yolo26s-ocr.pt`         |    ✅    |      59.70 |      98.09 / 95.13       |               26.2 |          1,151.3 |       91.7 / 98.1       |
| **`yolo26m-ocr.pt`**     |    ✅    | **114.16** |    **98.49 / 96.68**     |           **36.1** |      **2,904.4** |     **91.4 / 99.3**     |
| `yolo26l-ocr.pt`         |    ✅    |     149.58 |    **98.56** / 96.79     |               47.1 |          4,395.2 |     88.7 / **99.5**     |
| **`yolo26x-ocr.pt`**     |    ✅    |     291.34 |    98.53 / **96.97**     |               69.2 |          9,132.9 |   **92.2** / **99.5**   |
| PP-OCRv6 Tiny (native)   |    —     |        ~16 |      96.00 / 87.82       |              174.3 |          3,693.4 |       9.5 / 10.7        |
| PP-OCRv6 Small (native)  |    —     |        ~30 |      98.40 / 96.05       |              478.1 |          6,076.7 |        3.8 / 0.0        |
| PP-OCRv6 Medium (native) |    —     |        ~80 |      98.32 / 96.63       |              714.3 |         18,219.4 |        5.9 / 0.0        |
| PP-OCRv5 Mobile (native) |    —     |        ~16 |      97.33 / 91.80       |              258.0 |          8,083.5 |        6.5 / 5.7        |
| PP-OCRv5 Server (native) |    —     |       ~100 |      96.95 / 82.68       |              418.4 |         23,186.2 |       10.6 / 2.3        |
| PP-OCRv4 Mobile (native) |    —     |        ~16 |      93.90 / 67.53       |              264.7 |          7,786.6 |        2.2 / 1.4        |
| PP-OCRv4 Server (native) |    —     |       ~100 |      94.83 / 78.91       |              363.6 |         27,868.9 |        6.4 / 1.7        |
| RapidOCR (PP-OCRv4 ONNX) |    —     |        ~20 |      93.09 / 65.31       |              219.4 |          2,284.5 |        1.6 / 0.8        |
| docTR (Mindee)           |    —     |       ~120 |      86.78 / 60.69       |               95.2 |          4,633.7 |       0.0 / 12.1        |
| EasyOCR                  |    —     |       ~150 |      85.23 / 58.27       |            1,167.6 |         23,675.4 |       4.7 / 12.2        |

For the test conditions, the cases where other systems score higher, and a script to compare the five sizes on your own
pages, read the [YOLO26-OCR benchmark article](https://www.ultralytics.com/blog/ocr-benchmark).

### Runtime Speedups (`yolo26m-ocr.pt`)

Exporting `yolo26m-ocr.pt` once via `model.export()` yields consistent speedups across GPU and CPU (`imgsz=1920`, no
plotting):

| Runtime                           | Model / Checkpoint               | Device                            | Workload                         | Mean Latency (ms) | Notes                                                          |
| --------------------------------- | -------------------------------- | --------------------------------- | -------------------------------- | ----------------: | -------------------------------------------------------------- |
| PyTorch (default, FP16)           | `yolo26m-ocr.pt`                 | NVIDIA RTX PRO 6000 Blackwell     | XFUND-350 dense forms            |              66.1 | Zero export step, auto-downloads 114 MB checkpoint.            |
| **TensorRT (presaved `.engine`)** | **`yolo26m-ocr.engine`**         | **NVIDIA RTX PRO 6000 Blackwell** | **XFUND-350 dense forms**        |          **36.1** | **1.83x faster** on GPU via `model.export(format="engine")`.   |
| PyTorch (HW BF16)                 | `yolo26m-ocr.pt`                 | CPU (AMD EPYC 9655)               | Dense XFUND form (4 threads)     |           4,142.3 | Pure PyTorch, zero extra runtime packages.                     |
| **OpenVINO (FP16 IR / HW BF16)**  | **`yolo26m-ocr_openvino_model`** | **CPU (AMD EPYC 9655)**           | **Dense XFUND form (4 threads)** |       **2,142.3** | **1.93x faster** on CPU via `model.export(format="openvino")`. |

### Document Parsing Benchmarks (`result.to_markdown(headers_footers=False)`)

All five `yolo26*-ocr.pt` checkpoints include shared-backbone layout, table, and display-formula heads evaluated on
external **DocParsingBench** (1,400 pages, full-page edit distance—lower is better), **olmOCR-bench** (8,413 unit tests
across math, tables, reading order, headers/footers—higher is better), and `pdflatex` compile rate across >3,100
extracted display formulas per scale (plain OCR stays bit-exact with zero latency overhead; calling `.to_markdown()` adds
~41–54 ms per page on RTX PRO 6000 Blackwell):

| Checkpoint           |  Size (MB) | DocParsingBench FullEdit (↓) | olmOCR-bench (↑) | LaTeX Compiles (↑) |
| -------------------- | ---------: | ---------------------------: | ---------------: | -----------------: |
| `yolo26n-ocr.pt`     |      29.94 |                       0.3725 |            48.0% |             99.56% |
| `yolo26s-ocr.pt`     |      59.70 |                       0.3133 |            49.7% |             99.54% |
| **`yolo26m-ocr.pt`** | **114.16** |                   **0.2605** |        **54.0%** |             99.18% |
| `yolo26l-ocr.pt`     |     149.58 |                       0.2552 |            52.5% |         **99.75%** |
| **`yolo26x-ocr.pt`** |     291.34 |                   **0.2502** |            53.2% |             99.60% |

## Migrate from solutions.OCR

Ultralytics 8.4.253 replaced `solutions.OCR` with YOLO26-OCR models that load in `YOLO`. `solutions.OCR` now raises
`AttributeError`, importing `OCR` or `ultralytics.solutions.ocr` fails, and `yolo solutions ocr` warns that `ocr` is not
a valid solution and runs [object counting](object-counting.md) instead.

|        | 8.4.252 and earlier                    | 8.4.253 and later                                   |
| ------ | -------------------------------------- | --------------------------------------------------- |
| Python | `solutions.OCR()("page.jpg").texts`    | `YOLO("yolo26m-ocr.pt")("page.jpg")[0].texts`       |
| CLI    | `yolo solutions ocr source="page.jpg"` | `yolo predict model=yolo26m-ocr.pt source=page.jpg` |

The `recognizer` argument has no equivalent, because one model now detects and reads. For faster inference, export to
[OpenVINO or TensorRT](#how-do-i-export-presaved-openvino-or-tensorrt-checkpoints) instead. To keep the old pipeline,
pin `ultralytics==8.4.252`. If you passed your own detector as `model`, see
[Read Text Inside Your Own Detections](#read-text-inside-your-own-detections).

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
