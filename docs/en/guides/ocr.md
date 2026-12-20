---
title: YOLO-OCR - Scene Text Detection and Recognition with YOLO26
comments: true
description: Run YOLO-OCR to detect, read, and order scene and document text at any rotation with Ultralytics YOLO26-Text detectors and PP-OCRv6, or read pre-cropped text lines in batches.
keywords: Ultralytics, YOLO-OCR, YOLO26, OCR, scene text, document OCR, text detection, text recognition, TextRecognizer, text line recognition, PP-OCRv6, PP-OCRv5, Korean OCR, Cyrillic OCR, Arabic OCR, ONNX Runtime
---

# Ultralytics YOLO-OCR for Scene and Document Text

[YOLO-OCR](https://www.yolo-ocr.ai/) reads photos, screenshots, and scanned pages. YOLO26-Text locates words and
PP-OCRv6 reads them. Each word comes back with a line number, coordinates, and separate detection and recognition scores.

## Run Scene Text OCR with YOLO26

[Install](../quickstart.md) `ultralytics>=8.4.248` to run these examples.
The [OCR solution](../reference/solutions/ocr.md) supports Python 3.8+ on CPU and Python 3.11+ on NVIDIA GPUs.
The first run downloads YOLO26m-Text (47 MB) and PP-OCRv6 (77 MB) and installs ONNX Runtime if needed.
Reuse one `OCR` instance across files to load the models only once.

!!! example "Read an image, scan a PDF, or annotate a video"

    === "Image"

        ```python
        from ultralytics import solutions

        ocr = solutions.OCR(show_boxes=False)
        result = ocr("page.jpg")
        for word in result.texts:
            print(word["line"], word["text"], word["confidence"])
        ```

        Pass a local image path, a PIL image, or a BGR NumPy array. To draw the words, use `solutions.OCR()`
        and save `result.plot_im` with `cv2.imwrite("ocr.jpg", result.plot_im)`.

    === "PDF"

        Install `pypdfium2` and render one page at a time. Start at 150 dpi and increase the resolution for
        [small print](#why-are-words-missing-on-dense-pages).

        ```python
        from contextlib import closing

        import pypdfium2 as pdfium

        from ultralytics import solutions

        ocr = solutions.OCR(show_boxes=False, verbose=False)
        with pdfium.PdfDocument("document.pdf") as doc:
            for number, page in enumerate(doc, 1):
                with closing(page), closing(page.render(scale=150 / 72)) as bitmap:
                    result = ocr(bitmap.to_numpy())
                print(number, " ".join(word["text"] for word in result.texts))
        ```

        [PDFium](https://pypdfium2.readthedocs.io/en/stable/python_api.html#incompatibility-with-threading) requires serial calls
        within each process. Use separate processes to render PDFs in parallel.

    === "Video (CLI)"

        ```bash
        yolo solutions ocr source="path/to/video.mp4"
        ```

        The CLI saves `ocr.avi` under `runs`. Use Python to access the recognized text.

## OCR Results

`result.texts` contains one record per nonempty read. The [result](../reference/solutions/solutions.md#ultralytics.solutions.solutions.SolutionResults)
uses original image coordinates, even on rotated pages. For a PDF, these are pixels on the rendered page.

| Key                    | Type                | Description                                                      |
| ---------------------- | ------------------- | ---------------------------------------------------------------- |
| `text`                 | `str`               | Recognized text.                                                 |
| `confidence`           | `float`             | Recognition confidence, kept separate from detection confidence. |
| `detection_confidence` | `float`             | YOLO detector confidence.                                        |
| `detection_index`      | `int`               | Source detection index before reading-order sorting.             |
| `line`                 | `int`               | Zero-based line number in reading order.                         |
| `polygon`              | `list[list[float]]` | Four corners for a box or oriented box, or the mask outline.     |

To print lines and save high-confidence words as JSON, filter by recognition confidence and group by `line`.
OCR reads across the page from left to right, so check the order on multi-column pages.

```python
import json
from itertools import groupby

words = [text for text in result.texts if text["confidence"] >= 0.8]
lines = [" ".join(text["text"] for text in group) for _, group in groupby(words, key=lambda text: text["line"])]
print("\n".join(lines))
with open("words.json", "w", encoding="utf-8") as f:
    json.dump(words, f, ensure_ascii=False)
```

On the [benchmark photos](#benchmarks), this filter raised word precision from 76.3% to 82.9% and reduced recall
from 76.2% to 75.6% with the default recognizer on GPU.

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

## Choose a Model and Recognizer

Start with `solutions.OCR()`. The default YOLO26m-Text detector uses up to 1600 pixels on the long side, so it
can retain small print without running the largest detector. Small images run at their own size rounded up to
the next multiple of 32. Compare [accuracy and latency](#benchmarks) on images like yours.

| Goal                            | Pass to `solutions.OCR()`             | Trade-off                                                                                                                                                           |
| ------------------------------- | ------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Single 9-script crop-free model | `model="yolo26m-ocr.pt"`              | Single 82 MB checkpoint covering 9 global scripts (Latin, Simplified & Traditional Chinese, Japanese, Cyrillic, Korean, Devanagari, Thai, Arabic) without PP-OCRv6. |
| Read finer print                | `imgsz=1920`                          | Helps only with larger source images. More pixels and words cost time.                                                                                              |
| Reduce download size            | `model="yolo26n-text.pt"`             | A 5.7 MB detector with lower word accuracy.                                                                                                                         |
| Reduce CPU latency              | `recognizer="openvino"`               | Runs PP-OCRv6 on CPU with OpenVINO. Check accuracy on your hardware.                                                                                                |
| Read English faster on CPU      | `recognizer="en_PP-OCRv5_mobile_rec"` | A smaller alphabet and lower accuracy on mixed-language images.                                                                                                     |
| Reduce NVIDIA GPU latency       | `recognizer="tensorrt"`               | Faster recognition after [building the engine](#can-i-run-pp-ocrv6-recognition-with-tensorrt).                                                                      |

[YOLO26-Text checkpoints](https://platform.ultralytics.com/ultralytics-yolo/yolo26-text) come in five sizes from
`n` to `x`. For sideways scans with many numbers, compare `model="yolo26l-text.pt", imgsz=1600` on your own
pages. To train a detector, see the [Scene Text OBB dataset](../datasets/obb/scene-text.md).

### `OCR` Arguments

| Argument      | Type                      | Default             | Description                                                                                                                                                                                         |
| ------------- | ------------------------- | ------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `model`       | `str`                     | `'yolo26m-text.pt'` | Text detector. You can also [use your own detection, OBB, or segmentation model](#read-text-inside-your-own-detections) with one word or line per region.                                           |
| `imgsz`       | `int`, `tuple`, or `list` | `1600`              | Cap the long side or pass a target (height, width). Other detector names retain a default of 1280.                                                                                                  |
| `recognizer`  | `str` or `Callable`       | `'paddleocr'`       | PP-OCRv6 on ONNX Runtime. Choose OpenVINO, [TensorRT](#can-i-run-pp-ocrv6-recognition-with-tensorrt), a [language model](#supported-languages), or a [custom recognizer](#use-a-custom-recognizer). |
| `show_boxes`  | `bool`                    | `True`              | Set to `False` to skip drawing. Word polygons and scores are still returned.                                                                                                                        |
| `line_width`  | `int`                     | `2`                 | Width of the text outlines in pixels.                                                                                                                                                               |
| `show`        | `bool`                    | `False`             | Display the annotated image in a window. Use `result.plot_im` in a notebook or on a headless server.                                                                                                |
| `show_labels` | `bool`                    | `True`              | Draw recognized text on the image. Turn this off to keep only the outlines.                                                                                                                         |
| `show_conf`   | `bool`                    | `True`              | Append recognition confidence to each visible text label.                                                                                                                                           |
| `verbose`     | `bool`                    | `True`              | Log the input shape, detection counts, and processing time.                                                                                                                                         |

Set [detector options](../solutions/index.md#solutions-arguments) such as `classes`, `device`, and `quantize` when you
create `OCR`. You can override `conf`, `iou`, `imgsz`, and `max_det` for one image without reloading either model.

### Why are words missing on dense pages?

Check `len(ocr.boxes)` immediately after reading a page. It includes detections with empty reads.

- **At the limit**, try `ocr(image, max_det=4096)`. The published YOLO26-Text checkpoints save a limit of 1,500.
  PyTorch prediction defaults to 1,000 or the higher `max_det` saved during training. An explicit value overrides it.
- **Below the limit**, small print can disappear when the detector resizes the page. Render at 300 dpi and try
  `ocr(image, imgsz=3200, max_det=4096)`. For dense spreadsheets, compare a 600 dpi render with
  `ocr(image, imgsz=3840, max_det=8192)` if memory allows.

## How Scene Text OCR Works

YOLO-OCR estimates page rotation from elongated word boxes and crops each word directly from the original image
with a margin of 15% of the text height. It reads up to eight wide crops in both directions and keeps the more
confident orientation. A page with only short, nearly square words may stay unrotated.

The recognizer reads the remaining crops in batches of eight sorted by width. OCR groups words by baseline
and splits a line at gaps wider than 1.25 times the line height. For segmentation masks, it reads the
smallest enclosing rotated rectangle and returns the original outline.

## Supported Languages

Choose the recognizer for your script. OCR uses one recognizer per instance. The default PP-OCRv6 alphabet has
18,708 characters, including digits, punctuation, and common currency symbols. An unsupported script can produce
a confident but incorrect read, such as Latin `TEKCT` for Cyrillic `ТЕКСТ`.

| Script        | Languages                                                                                                                                                                       | Coverage                                                                           |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| Chinese (CJK) | Simplified and Traditional Chinese                                                                                                                                              | ✅ About 15,600 CJK characters                                                     |
| Japanese      | Japanese                                                                                                                                                                        | ✅ Hiragana, katakana, and kanji                                                   |
| Latin         | English, French, German, Spanish, Portuguese, Italian, Dutch, Swedish, Finnish, Danish, Norwegian, Polish, Czech, Hungarian, Romanian, Turkish, Croatian, Indonesian, and Malay | ✅ Every letter and accented letter except German capital `ẞ` and Spanish `¡`      |
| Latin         | Vietnamese                                                                                                                                                                      | ⚠️ Partial: most toned vowels, such as `ạ`, `ế`, `ở`, and `ữ`, are missing         |
| Greek         | Greek                                                                                                                                                                           | ⚠️ Partial: base letters only. Accented letters and final `ς` are missing          |
| Cyrillic      | Russian, Ukrainian, Belarusian, Bulgarian, Serbian, Kazakh, and others                                                                                                          | ❌ Not in PP-OCRv6. Use a [language model](#read-other-scripts)                    |
| Other         | Korean (Hangul), Arabic, Hebrew, Hindi and other Devanagari, Thai                                                                                                               | ❌ Not in PP-OCRv6. Use a [language model](#read-other-scripts), except for Hebrew |

### Read Other Scripts

Pass the PP-OCRv5 model name, for example `solutions.OCR(recognizer="korean_PP-OCRv5_mobile_rec")`.
The weights download on first use and run on ONNX Runtime.

| `recognizer`                     | Script and example languages                                        |
| -------------------------------- | ------------------------------------------------------------------- |
| `korean_PP-OCRv5_mobile_rec`     | Korean (Hangul) and Latin letters                                   |
| `cyrillic_PP-OCRv5_mobile_rec`   | Cyrillic: Russian, Ukrainian, Bulgarian, Serbian, Kazakh, Mongolian |
| `eslav_PP-OCRv5_mobile_rec`      | East Slavic Cyrillic: Russian, Ukrainian, Belarusian                |
| `arabic_PP-OCRv5_mobile_rec`     | Arabic script: Arabic, Persian, Urdu, Uyghur                        |
| `devanagari_PP-OCRv5_mobile_rec` | Devanagari: Hindi, Marathi, Nepali                                  |
| `th_PP-OCRv5_mobile_rec`         | Thai                                                                |
| `el_PP-OCRv5_mobile_rec`         | Greek, including accented letters and final `ς`                     |
| `ta_PP-OCRv5_mobile_rec`         | Tamil                                                               |
| `te_PP-OCRv5_mobile_rec`         | Telugu                                                              |
| `latin_PP-OCRv5_mobile_rec`      | Latin-script languages, in a smaller and faster model than PP-OCRv6 |
| `en_PP-OCRv5_mobile_rec`         | English, in a smaller and faster model than PP-OCRv6                |

For Hebrew, use a [custom recognizer](#use-a-custom-recognizer). See
[PaddleOCR's recognition models](https://www.paddleocr.ai/latest/en/version3.x/module_usage/text_recognition.html)
for per-model accuracy and speed.

## Read Text Inside Your Own Detections

For license plates or serial numbers, pass your detection, OBB, or segmentation model to `OCR`. Each region should
contain a single line of text along its long side. Set `imgsz` to your detector's training size.

```python
from ultralytics import solutions

ocr = solutions.OCR(model="path/to/license-plate-detector.pt", classes=[0], imgsz=640)
result = ocr("path/to/image.jpg")
print([item["text"] for item in result.texts])
```

The
[number plate recognition notebook in Colab](https://colab.research.google.com/github/ultralytics/notebooks/blob/main/notebooks/how-to-use-ultralytics-yolo-ocr-for-number-plate-recognition.ipynb)
runs this setup on a video. You can also [view the source on GitHub](https://github.com/ultralytics/notebooks/blob/main/notebooks/how-to-use-ultralytics-yolo-ocr-for-number-plate-recognition.ipynb).

## Read Pre-Cropped Text Lines in Batches

If you already have upright BGR crops, skip detection. `TextRecognizer` returns one `(text, confidence)` pair per
crop in input order. It resizes crops to 48 pixels high and groups similar widths into batches of eight.

```python
import cv2

from ultralytics.solutions.ocr import TextRecognizer

recognize = TextRecognizer()
crops = [cv2.imread("line1.png"), cv2.imread("line2.png")]
for text, confidence in recognize(crops):
    print(f"{text} ({confidence:.2f})")
```

For another [script](#read-other-scripts), include the file extension, as in
`TextRecognizer("korean_PP-OCRv5_mobile_rec.onnx")`. Tall crops are tried sideways first. Correct upside-down
crops yourself or use `solutions.OCR` on the original page.

## Use a Custom Recognizer

Pass a configured `TextRecognizer` to read crops in batches. For example, the optional `rapidocr==3.10.1`
package includes a smaller PP-OCRv6 model. Use it with the same detector, rotation handling, and word coordinates.

```python
from importlib.metadata import distribution

from ultralytics import solutions
from ultralytics.solutions.ocr import TextRecognizer

weights = distribution("rapidocr").locate_file("rapidocr/models/PP-OCRv6_rec_small.onnx")
recognize = TextRecognizer(str(weights), device="cpu")
ocr = solutions.OCR(recognizer=recognize, show_boxes=False)
print(ocr("page.jpg").texts)
```

You can also pass a function as `recognizer`. It receives one BGR NumPy crop per call and returns
`(text, confidence)`. Use `""` for unreadable text and a numeric score that OCR can compare across rotations.

## Benchmarks

On 300 [HierText](https://github.com/google-research-datasets/hiertext) validation photos, changing only the
recognizer runtime cut mean file-to-result time by 32% on CPU with OpenVINO and 44% on GPU with TensorRT.
Both stayed within 0.03 percentage points of the default word F1 on the same device.

=== "File to Result"

    Mean milliseconds per JPEG, including decoding, detection, recognition, reading order, and drawing.
    All rows use PP-OCRv6 medium. The first three metrics use ONNX Runtime. The last column switches recognition
    to TensorRT. Lower times are better.

    | Detector                   | `imgsz`  | GPU word F1 (%) | CPU (ms) | GPU (ms) | GPU + TensorRT (ms) |
    | -------------------------- | -------- | --------------- | -------- | -------- | ------------------- |
    | YOLO26n-Text               | 1280     | 73.67           | 1116     | 89.1     | 51.5                |
    | YOLO26s-Text               | 1600     | 74.49           | 1056     | 90.1     | 50.3                |
    | **YOLO26m-Text (default)** | **1600** | **76.23**       | **1322** | **97.0** | **54.1**            |
    | YOLO26l-Text               | 1600     | 75.94           | 1532     | 103.3    | 57.6                |
    | YOLO26x-Text               | 1280     | 76.23           | 1660     | 110.5    | 64.8                |
    | YOLO26x-Text               | 1600     | 76.69           | 1946     | 107.4    | 66.9                |

=== "Detector Size"

    Word F1 (%) with the TensorRT recognizer. Higher is better. The longest side of each photo was at most
    1600 pixels, so a higher cap would process the same pixels.

    | Detector     | `imgsz=640` | `imgsz=960` | `imgsz=1280` | `imgsz=1600` |
    | ------------ | ----------- | ----------- | ------------ | ------------ |
    | YOLO26n-Text | 69.78       | 72.92       | **73.67**    | 72.95        |
    | YOLO26s-Text | 71.85       | 73.75       | 74.16        | **74.53**    |
    | YOLO26m-Text | 73.60       | 74.66       | 76.20        | **76.21**    |
    | YOLO26l-Text | 73.76       | 75.00       | **75.97**    | 75.95        |
    | YOLO26x-Text | 74.69       | 75.17       | 76.20        | **76.68**    |

=== "Recognizer"

    YOLO26m-Text at `imgsz=1600`. The English and Latin models cover fewer characters.

    | `recognizer`                | CPU F1 (%) | CPU (ms) | GPU F1 (%) | GPU (ms) |
    | --------------------------- | ---------- | -------- | ---------- | -------- |
    | `paddleocr`                 | 75.89      | 1322     | 76.23      | 97.0     |
    | `openvino`                  | 75.87      | 900      | —          | —        |
    | `tensorrt`                  | —          | —        | 76.21      | 54.1     |
    | `en_PP-OCRv5_mobile_rec`    | 72.68      | 819      | 72.68      | 73.8     |
    | `latin_PP-OCRv5_mobile_rec` | 72.76      | 863      | 72.80      | 76.0     |

- **Accuracy** uses 29,039 legible words on 300 photos sampled evenly by image ID. We lowercase each word,
  keep letters and digits, drop words shorter than two characters, and count matches per image including repeats.
  This score ignores position and reading order.
- **Timing** averages the median of three warm passes per file with Ultralytics 8.4.248, eight AMD EPYC 9655
  cores per CPU worker or one NVIDIA RTX PRO 6000 Blackwell Server Edition, and ONNX Runtime 1.32,
  OpenVINO 2026.5 or TensorRT 11.5. Model loading and engine building are excluded.

## Dependencies and Licenses

| Component       | Required                                     | Role                                                         | License                                                                       |
| --------------- | -------------------------------------------- | ------------------------------------------------------------ | ----------------------------------------------------------------------------- |
| Ultralytics     | Yes                                          | YOLO detection, crop geometry, and result orchestration      | AGPL-3.0 or [Enterprise](https://www.ultralytics.com/license)                 |
| ONNX Runtime    | Default and language recognizers             | 1.12+ on CPU or 1.26+ on CUDA                                | MIT                                                                           |
| OpenVINO        | `recognizer="openvino"`                      | CPU recognition, 2025.4+                                     | [Apache-2.0](https://github.com/openvinotoolkit/openvino/blob/master/LICENSE) |
| PP-OCRv6 medium | `"paddleocr"`, `"openvino"` and `"tensorrt"` | Default recognition weights                                  | Apache-2.0                                                                    |
| PP-OCRv5 mobile | For a PP-OCRv5 language model name           | Language recognition weights from the Ultralytics assets     | Apache-2.0                                                                    |
| TensorRT        | Only for `recognizer="tensorrt"`             | FP16 PP-OCRv6 engine on NVIDIA GPUs, instead of ONNX Runtime | NVIDIA proprietary                                                            |
| Custom callable | No                                           | User-owned recognition integration                           | Defined by the backend                                                        |

PP-OCRv6 and PP-OCRv5 weights download on first use. Review the model card, such as
[PP-OCRv6 medium](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec) or
[Korean PP-OCRv5 mobile](https://huggingface.co/PaddlePaddle/korean_PP-OCRv5_mobile_rec), and redistribution terms
before packaging or deploying them. Each ONNX model names its source card in its `source` metadata. Custom checkpoint
licenses are separate.

## FAQ

### Can I run PP-OCRv6 recognition with TensorRT?

Use `solutions.OCR(recognizer="tensorrt")` or `TextRecognizer(device=0, engine=True)` on NVIDIA GPUs.
The first run can take over a minute. It builds an FP16 engine and caches it beside the ONNX model by TensorRT version
and GPU architecture. You can also pass a compatible `.engine` path to `TextRecognizer`. On other devices,
`recognizer="tensorrt"` falls back to ONNX Runtime.

FP16 can change individual reads even when aggregate scores are close. Check representative pages and critical
fields such as serial numbers before switching runtimes.

### Does OCR track text across video frames?

OCR processes frames independently, without track IDs or cached recognition.

### Can I export the complete OCR pipeline?

[Export mode](../modes/export.md) exports the detector. Deploy the recognizer separately and keep the code that
crops and orders the text. For formats that embed a detection limit, set `max_det` at export time.

### Can I use YOLO26 OCR in a commercial product?

The Ultralytics part of the OCR pipeline, including the YOLO26-Text detector, is available under AGPL-3.0 and the Ultralytics Enterprise License. If you use it in a product you keep closed-source, you need an Ultralytics Enterprise License. This applies unless you hold rights to use Ultralytics YOLO under a separate agreement with Ultralytics or one of its authorized licensees. The AGPL-3.0 route means open-sourcing your entire project under AGPL-3.0. The recognition weights and runtimes have their own licenses, listed in the [dependencies and licenses table](#dependencies-and-licenses). The [license checker for OCR products](https://www.ultralytics.com/license#license-qualification-survey) recommends a license for your use case in a few questions.
