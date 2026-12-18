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

Use Python 3.11+ for the default [OCR solution](../reference/solutions/ocr.md). The first run downloads
YOLO26m-Text (47 MB) and PP-OCRv6 (77 MB) and installs ONNX Runtime 1.26+ if needed. Create one `OCR` instance
and reuse it across files. On Python 3.8 to 3.10, pass a [custom recognizer](#use-a-custom-recognizer).

!!! example "Read an image, scan a PDF, or annotate a video"

    === "Image"

        ```python
        import cv2

        from ultralytics import solutions

        ocr = solutions.OCR()
        im0 = cv2.imread("path/to/image.jpg")  # JPEG, PNG, or another OpenCV image format
        assert im0 is not None, "Error reading image file"
        result = ocr(im0)
        cv2.imwrite("ocr.jpg", result.plot_im)

        for text in result.texts:
            print(text["line"], text["text"], text["confidence"])
        ```

    === "PDF"

        Install `pymupdf` separately. Render [one page at a time](https://www.ultralytics.com/blog/yolo-ocr-python#read-a-pdf)
        so the first result is available while the rest of the document is still on disk.

        ```python
        import cv2
        import numpy as np
        import pymupdf

        from ultralytics import solutions

        ocr = solutions.OCR(verbose=False)
        with pymupdf.open("document.pdf") as doc:
            for page in doc:
                pix = page.get_pixmap(dpi=150, alpha=False)
                rgb = np.frombuffer(pix.samples_mv, np.uint8).reshape(pix.height, pix.width, 3)
                result = ocr(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                print(page.number + 1, " ".join(word["text"] for word in result.texts))
        ```

    === "Video (CLI)"

        ```bash
        yolo solutions ocr source="path/to/video.mp4"
        ```

        The CLI saves `ocr.avi` under `runs`. Use Python to access the recognized text.

For upright pages where you only need plain text, try [reading by line](#read-upright-documents-by-line).

## OCR Results

`result.plot_im` is the annotated image. `result.texts` contains one record per nonempty read, or an empty list if
nothing was read. The [result](../reference/solutions/solutions.md#ultralytics.solutions.solutions.SolutionResults)
uses coordinates from the original image, even for rotated pages.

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

On the [benchmark photos](#benchmarks), this filter raised word precision from 76.0% to 83.7% and reduced recall
from 75.6% to 74.9% with the default recognizer on GPU.

### Try the Demo

Select the parcel to read its shipping label. The demo shows mean detection confidence for each line.

<yolo-ocr></yolo-ocr>

|                                                         Input                                                          |                                                                        OCR result: 113 words in 23 lines                                                                        |
| :--------------------------------------------------------------------------------------------------------------------: | :-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------: |
| ![Part of a blank IRS Form 8802 with printed field labels](https://cdn.ul.run/i/65193c38435f0505dbbcd7031e102195.avif) | ![The same form with a box and the recognized text drawn over each of the 113 words read by Ultralytics YOLO26 OCR](https://cdn.ul.run/i/39c244f30a97866ac3844bac656ef475.avif) |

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

| Goal                       | Pass to `solutions.OCR()`             | Trade-off                                                                                      |
| -------------------------- | ------------------------------------- | ---------------------------------------------------------------------------------------------- |
| Read finer print           | `imgsz=1920`                          | Helps only with larger source images. More pixels and words cost time.                         |
| Reduce download size       | `model="yolo26n-text.pt"`             | A 5.7 MB detector with lower word accuracy.                                                    |
| Read English faster on CPU | `recognizer="en_PP-OCRv5_mobile_rec"` | A smaller alphabet and lower accuracy on mixed-language images.                                |
| Reduce NVIDIA GPU latency  | `recognizer="tensorrt"`               | Faster recognition after [building the engine](#can-i-run-pp-ocrv6-recognition-with-tensorrt). |

[YOLO26-Text checkpoints](https://platform.ultralytics.com/ultralytics-yolo/yolo26-text) come in five sizes from
`n` to `x`. For sideways scans with many numbers, compare `model="yolo26l-text.pt", imgsz=1600` on your own
pages. To train a detector, see the [Scene Text OBB dataset](../datasets/obb/scene-text.md).

### `OCR` Arguments

| Argument      | Type                      | Default             | Description                                                                                                                                                                                       |
| ------------- | ------------------------- | ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `model`       | `str`                     | `'yolo26m-text.pt'` | Text detector. You can also [use your own detection, OBB, or segmentation model](#read-text-inside-your-own-detections) with one word or line per region.                                         |
| `imgsz`       | `int`, `tuple`, or `list` | `1600`              | Cap the long side or pass a target (height, width). Other detector names retain a default of 1280.                                                                                                |
| `recognizer`  | `str` or `Callable`       | `'paddleocr'`       | PP-OCRv6 on ONNX Runtime. You can select [TensorRT](#can-i-run-pp-ocrv6-recognition-with-tensorrt), a [language model](#supported-languages), or a [custom recognizer](#use-a-custom-recognizer). |
| `line_width`  | `int`                     | `2`                 | Width of the text outlines in pixels.                                                                                                                                                             |
| `show`        | `bool`                    | `False`             | Display the annotated image in a window. Use `result.plot_im` in a notebook or on a headless server.                                                                                              |
| `show_labels` | `bool`                    | `True`              | Draw recognized text on the image. Turn this off to keep only the outlines.                                                                                                                       |
| `show_conf`   | `bool`                    | `True`              | Append recognition confidence to each visible text label.                                                                                                                                         |
| `verbose`     | `bool`                    | `True`              | Log the input shape, detection counts, and processing time.                                                                                                                                       |

For the detector, `OCR` accepts the [solution arguments](../solutions/index.md#solutions-arguments) `conf`, `iou`,
`classes`, `device`, `imgsz`, `max_det`, and `quantize`. Built-in recognizers use the detector's NVIDIA GPU when
available and the CPU otherwise.

### Why are words missing on dense pages?

Check `len(ocr.boxes)` after reading a page. Empty reads are omitted from `result.texts`, so its length can hide a
detection limit.

- **At 1,500 boxes**, you have reached the default limit saved in YOLO26-Text checkpoints. Try
  `solutions.OCR(max_det=4096)` and compare the extra words and processing time.
- **Below the limit**, small print may be lost during resizing. Try rendering the PDF at 300 dpi and
  increasing `imgsz` to 3200. Check the box count again at this size. For very dense tables, try
  `solutions.OCR(imgsz=3200, max_det=8192)` if memory allows.

## How Scene Text OCR Works

YOLO-OCR estimates page rotation from elongated word boxes and crops each word directly from the original image
with a margin of 15% of the text height. It reads up to eight wide crops in both directions and keeps the more
confident orientation. A page with only short, nearly square words may stay unrotated.

The recognizer reads the remaining crops in batches of eight sorted by width. OCR groups words at similar heights
into lines and splits a line at gaps wider than 1.5 times the line height. For segmentation masks, it reads the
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
import cv2

from ultralytics import solutions

ocr = solutions.OCR(model="path/to/license-plate-detector.pt", classes=[0], imgsz=640)
result = ocr(cv2.imread("path/to/image.jpg"))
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

### Read Upright Documents by Line

On upright pages with horizontal text, you can reduce CPU work by reading one crop per line. This produces plain
text without orientation correction, word coordinates, or annotations. Check column order, numbers, and long lines
on representative pages before switching.

```python
import cv2
import numpy as np

from ultralytics import YOLO
from ultralytics.solutions.ocr import OCR, TextRecognizer

detector = YOLO("yolo26n-text.pt")
recognize = TextRecognizer(device="cpu")
image = cv2.imread("page.png")
imgsz = min(1280, (max(image.shape[:2]) + 31) // 32 * 32)  # Round small pages up to the nearest stride.
result = detector(image, imgsz=imgsz, max_det=4096, device="cpu", verbose=False)[0]
boxes = result.obb.xyxyxyxy.cpu().numpy()
crops = []
for line in OCR.lines(boxes):
    points = boxes[line].reshape(-1, 2)
    x1, y1 = np.maximum(0, np.floor(points.min(0)).astype(int))
    x2, y2 = np.minimum(image.shape[1::-1], np.ceil(points.max(0)).astype(int))
    if x2 > x1 and y2 > y1:
        crops.append(image[y1:y2, x1:x2])

for text, _ in recognize(crops, batch=1):
    print(text)
```

Reuse both models across pages. For a smaller CPU recognizer, replace the `recognize` assignment with the
PP-OCRv6 small model bundled in the optional `rapidocr==3.10.1` package.

```python
from importlib.metadata import distribution

weights = distribution("rapidocr").locate_file("rapidocr/models/PP-OCRv6_rec_small.onnx")
recognize = TextRecognizer(str(weights), device="cpu")
```

## Use a Custom Recognizer

Pass your function as `solutions.OCR(recognizer=my_reader)`. It receives one nonempty BGR NumPy crop per call and
must return a single `(text, confidence)` pair. Return `""` for unreadable text and a numeric score for confidence.
OCR compares scores from both orientations, so a constant score prevents it from choosing the better read.

## Benchmarks

On 300 [HierText](https://github.com/google-research-datasets/hiertext) validation photos, the default in
Ultralytics 8.4.246 read more words correctly and reduced JPEG-to-result time. YOLO26x-Text at 1600 scored
slightly higher and took longer. For faster processing on an NVIDIA GPU, keep the default detector and try TensorRT.

=== "File to Result"

    Mean milliseconds per image, including JPEG decoding, detection, recognition, reading order, and annotation.
    Lower is faster. Word F1 is for ONNX Runtime on GPU. Each row uses PP-OCRv6 medium.

    | Detector                       | `imgsz`  | Word F1 (%) | CPU      | GPU      | GPU with TensorRT |
    | ------------------------------ | -------- | ----------- | -------- | -------- | ----------------- |
    | YOLO26x-Text (8.4.245 default) | 1280     | 72.26       | 1901     | 124.6    | 67.6              |
    | YOLO26n-Text                   | 1280     | 73.04       | 1021     | 85.0     | 46.7              |
    | YOLO26s-Text                   | 1600     | 74.29       | 1016     | 82.2     | 44.3              |
    | **YOLO26m-Text (default)**     | **1600** | **75.80**   | **1209** | **86.6** | **48.1**          |
    | YOLO26l-Text                   | 1600     | 75.58       | 1283     | 89.5     | 50.4              |
    | YOLO26x-Text                   | 1280     | 75.28       | 1478     | 99.1     | 55.6              |
    | YOLO26x-Text                   | 1600     | 75.93       | 1702     | 100.6    | 56.5              |

=== "Detector Size"

    Word F1 (%) with the TensorRT recognizer. Higher is better. The photos were at most 1600 pixels on the long side,
    so a higher cap would process the same pixels.

    | Detector     | `imgsz=640` | `imgsz=960` | `imgsz=1280` | `imgsz=1600` |
    | ------------ | ----------- | ----------- | ------------ | ------------ |
    | YOLO26n-Text | 69.37       | 72.26       | **73.03**    | 72.46        |
    | YOLO26s-Text | 71.43       | 72.68       | 73.32        | **74.23**    |
    | YOLO26m-Text | 73.17       | 73.85       | 75.09        | **75.80**    |
    | YOLO26l-Text | 73.41       | 74.38       | 75.01        | **75.56**    |
    | YOLO26x-Text | 74.05       | 74.54       | 75.26        | **75.95**    |

=== "Recognizer"

    YOLO26m-Text at `imgsz=1600`. The English and Latin models reduce latency but cover fewer characters.

    | `recognizer`                | GPU word F1 (%) | CPU (ms) | GPU (ms) |
    | --------------------------- | --------------- | -------- | -------- |
    | `paddleocr`                 | 75.80           | 1209     | 86.6     |
    | `tensorrt`                  | 75.80           | —        | 48.1     |
    | `en_PP-OCRv5_mobile_rec`    | 72.51           | 780      | 67.9     |
    | `latin_PP-OCRv5_mobile_rec` | 72.70           | 760      | 69.9     |

- **Accuracy** uses 29,039 legible words on 300 photos sampled evenly by image ID. We lowercase each word,
  keep letters and digits, drop words shorter than two characters, and count matches per image including repeats.
  This score ignores position and reading order.
- **Timing** averages the median of three warm passes per file. We used one NVIDIA RTX PRO 6000 Blackwell Server
  Edition with ONNX Runtime 1.32 or TensorRT 11.5. CPU timings use eight AMD EPYC 9655 cores per worker on every
  sixth photo (50 images). Model loading and engine building are excluded. Pages with more words take longer.

## Dependencies and Licenses

| Component       | Required                                              | Role                                                         | License                                                       |
| --------------- | ----------------------------------------------------- | ------------------------------------------------------------ | ------------------------------------------------------------- |
| Ultralytics     | Yes                                                   | YOLO detection, crop geometry, and result orchestration      | AGPL-3.0 or [Enterprise](https://www.ultralytics.com/license) |
| ONNX Runtime    | For all but callables and `"tensorrt"` on NVIDIA GPUs | Recognition runtime, 1.26+ on Python 3.11+                   | MIT                                                           |
| PP-OCRv6 medium | For `"paddleocr"` and `"tensorrt"`                    | Recognition weights from the Ultralytics assets release      | Apache-2.0                                                    |
| PP-OCRv5 mobile | For a PP-OCRv5 language model name                    | Language recognition weights from the Ultralytics assets     | Apache-2.0                                                    |
| TensorRT        | Only for `recognizer="tensorrt"`                      | FP16 PP-OCRv6 engine on NVIDIA GPUs, instead of ONNX Runtime | NVIDIA proprietary                                            |
| Custom callable | No                                                    | User-owned recognition integration                           | Defined by the backend                                        |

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
