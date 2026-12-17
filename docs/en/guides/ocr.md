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
YOLO26x-Text (126 MB) and PP-OCRv6 (77 MB) and installs ONNX Runtime 1.26+ if needed.
On Python 3.8 to 3.10, pass a [custom recognizer](#use-a-custom-recognizer).

!!! example "Read an image or annotate a video"

    === "Python"

        ```python
        import cv2

        from ultralytics import solutions

        ocr = solutions.OCR()
        im0 = cv2.imread("path/to/image.jpg")
        assert im0 is not None, "Error reading image file"
        result = ocr(im0)
        cv2.imwrite("ocr.jpg", result.plot_im)

        for text in result.texts:
            print(text["line"], text["text"], text["confidence"])
        ```

    === "CLI"

        ```bash
        yolo solutions ocr source="path/to/video.mp4"
        ```

        The CLI saves `ocr.avi` under `runs`. Use Python to access the recognized text.

For PDFs, [render each page as an image](https://www.ultralytics.com/blog/yolo-ocr-python#read-a-pdf) and reuse the
same `ocr` instance. For upright pages where you only need plain text, try [reading by line](#read-upright-documents-by-line).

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

On the [benchmark photos](#benchmarks), this filter raised word precision from 77.6% to 86.8% and reduced recall
from 77.3% to 76.2%.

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

Start with YOLO26x-Text at `imgsz=1280` and PP-OCRv6 for word locations and rotated text. Change one setting at a time
and measure the full `ocr(im0)` call on your images. These [benchmarks](#benchmarks) used HierText photos.

| Goal                       | Setting                               | Measured trade-off                                                                      |
| -------------------------- | ------------------------------------- | --------------------------------------------------------------------------------------- |
| Read small print           | `imgsz=1920`                          | Word F1 rose from 77.4 to 78.0. Larger images can take longer and produce more crops.   |
| Reduce download size       | `model="yolo26n-text.pt"`             | The detector shrank from 126 to 5.7 MB. Word F1 fell to 73.6.                           |
| Read English faster on CPU | `recognizer="en_PP-OCRv5_mobile_rec"` | Latency fell from 1540 to 835 ms per image. Word F1 on the GPU evaluation fell to 73.1. |
| Reduce NVIDIA GPU latency  | `recognizer="tensorrt"`               | Latency fell from 106.3 to 57.7 ms per image. Word F1 changed by less than 0.02 points. |

[YOLO26-Text checkpoints](https://platform.ultralytics.com/ultralytics-yolo/yolo26-text) come in five sizes from
`n` to `x`. For small print, try `solutions.OCR(model="yolo26m-text.pt", imgsz=1920)`. It reached 77.5 word F1
on the same photos. To train a detector, see the [Scene Text OBB dataset](../datasets/obb/scene-text.md).

### `OCR` Arguments

| Argument      | Type                      | Default             | Description                                                                                                                                                                                       |
| ------------- | ------------------------- | ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `model`       | `str`                     | `'yolo26x-text.pt'` | Text detector. You can also [use your own detection, OBB, or segmentation model](#read-text-inside-your-own-detections) with one word or line per region.                                         |
| `imgsz`       | `int`, `tuple`, or `list` | `1280`              | Cap the long side, rounded up to a multiple of 32, or pass a target (height, width).                                                                                                              |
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
  increasing `imgsz` to 3200. Raising `max_det` alone cannot recover words the detector missed.

## How Scene Text OCR Works

YOLO-OCR estimates page rotation from elongated word boxes. It reads up to eight wide crops in both directions
and uses the more confident orientation for the page. A page with only short, nearly square words may stay unrotated.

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

We tested YOLO-OCR on 300 photos sampled evenly from the [HierText](https://github.com/google-research-datasets/hiertext)
validation split. Long sides ranged from 480 to 1600 pixels. The default pipeline returned 107 words per photo
on average.

- **Word F1 (%)** uses 29,543 legible ground-truth words and Ultralytics 8.4.234. We lowercase text, keep letters
  and digits, discard words shorter than two characters, and match words within each image regardless of position.
- **Latency (ms)** measures the full `ocr(im0)` call including annotation, starting with a decoded image.
  GPU tests used Ultralytics 8.4.216 on one NVIDIA RTX PRO 6000 Blackwell Server Edition with ONNX Runtime 1.32
  and TensorRT 11.5. The CPU tab covers 50 of the same photos.

=== "Accuracy by Image Size"

    Word F1 with `recognizer="paddleocr"`, higher is better. The best value for each model is in bold. Photos smaller
    than `imgsz` run at their own size rounded up to a multiple of 32, so `imgsz=1920` ran these photos at up to 1600
    pixels.

    | Model        | `imgsz=640` | `imgsz=960` | `imgsz=1280` | `imgsz=1920` |
    | ------------ | ----------- | ----------- | ------------ | ------------ |
    | YOLO26n-Text | 66.5        | 71.7        | 73.6         | **74.2**     |
    | YOLO26s-Text | 69.6        | 73.3        | 75.2         | **76.6**     |
    | YOLO26m-Text | 71.6        | 74.7        | 76.5         | **77.5**     |
    | YOLO26l-Text | 71.9        | 74.8        | 76.6         | **77.6**     |
    | YOLO26x-Text | 72.7        | 75.1        | 77.4         | **78.0**     |

=== "Accuracy by recognizer"

    Word F1 at `imgsz=1280`, higher is better. The best value for each model is in bold.

    | Model        | `paddleocr` | `tensorrt` | `en_PP-OCRv5_mobile_rec` | `latin_PP-OCRv5_mobile_rec` |
    | ------------ | ----------- | ---------- | ------------------------ | --------------------------- |
    | YOLO26n-Text | **73.6**    | **73.6**   | 69.8                     | 70.0                        |
    | YOLO26s-Text | **75.2**    | **75.2**   | 71.5                     | 71.6                        |
    | YOLO26m-Text | **76.5**    | **76.5**   | 72.9                     | 72.5                        |
    | YOLO26l-Text | **76.6**    | **76.6**   | 72.6                     | 72.2                        |
    | YOLO26x-Text | 77.4        | **77.5**   | 73.1                     | 73.0                        |

=== "Latency by recognizer"

    Milliseconds per image at `imgsz=1280`, lower is better. We averaged the median of three passes per photo
    over all 300 photos. The detector column is the YOLO26-Text prediction step alone, with `recognizer="paddleocr"`.

    | Model        | Detector only | `paddleocr` | `tensorrt` | `en_PP-OCRv5_mobile_rec` | `latin_PP-OCRv5_mobile_rec` |
    | ------------ | ------------- | ----------- | ---------- | ------------------------ | --------------------------- |
    | YOLO26n-Text | 6.9           | 93.6        | 47.7       | 72.1                     | 73.3                        |
    | YOLO26s-Text | 7.1           | 95.8        | 47.8       | 73.4                     | 74.9                        |
    | YOLO26m-Text | 8.8           | 95.9        | 49.5       | 74.3                     | 76.5                        |
    | YOLO26l-Text | 10.6          | 99.6        | 52.4       | 77.6                     | 79.2                        |
    | YOLO26x-Text | 16.4          | 106.3       | 57.7       | 84.0                     | 85.3                        |

=== "Latency by word count"

    Milliseconds per image at `imgsz=1280` with `recognizer="paddleocr"`, lower is better. Photos are grouped by the
    number of words YOLO26x-Text returned. The three groups contain 81, 152, and 67 photos respectively.

    | Model        | 50 or fewer words | 51 to 150 words | more than 150 words |
    | ------------ | ----------------- | --------------- | ------------------- |
    | YOLO26n-Text | 53.7              | 86.3            | 158.4               |
    | YOLO26s-Text | 53.9              | 88.6            | 162.6               |
    | YOLO26m-Text | 54.6              | 88.7            | 162.2               |
    | YOLO26l-Text | 58.7              | 92.5            | 164.9               |
    | YOLO26x-Text | 64.7              | 99.7            | 171.6               |

=== "CPU latency"

    Milliseconds per image at `imgsz=1280` on every sixth photo (50 photos averaging 104 words each). We ran one pass
    on an AMD EPYC 9655 with 8 CPU threads. GPU times cover the same photos. Lower is better.

    | Model        | CPU, `paddleocr` | CPU, `en_PP-OCRv5_mobile_rec` | GPU, `paddleocr` | GPU, `tensorrt` |
    | ------------ | ---------------- | ----------------------------- | ---------------- | --------------- |
    | YOLO26n-Text | 1048             | 437                           | 89.3             | 44.9            |
    | YOLO26s-Text | 1092             | -                             | 89.6             | 45.2            |
    | YOLO26m-Text | 1244             | -                             | 90.4             | 48.2            |
    | YOLO26l-Text | 1302             | -                             | 93.7             | 49.9            |
    | YOLO26x-Text | 1540             | 835                           | 103.4            | 57.2            |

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
The first run builds an FP16 engine in about 30 seconds and caches it beside the ONNX model by TensorRT version
and GPU architecture. You can also pass a compatible `.engine` path to `TextRecognizer`. On other devices,
`recognizer="tensorrt"` falls back to ONNX Runtime.

Similar F1 scores can hide individual differences. With YOLO26x-Text, TensorRT read 330 of 32,045 words differently
from ONNX Runtime. Two separately built engines differed on 168 of 32,046 words.

### Does OCR track text across video frames?

OCR processes frames independently, without track IDs or cached recognition.

### Can I export the complete OCR pipeline?

[Export mode](../modes/export.md) exports the detector. Deploy the recognizer separately and keep the code that
crops and orders the text. For formats that embed a detection limit, set `max_det` at export time.

### Can I use YOLO26 OCR in a commercial product?

The Ultralytics part of the OCR pipeline, including the YOLO26-Text detector, is available under AGPL-3.0 and the Ultralytics Enterprise License. If you use it in a product you keep closed-source, you need an Ultralytics Enterprise License. This applies unless you hold rights to use Ultralytics YOLO under a separate agreement with Ultralytics or one of its authorized licensees. The AGPL-3.0 route means open-sourcing your entire project under AGPL-3.0. The recognition weights and runtimes have their own licenses, listed in the [dependencies and licenses table](#dependencies-and-licenses). The [license checker for OCR products](https://www.ultralytics.com/license#license-qualification-survey) recommends a license for your use case in a few questions.
