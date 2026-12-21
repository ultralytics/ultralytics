# High Resolution Tiling with Ultralytics YOLO

<img alt="Python" src="https://img.shields.io/badge/Python-3.8+-3776AB.svg?logo=python&logoColor=white"> <a href="https://docs.ultralytics.com" target="_blank"><img alt="Ultralytics Docs" src="https://img.shields.io/badge/Ultralytics-Docs-042AFF.svg?logo=ultralytics&logoColor=white"></a>

[![Tile high-resolution images in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ultralytics/notebooks/blob/main/notebooks/how-to-use-ultralytics-yolo-high-resolution-tiling.ipynb)

Use `tile=True` to process a large image in overlapping windows before resizing each window to the model input. This can preserve detail in small objects. Ultralytics merges predictions into one [Results](https://docs.ultralytics.com/reference/engine/results) object per source image.

|                                                         Whole image, `imgsz=640`: 35 detections                                                          |                                                                                `tile=640`: 161 detections                                                                                |
| :------------------------------------------------------------------------------------------------------------------------------------------------------: | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------: |
| ![YOLO26s whole-image prediction on a drone view of a city intersection, with 35 detections](https://cdn.ul.run/i/197756a7765c387e6b3ecef2da707ef2.avif) | ![YOLO26s tiled prediction on the same intersection, with 161 detections, including distant pedestrians, cyclists, and cars](https://cdn.ul.run/i/c9e7956b41324d0d2d3f6949d80e5d0e.avif) |

YOLO26s on a 1920 × 1080 [VisDrone](https://docs.ultralytics.com/datasets/detect/visdrone) frame at the default confidence threshold. With `tile=640`, the model runs eight overlapping 640-pixel windows at native resolution instead of one pass over the frame shrunk to 640 pixels.

## Usage

```bash
pip install -U ultralytics

# Run tiled video inference and save the annotated video.
yolo predict model=yolo26n.pt source=video.mp4 tile=640 save=True

# Choose tile size independently of model input size.
yolo predict model=yolo26n.pt source=large-image.tif tile=1024 imgsz=640 batch=8
```

For Python, stream video results to keep memory bounded:

```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
for result in model.predict("video.mp4", tile=640, stream=True, save=True):
    print(result.boxes)
```

## Choose a Tile Size

- `tile=True` uses `imgsz` as the window size. Set `tile=1024` or `tile=[768, 1280]` to choose a square or rectangular window in source pixels.
- `tile_overlap` defaults to 0.2. The last row and column align with the image boundary and may overlap more.
- `batch` controls how many tiles run together during prediction. Larger batches can improve throughput at the cost of more memory.

Compare tiling with a larger `imgsz` on your own data. See the [High Resolution Tiling guide](https://docs.ultralytics.com/guides/high-resolution-tiling) for training, validation, prediction, tracking, and [benchmarks](https://docs.ultralytics.com/guides/high-resolution-tiling#benchmarks).

## 🤝 Contributing

Contributions are welcome! If you find an issue or have a suggestion, please open an issue or pull request on the main [Ultralytics repository](https://github.com/ultralytics/ultralytics).
