# Object Counting in Regions with Ultralytics YOLO26

<img alt="Python" src="https://img.shields.io/badge/Python-3.8+-3776AB.svg?logo=python&logoColor=white"> <a href="https://docs.ultralytics.com" target="_blank"><img alt="Ultralytics Docs" src="https://img.shields.io/badge/Ultralytics-Docs-042AFF.svg?logo=ultralytics&logoColor=white"></a> <img alt="OpenCV" src="https://img.shields.io/badge/OpenCV-5C3EE8.svg?logo=opencv&logoColor=white">

Region counting measures how many tracked objects are inside each polygon on the current frame. An object counts when the center of its bounding box falls inside the region. For cumulative boundary crossings, use [Object Counter](https://docs.ultralytics.com/guides/object-counting).

## Real-World Applications

|                                                                     Retail                                                                     |                                                          Market Streets                                                           |
| :--------------------------------------------------------------------------------------------------------------------------------------------: | :-------------------------------------------------------------------------------------------------------------------------------: |
| ![Ultralytics YOLO counting people inside drawn polygon regions in a retail store](https://cdn.ul.run/i/fe73398cea2c66ea7d666593160baef5.avif) | ![Ultralytics YOLO region counts overlaid on a crowded market street](https://cdn.ul.run/i/fb862e384539b1046f843a2d5691ad80.avif) |
|                                                  Ultralytics YOLO People Counting in Regions                                                   |                                            Ultralytics YOLO Crowd Counting in Regions                                             |

## Ultralytics Solutions

Use the maintained [RegionCounter solution](https://docs.ultralytics.com/guides/region-counting) to count objects in a video. [Watch the traffic lane tutorial](https://www.youtube.com/watch?v=nAlJHAFtojQ).

```bash
pip install -U ultralytics
yolo solutions region source="path/to/video.mp4" region="[(20, 400), (1080, 400), (1080, 360), (20, 360)]"
```

In Python, pass a dictionary of named polygons to [`solutions.RegionCounter`](https://docs.ultralytics.com/reference/solutions/region_counter). Each call returns the counts in `results.region_counts` and the annotated frame in `results.plot_im`.

> [!NOTE]
> The standalone [`main.py`](main.py) example below lets you drag regions with the mouse. It is no longer actively maintained.

## Interactive Example

- [Step 1: Install the Required Libraries](#-step-1-install-the-required-libraries)
- [Step 2: Run Region Counting with Ultralytics YOLO26](#-step-2-run-region-counting-with-ultralytics-yolo26)
- [Usage Options](#-usage-options)
- [Frequently Asked Questions (FAQ)](#-frequently-asked-questions-faq)
- [Contributing](#-contributing)

## ⚙️ Step 1: Install the Required Libraries

First, clone the Ultralytics repository and navigate to the example directory. Ensure you have Python installed along with necessary dependencies like [PyTorch](https://pytorch.org/) and [OpenCV](https://opencv.org/).

```bash
# Clone the ultralytics repository
git clone https://github.com/ultralytics/ultralytics

# Navigate to the example directory
cd ultralytics/examples/python/Region-Counter

# Install required packages (if not already installed)
pip install ultralytics shapely
```

## ▶️ Step 2: Run Region Counting with Ultralytics YOLO26

Execute the script using the following commands. You can customize the source, model, device, and other parameters.

### Note

Once the video starts playing, you can dynamically reposition the counting regions within the video frame by clicking and dragging them with your left mouse button (requires `--view-img`). Press `q` to quit.

```bash
# Run inference on a video source, saving results and viewing output
python main.py --source "path/to/video.mp4" --save-img --view-img

# Run inference using the CPU
python main.py --source "path/to/video.mp4" --save-img --view-img --device cpu

# Use a specific Ultralytics YOLO26 model file
python main.py --source "path/to/video.mp4" --save-img --weights "path/to/yolo26n.pt"

# Detect only specific classes (e.g., class 0 and class 2)
python main.py --source "path/to/video.mp4" --classes 0 2 --weights "path/to/yolo26m.pt"

# Run inference without saving the output video/images
python main.py --source "path/to/video.mp4" --view-img
```

Learn more about inference arguments in the Ultralytics [Predict Mode documentation](https://docs.ultralytics.com/modes/predict).

## 🛠️ Usage Options

The script accepts several command-line arguments for customization:

- `--source`: Path to the input video file (required).
- `--device`: Computation device; `0` runs on the first CUDA GPU, anything else (including the default) runs on the CPU.
- `--save-img`: Boolean flag to save the annotated video to `ultralytics_rc_output/exp*/<source name>.avi`.
- `--exist-ok`: Boolean flag to reuse the existing `ultralytics_rc_output/exp` directory instead of incrementing it.
- `--view-img`: Boolean flag to display the output video stream in real-time.
- `--weights`: Path to the [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26) model file (`.pt`) (default: `yolo26n.pt`).
- `--classes`: Filter detections by specific class IDs (e.g., `--classes 0 2 3` to detect classes 0, 2, and 3).
- `--line-thickness`: Thickness of the [bounding box](https://www.ultralytics.com/glossary/bounding-box) lines (default: `2`).
- `--region-thickness`: Thickness of the lines defining the counting regions (default: `4`).
- `--track-thickness`: Thickness of the object tracking lines (default: `2`).

Explore different models and training options in the [Ultralytics documentation](https://docs.ultralytics.com).

## ❓ Frequently Asked Questions (FAQ)

### Does the Region Counter Support Custom Region Shapes?

Yes, the Region Counter allows defining regions using polygons (including rectangles). You can customize region properties like coordinates, names, and colors directly in the script. The `shapely` library is used for polygon definitions. See the [Shapely User Manual](https://shapely.readthedocs.io/en/stable/manual.html#polygons) for more details on polygon creation.

```python
from shapely.geometry import Polygon

# Example definition of counting regions
counting_regions = [
    {
        "name": "Region 1 (Pentagon)",
        "polygon": Polygon([(50, 80), (250, 20), (450, 80), (400, 350), (100, 350)]),  # 5-point polygon
        "counts": 0,
        "dragging": False,
        "region_color": (255, 42, 4),  # BGR color for region
        "text_color": (255, 255, 255),  # BGR color for text
    },
    {
        "name": "Region 2 (Rectangle)",
        "polygon": Polygon([(200, 250), (440, 250), (440, 550), (200, 550)]),  # 4-point polygon (rectangle)
        "counts": 0,
        "dragging": False,
        "region_color": (37, 255, 225),  # BGR color for region
        "text_color": (0, 0, 0),  # BGR color for text
    },
]
```

### How Can I Troubleshoot Issues?

For debugging, you can enable more verbose output. While this specific script doesn't have a dedicated `--debug` flag, you can add print statements within the code to inspect variables or use standard Python debugging tools. Ensure your video path and model weights path are correct. For common issues, refer to the [Ultralytics FAQ](https://docs.ultralytics.com/help/FAQ).

### Can I Use Other YOLO Versions or Custom Models?

Yes, you can use different Ultralytics YOLO model versions (like YOLOv8, YOLO11, or YOLO26) or your own custom-trained models by specifying the path to the `.pt` file using the `--weights` argument. Ensure the model is compatible with the Ultralytics framework. Find more about training custom models in the [Model Training guide](https://docs.ultralytics.com/modes/train).

## 🤝 Contributing

Contributions are welcome! If you find an issue or have a suggestion, please open an issue or pull request on the main [Ultralytics repository](https://github.com/ultralytics/ultralytics).
