{% macro param_table(params=None) -%}
| Argument | Type | Default | Description |
| -------- | ---- | ------- | ----------- |
{% set default_params = {
    "model": ["str", "None", "Model checkpoint. The base solution uses `yolo26n.pt`. Specialized solutions select task-specific weights, such as `yolo26n-pose.pt` for `AIGym`."],
    "region": ["list` or `dict", "None", "Pixel coordinates as `(x, y)` points. Use two points for a counting line or at least three for a polygon. `RegionCounter` also accepts a dictionary of names and polygons. Solutions that require a region use a default when omitted."],
    "show_in": ["bool", "True", "Display the count of objects entering the region."],
    "show_out": ["bool", "True", "Display the count of objects leaving the region."],
    "analytics_type": ["str", "'line'", "Chart type for `Analytics`. Choose `'line'`, `'bar'`, `'area'`, or `'pie'`."],
    "colormap": ["int", "cv2.COLORMAP_DEEPGREEN", "OpenCV color map for the heatmap, for example `cv2.COLORMAP_PARULA`."],
    "line_width": ["int", "2", "Line thickness in pixels for boxes, keypoints, and counts."],
    "verbose": ["bool", "True", "Log input dimensions, object counts, and processing time per frame. The underlying tracking call stays silent."],
    "json_file": ["str", "None", "Path to the JSON file containing the parking space polygons."],
    "up_angle": ["float", "145.0", "Joint angle in degrees above which `AIGym` sets the up stage."],
    "kpts": ["list[int]", "[6, 8, 10]", "Three pose keypoint indices. The middle point is the vertex of the angle. With COCO pose weights, `[6, 8, 10]` measures the right elbow using shoulder, elbow, and wrist."],
    "down_angle": ["float", "90.0", "Joint angle in degrees below which `AIGym` sets the down stage. A transition from up to down counts one repetition."],
    "blur_ratio": ["float", "0.5", "Blur kernel size as a fraction of 100 pixels. For example, `0.5` uses a 50 × 50 kernel. Values below `0.1` revert to `0.5`."],
    "crop_dir": ["str", "'cropped-detections'", "Directory for cropped objects."],
    "records": ["int", "5", "Minimum detections in one frame to trigger the first email alert when an email server is configured."],
    "vision_point": ["tuple[int, int]", "(20, 20)", "Pixel coordinates `(x, y)` of the point from which `VisionEye` draws lines to objects."],
    "source": ["str", "None", "Input path or stream URL for the Solutions CLI. In Python, pass frames directly to the solution."],
    "figsize": ["tuple[float, float]", "(12.8, 7.2)", "Chart width and height in inches. The default renders a 1280 × 720 frame at 100 DPI."],
    "fps": ["float", "30.0", "Frames processed per second. Match the video rate and account for any skipped frames when estimating speed."],
    "max_hist": ["int", "5", "Number of tracked positions needed to compute speed. The estimate is then fixed for that track ID."],
    "meter_per_pixel": ["float", "0.05", "Meters represented by one pixel. Calibrate this value against a known distance in the scene."],
    "max_speed": ["int", "120", "Upper limit in km/h applied to each speed estimate."],
    "data": ["str", "'images'", "Directory of images to index for similarity search."],
    "imgsz": ["int`, `tuple`, or `list", "640", "Target image size in pixels for inference. An integer sets a square and `(height, width)` sets a rectangle."],
    "recognizer": ["str` or `Callable", "'paddleocr'", "Text recognition backend. Use `'paddleocr'` for PP-OCRv6 on ONNX Runtime, `'openvino'` for PP-OCRv6 on CPU with OpenVINO, `'tensorrt'` for an FP16 TensorRT engine on NVIDIA GPUs, a PaddleOCR model name such as `'korean_PP-OCRv5_mobile_rec'`, or a callable taking a BGR crop and returning `(text, confidence)`."],
} %}
{% for param in params or default_params %}
{% if param in default_params %}
| `{{ param }}` | `{{ default_params[param][0] }}` | `{{ default_params[param][1] }}` | {{ default_params[param][2] }} |
{% endif %}
{% endfor %}
{%- endmacro -%}
