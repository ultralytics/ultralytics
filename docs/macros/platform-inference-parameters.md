| Parameter    | Type   | Default | Range      | Description                                                                                                        |
| ------------ | ------ | ------- | ---------- | ------------------------------------------------------------------------------------------------------------------ |
| `file`       | file   | -       | -          | Image or video file (required unless `source` set)                                                                 |
| `conf`       | float  | 0.25    | 0.01 – 1.0 | Minimum confidence threshold                                                                                       |
| `iou`        | float  | 0.5     | 0.0 – 0.95 | NMS IoU threshold                                                                                                  |
| `imgsz`      | int    | -       | 32 – 1280  | Input image size in pixels; defaults to the model's training size (640 if unavailable)                             |
| `normalize`  | bool   | false   | -          | Return bounding box coordinates as 0 – 1                                                                           |
| `decimals`   | int    | 5       | 0 – 10     | Decimal precision for coordinate values                                                                            |
| `vid_stride` | int    | 1       | ≥ 1        | Predict every Nth video frame; images ignore it                                                                    |
| `bits`       | int    | 8       | 8, 12, 16  | Depth map quantization, depth models only                                                                          |
| `source`     | string | -       | -          | Image URL or base64 image, plain or as a `data:` URL (alternative to `file`); counts toward the request size limit |
