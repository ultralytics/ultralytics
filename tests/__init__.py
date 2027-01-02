# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from pathlib import Path

from ultralytics.cfg import TASK2DATA, TASK2MODEL, TASKS
from ultralytics.utils import ASSETS, ASSETS_URL, DATASETS_DIR, WEIGHTS_DIR, checks
from ultralytics.utils.downloads import safe_download

# Shared test constants for model, config, data source, and environment info
MODEL = WEIGHTS_DIR / "path with spaces" / "yolo26n.pt"  # path with spaces to test path handling
CFG = "yolo26n.yaml"
SOURCE = ASSETS / "bus.jpg"
SOURCES_LIST = [ASSETS / "bus.jpg", ASSETS, ASSETS / "*", ASSETS / "**/*.jpg"]  # file, dir, and glob patterns
CUDA_IS_AVAILABLE = checks.cuda_is_available()
CUDA_DEVICE_COUNT = checks.cuda_device_count()
# Tasks whose predictor requires a PAIRED source and so cannot take the mono images in ASSETS.
# `s3d` raises "requires both left and right images" on a single .jpg, by design — it needs a
# (left, right) tuple plus calibration. These tasks are excluded from the shared mono-source
# predict/track/export/results tests below and keep their own end-to-end coverage in
# tests/test_s3d.py (train, val, predict, ONNX and TensorRT export). Dataset-driven tests are
# unaffected: they read a stereo dataset YAML, not ASSETS.
PAIRED_SOURCE_TASKS = {"s3d"}

TASK_MODEL_DATA = [
    (task, WEIGHTS_DIR / TASK2MODEL[task], TASK2DATA[task]) for task in TASKS
]  # (task, model, data) tuples — train/val are dataset-driven, so paired-source tasks belong here
MODELS = [
    *(m for task, m in TASK2MODEL.items() if task not in PAIRED_SOURCE_TASKS),
    "yolo11n-grayscale.pt",
]  # task models plus grayscale variant; consumed only by mono-source tests
SOLUTION_ASSETS = {
    "boats": "boats.jpg",
    "demo_video": "solutions_ci_demo.mp4",
    "crop_video": "decelera_landscape_min.mov",
    "pose_video": "solution_ci_pose_demo.mp4",
    "parking_video": "solution_ci_parking_demo.mp4",
    "vertical_video": "solution_vertical_demo.mp4",
    "track_video": "decelera_portrait_min.mov",
    "parking_areas": "solution_ci_parking_areas.json",
    "parking_model": "solutions_ci_parking_model.pt",
    "similarity_images": "4-imgs-similaritysearch.zip",
}


def solution_asset(name: str) -> Path:
    """Return the cached path for a solution test asset, downloading it if missing."""
    cache_dir = WEIGHTS_DIR / "solution_assets"
    path = cache_dir / SOLUTION_ASSETS[name]
    if not path.exists():
        safe_download(url=f"{ASSETS_URL}/{path.name}", dir=cache_dir, unzip=False)
    return path


def coco_eval_image() -> Path:
    """Cache official detection and pose annotations and a val2017 image containing a person crowd."""
    for name in "instances", "person_keypoints":
        safe_download(f"{ASSETS_URL}/{name}_val2017.json", dir=DATASETS_DIR / "annotations")
    return safe_download(
        "https://s3.amazonaws.com/images.cocodataset.org/val2017/000000007511.jpg", dir=DATASETS_DIR / "coco-eval"
    )


__all__ = (
    "CFG",
    "CUDA_DEVICE_COUNT",
    "CUDA_IS_AVAILABLE",
    "MODEL",
    "MODELS",
    "SOLUTION_ASSETS",
    "SOURCE",
    "SOURCES_LIST",
    "TASK_MODEL_DATA",
    "coco_eval_image",
    "solution_asset",
)
