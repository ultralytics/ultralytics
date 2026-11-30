# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from ultralytics.utils import LOGGER, YAML
from ultralytics.utils.checks import check_requirements, parse_requirements


def onnx2deepx(
    onnx_file: str | Path,
    imgsz: tuple[int, int],
    dataset,
    channels: int = 3,
    metadata: dict | None = None,
    optimize: bool = False,
    prefix: str = "",
) -> str:
    """Convert an ONNX model to DEEPX format using the DEEPX DX-Compiler.

    Args:
        onnx_file (str | Path): Input ONNX model path.
        imgsz (tuple[int, int]): Export image size as ``(height, width)``.
        channels (int): Input channel count, matching the traced ONNX graph.
        dataset (DataLoader): Calibration dataloader used to build the DEEPX config.
        metadata (dict | None, optional): Optional metadata to save as YAML. Defaults to None.
        optimize (bool, optional): If True, enables higher compiler optimization which reduces inference latency and
            increases compilation time. Defaults to False.
        prefix (str, optional): Logging prefix. Defaults to "".

    Returns:
        (str): Path to the exported DEEPX model directory.
    """
    # dx_com requires GUI opencv-python, which would replace headless OpenCV, so install its other requirements only
    check_requirements("dx_com>=2.5.0", cmds="--no-deps")
    check_requirements(
        [
            f"{r.name}{r.specifier.partition(';')[0].strip()}"
            for r in parse_requirements(package="dx_com")
            if r.name != "opencv-python"
        ]
    )
    import dx_com

    LOGGER.info(f"\n{prefix} starting export with DEEPX...")

    onnx_file = Path(onnx_file)
    export_path = onnx_file.parent / f"{onnx_file.stem}_deepx_model"
    export_path.mkdir(exist_ok=True)
    config_path = export_path / "config.json"
    # ClassificationDataset stores its image directory as 'root' rather than 'img_path'
    img_path = getattr(dataset.dataset, "img_path", None) or dataset.dataset.root

    config = {
        "inputs": {"images": [1, channels, imgsz[0], imgsz[1]]},
        "calibration_num": 100,  # number of steps used during calibration
        "calibration_method": "ema",  # calibration method used during quantization
        "default_loader": {
            "dataset_path": str(img_path),  # JSON needs str
            "file_extensions": [val for x in ["jpeg", "jpg", "png"] for val in (x.lower(), x.upper())],
            "preprocessings": [
                {"resize": {"mode": "pad", "size": imgsz[0], "pad_location": "edge", "pad_value": [114, 114, 114]}},
                {"div": {"x": 255.0}},
                {"convertColor": {"form": "BGR2GRAY" if channels == 1 else "BGR2RGB"}},
                {"transpose": {"axis": [2, 0, 1]}},
                {"expandDim": {"axis": 0}},
            ],
        },
    }

    with tempfile.TemporaryDirectory() as tmp:
        if isinstance(img_path, list) or not Path(img_path).is_dir():
            # DX-COM reads one image directory, so link the images of a text file or list split into a temporary one
            for i, x in enumerate(dataset.dataset.im_files):
                (Path(tmp) / f"{i:06d}{Path(x).suffix.lower()}").symlink_to(Path(x).resolve())
            config["default_loader"]["dataset_path"] = tmp
        config_path.write_text(json.dumps(config))
        dx_com.compile(
            model=str(onnx_file), output_dir=str(export_path), config=str(config_path), opt_level=int(optimize)
        )

    if metadata is not None:
        YAML.save(export_path / "metadata.yaml", metadata)

    return str(export_path)
