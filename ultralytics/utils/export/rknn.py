# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from ultralytics.utils import IS_JUPYTER, LOGGER, RKNN_INT8_CHIPS, YAML


def _check_rknn_return(ret, name: str):
    """Raise a RuntimeError if an RKNN API call failed."""
    if ret not in {0, None}:
        raise RuntimeError(f"RKNN {name} failed with return code {ret}.")


def check_rknn_requirements():
    """Install the RKNN Toolkit requirements, before an ONNX export imports onnx and protobuf."""
    from ultralytics.utils.checks import ONNXRUNTIME_BUILDS, check_requirements

    # setuptools<82 retains pkg_resources, which rknn-toolkit2 depends on and setuptools 82 removed
    # <2.5: 2.5.0 fails YOLO11 and YOLO26 builds https://github.com/airockchip/rknn-toolkit2/issues/581
    # --no-deps: rknn-toolkit2 requires torch<=2.4.0 and opencv-python, which would replace the installed torch and cv2
    check_requirements("rknn-toolkit2>=2.3.2,<2.5", cmds="--no-deps")
    # numpy 2.2 removed the NumPy 1 type promotion that onnx2rknn() builds with, and protobuf>=7 fails those builds;
    # onnx comes from the preceding ONNX export
    check_requirements(
        [
            "setuptools<82",
            "numpy>=1.24,<2.2",
            "protobuf<7",
            "psutil>=5.9.0",
            "scipy>=1.9.3",
            "tqdm>=4.64.1",
            "ruamel.yaml>=0.17.21",
            "fast-histogram>=0.11",
            ONNXRUNTIME_BUILDS,
        ]
    )


def onnx2rknn(
    onnx_file: str,
    output_dir: Path | str,
    name: str = "rk3588",
    quantize: int | str | None = None,
    dataset: Path | str | None = None,
    metadata: dict | None = None,
    prefix: str = "",
    batch: int = 1,
    head: str | None = None,
) -> str:
    """Export an ONNX model to RKNN format for Rockchip NPUs with optional INT8 quantization.

    Args:
        onnx_file (str): Path to the source ONNX file (already exported, opset <=19).
        output_dir (Path | str): Directory to save the exported RKNN model.
        name (str): Target platform name (e.g. ``"rk3588"``).
        quantize (int | str | None): Precision scheme, 8 for INT8 or 16/None for floating-point builds.
        dataset (Path | str | None): Path to the generated RKNN Toolkit calibration image-list file, required when
            ``quantize=8``. Users should pass YOLO dataset YAMLs to ``export(data=...)``; ``export_rknn()`` converts
            them to this internal image-path list.
        metadata (dict | None): Metadata saved as ``metadata.yaml``.
        prefix (str): Prefix for log messages.
        batch (int): Inference batch size applied by RKNN Toolkit after loading the batch-1 ONNX model.
        head (str | None): ONNX node-name scope of the model head, e.g. ``"/model.23/"``. INT8 builds end the NPU graph
            at the head's per-level output convolutions and save the remaining box decode as ``tail.onnx`` to run on the
            host in floating point. INT8 builds for FP16-capable targets also use RKNN Toolkit ``auto_hybrid`` to keep
            high-error layers in floating point.

    Returns:
        (str): Path to the exported ``_rknn_model`` directory.

    Raises:
        ValueError: If an INT8-only target is exported without ``quantize=8``, or the INT8 calibration list is missing.
        RuntimeError: If an RKNN Toolkit API call fails.
    """
    use_int8 = quantize == 8
    int8_only = name in RKNN_INT8_CHIPS
    if int8_only and not use_int8:
        raise ValueError(
            f"Rockchip target '{name}' requires quantize=8. Use a target that supports floating-point builds "
            f"(e.g. rk2118, rk3562, rk3566, rk3568, rk3576, rk3588, rv1126b) or export with quantize=8."
        )
    if use_int8:
        if not dataset:
            raise ValueError("RKNN INT8 export requires a generated calibration image-list file.")
        dataset = Path(dataset)
        if not dataset.is_file():
            raise ValueError(f"Generated RKNN INT8 calibration image-list file not found: {dataset}")

    LOGGER.info(f"\n{prefix} starting export with rknn-toolkit2...")
    check_rknn_requirements()

    if IS_JUPYTER:
        # Prevent 'exit' from closing the notebook https://github.com/airockchip/rknn-toolkit2/issues/259
        import builtins

        builtins.exit = lambda: None

    from rknn.api import RKNN

    outputs = None
    if use_int8 and head:
        import onnx

        from ultralytics.utils.export.onnx import head_outputs, save_head_tail

        graph = onnx.load(onnx_file).graph
        outputs = head_outputs(graph, head)
    rknn = RKNN(verbose=False)
    try:
        config = {"mean_values": [[0, 0, 0]], "std_values": [[255, 255, 255]], "target_platform": name}
        _check_rknn_return(rknn.config(**config), "config")
        _check_rknn_return(rknn.load_onnx(model=onnx_file, outputs=outputs or None), "load_onnx")
        build_kwargs = {"do_quantization": use_int8}
        if use_int8:
            build_kwargs.update(dataset=str(dataset), auto_hybrid=not int8_only)  # INT8-only NPUs have no FP16 layers
        promotion = np._get_promotion_state()
        np._set_promotion_state("legacy")  # with NumPy 2 type promotion, auto_hybrid keeps no layer in floating point
        try:
            _check_rknn_return(rknn.build(**build_kwargs, rknn_batch_size=batch), "build")
        finally:
            np._set_promotion_state(promotion)
        output_dir = Path(output_dir).resolve()  # rmtree refuses a symlinked directory
        shutil.rmtree(output_dir, ignore_errors=True)  # a re-export would keep another chip's model and INT8 tail
        output_dir.mkdir(parents=True)
        _check_rknn_return(rknn.export_rknn(str(output_dir / f"{Path(onnx_file).stem}-{name}.rknn")), "export_rknn")
    finally:
        rknn.release()
    if outputs:
        save_head_tail(onnx_file, output_dir, outputs, graph)
    if metadata:
        YAML.save(output_dir / "metadata.yaml", metadata)
    return str(output_dir)
