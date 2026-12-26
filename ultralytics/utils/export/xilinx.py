# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import json
import os
import re
import shutil
import sysconfig
from pathlib import Path

from ultralytics.utils import IS_DEBIAN, IS_UBUNTU, LOGGER
from ultralytics.utils.checks import ONNXRUNTIME_BUILDS, check_apt_requirements, check_requirements


def onnx2xilinx(
    onnx_file: str | Path,
    output_dir: str | Path,
    dataset,
    transform_fn,
    name: str = "ve2-xc2ve3858",
    prefix: str = "",
) -> str:
    """Quantize an ONNX model with AMD Quark for AMD Xilinx Versal AI Edge Series Gen 2 NPUs.

    The model is quantized to the Vitis AI `VINT8` configuration (symmetric INT8 with power-of-two scales) using the
    options AMD requires for NPU compilation. The model head stays in floating point, which the Vitis AI compiler runs
    in BF16 on the NPU, because INT8 there costs most of the quantization accuracy loss. The output directory holds the
    quantized ONNX model, which keeps the Ultralytics metadata, and a `vitisai_config.json` for the target device. The
    ONNX Runtime Vitis AI Execution Provider compiles them to a `.rai` model in the same directory on first load.

    Args:
        onnx_file (str | Path): Path to the source FP32 ONNX model, deleted even if quantization fails.
        output_dir (str | Path): Directory to save the exported AMD Xilinx model.
        dataset (DataLoader): Calibration dataloader (from `Exporter.get_int8_calibration_dataloader`).
        transform_fn (Callable): Preprocessing transform (`Exporter._transform_fn`) converting a calibration batch to a
            normalized `float32` NCHW array.
        name (str): Vitis AI compiler device, e.g. `ve2-xc2ve3858` for the VEK385 evaluation kit.
        prefix (str): Prefix for log messages.

    Returns:
        (str): Path to the exported AMD Xilinx model directory.
    """
    # Quark imports onnxruntime but only declares it in its cli extra
    check_requirements(["amd-quark>=0.13.0", ONNXRUNTIME_BUILDS])
    if not shutil.which("c++") and (IS_UBUNTU or IS_DEBIAN):  # Quark JIT-compiles its custom ops with the C++ compiler
        check_apt_requirements(["g++"])
    import onnx

    from ultralytics.utils.export.onnx import onnx_calibration_reader

    onnx_file, output_dir = Path(onnx_file), Path(output_dir)
    if output_dir.exists():
        shutil.rmtree(output_dir)  # the Vitis AI EP would reuse a previous export's compiled model cache
    output_dir.mkdir(parents=True)
    graph = onnx.load(onnx_file).graph
    head = max((int(m[1]) for n in graph.node if (m := re.match(r"/model\.(\d+)/", n.name))), default=-1)
    exclude = [n.name for n in graph.node if n.name.startswith(f"/model.{head}/")]
    del graph

    f = output_dir / onnx_file.name
    LOGGER.info(f"\n{prefix} quantizing VINT8 with AMD Quark, keeping {len(exclude)} head nodes float...")
    # Quark JIT-loads its ONNX custom ops with the ninja it installs beside this interpreter, which is missing from PATH
    # when the interpreter is launched by absolute path instead of through an activated environment
    path = os.environ.get("PATH", "")
    os.environ["PATH"] = os.pathsep.join(filter(None, (sysconfig.get_path("scripts"), path)))
    ranges = output_dir / "tensors_range.json"
    try:
        from quark.onnx import VINT8_QCONFIG, CLEConfig, ModelQuantizer, QConfig, QLayerConfig, XInt8Spec

        config = QConfig(
            global_config=QLayerConfig(input_tensors=XInt8Spec(), weight=XInt8Spec()),  # VINT8 power-of-two INT8
            exclude=exclude,
            algo_config=[CLEConfig()],  # cross-layer equalization, which the legacy Config API ran by default
            extra_options={
                **VINT8_QCONFIG.extra_options["extra_options"],  # the VINT8 preset's graph and QDQ options
                "EnableNPUCnn": True,
                "PrintSummary": False,  # otherwise Quark writes quantized_info.csv to the working directory
                "SaveAndRestore": str(ranges),  # an explicit ranges file avoids a deprecation warning
            },
        )
        ModelQuantizer(config).quantize_model(str(onnx_file), str(f), onnx_calibration_reader(dataset, transform_fn))
    finally:
        os.environ["PATH"] = path
        ranges.unlink(missing_ok=True)
        onnx_file.unlink(missing_ok=True)

    vaiml = {"device": name, "keep_outputs": True, "optimize_level": 2, "threshold_gops_percent": 20}
    vitis_config = {
        "passes": [
            {"name": "init", "plugin": "vaip-pass_init"},
            {"name": "vaiml_partition", "plugin": "vaip-pass_vaiml_partition", "vaiml_config": vaiml},
        ],
        "target": "VAIML",
        "targets": [{"name": "VAIML", "pass": ["init", "vaiml_partition"]}],
    }
    (output_dir / "vitisai_config.json").write_text(json.dumps(vitis_config, indent=2))
    return str(output_dir)
