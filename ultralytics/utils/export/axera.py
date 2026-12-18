# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from ultralytics.utils import LINUX, LOGGER, YAML
from ultralytics.utils.checks import check_requirements, check_uv


def onnx2axera(
    onnx_file: str | Path,
    name: str,
    quantize: int,
    images: list[Path],
    head: str | None = None,
    metadata: dict | None = None,
    prefix: str = "",
) -> str:
    """Compile an ONNX model to an AXERA NPU model (.axmodel) with the Pulsar2 compiler.

    Args:
        onnx_file (str | Path): Input ONNX model path.
        name (str): Target chip passed to Pulsar2 as ``--target_hardware``, e.g. ``"AX650"``.
        quantize (int): ``8`` for INT8, or ``16`` for BF16 on chips that support it.
        images (list[Path]): Calibration images with unique filenames.
        head (str | None, optional): ONNX node-name scope of the model head. INT8 graphs end at its per-level output
            convs and the decode is saved as ``tail.onnx`` to run on the host in FP32. Defaults to None.
        metadata (dict | None, optional): Optional metadata to save as YAML. Defaults to None.
        prefix (str, optional): Logging prefix. Defaults to "".

    Returns:
        (str): Path to the exported AXERA model directory.
    """
    import onnx

    from ultralytics.utils.export.onnx import head_outputs

    onnx_file = Path(onnx_file)
    output_dir = onnx_file.with_name(f"{onnx_file.stem}_axera_model")
    graph = onnx.load(onnx_file).graph
    outputs = head_outputs(graph, head) if head and quantize == 8 else []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        compiler = shutil.which("pulsar2") or Path(sys.executable).with_name("pulsar2")
        if not Path(compiler).is_file():
            arch = platform.machine()
            if LINUX and sys.version_info[:2] == (3, 13) and arch in {"x86_64", "aarch64"}:
                wheel = f"https://huggingface.co/AXERA-TECH/Pulsar2/resolve/06c5197bc3ebe837c98a2768fa5f57bf75e9a116/9.0/axnn-9.0-cp313-cp313-linux_{arch}.whl"
                if check_uv():  # uv rejects the unused onnxcli dependency's invalid Python specifier >=3.6.*
                    (tmp / "exclude.txt").write_text("onnxcli")
                    wheel += f' --excludes "{tmp / "exclude.txt"}"'
                check_requirements("axnn", cmds=wheel)
            if not Path(compiler).is_file():
                raise FileNotFoundError(
                    "AXERA export requires Pulsar2 on PATH. See https://docs.ultralytics.com/integrations/axera"
                )
        model = str(onnx_file.resolve())
        if outputs:
            model = str(tmp / "body.onnx")
            onnx.utils.extract_model(str(onnx_file), model, [x.name for x in graph.input], outputs)
        with zipfile.ZipFile(tmp / "calib.zip", "w") as z:
            for image in images:
                z.write(image, Path(image).name)
        config = {
            "input": model,
            "output_dir": str(tmp),
            "target_hardware": name,
            "quant": {
                "input_configs": [
                    {
                        "tensor_name": "DEFAULT",
                        "calibration_dataset": str(tmp / "calib.zip"),
                        "calibration_size": -1,  # every image
                        "calibration_mean": [0, 0, 0],
                        "calibration_std": [255, 255, 255],
                    }
                ],
                "layer_configs": [
                    {"start_tensor_names": ["DEFAULT"], "end_tensor_names": ["DEFAULT"], "data_type": "BF16"}
                ]
                if quantize == 16
                else [],
            },
            # uint8 RGB NHWC at runtime; tensor_format also makes Pulsar2 read the calibration images as RGB
            "input_processors": [
                {"tensor_name": "DEFAULT", "tensor_format": "RGB", "src_dtype": "U8", "src_layout": "NHWC"}
            ],
        }
        (tmp / "config.json").write_text(json.dumps(config))
        LOGGER.info(f"\n{prefix} starting export with Pulsar2 for {name}...")
        subprocess.run([compiler, "build", "--config", str(tmp / "config.json")], check=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(tmp / "compiled.axmodel", output_dir / f"{onnx_file.stem}.axmodel")
        tail = output_dir / "tail.onnx"
        if outputs:
            onnx.utils.extract_model(str(onnx_file), str(tail), outputs, [x.name for x in graph.output])
        else:
            tail.unlink(missing_ok=True)

    if metadata is not None:
        YAML.save(output_dir / "metadata.yaml", metadata)

    return str(output_dir)
