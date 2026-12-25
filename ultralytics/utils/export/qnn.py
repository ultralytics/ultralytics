# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from pathlib import Path

from ultralytics.utils import LOGGER, QNN_HTP_TARGETS, WINDOWS
from ultralytics.utils.checks import check_requirements


def qnn_library_paths() -> tuple[str | None, str]:
    """Resolve the QNN Execution Provider and HTP backend library paths for the installed onnxruntime-qnn build.

    onnxruntime-qnn ships two ways: plugin builds expose an `onnxruntime_qnn` helper module, while monolithic builds
    expose `QNNExecutionProvider` directly and bundle the QNN backend libraries in `onnxruntime/capi`.

    Returns:
        (tuple[str | None, str]): `(ep_library_path, htp_backend_path)`. `ep_library_path` is `None` when QNN is already
            built into ONNX Runtime and does not need `register_execution_provider_library`.
    """
    try:
        import onnxruntime_qnn as qnn_ep

        return qnn_ep.get_library_path(), qnn_ep.get_qnn_htp_path()
    except ImportError:
        import onnxruntime

        capi = Path(onnxruntime.__file__).parent / "capi"
        if "QNNExecutionProvider" in onnxruntime.get_available_providers():
            ep_lib = None
        else:
            ep_lib = capi / ("onnxruntime_providers_qnn.dll" if WINDOWS else "libonnxruntime_providers_qnn.so")
        htp_lib = "QnnHtp.dll" if WINDOWS else "libQnnHtp.so"
        return str(ep_lib) if ep_lib else None, str(capi / htp_lib)


def qnn_session(file: str | Path, options, ep_options: dict):
    """Create an ONNX Runtime session on the QNN Execution Provider, registering its plugin once per process.

    Args:
        file (str | Path): ONNX model to load.
        options (onnxruntime.SessionOptions): Session options.
        ep_options (dict): QNN Execution Provider options; `backend_path` is set to the HTP backend library.

    Returns:
        (onnxruntime.InferenceSession): The session on the QNN Execution Provider.
    """
    import onnxruntime as ort

    ep_name = "QNNExecutionProvider"
    ep_library, ep_options["backend_path"] = qnn_library_paths()
    if not ep_library:  # QNN built into ONNX Runtime
        return ort.InferenceSession(str(file), sess_options=options, providers=[ep_name], provider_options=[ep_options])
    # get_available_providers() can omit a registered plugin on older runtimes (microsoft/onnxruntime#27832)
    devices = [d for d in ort.get_ep_devices() if d.ep_name == ep_name]
    if not devices:  # first QNN model or export in this process
        ort.register_execution_provider_library(ep_name, ep_library)
        devices = [d for d in ort.get_ep_devices() if d.ep_name == ep_name]
    if not devices:
        raise RuntimeError("QNN EP registered but no QNN devices were found by ONNX Runtime.")
    options.add_provider_for_devices(devices, ep_options)
    return ort.InferenceSession(str(file), sess_options=options)


def onnx2qnn(
    onnx_file: str | Path,
    output_file: Path | str,
    dataset,
    transform_fn,
    name: str = "73",
    metadata: dict | None = None,
    prefix: str = "",
) -> str:
    """Convert an ONNX model to a Qualcomm QNN context binary using the ONNX Runtime QNN Execution Provider.

    The QNN Execution Provider compiles the FP32 graph into an embedded HTP context binary on the host. A calibration
    dataset selects W8A16 quantization with per-channel 8-bit weights and 16-bit activations. Without calibration it
    compiles FP16.

    Args:
        onnx_file (str | Path): Path to the source ONNX file (already exported).
        output_file (Path | str): Path to save the exported QNN ONNX context-binary model.
        dataset (DataLoader | None): W8A16 calibration dataloader, or `None` for FP16.
        transform_fn (Callable): Preprocessing transform for W8A16 calibration images.
        name (str): Target Hexagon Tensor Processor (HTP) architecture version, e.g. `"73"` (Snapdragon 8 Gen 2), `"75"`
            (8 Gen 3), `"79"` (8 Elite), or supported SoC name such as `"iq-8275"`. Finalizes the graph for the target
            chip when exporting on a host without a Snapdragon NPU.
        metadata (dict | None): Ultralytics model metadata ensured present in the context model's `metadata_props` (ONNX
            Runtime normally carries the source model's metadata through, but this is not a documented guarantee).
        prefix (str): Prefix for log messages.

    Returns:
        (str): Path to the exported `*_qnn.onnx` file.

    Raises:
        RuntimeError: If no QNN devices are found after plugin registration, or the context binary is not generated.

    Notes:
        `onnxruntime-qnn` wheels may expose QNN either as a plugin library or as a built-in ONNX Runtime provider.
    """
    check_requirements("onnxruntime-qnn")
    import onnx
    import onnxruntime as ort

    onnx_file = Path(onnx_file)
    ctx_file = Path(output_file)
    ctx_file.parent.mkdir(parents=True, exist_ok=True)
    ctx_file.unlink(missing_ok=True)  # ONNX Runtime refuses to overwrite an existing EP context model on re-export
    option, soc_model = QNN_HTP_TARGETS[name]
    ep_options = {
        "htp_graph_finalization_optimization_mode": "3",
        "enable_htp_shared_memory_allocator": "0",
    }
    pre_file = ctx_file.with_name(f"{onnx_file.stem}_qnn_preprocessed.onnx")
    qdq_file = ctx_file.with_name(f"{onnx_file.stem}_qnn_qdq.onnx")
    source_file = onnx_file
    LOGGER.info(
        f"\n{prefix} starting {'FP16' if dataset is None else 'W8A16'} export with ONNX Runtime QNN ({name})..."
    )
    try:
        if dataset is None:
            ep_options.update(enable_htp_fp16_precision="1", soc_model=soc_model)
        else:
            from onnxruntime.quantization import QuantType, quantize
            from onnxruntime.quantization.execution_providers.qnn import get_qnn_qdq_config
            from onnxruntime.quantization.shape_inference import quant_pre_process

            from ultralytics.utils.export.onnx import onnx_calibration_reader

            channels = int((metadata or {}).get("channels", 3))
            dims = [
                d.dim_value
                for d in onnx.load(str(onnx_file), load_external_data=False).graph.input[0].type.tensor_type.shape.dim
            ]
            if len(dims) == 4 and dims[3] == channels and dims[1] != channels:  # channel-last graph (QNNModel)
                nchw_transform = transform_fn

                def transform_fn(data_item):
                    """Transform calibration data from NCHW to NHWC."""
                    return nchw_transform(data_item).transpose(0, 2, 3, 1)

            quant_pre_process(str(onnx_file), str(pre_file))
            # 16-bit activations + 8-bit weights is the ORT-recommended accuracy/perf balance for the HTP backend, and
            # per-channel weight scales keep small-magnitude output channels from rounding away under one shared scale
            qdq_config = get_qnn_qdq_config(
                str(pre_file),
                onnx_calibration_reader(dataset, transform_fn),
                activation_type=QuantType.QUInt16,
                weight_type=QuantType.QUInt8,
                per_channel=True,
            )
            quantize(str(pre_file), str(qdq_file), qdq_config)
            source_file = qdq_file
            # Keep I/O quantization inside the context so Android's built-in QNN provider can read it.
            ep_options["offload_graph_io_quantization"] = "0"
            ep_options[option] = name if option == "htp_arch" else soc_model

        options = ort.SessionOptions()
        options.add_session_config_entry("ep.context_enable", "1")
        options.add_session_config_entry("ep.context_file_path", str(ctx_file))
        options.add_session_config_entry("ep.context_embed_mode", "1")
        qnn_session(source_file, options, ep_options)
    finally:
        if dataset is not None:
            pre_file.unlink(missing_ok=True)
            qdq_file.unlink(missing_ok=True)

    if not ctx_file.exists():
        raise RuntimeError(f"QNN context binary was not generated at {ctx_file}. See {prefix} logs for details.")

    if metadata:  # ensure Ultralytics metadata is present in the context model (usually preserved by ONNX Runtime)
        ctx_model = onnx.load(str(ctx_file))
        existing = {p.key for p in ctx_model.metadata_props}
        if missing := {k: v for k, v in metadata.items() if str(k) not in existing}:
            for k, v in missing.items():
                entry = ctx_model.metadata_props.add()
                entry.key, entry.value = str(k), str(v)
            onnx.save(ctx_model, str(ctx_file))
    return str(ctx_file)
