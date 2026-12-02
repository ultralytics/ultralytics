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


def onnx2qnn(
    onnx_file: str | Path,
    output_file: Path | str,
    dataset=None,
    transform_fn=None,
    name: str = "73",
    metadata: dict | None = None,
    prefix: str = "",
    quantize: int | str | None = None,
) -> str:
    """Convert an ONNX model to a Qualcomm QNN context binary using the ONNX Runtime QNN Execution Provider.

    The conversion runs entirely on the host with no Qualcomm account or cloud upload, then the `onnxruntime-qnn`
    Execution Provider — which bundles the Qualcomm AI Runtime (QAIRT) libraries — compiles the graph into a QNN context
    binary embedded in `<stem>_qnn.onnx`. No inference is run. With `quantize='w8a16'` (the default) the model is first
    quantized with ONNX Runtime's QNN QDQ flow to 16-bit activations and 8-bit weights, the recommended
    accuracy/performance balance for the Hexagon NPU. With `quantize=16` the FP32 graph is kept and the HTP finalizes it
    at FP16 precision.

    Args:
        onnx_file (str | Path): Path to the source ONNX file (already exported).
        output_file (Path | str): Path to save the exported QNN ONNX context-binary model.
        dataset (DataLoader, optional): Calibration dataloader (from `Exporter.get_int8_calibration_dataloader`) used
            for W8A16 quantization. Not needed for FP16.
        transform_fn (Callable, optional): Preprocessing transform (`Exporter._transform_fn`) converting a calibration
            item to a normalized `float32` NCHW array. Not needed for FP16.
        name (str): Target Hexagon Tensor Processor (HTP) architecture version, e.g. `"73"` (Snapdragon 8 Gen 2), `"75"`
            (8 Gen 3), `"79"` (8 Elite), or supported SoC name such as `"iq-8275"`. Finalizes the graph for the target
            chip when exporting on a host without a Snapdragon NPU.
        metadata (dict | None): Ultralytics model metadata ensured present in the context model's `metadata_props` (ONNX
            Runtime normally carries the source model's metadata through, but this is not a documented guarantee).
        prefix (str): Prefix for log messages.
        quantize (int | str | None): `16` exports FP16, anything else exports the default W8A16 quantized model.

    Returns:
        (str): Path to the exported `*_qnn.onnx` file.

    Raises:
        RuntimeError: If no QNN devices are found after plugin registration, or the context binary is not generated.

    Notes:
        `onnxruntime-qnn` wheels may expose QNN either as a plugin library or as a built-in ONNX Runtime provider.
    """
    check_requirements("onnxruntime-qnn")
    import onnxruntime as ort

    ep_library, htp_backend = qnn_library_paths()

    onnx_file = Path(onnx_file)
    ctx_file = Path(output_file)
    ctx_file.parent.mkdir(parents=True, exist_ok=True)
    pre_file = ctx_file.with_name(f"{onnx_file.stem}_qnn_preprocessed.onnx")
    qdq_file = ctx_file.with_name(f"{onnx_file.stem}_qnn_qdq.onnx")
    fp16 = quantize == 16

    LOGGER.info(
        f"\n{prefix} starting {'FP16' if fp16 else 'W8A16 quantization and'} export with ONNX Runtime QNN "
        f"(HTP target {name})..."
    )
    import onnx

    dims = [d.dim_value for d in onnx.load(str(onnx_file)).graph.input[0].type.tensor_type.shape.dim]
    if not fp16 and len(dims) == 4 and dims[3] in {1, 3} and dims[1] not in {1, 3}:  # channel-last graph (QNNModel)
        nchw_transform = transform_fn

        def transform_fn(data_item):
            """Transform calibration data from NCHW to NHWC."""
            return nchw_transform(data_item).transpose(0, 2, 3, 1)

    try:
        source_file = onnx_file
        if not fp16:
            from onnxruntime.quantization import QuantType, quantize
            from onnxruntime.quantization.execution_providers.qnn import get_qnn_qdq_config
            from onnxruntime.quantization.shape_inference import quant_pre_process

            from ultralytics.utils.export.onnx import onnx_calibration_reader

            quant_pre_process(str(onnx_file), str(pre_file))
            # 16-bit activations + 8-bit weights is the ORT-recommended accuracy/perf balance for the HTP backend
            qdq_config = get_qnn_qdq_config(
                str(pre_file),
                onnx_calibration_reader(dataset, transform_fn),
                activation_type=QuantType.QUInt16,
                weight_type=QuantType.QUInt8,
            )
            quantize(str(pre_file), str(qdq_file), qdq_config)
            source_file = qdq_file

        # Register the QNN EP, then compile the graph to a context binary during session init (no inference run). The
        # provider target finalizes the graph offline on a host without an NPU, and the shared-memory allocator is
        # disabled (no device present). Targets not exposed by ONNX Runtime's htp_arch parser are finalized through their
        # QNN SoC model instead.
        ep_name = "QNNExecutionProvider"
        ep_options = {
            "backend_path": htp_backend,
            "htp_graph_finalization_optimization_mode": "3",
            "enable_htp_shared_memory_allocator": "0",
        }
        if fp16:
            # The HTP runs the float graph at FP16 precision. ONNX Runtime treats this as the default, but set it
            # explicitly because '0' would compile an FP32 graph that the HTP executes very slowly. The QNN EP requires
            # a SoC model ID together with this option, so pass the target's SoC model as well.
            ep_options["enable_htp_fp16_precision"] = "1"
            ep_options["soc_model"] = QNN_HTP_TARGETS[name][2]
        else:
            # Keep graph I/O quantization inside the context binary: offloading it to the CPU makes onnxruntime-qnn>=2.4
            # write an EPContext `io_name_overrides` map that ONNX Runtime's built-in QNN EP (Android) cannot read.
            ep_options["offload_graph_io_quantization"] = "0"
        option, value, _ = QNN_HTP_TARGETS[name]
        ep_options[option] = value
        options = ort.SessionOptions()
        options.add_session_config_entry("ep.context_enable", "1")
        options.add_session_config_entry("ep.context_file_path", str(ctx_file))
        options.add_session_config_entry("ep.context_embed_mode", "1")
        if ep_library:
            ort.register_execution_provider_library(ep_name, ep_library)
        try:
            if ep_library:
                devices = [d for d in ort.get_ep_devices() if d.ep_name == ep_name]
                if not devices:
                    raise RuntimeError("QNN EP registered but no QNN devices were found by ONNX Runtime.")
                options.add_provider_for_devices(devices, ep_options)
                ort.InferenceSession(str(source_file), sess_options=options)
            else:
                ort.InferenceSession(
                    str(source_file), sess_options=options, providers=[ep_name], provider_options=[ep_options]
                )
        finally:
            if ep_library:
                ort.unregister_execution_provider_library(ep_name)
    finally:
        for f in (pre_file, qdq_file):  # remove quantization intermediates; the context binary is self-contained
            f.unlink(missing_ok=True)

    if not ctx_file.exists():
        raise RuntimeError(f"QNN context binary was not generated at {ctx_file}. See {prefix} logs for details.")

    if metadata:  # ensure Ultralytics metadata is present in the context model (usually preserved by ONNX Runtime)
        import onnx

        ctx_model = onnx.load(str(ctx_file))
        existing = {p.key for p in ctx_model.metadata_props}
        if missing := {k: v for k, v in metadata.items() if str(k) not in existing}:
            for k, v in missing.items():
                entry = ctx_model.metadata_props.add()
                entry.key, entry.value = str(k), str(v)
            onnx.save(ctx_model, str(ctx_file))
    return str(ctx_file)
