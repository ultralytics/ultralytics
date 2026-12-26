# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from pathlib import Path

import torch

from ultralytics.utils import IS_JETSON, LOGGER, YAML


def torch2paddle(
    model: torch.nn.Module,
    im: torch.Tensor,
    output_dir: Path | str,
    metadata: dict | None = None,
    prefix: str = "",
) -> str:
    """Export a PyTorch model to PaddlePaddle format using X2Paddle.

    Args:
        model (torch.nn.Module): The PyTorch model to export.
        im (torch.Tensor): Example input tensor for tracing.
        output_dir (Path | str): Directory to save the exported PaddlePaddle model.
        metadata (dict | None): Optional metadata saved as ``metadata.yaml``.
        prefix (str): Prefix for log messages.

    Returns:
        (str): Path to the exported ``_paddle_model`` directory.
    """
    assert not IS_JETSON, "Jetson Paddle exports not supported yet"
    from ultralytics.utils.checks import check_paddle, check_requirements

    check_paddle()
    check_requirements(("x2paddle", "six"))  # x2paddle imports six without declaring it

    import x2paddle
    from x2paddle.decoder.pytorch_decoder import Decoder
    from x2paddle.op_mapper.pytorch2paddle.pytorch_op_mapper import PyTorchOpMapper
    from x2paddle.optimizer.optimizer import GraphOptimizer

    LOGGER.info(f"\n{prefix} starting export with X2Paddle {x2paddle.__version__}...")

    # X2Paddle's TraceDecoder calls torch.jit.trace, removed in torch 2.16.
    decoder = Decoder()
    decoder.input_examples = [im]
    decoder.script = torch.jit._trace.trace(model, im, strict=False)
    decoder.graph = decoder._optimize_graph(decoder.script.inlined_graph)
    graph = PyTorchOpMapper(decoder).paddle_graph
    # Torch already validated pooling arguments. X2Paddle 1.6.0 cannot emit these asserts on Python 3.13+.
    for key, layer in list(graph.layers.items()):
        if layer.kernel == "prim.assert":
            graph.del_layer(key)
    graph.build()
    GraphOptimizer(source_frame="pytorch").optimize(graph)
    graph.gen_model(str(output_dir), jit_type="trace")
    if metadata:
        YAML.save(Path(output_dir) / "metadata.yaml", metadata)  # add metadata.yaml
    return str(output_dir)
