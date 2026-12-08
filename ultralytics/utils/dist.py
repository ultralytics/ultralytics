# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from . import USER_CONFIG_DIR
from .patches import torch_save
from .torch_utils import TORCH_1_9

if TYPE_CHECKING:
    from ultralytics.engine.trainer import BaseTrainer


def find_free_network_port() -> int:
    """Find a free port on localhost.

    It is useful in single-node training when we don't want to connect to a real main node but have to set the
    `MASTER_PORT` environment variable.

    Returns:
        (int): The available network port number.

    Notes:
        Candidates are drawn below the default OS ephemeral floor (32768 on Linux, 49152 on macOS and Windows)
        because the port is released here and rebound later by the DDP subprocess. An ephemeral port can be handed to
        any outbound connection in that window, which surfaces as an EADDRINUSE rendezvous failure at launch.
    """
    import random
    import socket

    # SystemRandom as init_seeds() seeds the global RNG earlier in this process, which would hand every concurrent
    # DDP launch on a host the same candidate list
    for port in random.SystemRandom().sample(range(10000, 32768), 10):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue  # in use by an explicit listener, try the next candidate
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))  # no non-ephemeral candidate available, fall back to an ephemeral port
        return s.getsockname()[1]


def generate_ddp_file(trainer: BaseTrainer) -> str:
    """Generate a DDP (Distributed Data Parallel) file for multi-GPU training.

    This function creates a temporary Python file that enables distributed training across multiple GPUs, plus a
    companion `.pt` file holding the pickled trainer state that each DDP worker loads to rebuild the trainer.

    Args:
        trainer (ultralytics.engine.trainer.BaseTrainer): The trainer containing training configuration and arguments.
            Must have args attribute and be a class instance.

    Returns:
        (str): Path to the generated temporary DDP file.

    Notes:
        Both files are saved in the USER_CONFIG_DIR/DDP directory:
        - The `.pt` state file stores the trainer class, trainer arguments, model, and callbacks (via cloudpickle)
        - The `.py` script loads that state, rebuilds the trainer with the saved arguments as overrides, and trains
    """
    from .checks import check_requirements

    check_requirements("cloudpickle>=3.1.1")  # DDP-only, installed on first multi-GPU launch
    import cloudpickle

    (USER_CONFIG_DIR / "DDP").mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix="_temp_",
        suffix=f"{id(trainer)}.py",
        mode="w+",
        encoding="utf-8",
        dir=USER_CONFIG_DIR / "DDP",
        delete=False,
    ) as file:
        path = Path(file.name).with_suffix(".pt")
        torch_save(
            {
                "trainer": type(trainer),
                "args": vars(trainer.args),
                "source_data": trainer.source_data,
                "model": trainer.model,
                "callbacks": trainer.callbacks,
            },
            path,
            pickle_module=cloudpickle,
        )
        file.write(
            f"""
# Ultralytics Multi-GPU training temp file (should be automatically deleted after use)
if __name__ == "__main__":
    import sys
    sys.path = {sys.path!r}

    from ultralytics.utils import DEFAULT_CFG_DICT
    from ultralytics.utils.patches import torch_load

    state = torch_load({str(path)!r}, map_location="cpu")

    cfg = DEFAULT_CFG_DICT.copy()
    cfg.update(save_dir='', _ddp_source_data=state["source_data"])  # the workers train with the resolved local data
    trainer = state["trainer"](cfg=cfg, overrides=state["args"], _callbacks=state["callbacks"])
    trainer.model = state["model"]
    trainer.train()
"""
        )
    return file.name


def generate_ddp_command(trainer: BaseTrainer) -> tuple[list[str], str]:
    """Generate command for distributed training.

    Removes the trainer's save directory unless resuming, writes the temporary DDP file, and selects a free port for the
    `torch.distributed` launcher.

    Args:
        trainer (ultralytics.engine.trainer.BaseTrainer): The trainer containing configuration for distributed training.

    Returns:
        cmd (list[str]): The command to execute for distributed training.
        file (str): Path to the temporary file created for DDP training.
    """
    if not trainer.resume:
        shutil.rmtree(trainer.save_dir)  # remove the save_dir
    file = generate_ddp_file(trainer)
    dist_cmd = "torch.distributed.run" if TORCH_1_9 else "torch.distributed.launch"
    port = find_free_network_port()
    cmd = [
        sys.executable,
        "-m",
        dist_cmd,
        "--nproc_per_node",
        f"{trainer.world_size}",
        "--master_port",
        f"{port}",
        file,
    ]
    return cmd, file


def ddp_cleanup(trainer: BaseTrainer, file: str) -> None:
    """Delete temporary files if created during distributed data parallel (DDP) training.

    This function checks if the provided file contains the trainer's ID in its name, indicating it was created as a
    temporary file for DDP training, and deletes it along with its companion `.pt` state file if so.

    Args:
        trainer (ultralytics.engine.trainer.BaseTrainer): The trainer used for distributed training.
        file (str): Path to the file that might need to be deleted.

    Examples:
        >>> from types import SimpleNamespace
        >>> from ultralytics.utils.dist import ddp_cleanup, generate_ddp_file
        >>> trainer = SimpleNamespace(
        ...     args=SimpleNamespace(), source_data=None, model=None, callbacks={}
        ... )  # minimal trainer stand-in
        >>> file = generate_ddp_file(trainer)
        >>> ddp_cleanup(trainer, file)  # deletes the temporary .py script and its .pt state file
    """
    if f"{id(trainer)}.py" in file:  # if temp_file suffix in file
        os.remove(file)
        Path(file).with_suffix(".pt").unlink(missing_ok=True)  # the state written for the workers
