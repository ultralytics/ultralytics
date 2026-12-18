# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Build and smoke-validate export test virtual environments from the exporter registry."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import psutil

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from ultralytics.engine.exporter import EXPORT_ENVS  # noqa: E402, RUF100


def isolated_env_ids():
    """Return export environments that should run outside the shared base CI environment."""
    return sorted(
        (env for env, recipe in EXPORT_ENVS.items() if recipe["python"]), key=lambda env: env != "isolated-deepx"
    )


def build_env(env_id, root):
    """Build one export environment and run its smoke export commands."""
    recipe = EXPORT_ENVS[env_id]
    venv = root / env_id

    shutil.rmtree(venv, ignore_errors=True)
    subprocess.run(["uv", "venv", str(venv), "--python", recipe["python"], "--seed"], check=True)
    python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    package = f"{REPO}[{','.join(recipe['extras'])}]"
    indexes = [token for flag, url in recipe["indexes"] for token in (flag, url)]
    index_strategy = ["--index-strategy", "unsafe-best-match"] if indexes else []
    if env_id == "isolated-axelera":
        # uv 0.14 rejects this wheel's `clang++` console script; pip installs it correctly.
        subprocess.run(
            [str(python), "-m", "pip", "install", "axelera-riscv-llvm-toolchain-minimal", *indexes], check=True
        )
    torch = [f"torch{recipe['torch']}"] if recipe["torch"] else []
    subprocess.run(
        [
            "uv",
            # uv 0.14 rejects the clang++ entry point in axelera-riscv-llvm-toolchain-minimal 0.5.5.
            *(["tool", "run", "uv@0.13.17"] if env_id == "isolated-axelera" else []),
            "pip",
            "install",
            "--python",
            str(python),
            "-e",
            package,
            "pytest-cov",
            *torch,
            *recipe["requirements"],
            *indexes,
            *index_strategy,
            "--torch-backend",
            "cpu",
        ],
        check=True,
    )

    if recipe["env"]:
        site_packages = next(venv.glob("lib/python*/site-packages"))
        site_packages.joinpath("sitecustomize.py").write_text(
            "\n".join(f'import os; os.environ.setdefault("{k}", "{v}")' for k, v in recipe["env"].items()) + "\n"
        )

    env = {**os.environ, "YOLO_AUTOINSTALL": "false", **recipe["env"]}
    # Some vendor converters invoke bare `pip`; keep those subprocesses scoped to this isolated venv.
    env["PATH"] = f"{python.parent}{os.pathsep}{env['PATH']}"
    yolo = venv / ("Scripts/yolo.exe" if os.name == "nt" else "bin/yolo")
    for command in recipe["smoke"]:
        cmd = command.split()
        executable = yolo if cmd[0] == "yolo" else venv / "bin" / cmd[0]
        subprocess.run([str(executable), *cmd[1:]], check=True, cwd=venv, env=env)


def main():
    """Parse arguments and build requested export environments."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", action="append", choices=isolated_env_ids())
    parser.add_argument("--list", action="store_true", help="Print isolated export environment ids and exit.")
    args = parser.parse_args()
    envs = args.env or isolated_env_ids()

    if "isolated-deepx" in envs and psutil.virtual_memory().total < 15 * (1 << 30):
        print("Skipping DEEPX: at least 15 GiB of RAM is required.", file=sys.stderr)
        envs = [env for env in envs if env != "isolated-deepx"]

    if args.list:
        print("\n".join(envs))
        return

    root = Path(os.environ.get("ULTRALYTICS_ISOLATED_VENVS", "/opt/venvs"))
    root.mkdir(parents=True, exist_ok=True)
    for env_id in envs:
        build_env(env_id, root)


if __name__ == "__main__":
    main()
