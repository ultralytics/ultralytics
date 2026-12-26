# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

import os
import shutil
import sys
from pathlib import Path

import numpy.testing  # noqa: F401  # Pre-import before any test can corrupt numpy via in-place upgrade
import pytest


@pytest.fixture(scope="session")
def solution_assets():
    """Return cached solution asset paths by name."""
    from tests import solution_asset

    return solution_asset


def pytest_addoption(parser):
    """Add custom command-line options to pytest."""
    parser.addoption("--slow", action="store_true", default=False, help="Run slow tests")
    parser.addoption(
        "--export-env",
        default=None,
        help="Run only export tests assigned to this export environment id.",
    )


def _export_format_from_item(item, formats):
    """Infer the export format covered by a tests/test_exports.py item."""
    if Path(str(item.fspath)).name != "test_exports.py":
        return None
    name = getattr(item, "originalname", None) or item.name.split("[", 1)[0]
    if name == "test_torch2onnx_serializes_concurrent_exports":
        return "onnx"
    if not name.startswith("test_export_"):
        return None

    suffix = name[len("test_export_") :]
    return next(
        (fmt for fmt in sorted(formats, key=len, reverse=True) if suffix == fmt or suffix.startswith(f"{fmt}_")), None
    )


def pytest_collection_modifyitems(config, items):
    """Filter collected tests by the `--slow` and `--export-env` command-line options.

    Args:
        config: The pytest configuration object that provides access to command-line options.
        items (list): The list of collected pytest item objects to filter or mark based on CLI options.
    """
    if not config.getoption("--slow"):
        # Remove the item entirely from the list of test items if it's marked as 'slow'
        items[:] = [item for item in items if "slow" not in item.keywords]

    export_env = config.getoption("--export-env")
    if not export_env:
        return

    from ultralytics.engine.exporter import export_formats

    env_by_format = dict(zip(export_formats()["Argument"], export_formats()["Env"]))
    for item in items:
        fmt = _export_format_from_item(item, env_by_format)
        if fmt and env_by_format.get(fmt) != export_env:
            item.add_marker(pytest.mark.skip(reason=f"export format '{fmt}' belongs to env '{env_by_format[fmt]}'"))


def pytest_runtest_logreport(report):
    """Annotate test failures and xdist worker crashes on the GitHub Actions run summary."""
    if not report.failed or os.environ.get("GITHUB_ACTIONS") != "true" or "PYTEST_XDIST_WORKER" in os.environ:
        return
    crash = getattr(report.longrepr, "reprcrash", None)
    title = "Worker crashed" if report.when == "???" else f"Test failed ({report.when})"
    message = f"{report.nodeid}\n{crash.message if crash else report.longrepr}"
    message = message.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    print(f"::error file={report.location[0]},title={title}::{message}", file=sys.stderr, flush=True)


def skip_rpi_semantic(target: str = "semantic"):
    """Skip semantic segmentation tests on Raspberry Pi due to memory constraints."""
    from ultralytics.utils import IS_RASPBERRYPI

    if IS_RASPBERRYPI and target in {"semantic", "yolo26n-sem.pt"}:
        pytest.skip("Semantic segmentation tests are skipped on Raspberry Pi due to memory constraints.")


def isolated_model_path(tmp_path, model):
    """Copy a model to a per-test path to prevent export file races under pytest-xdist."""
    model = Path(model)
    if not model.exists():
        from ultralytics.utils import WEIGHTS_DIR
        from ultralytics.utils.downloads import attempt_download_asset

        model = Path(attempt_download_asset(WEIGHTS_DIR / model.name))

    dst = tmp_path / model.name
    shutil.copy(model, dst)
    return str(dst)


def pytest_sessionstart(session):
    """Initialize session configurations for pytest.

    This function is automatically called by pytest after the 'Session' object has been created but before performing
    test collection. It sets the initial seeds for the test session.

    Args:
        session: The pytest session object.
    """
    from ultralytics.utils.torch_utils import init_seeds

    init_seeds()


@pytest.fixture
def isolated_model(tmp_path):
    """Provide an isolated copy of the test model to prevent export file races under pytest-xdist.

    When multiple xdist workers run export tests simultaneously, they derive output filenames from the model path (e.g.,
    model.onnx, model.torchscript). Using the same MODEL path causes workers to overwrite each other's
    intermediate/export files. This fixture copies the shared model to a per-test temporary directory so each test
    exports to a unique path.
    """
    from tests import MODEL

    return isolated_model_path(tmp_path, MODEL)


def pytest_sessionfinish(session, exitstatus):
    """Cleanup operations after pytest session.

    Runs only on the pytest controller (or serial run), skipping xdist workers to avoid race conditions where one worker
    deletes shared assets while another is still reading them.
    """
    # Skip on xdist workers - only the controller should clean up shared resources
    if hasattr(session.config, "workerinput"):
        return

    from ultralytics.utils import WEIGHTS_DIR

    # Remove exported model files (preserving pre-cached ONNX assets such as yolo26n-reid.onnx)
    models = [
        path
        for x in ("*.onnx", "*.torchscript")
        for path in WEIGHTS_DIR.rglob(x)
        if not path.name.endswith("-reid.onnx")
    ]
    for file in ["bus.jpg", "yolo26n.onnx", "yolo26n.torchscript", *models]:
        Path(file).unlink(missing_ok=True)

    # Remove directories
    for directory in [path for x in ("*.mlpackage", "*_openvino_model") for path in WEIGHTS_DIR.rglob(x)]:
        shutil.rmtree(directory, ignore_errors=True)
