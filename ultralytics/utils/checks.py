# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import ast
import contextlib
import functools
import glob
import inspect
import json
import math
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse
from urllib.request import url2pathname

import cv2
import numpy as np
import torch

from ultralytics.utils import (
    ARM64,
    ASSETS_URL,
    AUTOINSTALL,
    GIT,
    IS_COLAB,
    IS_JUPYTER,
    IS_PIP_PACKAGE,
    LINUX,
    LOGGER,
    MACOS,
    MACOS_VERSION,
    PLATFORM_URL,
    PYTHON_VERSION,
    RKNN_CHIPS,
    ROOT,
    TORCH_VERSION,
    TORCHVISION_VERSION,
    USER_CONFIG_DIR,
    WINDOWS,
    Retry,
    ThreadingLocked,
    TryExcept,
    clean_url,
    colorstr,
    downloads,
    env_bool,
    is_github_action_running,
    is_online,
    url2file,
)
from ultralytics.utils.files import missing_path_hint

REMOTE_FILE_PREFIXES = ("https://", "http://", "rtsp://", "rtmp://", "tcp://", "ul://", "gs://", "hf://")
MARKER_ENV = {  # PEP 508 environment marker variables
    "implementation_name": sys.implementation.name,
    "implementation_version": "{}.{}.{}".format(*sys.implementation.version),
    "os_name": os.name,
    "platform_machine": platform.machine(),
    "platform_python_implementation": platform.python_implementation(),
    "platform_release": platform.release(),
    "platform_system": platform.system(),
    "platform_version": platform.version(),
    "python_full_version": PYTHON_VERSION,
    "python_implementation": platform.python_implementation(),
    "python_version": "{}.{}".format(*sys.version_info),
    "sys_platform": sys.platform,
}


def normalize_platform_uri(uri):
    """Rewrite an Ultralytics Platform web URL to its ul:// URI so it can be loaded directly as data or model.

    Args:
        uri (str | Path): Resource identifier, e.g. an Ultralytics Platform web URL ending in "/user/datasets/slug".

    Returns:
        (str | Path): "ul://user/datasets/slug" for Platform web URLs, otherwise the input unchanged.
    """
    s = str(uri)
    return f"ul://{s[len(PLATFORM_URL) + 1 :].strip('/')}" if s.lower().startswith(f"{PLATFORM_URL}/".lower()) else uri


def resolve_platform_uri(uri, hard=True):
    """Resolve ul:// URIs to signed URLs by authenticating with Ultralytics Platform.

    Formats:
        ul://username/datasets/slug  -> Returns signed URL to NDJSON file
        ul://username/project/model  -> Returns signed URL to .pt file

    Args:
        uri (str): Platform URI starting with "ul://".
        hard (bool): Whether to raise an error if resolution fails.

    Returns:
        (str | None): Signed URL on success, None if not found or the request fails and hard=False.

    Raises:
        ValueError: If the API key or URI is invalid.
        PermissionError: If access is denied.
        RuntimeError: If the resource is not ready or Platform returns another error.
        FileNotFoundError: If the resource is not found and hard=True.
        ConnectionError: If the request fails or Platform returns HTTP 408, 429, or 5xx, and hard=True.
    """
    from ultralytics import APIConnectionError, APIError, Platform
    from ultralytics.utils import SETTINGS

    parts = str(uri)[5:].split("/")
    if len(parts) != 3 or not all(parts):
        raise ValueError(f"Invalid Platform URI: {uri}. Use ul://user/datasets/name or ul://user/project/model")
    api_key = os.getenv("ULTRALYTICS_API_KEY") or SETTINGS.get("api_key")
    if not api_key:
        raise ValueError(f"ULTRALYTICS_API_KEY required for '{uri}'. Get a key at {PLATFORM_URL}/settings")

    import httpx2

    dataset = parts[1] == "datasets"
    try:
        with Platform(
            api_key=api_key,
            base_url=PLATFORM_URL,
            timeout=httpx2.Timeout(3600 if dataset else 90, connect=10),
            max_retries=4,
        ) as client:
            if dataset:
                return client.datasets.export(parts[0], parts[2])["downloadUrl"]
            files = client.models.files(*parts)["files"]
            if files:
                return files[0]["downloadUrl"]
    except APIConnectionError as error:
        if hard:
            raise ConnectionError(f"Failed to resolve {uri}: {error}") from error
        LOGGER.warning(f"Failed to resolve {uri}: {error}")
        return None
    except APIError as error:
        # APIError.body may contain a proxy page echoing credentials; show only bounded JSON errors.
        detail = str(error.json.get("error", "")).strip()[:500] if isinstance(error.json, dict) else ""
        if error.status_code == 401:
            raise ValueError(f"Invalid ULTRALYTICS_API_KEY for '{uri}'. {detail}") from None
        if error.status_code == 403:
            raise PermissionError(f"Access denied for '{uri}'. {detail}") from None
        if error.status_code in {408, 429} or error.status_code >= 500:
            message = f"Failed to resolve {uri} (HTTP {error.status_code}). {detail}"
            if hard:
                raise ConnectionError(message) from None
            LOGGER.warning(message)
            return None
        if error.status_code != 404:
            raise RuntimeError(f"Platform error for '{uri}' (HTTP {error.status_code}). {detail}") from None

    if hard:
        raise FileNotFoundError(f"No dataset or model weights found on Platform: {uri}")
    LOGGER.warning(f"No dataset or model weights found on Platform: {uri}")
    return None


def evaluate_marker(marker, extra=""):
    """Evaluate a PEP 508 environment marker against the current environment.

    Args:
        marker (str): Environment marker, e.g. "python_version >= '3.11' and platform_system != 'Darwin'".
        extra (str, optional): Name of the optional extra being evaluated.

    Returns:
        (bool): True if the marker applies to the current environment, False otherwise.
    """

    def compare(match):
        """Return ' 1 ' or ' 0 ' for a single comparison."""
        left, op, right = match.groups()
        a, b = (
            x[1:-1] if x[0] in "'\"" else extra if x == "extra" else MARKER_ENV[x.replace(".", "_")]
            for x in (left, right)
        )
        if "extra" in {left, right}:  # extra names are equal regardless of case and -_. separators
            a, b = (re.sub(r"[-_.]+", "-", x).lower() for x in (a, b))
        if op.endswith("in"):
            result = (a in b) == (op == "in")
        elif ("version" in left + right or "release" in left + right) and a[:1].isdigit() and b[:1].isdigit():
            result = check_version(a, f"{op}{b}")
        else:
            result = a != b if op == "!=" else "=" in op and a == b
        return f" {result:d} "

    def reduce(expression):
        """Return '1' if any 'or' group has only true comparisons, otherwise '0'."""
        return str(int(any(all(x.strip() == "1" for x in g.split("and")) for g in expression.split("or"))))

    operand = r"""('[^']*'|"[^"]*"|[\w.]+)"""
    marker = re.sub(rf"{operand}\s*([<>=!~]+|not\s+in\b|in\b)\s*{operand}", compare, marker)
    while "(" in marker:
        marker, n = re.subn(r"\(([^()]*)\)", lambda m: reduce(m[1]), marker)
        if not n:
            return False  # unbalanced parentheses
    return reduce(marker) == "1"


def parse_requirements(file_path=ROOT.parent / "requirements.txt", package="", extra=""):
    """Parse a requirements.txt file, ignoring lines that start with '#' and any text after '#'.

    Args:
        file_path (str | Path): Path to the requirements.txt file.
        package (str, optional): Installed Python package whose non-extra requirements that apply to the current
            environment are parsed instead of the requirements.txt file.
        extra (str, optional): Parse only the requirements of this optional extra of `package` instead.

    Returns:
        requirements (list[SimpleNamespace]): List of parsed requirements as SimpleNamespace objects with `name` and
            `specifier` attributes.

    Examples:
        >>> from ultralytics.utils.checks import parse_requirements
        >>> parse_requirements(package="ultralytics")
    """
    if package:
        requires = [
            x.partition(";")[0]
            for x in metadata.distribution(package).requires or ()  # None when no requirements are declared
            if ("extra == " in x) == bool(extra) and (";" not in x or evaluate_marker(x.partition(";")[2], extra))
        ]
    else:
        requires = Path(file_path).read_text().splitlines()

    requirements = []
    for line in requires:
        line = line.strip()
        if line and not line.startswith("#"):
            line = line.partition("#")[0].strip()  # ignore inline comments
            if match := re.match(r"([a-zA-Z0-9][a-zA-Z0-9-_.]*)\s*([<>!=~]+.*)?", line):
                requirements.append(SimpleNamespace(name=match[1], specifier=match[2].strip() if match[2] else ""))

    return requirements


def get_distribution_name(import_name: str) -> str:
    """Get the pip distribution name for a given import name (e.g., 'cv2' -> 'opencv-python-headless')."""
    for dist in metadata.distributions():
        top_level = (dist.read_text("top_level.txt") or "").split()
        if import_name in top_level:
            return dist.metadata["Name"]
    return import_name


@functools.lru_cache
def parse_version(version="0.0.0") -> tuple:
    """Convert a version string to a tuple of integers from its release segments, ignoring prefixes and suffixes.

    Not PEP 440: pre-release/dev/post/local suffixes are dropped, so '1.0rc1', '1.0.post1', and '1.0+cu118' all compare
    equal to '1.0'. Use the `packaging` library where exact pre-release ordering matters.

    Args:
        version (str): Version string, e.g. '2.0.1+cpu', '4.13.0.92', or 'v2.1'.

    Returns:
        (tuple): Tuple of integers representing the release segments, at least 3 long, e.g. (2, 0, 1), or (0, 0, 0) if
            parsing fails.
    """
    try:
        nums = [int(x) for x in re.search(r"\d+(?:\.\d+)*", version).group(0).split(".")]
        return tuple(nums + [0] * (3 - len(nums)))  # keep all release segments, ignore 'v' prefix and '+cu118'/'rc1'
    except Exception as e:
        LOGGER.warning(f"failure for parse_version({version}), returning (0, 0, 0): {e}")
        return 0, 0, 0


def is_ascii(s) -> bool:
    """Check if a string is composed of only ASCII characters.

    Args:
        s (str | list | tuple | dict): Input to be checked (all are converted to string for checking).

    Returns:
        (bool): True if the string is composed only of ASCII characters, False otherwise.
    """
    return str(s).isascii()


def check_imgsz(imgsz, stride=32, min_dim=1, max_dim=2, floor=0):
    """Verify image size is a multiple of the given stride in each dimension.

    If the image size is not a multiple of the stride, update it to the nearest multiple of the stride that is greater
    than or equal to the given floor value.

    Args:
        imgsz (int | list[int] | tuple[int, ...] | str): Image size, e.g. 640, [640, 480], '640', or '[640,480]'.
        stride (int | torch.Tensor): Stride value. For a tensor, its maximum is used.
        min_dim (int): Minimum number of dimensions. A single size is returned as an int if 1 or expanded to [sz, sz] if
            2.
        max_dim (int): Maximum number of dimensions. If 1, longer inputs are reduced to their maximum with a warning;
            otherwise, exceeding it raises a ValueError.
        floor (int): Minimum allowed value for image size.

    Returns:
        (list[int] | int): Updated image size.

    Raises:
        ValueError: If `imgsz` is an unparsable string, is negative, or has more than `max_dim` dimensions when
            `max_dim` != 1.
        TypeError: If `imgsz` is not an int, list, tuple, or str.
    """
    # Convert stride to integer if it is a tensor
    stride = int(stride.max() if isinstance(stride, torch.Tensor) else stride)

    # Parse string input before normalizing to list of ints
    if isinstance(imgsz, str):  # i.e. '640', '640,480', or '[640,640]'
        try:
            imgsz = ast.literal_eval(imgsz.strip())
        except (ValueError, SyntaxError):
            raise ValueError(
                f"'imgsz={imgsz}' is not a valid image size. "
                f"Valid imgsz values are int i.e. 'imgsz=640' or list i.e. 'imgsz=[640,640]'"
            ) from None
    if isinstance(imgsz, int):
        imgsz = [imgsz]
    elif isinstance(imgsz, (list, tuple)):
        imgsz = list(imgsz)
    else:
        raise TypeError(
            f"'imgsz={imgsz}' is of invalid type {type(imgsz).__name__}. "
            f"Valid imgsz types are int i.e. 'imgsz=640' or list i.e. 'imgsz=[640,640]'"
        )

    if min(imgsz, default=0) < 0:
        raise ValueError(f"'imgsz={imgsz}' is invalid, only training a model with boxes accepts 'imgsz=-1'.")

    # Apply max_dim
    if len(imgsz) > max_dim:
        msg = (
            "'train' and 'val' imgsz must be an integer, while 'predict' and 'export' imgsz may be a [h, w] list "
            "or an integer, i.e. 'yolo export imgsz=640,480' or 'yolo export imgsz=640'"
        )
        if max_dim != 1:
            raise ValueError(f"imgsz={imgsz} is not a valid image size. {msg}")
        LOGGER.warning(f"updating to 'imgsz={max(imgsz)}'. {msg}")
        imgsz = [max(imgsz)]
    # Make image size a multiple of the stride
    sz = [max(math.ceil(x / stride) * stride, floor, stride) for x in imgsz]  # at least one stride, i.e. imgsz=0

    # Print warning message if image size was updated
    if sz != imgsz:
        LOGGER.warning(f"imgsz={imgsz} must be multiple of max stride {stride}, updating to {sz}")

    # Add missing dimensions if necessary
    sz = [sz[0], sz[0]] if min_dim == 2 and len(sz) == 1 else sz[0] if min_dim == 1 and len(sz) == 1 else sz

    return sz


@functools.lru_cache
def check_uv():
    """Return the path to a working uv executable, or None if uv is unavailable."""
    uv = shutil.which("uv") or str(Path(sys.executable).with_name("uv.exe" if WINDOWS else "uv"))
    try:
        return uv if subprocess.run([uv, "-V"], capture_output=True, check=False).returncode == 0 else None
    except OSError:
        return None


def check_version(
    current: str = "0.0.0",
    required: str = "0.0.0",
    name: str = "version",
    hard: bool = False,
    verbose: bool = False,
    msg: str = "",
) -> bool:
    """Check current version against the required version or range.

    Args:
        current (str): Current version or package name to get version from.
        required (str): Required version or range (in pip-style format).
        name (str): Name to be used in warning message.
        hard (bool): If True, raise a ModuleNotFoundError if the requirement is not met.
        verbose (bool): If True, print warning message if requirement is not met.
        msg (str): Extra message to display if verbose.

    Returns:
        (bool): True if requirement is met, False otherwise.

    Examples:
        Check if current version is exactly 22.04
        >>> check_version(current="22.04", required="==22.04")

        Check if current version is greater than or equal to 22.04
        >>> check_version(current="22.10", required="22.04")  # assumes '>=' inequality if none passed

        Check if current version is less than or equal to 22.04
        >>> check_version(current="22.04", required="<=22.04")

        Check if current version is between 20.04 and 22.04 (both exclusive)
        >>> check_version(current="21.10", required=">20.04,<22.04")

    Notes:
        Never cache this function, e.g. with `functools.lru_cache`. Packages can be installed or updated while Python
        runs, such as from a notebook, and a cached result would keep reporting the old state.
    """
    if not current:  # if current is '' or None
        LOGGER.warning(f"invalid check_version({current}, {required}) requested, please check values.")
        return True
    elif not current[0].isdigit():  # current is package name rather than version string, i.e. current='ultralytics'
        try:
            name = current  # assigned package name to 'name' arg
            current = metadata.version(current)  # get version string from package name
        except metadata.PackageNotFoundError as e:
            if re.fullmatch(
                r"v\d+(\.\d+)*([-_.]?(a|b|c|rc|alpha|beta|pre|preview)[-_.]?\d*)?"
                r"([-_.]?(post|rev|r)[-_.]?\d*)?([-_.]?dev[-_.]?\d*)?(\+[\w.-]+)?",
                current,
                re.IGNORECASE,
            ):
                pass
            elif hard:
                raise ModuleNotFoundError(f"{current} package is required but not installed") from e
            else:
                return False

    if not required:  # if required is '' or None
        return True

    req, _, marker = required.partition(";")
    if marker and not evaluate_marker(marker):  # i.e. required='<2.4.0,>=1.8.0; sys_platform == "win32"'
        return True

    result = True
    c = parse_version(current)  # '1.2.3' -> (1, 2, 3)
    for r in req.strip(",").split(","):
        if not (r := r.strip()):
            continue
        op, version = re.match(r"([^0-9]*)([\d.]+)", r).groups()  # split '>=22.04' -> ('>=', '22.04')
        op = op.strip() or ">="  # assume >= if no op passed
        if r.endswith(".*"):
            vn = tuple(int(x) for x in version.rstrip(".").split("."))
            cn = (c + (0,) * (len(vn) - len(c)))[: len(vn)]
        else:
            v = parse_version(version)  # '1.2.3' -> (1, 2, 3)
            n = max(len(c), len(v))  # pad to equal length so 4-segment pins like '!=4.13.0.90' compare exactly
            cn, vn = c + (0,) * (n - len(c)), v + (0,) * (n - len(v))
        if (
            (op == "==" and cn != vn)
            or (op == "!=" and cn == vn)
            or (op in {">=", "~="} and not (cn >= vn))
            or (op == "<=" and not (cn <= vn))
            or (op == ">" and not (cn > vn))
            or (op == "<" and not (cn < vn))
        ):
            result = False
    if not result:
        warning = f"{name}{required} is required, but {name}=={current} is currently installed {msg}"
        if hard:
            raise ModuleNotFoundError(warning)  # assert version requirements met
        if verbose:
            LOGGER.warning(warning)
    return result


def check_latest_pypi_version(package_name="ultralytics"):
    """Return the latest version of a PyPI package without downloading or installing it.

    Args:
        package_name (str): The name of the package to find the latest version for.

    Returns:
        (str | None): The latest version of the package, or None if unavailable.
    """
    import requests  # scoped as slow import

    try:
        requests.packages.urllib3.disable_warnings()  # Disable the InsecureRequestWarning
        response = requests.get(f"https://pypi.org/pypi/{package_name}/json", timeout=3)
        if response.status_code == 200:
            return response.json()["info"]["version"]
    except Exception:
        return None


def check_pip_update_available():
    """Check if a new version of the ultralytics package is available on PyPI.

    Returns:
        (bool): True if an update is available, False otherwise.
    """
    if IS_PIP_PACKAGE and is_online():
        try:
            from ultralytics import __version__

            latest = check_latest_pypi_version()
            if latest and check_version(__version__, f"<{latest}"):  # check if current version is < latest version
                LOGGER.info(
                    f"New https://pypi.org/project/ultralytics/{latest} available 😃 "
                    f"Update with 'pip install -U ultralytics'"
                )
                return True
        except Exception:
            pass
    return False


FONT, FONT_UNICODE = "Arial.ttf", "Arial.Unicode.ttf"  # label fonts for Latin text and for all other scripts


@ThreadingLocked()
@functools.lru_cache
def check_font(font=FONT):
    """Find font locally or download to user's configuration directory if it does not already exist.

    Args:
        font (str): Path or name of font.

    Returns:
        (Path | str | None): Resolved font file path, or None if the font is not found locally and cannot be downloaded.
    """
    path = Path(font).expanduser()
    if path.is_file():
        return path.resolve()
    name = path.name
    file = USER_CONFIG_DIR / name
    if file.is_file():
        return file

    # Pillow searches by exact filename, but Arial Unicode MS ships under several names and cases.
    key = name.casefold()
    unicode_names = {
        FONT_UNICODE.casefold(),
        "arial unicode.ttf",
        "arial unicode ms.ttf",
        "arialuni.ttf",
        "arialunicodems.ttf",
    }
    if key == FONT.casefold() or key in unicode_names:
        names = {key} if key == FONT.casefold() else unicode_names
        home = Path(os.path.expanduser("~"))
        if MACOS:
            dirs = (Path("/System/Library/Fonts/Supplemental"), home / "Library/Fonts", Path("/Library/Fonts"))
        elif WINDOWS:
            local = Path(os.getenv("LOCALAPPDATA", home / "AppData/Local"))
            dirs = (local / "Microsoft/Windows/Fonts", Path(os.getenv("WINDIR", "C:/Windows")) / "Fonts")
        else:
            local = Path(os.getenv("XDG_DATA_HOME") or home / ".local/share")
            system = (os.getenv("XDG_DATA_DIRS") or "/usr/local/share:/usr/share").split(":")
            dirs = (home / ".fonts", local / "fonts", *(Path(d) / "fonts" for d in system if d))
            cached = home / ".config/Ultralytics" / name  # Reuse an existing cache when YOLO_CONFIG_DIR changes.
            if cached.is_file():
                return cached
        for directory in (USER_CONFIG_DIR, *dirs):
            for root, _, files in os.walk(directory):
                for filename in files:
                    if filename.casefold() in names and (Path(root) / filename).is_file():
                        return Path(root) / filename
                if directory == USER_CONFIG_DIR:
                    break
    else:
        from PIL import ImageFont

        with contextlib.suppress(OSError):
            return ImageFont.truetype(name, 10).path

    if is_online():
        with contextlib.suppress(ConnectionError):  # Optional fonts can fall back to Pillow's default.
            return downloads.safe_download(url=f"{ASSETS_URL}/{name}", file=file, retry=0)


def check_python(minimum: str = "3.8.0", hard: bool = True, verbose: bool = False) -> bool:
    """Check current python version against the required minimum version.

    Args:
        minimum (str): Required minimum version of python.
        hard (bool): If True, raise a ModuleNotFoundError if the requirement is not met.
        verbose (bool): If True, print warning message if requirement is not met.

    Returns:
        (bool): Whether the installed Python version meets the minimum constraints.
    """
    return check_version(PYTHON_VERSION, minimum, name="Python", hard=hard, verbose=verbose)


@TryExcept()
def check_apt_requirements(requirements):
    """Check if apt packages are installed and install missing ones.

    Args:
        requirements (list[str]): List of apt package names to check and install.
    """
    prefix = colorstr("red", "bold", "apt requirements:")
    # Check which packages are missing
    missing_packages = []
    for package in requirements:
        try:
            # Use dpkg -l to check if package is installed
            result = subprocess.run(["dpkg", "-l", package], capture_output=True, text=True, check=False)
            # Check if package is installed (look for "ii" status)
            if result.returncode != 0 or not any(
                line.startswith("ii") and package in line for line in result.stdout.splitlines()
            ):
                missing_packages.append(package)
        except Exception:
            # If check fails, assume package is not installed
            missing_packages.append(package)

    # Install missing packages if any
    if missing_packages:
        if not AUTOINSTALL:  # check environment variable
            LOGGER.warning(
                f"{prefix} Ultralytics requirement{'s' * (len(missing_packages) > 1)} {missing_packages} not found, "
                f"AutoUpdate disabled by YOLO_AUTOINSTALL=False. Install with 'apt install {' '.join(missing_packages)}'"
            )
            return
        LOGGER.info(
            f"{prefix} Ultralytics requirement{'s' * (len(missing_packages) > 1)} {missing_packages} not found, attempting AutoUpdate..."
        )
        # Optionally update package list first
        cmd = (["sudo"] if is_sudo_available() else []) + ["apt", "update"]
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)

        # Build and run the install command
        cmd = (["sudo"] if is_sudo_available() else []) + ["apt", "install", "-y"] + missing_packages
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)

        LOGGER.info(f"{prefix} AutoUpdate success ✅")
        LOGGER.warning(f"{prefix} {colorstr('bold', 'Restart runtime or rerun command for updates to take effect')}\n")


@TryExcept()
def check_requirements(requirements=ROOT.parent / "requirements.txt", exclude=(), install=True, cmds="", constrain=()):
    """Check if installed dependencies meet Ultralytics YOLO models requirements and attempt to auto-update if needed.

    Args:
        requirements (Path | str | list[str | tuple] | tuple[str]): Path object pointing to a requirements.txt file, a
            single package requirement as a string, a list of package requirements as strings, or a list containing
            strings and tuples of interchangeable packages.
        exclude (tuple): Tuple of package names to exclude from checking when `requirements` is a requirements.txt Path.
        install (bool): If True, attempt to auto-update packages that don't meet requirements.
        cmds (str): Additional commands to pass to the pip install command when auto-updating.
        constrain (tuple | list): Extra version constraints always appended to the install command even if already
            satisfied, preventing the resolver from upgrading those packages during install.

    Returns:
        (bool): True if all requirements are met or were successfully installed, False otherwise.

    Examples:
        >>> from pathlib import Path
        >>> from ultralytics.utils.checks import check_requirements

        Check a requirements.txt file
        >>> check_requirements(Path("path/to/requirements.txt"))

        Check a single package
        >>> check_requirements("ultralytics>=8.3.200", cmds="--index-url https://download.pytorch.org/whl/cpu")

        Check multiple packages
        >>> check_requirements(["numpy", "ultralytics"])

        Check with interchangeable packages
        >>> check_requirements([("onnxruntime", "onnxruntime-gpu"), "numpy"])
    """
    prefix = colorstr("red", "bold", "requirements:")

    if env_bool("ULTRALYTICS_SKIP_REQUIREMENTS_CHECKS"):
        LOGGER.info(f"{prefix} ULTRALYTICS_SKIP_REQUIREMENTS_CHECKS detected, skipping requirements check.")
        return True

    if isinstance(requirements, Path):  # requirements.txt file
        file = requirements.resolve()
        assert file.exists(), f"{prefix} {file} not found, check failed."
        requirements = [f"{x.name}{x.specifier}" for x in parse_requirements(file) if x.name not in exclude]
    elif isinstance(requirements, str):
        requirements = [requirements]

    pkgs = []
    for r in requirements:
        candidates = r if isinstance(r, (list, tuple)) else [r]
        satisfied = False

        for candidate in candidates:
            r_stripped = candidate.partition(" @ ")[0].rpartition("/")[-1].replace(".git", "")  # PEP 508 or git URL
            match = re.match(r"([a-zA-Z0-9-_.]+)(?:\[([^\]]*)\])?\s*([<>!=~]+.*)?", r_stripped)
            name, required = match[1], match[3].strip() if match[3] else ""
            try:
                if not check_version(metadata.version(name), required):
                    continue
                if all(
                    metadata.version(x.name)  # raises PackageNotFoundError while a requested extra is not installed
                    for extra in (match[2].split(",") if match[2] else ())
                    for x in parse_requirements(package=name, extra=extra.strip())
                ):
                    satisfied = True
                    break
            except (AssertionError, metadata.PackageNotFoundError):
                continue

        if not satisfied:
            pkg = candidates[0]
            if "git+" in pkg:  # strip version constraints from git URLs for pip
                url, sep, marker = pkg.partition(";")
                pkg = re.sub(r"[<>!=~]+.*$", "", url) + sep + marker
            pkgs.append(pkg)

    @Retry(times=2, delay=1)
    def attempt_install(packages, commands, uv):
        """Attempt package installation with uv if available, falling back to pip."""
        if uv:
            # Use --python to explicitly target current interpreter (venv or system)
            # This ensures correct installation when VIRTUAL_ENV env var isn't set
            return subprocess.check_output(
                [
                    uv,
                    "pip",
                    "install",
                    "--no-cache-dir",
                    "--python",
                    sys.executable,
                    *packages,
                    *shlex.split(commands),
                    "--index-strategy=unsafe-best-match",
                    "--break-system-packages",
                ],
                stderr=subprocess.STDOUT,
                text=True,
            )
        return subprocess.check_output(
            [sys.executable, "-m", "pip", "install", "--no-cache-dir", *packages, *shlex.split(commands)],
            stderr=subprocess.STDOUT,
            text=True,
        )

    if pkgs:
        packages = [*pkgs, *constrain]
        if install and AUTOINSTALL:  # check environment variable
            n = len(pkgs)  # number of packages updates
            LOGGER.info(f"{prefix} Ultralytics requirement{'s' * (n > 1)} {pkgs} not found, attempting AutoUpdate...")
            try:
                t = time.time()
                assert is_online(), "AutoUpdate skipped (offline)"
                LOGGER.info(attempt_install(packages, cmds, uv=check_uv()))
                dt = time.time() - t
                LOGGER.info(f"{prefix} AutoUpdate success ✅ {dt:.1f}s")
                LOGGER.warning(
                    f"{prefix} {colorstr('bold', 'Restart runtime or rerun command for updates to take effect')}\n"
                )
            except Exception as e:
                msg = f"{prefix} ❌ {e}"
                if hasattr(e, "output") and e.output:
                    msg += f"\n{e.output}"
                LOGGER.warning(msg)
                return False
        else:
            if install:  # AutoUpdate disabled by environment variable
                LOGGER.warning(
                    f"{prefix} Ultralytics requirement{'s' * (len(pkgs) > 1)} {pkgs} not found, AutoUpdate disabled by YOLO_AUTOINSTALL=False"
                )
            return False

    return True


def check_executorch_requirements():
    """Check and install ExecuTorch requirements."""
    # executorch>=1.5 no longer declares its torch floor and its runtime fails below torch 2.13 with "tensor does not
    # have a device", so cap it where pip can no longer pair the two itself
    executorch = "executorch" if check_version(TORCH_VERSION, "2.13.0") else "executorch<1.5"
    check_requirements(executorch, cmds=f"torch=={TORCH_VERSION.split('+')[0]}")


def check_coreai_requirements():
    """Check and install Core AI requirements, and select the Core AI framework of macOS 27+ for `coreai.runtime`.

    `coreai-core` 1.0.0 looks up its own distribution under the wrong name, treats PyPI installs as development builds,
    and loads the runtime it bundles instead, which fails on FP16 YOLO26 assets other than classification on macOS 27.3
    with `Unresolved symbol: MPSGraph` (apple/coreai-torch#172, #173). The variable is read when `coreai.runtime` is
    first imported.
    """
    check_requirements("coreai-torch>=0.4.3")
    if MACOS and int(MACOS_VERSION.split(".")[0]) >= 27 and "USE_LOCAL_COREAI" not in os.environ:
        os.environ.setdefault("USE_OS_COREAI", "1")


def check_tensorrt(min_version: str = "7.0.0"):
    """Check and install TensorRT requirements including platform-specific dependencies.

    An installed `tensorrt-cu{N}` or `tensorrt` distribution (as shipped in NVIDIA containers and JetPack) satisfies the
    check; otherwise `tensorrt-cu{N}` matching the PyTorch CUDA major version is installed.

    Args:
        min_version (str): Minimum supported TensorRT version (default: "7.0.0").
    """
    if LINUX:
        spec = f">={min_version},!=10.2.0"
        cuda = torch.version.cuda
        candidates = (f"tensorrt-cu{cuda.split('.')[0]}{spec}", f"tensorrt{spec}") if cuda else (f"tensorrt{spec}",)
        check_requirements([candidates])


def check_torchvision():
    """Warn if the installed torchvision does not match the installed torch release.

    Torch 1.x and 2.0-2.13 each pair with one torchvision release, 0.(minor + 1) and 0.(minor + 15) respectively.
    Torchvision 0.29 is ABI stable with torch 2.14, so torch>=2.14 accepts torchvision>=0.29. See
    https://github.com/pytorch/vision#installation.
    """
    major, minor = (int(x) for x in TORCH_VERSION.split(".")[:2])
    expected = {1: minor + 1, 2: min(minor + 15, 29)}.get(major)  # torchvision 0.x minor
    v_torchvision = int(TORCHVISION_VERSION.split(".")[1])
    if expected and v_torchvision != expected and (expected < 29 or v_torchvision < 29):
        LOGGER.warning(
            f"torchvision==0.{v_torchvision} is incompatible with torch=={major}.{minor}.\n"
            f"Run 'pip install torchvision==0.{expected}' to fix torchvision or "
            "'pip install -U torch torchvision' to update both.\n"
            "For a full compatibility table see https://github.com/pytorch/vision#installation"
        )


def check_paddle(version: str = "==3.0.0" if ARM64 else ">=3.0.0,<3.3.0", gpu: str = ">=3.0.0"):
    """Ensure a PaddlePaddle build is installed, installing the CPU build if none is.

    PaddlePaddle 3.x GPU builds are published only on PaddlePaddle's own package index, not PyPI, so an installed
    `paddlepaddle-gpu` is version-checked and never replaced by the CPU build, which ships the same `paddle` module. The
    default CPU range excludes 3.3+, whose oneDNN CPU inference fails, see
    https://github.com/PaddlePaddle/Paddle/issues/77340.

    Args:
        version (str): Required CPU `paddlepaddle` version, defaulting to the export and inference range.
        gpu (str): Required version of an installed `paddlepaddle-gpu` build.
    """
    if check_version("paddlepaddle-gpu", ""):
        check_version("paddlepaddle-gpu", gpu, hard=True, msg="(see https://www.paddlepaddle.org.cn/en/install)")
    else:
        check_requirements(f"paddlepaddle{version}")


def check_suffix(file="yolo26n.pt", suffix=".pt", msg=""):
    """Check file(s) for acceptable suffix.

    Args:
        file (str | list[str]): File or list of files to check.
        suffix (str | tuple): Acceptable suffix or tuple of suffixes.
        msg (str): Additional message to display in case of error.

    Raises:
        AssertionError: If a file has a suffix that is not acceptable.
    """
    if file and suffix:
        if isinstance(suffix, str):
            suffix = {suffix}
        for f in file if isinstance(file, (list, tuple)) else [file]:
            if s := Path(clean_url(f)).suffix.lower().strip():  # file suffix
                assert s in suffix, f"{msg}{f} acceptable suffix is {suffix}, not {s}"


def check_yolov5u_filename(file: str, verbose: bool = True) -> str:
    """Replace legacy YOLOv5 filenames with updated YOLOv5u filenames.

    Args:
        file (str): Filename to check and potentially update.
        verbose (bool): Whether to print information about the replacement.

    Returns:
        (str): Updated filename.
    """
    if "yolov3" in file or "yolov5" in file:
        if "u.yaml" in file:  # i.e. yolov5nu.yaml -> yolov5n.yaml, but not menu.yaml in a 'yolov5' folder
            file = re.sub(r"(yolov5[nsmlx]?(-p6|6)?|yolov3(-tiny|-spp)?)u\.yaml$", r"\1.yaml", file)
        elif file.endswith(".pt") and "u" not in file:
            original_file = file
            file = re.sub(r"(.*yolov5([nsmlx]))\.pt", "\\1u.pt", file)  # i.e. yolov5n.pt -> yolov5nu.pt
            file = re.sub(r"(.*yolov5([nsmlx])6)\.pt", "\\1u.pt", file)  # i.e. yolov5n6.pt -> yolov5n6u.pt
            file = re.sub(r"(.*yolov3(|-tiny|-spp))\.pt", "\\1u.pt", file)  # i.e. yolov3-spp.pt -> yolov3-sppu.pt
            if file != original_file and verbose:
                LOGGER.info(
                    f"PRO TIP 💡 Replace 'model={original_file}' with new 'model={file}'.\nYOLOv5 'u' models are "
                    f"trained with https://github.com/ultralytics/ultralytics and feature improved performance vs "
                    f"standard YOLOv5 models trained with https://github.com/ultralytics/yolov5."
                )
    return file


def check_model_file_from_stem(model: str = "yolo26n") -> str | Path:
    """Return a model filename from a valid model stem.

    Args:
        model (str): Model stem to check.

    Returns:
        (str | Path): Model filename with appropriate suffix.
    """
    path = Path(model)
    if not path.suffix and path.stem in downloads.GITHUB_ASSETS_STEMS:
        return path.with_suffix(".pt")  # add suffix, i.e. yolo26n -> yolo26n.pt
    return model


def check_file(file, suffix="", download=True, download_dir=".", hard=True):
    """Search/download file (if necessary), check suffix (if provided), and return path.

    Args:
        file (str | Path): File name or path, URL, Ultralytics Platform URI (ul://) or web URL, GCS path (gs://), or
            Hugging Face URI (hf://owner/repo/file) or web URL.
        suffix (str | tuple): Acceptable suffix or tuple of suffixes to validate against the file.
        download (bool): Whether to download the file if it doesn't exist locally.
        download_dir (str | Path): Directory to download the file to.
        hard (bool): Whether to raise an error if the file is not found or multiple files match.

    Returns:
        (str | list): Path to the file, or an empty list if not found and hard=False.

    Raises:
        FileNotFoundError: If the file is not found or multiple files match, and hard=True.
        ValueError: If an Ultralytics Platform or Hugging Face URI is incomplete or contains an unsafe path.
    """
    file = normalize_platform_uri(file)  # accept Platform web URLs (rewritten to ul://)
    check_suffix(file, suffix)  # optional
    file = os.path.expanduser(str(file).strip())  # convert to string, strip spaces and expand ~
    file = check_yolov5u_filename(file)  # yolov5n -> yolov5nu
    if (
        not file
        # os.path.exists over Path.exists: returns False instead of raising PermissionError under unreadable dirs
        or ("://" not in file and os.path.exists(file))  # '://' check required in Windows Python<3.10
        or file.lower().startswith("grpc://")
    ):  # file exists or gRPC Triton images
        return file
    elif download and file.lower().startswith(REMOTE_FILE_PREFIXES):  # download
        # Hugging Face page or download URL -> hf://owner/repo/file
        file = re.sub(r"(?i)^https://(?:huggingface|hf)\.co/([^/]+/[^/]+)/(?:blob|resolve)/main/", r"hf://\1/", file)
        url, folder = file, Path()  # warning: Pathlib turns :// -> :/
        if file.lower().startswith("gs://"):
            url = "https://storage.googleapis.com/" + file[5:]  # convert gs:// to public HTTPS URL
        elif file.lower().startswith("hf://"):  # many repositories use the same file names, so keep one folder for each
            url = re.sub(r"(?i)^hf://([^/]+/[^/]+)/(?=.*[^/.]$)", r"https://huggingface.co/\1/resolve/main/", file)
            folder = Path(clean_url(file)[5:]).parent
        elif file.lower().startswith("ul://"):  # ul://user/project/model -> user/project/model/filename.pt
            url = resolve_platform_uri(file, hard=hard)  # Convert to signed HTTPS URL
            if url is None:
                return []  # Not found, soft fail (consistent with file search behavior)
            folder = Path(file[5:])
        if url.lower().startswith("hf://") or folder.is_absolute() or ".." in folder.parts:
            raise ValueError(f"Invalid URI: {file}. Use ul://user/project/model or hf://owner/repo/file.pt")
        file = Path(download_dir) / folder / url2file(url)  # '%2F' to '/', split authentication query strings
        if file.exists():
            LOGGER.info(f"Found {clean_url(url)} locally at {file}")  # file already exists
        else:
            downloads.safe_download(url=url, file=file, unzip=False)
        return str(file)
    else:  # search
        files = glob.glob(str(ROOT / "**" / file), recursive=True) or glob.glob(str(ROOT.parent / file))  # find file
        if not files and hard:
            raise FileNotFoundError(f"'{file}' does not exist.{missing_path_hint(file)}")
        elif len(files) > 1 and hard:
            raise FileNotFoundError(f"Multiple files match '{file}', specify exact path: {files}")
        return files[0] if len(files) else []  # return file


def check_yaml(file, suffix=(".yaml", ".yml"), hard=True):
    """Search/download YAML file (if necessary) and return path, checking suffix.

    Args:
        file (str | Path): File name or path.
        suffix (tuple): Tuple of acceptable YAML file suffixes.
        hard (bool): Whether to raise an error if the file is not found or multiple files are found.

    Returns:
        (str | list): Path to the YAML file, or an empty list if not found and hard=False.
    """
    return check_file(file, suffix, hard=hard)


def check_data_portable(data) -> bool:
    """Check whether a recorded dataset resolves on this host: a bare name, a URL or a local file.

    Args:
        data (str | Path | dict | None): Dataset recorded in a checkpoint, e.g. 'coco8.yaml' or '/abs/path/data.yaml'.

    Returns:
        (bool): True if the dataset can be passed as `data=` here; False for dicts, empty values or paths recorded on
            another host or OS.
    """
    if not data or not isinstance(data, (str, Path)):  # absent, or a YOLOE multi-source training dict
        return False
    data = str(data)
    return "://" in data or not any(sep in data for sep in "/\\") or bool(check_file(data, hard=False))


def check_is_path_safe(basedir: Path | str, path: Path | str) -> bool:
    """Check if the resolved path is under the intended directory to prevent path traversal.

    Args:
        basedir (Path | str): The intended directory.
        path (Path | str): The path to check.

    Returns:
        (bool): True if the path exists and is under `basedir`, False otherwise.
    """
    base_dir_resolved = Path(basedir).resolve()
    path_resolved = Path(path).resolve()

    return path_resolved.exists() and path_resolved.parts[: len(base_dir_resolved.parts)] == base_dir_resolved.parts


@functools.lru_cache
def check_imshow(warn=False):
    """Check if environment supports image displays.

    Args:
        warn (bool): Whether to warn if environment doesn't support image displays.

    Returns:
        (bool): True if environment supports image displays, False otherwise.
    """
    try:
        if LINUX:
            assert not IS_JUPYTER
            assert "DISPLAY" in os.environ, "The DISPLAY environment variable isn't set."
        cv2.imshow("test", np.zeros((8, 8, 3), dtype=np.uint8))  # show a small 8-pixel image
        cv2.waitKey(1)
        cv2.destroyAllWindows()
        cv2.waitKey(1)
        return True
    except Exception as e:
        if warn:
            LOGGER.warning(f"Environment does not support cv2.imshow() or PIL Image.show()\n{e}")
        return False


def check_yolo(verbose=True, device=""):
    """Print a human-readable YOLO software and hardware summary.

    Args:
        verbose (bool): Whether to print verbose information.
        device (str | torch.device): Device to use for YOLO.
    """
    import psutil  # scoped as slow import

    from ultralytics.utils.torch_utils import select_device

    if IS_COLAB:
        shutil.rmtree("sample_data", ignore_errors=True)  # remove colab /sample_data directory

    if verbose:
        # System info
        gib = 1 << 30  # bytes per GiB
        ram = psutil.virtual_memory().total
        total, _used, free = shutil.disk_usage("/")
        s = f"({os.cpu_count()} CPUs, {ram / gib:.1f} GB RAM, {(total - free) / gib:.1f}/{total / gib:.1f} GB disk)"
        try:
            from IPython import display

            display.clear_output()  # clear display if notebook
        except ImportError:
            pass
    else:
        s = ""

    if GIT.is_repo:
        check_multiple_install()  # check conflicting installation if using local clone

    select_device(device=device, newline=False)
    LOGGER.info(f"Setup complete ✅ {s}")


def collect_system_info():
    """Collect and print relevant system information including OS, Python, RAM, CPU, and CUDA.

    Returns:
        (dict): Dictionary containing system information.
    """
    import psutil  # scoped as slow import

    from ultralytics.utils import ENVIRONMENT  # scope to avoid circular import
    from ultralytics.utils.torch_utils import get_cpu_info, get_gpu_info

    gib = 1 << 30  # bytes per GiB
    cuda = torch.cuda.is_available()
    check_yolo()
    total, _, free = shutil.disk_usage("/")

    info_dict = {
        "OS": platform.platform(),
        "Environment": ENVIRONMENT,
        "Python": PYTHON_VERSION,
        "Install": "git" if GIT.is_repo else "pip" if IS_PIP_PACKAGE else "other",
        "Path": str(ROOT),
        "RAM": f"{psutil.virtual_memory().total / gib:.2f} GB",
        "Disk": f"{(total - free) / gib:.1f}/{total / gib:.1f} GB",
        "CPU": get_cpu_info(),
        "CPU count": os.cpu_count(),
        "GPU": get_gpu_info(index=0) if cuda else None,
        "GPU count": torch.cuda.device_count() if cuda else None,
        "CUDA": torch.version.cuda if cuda else None,
    }
    LOGGER.info("\n" + "\n".join(f"{k:<23}{v}" for k, v in info_dict.items()) + "\n")

    package_info = {}
    for r in parse_requirements(package=get_distribution_name("ultralytics")):
        try:
            current = metadata.version(r.name)
            is_met = "✅ " if check_version(current, str(r.specifier), name=r.name) else "❌ "
        except metadata.PackageNotFoundError:
            current = "(not installed)"
            is_met = "❌ "
        package_info[r.name] = f"{is_met}{current}{r.specifier}"
        LOGGER.info(f"{r.name:<23}{package_info[r.name]}")

    info_dict["Package Info"] = package_info

    if is_github_action_running():
        github_info = {
            "RUNNER_OS": os.getenv("RUNNER_OS"),
            "GITHUB_EVENT_NAME": os.getenv("GITHUB_EVENT_NAME"),
            "GITHUB_WORKFLOW": os.getenv("GITHUB_WORKFLOW"),
            "GITHUB_ACTOR": os.getenv("GITHUB_ACTOR"),
            "GITHUB_REPOSITORY": os.getenv("GITHUB_REPOSITORY"),
            "GITHUB_REPOSITORY_OWNER": os.getenv("GITHUB_REPOSITORY_OWNER"),
        }
        LOGGER.info("\n" + "\n".join(f"{k}: {v}" for k, v in github_info.items()))
        info_dict["GitHub Info"] = github_info

    return info_dict


def check_amp(model):
    """Check the PyTorch Automatic Mixed Precision (AMP) functionality on a YOLO model's device.

    An untrained YOLO26n built from its YAML runs one FP32 forward pass in train mode on a random batch, and every
    Conv2d and Attention layer is recomputed under AMP from its own FP32 input. Comparing layer by layer keeps the
    tolerance independent of model depth and weights, so no pretrained weights are downloaded. If the checks fail, it
    means there are anomalies with AMP on the system that may cause NaN losses or zero-mAP results, so AMP will be
    disabled during training.

    Args:
        model (torch.nn.Module): A YOLO model instance, whose device is checked.

    Returns:
        (bool): Returns True if the AMP functionality works correctly on the model's device, else False.

    Examples:
        >>> from ultralytics import YOLO
        >>> from ultralytics.utils.checks import check_amp
        >>> model = YOLO("yolo26n.yaml").model.cuda()  # any model, only its device is used
        >>> check_amp(model)
    """
    from ultralytics.nn.modules import Attention
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils.torch_utils import autocast

    device = next(model.parameters()).device  # get model device
    prefix = colorstr("AMP: ")
    if device.type in {"cpu", "mps"}:
        return False  # AMP only used on accelerator devices
    elif device.type == "cuda":
        # GPUs that have issues with AMP
        pattern = re.compile(
            r"(nvidia|geforce|quadro|tesla).*?(1660|1650|1630|t400|t550|t600|t1000|t1200|t2000|k40m)", re.IGNORECASE
        )

        gpu = torch.cuda.get_device_name(device)
        if bool(pattern.search(gpu)):
            LOGGER.warning(
                f"{prefix}checks failed ❌. AMP training on {gpu} GPU may cause "
                f"NaN losses or zero-mAP results, so AMP will be disabled during training."
            )
            return False

    close = []  # per-layer agreement of AMP with FP32

    def compare_amp(layer, inputs, output):
        """Recompute a layer under AMP from its FP32 input and record whether it matches the FP32 output."""
        with autocast(enabled=True, device=device.type):
            y = layer.forward(inputs[0])  # forward() skips this layer's own hook
        close.append(bool((output - y.float()).norm() <= 0.05 * output.norm()))  # False for NaN or inf

    LOGGER.info(f"{prefix}running Automatic Mixed Precision (AMP) checks...")
    # Untrained models underflow FP16 in eval mode; train-mode BatchNorm keeps activations in range as in AMP training
    m = DetectionModel("yolo26n.yaml", verbose=False).to(device)  # built in train mode
    for layer in m.modules():
        if isinstance(layer, (torch.nn.Conv2d, Attention)):  # convolutions and attention matmuls
            layer.register_forward_hook(compare_amp)
    with torch.no_grad():
        m(torch.rand(8, 3, 256, 256, device=device))  # batch 8, as GTX 16xx AMP faults appeared only at batch >= 7
    if all(close):
        LOGGER.info(f"{prefix}checks passed ✅")
        return True
    LOGGER.error(
        f"{prefix}checks failed. Anomalies were detected with AMP on your system that may lead to "
        f"NaN losses or zero-mAP results, so AMP will be disabled during training."
    )
    return False


def check_multiple_install():
    """Check if there are multiple Ultralytics installations."""
    try:
        # Skip the script or working directory, where an egg-info from a local build is not an installation
        dist = next(metadata.distributions(name="ultralytics", path=sys.path[1:]), None)
        install_msg = (
            f"Install your local copy in editable mode with 'pip install -e {ROOT.parent}' to avoid "
            "issues. See https://docs.ultralytics.com/quickstart"
        )
        if dist is None:  # Package not pip-installed but locally imported
            LOGGER.warning(f"Ultralytics not found via pip but importing from: {ROOT}. {install_msg}")
            return
        direct_url = json.loads(dist.read_text("direct_url.json") or "{}")
        editable = direct_url.get("dir_info", {}).get("editable")
        location = url2pathname(urlparse(direct_url["url"]).path) if editable else dist.locate_file("")
        yolo_path = (Path(location) / "ultralytics").resolve()
        if not yolo_path.samefile(ROOT.resolve()):
            LOGGER.warning(
                f"Multiple Ultralytics installations detected. The `yolo` command uses: {yolo_path}, "
                f"but current session imports from: {ROOT}. This may cause version conflicts. {install_msg}"
            )
    except Exception:
        return


def print_args(args: dict | None = None, show_file=True, show_func=False):
    """Print function arguments (optional args dict).

    Args:
        args (dict, optional): Arguments to print.
        show_file (bool): Whether to show the file name.
        show_func (bool): Whether to show the function name.
    """

    def strip_auth(v):
        """Clean longer URLs by stripping potential authentication information."""
        return clean_url(v) if (isinstance(v, str) and v.startswith("http") and len(v) > 100) else v

    x = inspect.currentframe().f_back  # previous frame
    file, func = x.f_code.co_filename, x.f_code.co_name
    if args is None:  # get args automatically
        args, _, _, frm = inspect.getargvalues(x)
        args = {k: v for k, v in frm.items() if k in args}
    try:
        file = Path(file).resolve().relative_to(ROOT).with_suffix("")
    except ValueError:
        file = Path(file).stem
    s = (f"{file}: " if show_file else "") + (f"{func}: " if show_func else "")
    LOGGER.info(colorstr(s) + ", ".join(f"{k}={strip_auth(v)}" for k, v in sorted(args.items())))


def cuda_device_count() -> int:
    """Get the number of NVIDIA or AMD GPUs visible to PyTorch.

    Returns:
        (int): The number of GPUs available to PyTorch CUDA.
    """
    return torch.cuda.device_count()


def cuda_is_available() -> bool:
    """Check if CUDA is available in the environment.

    Returns:
        (bool): True if one or more NVIDIA or AMD GPUs are available, False otherwise.
    """
    return cuda_device_count() > 0


def rocm_is_available() -> bool:
    """Check if ROCm (AMD GPU) is available in the environment.

    Returns:
        (bool): True if running on Linux with ROCm/HIP-enabled PyTorch, False otherwise.
    """
    return sys.platform == "linux" and bool(torch.version.hip) and torch.cuda.is_available()


def is_rockchip():
    """Check if the current environment is running on a Rockchip SoC.

    Returns:
        (bool): True if running on a Rockchip SoC, False otherwise.
    """
    if LINUX and ARM64:
        try:
            with open("/proc/device-tree/compatible") as f:
                dev_str = f.read()
                *_, soc = dev_str.split(",")
            return soc.replace("\x00", "").split("-", 1)[0] in RKNN_CHIPS
        except OSError:
            return False
    return False


def is_intel():
    """Check if the system has Intel hardware (CPU or GPU).

    Returns:
        (bool): True if Intel hardware is detected, False otherwise.
    """
    from ultralytics.utils.torch_utils import get_cpu_info

    # Check CPU
    if "intel" in get_cpu_info().lower():
        return True

    # Check GPU via xpu-smi, skipping the ~15 ms spawn attempt when it is not installed
    if not shutil.which("xpu-smi"):
        return False
    try:
        result = subprocess.run(["xpu-smi", "discovery"], capture_output=True, text=True, timeout=5, check=False)
        return "intel" in result.stdout.lower()
    except Exception:  # broad clause to capture all Intel GPU exception types
        return False


def is_sudo_available() -> bool:
    """Check if the sudo command is available in the environment.

    Returns:
        (bool): True if the sudo command is available, False otherwise.
    """
    if WINDOWS:
        return False
    return shutil.which("sudo") is not None


# Run checks and define constants
check_python("3.8", hard=False, verbose=True)  # check python version
check_torchvision()  # check torch-torchvision compatibility

# Define constants
IS_PYTHON_3_8 = PYTHON_VERSION.startswith("3.8")
IS_PYTHON_3_12 = PYTHON_VERSION.startswith("3.12")

IS_PYTHON_MINIMUM_3_10 = check_python("3.10", hard=False)
IS_PYTHON_MINIMUM_3_11 = check_python("3.11", hard=False)
IS_PYTHON_MINIMUM_3_13 = check_python("3.13", hard=False)

ONNXRUNTIME_BUILDS = "onnxruntime", "onnxruntime-gpu", "onnxruntime-qnn", "onnxruntime-vitisai", "onnxruntime-windowsml"
# PyPI onnxruntime-gpu 1.27+ is CUDA 13 only, so cap CUDA 12 torch (no aarch64 wheels before 1.27, so not ARM64)
ONNXRUNTIME_CUDA = f"onnxruntime-gpu[cuda]{'<1.27' * (not ARM64 and str(torch.version.cuda)[:3] == '12.')}"
