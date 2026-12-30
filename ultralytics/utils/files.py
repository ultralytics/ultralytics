# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import contextlib
import glob
import importlib.util
import os
import shutil
import struct
import sys
import tempfile
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path


class WorkingDirectory(contextlib.ContextDecorator):
    """A context manager and decorator for temporarily changing the working directory.

    This class allows for the temporary change of the working directory using a context manager or decorator. It ensures
    that the original working directory is restored after the context or decorated function completes.

    Attributes:
        dir (Path | str): The new directory to switch to.
        cwd (Path): The original current working directory before the switch.

    Methods:
        __enter__: Changes the current directory to the specified directory.
        __exit__: Restores the original working directory on context exit.

    Examples:
        Using as a context manager:
        >>> with WorkingDirectory("/path/to/new/dir"):
        ...     # Perform operations in the new directory
        ...     pass

        Using as a decorator:
        >>> @WorkingDirectory("/path/to/new/dir")
        ... def some_function():
        ...     # Perform operations in the new directory
        ...     pass
    """

    def __init__(self, new_dir: str | Path):
        """Initialize the WorkingDirectory context manager with the target directory."""
        self.dir = new_dir  # new dir
        self.cwd = Path.cwd().resolve()  # current dir

    def __enter__(self):
        """Change the current working directory to the specified directory upon entering the context."""
        os.chdir(self.dir)

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Restore the original working directory when exiting the context."""
        os.chdir(self.cwd)


@contextmanager
def spaces_in_path(path: str | Path):
    """Context manager to handle paths with spaces in their names.

    If a path contains spaces, it replaces them with underscores, copies the file/directory to the new path, executes
    the context code block, then copies the file/directory back to its original location.

    Args:
        path (str | Path): The original path that may contain spaces.

    Yields:
        (Path | str): Temporary path with any spaces replaced by underscores.

    Examples:
        >>> with spaces_in_path("/path/with spaces") as new_path:
        ...     # Your code here
        ...     pass
    """
    # If path has spaces, replace them with underscores
    if " " in str(path):
        string = isinstance(path, str)  # input type
        path = Path(path)

        # Create a temporary directory and construct the new path
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir) / path.name.replace(" ", "_")

            # Copy file/directory
            if path.is_dir():
                shutil.copytree(path, tmp_path)
            elif path.is_file():
                tmp_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, tmp_path)

            try:
                # Yield the temporary path
                yield str(tmp_path) if string else tmp_path

            finally:
                # Copy file/directory back
                if tmp_path.is_dir():
                    shutil.copytree(tmp_path, path, dirs_exist_ok=True)
                elif tmp_path.is_file():
                    shutil.copy2(tmp_path, path)  # Copy back the file

    else:
        # If there are no spaces, just yield the original path
        yield path


def increment_path(path: str | Path, exist_ok: bool = False, sep: str = "-", mkdir: bool = False) -> Path:
    """Increment a file or directory path, i.e., runs/exp --> runs/exp{sep}2, runs/exp{sep}3, ... etc.

    If the path exists and `exist_ok` is not True, the path will be incremented by appending `sep` and a number to the
    end of the path. If the path is a file, the number is inserted before the file extension. If the path is a
    directory, `sep` and the number are appended directly to the end of the path.

    Args:
        path (str | Path): Path to increment.
        exist_ok (bool, optional): If True, the path will not be incremented and returned as-is.
        sep (str, optional): Separator to use between the path and the incrementation number.
        mkdir (bool, optional): Create a directory at the returned path. Parallel calls never get the same one unless
            `exist_ok` is True.

    Returns:
        (Path): Incremented path.

    Examples:
        Increment a directory path:
        >>> import tempfile
        >>> from pathlib import Path
        >>> from ultralytics.utils.files import increment_path
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     exp = Path(tmp) / "exp"
        ...     exp.mkdir()
        ...     increment_path(exp).name
        'exp-2'

        Increment a file path:
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     results = Path(tmp) / "results.txt"
        ...     results.touch()
        ...     increment_path(results).name
        'results-2.txt'
    """
    path = start = Path(path)  # os-agnostic
    if path.exists() and not exist_ok:
        path, suffix = (path.with_suffix(""), path.suffix) if path.is_file() else (path, "")

        n = 2
        while os.path.exists(p := f"{path}{sep}{n}{suffix}"):  # increment path
            n += 1
        path = Path(p)

    if mkdir:
        try:
            # make directory, or the missing target of a dangling link
            (path.resolve() if os.path.lexists(path) else path).mkdir(parents=True, exist_ok=exist_ok)
        except FileExistsError:
            if exist_ok or not path.exists():  # a file is in the way
                raise
            return increment_path(start, sep=sep, mkdir=True)  # a parallel run took this path first

    return path


def missing_path_hint(path) -> str:
    """Return a hint naming the first missing part of a path with a close match, or what an existing directory holds."""
    from difflib import get_close_matches

    path = Path(path).absolute()
    if os.path.isdir(path) and os.access(path, os.R_OK):  # exists, but lacks what the caller looked for
        names = sorted(n for n in os.listdir(path) if not n.startswith("."))  # hidden files (.DS_Store) are not labels
        return f" It holds {len(names)} item{'s' * (len(names) != 1)}, e.g. '{names[0]}'." if names else " It is empty."
    parent = next((p for p in path.parents if os.path.isdir(p)), None)  # os.path: False, not an error, if unreadable
    if os.path.exists(path) or parent is None or not os.access(parent, os.R_OK):
        return ""
    name = path.relative_to(parent).parts[0]
    match = get_close_matches(name, os.listdir(parent), n=1)
    return f" '{parent}' exists but has no '{name}'" + (f", did you mean '{match[0]}'?" if match else ".")


def file_age(path: str | Path = __file__) -> int:
    """Return days since the last modification of the specified file."""
    dt = datetime.now().astimezone() - datetime.fromtimestamp(Path(path).stat().st_mtime).astimezone()  # delta
    return dt.days  # + dt.seconds / 86400  # fractional days


def file_date(path: str | Path = __file__) -> str:
    """Return the file modification date in 'YYYY-M-D' format."""
    t = datetime.fromtimestamp(Path(path).stat().st_mtime).astimezone()
    return f"{t.year}-{t.month}-{t.day}"


def file_size(path: str | Path | None) -> float:
    """Return the size of a file or directory in mebibytes (MiB), or 0.0 if the path is None or missing."""
    if isinstance(path, (str, Path)):
        mb = 1 << 20  # bytes to MiB (1024 ** 2)
        path = Path(path)
        if path.is_file():
            return path.stat().st_size / mb
        elif path.is_dir():
            return sum(f.stat().st_size for f in path.glob("**/*") if f.is_file()) / mb
    return 0.0


def import_execstack(name: str, *patterns: str):
    """Import ``name``, clearing the unused executable-stack flag that glibc>=2.41 refuses on its shared objects.

    Args:
        name (str): Module to import.
        *patterns (str): Glob patterns of the module's shared objects, relative to site-packages.

    Returns:
        (module): The imported module.
    """
    try:
        return importlib.import_module(name)
    except ImportError as e:
        if "cannot enable executable stack" not in str(e):
            raise
    for file in (f for p in patterns for f in Path(importlib.util.find_spec(name).origin).parents[1].glob(p)):
        with open(file, "r+b") as f:  # clear PF_X on PT_GNU_STACK, like `patchelf --clear-execstack`
            h = f.read(64)
            (phoff,), (phentsize, phnum) = struct.unpack_from("<Q", h, 32), struct.unpack_from("<HH", h, 54)
            for i in range(phnum):
                f.seek(phoff + i * phentsize)
                p_type, p_flags = struct.unpack("<II", f.read(8))
                if p_type == 0x6474E551 and p_flags & 1:
                    f.seek(-4, 1)
                    f.write(struct.pack("<I", p_flags & ~1))
    for m in [m for m in sys.modules if m.startswith(f"{name}.")]:  # partial submodules of the failed import
        del sys.modules[m]
    return importlib.import_module(name)


def get_latest_run(search_dir: str = ".") -> str:
    """Return the path to the most recent 'last*.pt' file under a directory for resuming training, or '' if none."""
    last_list = glob.glob(f"{search_dir}/**/last*.pt", recursive=True)
    return max(last_list, key=os.path.getmtime) if last_list else ""


def update_models(model_names: tuple = ("yolo26n.pt",), source_dir: Path = Path("."), update_names: bool = False):
    """Convert specified YOLO models to FP16 and re-save them in an 'updated_models' subdirectory.

    Args:
        model_names (tuple, optional): Model filenames to update.
        source_dir (Path, optional): Directory containing models and target subdirectory.
        update_names (bool, optional): Replace model class names with the COCO names from 'coco8.yaml'.

    Examples:
        Update specified YOLO models and save them in 'updated_models' subdirectory:
        >>> from pathlib import Path
        >>> from ultralytics.utils.files import update_models
        >>> model_names = ("yolo26n.pt", "yolo11s.pt")
        >>> update_models(model_names, source_dir=Path("/models"), update_names=True)
    """
    from ultralytics import YOLO
    from ultralytics.nn.autobackend import default_class_names
    from ultralytics.utils import LOGGER

    target_dir = source_dir / "updated_models"
    target_dir.mkdir(parents=True, exist_ok=True)  # Ensure target directory exists

    for model_name in model_names:
        model_path = source_dir / model_name
        LOGGER.info(f"Loading model from {model_path}")

        # Load model
        model = YOLO(model_path)
        model.half()
        if update_names:  # update model names from a dataset YAML
            model.model.names = default_class_names("coco8.yaml")

        # Define new save path
        save_path = target_dir / model_name

        # Save model using model.save()
        LOGGER.info(f"Re-saving {model_name} model to {save_path}")
        model.save(save_path)
