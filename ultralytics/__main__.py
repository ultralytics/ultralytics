# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Run the `yolo` command as `python -m ultralytics`."""

import sys

from ultralytics.cfg import entrypoint

if __name__ == "__main__":
    sys.argv[0] = "yolo"  # predict saves its results only for this name
    entrypoint()
