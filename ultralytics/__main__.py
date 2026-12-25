# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Run the `yolo` command as `python -m ultralytics`."""

import sys

if __name__ == "__main__":
    sys.argv[0] = "yolo"  # before the import, as crash reports and saved predictions both need this name
    from ultralytics.cfg import entrypoint

    entrypoint()
