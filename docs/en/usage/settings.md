---
title: Ultralytics Settings and Configuration
comments: true
description: View, change, and reset persistent Ultralytics settings such as the datasets, weights, and runs directories, the Platform API key, and experiment-logger toggles, or keep them separate per project.
keywords: Ultralytics settings, settings.json location, YOLO_CONFIG_DIR, SettingsManager, yolo settings, runs_dir, datasets_dir, weights_dir, experiment tracking, YOLO configuration
---

# Ultralytics Settings

Ultralytics stores persistent, per-machine settings in a JSON file in the user configuration directory and exposes them through the `settings` object in Python and the `yolo settings` command. They control where datasets, weights, and runs are stored, the [Ultralytics Platform](https://platform.ultralytics.com) API key, and which [experiment trackers](https://www.ultralytics.com/glossary/experiment-tracking) are enabled. Per-run arguments such as `imgsz` and `epochs` are documented on the [Configuration](cfg.md) page instead.

!!! example "View, update, and reset settings"

    === "Python"

        ```python
        from ultralytics import settings

        print(settings)  # view all settings
        value = settings["runs_dir"]  # read one setting
        settings.update({"runs_dir": "/path/to/runs", "tensorboard": False})  # update one or more settings
        settings.reset()  # restore defaults
        ```

    === "CLI"

        ```bash
        yolo settings                                            # view all settings
        yolo settings runs_dir='/path/to/runs' tensorboard=False # update one or more settings
        yolo settings reset                                      # restore defaults
        ```

The settings file is `settings.json` in `~/.config/Ultralytics` on Linux (or `$XDG_CONFIG_HOME/Ultralytics` if that variable is set), `~/Library/Application Support/Ultralytics` on macOS, and `%USERPROFILE%\AppData\Roaming\Ultralytics` on Windows. All projects and virtual environments of a user share it. To store it elsewhere, set the `YOLO_CONFIG_DIR` environment variable before you start Python or run `yolo`. For example, this command gives the active virtual environment its own settings, saved to `$VIRTUAL_ENV/Ultralytics/settings.json`:

```bash
export YOLO_CONFIG_DIR="$VIRTUAL_ENV"
```

The new location starts with the default settings, so repeat any changes you made before, such as `sync=False`. `export` lasts only for the current shell, and a new terminal uses the shared file again unless you set the variable there too.

!!! note "Analytics and automatic installation are on by default"

    - **`sync`** sends anonymized analytics and crash reports to Ultralytics. Run `yolo settings sync=False` to turn it off. See [Privacy](../help/privacy.md) for what is collected.
    - **`YOLO_AUTOINSTALL`** is an environment variable, not a setting. When a feature needs a package that is missing, Ultralytics installs it into your environment. Set `YOLO_AUTOINSTALL=False` before you start Python or run `yolo` to turn this off, then install the packages yourself.

If `settings.json` can't be read, for example because a Windows path contains single backslashes, Ultralytics 8.4.267 and later leave the file unchanged and use the default settings in memory with `sync` off. Changes are not saved in this state. The error names the file and, for invalid JSON, the line and column: fix the file and start a new Python session, or run `yolo settings reset` to replace the file with the defaults.

## Settings Reference

| Name               | Example Value         | Data Type | Description                                                                                                                                                           |
| ------------------ | --------------------- | --------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `settings_version` | `'0.0.8'`             | `str`     | Settings schema version, distinct from the `ultralytics` package version                                                                                              |
| `datasets_dir`     | `'/path/to/datasets'` | `str`     | Directory where datasets are stored                                                                                                                                   |
| `weights_dir`      | `'/path/to/weights'`  | `str`     | Download directory for URL, [Hugging Face](../integrations/hugging-face.md) (`hf://`), and Platform (`ul://`) model weights, and fallback lookup for bare model names |
| `runs_dir`         | `'/path/to/runs'`     | `str`     | Directory where experiment runs are stored                                                                                                                            |
| `uuid`             | `'a1b2c3d4'`          | `str`     | Anonymized machine identifier (SHA-256 hash) used for analytics                                                                                                       |
| `sync`             | `True`                | `bool`    | Send anonymized analytics and crash reports to Ultralytics, see [Privacy](../help/privacy.md)                                                                         |
| `api_key`          | `''`                  | `str`     | Ultralytics Platform [API key](../platform/account/api-keys.md)                                                                                                       |
| `openai_api_key`   | `''`                  | `str`     | Unused legacy setting. For [LLM models](../models/llm.md), set the `OPENAI_API_KEY` environment variable.                                                             |
| `clearml`          | `True`                | `bool`    | Enable [ClearML](../integrations/clearml.md) logging                                                                                                                  |
| `comet`            | `True`                | `bool`    | Enable [Comet ML](../integrations/comet.md) experiment tracking                                                                                                       |
| `dvc`              | `True`                | `bool`    | Enable [DVC](../integrations/dvc.md) experiment tracking                                                                                                              |
| `mlflow`           | `True`                | `bool`    | Enable [MLflow](../integrations/mlflow.md) experiment tracking                                                                                                        |
| `raytune`          | `True`                | `bool`    | Enable [Ray Tune](../integrations/ray-tune.md) [hyperparameter tuning](https://www.ultralytics.com/glossary/hyperparameter-tuning) reporting                          |
| `tensorboard`      | `False`               | `bool`    | Enable [TensorBoard](../integrations/tensorboard.md) logging                                                                                                          |
| `wandb`            | `False`               | `bool`    | Enable [Weights & Biases](../integrations/weights-biases.md) logging                                                                                                  |
| `vscode_msg`       | `True`                | `bool`    | Show a prompt to install the [Ultralytics-Snippets](../integrations/vscode.md) extension when a VS Code terminal is detected                                          |
| `openvino_msg`     | `True`                | `bool`    | On Intel CPUs, show a tip suggesting [OpenVINO](../integrations/openvino.md) export for faster inference                                                              |

A bare model name such as `YOLO("yolo26n.pt")` loads from the current working directory, then from `weights_dir`; if neither has it, the weights download to the current working directory. To download them into `weights_dir` instead, pass the full path, e.g. `YOLO(Path(settings["weights_dir"]) / "yolo26n.pt")`.

## Keep Settings Separate per Project

By default, all your projects and virtual environments share one `settings.json`, so a folder set in one project also applies in the others. The file is in this folder:

| Operating system | Default folder                                                                     |
| ---------------- | ---------------------------------------------------------------------------------- |
| Linux            | `~/.config/Ultralytics`, or `$XDG_CONFIG_HOME/Ultralytics` if that variable is set |
| macOS            | `~/Library/Application Support/Ultralytics`                                        |
| Windows          | `%USERPROFILE%\AppData\Roaming\Ultralytics`                                        |

To give a project its own file, set the `YOLO_CONFIG_DIR` environment variable from the project folder, in every new shell, before you run `yolo` or import Ultralytics. The last command prints the path in use, which ends in `.yolo/Ultralytics/settings.json`:

!!! example "Use one settings file per project"

    === "Linux and macOS"

        ```bash
        export YOLO_CONFIG_DIR="$PWD/.yolo"
        yolo settings runs_dir=runs weights_dir=weights
        python -c "from ultralytics.utils import SETTINGS_FILE; print(SETTINGS_FILE)"
        ```

    === "Windows PowerShell"

        ```powershell
        $Env:YOLO_CONFIG_DIR = "$PWD\.yolo"
        yolo settings runs_dir=runs weights_dir=weights
        python -c "from ultralytics.utils import SETTINGS_FILE; print(SETTINGS_FILE)"
        ```

Relative folders such as `runs` are created in the directory you run from. A new file starts with the default settings, so set `datasets_dir` and `api_key` again if you use them, and keep `.yolo` out of version control because the file can hold your API key.
