---
title: Python Package Privacy & Data Collection
description: Learn what anonymized usage data and crash reports the Ultralytics Python package collects, how they are used, and how to opt out with sync=False.
keywords: Ultralytics, data collection, YOLO, Python package, Google Analytics, Sentry, privacy, anonymized data, user control, crash reporting
---

# Data Collection for Ultralytics Python Package

## Overview

[Ultralytics](https://www.ultralytics.com) continuously improves the user experience and capabilities of our Python package, including the YOLO models we develop. To do this, we gather anonymized usage statistics and crash reports that help us identify opportunities for improvement and keep our software reliable. This transparency document outlines what data we collect, its purpose, and the choice you have regarding this data collection.

## Anonymized Google Analytics

[Google Analytics](https://developers.google.com/analytics) is a web analytics service offered by Google that tracks and reports website traffic. It allows us to collect data about how our Python package is used, which is crucial for making informed decisions about design and functionality.

### What We Collect

An event is recorded when a training run ends, a standalone validation starts, a prediction or tracking run ends, or an export starts. Events are sent to Google Analytics over HTTPS, at most once every 30 seconds. Nothing is sent when `sync=False`, when you are offline, or when running under pytest or GitHub Actions.

Values that are unavailable or do not apply to a run are left out. Model and dataset names are sent as written, so a descriptive name such as `customer-x.pt` is included in the event. The `arch` field contains the lowercase name of the YAML file the model was built from, without its path or extension. This name is stored in the model, so renaming the `.pt` file does not change it.

**Every event** includes:

| Field                  | Data sent                                                                                                                               |
| ---------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| `client_id`            | Installation ID, a SHA-256 hash of the MAC address and hostname. It is saved as `uuid` in your settings and stays the same between runs |
| `session_id`           | Random number generated for each Python process                                                                                         |
| `engagement_time_msec` | Constant value of `1000`                                                                                                                |
| Event name             | Mode: `train`, `val`, `predict`, `export`, or `track`                                                                                   |
| `task`                 | Task, such as `detect`                                                                                                                  |
| `model`                | Model filename without its folder path, such as `yolo26n.pt`                                                                            |
| `device`               | Device used, such as `cpu` or `cuda:0`                                                                                                  |
| `cli`                  | Whether the run was started with the `yolo` command                                                                                     |
| `install`              | Install method: `git`, `pip`, or `other`                                                                                                |
| `version`              | Ultralytics version                                                                                                                     |
| `python`               | Python major and minor version                                                                                                          |
| `torch`                | PyTorch version                                                                                                                         |
| `CPU`                  | CPU model name                                                                                                                          |
| `env`                  | `Colab`, `Kaggle`, `Docker`, or the operating system name                                                                               |

**Training events** also include:

| Field         | Data sent                                                                                                                     |
| ------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `data`        | Dataset file or folder name, without its path or extension                                                                    |
| `n`           | Number of images in the training split                                                                                        |
| `imgsz`       | Training image size                                                                                                           |
| `epochs_done` | Epochs completed in this session                                                                                              |
| `batch`       | Batch size                                                                                                                    |
| `hours`       | Training duration                                                                                                             |
| `fitness`     | Best model fitness, a score computed from the validation metrics                                                              |
| `optimizer`   | Optimizer name                                                                                                                |
| `lr0`         | Lowest initial learning rate used by the optimizer                                                                            |
| `flags`       | Which of these were active: `pretrained`, `cos_lr`, `amp`, `rect`, `multi_scale`, `freeze`, `dropout`, `early_stop`, `resume` |
| `arch`        | Model architecture, such as `yolo26n`                                                                                         |
| `ngpu`        | Number of GPUs, when more than one is used                                                                                    |
| `GPU`         | GPU model name                                                                                                                |

**Prediction and tracking events** also include:

| Field                                             | Data sent                                                   |
| ------------------------------------------------- | ----------------------------------------------------------- |
| `n`                                               | Number of images or frames processed                        |
| `pixels`                                          | Average number of pixels per image at inference size        |
| `preprocess_ms`, `inference_ms`, `postprocess_ms` | Average time per image for each stage                       |
| `batch`                                           | Batch size                                                  |
| `format`                                          | Model format, such as `pt` or `onnx`                        |
| `nc`                                              | Number of classes, without their names                      |
| `flags`                                           | Which of these were active: `compile`, `end2end`, `augment` |
| `arch`                                            | Model architecture, such as `yolo26n`                       |
| `quantize`                                        | Model precision                                             |
| `GPU`                                             | GPU model name                                              |
| `provider`                                        | ONNX Runtime provider or OpenVINO device                    |

**Export events** also include `format`, the export format. Validation events have no additional fields.

For more information about Google Analytics and [data privacy](https://www.ultralytics.com/glossary/data-privacy), visit [Google Analytics Privacy](https://support.google.com/analytics/answer/6004245).

### How We Use This Data

- **Feature Improvement**: Insights from usage metrics guide us in enhancing user satisfaction and interface design.
- **Optimization**: Performance data assist us in fine-tuning our models for better efficiency and speed across diverse hardware and software configurations.
- **Trend Analysis**: By studying usage trends, we can predict and respond to the evolving needs of our community.

### Privacy Considerations

We take several measures to ensure the privacy and security of the data you entrust to us:

- **Anonymization**: We configure Google Analytics to anonymize the data collected, which means no personally identifiable information (PII) is gathered. You can use our services with the assurance that your personal details remain private.
- **Aggregation**: Data is analyzed only in aggregate form. This practice ensures that patterns can be observed without revealing any individual user's activity.
- **No Image Data Collection**: Ultralytics does not collect, process, or view any training or inference images.

## Sentry Crash Reporting

[Sentry](https://sentry.io/welcome/) is an error-tracking service that helps developers identify, diagnose, and resolve issues in real time. Within our package, Sentry crash reports help us improve the stability of our software.

!!! note

    Crash reporting via Sentry is activated only if the `sentry-sdk` Python package is pre-installed on your system. This package isn't included in the `ultralytics` prerequisites and won't be installed automatically by Ultralytics.

### What We Collect

Crash reports are sent only when the `sentry-sdk` package is already installed, `sync=True` in your settings, Ultralytics is installed from pip (not a git clone), and the crash occurs in a `yolo` CLI command. They are not sent when you are offline, or when running under pytest or GitHub Actions. With `sentry-sdk` 2, an error that Ultralytics logs also sends a report, even if the command does not crash. A report may include:

- **Error Messages and Stack Traces**: The exception or logged error message, and for exceptions the stack trace with file paths, function names, line numbers, and the lines of source code around each call.
- **Recent Activity**: Commands run by Ultralytics and web requests, including their URLs, made before the error. With `sentry-sdk` 2, this also includes recent log messages, which can contain your run settings, dataset names, and file paths.
- **Runtime Context**: The time of the error, the Ultralytics, Python, and `sentry-sdk` versions, operating system/environment, whether the run is on RunPod, install method, an anonymized installation ID, the `yolo` executable path, the machine hostname, and installed Python package versions.

To learn more about how Sentry handles data, please visit [Sentry's Privacy Policy](https://sentry.io/privacy/).

### How We Use This Data

- **Debugging**: Analyzing crash logs and error messages enables us to swiftly identify and correct software bugs.
- **Stability Metrics**: By constantly monitoring for crashes, we aim to improve the stability and reliability of our package.

### Privacy Considerations

- **Excluded Data**: Local variables and the command-line options list are not included, but options can still appear in recent log messages. Exceptions from keyboard interrupts, missing files, and running out of memory are not reported. Error messages, stack traces, and recent activity can contain file paths from your system.
- **Controlled Collection**: Crash reporting is disabled whenever `sync=False`.

## Disabling Data Collection

We believe in providing our users with full control over their data. By default, our package is configured to collect analytics and crash reports to help improve the experience for all users. However, we respect that some users may prefer to opt out of this data collection.

To opt out of sending analytics and crash reports, you can simply set `sync=False` in your YOLO settings. This ensures that no data is transmitted from your machine to our analytics tools. If you change it in a Python session that has already run a model, restart the session for it to take effect.

### Inspecting Settings

You can view your current settings directly:

!!! example "View settings"

    === "Python"

        You can use Python to view your settings. Start by importing the `settings` object from the `ultralytics` module. Print and return settings using the following commands:
        ```python
        from ultralytics import settings

        # View all settings
        print(settings)

        # Return analytics and crash reporting setting
        value = settings["sync"]
        ```

    === "CLI"

        Alternatively, the command-line interface allows you to check your settings with a simple command:
        ```bash
        yolo settings
        ```

### Modifying Settings

Ultralytics allows users to easily modify their settings. Changes can be performed in the following ways:

!!! example "Update settings"

    === "Python"

        Within the Python environment, call the `update` method on the `settings` object to change your settings:
        ```python
        from ultralytics import settings

        # Disable analytics and crash reporting
        settings.update({"sync": False})

        # Reset settings to default values
        settings.reset()
        ```

    === "CLI"

        If you prefer using the command-line interface, the following commands will allow you to modify your settings:
        ```bash
        # Disable analytics and crash reporting
        yolo settings sync=False

        # Reset settings to default values
        yolo settings reset
        ```

The `sync=False` setting will prevent any data from being sent to Google Analytics or Sentry. Your settings will be respected across all sessions using the Ultralytics package and saved to disk for future sessions.

## Commitment to Privacy

Ultralytics takes user privacy seriously. We design our data collection practices with the following principles:

- **Transparency**: We are open about the data we collect and how it is used.
- **Control**: We give users full control over their data.
- **Security**: We employ industry-standard security measures to protect the data we collect.

## Questions or Concerns

If you have any questions or concerns about our data collection practices, please reach out to us via our [contact form](https://www.ultralytics.com/contact) or via [support@ultralytics.com](mailto:support@ultralytics.com). We are dedicated to ensuring our users feel informed and confident in their privacy when using our package.

## FAQ

### How does Ultralytics ensure the privacy of the data it collects?

Ultralytics prioritizes user privacy through [several key measures](#privacy-considerations). First, data collected via Google Analytics is anonymized so that no personally identifiable information (PII) is gathered, and Sentry crash reports exclude local variables. Secondly, data is analyzed in aggregate form, allowing us to observe patterns without identifying individual user activities. Finally, we do not collect any training or inference images, further protecting user data. These measures align with our commitment to transparency and privacy.

### What types of data does Ultralytics collect with Google Analytics?

Ultralytics collects three primary types of data using Google Analytics:

- **Usage Metrics**: The mode, task, model filename, dataset name, and selected run settings.
- **System Information**: A hashed installation ID, software versions, operating system or environment, and CPU and GPU model names.
- **Performance Data**: Training duration and best fitness, and inference image counts and speeds.

This data helps us enhance user experience and optimize software performance. See [What We Collect](#what-we-collect) for every field.

### How can I disable data collection in the Ultralytics YOLO package?

To opt out of data collection, you can simply set `sync=False` in your YOLO settings. This action stops the transmission of any analytics or crash reports. You can disable data collection using Python or CLI methods:

!!! example "Update settings"

    === "Python"

        ```python
        from ultralytics import settings

        # Disable analytics and crash reporting
        settings.update({"sync": False})

        # Reset settings to default values
        settings.reset()
        ```

    === "CLI"

        ```bash
        # Disable analytics and crash reporting
        yolo settings sync=False

        # Reset settings to default values
        yolo settings reset
        ```

For more details on modifying your settings, refer to the [Modifying Settings](#modifying-settings) section.

### How does crash reporting with Sentry work in Ultralytics YOLO?

If the `sentry-sdk` package is pre-installed, Sentry collects [detailed crash logs and error messages](#sentry-crash-reporting) when a `yolo` command crashes. This data helps us diagnose and resolve issues promptly, improving the robustness and reliability of the YOLO Python package. Crash reports exclude local variables, but they can contain file paths, source code lines, and recent log messages, and the runtime context includes the machine hostname; set `sync=False` if that is a concern.

### Can I inspect my current data collection settings in Ultralytics YOLO?

Yes, you can easily view your current settings to understand the configuration of your data collection preferences. Use the following methods to inspect these settings:

!!! example "View settings"

    === "Python"

        ```python
        from ultralytics import settings

        # View all settings
        print(settings)

        # Return analytics and crash reporting setting
        value = settings["sync"]
        ```

    === "CLI"

        ```bash
        yolo settings
        ```

For further details, refer to the [Inspecting Settings](#inspecting-settings) section.
