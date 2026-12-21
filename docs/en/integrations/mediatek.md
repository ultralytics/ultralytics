---
title: Deploy Ultralytics YOLO on MediaTek Dimensity with LiteRT
comments: true
description: Deploy Ultralytics YOLO26 on MediaTek Dimensity Android phones with the LiteRT export and the official Flutter plugin, with measured CPU and NPU results across all seven tasks.
keywords: MediaTek, Dimensity 9500, MediaTek NPU, LiteRT, TFLite, Android, YOLO26, Flutter, edge AI, Ultralytics
---

# Deploy Ultralytics YOLO on MediaTek Dimensity with LiteRT

<p align="center">
  <img width="100%" src="https://cdn.ul.run/i/829fcdeccbb9afee17bb36dfdc85207d.avif" alt="MediaTek Dimensity chip on a circuit board">
</p>

Ultralytics YOLO runs on [MediaTek Dimensity](https://www.mediatek.com/products/smartphones/mediatek-dimensity-9500) Android phones through the existing [LiteRT export](litert.md). There is no MediaTek-specific export format: export a static INT8 `.tflite` model (`quantize=8`) and run it on Android with the official [Ultralytics YOLO Flutter plugin](https://github.com/ultralytics/yolo-flutter-app), which runs all seven YOLO26 tasks on the MediaTek NPU when the app packages `litert-npu-runtime-mediatek`.

## Export

LiteRT export is supported on **Linux x86_64** and **macOS**, not on Linux aarch64 hosts such as NVIDIA Jetson. Export classification models at `imgsz=224` and all other tasks at `imgsz=640`.

```bash
pip install ultralytics
```

!!! example "Export to LiteRT"

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n.pt")
        model.export(format="litert", quantize=8, imgsz=640)  # creates 'yolo26n_int8.tflite' (recommended for NPU)
        model.export(format="litert", quantize="w8a32", imgsz=640)  # creates 'yolo26n_w8a32.tflite' (CPU/GPU only)
        ```

    === "CLI"

        ```bash
        yolo export model=yolo26n.pt format=litert quantize=8 imgsz=640
        yolo export model=yolo26n.pt format=litert quantize=w8a32 imgsz=640
        ```

You can check an exported model on the host with `YOLO("yolo26n_int8.tflite")("https://ultralytics.com/images/bus.jpg")`. This runs LiteRT locally and does not select or test a MediaTek NPU. See the [LiteRT guide](litert.md#quickstart) for prediction, validation, and all export arguments.

## Deploy on Android

The [Ultralytics YOLO Flutter plugin](https://github.com/ultralytics/yolo-flutter-app) runs LiteRT `.tflite` exports on Android with camera and single-image inference for all seven YOLO26 tasks. Official static INT8 assets (`*_int8.tflite`) are published in the [yolo-flutter-app `v0.7.0` release](https://github.com/ultralytics/yolo-flutter-app/releases/tag/v0.7.0).

Try the [Ultralytics YOLO Android app](https://play.google.com/store/apps/details?id=com.ultralytics.yolo) on Google Play. The previews below show the app on iOS.

<p align="center">
  <img width="100%" src="https://cdn.ul.run/i/4d2098fa5d7bc0e5a5aa28660da41eb4.avif" alt="Ultralytics YOLO app previews on iOS showing segmentation, pose, depth, oriented boxes, and detection">
</p>

<p align="center">
  <a href="https://play.google.com/store/apps/details?id=com.ultralytics.yolo"><img width="160" src="https://raw.githubusercontent.com/ultralytics/assets/main/app/google-play.svg" alt="Get it on Google Play"></a>
</p>

To run your exported model, copy `yolo26n_int8.tflite` into `assets/models/` in a Flutter app and add the plugin and asset to `pubspec.yaml`:

```yaml
dependencies:
    flutter:
        sdk: flutter
    material_ui: ^1.11.1
    ultralytics_yolo: ^0.9.4

flutter:
    assets:
        - assets/models/yolo26n_int8.tflite
```

Run `flutter pub get`, then use the model for camera inference in `lib/main.dart`:

```dart
import 'package:material_ui/material_ui.dart';
import 'package:ultralytics_yolo/ultralytics_yolo.dart';

void main() => runApp(
      MaterialApp(
        home: Scaffold(
          body: YOLOView(modelPath: 'assets/models/yolo26n_int8.tflite'),
        ),
      ),
    );
```

Set Android's minimum SDK to 24, add camera permission, and add `com.google.ai.edge.litert:litert-npu-runtime-mediatek:2.5.0` with `useLegacyPackaging = true` in `android/app/build.gradle` to enable the MediaTek NPU (already included by default in the plugin's example app; see the [`useGpu` guide](https://github.com/ultralytics/yolo-flutter-app/blob/main/doc/use_gpu_feature.md#android)). On Android 12+, the plugin tries the NPU first and falls back to GPU or CPU if a model cannot run fully on the NPU.

## Measured Performance

The [Xiaomi 17T Pro results in the LiteRT guide](litert.md#xiaomi-17t-pro) cover all seven YOLO26n tasks on a **MediaTek Dimensity 9500** (MT6993) with MediaTek NPU 990 and Android 16 / API 36. Each value is the mean of 15 calls after 3 warmups on `bus.jpg`, using release `ultralytics_yolo` `0.9.3` and the official `v0.7.0` static INT8 assets. All seven tasks compile fully on the MediaTek NPU: YOLO26n detection takes 8.9 ms on the NPU vs 23.4 ms on CPU, depth takes 19.2 ms vs 73.2 ms, and OBB takes 9.0 ms vs 43.6 ms.

Compare more devices and models on the [Ultralytics mobile benchmarks page](https://www.ultralytics.com/benchmarks?tab=mobile).

## MediaTek Genio

These results are for **Dimensity Android phones** using LiteRT. MediaTek **Genio** IoT platforms use a separate Yocto and NeuroPilot software stack. Ultralytics does not validate or document Genio deployment, and the Dimensity results above do not apply to Genio boards.

## FAQ

### How do I export YOLO for a MediaTek Dimensity phone?

Use `model.export(format="litert", quantize=8, imgsz=640)` or `yolo export model=yolo26n.pt format=litert quantize=8 imgsz=640`. Use `imgsz=224` for classification. The resulting static INT8 `.tflite` file runs on the MediaTek NPU with the [Flutter plugin](#deploy-on-android); there is no separate MediaTek export format.

### Can I run YOLO on the MediaTek NPU with the released Flutter plugin?

Yes. Starting with `ultralytics_yolo` `0.9.3`, add `com.google.ai.edge.litert:litert-npu-runtime-mediatek:2.5.0` and `useLegacyPackaging = true` to your Android app (included by default in the example app) and use static INT8 (`quantize=8`) `.tflite` exports to accelerate all seven YOLO26 tasks on the MediaTek NPU.

### Do the Dimensity benchmarks apply to MediaTek Genio boards?

No. The measurements are from an Android phone, while Genio uses a different software stack. Ultralytics has not validated Genio deployment.
