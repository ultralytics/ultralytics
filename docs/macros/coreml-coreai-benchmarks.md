<!-- Core ML and Core AI YOLO26 comparison on an Apple M5 Pro, shared by the Core ML and Core AI integration pages -->

YOLO26 detection models at 640 pixels, exported from the same checkpoints to Core ML and Core AI, on a MacBook Pro with an Apple M5 Pro and 48 GB memory with macOS 27.3. Each model was run in Swift with the Neural Engine preferred (`MLComputeUnits.cpuAndNeuralEngine` for Core ML, `SpecializationOptions(preferredComputeUnitKind: .neuralEngine)` for Core AI) on a batch-1 input, timing only the prediction call: no image conversion, no NMS. Each latency is the median of three runs of 200 calls after 20 warmup calls, one model at a time with 10 s pauses, at nominal thermal state. mAP<sup>val</sup> 50-95 is for the last 500 images of COCO val2017 in sorted order through the Ultralytics validator.

- **Core ML INT8, NMS-free**: the official assets of the Ultralytics iOS app and Flutter plugin, `quantize=8 nms=False`. Core ML INT8 stores 8-bit palettized weights and computes in FP16.
- **Core ML INT8**, **Core ML FP16**, **Core AI FP16**, **Core AI W8A16** (`quantize='w8a16'`), and **Core AI INT8** (`quantize=8`, INT8 weights and activations, calibrated on the 128 images of `coco128.yaml`) keep the raw head (`nms=None`), whose predictions need NMS after the model.

Latency in milliseconds:

| Model   | Core ML INT8<br>NMS-free | Core ML INT8 | Core ML FP16 | Core AI FP16 | Core AI W8A16 | Core AI INT8 |
| ------- | ------------------------ | ------------ | ------------ | ------------ | ------------- | ------------ |
| YOLO26n | 2.88                     | 1.95         | 1.98         | 1.51         | 1.50          | **1.24**     |
| YOLO26s | 4.70                     | 3.73         | 3.85         | 3.35         | 3.25          | **2.39**     |
| YOLO26m | 8.67                     | 7.83         | 10.62        | 10.11        | 8.27          | **5.12**     |
| YOLO26l | 10.31                    | 9.48         | 12.40        | 11.81        | 9.66          | **6.20**     |
| YOLO26x | 20.84                    | 19.89        | 25.54        | 24.80        | 20.13         | **12.44**    |

mAP<sup>val</sup> 50-95:

| Model   | Core ML INT8<br>NMS-free | Core ML INT8 | Core ML FP16 | Core AI FP16 | Core AI W8A16 | Core AI INT8 |
| ------- | ------------------------ | ------------ | ------------ | ------------ | ------------- | ------------ |
| YOLO26n | 41.0                     | 42.0         | **42.2**     | 42.1         | 41.8          | 40.5         |
| YOLO26s | 48.2                     | 49.3         | **49.4**     | **49.4**     | 49.0          | 47.9         |
| YOLO26m | 53.4                     | 53.5         | **53.6**     | 53.5         | 53.2          | 52.1         |
| YOLO26l | 54.7                     | 55.2         | **55.5**     | **55.5**     | 55.1          | 54.5         |
| YOLO26x | 55.0                     | **55.6**     | 55.5         | 55.5         | 55.4          | 54.1         |

Size in MB (10^6 bytes):

| Model   | Core ML INT8<br>NMS-free | Core ML INT8 | Core ML FP16 | Core AI FP16 | Core AI W8A16 | Core AI INT8 |
| ------- | ------------------------ | ------------ | ------------ | ------------ | ------------- | ------------ |
| YOLO26n | 2.7                      | 2.7          | 5.1          | 5.0          | **2.6**       | 2.9          |
| YOLO26s | **9.8**                  | **9.8**      | 19.2         | 19.2         | **9.8**       | 10.0         |
| YOLO26m | 20.8                     | 20.8         | 41.1         | 41.0         | **20.7**      | 21.0         |
| YOLO26l | 25.3                     | 25.3         | 50.0         | 49.9         | **25.2**      | 25.6         |
| YOLO26x | **56.2**                 | **56.2**     | 111.8        | 111.7        | **56.2**      | 56.6         |

- **Core AI INT8 is the fastest at every size**: 1.5x to 1.6x faster than Core ML INT8 for YOLO26m, l, and x, at 0.7 to 1.5 lower mAP<sup>val</sup> 50-95 and about the same download size.
- **For accuracy at the smallest size**, Core ML INT8 and Core AI W8A16 both store 8-bit weights: Core ML INT8 stays within 0.3 mAP of Core ML FP16, Core AI W8A16 loses 0.1 to 0.4 mAP<sup>val</sup> 50-95. Core AI W8A16 is faster for YOLO26n and s, Core ML INT8 for YOLO26m, l, and x.
- **FP16**: Core AI is faster than Core ML at every size, by 3% to 24%.
- These are model times on a Mac. In an app, image conversion and NMS add to them: see the iPhone 17 Pro results below.
- Exported with `coremltools` 9.0 and PyTorch 2.7.1 for Core ML, and `coreai-torch` 0.4.4, `coreai-core` 1.0.0, `coreai-opt` 0.5.0, and PyTorch 2.16.0 for Core AI.

End-to-end time in milliseconds through the [Ultralytics iOS SDK](https://github.com/ultralytics/yolo-ios-app) 8.9.25 on an iPhone 17 Pro with iOS 27.3, from the image to the decoded results: image conversion, inference, and NMS or other postprocessing. Each value is the median of three interleaved rounds of 15 calls after 3 warmup calls on [bus.jpg](https://ultralytics.com/images/bus.jpg) (`boats.jpg` for OBB), in a Release build with the SDK's default hardware acceleration. Core ML is the official INT8 NMS-free asset of the SDK. The Core AI models use the raw head, decoded by the SDK, at 640 pixels (224 for classification). The [on-device comparison](https://github.com/ultralytics/yolo-ios-app/blob/main/docs/performance.md) of the SDK has the per-stage times.

| Model         | Task     | Core ML INT8, NMS-free | Core AI FP16 | Core AI W8A16 | Core AI INT8 |
| ------------- | -------- | ---------------------- | ------------ | ------------- | ------------ |
| YOLO26n       | Detect   | 3.03                   | 2.60         | 2.58          | **2.38**     |
| YOLO26s       | Detect   | 4.59                   | 4.17         | 4.11          | **3.35**     |
| YOLO26m       | Detect   | 7.93                   | 9.63         | 8.05          | **5.27**     |
| YOLO26l       | Detect   | 9.25                   | 11.24        | 9.44          | **6.47**     |
| YOLO26x       | Detect   | 19.73                  | 23.34        | 18.86         | **11.75**    |
| YOLO26n-seg   | Segment  | 4.26                   | 3.74         | 3.91          | **3.43**     |
| YOLO26n-sem   | Semantic | 4.38                   | 4.36         | 4.31          | **4.23**     |
| YOLO26n-depth | Depth    | 4.61                   | 4.38         | 4.29          | **3.78**     |
| YOLO26n-cls   | Classify | 1.77                   | 0.97         | **0.91**      | 0.94         |
| YOLO26n-pose  | Pose     | 3.05                   | 2.65         | 2.59          | **2.32**     |
| YOLO26n-obb   | OBB      | 4.23                   | 2.95         | 3.03          | **2.60**     |

- **Every tested Core AI precision of YOLO26n is faster than Core ML for all seven tasks.** Core AI INT8 is the fastest for every task but classification, and 1.4x to 1.7x faster than Core ML for YOLO26s to x.
- **Larger FP16 models are slower in Core AI**: FP16 YOLO26m, l, and x take 18% to 22% longer than the INT8 Core ML assets, and W8A16 is level with them (2% slower to 4% faster), so use INT8 for them.
- Core AI spends about 1 ms per image on the SDK's image conversion, which Core ML does inside its inference call.
- YOLO26n detection found the same 5 boxes on `bus.jpg` in every format, classification the same top-1 class, pose the same 4 people, and OBB the same 30 boxes on `boats.jpg`.
