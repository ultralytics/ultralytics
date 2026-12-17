---
comments: true
title: OpenVINO Latency vs Throughput Optimization
description: Tune Ultralytics YOLO inference with Intel OpenVINO using latency and throughput performance hints, model caching, AUTO device selection, and async requests.
keywords: Ultralytics YOLO, OpenVINO optimization, deep learning, model inference, throughput optimization, latency optimization, AI deployment, Intel's OpenVINO, performance tuning
---

# OpenVINO Inference Optimization for YOLO

<img width="1024" src="https://cdn.ul.run/i/c3120a6b5d08e902d20cc1447249c1ac.avif" alt="Intel OpenVINO toolkit ecosystem overview">

## Introduction

When deploying [deep learning](https://www.ultralytics.com/glossary/deep-learning-dl) models, particularly those for [object detection](https://www.ultralytics.com/glossary/object-detection) such as Ultralytics YOLO models, you usually optimize inference either for [latency](https://www.ultralytics.com/glossary/inference-latency) (fast responses to single requests) or for throughput (many requests processed at once). This guide explains how to use [Intel's OpenVINO toolkit](../integrations/openvino.md) for each goal, from consumer-grade applications to large-scale deployments.

## Optimizing for Latency

Latency optimization is vital for applications requiring immediate response from a single model given a single input, typical in consumer scenarios. The goal is to minimize the delay between input and inference result. However, achieving low latency involves careful consideration, especially when running concurrent inferences or managing multiple models.

### Key Strategies for Latency Optimization

- **Single Inference per Device:** The simplest way to achieve low latency is by limiting to one inference at a time per device. Additional concurrency often leads to increased latency.
- **Leveraging Sub-Devices:** Devices like multi-socket CPUs or multi-tile GPUs can execute multiple requests with minimal latency increase by utilizing their internal sub-devices.
- **OpenVINO Performance Hints:** Utilizing OpenVINO's `ov::hint::PerformanceMode::LATENCY` for the `ov::hint::performance_mode` property during model compilation simplifies performance tuning, offering a device-agnostic and future-proof approach.

### Managing First-Inference Latency

- **Model Caching:** To mitigate model load and compile times impacting latency, use model caching where possible. For scenarios where caching isn't viable, CPUs generally offer the fastest model load times.
- **Model Mapping vs. Reading:** To reduce load times, OpenVINO replaced model reading with mapping. However, if the model is on a removable or network drive, consider using `ov::enable_mmap(false)` to switch back to reading.
- **AUTO Device Selection:** This mode begins inference on the CPU and shifts to an accelerator once it is ready, reducing first-inference latency.

## Optimizing for Throughput

Throughput optimization is crucial for scenarios serving numerous inference requests simultaneously, maximizing resource utilization without significantly sacrificing individual request performance.

### Approaches to Throughput Optimization

1. **OpenVINO Performance Hints:** A high-level, future-proof method to enhance throughput across devices using performance hints.

    Export the model first as shown in the [OpenVINO quickstart](../integrations/openvino.md#quickstart), then submit requests asynchronously:

    ```python
    import numpy as np
    import openvino as ov
    import openvino.properties.hint as hints

    core = ov.Core()
    model = core.read_model("yolo26n_openvino_model/yolo26n.xml")
    config = {hints.performance_mode: hints.PerformanceMode.THROUGHPUT}
    compiled_model = core.compile_model(model, "GPU", config)

    queue = ov.AsyncInferQueue(compiled_model)  # one request per optimal parallel slot
    queue.set_callback(lambda request, frame_id: print(frame_id, request.get_output_tensor(0).data.shape))
    for frame_id in range(8):
        queue.start_async(np.zeros((1, 3, 640, 640), dtype=np.float32), frame_id)  # your preprocessed images
    queue.wait_all()
    ```

    On a GPU, `THROUGHPUT` turns on automatic batching, and requests that do not fill a batch wait for `AUTO_BATCH_TIMEOUT` (1000 ms by default): on the integrated GPU of a Core Ultra X7 358H, the 8 frames above took 1.0 s per pass and 32 frames took 0.08 s. With `"ALLOW_AUTO_BATCHING": False` added to `config`, the same 8 and 32 frames took 0.009 s and 0.033 s.

2. **Explicit Batching and Streams:** A more granular approach involving explicit batching and the use of streams for advanced performance tuning.

### Designing Throughput-Oriented Applications

To maximize throughput, applications should:

- Process inputs in parallel, making full use of the device's capabilities.
- Decompose data flow into concurrent inference requests, scheduled for parallel execution.
- Use the Async API with callbacks to maintain efficiency and avoid device starvation.

### Multi-Device Execution

OpenVINO's multi-device mode simplifies scaling throughput by automatically balancing inference requests across devices without requiring application-level device management.

## Use with Ultralytics

Ultralytics compiles OpenVINO models with the `LATENCY` hint and runs inference synchronously, so `YOLO("yolo26n_openvino_model/")` is already tuned for one stream. To serve many parallel requests, load the exported `.xml` with the OpenVINO Runtime API and the `THROUGHPUT` hint shown above. For export options and devices, see the [OpenVINO integration](../integrations/openvino.md). For latency on Intel Core Ultra CPUs, GPUs, and NPUs, see the [Intel Core Ultra benchmarks](../integrations/intel.md#benchmarks), and for multi-stream video pipelines on Intel hardware, see [Intel DL Streamer](dlstreamer-intel.md#multi-stream-setup).

## Conclusion

Optimizing [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) models for latency or throughput with [OpenVINO](https://docs.openvino.ai/) can significantly improve your application's performance. The choice between optimizing for latency or throughput depends on your specific application needs and the characteristics of the deployment environment.

Whether you're optimizing for [real-time responses](https://www.ultralytics.com/blog/real-time-inferences-in-vision-ai-solutions-are-making-an-impact) or maximizing throughput for large-scale processing, start from your application's requirements, choose the matching performance hint, and benchmark on the target hardware.

## FAQ

### How do I optimize Ultralytics YOLO models for low latency using OpenVINO?

Optimizing Ultralytics YOLO models for low latency involves several key strategies:

1. **Single Inference per Device:** Limit inferences to one at a time per device to minimize delays.
2. **Leveraging Sub-Devices:** Use devices like multi-socket CPUs or multi-tile GPUs which can handle multiple requests with minimal latency increase.
3. **OpenVINO Performance Hints:** Use OpenVINO's `ov::hint::PerformanceMode::LATENCY` during model compilation for simplified, device-agnostic tuning.

For more practical tips on optimizing latency, check out the [Latency Optimization section](#optimizing-for-latency) of our guide.

### Why should I use OpenVINO for optimizing Ultralytics YOLO throughput?

OpenVINO enhances Ultralytics YOLO model throughput by maximizing device resource utilization without sacrificing performance. Key benefits include:

- **Performance Hints:** Simple, high-level performance tuning across devices.
- **Explicit Batching and Streams:** Fine-tuning for advanced performance.
- **Multi-Device Execution:** Automated inference load balancing, easing application-level management.

For a configuration example, see the [Throughput Optimization section](#optimizing-for-throughput).

### What is the best practice for reducing first-inference latency in OpenVINO?

To reduce first-inference latency, consider these practices:

1. **Model Caching:** Use model caching to decrease load and compile times.
2. **Model Mapping vs. Reading:** Use mapping (`ov::enable_mmap(true)`) by default but switch to reading (`ov::enable_mmap(false)`) if the model is on a removable or network drive.
3. **AUTO Device Selection:** Use AUTO mode to start with CPU inference and transition to an accelerator once it is ready.

For detailed strategies on managing first-inference latency, refer to the [Managing First-Inference Latency section](#managing-first-inference-latency).

### How do I balance optimizing for latency and throughput with Ultralytics YOLO and OpenVINO?

Balancing latency and throughput optimization requires understanding your application needs:

- **Latency Optimization:** Ideal for real-time applications requiring immediate responses (e.g., consumer-grade apps).
- **Throughput Optimization:** Best for scenarios with many concurrent inferences, maximizing resource use (e.g., large-scale deployments).

Using OpenVINO's high-level performance hints and multi-device modes can help strike the right balance. Choose the appropriate [OpenVINO performance hints](#optimizing-for-throughput) based on your specific requirements.
