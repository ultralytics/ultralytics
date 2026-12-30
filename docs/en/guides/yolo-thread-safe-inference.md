---
comments: true
description: Run thread-safe Ultralytics YOLO inference in Python by giving each thread its own model instance, or share one with the ThreadingLocked decorator.
keywords: YOLO models, thread-safe, Python threading, model inference, concurrency, race conditions, multi-threaded, parallelism, Python GIL
---

# Thread-Safe Inference with YOLO Models

To run [Ultralytics YOLO](https://www.ultralytics.com) [inference](../modes/predict.md) safely across Python threads, instantiate a separate `YOLO` model inside each thread instead of sharing one instance across them. Sharing a single model can cause race conditions that corrupt its internal state and produce unpredictable results, because Python's `threading` module runs the threads concurrently against the same object. This guide explains why sharing fails, shows the safe per-thread pattern, and covers the `ThreadingLocked` decorator for cases where you must share an instance.

Jump to [why sharing a model fails](#the-danger-of-shared-model-instances), the [thread-safe pattern](#thread-safe-inference), or the [`ThreadingLocked` decorator](#using-the-threadinglocked-decorator).

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/jMbvN6uCIos"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> How to Perform Thread Safe Inference with Ultralytics YOLO Models in Python | Multi-Threading 🚀
</p>

## Understanding Python Threading

Python threads let your program run multiple operations concurrently. However, Python's Global Interpreter Lock (GIL) means that only one thread can execute Python bytecode at a time.

<p align="center">
  <img width="800" src="https://cdn.ul.run/i/fd24ee459ed2a20840da1ed5d8d8c4f4.avif" alt="Single-thread vs multi-thread inference">
</p>

While this sounds like a limitation, threads can still provide concurrency, especially for I/O-bound operations or when using operations that release the GIL, like those performed by YOLO's underlying C libraries.

## The Danger of Shared Model Instances

Instantiating a YOLO model outside your threads and sharing this instance across multiple threads can lead to race conditions, where the internal state of the model is inconsistently modified due to concurrent accesses. This is particularly problematic when the model or its components hold state that is not designed to be thread-safe.

### Non-Thread-Safe Example: Single Model Instance

When using threads in Python, it's important to recognize patterns that can lead to concurrency issues. Here is what you should avoid: sharing a single [YOLO26](../models/yolo26.md) model instance across multiple threads.

```python
# Unsafe: Sharing a single model instance across threads
from threading import Thread

from ultralytics import YOLO

# Instantiate the model outside the thread
shared_model = YOLO("yolo26n.pt")


def predict(image_path):
    """Predicts objects in an image using a preloaded YOLO model, taking an image path string as an argument."""
    results = shared_model.predict(image_path)
    # Process results


# Starting threads that share the same model instance
Thread(target=predict, args=("image1.jpg",)).start()
Thread(target=predict, args=("image2.jpg",)).start()
```

In the example above, both threads share `shared_model`. Each `predict` call keeps its own arguments such as `conf`, `iou` and `imgsz`, but calls that use the same predictor run one at a time behind its lock, so the threads gain little parallelism. When you alternate [prediction](../modes/predict.md) or [tracking streams](../modes/track.md#multithreaded-tracking) in one loop with `stream=True`, each keeps its own predictor and, for tracking, its own trackers. Starting streams in separate threads does not guarantee parallel execution. Other state that lives on the instance, such as the tracks of a frame-by-frame `persist=True` loop, YOLOE `set_classes` vocabularies, or SAM, FastSAM and YOLOE prompts, is still shared by every thread, so give each thread its own instance for those.

### Safe Example: A Dedicated Instance per Thread

Multiple separate model instances are fine as long as each thread owns its instance. It does not matter that the instances below are created before the threads start — the pattern to avoid is sharing one instance across threads, except for [tracking with `stream=True`](../modes/track.md#multithreaded-tracking):

```python
# Safe: each thread uses its own dedicated model instance
from threading import Thread

from ultralytics import YOLO

# Instantiate one model per thread
model_1 = YOLO("yolo26n.pt")
model_2 = YOLO("yolo26n.pt")


def predict(model, image_path):
    """Runs prediction on an image using a specified YOLO model, returning the results."""
    results = model.predict(image_path)
    # Process results


# Each thread uses a separate, dedicated model instance
Thread(target=predict, args=(model_1, "image1.jpg")).start()
Thread(target=predict, args=(model_2, "image2.jpg")).start()
```

Because each thread works with its own dedicated instance, there is no shared model state for the threads to corrupt. Instantiating the model inside each thread, as shown next, is simply the easiest way to guarantee that an instance is never accidentally shared.

## Thread-Safe Inference

To perform thread-safe inference, you should instantiate a separate YOLO model within each thread. This ensures that each thread has its own isolated model instance, eliminating the risk of race conditions.

### Thread-Safe Example

Here's how to instantiate a YOLO model inside each thread for safe parallel inference:

```python
# Safe: Instantiating a single model inside each thread
from threading import Thread

from ultralytics import YOLO


def thread_safe_predict(image_path):
    """Predict on an image using a new YOLO model instance in a thread-safe manner; takes image path as input."""
    local_model = YOLO("yolo26n.pt")
    results = local_model.predict(image_path)
    # Process results


# Starting threads that each have their own model instance
Thread(target=thread_safe_predict, args=("image1.jpg",)).start()
Thread(target=thread_safe_predict, args=("image2.jpg",)).start()
```

In this example, each thread creates its own `YOLO` instance. This prevents any thread from interfering with the model state of another, thus ensuring that each thread performs inference safely and without unexpected interactions with the other threads.

## Using the ThreadingLocked Decorator

Ultralytics provides a [`ThreadingLocked`](../reference/utils/__init__.md#ultralytics.utils.__init__.ThreadingLocked) decorator that can be used to ensure thread-safe execution of functions. This decorator uses a lock to ensure that only one thread at a time can execute the decorated function.

```python
from ultralytics import YOLO
from ultralytics.utils import ThreadingLocked

# Create a model instance
model = YOLO("yolo26n.pt")


# Decorate the prediction function to make it thread-safe
@ThreadingLocked()
def thread_safe_predict(image_path):
    """Thread-safe prediction using a shared model instance."""
    results = model.predict(image_path)
    return results


# Now you can safely call this function from multiple threads
```

The `ThreadingLocked` decorator is particularly useful when you need to share a model instance across threads but want to ensure that only one thread can access it at a time.

!!! note "Memory vs. concurrency trade-off"

    Sharing one locked model instance **saves memory** compared to loading a model in every thread, but it **reduces concurrency** because threads serialize on the lock and wait their turn. Prefer the per-thread pattern when you have memory to spare and want maximum parallelism, and reach for `ThreadingLocked` when model memory is the bottleneck.

## Conclusion

When using YOLO models with Python's `threading`, give each thread its own dedicated model instance, unless you are [tracking several videos with `stream=True`](../modes/track.md#multithreaded-tracking). Instantiating the model inside the thread that uses it is the simplest way to guarantee this, avoiding race conditions and keeping your inference tasks reliable.

For more advanced scenarios and to further optimize your multi-threaded inference performance, consider using process-based parallelism with [multiprocessing](https://docs.python.org/3/library/multiprocessing.html) or leveraging a task queue with dedicated worker processes.

## FAQ

### How can I avoid race conditions when using YOLO models in a multi-threaded Python environment?

To prevent race conditions when using Ultralytics YOLO models in a multi-threaded Python environment, [instantiate a separate YOLO model within each thread](#thread-safe-inference). This ensures that each thread has its own isolated model instance, avoiding concurrent modification of the model state.

Example:

```python
from threading import Thread

from ultralytics import YOLO


def thread_safe_predict(image_path):
    """Predict on an image in a thread-safe manner."""
    local_model = YOLO("yolo26n.pt")
    results = local_model.predict(image_path)
    # Process results


Thread(target=thread_safe_predict, args=("image1.jpg",)).start()
Thread(target=thread_safe_predict, args=("image2.jpg",)).start()
```

### What are the best practices for running multi-threaded YOLO model inference in Python?

To run multi-threaded YOLO model inference safely in Python, follow these best practices:

1. Instantiate YOLO models within each thread rather than sharing a single model instance across threads.
2. Use Python's `multiprocessing` module for parallel processing to avoid issues related to the Global Interpreter Lock (GIL).
3. Remember that YOLO's underlying C libraries (PyTorch, OpenCV) automatically release the GIL during heavy computation, so threads can still run inference concurrently.
4. Consider using the `ThreadingLocked` decorator for shared model instances when memory is a concern.

Example for thread-safe model instantiation:

```python
from threading import Thread

from ultralytics import YOLO


def thread_safe_predict(image_path):
    """Runs inference in a thread-safe manner with a new YOLO model instance."""
    local_model = YOLO("yolo26n.pt")
    results = local_model.predict(image_path)
    # Process results


# Initiate multiple threads
Thread(target=thread_safe_predict, args=("image1.jpg",)).start()
Thread(target=thread_safe_predict, args=("image2.jpg",)).start()
```

For additional context, refer to the section on [Thread-Safe Inference](#thread-safe-inference).

### Why should each thread have its own YOLO model instance?

Each thread should have its own YOLO model instance to prevent race conditions. When a single model instance is shared among multiple threads, concurrent accesses can lead to unpredictable behavior and modifications of the model's internal state. By using separate instances, you ensure thread isolation, making your multi-threaded tasks reliable and safe.

For detailed guidance, check the [Non-Thread-Safe Example: Single Model Instance](#non-thread-safe-example-single-model-instance) and [Thread-Safe Example](#thread-safe-example) sections.

### How does Python's Global Interpreter Lock (GIL) affect YOLO model inference?

Python's Global Interpreter Lock (GIL) allows only one thread to execute Python bytecode at a time, which can limit the performance of CPU-bound multi-threading tasks. However, for I/O-bound operations or processes that use libraries releasing the GIL, like YOLO's underlying C libraries, you can still achieve concurrency. For enhanced performance, consider using process-based parallelism with Python's `multiprocessing` module.

For more about threading in Python, see the [Understanding Python Threading](#understanding-python-threading) section.

### Is it safer to use process-based parallelism instead of threading for YOLO model inference?

Yes, using Python's `multiprocessing` module is safer and often more efficient for running YOLO model inference in parallel. Process-based parallelism creates separate memory spaces, avoiding the Global Interpreter Lock (GIL) and reducing the risk of concurrency issues. Each process will operate independently with its own YOLO model instance.
