---
title: Workout Monitoring with YOLO26 Pose
comments: true
description: Monitor workouts with Ultralytics YOLO26 pose estimation and the AIGym solution to count exercise reps and check form in real time from video.
keywords: workouts monitoring, Ultralytics YOLO26, pose estimation, fitness tracking, exercise assessment, real-time feedback, exercise form, performance metrics
---

# Workouts Monitoring using Ultralytics YOLO26

[![Count exercise repetitions in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ultralytics/notebooks/blob/main/notebooks/how-to-monitor-workouts-using-ultralytics-yolo.ipynb)

Monitoring workouts through [pose estimation](https://www.ultralytics.com/glossary/pose-estimation) with [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics/) improves exercise assessment by accurately tracking key body landmarks and joints in real time. This technology provides instant feedback on exercise form, tracks workout routines, and measures performance metrics, optimizing training sessions for users and trainers alike.

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/Ck7DW96dNok"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> How to Monitor Workout Exercises with Ultralytics YOLO | Squats, Leg Extension, Pushups and More
</p>

## Advantages of Workouts Monitoring

- **Optimized Performance:** Tailoring workouts based on monitoring data for better results.
- **Goal Achievement:** Track and adjust fitness goals for measurable progress.
- **Personalization:** Customized workout plans based on individual data for effectiveness.
- **Health Awareness:** Early detection of patterns indicating health issues or over-training.
- **Informed Decisions:** Data-driven decisions for adjusting routines and setting realistic goals.

## Real-World Applications

|                                            Workouts Monitoring                                             |                                            Workouts Monitoring                                             |
| :--------------------------------------------------------------------------------------------------------: | :--------------------------------------------------------------------------------------------------------: |
| ![YOLO push-ups counting with pose estimation](https://cdn.ul.run/i/06540a95f1b69df0a9be6d123120cc36.avif) | ![YOLO pull-ups counting with pose estimation](https://cdn.ul.run/i/a2cf99202738097f0d6e3b7dc3334683.avif) |
|                                             Push-Ups Counting                                              |                                             Pull-Ups Counting                                              |

## Monitor Workouts with YOLO26

The `AIGym` solution runs [pose estimation](../tasks/pose.md) with a model such as [YOLO26n-pose](https://platform.ultralytics.com/ultralytics/yolo26/yolo26n-pose) and counts repetitions by measuring the angle formed by three [keypoints](https://www.ultralytics.com/glossary/keypoints) as a limb moves between the `up_angle` and `down_angle` thresholds. Pick the keypoints for the exercise you want to track with `kpts`, then run the solution over your video with the Python API or the CLI.

!!! example "Workouts Monitoring using Ultralytics YOLO"

    === "CLI"

        ```bash
        # Run a workout example
        yolo solutions workout show=True

        # Pass a source video
        yolo solutions workout source="path/to/video.mp4"

        # Use keypoints for pushups
        yolo solutions workout kpts="[6, 8, 10]"
        ```

    === "Python"

        ```python
        import cv2

        from ultralytics import solutions

        cap = cv2.VideoCapture("path/to/video.mp4")
        assert cap.isOpened(), "Error reading video file"

        # Video writer
        w, h, fps = (int(cap.get(x)) for x in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS))
        video_writer = cv2.VideoWriter("workouts_output.avi", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

        # Init AIGym
        gym = solutions.AIGym(
            show=True,  # display the frame
            kpts=[6, 8, 10],  # keypoints for monitoring specific exercise, by default it's for pushup
            model="yolo26n-pose.pt",  # path to the YOLO26 pose estimation model file
            # line_width=2,  # adjust the line width for bounding boxes and text display
        )

        # Process video
        while cap.isOpened():
            success, im0 = cap.read()

            if not success:
                print("Video frame is empty or processing is complete.")
                break

            results = gym(im0)

            # print(results)  # access the output

            video_writer.write(results.plot_im)  # write the processed frame.

        cap.release()
        video_writer.release()
        cv2.destroyAllWindows()  # destroy all opened windows
        ```

### Keypoints Map

![YOLO pose estimation keypoints order diagram](https://cdn.ul.run/i/498f468d15cb311aab12de0c25f2968d.avif)

### `AIGym` Arguments

Here's a table with the `AIGym` arguments:

{% from "macros/solutions-args.md" import param_table %}
{{ param_table(["model", "up_angle", "down_angle", "kpts", "line_width", "verbose"]) }}

The `AIGym` solution also supports a range of object tracking parameters:

{% include "macros/solutions-track-args.md" %}

Additionally, the following visualization settings can be applied:

{% from "macros/visualization-args.md" import param_table %}
{{ param_table(["show", "show_labels"]) }}

## Measure Multiple Joint Angles

`AIGym` counts repetitions using one set of three keypoints per person. To display elbow, hip, and knee angles together, reuse the [pose keypoints](../tasks/pose.md#predict) from a single prediction per frame. Each pair below lists the person's left side first, then the right. The middle [keypoint index](#keypoints-map) in each triplet identifies the joint to measure.

```python
from contextlib import closing

import cv2

from ultralytics import YOLO
from ultralytics.solutions.solutions import SolutionAnnotator

model = YOLO("yolo26n-pose.pt")
joints = [
    [[5, 7, 9], [6, 8, 10]],  # Elbows
    [[5, 11, 13], [6, 12, 14]],  # Hips
    [[11, 13, 15], [12, 14, 16]],  # Knees
]

with closing(model("path/to/video.mp4", stream=True, verbose=False)) as results:
    for result in results:
        annotator = SolutionAnnotator(result.orig_img, line_width=2)
        height, width = result.orig_shape
        centers = []
        for person in result.keypoints.data.cpu().numpy():
            annotator.kpts(person, conf_thres=0.5)
            for pair in joints:
                for side, points in zip("LR", person[pair]):
                    if points[:, 2].min() < 0.5:
                        continue
                    a, b, c = points[:, :2]
                    if (a == b).all() or (b == c).all():
                        continue  # A zero-length limb has no defined angle
                    angle = annotator.estimate_pose_angle(a, b, c)
                    x, y = min(max(int(b[0]), 28), width - 28), int(b[1])
                    # Allow 56 x 28 pixels per label and stack nearby labels in side views
                    for cy in (y, y - 28, y + 28, y - 56, y + 56):
                        fits = 14 <= cy <= height - 14
                        if fits and all(abs(x - u) >= 56 or abs(cy - v) >= 28 for u, v in centers):
                            centers.append((x, cy))
                            color = (104, 31, 17) if side == "L" else (82, 88, 0)
                            annotator.adaptive_label((x, cy, x, cy), f"{side} {angle:.0f}", color=color)
                            break

        cv2.imshow("Joint Angles (Degrees)", annotator.result())
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
cv2.destroyAllWindows()
```

For a webcam, replace `"path/to/video.mp4"` with `0`. Press **q** to quit. Each label shows an angle in degrees in the 2D image, so the camera viewpoint affects the measurement. The example omits a label if any keypoint in the triplet has a confidence below 0.5, a limb has zero length, or there is no room near the joint.

## FAQ

### How do I monitor my workouts using Ultralytics YOLO26?

To monitor your workouts using Ultralytics YOLO26, you can utilize the [pose estimation capabilities](../tasks/pose.md) to track and analyze key body landmarks and joints in real time. This allows you to receive instant feedback on your exercise form, count repetitions, and measure performance metrics. You can start by using the provided example code for push-ups, pull-ups, or ab workouts as shown:

```python
import cv2

from ultralytics import solutions

cap = cv2.VideoCapture("path/to/video.mp4")
assert cap.isOpened(), "Error reading video file"

gym = solutions.AIGym(
    line_width=2,
    show=True,
    kpts=[6, 8, 10],
)

while cap.isOpened():
    success, im0 = cap.read()
    if not success:
        print("Video frame is empty or processing is complete.")
        break
    results = gym(im0)

cap.release()
cv2.destroyAllWindows()
```

### What are the benefits of using Ultralytics YOLO26 for workout monitoring?

Using Ultralytics YOLO26 for workout monitoring provides several key benefits:

- **Optimized Performance:** By tailoring workouts based on monitoring data, you can achieve better results.
- **Goal Achievement:** Easily track and adjust fitness goals for measurable progress.
- **Personalization:** Get customized workout plans based on your individual data for optimal effectiveness.
- **Health Awareness:** Early detection of patterns that indicate potential health issues or over-training.
- **Informed Decisions:** Make data-driven decisions to adjust routines and set realistic goals.

You can watch a [YouTube video demonstration](https://www.youtube.com/watch?v=LGGxqLZtvuw) to see these benefits in action.

### How accurate is Ultralytics YOLO26 in detecting and tracking exercises?

Ultralytics YOLO26 pose models accurately track key body landmarks and joints in real time, providing reliable feedback on exercise form and [repetition counts](#real-world-applications). In practice, accuracy also depends on camera angle, lighting, occlusion, and choosing suitable `kpts`, `up_angle`, and `down_angle` values for each exercise.

### Can I use Ultralytics YOLO26 for custom workout routines?

Yes, Ultralytics YOLO26 can be adapted for custom workout routines. The `AIGym` class detects exercise repetitions using the `up_angle`, `down_angle`, and `kpts` [arguments](#aigym-arguments). You can specify keypoints and angles to detect specific exercises. Here is an example setup:

```python
from ultralytics import solutions

gym = solutions.AIGym(
    line_width=2,
    show=True,
    kpts=[6, 8, 10],  # For pushups - can be customized for other exercises
)
```

This flexibility allows you to monitor various exercises and customize routines based on your fitness goals.

### How can I save the workout monitoring output using Ultralytics YOLO26?

To save the workout monitoring output, you can modify the code to include a video writer that saves the processed frames. Here's an example:

```python
import cv2

from ultralytics import solutions

cap = cv2.VideoCapture("path/to/video.mp4")
assert cap.isOpened(), "Error reading video file"
w, h, fps = (int(cap.get(x)) for x in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS))

video_writer = cv2.VideoWriter("workouts.avi", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

gym = solutions.AIGym(
    line_width=2,
    show=True,
    kpts=[6, 8, 10],
)

while cap.isOpened():
    success, im0 = cap.read()
    if not success:
        print("Video frame is empty or processing is complete.")
        break
    results = gym(im0)
    video_writer.write(results.plot_im)

cap.release()
video_writer.release()
cv2.destroyAllWindows()
```

This setup writes the monitored video to an output file, allowing you to review your workout performance later or share it with trainers for additional feedback.
