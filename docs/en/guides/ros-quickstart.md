---
title: YOLO with ROS Quickstart
comments: true
description: Run Ultralytics YOLO26 in a ROS 2 (Humble, Jazzy, Lyrical) or ROS 1 Noetic node that converts camera images with cv_bridge and publishes detections, object distances and segmented point clouds.
keywords: YOLO26, ROS, Ultralytics, ROS 2, ROS 1, Robot Operating System, rclpy, rospy, cv_bridge, sensor_msgs Image, PointCloud2, depth images, Humble, Jazzy, Lyrical, Noetic, robotics, object detection, segmentation
---

# ROS (Robot Operating System) quickstart guide

The [Robot Operating System (ROS)](https://www.ros.org/) is open-source middleware for [robotics](https://www.ultralytics.com/glossary/robotics): programs called nodes exchange messages, such as camera images, over named topics. Ultralytics YOLO26 runs inside a ROS node as an ordinary Python model. The node converts each `sensor_msgs/Image` to a NumPy array with `cv_bridge`, calls [Ultralytics YOLO26](../models/yolo26.md) on it, and publishes the result as a ROS message. This guide gives one tested node for ROS 2 (`rclpy`) and ROS 1 (`rospy`) and extends it to [segmentation](../tasks/segment.md), class names, depth images and point clouds.

## At a Glance

| Property         | Details                                                                                                                                                                                                                          |
| ---------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Pipeline         | Camera topic `/camera/color/image_raw` → Ultralytics node → annotated image, class names, object distances or segmented `PointCloud2` topics                                                                                     |
| Model artifact   | Any Ultralytics YOLO26 `.pt` model; ONNX, OpenVINO and TensorRT exports load the same way, see [Export for ROS](#export-for-ros)                                                                                                 |
| Ultralytics code | `YOLO("yolo26n.pt")(image)` on the BGR array `cv_bridge` returns ([inference sources](../modes/predict.md#inference-sources)), and `Results.plot()` for the annotated frame                                                      |
| Runs on          | ROS 2 Humble, Jazzy and Lyrical and ROS 1 Noetic in the `ros:<distro>` Docker images on Linux x86-64, on the CPU; on an NVIDIA GPU, the Quickstart node and a TensorRT engine ran on Jazzy; arm64 and NVIDIA Jetson were not run |
| Vendor stack     | apt packages `cv_bridge` and `image_publisher`, and on ROS 1 [`ros_numpy`](https://github.com/eric-wieser/ros_numpy); `message_filters` comes with ROS; `cv_bridge` versions in the [Quickstart](#quickstart)                    |
| Tasks            | All seven through the Quickstart node; see [Supported Tasks](#supported-tasks)                                                                                                                                                   |

## Quickstart

You need a ROS installation: [ROS 2 Humble, Jazzy or Lyrical](https://docs.ros.org/en/jazzy/Installation.html) on its Ubuntu release, or [ROS 1 Noetic](https://wiki.ros.org/noetic/Installation/Ubuntu) on Ubuntu 20.04. Install `cv_bridge` and `image_publisher` from apt, and Ultralytics into a virtual environment that can still import the ROS Python packages:

=== "ROS 2"

    ```bash
    source /opt/ros/jazzy/setup.bash # or humble, lyrical
    sudo apt install python3-venv ros-$ROS_DISTRO-cv-bridge ros-$ROS_DISTRO-image-publisher
    python3 -m venv --system-site-packages ~/yolo-ros # sees the Python packages ROS installed with apt
    source ~/yolo-ros/bin/activate
    pip install ultralytics "numpy<2" "opencv-python<5" # Humble and Jazzy; on Lyrical drop "numpy<2"
    ```

=== "ROS 1 Noetic"

    ```bash
    source /opt/ros/noetic/setup.bash
    sudo apt install python3-venv ros-noetic-cv-bridge ros-noetic-image-publisher ros-noetic-ros-numpy
    python3 -m venv --system-site-packages ~/yolo-ros
    source ~/yolo-ros/bin/activate
    pip install ultralytics "numpy==1.23.5" "opencv-python<5"
    ```

The pins keep the apt `cv_bridge` working. Without them, `pip install ultralytics` resolved OpenCV 5.1.0 in all four environments, and the apt `cv_bridge`, built for OpenCV 4, failed with it. On Humble and Jazzy it also resolved NumPy 2.2.6 and 2.5.5, while their `cv_bridge` is built against NumPy 1.x. On Noetic it resolved NumPy 1.24.4, which the apt `ros_numpy` 0.0.5 cannot import. See [Limitations and Troubleshooting](#limitations-and-troubleshooting) for the exact errors.

| Distribution  | Ran on                                             | `cv_bridge` | Python  | NumPy  | OpenCV | PyTorch      |
| ------------- | -------------------------------------------------- | ----------- | ------- | ------ | ------ | ------------ |
| ROS 2 Jazzy   | `ros:jazzy@sha256:c7f97b40c5f3…`, Ubuntu 24.04.5   | 4.1.0       | 3.12.3  | 1.26.4 | 4.11.0 | 2.15.0+cu132 |
| ROS 2 Humble  | `ros:humble@sha256:a18afd4a42ad…`, Ubuntu 22.04.5  | 3.2.1       | 3.10.12 | 1.26.4 | 4.11.0 | 2.14.1+cu130 |
| ROS 2 Lyrical | `ros:lyrical@sha256:2c189bf7c377…`, Ubuntu 26.04.1 | 4.1.0       | 3.14.4  | 2.3.5  | 4.14.0 | 2.15.0+cu132 |
| ROS 1 Noetic  | `ros:noetic@sha256:72b8bc59035d…`, Ubuntu 20.04.6  | 1.16.2      | 3.8.10  | 1.23.5 | 4.14.0 | 2.4.1+cu121  |

All four ran `ultralytics` 8.4.231 on Linux x86-64; NumPy 1.26.4 on Jazzy comes from the Ubuntu package, which the `numpy<2` pin accepts.

Save the Ultralytics YOLO26 node as `yolo_node.py`. It subscribes to camera images, runs detection and publishes the annotated frames:

=== "ROS 2"

    ```python
    import rclpy
    from cv_bridge import CvBridge
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    from ultralytics import YOLO


    class UltralyticsNode(Node):
        """Run Ultralytics YOLO26 on camera images and publish the annotated frames."""

        def __init__(self):
            """Load the model once and connect the topics."""
            super().__init__("ultralytics")
            self.bridge = CvBridge()
            self.model = YOLO("yolo26n.pt")
            self.publisher = self.create_publisher(Image, "/ultralytics/detection/image", 5)
            self.create_subscription(Image, "/camera/color/image_raw", self.callback, qos_profile_sensor_data)

        def callback(self, message):
            """Detect objects in one frame and publish the frame with the boxes drawn."""
            image = self.bridge.imgmsg_to_cv2(message, desired_encoding="bgr8")  # Ultralytics expects BGR
            annotated = self.model(image)[0].plot()
            self.publisher.publish(self.bridge.cv2_to_imgmsg(annotated, encoding="bgr8", header=message.header))


    def main(args=None):
        """Start the node and process images until Ctrl+C."""
        rclpy.init(args=args)
        try:
            rclpy.spin(UltralyticsNode())
        except (KeyboardInterrupt, ExternalShutdownException):
            pass  # Ctrl+C


    if __name__ == "__main__":
        main()
    ```

=== "ROS 1 Noetic"

    ```python
    import rospy
    from cv_bridge import CvBridge
    from sensor_msgs.msg import Image

    from ultralytics import YOLO

    rospy.init_node("ultralytics")
    bridge = CvBridge()
    model = YOLO("yolo26n.pt")
    publisher = rospy.Publisher("/ultralytics/detection/image", Image, queue_size=5)


    def callback(message):
        """Detect objects in one frame and publish the frame with the boxes drawn."""
        image = bridge.imgmsg_to_cv2(message, desired_encoding="bgr8")  # Ultralytics expects BGR
        annotated = model(image)[0].plot()
        publisher.publish(bridge.cv2_to_imgmsg(annotated, encoding="bgr8", header=message.header))


    # queue_size=1 and a 16 MB buffer: process the newest frame instead of a growing backlog
    rospy.Subscriber("/camera/color/image_raw", Image, callback, queue_size=1, buff_size=2**24)
    rospy.spin()
    ```

Start the Ultralytics YOLO26 node, publish a test image, and check the output topic, each in its own terminal:

=== "ROS 2"

    ```bash
    # Terminal 1: start the node
    source /opt/ros/jazzy/setup.bash
    source ~/yolo-ros/bin/activate
    python3 yolo_node.py

    # Terminal 2: publish the bus.jpg that ships with Ultralytics as the camera image when no camera is connected
    source /opt/ros/jazzy/setup.bash
    source ~/yolo-ros/bin/activate
    IMAGE=$(python3 -c "from ultralytics.utils import ASSETS; print(ASSETS / 'bus.jpg')" | tail -n 1)
    ros2 run image_publisher image_publisher_node "$IMAGE" --ros-args -r image_raw:=/camera/color/image_raw

    # Terminal 3: print each annotated frame without its pixel data
    source /opt/ros/jazzy/setup.bash
    ros2 topic echo /ultralytics/detection/image --qos-reliability reliable --no-arr
    ```

=== "ROS 1 Noetic"

    ```bash
    # Terminal 1: start the ROS master
    source /opt/ros/noetic/setup.bash
    roscore

    # Terminal 2: start the node
    source /opt/ros/noetic/setup.bash
    source ~/yolo-ros/bin/activate
    python3 yolo_node.py

    # Terminal 3: publish the bus.jpg that ships with Ultralytics as the camera image when no camera is connected
    source /opt/ros/noetic/setup.bash
    source ~/yolo-ros/bin/activate
    IMAGE=$(python3 -c "from ultralytics.utils import ASSETS; print(ASSETS / 'bus.jpg')" | tail -n 1)
    rosrun image_publisher image_publisher "$IMAGE" __name:=image_publisher image_publisher/image_raw:=/camera/color/image_raw

    # Terminal 4: check that annotated frames arrive
    source /opt/ros/noetic/setup.bash
    rostopic hz /ultralytics/detection/image
    ```

The node logs `4 persons, 1 bus` for each frame. On ROS 2, terminal 3 prints the annotated frames, each with `encoding: bgr8`; on ROS 1, `rostopic hz` in terminal 4 reports the rate. The ROS 2 terminal 3 command subscribes with reliable QoS because `ros2 topic hz` subscribes best effort and, on Humble and Jazzy, missed most of these 810x1080 frames; see [Limitations and Troubleshooting](#limitations-and-troubleshooting). With a camera connected, skip the test image and remap the camera driver's color topic to `/camera/color/image_raw`, or change the topic name in the node. The [Intel RealSense ROS 2 wrapper](https://github.com/realsenseai/realsense-ros) publishes `/camera/camera/color/image_raw` by default.

## Supported Tasks

Every Ultralytics YOLO26 task runs in the Quickstart node: replace `yolo26n.pt` with the task's model and `Results.plot()` draws the task's output on the published frame.

| Task                             | Model              | Published frame shows                                                                                                 | Ran |
| -------------------------------- | ------------------ | --------------------------------------------------------------------------------------------------------------------- | --- |
| [Detect](../tasks/detect.md)     | `yolo26n.pt`       | Boxes with class names and confidences                                                                                | ✅  |
| [Segment](../tasks/segment.md)   | `yolo26n-seg.pt`   | Boxes and instance masks                                                                                              | ✅  |
| [Semantic](../tasks/semantic.md) | `yolo26n-sem.pt`   | A class color per pixel                                                                                               | ✅  |
| [Depth](../tasks/depth.md)       | `yolo26n-depth.pt` | A depth heat map blended over the frame                                                                               | ✅  |
| [Classify](../tasks/classify.md) | `yolo26n-cls.pt`   | The top-5 classes as text                                                                                             | ✅  |
| [Pose](../tasks/pose.md)         | `yolo26n-pose.pt`  | Boxes and skeleton keypoints                                                                                          | ✅  |
| [OBB](../tasks/obb.md)           | `yolo26n-obb.pt`   | Rotated boxes; run on [`boats.jpg`](https://ultralytics.com/images/boats.jpg), since the model detects aerial objects | ✅  |

Each row ran on ROS 2 Jazzy with 640x480 frames of the [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) `fr3/walking_xyz` sequence published at 30 Hz; the OBB row also ran with `boats.jpg` through the Quickstart run block.

## Export for ROS

The Quickstart node loads the `.pt` model, so nothing has to be exported. To run an [ONNX](../integrations/onnx.md), [OpenVINO](../integrations/openvino.md) or [TensorRT](../integrations/tensorrt.md) model instead, pass the exported file to `YOLO()` in the node, for example `YOLO("yolo26n.onnx")`.

Install the runtime packages that Ultralytics needs for ONNX and OpenVINO yourself, with the same pins as the Ultralytics install, before you export or load the model in the ROS virtual environment:

=== "ROS 2"

    ```bash
    source ~/yolo-ros/bin/activate
    pip install onnx onnxslim onnxruntime openvino "numpy<2" "opencv-python<5" # Humble and Jazzy; on Lyrical drop "numpy<2"
    yolo export model=yolo26n.pt format=onnx                                   # or format=openvino
    ```

=== "ROS 1 Noetic"

    ```bash
    source ~/yolo-ros/bin/activate
    pip install onnx onnxslim onnxruntime openvino "numpy==1.23.5" "opencv-python<5"
    yolo export model=yolo26n.pt format=onnx # or format=openvino
    ```

Without them, Ultralytics installs the missing packages itself on the first export or when it loads an ONNX model. On Jazzy, pip then upgraded NumPy to 2.x in the environment, and the next `cv_bridge` call crashed with `Segmentation fault (core dumped)`. With the pins, ONNX and OpenVINO exports ran and predicted in all four environments. For [TensorRT](../integrations/tensorrt.md) on an NVIDIA GPU, add `tensorrt-cu13` and `"nvidia-modelopt[onnx]>=0.48"` to the same `pip install`; an FP16 engine (`quantize=16`) exported and ran this way in the Jazzy environment. The format pages own the export arguments and precision options; inside the ROS environment, only the package installation differs.

## Use Ultralytics with ROS `sensor_msgs/Image`

The [`sensor_msgs/Image`](https://docs.ros.org/en/jazzy/p/sensor_msgs/msg/Image.html) message carries camera frames in ROS. The next node runs an Ultralytics YOLO26 detection model and a segmentation model on the same frames and publishes one annotated image topic for each.

<p align="center">
  <img width="100%" src="https://cdn.ul.run/i/5bddc48098ffe7f81fb8c8a0ff89abe3.avif" alt="Detection and Segmentation in ROS Gazebo">
</p>

=== "ROS 2"

    ```python
    import rclpy
    from cv_bridge import CvBridge
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    from ultralytics import YOLO


    class UltralyticsNode(Node):
        """Publish detection and segmentation results of Ultralytics YOLO26 as annotated images."""

        def __init__(self):
            """Load both models once and connect the topics."""
            super().__init__("ultralytics")
            self.bridge = CvBridge()
            self.detection_model = YOLO("yolo26m.pt")
            self.segmentation_model = YOLO("yolo26m-seg.pt")
            self.det_image_pub = self.create_publisher(Image, "/ultralytics/detection/image", 5)
            self.seg_image_pub = self.create_publisher(Image, "/ultralytics/segmentation/image", 5)
            self.create_subscription(Image, "/camera/color/image_raw", self.callback, qos_profile_sensor_data)

        def callback(self, message):
            """Run each model only while a node subscribes to its topic."""
            image = self.bridge.imgmsg_to_cv2(message, desired_encoding="bgr8")
            if self.det_image_pub.get_subscription_count():
                det_annotated = self.detection_model(image)[0].plot()
                self.det_image_pub.publish(self.bridge.cv2_to_imgmsg(det_annotated, "bgr8", header=message.header))
            if self.seg_image_pub.get_subscription_count():
                seg_annotated = self.segmentation_model(image)[0].plot()
                self.seg_image_pub.publish(self.bridge.cv2_to_imgmsg(seg_annotated, "bgr8", header=message.header))


    def main(args=None):
        """Start the node."""
        rclpy.init(args=args)
        try:
            rclpy.spin(UltralyticsNode())
        except (KeyboardInterrupt, ExternalShutdownException):
            pass  # Ctrl+C


    if __name__ == "__main__":
        main()
    ```

=== "ROS 1 Noetic"

    ```python
    import rospy
    from cv_bridge import CvBridge
    from sensor_msgs.msg import Image

    from ultralytics import YOLO

    rospy.init_node("ultralytics")
    bridge = CvBridge()
    detection_model = YOLO("yolo26m.pt")
    segmentation_model = YOLO("yolo26m-seg.pt")
    det_image_pub = rospy.Publisher("/ultralytics/detection/image", Image, queue_size=5)
    seg_image_pub = rospy.Publisher("/ultralytics/segmentation/image", Image, queue_size=5)


    def callback(message):
        """Run each model only while a node subscribes to its topic."""
        image = bridge.imgmsg_to_cv2(message, desired_encoding="bgr8")
        if det_image_pub.get_num_connections():
            det_annotated = detection_model(image)[0].plot()
            det_image_pub.publish(bridge.cv2_to_imgmsg(det_annotated, "bgr8", header=message.header))
        if seg_image_pub.get_num_connections():
            seg_annotated = segmentation_model(image)[0].plot()
            seg_image_pub.publish(bridge.cv2_to_imgmsg(seg_annotated, "bgr8", header=message.header))


    rospy.Subscriber("/camera/color/image_raw", Image, callback, queue_size=1, buff_size=2**24)
    rospy.spin()
    ```

View the two topics in [RViz](https://docs.ros.org/en/jazzy/Tutorials/Intermediate/RViz/RViz-User-Guide/RViz-User-Guide.html) or `rqt_image_view` (`sudo apt install ros-$ROS_DISTRO-rqt-image-view`; neither viewer was run for this page). Without a subscriber on either topic the node runs no inference; with one subscriber it runs only that model.

### Publish Detected Classes with `std_msgs/String`

Robots often need only the names of the objects in view, for example to stop when a person appears. This Ultralytics YOLO26 node publishes the class names of each frame as a [`std_msgs/String`](https://docs.ros.org/en/jazzy/p/std_msgs/msg/String.html):

=== "ROS 2"

    ```python
    import rclpy
    from cv_bridge import CvBridge
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image
    from std_msgs.msg import String

    from ultralytics import YOLO


    class ClassesNode(Node):
        """Publish the class names Ultralytics YOLO26 detects in each camera frame."""

        def __init__(self):
            """Load the model once and connect the topics."""
            super().__init__("ultralytics")
            self.bridge = CvBridge()
            self.detection_model = YOLO("yolo26m.pt")
            self.classes_pub = self.create_publisher(String, "/ultralytics/detection/classes", 5)
            self.create_subscription(Image, "/camera/color/image_raw", self.callback, qos_profile_sensor_data)

        def callback(self, message):
            """Publish the detected class names as one string."""
            image = self.bridge.imgmsg_to_cv2(message, desired_encoding="bgr8")
            result = self.detection_model(image)[0]
            names = [result.names[int(c)] for c in result.boxes.cls]
            self.classes_pub.publish(String(data=str(names)))


    def main(args=None):
        """Start the node."""
        rclpy.init(args=args)
        try:
            rclpy.spin(ClassesNode())
        except (KeyboardInterrupt, ExternalShutdownException):
            pass  # Ctrl+C


    if __name__ == "__main__":
        main()
    ```

=== "ROS 1 Noetic"

    ```python
    import rospy
    from cv_bridge import CvBridge
    from sensor_msgs.msg import Image
    from std_msgs.msg import String

    from ultralytics import YOLO

    rospy.init_node("ultralytics")
    bridge = CvBridge()
    detection_model = YOLO("yolo26m.pt")
    classes_pub = rospy.Publisher("/ultralytics/detection/classes", String, queue_size=5)


    def callback(message):
        """Publish the detected class names as one string."""
        image = bridge.imgmsg_to_cv2(message, desired_encoding="bgr8")
        result = detection_model(image)[0]
        names = [result.names[int(c)] for c in result.boxes.cls]
        classes_pub.publish(String(data=str(names)))


    rospy.Subscriber("/camera/color/image_raw", Image, callback, queue_size=1, buff_size=2**24)
    rospy.spin()
    ```

`ros2 topic echo /ultralytics/detection/classes` (`rostopic echo` on ROS 1) prints messages like `data: "['person', 'person', 'chair', 'tv', 'tv', 'keyboard', 'bottle', 'chair']"`.

## Use Ultralytics with ROS Depth Images

In addition to RGB images, ROS supports [depth images](https://en.wikipedia.org/wiki/Depth_map), which provide information about the distance of objects from the camera. Depth images are crucial for robotic applications such as obstacle avoidance, 3D mapping, and localization. If your robot has only an RGB camera, a [YOLO26 depth estimation](../tasks/depth.md) model can predict a depth map from a single image.

!!! tip "Obtaining Depth Images"

    Depth images can be obtained using various sensors:

    1. [Stereo Cameras](https://www.ultralytics.com/glossary/stereo-vision): Use two cameras to calculate depth based on image disparity.
    2. [Time-of-Flight (ToF) Cameras](https://en.wikipedia.org/wiki/Time-of-flight_camera): Measure the time light takes to return from an object.
    3. [Structured Light Sensors](https://en.wikipedia.org/wiki/Structured-light_3D_scanner): Project a pattern and measure its deformation on surfaces.

A depth image is a `sensor_msgs/Image` in one of the two encodings [REP 118](https://www.ros.org/reps/rep-0118.html) defines: `32FC1` holds meters and marks missing or out-of-range readings as NaN or ±Inf, and `16UC1` holds millimeters and marks them as 0. The next Ultralytics YOLO26 node pairs color and depth frames whose timestamps differ by at most 50 ms (`slop=0.05`), segments the color frame, and publishes the mean distance of each object's pixels, skipping pixels without a reading. It handles both encodings, and expects a depth image with the color image's resolution.

!!! warning "RGB-D Cameras"

    When working with depth images, it is essential to ensure that the RGB and depth images are correctly aligned. RGB-D cameras, such as the [Intel RealSense](https://www.realsenseai.com/) series, provide synchronized RGB and depth images, making it easier to combine information from both sources. If using separate RGB and depth cameras, it is crucial to calibrate them to ensure accurate alignment.

=== "ROS 2"

    ```python
    import message_filters
    import numpy as np
    import rclpy
    from cv_bridge import CvBridge
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image
    from std_msgs.msg import String

    from ultralytics import YOLO


    class DistanceNode(Node):
        """Publish the distance of each object Ultralytics YOLO26 segments, from an aligned depth image."""

        def __init__(self):
            """Load the model once and pair color and depth frames by timestamp."""
            super().__init__("ultralytics")
            self.bridge = CvBridge()
            self.segmentation_model = YOLO("yolo26m-seg.pt")
            self.distance_pub = self.create_publisher(String, "/ultralytics/detection/distance", 5)
            color = message_filters.Subscriber(self, Image, "/camera/color/image_raw", qos_profile=qos_profile_sensor_data)
            depth = message_filters.Subscriber(self, Image, "/camera/depth/image_raw", qos_profile=qos_profile_sensor_data)
            self.sync = message_filters.ApproximateTimeSynchronizer([color, depth], queue_size=5, slop=0.05)
            self.sync.registerCallback(self.callback)

        def callback(self, color_message, depth_message):
            """Average the depth inside each mask and publish 'name: distance' strings."""
            image = self.bridge.imgmsg_to_cv2(color_message, desired_encoding="bgr8")
            depth = self.bridge.imgmsg_to_cv2(depth_message, desired_encoding="passthrough").astype(np.float32)
            if depth_message.encoding == "16UC1":
                depth /= 1000  # 16UC1 depth is in millimeters, 32FC1 in meters
            result = self.segmentation_model(image, retina_masks=True)[0]  # masks at the original image resolution
            all_objects = []
            for index, cls in enumerate(result.boxes.cls):
                mask = result.masks.data[index].cpu().numpy() > 0.5
                obj = depth[mask]
                obj = obj[np.isfinite(obj) & (obj > 0)]  # drop pixels without a depth reading (0 or NaN)
                avg_distance = np.mean(obj) if len(obj) else np.inf
                all_objects.append(f"{result.names[int(cls)]}: {avg_distance:.2f}m")
            self.distance_pub.publish(String(data=str(all_objects)))


    def main(args=None):
        """Start the node."""
        rclpy.init(args=args)
        try:
            rclpy.spin(DistanceNode())
        except (KeyboardInterrupt, ExternalShutdownException):
            pass  # Ctrl+C


    if __name__ == "__main__":
        main()
    ```

=== "ROS 1 Noetic"

    ```python
    import message_filters
    import numpy as np
    import rospy
    from cv_bridge import CvBridge
    from sensor_msgs.msg import Image
    from std_msgs.msg import String

    from ultralytics import YOLO

    rospy.init_node("ultralytics")
    bridge = CvBridge()
    segmentation_model = YOLO("yolo26m-seg.pt")
    distance_pub = rospy.Publisher("/ultralytics/detection/distance", String, queue_size=5)


    def callback(color_message, depth_message):
        """Average the depth inside each mask and publish 'name: distance' strings."""
        image = bridge.imgmsg_to_cv2(color_message, desired_encoding="bgr8")
        depth = bridge.imgmsg_to_cv2(depth_message, desired_encoding="passthrough").astype(np.float32)
        if depth_message.encoding == "16UC1":
            depth /= 1000  # 16UC1 depth is in millimeters, 32FC1 in meters
        result = segmentation_model(image, retina_masks=True)[0]  # masks at the original image resolution
        all_objects = []
        for index, cls in enumerate(result.boxes.cls):
            mask = result.masks.data[index].cpu().numpy() > 0.5
            obj = depth[mask]
            obj = obj[np.isfinite(obj) & (obj > 0)]  # drop pixels without a depth reading (0 or NaN)
            avg_distance = np.mean(obj) if len(obj) else np.inf
            all_objects.append(f"{result.names[int(cls)]}: {avg_distance:.2f}m")
        distance_pub.publish(String(data=str(all_objects)))


    color = message_filters.Subscriber("/camera/color/image_raw", Image, queue_size=1, buff_size=2**24)
    depth = message_filters.Subscriber("/camera/depth/image_raw", Image, queue_size=1, buff_size=2**24)
    sync = message_filters.ApproximateTimeSynchronizer([color, depth], queue_size=5, slop=0.05)
    sync.registerCallback(callback)
    rospy.spin()
    ```

On a 640x480 RGB-D sequence the node publishes `['person: 1.42m', 'person: 2.04m', 'chair: 2.29m', ...]`; an object whose pixels all lack a reading reports `inf`, printed as `tv: infm`. With the RealSense ROS 2 wrapper, start the camera with `align_depth.enable:=true` and remap `/camera/depth/image_raw` to `/camera/camera/aligned_depth_to_color/image_raw`, so that depth pixels line up with color pixels.

## Use Ultralytics with ROS `sensor_msgs/PointCloud2`

<p align="center">
  <img width="100%" src="https://cdn.ul.run/i/27d4f01eaee71ee9f3754eb0ef5ea4aa.avif" alt="Detection and Segmentation in ROS Gazebo">
</p>

The [`sensor_msgs/PointCloud2`](https://docs.ros.org/en/jazzy/p/sensor_msgs/msg/PointCloud2.html) message carries 3D points, each with `x`, `y` and `z` coordinates and optional fields such as color. An RGB-D camera can publish an organized point cloud: one point per pixel, `height` rows by `width` columns, with the pixel color in an `rgb` field. Ultralytics YOLO26 segments the image those colors form, and each mask selects the 3D points of one object.

!!! warning "Reference frame"

    When working with `sensor_msgs/PointCloud2`, it's essential to consider the reference frame of the sensor from which the point cloud data was acquired. The point cloud is initially captured in the sensor's reference frame. You can determine this reference frame by listening to the `/tf_static` topic. However, depending on your specific application requirements, you might need to convert the point cloud into another reference frame. This transformation can be achieved using the `tf2_ros` package, which provides tools for managing coordinate frames and transforming data between them.

!!! tip "Obtaining Point clouds"

    Point Clouds can be obtained using various sensors:

    1. **LIDAR (Light Detection and Ranging)**: Uses laser pulses to measure distances to objects and create high-precision 3D maps.
    2. **Depth Cameras**: Capture depth information for each pixel, allowing for 3D reconstruction of the scene.
    3. **Stereo Cameras**: Use two or more cameras to obtain depth information through triangulation.
    4. **Structured Light Scanners**: Project a known pattern onto a surface and measure the deformation to calculate depth.

The Ultralytics YOLO26 node publishes the points of every segmented object as one `PointCloud2` on `/ultralytics/segmentation/points`, in the camera's frame, for RViz or a downstream node. The ROS 2 node reads the cloud with `sensor_msgs_py.point_cloud2.read_points_numpy`, which needs `x`, `y`, `z` and `rgb` fields of one data type, such as `FLOAT32`. To analyze the points in Python, pass that array to [Open3D](https://github.com/isl-org/Open3D) (`o3d.utility.Vector3dVector`); Open3D was not run for this page.

=== "ROS 2"

    ```python
    import numpy as np
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import PointCloud2
    from sensor_msgs_py import point_cloud2

    from ultralytics import YOLO


    class PointCloudNode(Node):
        """Segment an organized point cloud with Ultralytics YOLO26 and publish the object points."""

        def __init__(self):
            """Load the model once and connect the topics."""
            super().__init__("ultralytics")
            self.segmentation_model = YOLO("yolo26m-seg.pt")
            self.objects_pub = self.create_publisher(PointCloud2, "/ultralytics/segmentation/points", 5)
            self.create_subscription(PointCloud2, "/camera/depth/points", self.callback, qos_profile_sensor_data)

        def callback(self, message):
            """Build a BGR image from the cloud colors, segment it, and keep the 3D points inside the masks."""
            points = point_cloud2.read_points_numpy(message, field_names=("x", "y", "z", "rgb"), skip_nans=False)
            points = points.reshape(message.height, message.width, 4)  # needs an organized cloud (height > 1)
            xyz = points[..., :3]
            rgb = points[..., 3].copy().view(np.uint32)  # the float32 'rgb' field packs 0x00RRGGBB
            image = np.dstack([rgb & 255, (rgb >> 8) & 255, (rgb >> 16) & 255]).astype(np.uint8)  # BGR order
            result = self.segmentation_model(image, retina_masks=True)[0]  # masks at the original image resolution
            if result.masks is None:
                return
            objects = []
            for index, cls in enumerate(result.boxes.cls):
                mask = result.masks.data[index].cpu().numpy() > 0.5
                obj_xyz = xyz[mask]
                obj_xyz = obj_xyz[np.isfinite(obj_xyz).all(axis=1)]  # drop points without a depth reading
                objects.append(obj_xyz)
                if len(obj_xyz):
                    x, y, z = obj_xyz.mean(axis=0)
                    self.get_logger().info(
                        f"{result.names[int(cls)]}: {len(obj_xyz)} points, center ({x:.2f}, {y:.2f}, {z:.2f}) m"
                    )
            cloud = point_cloud2.create_cloud_xyz32(message.header, np.concatenate(objects))
            self.objects_pub.publish(cloud)


    def main(args=None):
        """Start the node."""
        rclpy.init(args=args)
        try:
            rclpy.spin(PointCloudNode())
        except (KeyboardInterrupt, ExternalShutdownException):
            pass  # Ctrl+C


    if __name__ == "__main__":
        main()
    ```

=== "ROS 1 Noetic"

    ```python
    import numpy as np
    import ros_numpy
    import rospy
    from sensor_msgs import point_cloud2
    from sensor_msgs.msg import PointCloud2

    from ultralytics import YOLO

    rospy.init_node("ultralytics")
    segmentation_model = YOLO("yolo26m-seg.pt")
    objects_pub = rospy.Publisher("/ultralytics/segmentation/points", PointCloud2, queue_size=5)


    def callback(message):
        """Build a BGR image from the cloud colors, segment it, and keep the 3D points inside the masks."""
        pc_array = ros_numpy.point_cloud2.pointcloud2_to_array(message)  # (height, width) for an organized cloud
        split = ros_numpy.point_cloud2.split_rgb_field(pc_array)
        image = np.dstack([split["b"], split["g"], split["r"]])  # BGR order
        xyz = ros_numpy.point_cloud2.get_xyz_points(pc_array, remove_nans=False)
        result = segmentation_model(image, retina_masks=True)[0]  # masks at the original image resolution
        if result.masks is None:
            return
        objects = []
        for index, cls in enumerate(result.boxes.cls):
            mask = result.masks.data[index].cpu().numpy() > 0.5
            obj_xyz = xyz[mask]
            obj_xyz = obj_xyz[np.isfinite(obj_xyz).all(axis=1)]  # drop points without a depth reading
            objects.append(obj_xyz)
            if len(obj_xyz):
                x, y, z = obj_xyz.mean(axis=0)
                rospy.loginfo(f"{result.names[int(cls)]}: {len(obj_xyz)} points, center ({x:.2f}, {y:.2f}, {z:.2f}) m")
        objects_pub.publish(point_cloud2.create_cloud_xyz32(message.header, np.concatenate(objects)))


    rospy.Subscriber("/camera/depth/points", PointCloud2, callback, queue_size=1, buff_size=2**24)
    rospy.spin()
    ```

On a 640x480 organized cloud the node logs `person: 45981 points, center (0.59, 0.02, 1.37) m`. A LiDAR or an unorganized cloud (`height` 1) has no image to segment: the RealSense ROS 2 wrapper publishes an organized cloud only with `pointcloud.enable:=true pointcloud.ordered_pc:=true`, on `/camera/camera/depth/color/points`; remap it to `/camera/depth/points`.

<p align="center">
  <img width="100%" src="https://cdn.ul.run/i/64dcd540f380254f5a98e570b34c64f2.avif" alt="Point cloud segmentation with Ultralytics YOLO">
</p>

## Performance

These are the conditions under which the Quickstart node keeps up with a camera, measured on ROS 2 Jazzy with 640x480 frames published at 30 Hz by a reliable publisher, the node pinned to 8 CPUs of an AMD EPYC 9655 or using an NVIDIA RTX PRO 6000 Blackwell Server Edition, two passes each:

- **Inference time decides whether the node keeps up.** A frame arrives every 33 ms; YOLO26n and YOLO26s on the 8 CPUs and YOLO26n, YOLO26s and YOLO26m on the GPU stayed below it, and their published frames were about 40 ms old or less. YOLO26m on the CPU took longer per frame than the camera period, so frames waited in the subscription queue and the median age of published frames rose to 60 ms or more.
- **Best effort drops frames before inference.** Even when inference kept up, the `qos_profile_sensor_data` subscription received fewer frames than the camera sent; see the QoS entry in [Limitations and Troubleshooting](#limitations-and-troubleshooting).
- **Detection and segmentation in one node add up.** On the CPU, the node in [`sensor_msgs/Image`](#use-ultralytics-with-ros-sensor_msgsimage) runs YOLO26m and YOLO26m-seg on each frame and processed fewer frames than YOLO26m alone.

When frames queue up, use a lighter model, a GPU or an [exported model](#export-for-ros).

## Limitations and Troubleshooting

- **`KeyError: 16` in `cv2_to_imgmsg`**: OpenCV 5 from pip is installed in the environment, and the apt `cv_bridge`, built for OpenCV 4, does not know its type numbers. This happened on all four distributions. Run `pip install "opencv-python<5"` in the environment.
- **`A module that was compiled using NumPy 1.x cannot be run in`** NumPy 2.x.x, **or `Segmentation fault (core dumped)`**: NumPy 2 is installed in the environment on Humble or Jazzy, whose `cv_bridge` is built against NumPy 1.x. Run `pip install "numpy<2"`; see [Export for ROS](#export-for-ros) for the packages an export installs.
- **`AttributeError: module 'numpy' has no attribute 'float'`**: on ROS 1 Noetic, the apt `ros_numpy` 0.0.5 uses `np.float`, which NumPy 1.24 removed. Run `pip install "numpy==1.23.5"` in the environment.
- **`ERROR: No matching distribution found for ros_numpy`**: `ros_numpy` is not on PyPI. ROS 1 installs it with `sudo apt install ros-noetic-ros-numpy`; the ROS 2 examples on this page do not need it.
- **`ModuleNotFoundError: No module named 'yaml'`** (Jazzy, Noetic) **or `No module named 'em'`** (Lyrical) on `import rclpy` or `import rospy`: the virtual environment was created without `--system-site-packages`, so it cannot import the Python packages ROS installed with apt. Create it again as in the [Quickstart](#quickstart).
- **`ModuleNotFoundError: No module named 'ultralytics'` from `ros2 run`**: colcon writes `#!/usr/bin/python3` into the scripts of an `ament_python` package, so `ros2 run` starts the system Python instead of the virtual environment, even when you build with the environment active. Add these lines to the package's `setup.cfg` and rebuild:

    ```ini
    [build_scripts]
    executable = /usr/bin/env python3
    ```

    Then run `ros2 run` with the environment active. This ran on Jazzy and Humble.

- **Fewer annotated frames than the camera sends**: `qos_profile_sensor_data` subscribes with best-effort reliability, which drops large frames. With the default `rmw_fastrtps_cpp` middleware and a reliable 30 Hz 640x480 publisher on the same host, the Quickstart node received 17 to 26 frames per second on Humble, Jazzy and Lyrical, and 30 or more with a reliable subscription (`self.create_subscription(Image, topic, self.callback, 10)`). A reliable subscription receives nothing from a best-effort publisher and logs `offering incompatible QoS. No messages will be received from it. Last incompatible policy: RELIABILITY`, so keep `qos_profile_sensor_data` when the camera publishes best effort.
- **Not run**: arm64 hosts and [NVIDIA Jetson](nvidia-jetson.md), ROS 2 Rolling, and Windows and macOS. The examples ran in the `ros:<distro>` Docker images on Linux x86-64.

For other Ultralytics errors, see the [Common Issues guide](yolo-common-issues.md).

## About ROS

ROS is maintained by [Open Robotics](https://www.openrobotics.org/) and released as numbered distributions, each tied to an Ubuntu release; [REP 2000](https://www.ros.org/reps/rep-2000.html) lists the ROS 2 support windows. ROS 2 replaces ROS 1, whose last distribution, Noetic, reached its end of life in May 2025 ([ROS 1 distributions](https://wiki.ros.org/Distributions)).

???+ note "ROS 1 vs. ROS 2"

    While ROS 1 provided a solid foundation for robotic development, ROS 2 addresses its shortcomings by offering:

    - **Real-time Performance**: Improved support for real-time systems and deterministic behavior.
    - **Security**: Enhanced security features for safe and reliable operation in various environments.
    - **Scalability**: Better support for multi-robot systems and large-scale deployments.
    - **Cross-platform Support**: Expanded compatibility with various operating systems beyond Linux, including Windows and macOS.
    - **Flexible Communication**: Use of DDS for more flexible and efficient inter-process communication.

The original ROS 1 examples were developed with the [ROSbot Noetic environment](https://github.com/francesco-mttl/rosbot_ros/tree/noetic), a fork of the [ROSbot ROS repository](https://github.com/husarion/rosbot_ros).

<p align="center">
  <img width="50%" src="https://cdn.ul.run/i/d64082c887f43fb28afc113e3e9a8494.avif" alt="Husarion ROSbot 2 PRO autonomous robot platform">
</p>

## FAQ

### How do I run Ultralytics YOLO26 in a ROS 2 node?

Ultralytics YOLO26 runs in a ROS 2 node through `rclpy`: install Ultralytics in a virtual environment created with `--system-site-packages`, with the NumPy and OpenCV pins from the [Quickstart](#quickstart), convert each `sensor_msgs/Image` with `cv_bridge` to a BGR array, and pass it to `YOLO()`. The Quickstart node publishes the annotated frames; the [`sensor_msgs/Image`](#use-ultralytics-with-ros-sensor_msgsimage) section adds segmentation and class names.

### Why does `cv_bridge` fail after `pip install ultralytics`?

The apt `cv_bridge` that Ultralytics YOLO26 nodes use is built for OpenCV 4 (and, on Humble and Jazzy, NumPy 1.x), so OpenCV 5 or NumPy 2 in the virtual environment breaks it; the [Quickstart](#quickstart) install line pins both per distribution, and [Limitations and Troubleshooting](#limitations-and-troubleshooting) quotes each error.

### Does Ultralytics YOLO26 work with ROS 1 Noetic?

Ultralytics YOLO26 works with ROS 1 Noetic: every example on this page has a ROS 1 Noetic tab, and each ran on Noetic with the versions in the [Quickstart](#quickstart) table. Noetic is past its end of life (see [About ROS](#about-ros)), so new robots should use a ROS 2 distribution.

### How do I get the distance to a detected object in ROS?

Ultralytics YOLO26 segments the color frame, and the depth image supplies the distance of each mask's pixels: the [depth images](#use-ultralytics-with-ros-depth-images) node pairs color and depth frames with `message_filters`, converts `16UC1` millimeters to meters, skips pixels without a reading and publishes the mean distance per object. For 3D positions, the [point cloud](#use-ultralytics-with-ros-sensor_msgspointcloud2) node selects the points of each mask.
