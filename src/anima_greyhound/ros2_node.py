"""ROS2 node bridging a sensor_msgs/Image topic through GREYHOUND.

The node subscribes to an input image topic (``/camera/image_raw`` by
default), runs the ZoomDet + YOLO26 inference path, and publishes:

    - ``/greyhound/detections``  (vision_msgs/Detection2DArray if available,
       otherwise a diagnostic_msgs/KeyValue message with JSON payload)
    - ``/greyhound/zoomed``      (sensor_msgs/Image, the warped image used
       by the detector — useful for debugging the zoom front-end)

rclpy and the vision_msgs packages are imported lazily. That way the node
file is importable for static analysis and tests even on machines without
the ROS2 Jazzy runtime installed. Launch from:

    ros2 run anima_greyhound greyhound_node --ros-args \
        -p config_path:=/app/configs/default.toml

or use the provided launch file.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

try:  # ROS2 is optional at import time.
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import Image
    from std_msgs.msg import String
    _HAS_ROS = True
except ImportError:  # pragma: no cover - runtime-only
    rclpy = None  # type: ignore[assignment]
    Node = object  # type: ignore[assignment,misc]
    _HAS_ROS = False


@dataclass(slots=True)
class GreyhoundTopics:
    input_image: str = "/camera/image_raw"
    output_detections: str = "/greyhound/detections"
    output_zoomed: str = "/greyhound/zoomed"


def _image_msg_to_numpy(msg) -> np.ndarray:
    """Minimal bgr8 image decoder to avoid depending on cv_bridge in unit tests."""

    if msg.encoding not in {"bgr8", "rgb8"}:
        raise ValueError(f"Unsupported encoding: {msg.encoding}")
    data = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
    if msg.encoding == "rgb8":
        data = data[..., ::-1]
    return data.copy()


def _numpy_to_image_msg(array: np.ndarray, header) -> "Image":
    msg = Image()
    msg.header = header
    msg.height = array.shape[0]
    msg.width = array.shape[1]
    msg.encoding = "bgr8"
    msg.is_bigendian = 0
    msg.step = array.shape[1] * 3
    msg.data = array.astype(np.uint8).tobytes()
    return msg


class GreyhoundNode(Node):  # pragma: no cover - needs rclpy
    def __init__(self) -> None:
        if not _HAS_ROS:
            raise RuntimeError("rclpy is required to instantiate GreyhoundNode")
        super().__init__("greyhound_node")

        self.declare_parameter("config_path", "configs/default.toml")
        self.declare_parameter("dry_run", False)
        self.topics = GreyhoundTopics()

        config_path = (
            self.get_parameter("config_path").get_parameter_value().string_value
        )
        self.dry_run = bool(
            self.get_parameter("dry_run").get_parameter_value().bool_value
        )
        from .config import load_config
        from .model import YOLO26ZoomDetector

        self.config = load_config(config_path)
        self.detector = YOLO26ZoomDetector(self.config)

        self.det_pub = self.create_publisher(String, self.topics.output_detections, 10)
        self.zoom_pub = self.create_publisher(Image, self.topics.output_zoomed, 10)
        self.sub = self.create_subscription(
            Image, self.topics.input_image, self.on_image, 10
        )
        self.get_logger().info(
            f"GREYHOUND node up on {self.topics.input_image} "
            f"(dry_run={self.dry_run})"
        )

    def on_image(self, msg: "Image") -> None:
        frame = _image_msg_to_numpy(msg)
        zoom_out = self.detector.zoom_only(frame)
        self.zoom_pub.publish(_numpy_to_image_msg(zoom_out.zoomed_image, msg.header))

        payload: dict = {
            "backend": zoom_out.backend,
            "input_hw": list(frame.shape[:2]),
            "zoomed_hw": list(zoom_out.zoomed_image.shape[:2]),
            "dry_run": self.dry_run,
        }
        if not self.dry_run:
            try:
                results = self.detector.predict(frame)
                dets = []
                for r in results or []:
                    if hasattr(r, "boxes") and r.boxes is not None:
                        for b, s, c in zip(
                            r.boxes.xyxy.detach().cpu().numpy().tolist(),
                            r.boxes.conf.detach().cpu().numpy().tolist(),
                            r.boxes.cls.detach().cpu().numpy().astype(int).tolist(),
                            strict=False,
                        ):
                            dets.append({"xyxy": b, "score": float(s), "class": int(c)})
                payload["detections"] = dets
            except Exception as exc:
                payload["detector_error"] = str(exc)

        self.det_pub.publish(String(data=json.dumps(payload)))


def main() -> None:  # pragma: no cover - entrypoint
    if not _HAS_ROS:
        raise SystemExit("rclpy is not installed; cannot run GREYHOUND ROS2 node")
    rclpy.init()
    node = GreyhoundNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
