"""
ROS 2 node: plays a video as if it were a live camera.

Publishes:   image   sensor_msgs/Image
Parameters:  video   path of the video
             loop    start again at the end (default: false)
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.video import open_video  # noqa: E402


class VideoNode(Node):
    def __init__(self) -> None:
        super().__init__("video_camera")
        self.path = self.declare_parameter("video", "data/real_video.mp4").value
        self.loop = self.declare_parameter("loop", False).value
        self.cap = open_video(self.path)
        self.sent = 0
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.publisher = self.create_publisher(Image, "image", qos)
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 10.0
        self.create_timer(1.0 / fps, self.send)
        self.get_logger().info(f"Playing {self.path} at {fps:.0f} images/s")

    def send(self) -> None:
        if self.sent == 0 and self.publisher.get_subscription_count() == 0:
            return  # Wait until the tracker is ready.
        ok, frame = self.cap.read()
        if not ok:
            if not self.loop:
                self.get_logger().info(f"Finished, {self.sent} images sent")
                raise SystemExit
            self.cap = open_video(self.path)
            return
        msg = Image(encoding="bgr8")
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "camera"
        msg.height, msg.width = frame.shape[:2]
        msg.step = 3 * msg.width
        msg.data = frame.tobytes()
        self.publisher.publish(msg)
        self.sent += 1


def main() -> None:
    rclpy.init()
    node = VideoNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
