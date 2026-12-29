"""
ROS 2 node: camera images in, tracked people out.

Subscribes:  image         sensor_msgs/Image (bgr8 or rgb8)
Publishes:   tracks        vision_msgs/Detection2DArray, `id` is the person's ID
             tracks_image  sensor_msgs/Image with the boxes drawn in

Parameters:  detector      fast, accurate or mog2
             compensate    move the boxes on to "now" (default: true)
             frame_time    seconds that count as one frame for the motion model
             output_video  optional .avi file for the drawn images

The queue holds one image. While the detector is busy, older images are dropped,
so the node always works on the newest one and never falls behind.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.online import OnlineTracker  # noqa: E402
from src.video import create_video  # noqa: E402
from src.visualize import draw_tracks  # noqa: E402

NEWEST_ONLY = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)


def image_to_array(msg: Image) -> np.ndarray:
    if msg.encoding not in ("bgr8", "rgb8"):
        raise ValueError(f"Unsupported image encoding: {msg.encoding}")
    # A row can be longer than the image (msg.step), so cut off the rest.
    rows = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
    image = rows[:, : msg.width * 3].reshape(msg.height, msg.width, 3)
    return image.copy() if msg.encoding == "bgr8" else image[:, :, ::-1].copy()


def array_to_image(image: np.ndarray, header) -> Image:
    msg = Image(header=header, encoding="bgr8")
    msg.height, msg.width = image.shape[:2]
    msg.step = 3 * msg.width
    msg.data = image.tobytes()
    return msg


class TrackerNode(Node):
    def __init__(self) -> None:
        super().__init__("person_tracker")
        detector = self.declare_parameter("detector", "fast").value
        frame_time = self.declare_parameter("frame_time", 0.1).value
        self.compensate = self.declare_parameter("compensate", True).value
        self.output_video = self.declare_parameter("output_video", "").value

        self.tracker = OnlineTracker(detector, frame_time)
        self.writer = None
        self.images = 0
        self.busy = 0.0

        self.tracks_pub = self.create_publisher(Detection2DArray, "tracks", 10)
        self.image_pub = self.create_publisher(Image, "tracks_image", 1)
        self.create_subscription(Image, "image", self.on_image, NEWEST_ONLY)
        self.create_timer(5.0, self.report)
        self.get_logger().info(f"Ready, detector: {detector}")

    def on_image(self, msg: Image) -> None:
        start = self.get_clock().now()
        frame = image_to_array(msg)
        taken = Time.from_msg(msg.header.stamp)
        tracks = self.tracker.step(frame, taken.nanoseconds / 1e9)
        now = self.get_clock().now()

        self.images += 1
        self.busy += (now - start).nanoseconds / 1e9

        # The detector needed some time, and the people did not wait for it.
        age = (now - taken).nanoseconds / 1e9 if self.compensate else 0.0
        result = Detection2DArray(header=msg.header)
        if self.compensate:
            result.header.stamp = now.to_msg()
        for track in tracks:
            cx, cy, w, h = self.tracker.box_after(track, age)
            person = Detection2D(header=result.header, id=str(track.id))
            person.bbox.center.position.x = float(cx)
            person.bbox.center.position.y = float(cy)
            person.bbox.size_x, person.bbox.size_y = float(w), float(h)
            kind = ObjectHypothesisWithPose()
            kind.hypothesis.class_id = "person"
            kind.hypothesis.score = 1.0
            person.results.append(kind)
            result.detections.append(person)
        self.tracks_pub.publish(result)
        self.publish_drawing(frame, tracks, msg.header)

    def publish_drawing(self, frame: np.ndarray, tracks, header) -> None:
        if not self.output_video and self.image_pub.get_subscription_count() == 0:
            return
        draw_tracks(frame, tracks)
        self.image_pub.publish(array_to_image(frame, header))
        if self.output_video:
            if self.writer is None:
                Path(self.output_video).parent.mkdir(parents=True, exist_ok=True)
                size = (frame.shape[1], frame.shape[0])
                self.writer = create_video(self.output_video, 10.0, size)
            self.writer.write(frame)

    def report(self) -> None:
        if self.images:
            ms = 1000 * self.busy / self.images
            self.get_logger().info(f"{self.images / 5:.1f} images/s, {ms:.0f} ms each")
        self.images, self.busy = 0, 0.0

    def close(self) -> None:
        if self.writer is not None:
            self.writer.release()


def main() -> None:
    rclpy.init()
    node = TrackerNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
