"""Starts the video "camera" and the tracker, and stops when the video ends.

    ros2 launch ros2/demo.launch.py video:=data/real_video.mp4 detector:=mog2
"""

from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, Shutdown
from launch.substitutions import LaunchConfiguration

HERE = Path(__file__).resolve().parent


def generate_launch_description() -> LaunchDescription:
    def value(name: str) -> list:
        return [name, ":=", LaunchConfiguration(name)]

    return LaunchDescription([
        DeclareLaunchArgument("video", default_value="data/real_video.mp4"),
        DeclareLaunchArgument("detector", default_value="mog2"),
        DeclareLaunchArgument(
            "output_video", default_value="outputs/ros2/tracked.avi"
        ),
        ExecuteProcess(
            cmd=[
                "python3", str(HERE / "tracker_node.py"), "--ros-args",
                "-p", value("detector"), "-p", value("output_video"),
            ],
            output="screen",
        ),
        ExecuteProcess(
            cmd=[
                "python3", str(HERE / "video_node.py"), "--ros-args",
                "-p", value("video"),
            ],
            output="screen",
            on_exit=Shutdown(),
        ),
    ])
