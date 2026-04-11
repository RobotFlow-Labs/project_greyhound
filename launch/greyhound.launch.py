"""ROS2 launch file for the GREYHOUND detection bridge.

Usage:
    ros2 launch anima_greyhound greyhound.launch.py
    ros2 launch anima_greyhound greyhound.launch.py dry_run:=true

Parameters:
    config_path — path to a GREYHOUND TOML config
    dry_run     — skip detector forward pass and publish zoom metadata only
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    config_arg = DeclareLaunchArgument(
        "config_path",
        default_value="configs/default.toml",
        description="Path to the GREYHOUND TOML config",
    )
    dry_run_arg = DeclareLaunchArgument(
        "dry_run",
        default_value="false",
        description="Skip detector forward pass and publish zoom metadata only",
    )

    node = Node(
        package="anima_greyhound",
        executable="greyhound_node",
        name="greyhound_node",
        output="screen",
        parameters=[
            {
                "config_path": LaunchConfiguration("config_path"),
                "dry_run": LaunchConfiguration("dry_run"),
            }
        ],
    )

    return LaunchDescription([config_arg, dry_run_arg, node])
