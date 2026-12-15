"""One command for the live demo:

    ros2 launch pde3802_pose pose_demo.launch.py
    ros2 launch pde3802_pose pose_demo.launch.py rviz:=false
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

SRC = '/root/ros2_ws/src/pde3802_pose'


def generate_launch_description():
    config = LaunchConfiguration('config_file')
    rviz = LaunchConfiguration('rviz')
    inference_interval = LaunchConfiguration('inference_interval')
    rviz_cfg = os.path.join(SRC, 'rviz', 'pose_demo.rviz')
    rviz_args = ['-d', rviz_cfg] if os.path.exists(rviz_cfg) else []

    return LaunchDescription([
        DeclareLaunchArgument('config_file', default_value=os.path.join(SRC, 'config', 'objects.yaml')),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('inference_interval', default_value='1'),

        # camera_link (x forward, y left, z up) -> camera_optical_frame (z forward, x right, y down)
        Node(package='tf2_ros', executable='static_transform_publisher',
             arguments=['--frame-id', 'camera_link', '--child-frame-id', 'camera_optical_frame',
                        '--roll', '-1.5708', '--pitch', '0', '--yaw', '-1.5708']),

        Node(package='pde3802_pose', executable='object_pose_node', output='screen',
             parameters=[{'config_file': config, 'inference_interval': ParameterValue(inference_interval, value_type=int)}]),

        Node(package='rviz2', executable='rviz2', arguments=rviz_args,
             condition=IfCondition(rviz)),
    ])