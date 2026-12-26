"""Start the staged autotester as the control layer, on top of bringup_launch.py.

    ros2 launch car_explorer autotest_launch.py                    # stages 1-4 on the floor
    ros2 launch car_explorer autotest_launch.py wheels_off:=true   # stage 0, car on a stand

THIS NODE DRIVES THE CAR on /drive while LB is held. Never run it beside
teleop_launch.py or another driving node. docs/autotester.md.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    config = os.path.join(get_package_share_directory('car_explorer'), 'config', 'car_autotest.yaml')
    args = [
        DeclareLaunchArgument('wheels_off', default_value='false',
                              description='true: stage 0 only, with the car on a stand'),
        DeclareLaunchArgument('speed_cap', default_value='3.0', description='m/s, at most 5.0'),
    ]
    return LaunchDescription(args + [
        Node(package='car_explorer', executable='autotest_node', name='car_autotest', output='screen',
             parameters=[config, {
                 'wheels_off': ParameterValue(LaunchConfiguration('wheels_off'), value_type=bool),
                 'speed_cap': ParameterValue(LaunchConfiguration('speed_cap'), value_type=float)}]),
    ])
