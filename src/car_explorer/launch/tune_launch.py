"""Start the venue tuner as the control layer, on top of bringup_launch.py.

    ros2 launch car_explorer tune_launch.py venue:=atrium

THIS NODE DRIVES THE CAR on /drive while LB is held, up to its grip limit. Never run it beside teleop_launch.py or
another driving node. docs/venue-tuner.md.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from racerbot_car.layers import launch_car_id


def generate_launch_description():
    config = os.path.join(get_package_share_directory('car_explorer'), 'config')
    imu = os.path.join(get_package_share_directory('imu_bridge'), 'launch', 'vehicle_state_launch.py')
    text = lambda name: ParameterValue(LaunchConfiguration(name), value_type=str)  # noqa: E731
    number = lambda name: ParameterValue(LaunchConfiguration(name), value_type=float)  # noqa: E731
    return LaunchDescription([
        DeclareLaunchArgument('venue', description='Where the car is, for the name on the settings: venue:=atrium'),
        DeclareLaunchArgument('imu', default_value='true', description='Start the IMU stack; false if it already runs'),
        DeclareLaunchArgument('circle_radius', default_value='1.0', description='m, 0.9 needs a little less room'),
        DeclareLaunchArgument('settings_margin', default_value='0.85',
                              description='share of the measured limit the drivers may use, 0.70 to 0.95'),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(imu), launch_arguments={'hardware': 'true'}.items(),
                                 condition=IfCondition(LaunchConfiguration('imu'))),
        Node(package='car_explorer', executable='venue_tuner_node', name='venue_tuner', output='screen',
             parameters=[os.path.join(config, 'venue_tuner.yaml'),
                         os.path.join(config, f'venue_tuner_{launch_car_id()}.yaml'),
                         {'venue': text('venue'), 'circle_radius': number('circle_radius'),
                          'settings_margin': number('settings_margin')}]),
    ])
