"""Start ramp_node with this car's sizes (docs/ramps.md). Cannot move the car.

The drivers start it themselves with ramps:=true. On its own it only shows what the car makes of a ramp, which is how to push
the car over one by hand before anything drives it:

    ros2 launch ramp_support ramp_launch.py                      # needs bringup, vehicle_state_launch.py and, on car 2,
    ros2 topic echo /ramp/state                                  # racerbot_launch's camera_launch.py running
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from racerbot_car.layers import launch_car_id, layered
from racerbot_car.profile import CameraRealSense, load_profile


def generate_launch_description():
    car_id = launch_car_id()
    config = os.path.join(get_package_share_directory('ramp_support'), 'config', 'ramps.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('ramp_map_yaml', default_value='',
                              description="The course map's yaml, for ramps marked in <map>_ramps.yaml beside it. Empty: none."),
        Node(package='ramp_support', executable='ramp_node', name='ramp_node', output='screen',
             parameters=[*layered(config, 'ramps.yaml', car_id), {
                 'has_depth_camera': isinstance(load_profile(car_id).camera, CameraRealSense),
                 'map_yaml': LaunchConfiguration('ramp_map_yaml')}]),
    ])
