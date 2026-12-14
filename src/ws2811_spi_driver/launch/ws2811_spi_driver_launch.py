import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():

    config_path = os.path.join(
        get_package_share_directory('ws2811_spi_driver'),
        'config',
        'ws2811_spi_driver.yaml',
    )
    return LaunchDescription([
        DeclareLaunchArgument(
            'config', default_value=config_path,
            description='Parameter file for ws2811_spi_driver_node.'),
        Node(
            package='ws2811_spi_driver',
            executable='ws2811_node',
            name='ws2811_spi_driver_node',
            output='screen',
            parameters=[LaunchConfiguration('config')],
        ),
    ])