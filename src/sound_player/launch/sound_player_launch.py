from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():

    package_dir = get_package_share_directory('sound_player')

    config_file = os.path.join(
        package_dir,
        'config',
        'sounds.yaml'
    )

    return LaunchDescription([
        Node(
            package='sound_player',
            executable='sound_player_node',
            name='sound_player_node',
            output='screen',
            parameters=[config_file]
        )
    ])
