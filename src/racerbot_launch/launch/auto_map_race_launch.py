"""One-command autonomous course discovery followed by pure-pursuit racing."""

import os

from ament_index_python.packages import get_package_share_directory
from gap_follow.speed_overrides import mapping_speed_overrides
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription,
                            OpaqueFunction)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from pure_pursuit import time_trial
from racerbot_car.layers import effective_values, layered, launch_car_id
from racerbot_car.paths import data_dir


def generate_launch_description():
    car_id = launch_car_id()
    opponent_arg = DeclareLaunchArgument(
        'opponent_awareness', default_value='false',
        description='Mapping is one car; opponent awareness is for racing. '
                    'Set true to enable it while mapping.')
    time_trial_arg = DeclareLaunchArgument(
        'time_trial', default_value='false',
        description='true: one car against the clock. Turns off everything that assumes another car, '
                    'mapping and racing, whatever opponent_awareness says. It still brakes for anything '
                    'in its path. Never with another car on the track.')
    include_bringup_arg = DeclareLaunchArgument(
        'include_bringup', default_value='true',
        description=(
            'Start VESC, LiDAR, joystick, and command mux too. '
            'Set false if already running.'))
    mapping_max_speed_arg = DeclareLaunchArgument(
        'mapping_max_speed', default_value='',
        description=(
            'Optional speed cap while discovering and recording the course. '
            'Empty (the default) means no cap: gap_follow.yaml governs, and '
            'the sensed curvature/clearance caps do the limiting. Set a '
            'number for a cautious first look at a course nobody trusts yet '
            '-- corner_speed and corner_speed_wide scale with it.'))
    mapping_min_speed_arg = DeclareLaunchArgument(
        'mapping_min_speed', default_value='',
        description='Optional speed floor. Empty means gap_follow.yaml governs.')
    mapping_laps_arg = DeclareLaunchArgument(
        'mapping_laps', default_value='2',
        description='Default 2: discover/close SLAM loop, then record one settled raceline lap.')
    output_directory_arg = DeclareLaunchArgument(
        'output_directory', default_value=str(data_dir('racerbot_auto', car_id)),
        description='Parent directory for generated map, pose graph, and raceline files.')
    diagnostics_arg = DeclareLaunchArgument(
        'diagnostics', default_value='true',
        description=(
            'Run race_diagnostics alongside, so the run leaves a machine-'
            'readable record (pose lag, watchdog stops, pipeline health) '
            'instead of only terminal scrollback. Subscribe-only and cheap; '
            'the rosbag, which is not cheap, stays off unless record_bag is '
            'set. Read the result with `ros2 run race_diagnostics '
            'summarize_run <dir>`.'))
    record_bag_arg = DeclareLaunchArgument(
        'record_bag', default_value='false',
        description=(
            'Bag the run as well. Off by default: /scan alone is about ten '
            'times everything else combined, and a 126m mapping lap is a '
            'long time to be writing it.'))
    supervisor_config_arg = DeclareLaunchArgument(
        'supervisor_config',
        default_value=os.path.join(
            get_package_share_directory('pure_pursuit'), 'config', 'auto_map_race.yaml'),
        description=(
            'Parameter file for auto_map_race_node. Point it at a copy to race a '
            'tight course more slowly (profile_max_speed / profile_max_lateral_accel) '
            'without editing the packaged config.'))

    bringup = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('f1tenth_stack'), 'launch', 'bringup_launch.py')),
        condition=IfCondition(LaunchConfiguration('include_bringup')),
    )
    diagnostics = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('race_diagnostics'),
            'launch', 'record_run.py')),
        # Its own folder, given explicitly: launch arguments are shared with
        # included files, and this launch's output_directory (the map run
        # folder) would otherwise become the recorder's too.
        launch_arguments={'record_bag': LaunchConfiguration('record_bag'),
                          'output_directory': str(data_dir('racerbot_runs', car_id))}.items(),
        condition=IfCondition(LaunchConfiguration('diagnostics')),
    )
    slam = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('racerbot_launch'), 'launch', 'slam_launch.py')),
    )

    gap_config = os.path.join(
        get_package_share_directory('gap_follow'), 'config', 'gap_follow.yaml')
    pure_config = os.path.join(
        get_package_share_directory('pure_pursuit'), 'config', 'pure_pursuit.yaml')
    gap_layers = layered(gap_config, 'gap_follow.yaml', car_id)
    pure_layers = layered(pure_config, 'pure_pursuit.yaml', car_id)

    def mapping_controller(context):
        enabled = LaunchConfiguration('opponent_awareness').perform(context).lower()
        if enabled not in ('true', 'false'):
            raise RuntimeError(f"opponent_awareness:={enabled!r}: use true or false")
        solo = bool(time_trial.overrides(LaunchConfiguration('time_trial').perform(context)))
        # Empty speed arguments mean "no cap" and produce no overrides at
        # all -- gap_follow maps at its own tuned speeds. The 2026-08-19
        # run is why that is the default: a forced max_speed of 1.0 was
        # the binding limit on 81% of that run's driving ticks, with no
        # sensed cap ever below it.
        #
        # When a cap *is* asked for, it cannot be applied alone:
        # corner_speed and corner_speed_wide are defined relative to
        # max_speed and the node rejects the set at startup if lowering
        # max_speed leaves them above it. That killed gap_follow_node on
        # the same day and, with nothing publishing /auto_map/drive, left
        # the whole one-command run parked in pure_pursuit's
        # 'waiting_for_profile'. See gap_follow/speed_overrides.py.
        speeds = mapping_speed_overrides(
            gap_config,
            LaunchConfiguration('mapping_max_speed').perform(context),
            LaunchConfiguration('mapping_min_speed').perform(context),
            defaults=effective_values(gap_layers, 'gap_follow_node'))
        return [Node(
            package='gap_follow',
            executable='gap_follow_node',
            name='gap_follow_node',
            output='screen',
            parameters=[*gap_layers, {'enable_opponent_awareness': enabled == 'true' and not solo, 'time_trial': solo,
                         # one car, mapping: no race start (docs/gap-follow.md#launch-boost)
                         'enable_launch_boost': False}, dict(
                {'drive_topic': '/auto_map/drive'}, **speeds)],
        )]

    def racing_controller(context):
        return [Node(
            package='pure_pursuit',
            executable='pure_pursuit_node',
            name='pure_pursuit_node',
            output='screen',
            parameters=[*pure_layers, {
                'waypoints_file': '',
                'wait_for_waypoints': True,
                'pose_topic': '/slam_pose',
                # /slam_pose is already the rear axle: auto_map_race_node
                # publishes SLAM's map->base_link, and converts the particle
                # filter's LiDAR pose to base_link before republishing it here.
                'pose_frame': 'base_link',
                'drive_topic': '/auto_race/drive',
                'opponent_detection_mode': 'map',
                **time_trial.overrides(LaunchConfiguration('time_trial').perform(context)),
            }],
        )]

    def supervisor(context):
        return [Node(
            package='pure_pursuit',
            executable='auto_map_race_node',
            name='auto_map_race_node',
            output='screen',
            parameters=[*layered(LaunchConfiguration('supervisor_config').perform(context),
                                 'auto_map_race.yaml', car_id), {
                'mapping_laps': LaunchConfiguration('mapping_laps'),
                'output_directory': LaunchConfiguration('output_directory'),
            }],
        )]

    return LaunchDescription([
        opponent_arg,
        time_trial_arg,
        include_bringup_arg,
        mapping_max_speed_arg,
        mapping_min_speed_arg,
        mapping_laps_arg,
        output_directory_arg,
        supervisor_config_arg,
        diagnostics_arg,
        record_bag_arg,
        bringup,
        diagnostics,
        slam,
        OpaqueFunction(function=mapping_controller),
        OpaqueFunction(function=racing_controller),
        OpaqueFunction(function=supervisor),
    ])
