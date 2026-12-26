"""Neural Racer driving the car: practice on a mapped course, then race on what was saved.

    # practice, alone on the track
    ros2 launch racerbot_launch neural_race_launch.py run_dir:="$RUN_DIR" practice:=true time_trial:=true max_speed:=3.0
    # race on a save (ros2 run racerbot_car race_save save atrium)
    ros2 launch racerbot_launch neural_race_launch.py track:=atrium time_trial:=true       # against the clock
    ros2 launch racerbot_launch neural_race_launch.py track:=atrium                        # against other cars

Run it in its own terminal on top of f1tenth_stack's bringup_launch.py, and never beside teleop_launch.py or another driver.
Keep the car still for 3 seconds, wait for "is ready", then hold LB. Guide: docs/neural-racer-driver.md

An option this file does not know stops the launch. ros2 launch only warns about one, and a mistyped time_trial or
max_speed would then race without it.
"""
import os
import sys

from ament_index_python.packages import get_package_share_directory

DEFAULTS = {'track': '', 'run_dir': '', 'practice': 'false', 'time_trial': 'false', 'max_speed': '0', 'model': '', 'shadow': 'false',
            'corner_points': 'false', 'camera': 'auto', 'imu': 'true', 'start': 'anywhere'}


def flag(name, value):
    text = str(value).strip().lower()
    if text in ('true', '1'):
        return True
    if text in ('false', '0'):
        return False
    raise RuntimeError(f"{name}:={value!r}: expected 'true' or 'false'")


def unknown_options(argv) -> list:
    """Options on the command line that this launch file does not have."""
    given = [a.split(':=', 1)[0] for a in argv if ':=' in a and not a.startswith('-')]
    return sorted({g for g in given if g not in DEFAULTS})


def choose_course(track, run_dir, practice, car):
    """The folder with the map and line. RuntimeError when the options do not make sense together."""
    from racerbot_car import race_save, venue
    if bool(track) == bool(run_dir):
        raise RuntimeError('say which course: track:=<a saved name> to race, or run_dir:=<a mapped run> to practise')
    if track and practice:
        raise RuntimeError('practice needs run_dir:=, not track:=. A save is never changed')
    if track:
        try:
            return str(race_save.resolve(car, track))
        except (race_save.SaveError, venue.VenueError) as exc:
            raise RuntimeError(str(exc)) from exc
    folder = os.path.abspath(os.path.expanduser(run_dir))
    missing = [n for n in ('map.yaml', 'raceline_profiled.csv') if not os.path.isfile(os.path.join(folder, n))]
    if missing:
        raise RuntimeError(f"{folder} has no {', '.join(missing)}. Pass the folder map_course printed")
    return folder


def camera_parameters(option, has_camera, ramps):
    """The depth camera's topics and lens place, or {} to drive without one. `ramps` is this car's ramp_node settings."""
    if str(option).strip().lower() != 'auto' and not flag('camera', option):
        return {}
    if not has_camera:
        if str(option).strip().lower() == 'auto':
            return {}
        raise RuntimeError('camera:=true, but this car has no depth camera')
    missing = [k for k in ('camera_x', 'camera_height') if k not in ramps]
    if missing:
        raise RuntimeError(f"this car's calibration/ramps.yaml does not say where its depth camera is: {', '.join(missing)}")
    return {k: ramps[k] for k in ('depth_topic', 'camera_info_topic', 'camera_x', 'camera_height', 'camera_pitch_up_deg') if k in ramps}


def driver_parameters(car, folder, values, steer_limit):
    """neural_driver_node's parameters for these launch options."""
    speed = float(values['max_speed'])
    return {'car': car, 'run_dir': folder, 'model': values['model'], 'practice': flag('practice', values['practice']),
            'time_trial': flag('time_trial', values['time_trial']), 'max_speed': speed, 'shadow': flag('shadow', values['shadow']),
            'corner_points': flag('corner_points', values['corner_points']), 'steer_limit': float(steer_limit)}


def generate_launch_description():
    from launch import LaunchDescription
    from launch.actions import (DeclareLaunchArgument, EmitEvent, IncludeLaunchDescription, LogInfo, OpaqueFunction,
                                RegisterEventHandler)
    from launch.event_handlers import OnProcessExit
    from launch.events import Shutdown
    from launch.launch_description_sources import PythonLaunchDescriptionSource
    from launch.substitutions import LaunchConfiguration
    from launch_ros.actions import Node
    from gap_follow.launch_imu import select_imu_hardware
    from pure_pursuit import run_commands
    from pure_pursuit.race_line import line_problem
    from racerbot_car import race_save
    from racerbot_car.layers import effective_values, launch_car_id, layered
    from racerbot_car.profile import CameraRealSense, load_profile
    from ramp_support.geometry import ramps_file

    wrong = unknown_options(sys.argv)
    if wrong:
        raise RuntimeError(f"unknown option {', '.join(wrong)}. This launch has: {', '.join(DEFAULTS)}. Refusing to start.")
    car = launch_car_id()

    def share(package, *parts):
        return os.path.join(get_package_share_directory(package), *parts)

    def start(context):
        values = {name: LaunchConfiguration(name).perform(context) for name in DEFAULTS}
        practice = flag('practice', values['practice'])
        folder = choose_course(values['track'], values['run_dir'], practice, car)
        problem = line_problem(folder, car)
        if problem:
            raise RuntimeError(f'{problem}. Refusing to start.')
        if practice:
            race_save.note_practice(car, folder)
        gap = effective_values(layered(share('gap_follow', 'config', 'gap_follow.yaml'), 'gap_follow.yaml', car), 'gap_follow_node')
        pursuit = effective_values(layered(share('pure_pursuit', 'config', 'pure_pursuit.yaml'), 'pure_pursuit.yaml', car),
                                   'pure_pursuit_node')
        ramps = effective_values(layered(share('ramp_support', 'config', 'ramps.yaml'), 'ramps.yaml', car), 'ramp_node')
        camera = camera_parameters(values['camera'], isinstance(load_profile(car).camera, CameraRealSense), ramps)
        imu = flag('imu', values['imu'])
        slopes = {'remove_gravity': 'true'} if ramps_file(os.path.join(folder, 'map.yaml')).is_file() else {}
        actions = []
        if imu:
            hardware, _ = select_imu_hardware('auto')
            actions.append(IncludeLaunchDescription(
                PythonLaunchDescriptionSource(share('imu_bridge', 'launch', 'vehicle_state_launch.py')),
                launch_arguments={'hardware': hardware, 'publish_odom_tf': 'false', **slopes}.items()))
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(share('racerbot_launch', 'launch', 'localize_run_launch.py')),
            launch_arguments={'map_yaml': os.path.join(folder, 'map.yaml'), 'standalone': 'true',
                              'odometry_topic': '/odom/imu' if imu else '/odom'}.items()))
        seeder = Node(package='pure_pursuit', executable='seed_start_pose', name='seed_start_pose', output='screen',
                      parameters=[{**run_commands.seeder_parameters(folder, values['start'], float(pursuit.get('laser_offset_x', 0.26)),
                                                                    float(pursuit.get('laser_offset_y', 0.0))), 'give_up_sec': 120.0}])
        driver = Node(package='neural_racer', executable='neural_driver_node', name='neural_driver_node', output='screen',
                      parameters=[{**driver_parameters(car, folder, values, gap['max_steering_angle']), **camera}])

        def after_seed(event, _context):
            if event.returncode == 0:
                return [LogInfo(msg='The car found its place on the map. Neural Racer is ready: hold LB to drive.'), driver]
            return [LogInfo(msg='The car could not find its place on the map, so Neural Racer was NOT started. Move it near a bend, '
                                'or race gap follow.'), EmitEvent(event=Shutdown(reason='no position'))]
        return [*actions, seeder, RegisterEventHandler(OnProcessExit(target_action=seeder, on_exit=after_seed))]

    return LaunchDescription([*(DeclareLaunchArgument(n, default_value=d) for n, d in DEFAULTS.items()), OpaqueFunction(function=start)])
