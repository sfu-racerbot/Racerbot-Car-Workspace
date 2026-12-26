"""time_trial:=true leaves no driver assuming another car, on either car, by any way of starting it.

Oracle: spec, docs/racing-autonomy.md#time-trial. The launch descriptions are built and their node-building
steps evaluated; nothing is started. ``WAYS`` must name every launch file that offers ``time_trial``, so a new
one cannot be added without being checked here. Needs ROS sourced:

    python3 -m pytest src/racerbot_launch/test/test_time_trial_no_other_cars.py
"""
import importlib.util
import os
from pathlib import Path
import re
from types import SimpleNamespace

from launch import LaunchContext
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.utilities import perform_substitutions
from launch_ros.actions import Node
from launch_ros.utilities import evaluate_parameters
import pytest
import yaml

SRC = Path(__file__).resolve().parents[2]
SWITCHES = {
    'gap_follow_node': ('enable_opponent_awareness',),
    'pure_pursuit_node': ('enable_opponent_following', 'enable_opponent_overtake', 'enable_local_pass_planner'),
}
GAP, MAP = 'gap_follow_node', 'pure_pursuit_node'
#: launch file, arguments beyond time_trial, the drivers it must start
WAYS = {
    'gap follow': ('gap_follow/launch/gap_follow_launch.py', {}, {GAP}),
    'gap follow, awareness asked for': (
        'gap_follow/launch/gap_follow_launch.py', {'opponent_awareness': 'true'}, {GAP}),
    'map racer': ('pure_pursuit/launch/pure_pursuit_launch.py', {}, {MAP}),
    'race, hand-seeded': ('racerbot_launch/launch/race_launch.py', {'imu': 'false'}, {MAP}),
    'race, saved run': ('racerbot_launch/launch/race_launch.py', {'run_dir': '{run}', 'imu': 'false'}, {MAP}),
    'race, saved run, seeded at the start': (
        'racerbot_launch/launch/race_launch.py',
        {'run_dir': '{run}', 'imu': 'false', 'start': 'start_pose'}, {MAP}),
    'map then race': ('racerbot_launch/launch/auto_map_race_launch.py', {}, {GAP, MAP}),
    'map then race, awareness asked for': (
        'racerbot_launch/launch/auto_map_race_launch.py', {'opponent_awareness': 'true'}, {GAP, MAP}),
    'map then race, simulated': ('racerbot_sim/launch/sim_auto_map_race_launch.py', {}, {GAP, MAP}),
}


def _load(path):
    spec = importlib.util.spec_from_file_location(f'time_trial_{path.stem}', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _parameters(node, context):
    """What the node ends up with: its config layers in order, then the launch file's own values."""
    values = {}
    for entry in evaluate_parameters(context, node._Node__parameters):
        if isinstance(entry, dict):
            values.update(entry)
        else:
            blocks = yaml.safe_load(Path(entry).read_text()) or {}
            for name in ('/**', node_name(node)):
                values.update((blocks.get(name) or {}).get('ros__parameters') or {})
    return values


def node_name(node):
    return node.node_executable


def _nodes(actions, context, tmp_path, monkeypatch):
    """Every driver node under these actions, followed through included launch files, timers and exit handlers."""
    for action in actions:
        if isinstance(action, DeclareLaunchArgument):
            if action.name not in context.launch_configurations:
                context.launch_configurations[action.name] = ''.join(
                    part.perform(context) for part in action.default_value or [])
        elif isinstance(action, OpaqueFunction):
            yield from _nodes(action.execute(context) or [], context, tmp_path, monkeypatch)
        elif isinstance(action, IncludeLaunchDescription):
            path = Path(perform_substitutions(
                context, action.launch_description_source._LaunchDescriptionSource__location))
            if path.name in OFFER:
                inner = LaunchContext()
                for key, value in action.launch_arguments:
                    inner.launch_configurations[key] = (
                        value if isinstance(value, str) else value.perform(context))
                yield from _nodes(_description(path, tmp_path, monkeypatch), inner, tmp_path, monkeypatch)
        elif isinstance(action, Node):
            if node_name(action) in SWITCHES:
                yield node_name(action), _parameters(action, context)
        elif hasattr(action, 'event_handler'):
            finished = SimpleNamespace(returncode=0)
            yield from _nodes(action.event_handler.handle(finished, context) or [], context, tmp_path, monkeypatch)


def _description(path, tmp_path, monkeypatch):
    module = _load(path)
    if path.name == 'race_launch.py':
        # Filesystem boundary: a CPU particle filter config, whatever this machine's range_libc is.
        share = tmp_path / 'particle_filter'
        (share / 'config').mkdir(parents=True, exist_ok=True)
        (share / 'config/localize.yaml').write_text(
            'particle_filter:\n  ros__parameters:\n    range_method: rm\n    odometry_topic: /odom\n')
        real = module.get_package_share_directory
        monkeypatch.setattr(module, 'get_package_share_directory',
                            lambda name: str(share) if name == 'particle_filter' else real(name))
    return module.generate_launch_description().entities


def _drivers(way, tmp_path, monkeypatch, **extra):
    launch_file, arguments, expected = WAYS[way]
    run = tmp_path / 'run'
    run.mkdir()
    (run / 'map.yaml').touch()
    (run / 'raceline_profiled.csv').touch()
    context = LaunchContext()
    context.launch_configurations.update(
        {key: value.format(run=run) for key, value in arguments.items()}, **extra)
    found = dict(_nodes(_description(SRC / launch_file, tmp_path, monkeypatch), context, tmp_path, monkeypatch))
    assert set(found) == expected, 'precondition: the test reached the driver nodes'
    return found


def _offering():
    pattern = re.compile(r"DeclareLaunchArgument\(\s*'time_trial'")
    return {str(path.relative_to(SRC)) for path in SRC.glob('**/launch/*.py') if pattern.search(path.read_text())}


OFFER = {os.path.basename(path) for path in _offering()}


def test_every_launch_file_that_offers_a_time_trial_is_checked_here():
    assert _offering() == {launch_file for launch_file, _args, _drivers_ in WAYS.values()}


@pytest.mark.parametrize('car', ['rb1', 'rb2'])
@pytest.mark.parametrize('way', WAYS)
def test_a_time_trial_assumes_no_other_car(way, car, tmp_path, monkeypatch):
    monkeypatch.setenv('RACERBOT_CAR', car)
    for driver, values in _drivers(way, tmp_path, monkeypatch, time_trial='true').items():
        assert values['time_trial'] is True, driver     # the node itself then refuses to turn any back on
        assert {name: values[name] for name in SWITCHES[driver]} == dict.fromkeys(SWITCHES[driver], False)


@pytest.mark.parametrize('car', ['rb1', 'rb2'])
@pytest.mark.parametrize('way, driver, switch', [
    ('gap follow', GAP, 'enable_opponent_awareness'),
    ('map racer', MAP, 'enable_opponent_following'),
    ('race, hand-seeded', MAP, 'enable_opponent_following'),
    ('race, saved run', MAP, 'enable_opponent_following'),
    ('map then race', MAP, 'enable_opponent_following'),
])
def test_race_mode_still_looks_out_for_other_cars(way, driver, switch, car, tmp_path, monkeypatch):
    # The control: without time_trial the shipped layers leave these on.
    monkeypatch.setenv('RACERBOT_CAR', car)
    values = _drivers(way, tmp_path, monkeypatch)[driver]
    assert values[switch] is True
    assert values.get('time_trial', False) is False


@pytest.mark.parametrize('way', ['map racer', 'race, hand-seeded', 'race, saved run', 'map then race'])
def test_a_misspelt_value_is_refused_before_anything_starts(way, tmp_path, monkeypatch):
    monkeypatch.setenv('RACERBOT_CAR', 'rb1')
    with pytest.raises((RuntimeError, ValueError), match='time_trial:='):
        _drivers(way, tmp_path, monkeypatch, time_trial='ture')
