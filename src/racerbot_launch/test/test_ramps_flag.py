"""ramps:=true reaches the driver and starts ramp_node, in all three launches; without it nothing changes. No node is started.

Needs ROS sourced: python3 -m pytest src/racerbot_launch/test/test_ramps_flag.py
"""
import importlib.util
from pathlib import Path

import pytest
import yaml

pytest.importorskip('launch_ros')
from launch import LaunchContext  # noqa: E402
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction  # noqa: E402
from launch.utilities import perform_substitutions  # noqa: E402
from launch_ros.actions import Node  # noqa: E402

SRC = Path(__file__).resolve().parents[2]
GAP = SRC / 'gap_follow/launch/gap_follow_launch.py'
PURE = SRC / 'pure_pursuit/launch/pure_pursuit_launch.py'
RACE = SRC / 'racerbot_launch/launch/race_launch.py'


def expand(path, monkeypatch, tmp_path, **given):
    """(the driver's inline parameters, {included launch file: its arguments})"""
    spec = importlib.util.spec_from_file_location('ramps_flag_launch', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if path == RACE:
        # Filesystem boundary: a CPU particle filter config, whatever this machine has built.
        pf = tmp_path / 'particle_filter/config'
        pf.mkdir(parents=True, exist_ok=True)
        (pf / 'localize.yaml').write_text('particle_filter:\n  ros__parameters:\n    range_method: rm\n')
        share = module.get_package_share_directory
        monkeypatch.setattr(module, 'get_package_share_directory',
                            lambda name: str(pf.parent) if name == 'particle_filter' else share(name))
    context = LaunchContext()
    context.launch_configurations.update(given)
    actions = []
    for entity in module.generate_launch_description().entities:
        if isinstance(entity, DeclareLaunchArgument):
            entity.execute(context)
        elif isinstance(entity, OpaqueFunction):
            actions += entity.execute(context)
    text = lambda v: perform_substitutions(context, v if isinstance(v, (list, tuple)) else [v])      # noqa: E731
    inline = {}
    for node in (a for a in actions if isinstance(a, Node)):
        for entry in node._Node__parameters:
            if isinstance(entry, dict):
                inline.update({text(k): v for k, v in entry.items()})
    said = {k: yaml.safe_load(text(inline[k])) for k in ('scan_topic', 'ramp_topic') if k in inline}
    includes = {Path(text(a.launch_description_source._LaunchDescriptionSource__location)).name: dict(a.launch_arguments)
                for a in actions if isinstance(a, IncludeLaunchDescription)}
    return said, includes


@pytest.mark.parametrize('path', [GAP, PURE])
def test_the_driver_gets_both_topics_and_the_node_starts(path, monkeypatch, tmp_path):
    said, includes = expand(path, monkeypatch, tmp_path, imu_hardware='false')
    assert said == {} and 'ramp_launch.py' not in includes
    said, includes = expand(path, monkeypatch, tmp_path, imu_hardware='false', ramps='true')
    assert said == {'scan_topic': '/scan/ramps', 'ramp_topic': '/ramp/state'} and 'ramp_launch.py' in includes


def test_gap_follow_starts_the_imu_for_ramps_alone(monkeypatch, tmp_path):
    off = dict(imu_hardware='false', steering_damping='false')
    assert 'vehicle_state_launch.py' not in expand(GAP, monkeypatch, tmp_path, **off)[1]
    assert expand(GAP, monkeypatch, tmp_path, ramps='true', **off)[1]['vehicle_state_launch.py']['remove_gravity'] == 'true'


def test_a_saved_map_race_passes_its_map_on(monkeypatch, tmp_path):
    (tmp_path / 'map.yaml').touch()
    (tmp_path / 'raceline_profiled.csv').touch()
    run = dict(imu_hardware='false', run_dir=str(tmp_path), seed_start='false')
    said, includes = expand(RACE, monkeypatch, tmp_path, **run)
    assert said == {} and 'ramp_launch.py' not in includes and 'remove_gravity' not in includes['vehicle_state_launch.py']
    said, includes = expand(RACE, monkeypatch, tmp_path, ramps='true', **run)
    assert said == {'scan_topic': '/scan/ramps', 'ramp_topic': '/ramp/state'}
    assert includes['ramp_launch.py'] == {'ramp_map_yaml': str(tmp_path / 'map.yaml')}
    assert includes['vehicle_state_launch.py']['remove_gravity'] == 'true'


@pytest.mark.parametrize('ramps', ['true', 'false'])
def test_a_race_without_a_run_folder_leaves_it_to_pure_pursuits_launch(ramps, monkeypatch, tmp_path):
    _, includes = expand(RACE, monkeypatch, tmp_path, imu_hardware='false', ramps=ramps)
    assert includes['pure_pursuit_launch.py']['ramps'] == ramps and 'ramp_launch.py' not in includes


@pytest.mark.parametrize('path', [GAP, RACE])
def test_ramps_without_the_imu_is_refused(path, monkeypatch, tmp_path):
    with pytest.raises(RuntimeError, match='ramps:=true needs imu:=true'):
        expand(path, monkeypatch, tmp_path, imu='false', steering_damping='false', ramps='true')


@pytest.mark.parametrize('path', [GAP, PURE, RACE])
def test_a_typing_mistake_is_refused(path, monkeypatch, tmp_path):
    with pytest.raises(RuntimeError, match='expected .true. or .false.'):
        expand(path, monkeypatch, tmp_path, imu_hardware='false', ramps='yes please')
