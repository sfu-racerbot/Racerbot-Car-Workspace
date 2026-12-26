"""neural_race_launch.py's choices: which course, which options, and whether the driver gets the depth camera. No node is started.

Runner: python3 -m pytest src/racerbot_launch/test/test_neural_race_launch.py   (unsourced)
"""
import importlib.util
from pathlib import Path
import sys
import types

import pytest
import yaml

SRC = Path(__file__).resolve().parents[2]


@pytest.fixture(scope='module')
def launch():
    try:
        import ament_index_python.packages  # noqa: F401
    except ImportError:
        packages = types.ModuleType('ament_index_python.packages')
        packages.get_package_share_directory = lambda name: str(SRC / name)
        sys.modules.setdefault('ament_index_python', types.ModuleType('ament_index_python'))
        sys.modules['ament_index_python.packages'] = packages
    spec = importlib.util.spec_from_file_location('neural_race_launch', SRC / 'racerbot_launch' / 'launch' / 'neural_race_launch.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ramps(car):
    out = {}
    for path in (SRC / 'ramp_support' / 'config' / 'ramps.yaml', SRC / 'racerbot_car' / 'cars' / car / 'calibration' / 'ramps.yaml'):
        out.update(yaml.safe_load(path.read_text())['ramp_node']['ros__parameters'])
    return out


def test_only_car_2_gets_the_depth_camera(launch):
    given = launch.camera_parameters('auto', True, ramps('rb2'))
    assert given == {'depth_topic': '/camera/camera/depth/image_rect_raw', 'camera_info_topic': '/camera/camera/depth/camera_info',
                     'camera_x': 0.32, 'camera_height': 0.15, 'camera_pitch_up_deg': 0.0}
    assert launch.camera_parameters('auto', False, ramps('rb1')) == {}
    assert launch.camera_parameters('false', True, ramps('rb2')) == {}


def test_a_camera_that_is_not_there_or_not_measured_is_refused(launch):
    with pytest.raises(RuntimeError, match='no depth camera'):
        launch.camera_parameters('true', False, ramps('rb1'))
    with pytest.raises(RuntimeError, match='camera_x, camera_height'):
        launch.camera_parameters('auto', True, ramps('rb1'))
    with pytest.raises(RuntimeError, match='expected'):
        launch.camera_parameters('maybe', True, ramps('rb2'))


def test_the_node_has_every_parameter_the_launch_gives_it(launch):
    given = {**launch.driver_parameters('rb2', '/run', launch.DEFAULTS, 0.42), **launch.camera_parameters('auto', True, ramps('rb2'))}
    node = (SRC / 'neural_racer' / 'neural_racer' / 'neural_driver_node.py').read_text()
    assert [k for k in given if f"p('{k}'," not in node] == []


def test_an_option_it_does_not_know_is_named(launch):
    assert launch.unknown_options(['x', 'track:=hall', 'time_trail:=true', '--ros-args']) == ['time_trail']


def test_it_wants_one_course_and_never_practises_on_a_save(launch, tmp_path):
    for track, run, practice, said in (('', '', False, 'which course'), ('hall', '/run', False, 'which course'), ('hall', '', True, 'never changed'),
                                       ('', str(tmp_path), True, 'raceline_profiled.csv')):
        with pytest.raises(RuntimeError, match=said):
            launch.choose_course(track, run, practice, 'rb2')
    for name in ('map.yaml', 'raceline_profiled.csv'):
        (tmp_path / name).touch()
    assert launch.choose_course('', str(tmp_path), True, 'rb2') == str(tmp_path)


def test_the_lidars_height_is_the_one_the_other_drivers_use():
    from neural_racer.driver import floor
    assert floor.LASER_Z == {car: ramps(car)['lidar_height'] for car in ('rb1', 'rb2')}
