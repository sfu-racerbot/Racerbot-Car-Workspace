"""The shipped autotester config builds a valid session, and the node keeps the
workspace's deadman rule. No ROS needed: the config is read as YAML and the
node's source is read as text. Run: python3 -m pytest src/car_explorer/test/ -q
"""

import ast
from pathlib import Path

import yaml

from car_explorer.autotest import Autotester, Body, Limits, StagePlan, check_drive_topic

PKG = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((PKG / 'config/car_autotest.yaml').read_text())['car_autotest']['ros__parameters']
SOURCE = (PKG / 'car_explorer/autotest_node.py').read_text()
TREE = ast.parse(SOURCE)


def calls(attr):
    return [n for n in ast.walk(TREE) if isinstance(n, ast.Call) and getattr(n.func, 'attr', '') == attr]


def test_shipped_config_builds_a_valid_session():
    limits = Limits(**{k: CONFIG[k] for k in Limits.__dataclass_fields__ if k in CONFIG})
    body = Body(**{k: CONFIG[k] for k in Body.__dataclass_fields__})
    Autotester(limits, body, StagePlan(stages=tuple(CONFIG['stages'])), wheels_off=CONFIG['wheels_off'])


def test_shipped_session_is_a_first_floor_session():
    assert CONFIG['speed_cap'] <= 3.0
    assert CONFIG['wheels_off'] is False and 0 not in CONFIG['stages']


def test_every_shipped_key_is_one_the_node_declares():
    declared = {c.args[0].value for c in calls('declare_parameter') if isinstance(c.args[0], ast.Constant)}
    declared |= {k for k in ('half_width', 'front_reach', 'rear_reach', 'lidar_x', 'wheelbase')}
    declared |= set(Limits.__dataclass_fields__)
    assert set(CONFIG) <= declared, set(CONFIG) - declared


def test_shipped_drive_topic_is_drive():
    check_drive_topic(CONFIG['drive_topic'])
    assert CONFIG['drive_topic'] == '/drive'


def test_the_node_has_no_way_to_turn_the_deadman_off():
    assert 'enable_deadman' not in SOURCE


def test_the_node_checks_its_topics_before_creating_publishers():
    first_publisher = SOURCE.index('create_publisher(')
    assert SOURCE.index('check_drive_topic(drive_topic)') < first_publisher
    assert SOURCE.index('check_status_topic_name(status_topic)') < first_publisher


def test_the_node_publishes_one_drive_command_and_one_status_string():
    types = sorted(ast.unparse(c.args[0]) for c in calls('create_publisher'))
    assert types == ['AckermannDriveStamped', 'String']


def test_every_drive_publish_is_zeroed_without_the_deadman():
    # The tick applies the deadman to the speed itself, after the decisions.
    assert 'speed = out.speed if inputs.lb_held else 0.0' in SOURCE
    # Every publish is either a literal zero speed or that gated speed.
    for call in calls('_publish'):
        speed = call.args[1]
        assert (isinstance(speed, ast.Constant) and speed.value == 0.0) or ast.unparse(speed) == 'speed'
    deadman = SOURCE[SOURCE.index('def _deadman'):SOURCE.index('def _map_free')]
    assert 'self.joy_timeout' in deadman and 'held' in deadman


def test_tests_never_drive_the_real_topic():
    for path in (PKG / 'test').glob('*.py'):
        text = path.read_text()
        assert "drive_topic', '/drive'" not in text.replace('"', "'") or path.name == Path(__file__).name
