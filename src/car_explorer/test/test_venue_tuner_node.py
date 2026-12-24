"""venue_tuner_node's own part, with stand-ins for ROS: the deadman, stale messages, and what it writes.

The real node class runs here; only rclpy and the message types are replaced. The deny paths come first
(TEST_QUALITY_STANDARDS A8): a node that publishes nothing on LB-up is what keeps the car still.
"""

import ast
import importlib
import json
import math
from pathlib import Path
import sys
import types

import pytest
import yaml

from car_explorer.autotest import Body, Command, Limits
from car_explorer.limit_test import LimitPlan
from racerbot_car import venue

PKG = Path(__file__).resolve().parents[1]
SHIPPED = yaml.safe_load((PKG / 'config/venue_tuner.yaml').read_text())['venue_tuner']['ros__parameters']


def car_config(car):
    return yaml.safe_load((PKG / f'config/venue_tuner_{car}.yaml').read_text())['venue_tuner']['ros__parameters']


class Anything:
    """A message or a QoS object: takes any field."""

    def __init__(self, *_, **kw):
        self.__dict__.update(kw)

    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        value = Anything()
        object.__setattr__(self, name, value)
        return value


class FakeNode:
    overrides = {}

    def __init__(self, _name):
        self.values, self.published, self.logged, self.subscribed = {}, [], [], {}

    def declare_parameter(self, name, default):
        self.values[name] = type(self).overrides.get(name, default)

    def get_parameter(self, name):
        return types.SimpleNamespace(value=self.values[name])

    def create_subscription(self, _kind, topic, callback, _qos):
        self.subscribed[topic] = callback

    def create_publisher(self, kind, topic, _qos):
        return types.SimpleNamespace(publish=lambda msg: self.published.append((topic, msg)))

    def create_timer(self, _period, callback):
        self.timer = callback

    def get_logger(self):
        return types.SimpleNamespace(**{k: self.logged.append for k in ('info', 'warning', 'error')})

    def get_clock(self):
        return types.SimpleNamespace(now=lambda: Stamp(NOW['t']))


NOW = {'t': 100.0}


class Stamp:
    def __init__(self, t):
        self.t = t

    def __sub__(self, other):
        return types.SimpleNamespace(nanoseconds=(self.t - other.t) * 1e9)

    def to_msg(self):
        return self

    @classmethod
    def from_msg(cls, msg):
        return msg


@pytest.fixture
def module(monkeypatch, tmp_path):
    stubs = {'rclpy': {}, 'rclpy.node': {'Node': FakeNode}, 'rclpy.time': {'Time': Stamp},
             'rclpy.qos': {'QoSDurabilityPolicy': Anything(), 'QoSProfile': Anything, 'qos_profile_sensor_data': None},
             'ackermann_msgs': {}, 'ackermann_msgs.msg': {'AckermannDriveStamped': Anything},
             'nav_msgs': {}, 'nav_msgs.msg': {'Odometry': Anything},
             'sensor_msgs': {}, 'sensor_msgs.msg': {'Imu': Anything, 'Joy': Anything, 'LaserScan': Anything},
             'std_msgs': {}, 'std_msgs.msg': {'String': Anything},
             'vesc_msgs': {}, 'vesc_msgs.msg': {'VescStateStamped': Anything}}
    for name, members in stubs.items():
        stub = types.ModuleType(name)
        stub.__dict__.update(members)
        monkeypatch.setitem(sys.modules, name, stub)
    monkeypatch.setenv('RACERBOT_CAR', 'rb2')
    monkeypatch.setattr(venue, 'DATA_ROOT', tmp_path / 'data')
    monkeypatch.delitem(sys.modules, 'car_explorer.venue_tuner_node', raising=False)
    loaded = importlib.import_module('car_explorer.venue_tuner_node')
    monkeypatch.setattr(loaded.time, 'monotonic', lambda: NOW['t'])
    monkeypatch.setattr(FakeNode, 'overrides', {**SHIPPED, **car_config('rb2'), 'venue': 'atrium',
                                                'drive_topic': '/test_only/drive', 'report_dir': str(tmp_path / 'reports')})
    yield loaded
    sys.modules.pop('car_explorer.venue_tuner_node', None)


@pytest.fixture
def node(module):
    NOW['t'] = 100.0
    made = module.VenueTunerNode()
    # Whatever the decisions say, they say drive: only the node's own gate is under test.
    made.tester.update = lambda x: seen.append(x) or Command(0.2, 1.5)
    seen = made.seen = []
    return made


def joy(node, *pressed):
    node.subscribed['/joy'](types.SimpleNamespace(buttons=[int(i in pressed) for i in range(8)]))


def last_speed(node):
    topic, msg = [p for p in node.published if p[0] == '/test_only/drive'][-1]
    return msg.drive.speed


# --- the deadman -------------------------------------------------------------------------------------

def test_held_lb_lets_the_command_through(node):
    joy(node, 4)
    node.timer()
    assert last_speed(node) == 1.5


def test_no_joy_at_all_publishes_zero(node):
    node.timer()
    assert last_speed(node) == 0.0 and node.seen[-1].lb_held is False


def test_lb_up_publishes_zero(node):
    joy(node, 4)
    node.timer()
    joy(node)
    node.timer()
    assert last_speed(node) == 0.0


def test_a_stale_joy_publishes_zero(node):
    joy(node, 4)
    NOW['t'] += SHIPPED['joy_timeout_sec'] + 0.01
    node.timer()
    assert last_speed(node) == 0.0


def test_another_button_publishes_zero(node):
    joy(node, 0, 1, 2, 3, 5, 6, 7)
    node.timer()
    assert last_speed(node) == 0.0


def test_a_joy_too_short_for_the_button_publishes_zero(node):
    node.subscribed['/joy'](types.SimpleNamespace(buttons=[1, 1, 1, 1]))
    node.timer()
    assert last_speed(node) == 0.0


def test_there_is_no_way_to_turn_the_deadman_off(module, node):
    assert not [name for name in node.values if 'deadman' in name and name != 'deadman_button']
    assert not [key for key in (*SHIPPED, *car_config('rb1'), *car_config('rb2')) if 'enable' in key]


def test_an_error_in_the_decisions_publishes_zero_and_writes_no_settings(node, tmp_path):
    def broken(_x):
        raise RuntimeError('boom')
    joy(node, 4)
    node.tester.update = broken
    with pytest.raises(RuntimeError):
        node.timer()
    assert last_speed(node) == 0.0
    assert venue.drafts('rb2') == []
    report = json.loads(next((tmp_path / 'reports').glob('*.json')).read_text())
    assert report['ok'] is False and 'boom' in report['why'] and report['draft'] == ''


# --- what the decisions are told ---------------------------------------------------------------------------

def scan(age):
    return types.SimpleNamespace(header=types.SimpleNamespace(stamp=Stamp(NOW['t'] - age)), ranges=[1.0, 2.0, 3.0],
                                 angle_min=-1.0, angle_increment=1.0)


def test_a_scan_is_as_old_as_its_time_stamp_even_if_it_has_just_arrived(node):
    node.subscribed['/scan'](scan(0.4))
    node.timer()
    assert node.seen[-1].scan_age == pytest.approx(0.4)
    node.subscribed['/scan'](scan(0.03))
    NOW['t'] += 0.02
    node.timer()
    assert node.seen[-1].scan_age == pytest.approx(0.05)
    assert node.seen[-1].scan_stamp == pytest.approx(NOW['t'] - 0.05)


def test_the_turn_rate_comes_from_the_gyro_and_never_from_odometry(node):
    twist = types.SimpleNamespace(linear=types.SimpleNamespace(x=1.2), angular=types.SimpleNamespace(z=0.7))
    node.subscribed['/odom'](types.SimpleNamespace(twist=types.SimpleNamespace(twist=twist)))
    node.timer()
    assert node.seen[-1].speed == 1.2 and node.seen[-1].yaw_rate is None
    assert math.isinf(node.seen[-1].yaw_rate_age)
    node.subscribed['/imu/data'](types.SimpleNamespace(angular_velocity=types.SimpleNamespace(z=0.9),
                                                       linear_acceleration=types.SimpleNamespace(y=1.1)))
    NOW['t'] += 0.3
    node.timer()
    x = node.seen[-1]
    assert (x.yaw_rate, x.lateral_accel) == (0.9, 1.1) and x.yaw_rate_age == pytest.approx(0.3)


@pytest.mark.parametrize('change, match', [(dict(venue=' '), 'venue:='), (dict(settings_margin=0.96), 'settings_margin'),
                                           (dict(settings_margin=0.5), 'settings_margin'),
                                           (dict(speed_cap=6.0), 'speed_cap'), (dict(drive_topic='/cmd'), '')])
def test_a_bad_setup_is_refused_before_there_is_a_publisher(module, monkeypatch, change, match):
    monkeypatch.setattr(FakeNode, 'overrides', {**FakeNode.overrides, **change})
    made = []
    monkeypatch.setattr(FakeNode, 'create_publisher', lambda self, *a: made.append(a))
    with pytest.raises(module.ConfigError, match=match):
        module.VenueTunerNode()
    assert made == []


# --- the shipped files -------------------------------------------------------------------------------------

@pytest.mark.parametrize('car', ['rb1', 'rb2'])
def test_the_shipped_config_is_a_first_session_for_each_car(car):
    from racerbot_car.profile import load_profile
    config = {**SHIPPED, **car_config(car)}
    limits = Limits(**{k: config[k] for k in Limits.__dataclass_fields__ if k in config})
    Body(**{k: config[k] for k in Body.__dataclass_fields__})
    plan = LimitPlan(tests=tuple(config['tests']), circle_radius=config['circle_radius'],
                     expected_grip=config['expected_grip'])
    assert limits.speed_cap <= 3.0 and config['drive_topic'] == '/drive' and config['imu_topic'] == '/imu/data'
    # The circle must fit the car's steering both ways, inside its measured full lock.
    lock = load_profile(car)
    text = yaml.safe_load((Path(venue.__file__).resolve().parents[1] / 'cars' / car / 'car.yaml').read_text())
    left, right = _full_lock(text)
    need = math.atan(config['wheelbase'] / plan.circle_radius)
    assert need < limits.steer_left < left and need < -limits.steer_right < -right, lock


def _full_lock(node):
    if isinstance(node, dict):
        if {'left', 'right'} <= set(node):
            return node['left'], node['right']
        for value in node.values():
            found = _full_lock(value)
            if found:
                return found
    return None


def test_every_shipped_key_is_one_the_node_declares(node):
    assert set(SHIPPED) | set(car_config('rb1')) | set(car_config('rb2')) <= set(node.values)


def test_setup_installs_the_node_its_launch_and_every_config():
    text = (PKG / 'setup.py').read_text()
    for name in ('launch/tune_launch.py', 'config/venue_tuner.yaml', 'config/venue_tuner_rb1.yaml',
                 'config/venue_tuner_rb2.yaml', 'venue_tuner_node = car_explorer.venue_tuner_node:main'):
        assert name in text


def test_the_launch_starts_only_the_imu_stack_and_the_tuner():
    tree = ast.parse((PKG / 'launch/tune_launch.py').read_text())
    nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, 'id', '') == 'Node']
    assert [k.value.value for n in nodes for k in n.keywords if k.arg == 'executable'] == ['venue_tuner_node']
