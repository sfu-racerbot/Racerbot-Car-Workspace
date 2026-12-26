"""pure_pursuit_node with ramp_topic set: every command is held to ramp_node's limit, and a quiet ramp_node stops the car.

Needs ROS sourced. The deadman stays ENABLED, and every node publishes on /test_only/drive, never /drive.
"""
import math
import os

import pytest

rclpy = pytest.importorskip('rclpy')
from rclpy.duration import Duration  # noqa: E402
from sensor_msgs.msg import JointState  # noqa: E402

from pure_pursuit import racing_math  # noqa: E402
from pure_pursuit.pure_pursuit_node import PurePursuitNode  # noqa: E402


@pytest.fixture
def make(tmp_path):
    xy = racing_math.load_xy_csv(os.path.join(os.path.dirname(__file__), '..', 'waypoints', 'example_stadium_raw.csv'))
    csv = str(tmp_path / 'profiled.csv')
    racing_math.save_profiled_csv(csv, xy, [1.0] * len(xy))
    nodes = []

    def build(*extra):
        rclpy.init(args=['--ros-args', '-p', f'waypoints_file:={csv}', *extra, '-p', 'drive_topic:=/test_only/drive'])
        node = PurePursuitNode()
        nodes.append(node)
        assert node.drive_pub.topic_name == '/test_only/drive'
        assert node.enable_deadman is True
        node.sent = []
        node.drive_pub.publish = node.sent.append
        return node

    yield build
    for node in nodes:
        node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


def limit(value):
    msg = JointState()
    msg.name, msg.position = ['nose_up', 'speed_limit'], [0.1, value]
    return msg


def asked(node, speed, now=None):
    node._publish_drive(0.1, speed, now=now)
    return node.sent[-1].drive.speed


def test_off_by_default(make):
    node = make()
    assert node.ramp_limit is None
    assert asked(node, 2.0) == 2.0


def test_every_command_is_held_to_the_limit_and_the_node_knows_what_it_sent(make):
    node = make('-p', 'ramp_topic:=/ramp/state')
    assert asked(node, 2.0) == 0.0                      # nothing heard yet
    for value, given in ((1.2, 1.2), (math.inf, 2.0), (0.0, 0.0), (math.nan, 0.0)):
        node.ramp_callback(limit(value))
        assert asked(node, 2.0) == given
        assert node.last_commanded_speed == given       # the next tick's speed ramp starts from here
    assert node.sent[-1].drive.steering_angle == pytest.approx(0.1)


def test_a_quiet_ramp_node_stops_the_car(make):
    node = make('-p', 'ramp_topic:=/ramp/state')
    node.ramp_callback(limit(math.inf))
    now = node.get_clock().now()
    assert asked(node, 2.0, now + Duration(seconds=0.2)) == 2.0
    assert asked(node, 2.0, now + Duration(seconds=0.5)) == 0.0
