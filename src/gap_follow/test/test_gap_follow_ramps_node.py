"""gap_follow_node with ramp_topic set: every command is held to ramp_node's limit, and a quiet ramp_node stops the car.

Needs ROS sourced. The deadman stays ENABLED, and every node publishes on /test_only/drive, never /drive.
"""
import math

import pytest

rclpy = pytest.importorskip('rclpy')
from rclpy.duration import Duration  # noqa: E402
from sensor_msgs.msg import JointState  # noqa: E402

from gap_follow.gap_follow_node import GapFollowNode  # noqa: E402

TEST_ONLY_DRIVE = ['-p', 'drive_topic:=/test_only/drive']   # last in every rclpy.init: test_gap_follow_node.py


@pytest.fixture
def make():
    nodes = []

    def build(*extra):
        rclpy.init(args=['--ros-args', *extra, *TEST_ONLY_DRIVE])
        node = GapFollowNode()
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


def test_a_reverse_escape_is_not_turned_into_a_stop(make):
    """A quiet ramp_node must not hold a car nose-in against a wall: backing out is not driving over a ramp."""
    node = make('-p', 'ramp_topic:=/ramp/state')
    node.ramp_callback(limit(0.0))
    assert asked(node, -0.3) == pytest.approx(-0.3)
