"""The real RampNode, fed messages by hand. Needs ROS sourced; skipped without it. It can't move a car: it publishes no drive topic."""
import math

import numpy as np
import pytest

rclpy = pytest.importorskip('rclpy')
from nav_msgs.msg import Odometry  # noqa: E402
from sensor_msgs.msg import CameraInfo, Image, Imu, LaserScan  # noqa: E402

from ramp_support.core import RampLimit  # noqa: E402
from ramp_support.geometry import Ramp, save_ramps  # noqa: E402
from ramp_support.ramp_node import RampNode  # noqa: E402

G = 9.81


@pytest.fixture
def make():
    nodes = []

    def build(*args):
        rclpy.init(args=['--ros-args', *args])
        nodes.append(RampNode())
        node = nodes[-1]
        node.sent = []
        node.state_pub.publish = lambda m: node.sent.append(('state', m))
        node.scan_pub.publish = lambda m: node.sent.append(('scan', m))
        return node

    yield build
    for node in nodes:
        node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


def stamped(msg, t):
    msg.header.stamp.sec, msg.header.stamp.nanosec = int(t), int(round((t - int(t)) * 1e9))
    return msg


def scan_at(t, metres=5.0):
    msg = stamped(LaserScan(), t)
    msg.header.frame_id = 'laser'
    msg.angle_min, msg.angle_increment = -math.radians(135), math.radians(0.25)
    msg.range_min, msg.range_max = 0.06, 25.0
    msg.ranges = [metres] * 1081
    return msg


def floor_picture(t, f=30.0, height=0.15):
    """A level floor from a level camera, 53 x 60 pixels: depth = f * height / rows below the middle."""
    down = np.arange(60) + 0.5 - 30
    z = np.zeros(60)
    z[down > 0] = f * height / down[down > 0]
    z[z > 6.0] = 0.0
    msg = stamped(Image(), t)
    msg.height, msg.width, msg.step, msg.encoding, msg.is_bigendian = 60, 53, 106, '16UC1', 0
    msg.data = np.repeat(np.round(z * 1000)[:, None], 53, axis=1).astype('<u2').tobytes()
    return msg


def still(node, until, nose=0.0):
    """Standing for ``until`` s from t = 10, on level ground for the first tenth."""
    for k in range(int(round(until * 100)) + 1):
        msg = stamped(Imu(), 10.0 + k * 0.01)
        here = 0.0 if k <= 10 else nose
        msg.linear_acceleration.x, msg.linear_acceleration.z = G * math.sin(here), G * math.cos(here)
        msg.angular_velocity.y = -nose / 0.01 if k == 11 else 0.0      # nose up turns the car backwards about y
        node._on_imu(msg)
    node._on_odom(Odometry())


def pictures(node, *times):
    info = CameraInfo()
    info.k = [30.0, 0.0, 26.5, 0.0, 30.0, 30.0, 0.0, 0.0, 1.0]
    node._on_info(info)
    for t in times:
        node._on_depth(floor_picture(t))


def limit(state):
    return dict(zip(state.name, state.position))['speed_limit']


def test_on_a_flat_floor_the_scan_goes_through_and_the_limit_is_the_top_speed(make):
    node = make()
    still(node, 1.0)
    pictures(node, 10.93, 11.0)
    node._on_scan(scan_at(11.0, 5.0))
    (first, state), (second, scan) = node.sent
    assert (first, second) == ('state', 'scan')            # the limit is there before the scan it belongs to
    assert list(scan.ranges) == [5.0] * 1081
    assert (scan.header.stamp.sec, scan.header.frame_id, scan.range_max) == (11, 'laser', 25.0)
    assert limit(state) == 3.0 and dict(zip(state.name, state.position))['camera_ok'] == 1.0
    drives = RampLimit()
    drives.update(0.0, state.name, state.position)
    assert drives.cap(0.1, 5.0) == 3.0


def test_with_the_camera_silent_on_a_slope_the_limit_is_zero(make):
    node = make()
    still(node, 1.0, nose=math.radians(8.5))
    node._on_scan(scan_at(11.0))
    assert limit(node.sent[0][1]) == 0.0


def test_a_picture_that_cannot_be_read_does_not_end_the_node(make):
    node = make()
    pictures(node)
    bad = floor_picture(11.0)
    bad.encoding = 'rgb8'
    node._on_depth(bad)
    node._on_scan(scan_at(11.0))
    assert limit(node.sent[0][1]) == 0.0                   # no picture and no tilt


def test_a_car_without_a_depth_camera_does_not_wait_for_one(make):
    node = make('-p', 'has_depth_camera:=false')
    still(node, 1.0)
    node._on_scan(scan_at(11.0))
    assert limit(node.sent[0][1]) == math.inf


@pytest.mark.parametrize('marked', [True, False])
def test_the_maps_ramps_are_read_when_there_are_any(make, tmp_path, marked):
    (tmp_path / 'hall.yaml').write_text('image: hall.pgm\n')
    if marked:
        save_ramps(tmp_path / 'hall_ramps.yaml', [Ramp(x=3.0, y=0.0, yaw=0.0, up=1.2, top=0.6, down=1.2, height=0.18, width=2.0)])
    node = make('-p', f'map_yaml:={tmp_path / "hall.yaml"}')
    assert (node.core.awareness.zones is not None) is marked


@pytest.mark.parametrize('topic', ['out_scan_topic:=/drive', 'state_topic:=/ackermann_cmd', 'out_scan_topic:=/scan'])
def test_it_refuses_to_start_on_a_topic_that_drives_or_on_its_own_input(make, topic):
    with pytest.raises(ValueError):
        make('-p', topic)
