"""vehicle_state_node with remove_gravity: what a slope does to /odom/fused. Needs ROS sourced; publishes no drive topic."""
import math

import pytest

rclpy = pytest.importorskip('rclpy')
from nav_msgs.msg import Odometry  # noqa: E402
from sensor_msgs.msg import Imu  # noqa: E402

from imu_bridge import vehicle_state_node as module  # noqa: E402

G, NOSE = 9.80665, math.radians(8.53)      # the 15 % test ramp


@pytest.fixture
def given(monkeypatch):
    """Drives a node 0.5 s level and 0.5 s up the ramp at a steady 1.5 m/s; returns the forward readings its estimator got."""
    def run(*args):
        rclpy.init(args=['--ros-args', *args])
        node = module.VehicleStateNode()
        got = []
        monkeypatch.setattr(node.est, 'on_imu', lambda source, t, stamp, x, z, w: got.append(x))
        wheels = Odometry()
        wheels.twist.twist.linear.x = 1.5
        node._on_odom(wheels)
        for k in range(200):
            nose = 0.0 if k < 100 else min((k - 99) * 0.1, 1.0) * NOSE
            msg = Imu()
            msg.header.stamp.sec, msg.header.stamp.nanosec = 10, k * 5_000_000
            msg.linear_acceleration.x, msg.linear_acceleration.z = G * math.sin(nose), G * math.cos(nose)
            msg.angular_velocity.y = -0.1 * NOSE / 0.005 if 100 <= k < 110 else 0.0
            node._on_imu('bno', msg)
        node.destroy_node()
        rclpy.shutdown()
        return got

    yield run
    if rclpy.ok():
        rclpy.shutdown()


def test_off_by_default_the_slope_reads_as_speeding_up(given):
    assert given()[-1] == pytest.approx(G * math.sin(NOSE))


def test_with_it_on_the_slope_reads_as_nothing_and_the_flat_is_untouched(given):
    got = given('-p', 'remove_gravity:=true')
    assert got[:100] == [0.0] * 100
    assert max(map(abs, got[110:])) < 0.1


def test_speeding_up_on_the_flat_is_not_taken_for_a_slope(monkeypatch):
    """2.5 s at 3 m/s^2. Without the wheels the accelerometer alone would tip the estimate by 5 degrees."""
    rclpy.init(args=['--ros-args', '-p', 'remove_gravity:=true'])
    node = module.VehicleStateNode()
    got = []
    monkeypatch.setattr(node.est, 'on_imu', lambda source, t, stamp, x, z, w: got.append(x))
    for k in range(600):
        push = 0.0 if k < 100 else 3.0
        wheels = Odometry()
        wheels.twist.twist.linear.x = max(k - 100, 0) * 0.015
        node._on_odom(wheels)
        msg = Imu()
        msg.header.stamp.sec, msg.header.stamp.nanosec = 10 + k // 200, k % 200 * 5_000_000
        msg.linear_acceleration.x, msg.linear_acceleration.z = push, G
        node._on_imu('bno', msg)
    assert got == [0.0] * 100 + [3.0] * 500
    node.destroy_node()
