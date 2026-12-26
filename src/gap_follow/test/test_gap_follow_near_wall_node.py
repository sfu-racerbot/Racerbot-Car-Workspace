"""The near-wall speed in the real GapFollowNode (docs/gap-follow.md#near-wall-speed).

A wall close beside the body used to hold the car at a crawl or a stop although the
body had room and its path was clear. Needs ROS sourced. LB is faked through the
node's own joy_callback, and every node publishes on /test_only/drive, never /drive.

Geometry: the body is 0.31 m wide, so a wall 0.20 m to the side of the LiDAR is
4.5 cm off it, inside the 5 cm band that swept_path_clearance adds a side. Each speed
is read after several ticks at the odometry speed the test names.
"""
import math
import sys
from pathlib import Path

import pytest
import rclpy
from rclpy.duration import Duration

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_gap_follow_corners_node import _record_details  # noqa: E402
from test_gap_follow_flank_creep_node import (  # noqa: E402
    TEST_ONLY_DRIVE, _capture, _joy, _make, _odom, _scan, _tick, make)  # noqa: F401

from gap_follow.gap_follow_node import GapFollowNode  # noqa: E402

HALF_WIDTH = 0.155
OFF = ['-p', 'near_wall_speed:=0.0']
NO_BOOST = ['-p', 'enable_launch_boost:=false']


def beside(clearance, **kw):
    return _scan(wall_left=HALF_WIDTH + clearance, **kw)


def settle(node, scan, speed, ticks=12, **kw):
    """Speeds commanded over ``ticks`` ticks at a steady measured ``speed``."""
    published = _capture(node)
    for _ in range(ticks):
        node.last_command_time = node.get_clock().now() - Duration(seconds=0.025)
        _tick(node, scan, speed=speed, **kw)
    return [m.drive.speed for m in published]


@pytest.mark.parametrize('clearance', [0.036, 0.045])
def test_beside_a_wall_with_room_it_goes_faster_than_a_crawl(make, clearance):  # noqa: F811
    node = make(NO_BOOST)
    speed = settle(node, beside(clearance), 0.6)[-1]
    allowed = 0.4 + 0.6 * (clearance - 0.03) / 0.07   # the shipped 0.4..1.0 over 3..10 cm
    assert 0.4 < speed <= allowed + 0.02
    assert node.escape_creep_speed == 0.4 and node.near_wall_speed == 1.0


@pytest.mark.parametrize('clearance', [0.036, 0.045])
def test_without_it_the_same_scene_is_a_crawl_at_most(make, clearance):  # noqa: F811
    """What it replaces, and what near_wall_speed 0 gives back."""
    node = make([*NO_BOOST, *OFF])
    assert settle(node, beside(clearance), 0.6)[-1] <= 0.4


def test_it_is_off_unless_the_config_turns_it_on(make):  # noqa: F811
    assert make(use_config=False).near_wall_speed == 0.0


def test_a_touching_wall_still_stops(make):  # noqa: F811
    assert settle(make(NO_BOOST), beside(-0.005), 0.0) == [0.0] * 12


def test_a_block_in_the_path_beside_a_wall_is_braked_for_as_before(make):  # noqa: F811
    """0.6 m of road left: the rule allows nothing, so on and off command the same."""
    scan = beside(0.045, block=(-135.0, 60.0, 0.6))
    before = settle(make([*NO_BOOST, *OFF]), scan, 0.8)
    assert settle(make(NO_BOOST), scan, 0.8) == before


def test_ttc_still_trips_on_something_in_the_path(make):  # noqa: F811
    """0.19 m off the bumper at 0.8 m/s is under TTC's 0.30 s. TTC only lets go of a wall
    beside the path, so this stops, wall alongside or not."""
    scan = beside(0.045, block=(-20.0, 20.0, 0.40))
    node = make(NO_BOOST)
    assert settle(node, scan, 0.8) == [0.0] * 12
    assert node.last_decision_state == 'ttc_brake'


def test_a_wall_beside_the_rear_half_only_slows_it(make):  # noqa: F811
    """1.5 cm off the rear quarter, out of the +-90 deg the rest of the node looks at."""
    scan = beside(0.045)
    bearing = math.radians(125.0)
    i = round((bearing - scan.angle_min) / scan.angle_increment)
    scan.ranges[i] = (HALF_WIDTH + 0.015) / math.sin(bearing)   # x = 0.14 m, inside the body's length
    node = make(NO_BOOST)
    assert settle(node, scan, 0.6)[-1] <= node.escape_creep_speed
    assert settle(node, beside(0.045), 0.6)[-1] > node.escape_creep_speed


def test_steering_into_the_wall_still_stops(make):  # noqa: F811
    scan = beside(0.045, block=(-135.0, 24.0, 0.6))
    assert settle(make(NO_BOOST), scan, 0.0, ticks=20) == [0.0] * 20


def test_a_rack_still_pointing_at_the_wall_gets_nothing(make):  # noqa: F811
    node = make(NO_BOOST)
    published = _capture(node)
    node.steering_basis = 0.30
    _tick(node, beside(0.045))
    assert published[-1].drive.speed == 0.0
    assert published[-1].drive.steering_angle > 0.0


def test_a_car_going_faster_than_the_rule_allows_brakes_as_before(make):  # noqa: F811
    """With TTC and, so that the ceiling has to hold by itself, without it."""
    scan = beside(0.045)
    for ttc in ([], ['-p', 'enable_ttc:=false']):
        before = settle(make([*NO_BOOST, *ttc, *OFF]), scan, 1.8)
        on = make([*NO_BOOST, *ttc])
        assert settle(on, scan, 1.8) == before
        assert settle(on, scan, 1.2)[-1] > 0.4, 'precondition: at 1.2 m/s the rule applies'


def test_it_never_starts_or_keeps_a_launch(make):  # noqa: F811
    node = make()
    assert node.launch_boost.armed, 'precondition: the shipped config arms it'
    settle(node, beside(0.045), 0.0)
    assert not node.launch_boost.active


def test_the_decision_names_it(make):  # noqa: F811
    node = make(NO_BOOST)
    _record_details(node)
    settle(node, beside(0.045), 0.6)
    assert 'NEAR WALL' in node.recorded_details[-1]


# --- LB and the staleness stops come first, whatever this rule would allow ---

def _moving(make_node):
    node = make_node(NO_BOOST)
    assert settle(node, beside(0.045), 0.6)[-1] > 0.4, 'precondition: the rule is driving'
    return node, _capture(node)


def test_lb_released_is_zero(make):  # noqa: F811
    node, published = _moving(make)
    _tick(node, beside(0.045), held=False, speed=0.6)
    assert published[-1].drive.speed == 0.0


def test_joy_never_received_is_zero(make):  # noqa: F811
    node = make(NO_BOOST)
    assert settle(node, beside(0.045), 0.6, held=None) == [0.0] * 12


def test_stale_joy_is_zero(make):  # noqa: F811
    node, published = _moving(make)
    node.last_joy_time = node.get_clock().now() - Duration(seconds=node.joy_timeout_sec + 0.1)
    _odom(node, 0.6)
    node.scan_callback(beside(0.045))
    assert published[-1].drive.speed == 0.0


def test_stale_odometry_is_zero(make):  # noqa: F811
    node, published = _moving(make)
    node.last_odom_time = node.get_clock().now() - Duration(seconds=node.odom_timeout_sec + 0.1)
    _joy(node)
    node.scan_callback(beside(0.045))
    assert published[-1].drive.speed == 0.0


@pytest.mark.parametrize('param, value', [
    ('near_wall_speed', -0.1), ('near_wall_speed', 2.1), ('near_wall_speed', math.nan),
    ('near_wall_margin', 0.0), ('near_wall_margin', 0.2),
    ('near_wall_full_clearance', 0.02), ('near_wall_full_clearance', 0.5),
    ('near_wall_fov_deg', 170.0), ('near_wall_fov_deg', 300.0)])
def test_bad_values_refuse_to_start(param, value):
    text = '.nan' if math.isnan(value) else value
    rclpy.init(args=['--ros-args', '-p', f'{param}:={text}', *TEST_ONLY_DRIVE])
    try:
        with pytest.raises(RuntimeError, match='near_wall'):
            GapFollowNode()
    finally:
        rclpy.shutdown()
