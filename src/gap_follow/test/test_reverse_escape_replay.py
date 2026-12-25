"""Reverse escape on the recorded nose-in stop of rb2 20261111-142254 (docs/gap-follow.md#reverse-escape).

Fixture nose_in_rb2_20261111-142254.npz (tools/run_analysis/scan_window_fixture.py): 260 scans of 100.95-107.45 s on the
fixture clock (first /scan or /joy; 101.5-108.0 on intent_report's), with the wheel speed the node had. The car arrives
at 3.6 m/s, brakes and sits 0.22 m from the bumper from 104.7 s (nothing else moves). The scans and speeds are fed
to the real node at their recorded 25 ms cadence with LB held. The recorded scans cannot react to a reverse, so this
checks the decision to start one, and the timing of it. Needs ROS sourced.
"""
import os
import sys

import numpy as np
import pytest
import rclpy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Joy, LaserScan

from gap_follow.gap_follow_node import GapFollowNode
from racerbot_car.layers import layered

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'tools', 'f1tenth_sim'))
import gap_mirror  # noqa: E402

FIXTURE = os.path.join(HERE, 'data', 'nose_in_rb2_20261111-142254.npz')
CONFIG = os.path.join(HERE, '..', 'config', 'gap_follow.yaml')
DT = 0.025
TEST_ONLY_DRIVE = ['-p', 'drive_topic:=/test_only/drive']
ON = ['-p', 'enable_reverse_escape:=true']
ALONE = ['-p', 'enable_opponent_awareness:=false']      # as that run was driven: a time trial


def replay(monkeypatch, extra):
    monkeypatch.setenv('RACERBOT_CAR', 'rb2')
    args = ['--ros-args']
    for file in layered(CONFIG, 'gap_follow.yaml', 'rb2'):
        args += ['--params-file', file]
    rclpy.init(args=[*args, *extra, *TEST_ONLY_DRIVE])
    node = GapFollowNode()
    data = np.load(FIXTURE)
    sent = []
    original = node.drive_pub.publish
    node.drive_pub.publish = lambda m: (sent.append(m.drive.speed), original(m))
    try:
        for i, ranges in enumerate(data['ranges']):
            joy = Joy()
            joy.buttons = [0] * 5
            joy.buttons[4] = 1
            node.joy_callback(joy)
            odom = Odometry()
            odom.twist.twist.linear.x = float(data['odom_speeds'][i])
            node.odom_callback(odom)
            scan = LaserScan()
            scan.angle_min, scan.angle_increment = float(data['angle_min']), float(data['angle_increment'])
            scan.angle_max = scan.angle_min + (len(ranges) - 1) * scan.angle_increment
            scan.range_min, scan.range_max = float(data['range_min']), float(data['range_max'])
            scan.ranges = [float(r) for r in ranges]
            stamp = 100.0 + float(data['times'][i])
            scan.header.stamp.sec, scan.header.stamp.nanosec = int(stamp), int(round((stamp - int(stamp)) * 1e9))
            node.scan_callback(scan)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return data, sent


def stop_index(data):
    """First scan with the recorded wheel speed under 0.1 m/s after the car had been driving above 1 m/s."""
    v = np.abs(data['odom_speeds'])
    moving = np.flatnonzero(v > 1.0)
    return int(moving[-1] + 1 + np.flatnonzero(v[moving[-1] + 1:] < 0.1)[0])


def test_with_the_feature_on_the_first_reverse_comes_half_a_second_after_the_stop(monkeypatch):
    data, sent = replay(monkeypatch, [*ON, *ALONE])
    stop = stop_index(data)
    first = next(i for i, s in enumerate(sent) if s < 0.0)
    # recorded measurement: stopped from the 104.7 s mark (fixture 104.1) with 0.43 m of LiDAR range (0.22 m
    # from the bumper); the machine waits wait_sec 0.5 s after the first blocked, stopped tick.
    assert 0.5 <= (first - stop) * DT <= 0.7, (first - stop) * DT                   # s
    assert max(s for s in sent[first:first + 10]) <= 0.0
    assert min(sent[first:first + 10]) >= -0.30 - 1e-12                              # m/s
    assert all(s >= 0.0 for s in sent[:first])


def test_with_other_cars_on_the_track_it_never_backs_up(monkeypatch):
    _data, sent = replay(monkeypatch, ON)                    # shipped: opponent awareness on
    assert min(sent) >= 0.0


def test_with_the_feature_off_the_same_replay_never_goes_negative(monkeypatch):
    data, sent = replay(monkeypatch, [])
    assert len(sent) == len(data['ranges'])
    assert min(sent) >= 0.0
    assert stop_index(data) > 0


def test_the_recorded_car_was_stopped_for_over_two_seconds_with_zero_commands(monkeypatch):
    # precondition for the two tests above: the stop is real in the replayed (feature off) commands
    data, sent = replay(monkeypatch, [])
    stop = stop_index(data)
    assert all(s == 0.0 for s in sent[stop + 5:stop + 80])                           # 2 s of zero command


class _Lidar:
    def __init__(self, data):
        self.angle_min, self.angle_increment = float(data['angle_min']), float(data['angle_increment'])
        self.range_min = float(data['range_min'])


def mirror_replay(data, **changes):
    controller = gap_mirror.GapController({**gap_mirror.node_params(car_id='rb2'), **changes}, _Lidar(data))
    return [controller.command(np.asarray(scan, dtype=float), float(v), i)[1]
            for i, (scan, v) in enumerate(zip(data['ranges'], data['odom_speeds']))]


def test_the_simulators_controller_reverses_when_the_node_does(monkeypatch):
    # Every simulator number in docs/gap-follow.md#reverse-escape comes from gap_mirror.
    data, sent = replay(monkeypatch, [*ON, *ALONE])
    mirrored = mirror_replay(data, enable_reverse_escape=True, enable_opponent_awareness=False)
    node_ticks = [i for i, s in enumerate(sent) if s < 0.0]
    mirror_ticks = [i for i, s in enumerate(mirrored) if s < 0.0]
    # Two scans of slack: the node times the wait by the recorded scan stamps, the mirror counts 25 ms a scan.
    assert node_ticks and abs(node_ticks[0] - mirror_ticks[0]) <= 2 and abs(len(node_ticks) - len(mirror_ticks)) <= 2
    assert {sent[i] for i in node_ticks} == {mirrored[i] for i in mirror_ticks} == {-0.30}


@pytest.mark.parametrize('changes', [{}, {'enable_reverse_escape': True}])
def test_the_simulators_controller_does_not_reverse_as_shipped_or_with_other_cars(changes):
    data = np.load(FIXTURE)
    assert min(mirror_replay(data, **changes)) >= 0.0


def test_the_simulators_defaults_for_old_parameter_files_are_the_shipped_values():
    shipped = gap_mirror.node_params(car_id='rb2')
    assert {name: shipped[name] for name in gap_mirror.REVERSE_DEFAULTS} == gap_mirror.REVERSE_DEFAULTS
