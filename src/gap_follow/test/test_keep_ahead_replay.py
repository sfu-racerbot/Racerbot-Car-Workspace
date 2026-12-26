"""The recorded run-up to rb2's nose-in stop 20261111-142254, through the real node (docs/gap-follow.md#keeping-the-way-out-ahead).

Past the post in the U-turn the way out was ahead, and the car left it for an opening beside it at 70-90 degrees that
the LiDAR only saw because the inner wall had dropped out of view in the turn. Needs ROS sourced. The fixture and the
replay are test_reverse_escape_replay.py's; LB is held and the drive topic is /test_only/drive.
"""
import math
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import rclpy

from gap_follow import opponent_tracking
from gap_follow.gap_follow_node import GapFollowNode
from test_reverse_escape_replay import DT, FIXTURE, TEST_ONLY_DRIVE, replay, stop_index

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'tools', 'f1tenth_sim'))
import gap_mirror  # noqa: E402


#: As it was driven: a time trial, one car alone.
ALONE = ('-p', 'enable_opponent_awareness:=false')


def run_up(monkeypatch, *extra, alone=ALONE):
    """The node's aim (deg, left positive) on every scan from 1.3 to 0.7 s before the stop, and their indices."""
    aims = []
    original = GapFollowNode.scan_callback

    def spy(node, scan):
        original(node, scan)
        aims.append(aim_deg(node, scan))

    monkeypatch.setattr(GapFollowNode, 'scan_callback', spy)
    data, sent = replay(monkeypatch, [*alone, *extra])
    assert len(aims) == len(sent)
    window = range(stop_index(data) - round(1.3 / DT), stop_index(data) - round(0.7 / DT))
    chosen = np.array([aims[i] for i in window])
    assert np.isfinite(chosen).all()
    return chosen, window


def aim_deg(controller, scan):
    """The bearing the controller last aimed at. Its window starts at -90 degrees (forward_fov_deg is 180)."""
    if controller.previous_target_idx is None:
        return math.nan
    first_beam = int((-math.pi / 2.0 - scan.angle_min) / scan.angle_increment)
    return math.degrees(scan.angle_min + (first_beam + controller.previous_target_idx) * scan.angle_increment)


def test_the_car_keeps_the_way_out_ahead(monkeypatch):
    aims, _window = run_up(monkeypatch)                          # shipped values
    assert np.abs(aims).max() < 60.0


def test_without_the_rule_it_turns_for_the_opening_beside_it(monkeypatch):
    # precondition for the test above: this recording does show the wrong turn
    aims, _window = run_up(monkeypatch, '-p', 'gap_keep_ahead_deg:=0.0')
    assert (np.abs(aims) > 60.0).mean() > 0.5


def test_behind_another_car_the_rule_is_off(monkeypatch):
    # The car ahead may be what blocks the way ahead. A follower at the U-turn behind a 1 m/s car got stuck otherwise.
    follow(monkeypatch)
    aims, _window = run_up(monkeypatch, alone=())                 # shipped: opponent awareness on
    assert (np.abs(aims) > 60.0).mean() > 0.5


def follow(monkeypatch):
    """The opponent layer reports a car it follows, 3 m ahead, on every scan."""
    monkeypatch.setattr(opponent_tracking.OpponentAwareness, 'followed_body', lambda _self: [(3.0, 0.0, 1.0, 0.0, 2.7, 2.4)])


@pytest.mark.parametrize('keep_deg, following', [(50.0, False), (50.0, True), (0.0, False)])
def test_the_simulators_controller_aims_where_the_node_does(monkeypatch, keep_deg, following):
    if following:
        follow(monkeypatch)
    aims, window = run_up(monkeypatch, '-p', f'gap_keep_ahead_deg:={keep_deg}', alone=() if following else ALONE)
    data = np.load(FIXTURE)
    lidar = SimpleNamespace(**{k: float(data[k]) for k in ('angle_min', 'angle_increment', 'range_min')})
    mirror = gap_mirror.GapController({**gap_mirror.node_params(car_id='rb2'), 'enable_opponent_awareness': following,
                                       'gap_keep_ahead_deg': keep_deg}, lidar)
    mirrored = []
    for i in range(window[-1] + 1):
        mirror.command(data['ranges'][i].astype(float), float(data['odom_speeds'][i]), i)
        mirrored.append(aim_deg(mirror, lidar))
    assert mirrored[window[0]:] == pytest.approx(list(aims), abs=3.0)      # deg; the node times its slew by the clock


@pytest.mark.parametrize('value', ['-1.0', '90.0', '.nan'])
def test_a_bad_value_refuses_to_start(value):
    rclpy.init(args=['--ros-args', '-p', f'gap_keep_ahead_deg:={value}', *TEST_ONLY_DRIVE])
    try:
        with pytest.raises(ValueError, match='gap_keep_ahead_deg'):
            GapFollowNode()
    finally:
        rclpy.shutdown()
