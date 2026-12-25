"""time_trial:=true in the real PurePursuitNode: no other car is assumed, whatever else asks for one.

Oracle: spec, docs/racing-autonomy.md#time-trial. Each case is paired with the same scene in race mode, so a
scene that would never have triggered following proves nothing by accident. Nodes publish on /test_only/drive.

    python3 -m pytest src/pure_pursuit/test/test_time_trial_node.py   (isolated ROS domain)
"""
import numpy as np
import pytest
import rclpy
from rclpy.duration import Duration
from rclpy.parameter import Parameter
from sensor_msgs.msg import Joy

from pure_pursuit import time_trial
from pure_pursuit.pure_pursuit_node import PurePursuitNode
from test_opponent_integration import (  # noqa: F401 (fixture)
    profiled_csv, _capture_published, _car_ahead_scan, _clear_scan, _one_command_interval,
    _range_for_body_clearance, _set_pose,
)

LB = 4
RACE = ('-p', 'enable_opponent_following:=true', '-p', 'enable_opponent_overtake:=false')
#: The worst a config layer or launch line could ask for.
EVERYTHING = ('-p', 'enable_opponent_following:=true', '-p', 'enable_opponent_overtake:=true',
              '-p', 'enable_local_pass_planner:=true')
TRIAL = ('-p', 'time_trial:=true')


@pytest.fixture
def make(profiled_csv):  # noqa: F811
    nodes = []

    def build(*params):
        rclpy.init(args=['--ros-args', '-p', f'waypoints_file:={profiled_csv}',
                         '-p', 'steering_law:=delay_lqr', *params,
                         '-p', 'drive_topic:=/test_only/drive'])
        node = PurePursuitNode()
        nodes.append(node)
        assert node.drive_pub.topic_name == '/test_only/drive'
        assert node.enable_deadman is True
        return node

    yield build
    for node in nodes:
        node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


def _joy(node, held=True, buttons=LB + 1):
    msg = Joy()
    msg.buttons = [0] * buttons
    if buttons > LB:
        msg.buttons[LB] = int(held)
    node.joy_callback(msg)


def _drive(node, scan, ticks=12, lb=lambda node: _joy(node)):
    """``ticks`` control ticks of 25 ms at one spot on the line; returns the published messages."""
    published = _capture_published(node)
    clock = [0.0]
    node._now_sec = lambda: clock[0]      # clock boundary, not driving logic
    _set_pose(node, -1.5, -1.2)
    for step in range(ticks):
        clock[0] = step * 0.025
        lb(node)
        node.scan_callback(scan)
        _one_command_interval(node)
        node.control_loop()
    return published


def test_a_car_ahead_is_not_followed_in_a_time_trial(make):
    scan, _ = _car_ahead_scan(1.8)
    race = make(*RACE)
    raced = _drive(race, scan)[-1].drive.speed
    assert race.follow_speed_cap is not None, 'precondition: race mode follows this car'
    race.destroy_node(), rclpy.shutdown()

    trial = make(*EVERYTHING, *TRIAL)
    alone = _drive(trial, scan)[-1].drive.speed
    assert trial.follow_speed_cap is None
    assert trial.opponent.arc_length is None     # not even tracked
    assert trial.overtake_active is False
    # the same speed as with nothing there: no slowdown for it at all
    clear = _drive(trial, _clear_scan())[-1].drive.speed
    assert alone == pytest.approx(clear, abs=1e-6)
    assert alone > raced


@pytest.mark.parametrize('params', [EVERYTHING, RACE, ('-p', 'enable_opponent_overtake:=true')])
def test_every_switch_is_off_whatever_the_parameters_ask_for(make, params):
    node = make(*params, *TRIAL)
    assert {name: getattr(node, name) for name in time_trial.NO_OTHER_CARS} == time_trial.NO_OTHER_CARS


def test_without_it_race_mode_is_what_the_parameters_say(make):
    node = make(*RACE)
    assert node.time_trial is False
    assert (node.enable_opponent_following, node.enable_opponent_overtake) == (True, False)


def test_a_live_tune_cannot_switch_passing_back_on(make):
    node = make(*TRIAL)
    result = node.set_parameters([Parameter('enable_opponent_overtake', Parameter.Type.BOOL, True)])[0]
    assert not result.successful
    assert 'time trial' in result.reason
    assert node.enable_opponent_overtake is False
    assert node.set_parameters([Parameter('max_speed', Parameter.Type.DOUBLE, 2.0)])[0].successful
    # the dashboard reads this catalogue value back: it must say off, not the YAML's on
    assert node._tunable_values['enable_opponent_overtake'] is False


def _wall_across(distance):
    """A flat wall square across the path, ``distance`` m ahead of the LiDAR."""
    scan = _clear_scan()
    cosine = np.cos(scan.angle_min + np.arange(len(scan.ranges)) * scan.angle_increment)
    ahead = np.where(cosine > 0.1, distance / np.maximum(cosine, 0.1), 10.0)
    scan.ranges = [float(r) for r in np.minimum(scan.ranges, ahead)]
    return scan


def test_it_still_stops_for_something_right_in_front(make):
    node = make(*EVERYTHING, *TRIAL)
    assert _drive(node, _wall_across(_range_for_body_clearance(node, 0.02)))[-1].drive.speed == 0.0
    assert node.last_decision_state == 'body_contact'


def test_it_still_brakes_for_a_wall_across_the_path(make):
    node = make(*EVERYTHING, *TRIAL, '-p', 'enable_arc_braking_cap:=true', '-p', 'arc_braking_decel:=3.0',
                '-p', 'arc_braking_response_sec:=0.25')
    free = _drive(node, _clear_scan())[-1].drive.speed
    braked = _drive(node, _wall_across(0.8))[-1].drive.speed
    # oracle: the closed form in test_arc_braking_cap_node.py, 0.45 m of usable path: -0.75 + sqrt(0.75^2 + 2.7)
    assert braked == pytest.approx(1.06, abs=0.03)
    assert free > 1.2


# --- LB deadman, four deny paths. The control: LB held drives in the same scene. ---

def test_lb_held_drives(make):
    assert _drive(make(*TRIAL), _clear_scan())[-1].drive.speed > 0.5


def _never(node):
    pass


def _stale(node):
    if node.last_joy_time is None:
        _joy(node)
    node.last_joy_time = node.get_clock().now() - Duration(seconds=node.joy_timeout_sec + 0.05)


@pytest.mark.parametrize('lb', [
    pytest.param(lambda node: _joy(node, held=False), id='released'),
    pytest.param(_never, id='no joystick ever heard'),
    pytest.param(_stale, id='joystick went silent'),
    pytest.param(lambda node: _joy(node, buttons=LB), id='the button is missing'),
])
def test_without_lb_it_never_drives(make, lb):
    published = _drive(make(*TRIAL), _clear_scan(), lb=lb)
    assert published
    assert all(msg.drive.speed == 0.0 for msg in published)
