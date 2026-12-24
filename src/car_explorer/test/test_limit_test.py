"""The venue tuner's driving (car_explorer/limit_test.py) against a car whose limits the test chose (fake_car.py).

Two halves: it finds the limits it was given, and every way a session can go wrong ends it with no result and the car
stopped. Run: python3 -m pytest src/car_explorer/test/ -q
"""

from dataclasses import replace
import math

import numpy as np
import pytest

from car_explorer.autotest import BRAKE, DONE, WAIT, Body, ConfigError, Limits
from car_explorer.limit_test import LimitPlan, assumed_decel, circle_room_needed, clear_radius, ladder_room
from fake_car import TICK, FakeCar, drive

LIMITS = Limits(steer_left=0.43, steer_right=-0.43)


@pytest.fixture(scope='module')
def clean():
    """One whole session on a car that corners 3.4 m/s^2 left and 3.0 right, and brakes 3.5."""
    car = FakeCar(left=3.4, right=3.0, brakes=3.5)
    return (*drive(car), car)


# --- it finds what it was given ---------------------------------------------------------------------

def test_a_clean_session_finds_both_cornering_limits(clean):
    tester, _, car = clean
    assert tester.ok, tester.why
    for side, truth in (('circle_left', car.left), ('circle_right', car.right)):
        found = tester.measurements[side]
        assert found['limit'] == pytest.approx(truth, rel=0.02)
        assert found['repeat'] == pytest.approx(truth, rel=0.02)


def test_the_climb_reaches_the_limit_in_small_steps_and_no_further_than_it_must(clean):
    tester, log, car = clean
    steps = np.array(tester.measurements['circle_left']['steps'])
    speeds = steps[:, 2]
    assert speeds[0] == pytest.approx(1.0, abs=0.05)
    assert np.all(np.diff(speeds) < 0.22) and np.all(np.diff(speeds)[steps[:-1, 1] > 1.6] < 0.12)
    limit_speed = math.sqrt(car.left * 1.0)                 # on the 1.0 m circle
    assert speeds[-1] < limit_speed + 0.45                  # a few steps to be sure, then it backs off


def test_the_motor_controllers_limit_is_not_called_the_tyres(clean):
    tester, _, car = clean
    assert tester.measurements['stop_kind'] == 'motor controller'
    assert max(s['slip'] for s in tester.measurements['stops']) < 0.05


def test_locked_wheels_are_called_the_tyres():
    tester, _ = drive(FakeCar(tyres=3.0, brakes=6.0), plan=LimitPlan(tests=('steer', 'stops')))
    assert tester.ok, tester.why
    assert tester.measurements['stop_kind'] == 'tyres'
    assert tester.measurements['stops'][-1]['decel'] == pytest.approx(3.0, rel=0.08)


def test_a_wheel_speed_that_reads_high_does_not_raise_the_limit():
    tester, _ = drive(FakeCar(left=3.4, wheel_scale=1.10), plan=LimitPlan(tests=('steer', 'left')))
    assert tester.ok, tester.why
    assert tester.measurements['steering_steps']['wheel_over_ground'] == pytest.approx(1.10, abs=0.02)
    assert tester.measurements['circle_left']['limit'] == pytest.approx(3.4, rel=0.03)


def test_a_slow_lidar_picture_is_timed_and_does_not_read_as_wheel_slip():
    late = 0.05
    scans = []

    def spoil(_t, x, _tester):
        scans.append(x.scan)
        return replace(x, scan=scans[max(0, len(scans) - 1 - round(late / TICK))])
    tester, _ = drive(FakeCar(brakes=3.0), plan=LimitPlan(tests=('steer', 'stops')), spoil=spoil)
    assert tester.ok, tester.why
    # Half a tick of play: this car's gyro reads the turn rate of the tick that has just ended.
    assert tester.scan_lag == pytest.approx(late, abs=TICK / 2 + 0.003)
    assert max(s['slip'] for s in tester.measurements['stops']) < 0.06
    assert tester.measurements['stop_kind'] == 'motor controller'


# --- the car stops, and there is no result --------------------------------------------------------------

def assert_stopped_with_no_result(tester, log, why):
    assert tester.state == DONE and not tester.ok
    assert why in tester.why, tester.why
    assert log[-1, 1] == 0.0 and log[-1, 2] < 0.06          # told to stop, and standing
    assert log[:, 4].min() > 0.05                           # never at a wall


def running(name):
    return lambda tester: tester._runner is not None and tester._current.name == name


def test_no_command_ever_while_lb_is_up(clean):
    _, log, _ = clean
    assert (log[:, 3] == 0.0).sum() > 20
    assert np.all(log[log[:, 3] == 0.0, 1] == 0.0)


def test_without_lb_it_never_moves():
    car = FakeCar()
    tester, log = drive(car, seconds=5.0, spoil=lambda _t, x, _tester: replace(x, lb_held=False))
    assert np.all(log[:, 1] == 0.0) and np.all(log[:, 2] == 0.0) and not tester.ok


def test_letting_go_of_lb_mid_climb_stops_the_command_in_that_tick():
    release = []

    def spoil(t, x, tester):
        if not release and running('circle_left')(tester) and x.speed > 1.5:
            release.append(t)
        return replace(x, lb_held=x.lb_held and not (release and t < release[0] + 1.0))
    _, log = drive(FakeCar(left=3.4), plan=LimitPlan(tests=('steer', 'left')), spoil=spoil)
    k = int(np.searchsorted(log[:, 0], release[0] - 1e-6))
    assert log[k - 1, 1] > 1.0 and log[k, 1] == 0.0


def test_letting_go_of_lb_twice_in_one_test_ends_the_session():
    seen = {'last': -9.0}

    def spoil(t, x, tester):
        if running('circle_left')(tester) and x.speed > 0.8 and t > seen['last'] + 3.0:
            seen['last'] = t
        return replace(x, lb_held=x.lb_held and not t < seen['last'] + 1.0)
    tester, log = drive(FakeCar(), spoil=spoil)
    assert_stopped_with_no_result(tester, log, 'LB released twice')


@pytest.mark.parametrize('stale', [dict(scan_age=1.0), dict(speed_age=1.0), dict(yaw_rate_age=1.0), dict(yaw_rate=None),
                                   dict(yaw_rate=math.nan), dict(scan=None)])
def test_a_stale_or_missing_sensor_brakes_in_that_tick(stale):
    since = []

    def spoil(t, x, tester):
        if not since and running('circle_left')(tester) and x.speed > 1.5:
            since.append(t)
        return replace(x, **stale) if since else x
    tester, log = drive(FakeCar(), spoil=spoil, seconds=40.0)
    k = int(np.searchsorted(log[:, 0], since[0] - 1e-6))
    assert log[k - 1, 1] > 1.0 and np.all(log[k:, 1] == 0.0)
    assert not tester.ok and 'circle_left' not in tester.measurements


def test_the_rear_letting_go_ends_it_at_once_with_straight_wheels():
    car = FakeCar(rear_lets_go_at=2.5)
    tester, log = drive(car)
    assert_stopped_with_no_result(tester, log, 'the rear let go')
    slide = next(i for i, e in enumerate(tester.events) if 'rear let go' in str(e.get('reason', '')))
    assert slide and car.spun < 0.6
    braking = log[(log[:, 0] > log[-1, 0] - 1.0)]
    assert np.all(braking[1:, 1] == 0.0)


def test_a_front_that_lets_go_is_the_limit_and_not_a_slide(clean):
    tester, _, _ = clean
    assert tester.measurements['circle_left']['kind'] == 'front'
    steps = np.array(tester.measurements['circle_left']['steps'])
    assert steps[-1, 0] - steps[-1, 1] > 0.3                # it asked for clearly more than it got


@pytest.mark.parametrize('kw, why', [
    (dict(room=(5.0, 5.0)), 'clear ahead'),
    (dict(room=(8.0, 5.5)), 'clear all round that point'),
    (dict(wheel_scale=1.3), 'calibrate odometry first'),
    (dict(gyro_scale=1.08, room=(8.0, 7.2)), 'gyro'),
    (dict(gyro_scale=-1.0), 'does not follow the steering'),
    (dict(left=4.0, right=2.2), 'left and right disagree'),
])
def test_a_bad_test_says_why_and_gives_nothing(kw, why):
    tester, log = drive(FakeCar(**kw))
    assert_stopped_with_no_result(tester, log, why)


def test_two_climbs_that_disagree_give_nothing():
    car = FakeCar(left=4.0)

    def spoil(_t, _x, tester):
        if running('circle_left')(tester) and tester._runner.phase == 'repeat_low':
            car.left = 3.2                                  # the tyres picked up dust between the climbs
    tester, log = drive(car, spoil=spoil)
    assert_stopped_with_no_result(tester, log, 'the two climbs disagree')


def test_a_low_battery_ends_it():
    def spoil(t, x, _tester):
        return replace(x, voltage=10.2) if t > 12.0 else x
    tester, log = drive(FakeCar(), spoil=spoil)
    assert tester.state == DONE and not tester.ok and log[-1, 1] == 0.0
    assert 'battery' in (tester.why + tester.report()['end_reason'])


def test_someone_stepping_onto_the_circle_stops_the_car_before_them():
    car = FakeCar()

    def spoil(_t, x, tester):
        if not car.post and running('circle_left')(tester) and x.speed > 1.5:
            angle = math.atan2(car.pose[1], car.pose[0]) + 2.2          # 2.2 m further round the 1 m circle
            car.post = (math.cos(angle), math.sin(angle), 0.15)
        return replace(x, scan=car.scan())
    tester, log = drive(car, spoil=spoil)
    assert car.post and log[:, 1].max() > 1.5
    assert_stopped_with_no_result(tester, log, 'on the arc')


def test_a_car_still_gaining_at_the_speed_cap_gives_nothing():
    limits = replace(LIMITS, speed_cap=1.6)
    tester, log = drive(FakeCar(left=6.0), limits=limits)
    assert_stopped_with_no_result(tester, log, 'no limit found up to the 1.6 m/s cap')


def test_the_speed_cap_holds_in_every_test(clean):
    _, log, _ = clean
    assert log[:, 1].max() <= LIMITS.speed_cap


def test_a_car_that_keeps_rolling_after_a_stop_ends_the_session():
    class Rolling(FakeCar):
        def step(self, steering, speed):
            super().step(steering, max(speed, 0.2 if self.pose[0] > 0.0 else 0.0))
    tester, log = drive(Rolling(), seconds=60.0)
    assert tester.state == DONE and not tester.ok and 'told to stop' in tester.why
    assert np.all(log[-200:, 1] == 0.0) and log[-1, 0] < 20.0


def test_a_noisy_wheel_speed_at_a_standstill_still_counts_as_standing():
    rng = np.random.default_rng(4)
    tester, _ = drive(FakeCar(), plan=LimitPlan(tests=('steer',)), seconds=30.0,
                      spoil=lambda _t, x, _tester: replace(x, speed=x.speed + rng.normal(0.0, 0.05)))
    assert tester.ok, tester.why


# --- the room rule, by hand -----------------------------------------------------------------------------

def test_room_covers_leaving_the_circle_on_the_tangent():
    body = Body()                                           # half width 0.135, front reach 0.445
    # Radius 1.0 and 1.5 m to stop: the front outer corner ends at (1.135, 1.945) from the centre.
    assert circle_room_needed(1.0, 1.5, body, 0.25) == pytest.approx(math.hypot(1.135, 1.945) + 0.25)


def test_a_slicker_floor_never_shrinks_the_stopping_distance_assumed():
    plan = LimitPlan()
    values = [assumed_decel(plan, a) for a in np.arange(0.0, 8.0, 0.1)]
    assert values[0] == 1.5 and max(values) == 3.0 and np.all(np.diff(values) >= 0.0)


def test_the_room_asked_for_up_front_is_enough_for_the_climb_it_describes():
    # On a floor of exactly expected_grip, in exactly the room asked for, the climb finishes.
    plan = LimitPlan(tests=('steer', 'left'), expected_grip=4.0)
    side = 2.0 * (ladder_room(plan, LIMITS, Body()) + plan.drift_room) + 0.05
    tester, log = drive(FakeCar(left=4.0, room=(max(side, 7.2), side)), plan=plan)
    assert tester.ok, tester.why
    assert log[:, 4].min() > 0.15


def test_clear_radius_takes_three_returns_for_a_wall_and_one_for_a_stray():
    ring = np.column_stack((4.0 * np.cos(np.arange(0, 6.2, 0.1)), 4.0 * np.sin(np.arange(0, 6.2, 0.1))))
    assert clear_radius(ring, (0.0, 0.0)) == pytest.approx(4.0)
    assert clear_radius(np.vstack((ring, [[1.0, 0.0]])), (0.0, 0.0)) == pytest.approx(4.0)
    wall = [[1.0, 0.0], [1.0, 0.02], [1.0, 0.04]]
    assert clear_radius(np.vstack((ring, wall)), (0.0, 0.0)) == pytest.approx(1.0, abs=0.01)


@pytest.mark.parametrize('kw', [dict(start_speed=1.5), dict(speed_step=0.3), dict(ladder_margin=0.1), dict(tests=()),
                                dict(tests=('left', 'left')), dict(tests=('fast',)), dict(circle_radius=0.5),
                                dict(assumed_decel=4.0), dict(stop_speeds=(4.0,)), dict(gain_floor=math.nan)])
def test_a_plan_outside_its_limits_is_refused(kw):
    with pytest.raises(ConfigError):
        LimitPlan(**kw)


def test_it_waits_for_the_operator_between_tests_and_gives_up_on_room_after_three_moves():
    car = FakeCar(room=(8.0, 5.5))
    tester, log = drive(car)
    asks = [e for e in tester.events if e.get('event') == 'need_room']
    assert len(asks) == LimitPlan().room_tries and all('release LB' in e['ask'] for e in asks)
    waiting = [k for k, e in enumerate(tester.events) if e.get('event') == 'need_room']
    assert waiting and BRAKE != WAIT and np.all(log[-20:, 1] == 0.0)
