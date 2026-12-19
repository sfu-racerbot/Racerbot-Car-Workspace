"""The autotester's decisions (car_explorer/autotest.py), no ROS.

The refusals are the half that matters (TEST_QUALITY_STANDARDS A8): no speed
without LB, a brake on stale inputs, on something in the path and on a spin,
no manoeuvre without room, nothing over the caps, and stage 0 never on the floor.
Run: python3 -m pytest src/car_explorer/test/ -q
"""

import math

import numpy as np
import pytest

from car_explorer.autotest import (
    BRAKE, DONE, RUN, SPEED_CAP_MAX, WAIT, Autotester, Body, ConfigError, Inputs, Limits, Manoeuvre, Scan,
    StagePlan, build_plan, check_drive_topic, check_room, check_status_topic_name, free_space_summary,
    guard_clear)

TICK = 0.025
ANGLE_MIN, INC, BEAMS = -math.radians(135.0), math.radians(0.25), 1081
BODY = Body()


def room_scan(x0, x1, y0, y1, boxes=(), body=BODY, nan_sector=None):
    """A LiDAR scan from the car (rear axle at the origin, facing +x) inside the
    rectangle [x0, x1] x [y0, y1] (car frame, m), with box obstacles
    ((bx0, bx1, by0, by1), ...). ``nan_sector`` (deg lo, deg hi) reads NaN."""
    a = ANGLE_MIN + np.arange(BEAMS) * INC
    dx, dy = np.cos(a), np.sin(a)
    ox = body.lidar_x
    best = np.full(BEAMS, np.inf)
    for bx0, bx1, by0, by1, inside in [(x0, x1, y0, y1, True)] + [(*b, False) for b in boxes]:
        with np.errstate(divide='ignore', invalid='ignore'):
            tx = np.where(dx != 0, (np.array([bx0, bx1])[:, None] - ox) / dx, np.inf)
            ty = np.where(dy != 0, (np.array([by0, by1])[:, None] - 0.0) / dy, np.inf)
        for t in np.vstack((tx, ty)):
            px, py = ox + t * dx, t * dy
            hit = (t > 0) & (px >= bx0 - 1e-9) & (px <= bx1 + 1e-9) & (py >= by0 - 1e-9) & (py <= by1 + 1e-9)
            best = np.where(hit & (t < best), t, best)
    if nan_sector:
        lo, hi = np.radians(nan_sector)
        best[(a >= lo) & (a <= hi)] = np.nan
    return Scan.of(best, ANGLE_MIN, INC)


OPEN = room_scan(-8, 12, -8, 8)


def run(tester, scan=OPEN, seconds=1.0, t0=0.0, speed=0.0, lb=True, yaw=None, scan_age=0.0, **kw):
    out, t = [], t0
    for _ in range(int(round(seconds / TICK))):
        out.append(tester.update(Inputs(now=t, lb_held=lb, scan=scan, scan_age=scan_age, speed=speed,
                                        speed_age=0.0, yaw_rate=yaw, **kw)))
        t += TICK
    return out, t


def straight_only(**kw):
    return Autotester(plan=StagePlan(stages=(1,), straight_speeds=(1.0,)), wait_for_room=False, **kw)


# --- caps and configuration ---------------------------------------------------------------

def test_speed_cap_cannot_exceed_gap_follows_own_maximum():
    with pytest.raises(ConfigError):
        Limits(speed_cap=SPEED_CAP_MAX + 0.1)


def test_no_planned_command_exceeds_the_cap_or_the_steering_limits():
    limits = Limits(speed_cap=2.0)
    for m in build_plan(StagePlan(), limits, BODY):
        assert m.top_speed <= 2.0
        for t in np.arange(0, m.seconds, 0.05):
            steer, speed = m.command(t, limits.accel_cmd)
            assert speed <= 2.0 + 1e-9
            assert limits.steer_right - 1e-9 <= steer <= limits.steer_left + 1e-9


def test_circles_go_gentlest_first_and_never_past_the_lateral_cap():
    plan = StagePlan(stages=(2,), lateral_cap=4.0)
    asks = [m.ask_lateral for m in build_plan(plan, Limits(), BODY)]
    assert asks == sorted(asks) and max(asks) <= 4.0 and asks


def test_both_directions_are_planned_for_every_circle():
    names = [m.name for m in build_plan(StagePlan(stages=(2,)), Limits(), BODY)]
    lefts = {n.replace('left', '') for n in names if '_left_' in n}
    rights = {n.replace('right', '') for n in names if '_right_' in n}
    assert lefts == rights


def test_stage_0_needs_wheels_off_and_runs_alone():
    with pytest.raises(ConfigError):
        Autotester(plan=StagePlan(stages=(0,)))
    with pytest.raises(ConfigError):
        StagePlan(stages=(0, 1))
    with pytest.raises(ConfigError):
        Autotester(plan=StagePlan(stages=(1,)), wheels_off=True)


@pytest.mark.parametrize('topic', ['/teleop', '/ackermann_cmd', '/commands/motor/speed', 'drive',
                                   '/car_explorer/drive', '/test_only/'])
def test_only_drive_or_a_test_topic_may_be_driven(topic):
    with pytest.raises(ConfigError):
        check_drive_topic(topic)


def test_drive_and_test_topics_pass():
    check_drive_topic('/drive')
    check_drive_topic('/test_only/drive')


@pytest.mark.parametrize('topic', ['/drive', '/x/teleop', '/ackermann_cmd', '/commands/servo/position', ''])
def test_status_topic_is_never_drive_like(topic):
    with pytest.raises(ConfigError):
        check_status_topic_name(topic)


# --- the room check -------------------------------------------------------------------------

def straight(length_s=2.0, v=1.0):
    return Manoeuvre(1, 'straight', ((length_s, 0.0, v, 'hold'),))


def test_an_open_floor_is_a_go():
    v = check_room(straight(), OPEN, Limits(), BODY)
    assert v.go, v.reason


def test_a_wall_on_the_path_is_a_no_go():
    v = check_room(straight(3.0), room_scan(-8, 2.5, -8, 8), Limits(), BODY)
    assert not v.go and v.blocked_at_m is not None and 'along the path' in v.reason


def test_a_box_in_the_lane_is_a_no_go_and_one_beside_it_is_not():
    in_lane = room_scan(-8, 12, -8, 8, boxes=[(2.0, 2.3, -0.1, 0.1)])
    beside = room_scan(-8, 12, -8, 8, boxes=[(2.0, 2.3, 0.8, 1.0)])
    assert not check_room(straight(), in_lane, Limits(), BODY).go
    assert check_room(straight(), beside, Limits(), BODY).go


def test_floor_the_scanner_cannot_see_close_ahead_is_a_no_go():
    blind = room_scan(-8, 12, -8, 8, nan_sector=(-20, 20))
    v = check_room(straight(), blind, Limits(), BODY)
    assert not v.go and 'cannot see' in v.reason


def test_the_map_may_vouch_for_floor_the_scan_cannot_see():
    blind = room_scan(-8, 12, -8, 8, nan_sector=(-20, 20))
    v = check_room(straight(), blind, Limits(), BODY, map_free=lambda pts: np.ones(len(pts), bool))
    assert v.go, v.reason


def test_a_circle_bigger_than_the_room_is_a_no_go_and_a_small_one_goes():
    room = room_scan(-3, 3, -3, 4)
    limits = Limits()
    small = Manoeuvre(2, 'c', ((6.0, 0.43, 1.0, 'hold'),))     # radius 0.78 m
    big = Manoeuvre(2, 'c', ((10.0, 0.12, 1.0, 'hold'),))     # radius 3 m
    assert check_room(small, room, limits, BODY).go
    assert not check_room(big, room, limits, BODY).go


def test_the_understeer_allowance_is_checked_too():
    # Fits at the commanded radius, not 60% wider.
    room = room_scan(-2.5, 2.5, -1.2, 3.0)
    m = Manoeuvre(2, 'c', ((8.0, 0.43, 1.0, 'hold'),))
    assert check_room(m, room, Limits(understeer_allowance=0.0), BODY).go
    assert not check_room(m, room, Limits(), BODY).go


def test_the_cars_own_body_in_the_scan_is_ignored():
    scan = room_scan(-8, 12, -8, 8)
    ranges = scan.ranges.copy()
    # Car 2 sees its own right side at -135 to -130 degrees: beams end on the body's edge.
    a = ANGLE_MIN + np.arange(20) * INC
    ranges[:20] = BODY.half_width / np.abs(np.sin(a))
    assert check_room(straight(), Scan.of(ranges, ANGLE_MIN, INC), Limits(), BODY).go


def test_free_space_summary_reports_room_ahead_and_circles():
    out = free_space_summary(room_scan(-3, 4.0, -3, 3), Limits(), BODY)
    assert 2.0 <= out['straight_m'] <= 4.0
    assert 0 < out['circle_left_m'] <= 3.0 and 0 < out['circle_right_m'] <= 3.0


# --- the session --------------------------------------------------------------------------

def test_nothing_moves_without_lb():
    tester = straight_only()
    out, _ = run(tester, seconds=3.0, lb=False)
    assert all(c.speed == 0.0 for c in out)
    assert tester.state != RUN


def test_a_manoeuvre_starts_only_after_the_car_has_been_still():
    tester = straight_only()
    out, t = run(tester, seconds=0.4)
    assert all(c.speed == 0.0 for c in out)
    out, _ = run(tester, seconds=0.5, t0=t)
    assert tester.state == RUN and max(c.speed for c in out) > 0


def test_letting_go_of_lb_mid_manoeuvre_brakes_and_retries_it_once_from_a_standstill():
    tester = straight_only()
    _, t = run(tester, seconds=1.0)
    assert tester.state == RUN
    out, t = run(tester, seconds=0.1, t0=t, lb=False, speed=1.0)
    assert all(c.speed == 0.0 for c in out) and tester.state == BRAKE
    assert tester.results[-1]['outcome'] == 'interrupted'
    # Still moving: no restart while rolling, even with LB held again.
    out, t = run(tester, seconds=1.0, t0=t, speed=0.5)
    assert all(c.speed == 0.0 for c in out)
    _, t = run(tester, seconds=1.0, t0=t)
    assert tester.state == RUN and tester._current.name == 'straight_1'


def test_stale_scan_brakes():
    tester = straight_only()
    _, t = run(tester, seconds=1.0)
    out, _ = run(tester, seconds=0.1, t0=t, speed=1.0, scan_age=0.5)
    assert all(c.speed == 0.0 for c in out)
    assert tester.results[-1]['reason'] == 'stale scan or speed'


def test_the_guard_brakes_when_something_appears_on_the_path():
    tester = straight_only()
    _, t = run(tester, seconds=1.0)
    assert tester.state == RUN
    out, _ = run(tester, room_scan(-8, 12, -8, 8, boxes=[(0.9, 1.1, -0.3, 0.3)]), seconds=0.05, t0=t, speed=1.0)
    assert out[0].speed == 0.0
    assert tester.results[-1]['outcome'] == 'abandoned'


def test_guard_sees_the_full_stopping_distance():
    limits = Limits()
    box = room_scan(-8, 12, -8, 8, boxes=[(2.2, 2.4, -0.2, 0.2)])
    assert guard_clear(box, 1.0, 0.0, limits, BODY)[0]          # stops well short
    assert not guard_clear(box, 3.0, 0.0, limits, BODY)[0]      # 3 m/s needs ~2.4 m


def test_a_spin_brakes():
    tester = Autotester(plan=StagePlan(stages=(2,), circle_speeds=(1.0,), circle_steer_fractions=(0.5,)),
                        wait_for_room=False)
    _, t = run(tester, seconds=1.0)
    assert tester.state == RUN
    asked = 1.5 * math.tan(0.215) / BODY.wheelbase
    out, _ = run(tester, seconds=0.5, t0=t, speed=1.5, yaw=3.0 * asked)
    assert out[-1].speed == 0.0 and tester.results[-1]['reason'] == 'spin'


def test_no_room_skips_without_an_operator():
    tester = straight_only()
    run(tester, room_scan(-8, 1.2, -8, 8), seconds=1.0)
    assert tester.results[0]['outcome'] == 'skipped'


def test_no_room_waits_for_the_operator_then_checks_again():
    tester = Autotester(plan=StagePlan(stages=(1,), straight_speeds=(1.0,)))
    tight = room_scan(-8, 1.2, -8, 8)
    out, t = run(tester, tight, seconds=1.0)
    assert tester.state == WAIT and all(c.speed == 0 for c in out)
    # Held, nothing changes; released and held again in the open, it goes.
    _, t = run(tester, tight, seconds=1.0, t0=t)
    assert tester.state == WAIT
    _, t = run(tester, seconds=0.2, t0=t, lb=False)
    _, t = run(tester, seconds=1.0, t0=t)
    assert tester.state == RUN


def test_a_session_ends_on_a_low_battery():
    tester = straight_only()
    out, _ = run(tester, seconds=1.0, voltage=10.0)
    assert tester.state == DONE and all(c.speed == 0 for c in out)


def test_the_plan_completes_on_an_open_floor_and_reports_each_manoeuvre():
    tester = straight_only()
    t, speed = 0.0, 0.0
    for _ in range(int(20 / TICK)):
        out = tester.update(Inputs(now=t, lb_held=True, scan=OPEN, scan_age=0.0, speed=speed, speed_age=0.0))
        speed = out.speed  # an ideal car
        t += TICK
        if tester.done:
            break
    assert tester.done and tester.report()['counts'] == {'completed': 1}


def test_wheels_off_ends_the_session_if_the_scan_moves():
    tester = Autotester(plan=StagePlan(stages=(0,)), wheels_off=True)
    _, t = run(tester, seconds=0.7)
    assert tester.state == RUN
    moved = room_scan(-8.3, 11.7, -8, 8)   # 0.3 m forward: only the walls ahead and behind change
    out, _ = run(tester, moved, seconds=0.1, t0=t, speed=0.6)
    assert tester.state == DONE and out[-1].speed == 0.0
    assert 'not on a stand' in tester.report()['end_reason']


def test_wheels_off_passes_on_a_stand():
    tester = Autotester(plan=StagePlan(stages=(0,)), wheels_off=True)
    t, speed = 0.0, 0.0
    rng = np.random.default_rng(3)
    for _ in range(int(15 / TICK)):
        # A still car still sees range noise: 1 cm + 1.5 mm per metre, as car 2's LiDAR.
        noisy = Scan.of(OPEN.ranges + rng.normal(0, 1, BEAMS) * (0.01 + 0.0015 * OPEN.ranges), ANGLE_MIN, INC)
        out = tester.update(Inputs(now=t, lb_held=True, scan=noisy, scan_age=0.0, speed=speed, speed_age=0.0))
        speed = out.speed
        t += TICK
        if tester.done:
            break
    assert tester.report()['counts'] == {'completed': 3}
