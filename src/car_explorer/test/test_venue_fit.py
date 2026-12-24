"""From measurements to driver settings (car_explorer/venue_fit.py), with the arithmetic redone by hand.

The oracle for every setting is v = sqrt(limit / curvature), the formula the drivers use: what the car then does on the
floor must stay under the measured limit whatever the odometry and steering errors are.
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from car_explorer import venue_fit
from car_explorer.limit_test import LimitPlan
from car_explorer.venue_fit import Reading
from racerbot_car import venue

CIRCLE = dict(k_ref=1.0, radius=1.0)


def readings(left=3.6, right=3.6, brake=4.0, delay=0.22, lag=0.075, command=1.0, by='tyres'):
    def r(value, spread=0.1):
        return Reading(value, value - spread, value + spread, '')
    return dict(cornering_left=r(left), cornering_right=r(right), braking=r(brake), braking_delay=r(delay, 0.02),
                steering_delay=r(lag, 0.01), ground_over_command=r(command, 0.0), braking_limited_by=by)


def today(car='rb2'):
    return {venue.CONFIG_OF[node]: values for node, values in venue.current(car).items()}


def propose(circles=None, margin=0.85, **kw):
    rows = venue_fit.settings(readings(**kw), circles or dict(left=CIRCLE, right=CIRCLE), today(), margin=margin)
    return {(r.node.split('_')[0], r.key): r.value for r in rows}


def test_the_margin_comes_off_the_low_end_of_the_weaker_side():
    got = propose(left=3.6, right=3.0)
    assert got['gap', 'max_lateral_accel'] == got['pure', 'max_lateral_accel'] == pytest.approx(0.85 * 2.9, abs=1e-3)
    assert got['auto', 'profile_max_lateral_accel'] == pytest.approx(0.85 * 3.5, abs=1e-3)
    assert got['auto', 'profile_max_lateral_accel_right'] == pytest.approx(0.85 * 2.9, abs=1e-3)


@pytest.mark.parametrize('command, extra', [(1.0, 1.0), (1.08, 1.0), (1.0, 1.1), (1.08, 1.1), (0.9, 0.9)])
def test_the_real_car_stays_inside_the_margin_when_speed_and_steering_are_off(command, extra):
    # The driver asks for v = sqrt(limit / k). The car does v x command on a curve of k x extra.
    circle = dict(k_ref=extra, radius=1.0)
    limit = propose(dict(left=circle, right=circle), command=command)['pure', 'max_lateral_accel']
    for k in (0.3, 1.0):
        real = (math.sqrt(limit / k) * command) ** 2 * k * extra
        assert real <= 0.85 * 3.5 + 1e-3


def test_no_floor_makes_a_driver_ask_for_more_than_the_bound():
    got = propose(left=7.0, right=7.0)
    assert {v for (_, k), v in got.items() if 'lateral' in k} == {4.0}
    assert got['pure', 'max_lateral_accel'] == venue.BOUNDS['pure_pursuit.yaml']['pure_pursuit_node']['max_lateral_accel'][1]


def test_good_brakes_change_nothing_and_poor_ones_lower_every_braking_promise():
    keys = {('gap', 'max_braking_decel'), ('pure', 'arc_braking_decel'), ('pure', 'following_brake'),
            ('auto', 'profile_max_brake')}
    assert not keys & set(propose(brake=9.0))
    poor = propose(brake=2.5)
    assert {poor[k] for k in keys} == {round(0.85 * 2.4, 3)}


def test_a_late_brake_raises_every_delay_and_an_early_one_changes_none():
    keys = {('gap', 'braking_latency_sec'): 0.0, ('pure', 'arc_braking_response_sec'): 0.0,
            ('pure', 'following_response_sec'): 0.20, ('auto', 'profile_speed_delay'): 0.0}
    late = propose(delay=0.40)
    assert {k: late[k] for k in keys} == {k: pytest.approx(0.40 + extra) for k, extra in keys.items()}
    assert not set(keys) & set(propose(delay=0.10))


def test_adaptive_grip_is_capped_only_when_the_floor_is_below_its_ceiling():
    assert propose(left=3.0, right=3.0)['gap', 'adaptive_grip_ceiling'] == pytest.approx(0.85 * 2.9, abs=1e-3)
    assert ('gap', 'adaptive_grip_ceiling') not in propose(left=4.5, right=4.5)


def test_the_steering_delay_changes_only_when_the_cars_own_is_outside_the_range():
    assert ('pure', 'delay_lqr.actuation_delay') not in propose(lag=0.080)
    assert propose(lag=0.050)['pure', 'delay_lqr.actuation_delay'] == 0.05


@pytest.mark.parametrize('margin', [0.96, 1.0, 0.3, float('nan')])
def test_a_margin_that_leaves_no_margin_is_refused(margin):
    with pytest.raises(ValueError, match='margin'):
        propose(margin=margin)


@pytest.mark.parametrize('car', ['rb1', 'rb2'])
def test_every_proposal_from_slick_to_grippy_passes_the_launch_checks(car, tmp_path, monkeypatch):
    monkeypatch.setattr(venue, 'DATA_ROOT', tmp_path)
    for grip in (1.6, 2.5, 3.5, 4.5, 6.0):
        for brake, delay in ((1.8, 0.5), (4.5, 0.1)):
            rows = venue_fit.settings(readings(grip, grip, brake, delay), dict(left=CIRCLE, right=CIRCLE), today(car))
            venue.write_draft(car, 'x', [(r.node, r.key, r.value, r.why) for r in rows], {})


# --- the measurements ------------------------------------------------------------------------------

def test_a_plateau_is_found_through_noise_and_not_at_its_highest_reading():
    rng = np.random.default_rng(5)
    found = []
    for _ in range(200):
        ask = np.array([2.5, 3.0, 3.5, 4.0, 4.5, 5.0])
        got = np.minimum(ask, 3.8) * (1.0 + 0.05 * rng.standard_normal(6))
        found.append(venue_fit.plateau(list(zip(ask, got, 0.03 * got))))
    level = np.array(found)
    assert np.mean(level[:, 0]) == pytest.approx(3.8, rel=0.02)
    inside = np.abs(level[:, 0] - 3.8) <= level[:, 1]
    assert inside.mean() > 0.85


def steering_log(delay, gain=15.0, rate=2.5, dt=0.025, noise=0.0):
    """What the gyro reads when wheels with this servo start ``delay`` after each command (1 ms steps, by hand)."""
    t = np.arange(0.0, 3.0, dt)
    command = np.where(t < 0.5, 0.0, np.where(((t - 0.5) // 0.35) % 2 == 0, 0.2, -0.2))
    angle, turned = 0.0, []
    for now in np.arange(0.0, 3.0, 0.001):
        then = now - delay
        target = command[int(then / dt + 1e-9)] if then >= 0.0 else 0.0
        angle += min(max(gain * (target - angle), -rate), rate) * 0.001
        turned.append(angle)
    yaw = np.array(turned)[(t / 0.001).round().astype(int)] * 1.5 / 0.36
    yaw = yaw + noise * np.random.default_rng(1).standard_normal(len(t)) + 0.01
    data = dict(t=t, steer=command, speed=np.full(len(t), 1.5), yaw_rate=yaw)
    return SimpleNamespace(t=t, array=lambda name: data[name])


@pytest.mark.parametrize('delay', [0.0, 0.04, 0.075, 0.12])
@pytest.mark.parametrize('noise', [0.0, 0.03])
def test_the_steering_delay_is_recovered(delay, noise):
    got = venue_fit.steering_delay(steering_log(delay, noise=noise), 15.0, 2.5)
    assert got.value == pytest.approx(delay, abs=0.006)
    assert got.low <= delay <= got.high


def test_understeer_is_the_extra_steering_per_cornering():
    # A car that needs 1.2 degrees more steering for every m/s^2, wheelbase 0.36, on 20 degrees of steering.
    steer, steps = math.radians(20.0), []
    k_ref = math.tan(steer) / 0.36
    for v in np.arange(0.6, 1.9, 0.1):
        a = 0.0
        for _ in range(100):
            turned = math.tan(steer - math.radians(1.2) * a) / 0.36
            a = 0.5 * a + 0.5 * v * v * turned
        steps.append((v * v * k_ref, a, v, v * turned))
    got = venue_fit.understeer(dict(steps=steps, limit=5.0, steer=steer, k_ref=k_ref))
    assert got.value == pytest.approx(1.2, abs=0.02)


def test_one_side_is_the_mean_of_both_climbs_and_covers_them():
    circle = dict(limit=3.6, repeat=3.4, steps=[(1, 1, 1, 1), (3, 3.0, 1, 1), (4, 3.6, 1, 1), (5, 3.6, 1, 1)])
    got = venue_fit.cornering(circle, used_scale=1.0, scale=1.0, scale_se=0.0)
    assert got.value == pytest.approx(3.5) and got.low < 3.4 and got.high > 3.6
    # A wheel speed that turned out 2% high means the car was 2% slower: speed enters the reading once.
    assert venue_fit.cornering(circle, 1.0, 1.02, 0.0).value == pytest.approx(3.5 / 1.02)


# --- what is written, and when --------------------------------------------------------------------------

def test_an_unfinished_or_partial_session_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(venue, 'DATA_ROOT', tmp_path)
    bad = SimpleNamespace(ok=False, why='the rear let go', measurements={}, tests=LimitPlan())
    draft, lines = venue_fit.finish(bad, 'rb2', 'atrium')
    assert draft is None and 'NO RESULT: the rear let go' in lines[0]
    part = SimpleNamespace(ok=True, why='', measurements={}, tests=LimitPlan(tests=('steer', 'left')))
    draft, lines = venue_fit.finish(part, 'rb2', 'atrium')
    assert draft is None and 'right, stops' in lines[0]
    assert list(tmp_path.rglob('*')) == []


def test_a_clean_session_writes_one_draft_and_no_driver_reads_it(tmp_path, monkeypatch):
    from fake_car import FakeCar, drive
    monkeypatch.setattr(venue, 'DATA_ROOT', tmp_path)
    tester, _ = drive(FakeCar(left=3.4, right=3.0, brakes=3.0))
    draft, lines = venue_fit.finish(tester, 'rb2', 'atrium')
    assert [p for p in tmp_path.rglob('*') if p.is_file()] == [draft]
    assert venue.overlay('gap_follow.yaml', 'rb2') == []
    _, rows = venue.read(draft)
    values = {(n, k): v for n, k, v, _ in rows}
    # 85% of a little under the 3.0 the car was given, and never above 85% of it.
    assert 0.92 * 0.85 * 3.0 < values['gap_follow_node', 'max_lateral_accel'] <= 0.85 * 3.0
    assert values['gap_follow_node', 'max_braking_decel'] <= 0.85 * 3.0
    assert any('venue approve' in line for line in lines)
