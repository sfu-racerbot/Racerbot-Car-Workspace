"""Who gets the stopped-car hold: a car that drove here and stopped, not a wall or a post the tracker briefly took
for one (opponent_follow_hold_min_travel, docs/gap-follow.md#a-stopped-car-or-a-wall).

Pure, no rclpy. Oracles: closed-form geometry (a target with a known world path seen from a LiDAR on a known ego path)
and two recorded windows whose objects were labelled by hand from the run's own scans.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from gap_follow.opponent_tracking import OpponentAwareness, OpponentParams, Track
from test_static_confirmation import DT, LX, arc, run
from test_static_gate_replay import FIXTURE, REAL, STATIC, _Lidar

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / 'tools' / 'f1tenth_sim'))
import gap_mirror  # noqa: E402

LIMIT = OpponentParams().follow_hold_min_travel


BESIDE = 0.7      # m, off this car's own path (0.45 m to each side) and still in the 1.0 m band that is followed


def held(travel, params=None, static=True, y=BESIDE, x=1.5):
    """An object 1.5 m ahead whose moving flag dropped 0.1 s ago, beside the path or on it (y), wheels straight."""
    aw = OpponentAwareness(params or OpponentParams(), wheelbase=0.36, laser_x=LX, laser_y=0.0, car_length=0.58)
    t = Track(x, y, confirmed_car=True, stopped_sec=0.1, near_dx=-0.1, track_id=5, streak=20, hits=20, near_range=1.2)
    t.add_travel(travel)
    t.samples = [(5.0 - 0.025 * i, 0.0 if static else 2.0, 0.0) for i in range(8)]
    aw.tracker.tracks.append(t)
    aw.tracker.clock = 5.0
    aw.tracker._confirm_static(t)
    assert t.static_confirmed is static
    return aw


# --- the travel is the object's own metres along the line of sight ------------------------------------

@pytest.mark.parametrize('speed', [0.7, 2.0])
def test_a_leader_at_the_same_speed_adds_up_its_own_metres(speed):
    def ego(t):
        return speed * t, 0.0, 0.0, speed, 0.0
    ticks = 41
    _, tr = run(ego, lambda t: (2.0 + speed * t, 0.0), ticks)
    assert tr.travel == pytest.approx(speed * (ticks - 1) * DT, abs=1e-6)          # the range never changes; the car drove this far


def test_an_oncoming_car_counts_too():
    _, tr = run(lambda t: (0.0, 0.0, 0.0, 0.0, 0.0), lambda t: (5.0 - 2.0 * t, 0.0), 21)
    assert tr.travel == pytest.approx(1.0, abs=1e-6)


def test_a_post_passed_in_a_bend_stays_near_zero():
    _, tr = run(arc, lambda t: (1.6, 1.8), 30)
    assert tr.travel < 0.03                                                         # closed form 0, plus the 25 ms step


def test_a_post_stays_under_the_limit_with_the_wheel_speed_eight_percent_wrong():
    # 8 % of the 2 m/s this car drives, for the 1 s a post is in view, is 0.16 m
    _, tr = run(arc, lambda t: (1.6, 1.8), 40, radial_scale=1.08)
    assert 0.05 < tr.travel < 0.25 * LIMIT


def test_range_noise_cancels_instead_of_adding_up():
    # A post whose range reads 1 cm long and 1 cm short in turn for 2 s: 80 steps of 2 cm, and a net of one step
    def jitter(t):
        return 3.0 + (0.01 if round(t / DT) % 2 else -0.01), 0.0
    _, tr = run(lambda t: (0.0, 0.0, 0.0, 0.0, 0.0), jitter, 81)
    assert tr.travel == pytest.approx(0.02, abs=1e-6)


def test_a_missed_scan_adds_nothing():
    tracker, tr = run(lambda t: (0.0, 0.0, 0.0, 0.0, 0.0), lambda t: (3.0, 0.0), 10)
    before = tr.travel
    tracker.update([], DT, radial=(0.0, 0.0, LX))
    tracker.update([(3.4, 0.0, 0.0, 3.4 - LX, 0.0)], DT, radial=(0.0, 0.0, LX))      # seen again 0.4 m away: a jump, not a drive
    assert tr.travel == before


# --- who is held --------------------------------------------------------------------------------------

def test_beside_the_path_a_car_that_drove_here_is_held_after_it_stops_and_a_wall_is_not():
    for x in (1.5, 0.45):                                                            # ahead of the bumper, and alongside it
        assert math.isfinite(held(LIMIT + 0.01, x=x).follow_cap(passing=False))
        assert held(LIMIT - 0.01, x=x).follow_cap(passing=False) == math.inf


def test_exactly_the_limit_is_held():
    assert math.isfinite(held(LIMIT).follow_cap(passing=False))


@pytest.mark.parametrize('y', [0.0, 0.44, -0.44])
def test_on_the_path_everything_is_held_as_before(y):
    # What the car is driving at is slowed for whatever it is: exactly the ceiling of the rule switched off.
    off = held(0.0, OpponentParams(follow_hold_min_travel=0.0), y=y).follow_cap(passing=False)
    assert math.isfinite(off) and held(0.0, y=y).follow_cap(passing=False) == off


def test_the_path_is_the_arc_the_wheels_are_on():
    # Wheels turned 0.3 rad left: the arc has a radius of 1.16 m, so a point 1.1 m ahead and 0.75 m left is on it.
    for steer, on in ((0.0, False), (0.3, True)):
        aw = held(0.0, y=0.75, x=1.2)
        aw.steer.angle = steer
        assert math.isfinite(aw.follow_cap(passing=False)) is on


def test_an_object_not_confirmed_static_is_held_whatever_it_travelled():
    # The rule only takes the hold from what the range rate already calls static.
    assert math.isfinite(held(0.0, static=False).follow_cap(passing=False))


def test_zero_holds_every_one_as_before():
    assert math.isfinite(held(0.0, OpponentParams(follow_hold_min_travel=0.0)).follow_cap(passing=False))


def test_the_released_object_is_still_reported_as_a_body():
    # Only the follow cap lets go of it.
    assert len(held(0.0).followed_body()) == 1


@pytest.mark.parametrize('value', [-0.1, 3.01, math.nan, math.inf])
def test_unusable_values_are_refused_by_name(value):
    with pytest.raises(ValueError, match='opponent_follow_hold_min_travel'):
        OpponentParams(follow_hold_min_travel=value).validate()


def test_a_config_from_before_the_rule_replays_without_it():
    assert gap_mirror.LEGACY_VALUES['opponent_follow_hold_min_travel'] == 0.0


# --- recorded windows ---------------------------------------------------------------------------------

def _replay(fixture, travel, steering=None, **more):
    data = np.load(fixture)
    params = json.loads(str(data['params_json']))
    params.update(more, opponent_follow_hold_min_travel=travel)
    ctrl = gap_mirror.GapController(params, _Lidar(data))
    rows = []
    for n, scan in enumerate(data['ranges'].astype(np.float64)):
        if steering is not None:
            ctrl.steering_basis = float(data[steering][n])
        yaw = float(data['yaw_rates'][n]) if 'yaw_rates' in data else math.nan
        _, speed = ctrl.command(scan, float(data['odom_speeds'][n]), n, yaw_rate=None if math.isnan(yaw) else yaw)
        rows.append(dict(speed=speed, cap=ctrl.telemetry.get('follow_cap', math.inf),
                         binding=ctrl.binding_cap, source=ctrl.opponents.follow_cap_track))
    return rows


POST = HERE / 'data' / 'post_rb2_20261111-142254.npz'


def test_car_2_no_longer_crawls_past_the_post_in_its_u_turn():
    """Run 20261111-142254, one of its ten laps, 2.7 s round the post in the middle of the U-turn. No other car was on
    the track. The post is seen as a mover for a moment and was then held as a stopped car at the 0.5 m/s floor."""
    before = _replay(POST, 0.0, 'drive_steering')
    after = _replay(POST, LIMIT, 'drive_steering')
    crawl = [n for n, r in enumerate(before) if r['binding'] == 'follow' and r['speed'] < 0.6]
    assert len(crawl) >= 20                                                          # the window shows the fault: 0.5 s or more
    assert all(after[n]['binding'] != 'follow' for n in crawl)
    assert min(after[n]['speed'] for n in crawl) > 1.0


def test_beside_a_real_car_only_the_wall_loses_its_hold():
    """Run 20261111-155542 with a real car in front (REAL) and a piece of wall (STATIC)."""
    gate = dict(opponent_follow_static_radial_speed=0.35, opponent_follow_static_tangential_speed=1.5)
    before, after = _replay(FIXTURE, 0.0, **gate), _replay(FIXTURE, LIMIT, **gate)
    real = [n for n, r in enumerate(before) if r['source'] == REAL]
    # The real car is the one followed on the very same scans, and with the wall out of the way the ceiling is its own
    # follow law (1.6-1.9 m/s here) in place of the wall's 0.5 m/s floor.
    assert len(real) >= 10 and all(after[n]['source'] == REAL and math.isfinite(after[n]['cap']) for n in real)
    assert np.median([after[n]['cap'] for n in real]) == pytest.approx(1.75, abs=0.15)
    assert any(r['source'] == STATIC for r in before)
    # Slow time: from the first scan the wall is held to the end of the window, 38 scans
    slow = [sum(r['binding'] == 'follow' and r['speed'] < 0.7 for r in rows[97:]) for rows in (before, after)]
    assert slow[0] >= 35 and slow[1] <= 3
