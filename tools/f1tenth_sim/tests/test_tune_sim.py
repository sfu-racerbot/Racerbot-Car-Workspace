"""The venue tuner, closed loop in the simulator on floors it is not told about (tools/f1tenth_sim/tune_sim.py).

Runs for each car. Truth is the plant's: its own steady-circle limit, chassis contact and slip angle, never the tuner's
word (TEST_QUALITY_STANDARDS A7). Run by the tool-suite command in CLAUDE.md. The wide sweep is tune_check.py.
"""
from dataclasses import replace
import math
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import tune_sim  # noqa: E402
from car_explorer import venue_fit  # noqa: E402
from car_explorer.limit_test import LimitPlan  # noqa: E402
from racerbot_car import venue  # noqa: E402

ROOM = (8.0, 7.5)


@pytest.fixture
def car(selected_test_car):
    return os.environ['RACERBOT_CAR']


def safe(info):
    assert info['contact_ticks'] == 0
    assert info['min_clearance'] > 0.1


def test_a_session_on_a_hidden_floor_ends_in_settings_below_its_true_limit(car, tmp_path, monkeypatch):
    monkeypatch.setattr(venue, 'DATA_ROOT', tmp_path)
    world = tune_sim.World(tune_sim.floor(car, 0.42), left_grip=1.0, right_grip=0.88, wheel_grip=0.36)
    tester, info = tune_sim.run(world, car, ROOM, seed=3)
    safe(info)
    assert tester.ok, tester.why
    assert info['max_slip_deg'] < 15.0
    left = tune_sim.true_limit(world.calibration, car, 1)
    right = tune_sim.true_limit(world.calibration, car, -1, grip=world.right_grip)
    assert right < 0.93 * left                                        # the floor really is uneven
    assert info['hardest_true'] > 0.92 * left                         # and it really was driven to its limit
    draft, lines = venue_fit.finish(tester, car, 'hidden')
    assert draft is not None, lines
    record, rows = venue.read(draft)
    for side, truth in (('left', left), ('right', right)):
        value, low, high = record[f'measured.cornering_{side}']
        assert value == pytest.approx(truth, rel=0.10)
        assert low <= truth
    values = {(node, key): v for node, key, v, _ in rows}
    assert 0.65 * right < values['pure_pursuit_node', 'max_lateral_accel'] < 0.88 * right
    # The wheels lock at 0.36 g here, below what the motor controller could do.
    assert tester.measurements['stop_kind'] == 'tyres'
    assert record['measured.braking'][0] == pytest.approx(0.36 * tune_sim.G, rel=0.15)


def test_a_rear_that_lets_go_first_ends_the_session_without_a_spin_or_a_result(car, tmp_path, monkeypatch):
    monkeypatch.setattr(venue, 'DATA_ROOT', tmp_path)
    calibration = tune_sim.floor(car, 0.60)
    tyres = calibration.tyre_model
    calibration = replace(calibration, tyre_model=replace(tyres, peak_rear=0.70 * tyres.peak_front, shape=1.5))
    tester, info = tune_sim.run(tune_sim.World(calibration), car, ROOM, seed=1)
    safe(info)
    assert not tester.ok and 'the rear let go' in tester.why
    assert info['max_slip_deg'] < 60.0
    draft, _ = venue_fit.finish(tester, car, 'hidden')
    assert draft is None and not list(tmp_path.rglob('*.yaml'))


def test_a_scan_that_stops_mid_climb_stops_the_car_clear_of_the_walls(car):
    world = tune_sim.World(tune_sim.floor(car, 0.45), blackout=(('scan', 22.0, 99.0),))
    tester, info = tune_sim.run(world, car, ROOM, seed=2, plan=LimitPlan(tests=('steer', 'left')), max_minutes=0.6)
    safe(info)
    assert info['top_speed'] > 1.2                                    # it was driving when the scan stopped
    assert not tester.ok and 'circle_left' not in tester.measurements


def test_someone_stepping_in_front_during_a_stop_run_is_not_reached(car):
    world = tune_sim.World(tune_sim.floor(car, 0.45), wheel_grip=0.45, intruder=((9.0, 60.0, 0.9),))
    tester, info = tune_sim.run(world, car, ROOM, seed=2, plan=LimitPlan(tests=('steer', 'stops')), max_minutes=0.5)
    safe(info)
    assert not tester.ok


def test_true_limit_agrees_with_the_friction_the_sharp_floor_was_given(car):
    # oracle: a sharp grip limit delivers a little under mu * g on a steady circle (centre of gravity, both axles).
    grip = 0.40
    limit = tune_sim.true_limit(tune_sim.floor(car, grip, sliding=False), car, 1)
    assert 0.80 * grip * tune_sim.G < limit <= 1.01 * grip * tune_sim.G
    assert math.isfinite(limit)
