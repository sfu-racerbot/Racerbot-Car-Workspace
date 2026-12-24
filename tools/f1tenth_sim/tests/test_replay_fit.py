"""Car 2's December 2026 replay fit: what it set, what it left alone, and that the tool still gives it."""

from dataclasses import fields, replace
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_gap  # noqa: E402
import fit_replay  # noqa: E402
from sim_fidelity import calibration as c  # noqa: E402
from sim_fidelity.calibration import FLOORS, calibration_for_car, with_floor  # noqa: E402

REPORT = json.loads((Path(__file__).resolve().parents[1] / 'replay_fit_2026_12.json').read_text())
FITTED = tuple(c.RB2_REPLAY)


@pytest.mark.parametrize('model, floor', [('clamp', None), ('sliding', 'sliding_2026_12_rb2')])
def test_the_calibration_is_what_the_report_judged(model, floor):
    # oracle: the frozen values in the report, through the tool that judged them.
    judged = fit_replay.build(model, REPORT[model]['values'])
    used = with_floor(floor, calibration_for_car('rb2'))
    for name in FITTED:
        if model == 'sliding' and name == 'longitudinal_grip_coupling':
            continue                     # only the friction clamp reads it, and a TyreModel turns the clamp off
        a, b = getattr(judged, name), getattr(used, name)
        if name == 'steering_linkage':
            assert [v for row in a for v in row] == pytest.approx([v for row in b for v in row], abs=1e-5), name
        else:
            assert a == pytest.approx(b, rel=1e-5), name
    if model == 'sliding':
        assert [getattr(judged.tyre_model, f.name) for f in fields(judged.tyre_model)] == pytest.approx(
            [getattr(used.tyre_model, f.name) for f in fields(used.tyre_model)], rel=1e-5)
    assert REPORT[model]['accepted'] is True


def test_fit_and_judge_runs_never_overlap():
    judged = [run for runs in fit_replay.JUDGE.values() for run in runs]
    assert len(judged) == len(set(judged)) == 43
    assert not set(judged) & set(fit_replay.FIT)


@pytest.mark.parametrize('name', sorted(c._FLOORS_ON_THE_OLD_PLANT))
def test_floors_measured_earlier_keep_the_plant_they_were_scored_on(name):
    # oracle: the defaults those profiles were fitted and tested with, written out (main at 70ba550).
    old = dict(steering_delay_ticks=3, steering_servo_gain=15.0, steering_rate_max=3.2, steering_linkage=None,
               yaw_inertia=0.04712 * 3.956 / 3.74, surface_friction=0.55, cornering_stiffness_front=4.718,
               cornering_stiffness_rear=5.4562, longitudinal_grip_coupling=1.0)
    cal = with_floor(name, calibration_for_car('rb2'))
    for field, value in old.items():
        want = FLOORS[name].overrides.get(field, value)
        assert getattr(cal, field) == (want if field == 'steering_linkage' else pytest.approx(want)), field


def test_a_value_the_caller_chose_survives_an_old_floor():
    base = replace(calibration_for_car('rb2'), yaw_inertia=0.08)
    assert with_floor('sfu_course_2026_10_30', base).yaw_inertia == 0.08


def test_car_1_is_untouched_by_car_2s_fit():
    # car 2's values made car 1's replays worse (report, car_1), so car 1 keeps the shared steering and floor.
    cal = calibration_for_car('rb1')
    assert (cal.steering_delay_ticks, cal.steering_servo_gain, cal.steering_linkage, cal.surface_friction) == (3, 15.0, None, .55)
    assert with_floor('sfu_course_2026_11_06', cal).yaw_inertia == cal.yaw_inertia


def test_the_default_sits_inside_the_plausible_ranges():
    cal, car, floor = calibration_for_car('rb2'), c.PLAUSIBLE_CAR['rb2'], c.PLAUSIBLE_FLOOR['rb2']
    values = dict(steering_delay_ticks=cal.steering_delay_ticks, steering_servo_gain=cal.steering_servo_gain,
                  steering_rate_max=cal.steering_rate_max, yaw_inertia=cal.yaw_inertia,
                  steering_trim=sum(a for _c, a in cal.steering_linkage[1:3]) / 2, surface_friction=cal.surface_friction,
                  front_tyre_slope=cal.surface_friction * cal.cornering_stiffness_front,
                  rear_tyre_slope=cal.surface_friction * cal.cornering_stiffness_rear,
                  longitudinal_grip_coupling=cal.longitudinal_grip_coupling)
    assert set(values) == set(car) | set(floor)
    for name, (low, high) in {**car, **floor}.items():
        assert low <= values[name] <= high, name


def test_acceptance_needs_every_metric_at_both_horizons():
    row = dict(yaw=(.3, .3), slip=(.1, .1), position=(1., 1.), speed=(.3, .3))
    better = dict(yaw=(.2, .3), slip=(.09, .1), position=(.9, .9), speed=(.31, .31))
    before = {2.: row, 4.: row}
    assert fit_replay.failures(before, {2.: better, 4.: better}) == []
    assert fit_replay.failures(before, {2.: better, 4.: dict(better, slip=(.09, .11))}) == ['4 s slip median']
    assert fit_replay.failures(before, {2.: dict(better, yaw=(.3, .3)), 4.: better}) == ['2 s yaw mean']
    assert fit_replay.failures(before, {2.: dict(better, speed=(.33, .3)), 4.: better}) == ['2 s speed']


def test_a_slicker_floor_lets_sliding_tyres_go_sooner():
    # hold full stick at 3.5 m/s; what the tyres deliver must fall with the floor's grip, and come back with it.
    def delivered(scale):
        plant = eval_gap.make_plant('car2_course_2026_11_11', 12345, car_id='rb2',
                                    calibration=with_floor('sliding_2026_12_rb2', calibration_for_car('rb2')))
        try:
            plant.reset([[0., 0., 0.]], speeds=[3.5])
            plant.set_grip_scale(scale)
            rates = []
            for _ in range(24):
                plant.step([(.4, 3.5)])
                rates.append(abs(plant.truth(0)[5]) * plant.truth(0)[3])
            return max(rates[12:])
        finally:
            plant.close()
    full = delivered(1.0)
    assert delivered(0.7) < 0.85 * full
    assert full < 1.15 * .906 * 9.81        # never more than the stronger axle's peak, with the entry transient
