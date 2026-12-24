"""The staged autotester, closed loop in the simulator (tools/f1tenth_sim/autotest_sim.py).

Contact is the plant's own chassis-against-map check, never the autotester's
(TEST_QUALITY_STANDARDS A7). Run by the tool-suite command in CLAUDE.md.
"""
import math
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import autotest_sim as at  # noqa: E402
from car_explorer.autotest import Limits, StagePlan  # noqa: E402
from sim_fidelity.calibration import calibration_for_car  # noqa: E402

CAR = 'rb2'


def session(tmp_path, width, height, stages, pillars=(), start=None, wait=True, **plan):
    track = at.room_map(tmp_path, width, height, pillars)
    start = start or (-width / 2 + 2.5, 0.0, 0.0)
    report, rec = at.run(track, calibration_for_car(CAR), CAR, start=start,
                         plan=StagePlan(stages=stages, **plan), wait_for_room=wait, max_minutes=6.0)
    return report, rec


def outcomes(report):
    return {r['manoeuvre']: r['outcome'] for r in report['results']}


def test_open_room_drives_the_straights_and_circles_without_contact(tmp_path):
    report, rec = session(tmp_path, 18, 14, (1, 2), circle_speeds=(1.0, 2.0), circle_steer_fractions=(0.8,))
    assert report['contact_steps'] == 0
    assert report['end_reason'] == 'plan complete'
    got = outcomes(report)
    assert got['straight_1'] == got['straight_1.5'] == 'completed'
    for name in ('circle_left_1_0.8', 'circle_right_1_0.8', 'circle_left_2_0.8', 'circle_right_2_0.8'):
        assert got[name] == 'completed', (name, got)
    # The circles really were driven: the car held a turn for seconds at the asked speed.
    turning = (abs(rec['yaw_rate']) > 1.0) & (rec['speed'] > 1.8)
    assert turning.sum() * at.CONTROL_DT > 3.0


def test_a_small_room_skips_what_does_not_fit_and_touches_nothing(tmp_path):
    report, _ = session(tmp_path, 4.5, 4.5, (1, 2, 3, 4), start=(-1.5, 0.0, 0.0), wait=False)
    assert report['contact_steps'] == 0
    got = outcomes(report)
    assert 'skipped' in got.values()
    assert all(got[n] == 'skipped' for n in got if n.startswith('steps_and_stop'))
    for r in report['results']:
        if r['outcome'] == 'skipped':
            assert r['reason'] and not r['room']['go']


def test_a_pillar_ahead_stops_the_straight_before_it_starts(tmp_path):
    report, rec = session(tmp_path, 18, 14, (1,), pillars=[(-4.5, 0.0, 0.6)], wait=False)
    assert report['contact_steps'] == 0
    assert outcomes(report)['straight_1.5'] == 'skipped'
    assert max(rec['speed']) < 0.05 or outcomes(report)['straight_1'] == 'completed'


def test_the_speed_cap_holds_in_closed_loop(tmp_path):
    track = at.room_map(tmp_path, 18, 14)
    report, rec = at.run(track, calibration_for_car(CAR), CAR, start=(-6.5, 0.0, 0.0),
                         limits=Limits(speed_cap=1.5), plan=StagePlan(stages=(1, 3)), max_minutes=3.0)
    assert report['contact_steps'] == 0
    assert max(rec['speed_cmd']) <= 1.5 + 1e-9
    assert not any(r['manoeuvre'].endswith(('_2.5', '_3.5')) for r in report['results'])


def test_on_the_club_course_it_skips_rather_than_touch_a_wall(tmp_path):
    from eval_gap import make_plant, track_path
    track = track_path('car2_course_2026_11_11')
    probe = make_plant(track, 1, calibration=calibration_for_car(CAR), car_id=CAR)
    line = probe.env.unwrapped.track.raceline
    start = (line.xs[0], line.ys[0], line.yaws[0])
    probe.close()
    report, _ = at.run(track, calibration_for_car(CAR), CAR, start=start, plan=StagePlan(stages=(1, 2, 3, 4)),
                       wait_for_room=False, max_minutes=6.0)
    assert report['contact_steps'] == 0
    assert report['end_reason'] == 'plan complete'
    assert math.isfinite(report['min_chassis_clearance_m']) and report['min_chassis_clearance_m'] > 0.05


def test_stage_0_on_the_floor_stops_within_a_short_roll(tmp_path):
    # The simulated car is on the floor, not a stand: the wheels-off check must end the session.
    import numpy as np
    track = at.room_map(tmp_path, 18, 14)
    report, rec = at.run(track, calibration_for_car(CAR), CAR, start=(-6.5, 0.0, 0.0),
                         plan=StagePlan(stages=(0,)), max_minutes=1.0, wheels_off=True)
    assert 'not on a stand' in report['end_reason']
    travelled = float(np.sum(rec['speed']) * at.CONTROL_DT)
    assert travelled < 0.4, travelled
    assert report['contact_steps'] == 0
