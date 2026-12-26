"""A saved racing line and the floor it was planned for (race_line.line_problem). No ROS.

A line carries its speeds. One planned on a grippy floor must not be raced on a slippery one, and without any venue
settings every line must race exactly as it always has.
"""
import json

import pytest

from pure_pursuit.race_line import line_problem, load_params, planned_limits
from racerbot_car import venue
from racerbot_car.layers import effective_config

CAR = 'rb2'
PLAN = 'auto_map_race_node'
OWN = effective_config('auto_map_race.yaml', PLAN, CAR)['profile_max_lateral_accel']     # the car's calibration file


@pytest.fixture
def floor(tmp_path, monkeypatch):
    """floor(2.4) approves a venue file with that planned cornering; floor(None) goes back to the car's own."""
    monkeypatch.setattr(venue, 'DATA_ROOT', tmp_path / 'data')
    monkeypatch.setenv('RACERBOT_CAR', CAR)

    def approve(lateral, **more):
        if lateral is None:
            venue.off(CAR)
            return
        values = {'profile_max_lateral_accel': lateral, 'profile_max_lateral_accel_right': lateral, **more}
        rows = [(PLAN, key, value, 'measured') for key, value in values.items()]
        venue.approve(venue.write_draft(CAR, 'atrium', rows, {}), CAR, 'Sam Lee')
    return approve


@pytest.fixture
def run(tmp_path):
    path = tmp_path / 'run'
    path.mkdir()
    return path


def build(run):
    """What race_line's command writes beside the speeds, with the settings in force now."""
    (run / 'race_line.json').write_text(json.dumps({'choice': 'min_time', 'limits': planned_limits(load_params(CAR), CAR)}))


def test_without_venue_settings_any_line_races_even_one_that_says_nothing(floor, run):
    assert line_problem(run, CAR) == ''
    (run / 'race_line.json').write_text('{"choice": "min_time"}')
    assert line_problem(run, CAR) == ''
    build(run)
    assert line_problem(run, CAR) == ''


def test_a_line_from_a_grippier_day_is_refused_and_a_rebuilt_one_races(floor, run):
    floor(3.8)
    build(run)
    assert line_problem(run, CAR) == ''
    floor(2.4)
    problem = line_problem(run, CAR)
    assert 'profile_max_lateral_accel 3.8 against 2.4' in problem
    assert f'race_line --run-dir {run}' in problem
    build(run)
    assert line_problem(run, CAR) == ''


def test_a_line_from_a_slicker_day_is_slower_than_it_could_be_but_races(floor, run):
    floor(2.4)
    build(run)
    floor(3.8)
    assert line_problem(run, CAR) == ''


def test_going_back_to_the_cars_own_settings_catches_a_faster_line(floor, run):
    floor(3.8)
    build(run)
    floor(None)
    assert OWN < 3.8, 'precondition: the measured floor was the grippier one'
    assert f'3.8 against {OWN}' in line_problem(run, CAR)


def test_a_line_that_does_not_say_is_refused_once_the_floor_is_measured(floor, run):
    floor(2.4)
    for text in (None, '{}', 'not json', '[]'):
        if text is not None:
            (run / 'race_line.json').write_text(text)
        assert 'does not say which grip' in line_problem(run, CAR), text


@pytest.mark.parametrize('later, refused', [(0.40, True), (0.22, False)])
def test_a_line_that_brakes_too_late_for_today_is_refused(floor, run, later, refused):
    floor(3.0)
    build(run)                                            # planned with car 2's own 0.22 s
    floor(3.0, profile_speed_delay=later)
    assert ('profile_speed_delay' in line_problem(run, CAR)) is refused


def test_simulators_can_leave_the_venue_out(floor):
    floor(2.4)
    assert load_params(CAR)['profile_max_lateral_accel'] == 2.4
    assert load_params(CAR, venue=False)['profile_max_lateral_accel'] == OWN != 2.4
