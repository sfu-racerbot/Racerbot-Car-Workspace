"""time_trial.py's launch argument and refusal text. ROS-free. Spec: docs/racing-autonomy.md#time-trial."""
import pytest

from pure_pursuit import time_trial


@pytest.mark.parametrize('text', ['true', 'True', ' TRUE ', '1'])
def test_true_turns_every_other_car_switch_off(text):
    assert time_trial.overrides(text) == {
        'time_trial': True, 'enable_opponent_following': False,
        'enable_opponent_overtake': False, 'enable_local_pass_planner': False}


@pytest.mark.parametrize('text', ['false', '0'])
def test_false_changes_nothing(text):
    assert time_trial.overrides(text) == {}


@pytest.mark.parametrize('text', ['', 'yes', 'ture', '2'])
def test_anything_else_is_refused(text):
    with pytest.raises(ValueError, match='time_trial:='):
        time_trial.overrides(text)


def test_switching_one_on_is_refused_only_in_a_time_trial():
    on = {'enable_opponent_overtake': True}
    assert 'enable_opponent_overtake' in time_trial.refusal(True, on)
    assert time_trial.refusal(False, on) is None
    assert time_trial.refusal(True, {'enable_opponent_overtake': False, 'max_speed': 2.0}) is None
