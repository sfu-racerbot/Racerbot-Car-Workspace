"""One day's approved driver settings (racerbot_car/venue.py): what they may change, who lets them in, and the way back.

The refusals are the point (TEST_QUALITY_STANDARDS A8): a file that is not exactly what a person approved for this car
today must stop the launch, never be raced on and never be skipped in silence.
"""

from datetime import datetime, timedelta, timezone
import io
from pathlib import Path

import pytest
import yaml

from racerbot_car import layers, venue

CAR = 'rb2'
NOW = datetime(2026, 12, 24, 10, 0, tzinfo=timezone.utc)
READINGS = {'cornering_left': (3.6, 3.4, 3.9, 'm/s^2')}
GAP, PURE, PLAN = 'gap_follow_node', 'pure_pursuit_node', 'auto_map_race_node'
GOOD = [(GAP, 'max_lateral_accel', 2.2, 'measured'), (GAP, 'adaptive_grip_ceiling', 2.2, 'no climbing past it'),
        (GAP, 'braking_latency_sec', 0.4, 'measured'), (PURE, 'max_lateral_accel', 2.2, 'measured'),
        (PURE, 'delay_lqr.actuation_delay', 0.06, 'measured'), (PLAN, 'profile_max_lateral_accel', 2.4, 'measured')]


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setattr(venue, 'DATA_ROOT', tmp_path)
    monkeypatch.setenv('RACERBOT_CAR', CAR)
    return tmp_path


def draft(rows=GOOD, car=CAR, when=NOW):
    return venue.write_draft(car, 'ASB atrium', rows, READINGS, measured_at=when, report='r.json')


def approved(rows=GOOD, when=None):
    when = when or datetime.now(timezone.utc)
    return venue.approve(draft(rows, when=when), CAR, 'Sam Lee', now=when)


def shared(config):
    return str(layers.shared_config_path(config))


# --- without a file, and going back ---------------------------------------------------------------

@pytest.mark.parametrize('config', sorted(layers.SHARED_CONFIGS))
@pytest.mark.parametrize('car', ['rb1', 'rb2'])
def test_without_an_active_file_every_layer_is_what_it_was(data, config, car):
    if car == CAR and config == 'gap_follow.yaml':
        draft()                                             # a draft alone changes nothing either
    assert layers.layered(shared(config), config, car) == [shared(config), *layers.overlay_files(config, car)]


def test_an_approved_file_is_the_last_layer_of_the_three_driver_configs_only(data):
    active = approved()
    for config in layers.SHARED_CONFIGS:
        got = layers.layered(shared(config), config, CAR)
        expected = [str(active.resolve())] if config in venue.BOUNDS else []
        assert got == [shared(config), *layers.overlay_files(config, CAR), *expected], config


def test_an_approved_file_changes_exactly_what_it_names(data):
    before = {node: layers.effective_config(config, node, CAR) for node, config in venue.CONFIG_OF.items()}
    approved()
    for node, config in venue.CONFIG_OF.items():
        after = layers.effective_config(config, node, CAR, venue=True)
        changed = {k: after[k] for k in after if after[k] != before[node].get(k)}
        assert changed == {key: value for n, key, value, _ in GOOD if n == node}, node
        # Simulators and analysis tools read the car's own values whatever the day's file says.
        assert layers.effective_config(config, node, CAR) == before[node]


def test_off_is_one_step_and_restores_the_layers(data):
    before = layers.layered(shared('gap_follow.yaml'), 'gap_follow.yaml', CAR)
    active = approved()
    assert layers.layered(shared('gap_follow.yaml'), 'gap_follow.yaml', CAR) != before
    assert venue.main(['off'], out=io.StringIO()) == 0
    assert not active.exists()
    assert layers.layered(shared('gap_follow.yaml'), 'gap_follow.yaml', CAR) == before
    assert len(list((data / CAR / 'venue' / 'history').glob('*.yaml'))) == 1
    assert venue.main(['off'], out=io.StringIO()) == 0     # and again is harmless


def test_another_cars_file_does_not_reach_this_car(data):
    approved()
    assert venue.overlay('gap_follow.yaml', 'rb1') == []


# --- what stops a launch ----------------------------------------------------------------------------

def refuses(match):
    with pytest.raises(venue.VenueError, match=match) as caught:
        layers.layered(shared('gap_follow.yaml'), 'gap_follow.yaml', CAR)
    assert 'venue off' in str(caught.value)                 # every refusal names the one-step way out


def test_a_file_from_yesterday_refuses_the_launch(data):
    approved(when=datetime.now(timezone.utc) - venue.VALID_FOR - timedelta(minutes=1))
    refuses('floors change')


def test_a_file_just_inside_its_day_loads(data):
    approved(when=datetime.now(timezone.utc) - venue.VALID_FOR + timedelta(minutes=5))
    assert len(venue.overlay('gap_follow.yaml', CAR)) == 1


def test_a_draft_copied_into_place_refuses_the_launch(data):
    path = draft(when=datetime.now(timezone.utc))
    (data / CAR / 'venue' / 'active.yaml').write_text(path.read_text())
    refuses('nobody has approved it')


def test_a_value_edited_after_the_approval_refuses_the_launch(data):
    active = approved()
    text = active.read_text()
    assert text.count('max_lateral_accel: 2.2\n') == 2
    active.write_text(text.replace('max_lateral_accel: 2.2\n', 'max_lateral_accel: 2.3\n', 1))
    refuses('changed after it was approved')


def test_another_cars_file_in_place_refuses_the_launch(data):
    active = approved()
    active.write_text(active.read_text().replace('car: "rb2"', 'car: "rb1"'))
    refuses("for car 'rb1'")


@pytest.mark.parametrize('text', ['', 'not: [valid', 'gap_follow_node: 3\n'])
def test_an_unreadable_file_refuses_the_launch(data, text):
    approved().write_text(text)
    with pytest.raises(venue.VenueError):
        layers.layered(shared('gap_follow.yaml'), 'gap_follow.yaml', CAR)


# --- bounds: every key, both ends, and the careful side ------------------------------------------------

KEYS = [(node, key, *bounds) for nodes in venue.BOUNDS.values() for node, keys in nodes.items()
        for key, bounds in keys.items()]


def found(rows, now=NOW):
    text = venue.render(CAR, 'x', rows, READINGS, measured_at=now)
    path = Path(venue.DATA_ROOT) / 'one.yaml'
    path.write_text(text)
    return '; '.join(venue.problems(path, CAR, now=now, approved=False))


@pytest.mark.parametrize('node, key, low, high, way', KEYS)
def test_a_value_outside_the_bounds_is_refused(data, node, key, low, high, way):
    for value in (low - 0.01, high + 0.01):
        assert f'{node}.{key} = ' in found([(node, key, value, 'why')]), value
        assert 'is outside' in found([(node, key, value, 'why')])


@pytest.mark.parametrize('node, key, low, high, way', [k for k in KEYS if k[4] != 'any'])
@pytest.mark.parametrize('car', ['rb1', 'rb2'])
def test_braking_and_delays_only_ever_get_more_careful(data, car, node, key, low, high, way):
    own = venue.current(car)[node][key]
    step = 0.01 if way == 'higher' else -0.01
    bolder, careful = own - step, own + step
    text = venue.render(car, 'x', [(node, key, careful, 'why')], READINGS, measured_at=NOW)
    path = data / 'one.yaml'
    path.write_text(text)
    assert venue.problems(path, car, now=NOW, approved=False) == []
    path.write_text(venue.render(car, 'x', [(node, key, bolder, 'why')], READINGS, measured_at=NOW))
    assert 'may only be' in '; '.join(venue.problems(path, car, now=NOW, approved=False))


def test_no_safety_switch_or_top_speed_can_come_from_a_venue_file(data):
    names = {key for _, key, *_ in KEYS}
    assert not {k for k in names if 'deadman' in k or 'enable' in k or 'speed' in k and key_is_speed(k)}
    # max_braking_decel is out on purpose: it also aims gap follow's arc guard (venue_fit.lateness).
    for key in ('max_speed', 'enable_deadman', 'enable_ttc', 'safety_margin', 'deadman_button', 'max_braking_decel'):
        assert 'not a setting a venue may change' in found([(GAP, key, 1.0, 'why')])


def key_is_speed(key):
    return not key.endswith('_delay')


def test_adaptive_grip_cannot_climb_past_the_measured_limit(data):
    assert 'climb past' in found([(GAP, 'max_lateral_accel', 2.2, 'why')])
    assert found([(GAP, 'max_lateral_accel', 2.2, 'why'), (GAP, 'adaptive_grip_ceiling', 2.2, 'why')]) == ''


def test_a_value_without_a_reason_is_refused(data):
    path = data / 'one.yaml'
    path.write_text(venue.render(CAR, 'x', GOOD, READINGS, measured_at=NOW).replace('# why: measured\n', '# measured\n'))
    assert 'has no # why:' in '; '.join(venue.problems(path, CAR, now=NOW, approved=False))


def test_a_reason_with_a_line_break_cannot_add_a_setting(data):
    rows = [(GAP, 'max_lateral_accel', 3.5, 'fine\n    max_speed: 9.0')]
    text = venue.render(CAR, 'x\nmore: 1', rows, READINGS, measured_at=NOW)
    assert yaml.safe_load(text)[GAP]['ros__parameters'] == {'max_lateral_accel': 3.5}
    assert set(yaml.safe_load(text)) == {GAP, venue.RECORD}


def test_a_draft_that_could_not_be_approved_is_not_written(data):
    with pytest.raises(venue.VenueError, match='outside'):
        draft([(GAP, 'max_lateral_accel', 5.0, 'why')])
    assert venue.drafts(CAR) == [] and not list(data.rglob('*.tmp'))


# --- the person's part ------------------------------------------------------------------------------

def answers(*replies):
    left = list(replies)
    return lambda _question: left.pop(0)


def test_approving_takes_a_name_and_the_cars_id_and_records_them(data):
    draft(when=datetime.now(timezone.utc))
    assert venue.main(['approve'], ask=answers('Sam Lee', CAR), out=io.StringIO()) == 0
    record, rows = venue.read(venue.active_path(CAR))
    assert record['approved_by'] == 'Sam Lee' and record['venue'] == 'ASB atrium'
    assert [(n, k, v) for n, k, v, _ in rows] == [(n, k, v) for n, k, v, _ in GOOD]


@pytest.mark.parametrize('replies', [('Sam Lee', ''), ('Sam Lee', 'y'), ('Sam Lee', 'rb1'), ('', CAR)])
def test_anything_else_approves_nothing(data, replies):
    draft(when=datetime.now(timezone.utc))
    assert venue.main(['approve'], ask=answers(*replies), out=io.StringIO()) == 1
    assert venue.active_path(CAR) is None


def test_closing_the_prompt_approves_nothing(data):
    draft(when=datetime.now(timezone.utc))

    def gone(_question):
        raise EOFError
    assert venue.main(['approve'], ask=gone, out=io.StringIO()) == 1
    assert venue.active_path(CAR) is None


def test_an_old_draft_cannot_be_approved(data):
    path = draft(when=NOW)
    with pytest.raises(venue.VenueError, match='floors change'):
        venue.approve(path, CAR, 'Sam Lee', now=NOW + venue.VALID_FOR + timedelta(minutes=1))
    assert venue.active_path(CAR) is None


def test_a_second_approval_keeps_the_first_file(data):
    first = approved()
    text = first.read_text()
    approved([(GAP, 'max_lateral_accel', 3.4, 'grippier')])
    kept = list((data / CAR / 'venue' / 'history').glob('*.yaml'))
    assert [p.read_text() for p in kept] == [text]
    assert layers.effective_config('gap_follow.yaml', GAP, CAR, venue=True)['max_lateral_accel'] == 3.4


def test_status_says_what_the_next_launch_will_do(data):
    out = io.StringIO()
    assert venue.main([], out=out) == 0 and 'No venue settings' in out.getvalue()
    active, out = approved(), io.StringIO()
    assert venue.main([], out=out) == 0
    assert f'{GAP}.max_lateral_accel: 2.5 -> 2.2' in out.getvalue() and 'approved by Sam Lee' in out.getvalue()
    active.write_text(active.read_text().replace('max_lateral_accel: 2.2', 'max_lateral_accel: 2.1'))
    out = io.StringIO()
    assert venue.main([], out=out) == 1 and 'NOT USABLE' in out.getvalue()


def test_the_default_place_is_the_cars_data_directory_and_git_ignores_it(monkeypatch, tmp_path):
    import subprocess
    monkeypatch.setattr(venue, 'DATA_ROOT', None)
    monkeypatch.setenv('RACERBOT_WS', str(tmp_path))
    assert venue.directory(CAR) == tmp_path / 'data' / CAR / 'venue'
    root = Path(__file__).resolve().parents[3]
    ignored = subprocess.run(['git', 'check-ignore', '-q', f'data/{CAR}/venue/active.yaml'], cwd=root)
    assert ignored.returncode == 0
