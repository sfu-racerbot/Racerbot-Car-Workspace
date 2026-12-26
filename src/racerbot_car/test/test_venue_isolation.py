"""A test run on a car at a venue must not pick up the day's settings, in this process or in one a test starts."""
import subprocess
import sys

from racerbot_car import venue


def test_this_process_sees_no_active_settings():
    assert 'no-venue-settings' in str(venue.directory('rb2')) and venue.active_path('rb2') is None


def test_a_process_a_test_starts_sees_none_either(tmp_path, monkeypatch):
    active = tmp_path / 'data' / 'rb2' / 'venue' / 'active.yaml'
    active.parent.mkdir(parents=True)
    active.write_text('gap_follow_node: {}\n')
    monkeypatch.setenv('RACERBOT_WS', str(tmp_path))
    code = 'from racerbot_car import venue; print(venue.active_path("rb2"))'
    assert subprocess.run([sys.executable, '-c', code], capture_output=True, text=True).stdout.strip() == 'None'
    monkeypatch.delenv('RACERBOT_TEST_NO_VENUE')            # and the file really was there to be found
    assert subprocess.run([sys.executable, '-c', code], capture_output=True, text=True).stdout.strip() == str(active)
