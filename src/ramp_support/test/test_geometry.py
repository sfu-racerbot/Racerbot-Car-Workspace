"""Ramp geometry and the course map's ramp file. Oracles: the test ramp's own dimensions (1.2 m long, 18 cm high), plane
geometry worked by hand here, and round trips."""
import math

import numpy as np
import pytest

from ramp_support.geometry import Ramp, as_array, heights, load_ramps, ramps_file, save_ramps

TEST_RAMP = dict(x=2.0, y=-1.0, yaw=0.0, up=1.2, top=1.0, down=2.4, height=0.18, width=2.0)


def test_heights_along_the_test_ramp():
    r = Ramp(**TEST_RAMP)
    assert r.up_slope == pytest.approx(0.15)
    assert r.down_slope == pytest.approx(0.075)
    u = np.array([-0.01, 0.0, 0.6, 1.2, 1.7, 2.2, 3.4, 4.6, 4.7])
    expected = [0.0, 0.0, 0.09, 0.18, 0.18, 0.18, 0.09, 0.0, 0.0]      # half way up and half way down are both 9 cm
    np.testing.assert_allclose(heights([r], 2.0 + u, -1.0), expected, atol=1e-12)


@pytest.mark.parametrize('v, inside', [(0.0, True), (0.999, True), (-0.999, True), (1.001, False), (-1.001, False)])
def test_ground_beside_a_ramp_is_flat(v, inside):
    assert heights([Ramp(**TEST_RAMP)], 3.7, -1.0 + v) == pytest.approx(0.18 if inside else 0.0)


def test_a_turned_ramp_climbs_along_its_yaw():
    r = Ramp(**{**TEST_RAMP, 'yaw': math.radians(120)})
    d = np.array([math.cos(math.radians(120)), math.sin(math.radians(120))])
    p = np.array([2.0, -1.0]) + 0.4 * d
    assert heights([r], *p) == pytest.approx(0.4 * 0.15)
    behind = np.array([2.0, -1.0]) - 0.4 * d
    assert heights([r], *behind) == 0.0


def test_overlapping_ramps_take_the_higher():
    low = Ramp(**{**TEST_RAMP, 'height': 0.06})
    assert heights([low, Ramp(**TEST_RAMP)], 3.7, -1.0) == pytest.approx(0.18)
    assert heights([Ramp(**TEST_RAMP), low], 3.7, -1.0) == pytest.approx(0.18)


def test_no_ramps_is_flat_everywhere():
    assert np.all(heights([], np.linspace(-5, 5, 7), 0.0) == 0.0)
    assert as_array([]).shape == (0, 9)


def test_slope_sign_follows_the_climb():
    r = Ramp(**TEST_RAMP)
    np.testing.assert_allclose(r.slope_at([-0.1, 0.5, 1.7, 3.0, 5.0]), [0.0, 0.15, 0.0, -0.075, 0.0])


@pytest.mark.parametrize('change', [dict(height=0.0), dict(up=0.0), dict(down=-1.0), dict(width=0.0), dict(top=-0.1),
                                    dict(height=float('nan')), dict(x=float('inf')), dict(height=18.0)])
def test_impossible_ramps_are_refused(change):
    with pytest.raises(ValueError):
        Ramp(**{**TEST_RAMP, **change})


def test_file_round_trip(tmp_path):
    ramps = [Ramp(**TEST_RAMP, name='test ramp'), Ramp(**{**TEST_RAMP, 'yaw': -2.0, 'top': 0.0}, name='second')]
    path = tmp_path / 'hall_ramps.yaml'
    save_ramps(path, ramps)
    back = load_ramps(path)
    assert [r.name for r in back] == ['test ramp', 'second']
    np.testing.assert_allclose(as_array(back), as_array(ramps), atol=1e-4)


@pytest.mark.parametrize('text, says', [
    ('ramps: [{x: 0, y: 0, up: 1, down: 1, height: 0.1, width: 2}]', 'yaw_deg'),
    ('ramps: [{x: 0, y: 0, yaw_deg: 0, up: 1, down: 1, height: 0.1, width: 2, hight: 1}]', 'hight'),
    ('ramps: [3]', 'not a mapping'), ('ramps: 3', 'expected a mapping'), ('[1]', 'expected a mapping')])
def test_a_bad_ramp_file_stops_the_start(tmp_path, text, says):
    path = tmp_path / 'x_ramps.yaml'
    path.write_text(text)
    with pytest.raises(ValueError, match=says):
        load_ramps(path)


def test_an_empty_file_is_a_flat_course(tmp_path):
    path = tmp_path / 'x_ramps.yaml'
    path.write_text('')
    assert load_ramps(path) == []


@pytest.mark.parametrize('name, expected', [('hall.yaml', 'hall_ramps.yaml'), ('hall_map.yaml', 'hall_ramps.yaml')])
def test_ramp_file_sits_beside_its_map(tmp_path, name, expected):
    assert ramps_file(tmp_path / name) == tmp_path / expected
