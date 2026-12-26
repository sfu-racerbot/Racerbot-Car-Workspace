"""Marked ramps: crest speeds against a thrown body, speed limits against braking worked out step by step, and where a beam
should meet the floor against plane geometry."""
import math

import numpy as np
import pytest

from ramp_support.geometry import Ramp
from ramp_support.zones import G, RampZones, ZoneConfig, crest_speed

RAMP = Ramp(x=2.0, y=0.0, yaw=0.0, up=1.2, top=1.0, down=2.4, height=0.18, width=2.0)
ZONES = RampZones([RAMP])


@pytest.mark.parametrize('change', [0.08, 0.15, 0.30])
def test_a_wheel_leaving_a_crest_lands_where_it_should(change):
    """Thrown along the slope at the crest speed, a body meets the ground that falls away by ``change`` 0.30 m later."""
    v = crest_speed(change, 0.30)
    t = np.linspace(0, 1, 200001)
    drop = change * v * t - G * t * t / 2              # height over the ground after the crest
    landed = t[1:][drop[1:] <= 0][0]
    assert v * landed == pytest.approx(0.30, abs=1e-3)


def test_no_crest_no_limit():
    assert crest_speed(0.0, 0.3) == math.inf and crest_speed(-0.1, 0.3) == math.inf


@pytest.mark.parametrize('before', [1.0, 2.0, 5.0])
def test_the_limit_can_still_be_braked_to_the_crest_speed(before):
    """From the limit: 0.25 s of nothing, then 1.5 m/s^2, arrives at the crest at its speed."""
    at = 2.0 + 1.2 - before
    v = ZONES.speed_limit(at, 0.0, 0.0)
    x, dt = 0.0, 1e-4
    u, t = v, 0.0
    while x < before:
        if t > 0.25:
            u -= 1.5 * dt
        x += u * dt
        t += dt
    assert u == pytest.approx(crest_speed(0.15, 0.30), abs=0.01)


def test_the_limit_is_gone_past_the_ramp_and_beside_it():
    assert ZONES.speed_limit(2.0 + 1.2 + 1.0 + 0.3, 0.0, 0.0) == math.inf
    assert ZONES.speed_limit(1.0, 1.01, 0.0) == math.inf
    assert ZONES.speed_limit(2.6, 0.0, math.pi / 2) == math.inf          # across it


def test_from_the_other_side_the_other_slope_counts():
    """Coming back, the first crest is the end of the 7.5 % side: a gentler edge, so faster."""
    v = ZONES.speed_limit(2.0 + 2.2, 0.0, math.pi)
    assert v == pytest.approx(-0.375 + math.sqrt(0.375 ** 2 + crest_speed(0.15, 0.30) ** 2 + 2 * 1.5 * 1.0))
    assert crest_speed(0.15, 0.30) < v < crest_speed(0.075, 0.30)


def test_a_peak_is_one_edge_of_both_slopes():
    peak = RampZones([Ramp(x=0.0, y=0.0, yaw=0.0, up=1.2, top=0.0, down=1.2, height=0.18, width=2.0)])
    assert peak.speed_limit(1.2, 0.0, 0.0) == pytest.approx(crest_speed(0.30, 0.30))


@pytest.mark.parametrize('x, yaw, slope', [(2.6, 0.0, 0.15), (2.6, math.pi, -0.15), (2.6, math.pi / 2, 0.0), (3.7, 0.0, 0.0),
                                           (5.0, 0.0, -0.075), (1.0, 0.0, 0.0), (9.0, 0.0, 0.0)])
def test_slope_under_the_car(x, yaw, slope):
    assert ZONES.slope_along(x, 0.0, yaw) == pytest.approx(slope, abs=1e-12)


@pytest.mark.parametrize('x, yaw, ahead, expected', [(1.6, 0, 0, True), (1.4, 0, 0, False), (1.4, 0, 2.0, True), (6.9, 0, 0, True),
                                                     (7.5, 0, 2.0, False), (7.5, math.pi, 2.0, True), (-0.6, 0, 2.0, False)])
def test_near(x, yaw, ahead, expected):
    assert ZONES.near(x, 0.0, yaw, ahead) is expected


def test_the_floor_is_expected_where_geometry_puts_it():
    a = np.radians([0.0, 20.0])
    floor, over = ZONES.expected_floor(1.0, 0.0, 0.0, 0.325, 0.27, 0.11, a)
    foot_gap = 2.0 - 1.27
    assert floor[0] == pytest.approx(foot_gap + 0.11 / 0.15, abs=0.01)
    assert floor[1] == pytest.approx((foot_gap + 0.11 / 0.15) / math.cos(a[1]), abs=0.01)
    assert np.all(np.isinf(over))
    # Half way down the 7.5 % side the beam meets the level floor past the ramp.
    x = 2.0 + 2.2 + 1.2
    floor, _ = ZONES.expected_floor(x, 0.0, 0.0, 0.325, 0.27, 0.11, a[:1], reach=8.0)
    height = 0.075 * (2.4 - 1.2) - 0.27 * 0.075 + 0.11
    assert floor[0] == pytest.approx(height / 0.075, abs=0.03)
    # Climbing, the beam is 30 cm above the ground once the ramp's top has fallen away under it.
    _, over = ZONES.expected_floor(2.4, 0.0, 0.0, 0.325, 0.27, 0.11, a[:1])
    at = 0.8 - 0.27                                    # the crest, from the LiDAR
    assert over[0] == pytest.approx(at + (0.30 - 0.11) / 0.15, abs=0.06)


def test_no_ramps_at_all():
    z = RampZones([])
    assert z.speed_limit(0, 0, 0) == math.inf and z.slope_along(0, 0, 0) == 0.0 and z.near(0, 0, 0, 9.0) is False
    floor, over = z.expected_floor(0, 0, 0, 0.325, 0.27, 0.11, np.zeros(3))
    assert np.all(np.isinf(floor)) and np.all(np.isinf(over))


def test_settings_reach_the_limit():
    slow = RampZones([RAMP], ZoneConfig(max_flight=0.10))
    assert slow.speed_limit(3.2, 0.0, 0.0) == pytest.approx(crest_speed(0.15, 0.10))
