"""Motion from the LiDAR alone (car_explorer/scan_motion.py). The oracle is the pose the test put the scanner at."""

import math

import numpy as np
import pytest

from car_explorer.autotest import Scan
from car_explorer.scan_motion import MotionError, heading_change, track_motion
from fake_car import FakeCar

DT = 0.025


def scan_at(x, y, yaw, room=(8.0, 6.0), post=(), noise=0.0, seed=0):
    """A scan with the LiDAR itself at (x, y): fake_car puts it 0.265 m ahead of the axle."""
    car = FakeCar(room=room, post=post, pose=[x - 0.265 * math.cos(yaw), y - 0.265 * math.sin(yaw), yaw])
    scan = car.scan()
    ranges = scan.ranges + noise * np.random.default_rng(seed).standard_normal(len(scan.ranges))
    return Scan.of(ranges, scan.angle_min, scan.angle_increment)


@pytest.mark.parametrize('noise', [0.0, 0.02])
def test_a_run_that_speeds_up_and_curves_is_followed(noise):
    t = np.arange(0.0, 1.0, DT)
    along = 0.5 * t + 0.5 * 2.0 * t ** 2                       # 0.5 m/s, then 2 m/s^2: 1.5 m in the second
    yaw = 0.3 * t
    x = -2.5 + np.cumsum(np.gradient(along) * np.cos(yaw))
    y = np.cumsum(np.gradient(along) * np.sin(yaw))
    times, poses = track_motion([(a, scan_at(*p, noise=noise, seed=i)) for i, (a, p) in enumerate(zip(t, zip(x, y, yaw)))])
    assert np.allclose(times, t)
    moved = np.column_stack((x - x[0], y - y[0], yaw - yaw[0]))
    assert np.abs(poses - moved)[:, :2].max() < (0.01 if noise == 0.0 else 0.03)      # m
    assert np.abs(poses - moved)[:, 2].max() < math.radians(0.5 if noise == 0.0 else 1.0)


def test_someone_walking_alongside_at_the_cars_speed_does_not_slow_the_reading():
    # The worst case: a wide body in view that never moves relative to the car. Weighed like the walls it costs 13 cm.
    t = np.arange(0.0, 0.8, DT)
    scans = [(a, scan_at(-2.0 + 1.5 * a, 0.0, 0.0, post=(-0.3 + 1.4 * a, -1.0, 0.6))) for a in t]
    _, poses = track_motion(scans)
    assert poses[-1, 0] == pytest.approx(1.5 * t[-1], abs=0.05)


def test_a_corridor_with_no_end_in_sight_is_refused_rather_than_guessed():
    # Nothing ahead or behind within range: the walls beside the car look the same however fast it goes.
    scans = [(a, scan_at(1.5 * a, 0.0, 0.0, room=(60.0, 2.0))) for a in np.arange(0.0, 0.5, DT)]
    with pytest.raises(MotionError, match='nothing ahead'):
        track_motion(scans)


def test_an_empty_view_and_too_few_scans_are_refused():
    empty = [(a, scan_at(0.0, 0.0, 0.0, room=(80.0, 80.0))) for a in np.arange(0.0, 0.2, DT)]
    with pytest.raises(MotionError, match='too few walls'):
        track_motion(empty)
    with pytest.raises(MotionError, match='fewer than 3'):
        track_motion(empty[:2])


@pytest.mark.parametrize('degrees', [-20, -4, 0, 4, 20])
def test_a_turn_between_two_scans_is_measured_with_its_sign(degrees):
    before = scan_at(0.5, 0.3, 0.4, noise=0.02)
    after = scan_at(0.55, 0.3, 0.4 + math.radians(degrees), noise=0.02, seed=1)
    assert math.degrees(heading_change(before, after)) == pytest.approx(degrees, abs=2.0)


def test_a_round_room_cannot_tell_a_turn_and_says_so():
    a = -math.radians(135.0) + np.arange(541) * math.radians(0.5)
    ring = Scan.of(np.full(len(a), 3.0) + 0.02 * np.random.default_rng(2).standard_normal(len(a)), a[0], a[1] - a[0])
    with pytest.raises(MotionError, match='the same in every direction'):
        heading_change(ring, ring.__class__.of(ring.ranges[::-1], ring.angle_min, ring.angle_increment))
