"""gap_logic.near_wall_speed_limit: how fast the car may go beside a wall that is
not in its path (docs/gap-follow.md#near-wall-speed).

Expected values are closed forms worked out here from the body rectangle
(0.58 x 0.31 m, front bumper 0.47 m ahead of base_link) and the straight line from
crawl speed at ``margin`` to the full speed at ``full_clearance``. No ROS needed.
"""
import math

import numpy as np
import pytest

from gap_follow import gap_logic

CAR_LENGTH, HALF, WHEELBASE, LASER_X = 0.58, 0.155, 0.36, 0.26
FRONT = WHEELBASE / 2 + CAR_LENGTH / 2  # 0.47 m
FULL, CRAWL, MARGIN, CLEAR, LENGTH = 1.0, 0.4, 0.03, 0.10, 1.0


def seen(points):
    """base_link (x, y) points -> (ranges, valid, angles) from the LiDAR."""
    p = np.asarray(points, dtype=float).reshape(-1, 2)
    dx = p[:, 0] - LASER_X
    return np.hypot(dx, p[:, 1]), np.ones(len(p), dtype=bool), np.arctan2(p[:, 1], dx)


def wall(clearance, side=1.0):
    """A long wall parallel to the car, ``clearance`` m off its side."""
    x = np.arange(-1.0, 4.0, 0.01)
    return np.stack([x, np.full_like(x, side * (HALF + clearance))], axis=1)


def limit(points, steerings=(0.0,), clearance=None, speed=FULL, crawl=CRAWL, margin=MARGIN,
          full=CLEAR, length=LENGTH):
    r, v, a = seen(points)
    if clearance is None:
        clearance = gap_logic.minimum_footprint_clearance(
            r, v, gap_logic.vehicle_boundary_distances(
                a, 2 * HALF, CAR_LENGTH, WHEELBASE, LASER_X, 0.0))
    return gap_logic.near_wall_speed_limit(
        r, v, a, steerings, clearance, speed, crawl, margin, full, length, HALF, CAR_LENGTH,
        WHEELBASE, LASER_X)


@pytest.mark.parametrize('clearance, expected', [
    (0.12, 1.0),               # at or above full_clearance: all of it
    (0.10, 1.0),
    (0.065, 0.7),              # halfway between 0.03 and 0.10: halfway from 0.4 to 1.0
    (0.031, 0.4 + 0.6 / 70),   # 1 mm above the margin: 1/70 of the way up from a crawl
])
def test_the_speed_follows_the_room_beside_the_car(clearance, expected):
    assert limit(wall(clearance), clearance=clearance) == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize('side', [1.0, -1.0])
def test_it_is_the_same_on_both_sides(side):
    # 0.08 m of room: 5/7 of the way from 0.4 to 1.0 m/s
    assert limit(wall(0.08, side)) == pytest.approx(0.4 + 0.6 * 5 / 7, abs=1e-3)


@pytest.mark.parametrize('clearance', [0.029, 0.0, -0.01])
def test_closer_than_the_margin_it_allows_nothing(clearance):
    """Whatever the arcs do. The older crawl and stop rules decide there."""
    assert limit(wall(0.08), clearance=clearance) == 0.0


@pytest.mark.parametrize('gap, blocked', [(0.9, True), (1.1, False)])
def test_something_ahead_within_the_length_gives_nothing(gap, blocked):
    points = np.vstack([wall(0.12), [[FRONT + gap, 0.0]]])
    assert (limit(points, clearance=0.12) == 0.0) is blocked


def test_steering_into_the_wall_gives_nothing():
    assert limit(wall(0.10), steerings=(0.25,)) == 0.0


def test_every_arc_has_to_be_clear():
    """The rack lags the request: an arc it is still on counts as much."""
    assert limit(wall(0.10), steerings=(0.0,)) == pytest.approx(FULL, abs=1e-6)
    assert limit(wall(0.10), steerings=(0.0, 0.25)) == 0.0
    assert limit(wall(0.10), steerings=(0.25, 0.0)) == 0.0


def test_a_wall_beside_the_rear_half_counts_when_turning_away_from_it():
    """Turning right swings the rear corner left. At 0.42 rad the turn centre is 0.806 m
    to the right: the corner, 4 cm wider, sweeps a 1.007 m circle, and a post 4.1 cm
    off the side beside the rear axle sits 1.005 m from the centre."""
    post = [[-0.08, HALF + 0.041]]
    assert limit(post, steerings=(0.0,), margin=0.04) > 0.0
    assert limit(post, steerings=(-0.42,), margin=0.04) == 0.0


@pytest.mark.parametrize('kwargs', [
    dict(speed=0.0), dict(steerings=()), dict(steerings=(math.nan,)),
    dict(steerings=(0.0, math.inf)), dict(clearance=math.nan)])
def test_off_or_unusable_input_gives_nothing(kwargs):
    assert limit(wall(0.12), **{'clearance': 0.12, **kwargs}) == 0.0


def test_a_near_wall_speed_below_the_crawl_is_never_raised_to_it():
    assert limit(wall(0.05), clearance=0.05, speed=0.3) == pytest.approx(0.3, abs=1e-12)


def test_the_margin_has_to_be_below_the_full_clearance():
    with pytest.raises(ValueError, match='margin'):
        limit(wall(0.12), margin=0.10, full=0.10)
