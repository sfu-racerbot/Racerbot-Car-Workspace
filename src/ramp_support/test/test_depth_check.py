"""Ramp or wall, from a depth picture. The pictures are drawn here from plane geometry, one ray per pixel, with no help from
the simulator; the noisy simulated camera is tried in tools/f1tenth_sim/tests/test_depth.py."""
import math

import numpy as np
import pytest

from ramp_support.depth_check import CameraMount, DepthPicture, ground_view, moved, points

HFOV, VFOV = math.radians(87), math.radians(58)
LIDAR_X = 0.27
MOUNT = CameraMount(x=0.32, z=0.15)


def draw(surfaces, mount=MOUNT, rows=120, cols=106, max_z=6.0):
    """Depth (m) of the nearest of ``surfaces``: functions (origin (3,), direction (rows, cols, 3)) -> ray length."""
    fx, fy = cols / 2 / math.tan(HFOV / 2), rows / 2 / math.tan(VFOV / 2)
    v, u = np.meshgrid((np.arange(rows) + 0.5 - rows / 2) / fy, (np.arange(cols) + 0.5 - cols / 2) / fx, indexing='ij')
    ray = np.stack([np.ones_like(u), -u, -v], -1)
    s, c = math.sin(mount.pitch_up), math.cos(mount.pitch_up)
    d = np.stack([c * ray[..., 0] - s * ray[..., 2], ray[..., 1], s * ray[..., 0] + c * ray[..., 2]], -1)
    o = np.array([mount.x, 0.0, mount.z])
    t = np.min([f(o, d) for f in surfaces], axis=0)          # per unit of depth, so t is the depth itself
    return DepthPicture(stamp=1.0, depth=np.where(t < max_z, t, 0.0), hfov=HFOV, vfov=VFOV, mount=mount)


def slope(foot, grade, end=math.inf):
    """Ground that is level to ``foot`` m from the rear axle and then climbs at ``grade`` until ``end``."""
    def hit(o, d):
        with np.errstate(divide='ignore', invalid='ignore'):
            level = np.where(d[..., 2] < 0, -o[2] / d[..., 2], np.inf)
            level = np.where(o[0] + level * d[..., 0] <= foot, level, np.inf)
            t = (grade * (o[0] - foot) - o[2]) / (d[..., 2] - grade * d[..., 0])
            x = o[0] + t * d[..., 0]
        return np.minimum(level, np.where((t > 0) & (x >= foot) & (x <= end), t, np.inf))
    return hit


def wall(x, bottom=0.0, top=0.30, left=-9.0, right=9.0):
    """Upright at x, between two heights and two sideways positions."""
    def hit(o, d):
        t = (x - o[0]) / d[..., 0]
        y, z = o[1] + t * d[..., 1], o[2] + t * d[..., 2]
        return np.where((t > 0) & (z >= bottom) & (z <= top) & (y >= left) & (y <= right), t, np.inf)
    return hit


def ahead(view):
    return int(np.argmin(np.abs(view.angles)))


def test_points_land_where_they_were_drawn():
    # A floor and a strip of wall standing 1.4 m ahead, 0.5 to 0.7 m to the left.
    x, y, z = points(draw([slope(9, 0.0), wall(1.4, left=0.5, right=0.7)], CameraMount(x=0.3, z=0.2, pitch_up=-0.1)))
    on_wall = z > 1e-6
    assert on_wall.sum() > 30 and (~on_wall).sum() > 1000
    np.testing.assert_allclose(z[~on_wall], 0.0, atol=1e-9)
    np.testing.assert_allclose(x[on_wall], 1.4, atol=1e-9)
    assert 0.5 <= y[on_wall].min() and y[on_wall].max() <= 0.7


@pytest.mark.parametrize('grade', [0.0, 0.08, 0.15, 0.25, 0.33])
def test_a_slope_is_ground(grade):
    view = ground_view(draw([slope(1.0, grade)]), LIDAR_X)
    middle = np.abs(view.angles) < math.radians(25)
    assert np.all(np.isinf(view.obstacle[middle]))
    assert view.free[middle].min() >= 1.5


@pytest.mark.parametrize('distance', [0.9, 1.5, 2.5])
def test_a_wall_is_not(distance):
    view = ground_view(draw([slope(99, 0.0), wall(LIDAR_X + distance)]), LIDAR_X)
    k = ahead(view)
    assert view.obstacle[k] == pytest.approx(distance, abs=0.16)       # one 15 cm cell
    assert view.free[k] <= distance


def test_a_car_standing_on_the_ramp_is_seen_on_it():
    """An 18 cm high, 27 cm wide tail 0.8 m up a 15 % slope: an obstacle straight ahead, free ground beside it."""
    x = 1.0 + 0.8
    view = ground_view(draw([slope(1.0, 0.15), wall(x, 0.12 + 0.03, 0.12 + 0.18, -0.14, 0.14)]), LIDAR_X)
    k = ahead(view)
    assert view.obstacle[k] == pytest.approx(x - LIDAR_X, abs=0.16)
    beside = np.argmin(np.abs(view.angles - math.radians(20)))
    assert np.isinf(view.obstacle[beside]) and view.free[beside] > x - LIDAR_X + 0.3


def test_ground_that_jumps_up_is_an_obstacle_even_with_its_front_missing():
    """The top of a 13 cm high box, and holes where its front face should be."""
    def top(o, d):
        with np.errstate(divide='ignore'):
            t = np.where(d[..., 2] < 0, (0.13 - o[2]) / d[..., 2], np.inf)
        return np.where((o[0] + t * d[..., 0] >= 1.0) & (o[0] + t * d[..., 0] <= 2.5), t, np.inf)
    view = ground_view(draw([slope(1.0, 0.0, end=0.0), top], CameraMount(x=0.32, z=0.30)), LIDAR_X)
    assert view.obstacle[ahead(view)] == pytest.approx(1.0 - LIDAR_X, abs=0.16)


def test_nothing_counts_as_free_without_ground_right_in_front():
    view = ground_view(draw([slope(99, 0.0), wall(LIDAR_X + 0.50)], CameraMount(x=0.10, z=0.10)), LIDAR_X)
    assert view.free[ahead(view)] == 0.0 and view.obstacle[ahead(view)] < 0.55


def test_a_picture_of_nothing_confirms_nothing():
    for depth in (np.zeros((120, 106)), np.full((120, 106), np.nan), np.full((120, 106), np.inf)):
        view = ground_view(DepthPicture(0.0, depth, HFOV, VFOV, MOUNT), LIDAR_X)
        assert np.all(view.free == 0.0) and np.all(np.isinf(view.obstacle))


def test_a_hole_in_the_picture_ends_the_free_stretch():
    picture = draw([slope(99, 0.0)])
    x = MOUNT.x + picture.depth - LIDAR_X
    whole, holed = ground_view(picture, LIDAR_X), None
    depth = np.where((x > 1.2) & (x < 1.9), 0.0, picture.depth)
    holed = ground_view(DepthPicture(1.0, depth, HFOV, VFOV, MOUNT), LIDAR_X)
    k = ahead(whole)
    assert whole.free[k] > 2.0
    assert 0.9 <= holed.free[k] <= 1.36


def test_a_drop_is_not_driven_off():
    """Level ground that ends at a 25 cm ledge 1.5 m out: free up to it and no further."""
    def ledge(o, d):
        with np.errstate(divide='ignore'):
            near = np.where(d[..., 2] < 0, -o[2] / d[..., 2], np.inf)
            far = np.where(d[..., 2] < 0, -(o[2] + 0.25) / d[..., 2], np.inf)
        return np.where(o[0] + near * d[..., 0] <= 1.5, near, np.where(o[0] + far * d[..., 0] >= 1.5, far, np.inf))
    view = ground_view(draw([ledge]), LIDAR_X)
    assert view.free[ahead(view)] == pytest.approx(1.5 - LIDAR_X, abs=0.16)


def test_moving_on_brings_everything_nearer():
    view = ground_view(draw([slope(99, 0.0), wall(2.0)]), LIDAR_X)
    later = moved(view, 0.4, 0.1)
    k = ahead(view)
    assert later.obstacle[k] == pytest.approx(view.obstacle[k] - 0.4 * math.cos(view.angles[k] - 0.1))
    np.testing.assert_allclose(later.angles, view.angles - 0.1)
    assert np.all(later.free >= 0.0)
    assert np.all(moved(view, 99.0, 0.0).free == 0.0)
