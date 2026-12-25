"""The simulated depth camera (sim_fidelity/depth.py), and the ramp-or-wall check on its noisy pictures.

Oracles: plane geometry for a wall square ahead, the stereo noise law sigma = subpixel z^2 / (f b) worked out here from the
D435i's data sheet, and the arrival schedule.
"""
from dataclasses import replace
from pathlib import Path
import math
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ramp_support.depth_check import CameraMount, DepthPicture, ground_view  # noqa: E402
from sim_fidelity.depth import DepthCamera, DepthCameraConfig  # noqa: E402
from sim_fidelity.terrain import Terrain, TerrainConfig  # noqa: E402
from test_terrain import Y, at, make, ramp  # noqa: E402

CLEAN = DepthCameraConfig(subpixel=0.0, holes=0.0)


@pytest.fixture
def plant():
    made = []

    def build(terrain, **kw):
        made.append(make(terrain, **kw))
        return made[-1]
    yield build
    for p in made:
        p.close()


def level_ground_row(cfg, row):
    """Depth at which a row of a level camera meets the floor."""
    v = (row + 0.5 - cfg.rows / 2) / (cfg.rows / 2 / math.tan(math.radians(29)))
    return cfg.mount.z / v


def test_the_floor_is_where_the_rows_meet_it(plant):
    p = plant(Terrain())
    p.reset(at(-3.0))
    picture = DepthCamera(p, CLEAN).take()
    for row in (75, 90, 119):
        assert picture[row, 53] == pytest.approx(level_ground_row(CLEAN, row), rel=1e-4)


def test_a_level_ramp_foot_raises_the_floor(plant):
    """On the 15 % slope the same row meets the ground nearer: z = h / (v + 0.15) past the foot."""
    p = plant(Terrain((ramp(x=0.0, up=2.4, height=0.36),)))
    p.reset(at(-0.4))
    picture = DepthCamera(p, CLEAN).take()
    camera = -0.4 - float(p.params.lr) + CLEAN.mount.x
    row = 70
    v = (row + 0.5 - 60) / (60 / math.tan(math.radians(29)))
    expected = (CLEAN.mount.z + 0.15 * (0.0 - camera)) / (v + 0.15)
    assert picture[row, 53] == pytest.approx(expected, rel=1e-3)


def test_a_camera_bolted_on_crooked_moves_the_floor(plant):
    p = plant(Terrain())
    p.reset(at(-3.0))
    tilted = DepthCamera(p, replace(CLEAN, pitch_error=math.radians(-3))).take()
    row = 90
    down = math.atan((row + 0.5 - 60) / (60 / math.tan(math.radians(29)))) + math.radians(3)
    assert tilted[row, 53] == pytest.approx(CLEAN.mount.z / math.sin(down) * math.cos(down - math.radians(3)), rel=1e-3)


def test_noise_grows_as_a_stereo_pair_does(plant):
    p = plant(Terrain((), TerrainConfig(wall_height=3.0)))
    p.reset(at(-3.0))
    noisy, clean = DepthCamera(p, replace(CLEAN, subpixel=0.08), seed=1), DepthCamera(p, CLEAN).take()
    pictures = np.array([noisy.take() for _ in range(60)])
    focal = 212 / math.tan(math.radians(43.5))
    seen = (clean > 0) & (pictures > 0).all(0)
    sigma, expected = pictures.std(0)[seen], 0.08 * clean[seen] ** 2 / (focal * 0.050)
    for near, far in ((0.3, 0.8), (1.5, 2.5), (3.0, 5.0)):
        band = (clean[seen] > near) & (clean[seen] < far)
        assert band.sum() > 200
        assert np.median(sigma[band] / expected[band]) == pytest.approx(1.0, abs=0.06)


def test_pictures_arrive_late_and_at_their_rate(plant):
    p = plant(Terrain())
    p.reset(at(-3.0))
    camera = DepthCamera(p, CLEAN)
    arrived = {}
    for k in range(80):
        now = k * 0.025
        picture = camera.step(now)
        if picture is not None:
            arrived.setdefault(picture.stamp, now)
        elif now >= 0.075:
            pytest.fail('no picture 75 ms after the first was taken')
    late = [b - a for a, b in arrived.items()]
    assert min(late) >= 0.07 - 1e-9 and max(late) < 0.07 + 0.025 + 1e-9
    assert len(arrived) == pytest.approx(2.0 * 15, abs=2)


def test_nothing_beyond_its_reach_or_too_near(plant):
    p = plant(Terrain())
    p.reset(at(-3.0))
    picture = DepthCamera(p, replace(CLEAN, min_z=0.5, max_z=2.0)).take()
    seen = picture[picture > 0]
    assert seen.size > 500 and seen.min() >= 0.5 and seen.max() <= 2.0


def test_a_flat_simulator_has_no_camera(plant):
    with pytest.raises(ValueError):
        DepthCamera(plant(None))


@pytest.mark.parametrize('grade', [0.08, 0.15, 0.25])
def test_noisy_pictures_of_a_ramp_are_never_called_a_wall(plant, grade):
    r = ramp(x=-3.0, up=0.18 / grade, top=0.6, down=0.18 / grade, height=0.18)
    p = plant(Terrain((r,)))
    camera, lidar_x = DepthCamera(p, seed=4), p.calibration.lidar_offset_x
    far = []
    for x in np.linspace(-4.2, -3.0 + min(r.length, 4.4), 25):
        p.reset(at(x))
        for _ in range(4):
            picture = camera.take()
            view = ground_view(DepthPicture(0.0, picture, camera.cfg.hfov, camera.cfg.vfov, CameraMount()), lidar_x)
            middle = np.abs(view.angles) < math.radians(6)      # further out, the track's own walls come into reach
            assert np.all(np.isinf(view.obstacle[middle])), f'at {x:.2f}'
            far.append(view.free[middle].min())
    assert np.median(far) > 1.4


def test_a_car_on_the_ramp_is_called_one(plant):
    """Its tail, from the foot of the ramp and from half way up, in every one of 40 noisy pictures."""
    r = ramp(x=0.0, up=2.4, top=0.6, down=2.4, height=0.36)
    p = plant(Terrain((r,)), cars=2)
    camera, lidar_x = DepthCamera(p, seed=4), p.calibration.lidar_offset_x
    for x in (-0.5, 0.6):
        p.reset(np.array([[x, Y, 0.0], [x + 1.6, Y, 0.0]]))
        cal = p.calibration
        gap = 1.6 + cal.physical_wheelbase / 2 - cal.body_length / 2 - lidar_x
        for _ in range(20):
            view = ground_view(DepthPicture(0.0, camera.take(), camera.cfg.hfov, camera.cfg.vfov, CameraMount()), lidar_x)
            k = int(np.argmin(np.abs(view.angles)))
            assert view.obstacle[k] == pytest.approx(gap, abs=0.20)
