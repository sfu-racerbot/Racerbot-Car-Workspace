"""lidar_wall_offset.py finds the wall offset that real scans were taken with.

Oracle: a synthetic run in a room whose wall faces are on known cell edges. Its
"real" scans are cast with a known offset (0.021 m) by the exact caster, whose
offset geometry tests/test_exact_lidar.py checks against the closed form; the fit
must recover it. Runner: the tool-suite command in CLAUDE.md.
"""
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_gap  # noqa: F401,E402  (bootstraps the gym path)
import lidar_wall_offset as lwo  # noqa: E402
from sim_fidelity import exact_lidar  # noqa: E402

RES = 0.05
WALL = 1.0             # m: a 2 m room, so side beams fall between 0.3 and 2.5 m
TRUE_OFFSET = 0.021    # m


@pytest.fixture
def run_and_map(tmp_path):
    cells = int(round(2 * WALL / RES)) + 4
    free = np.zeros((cells, cells), dtype=bool)
    free[2:-2, 2:-2] = True
    origin = -WALL - 2 * RES
    Image.fromarray((free[::-1] * 255).astype(np.uint8)).save(tmp_path / 'room.png')
    (tmp_path / 'room_map.yaml').write_text(
        f'image: room.png\nresolution: {RES}\norigin: [{origin}, {origin}, 0.0]\n'
        'negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n')
    n, fov = 1081, math.radians(270.0)
    amin, inc = -fov / 2, fov / (n - 1)
    rng = np.random.default_rng(3)
    poses, scans, stamps = [], [], []
    for k in range(60):
        x, y, yaw = rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), rng.uniform(-math.pi, math.pi)
        lx, ly = x + lwo.LASER_X * math.cos(yaw), y + lwo.LASER_X * math.sin(yaw)
        scans.append(exact_lidar.wall_scan(np.array([lx, ly, yaw]), amin, inc, n, free, origin, origin,
                                           1.0, 0.0, RES, 30.0, TRUE_OFFSET))
        poses.append((0.1 * k, x, y, yaw))
        stamps.append(0.1 * k)
    run = tmp_path / 'run'
    (run / 'analysis').mkdir(parents=True)
    np.savez(run / 'analysis' / 'slam.npz', map_meta=np.array([RES, origin, origin]),
             slam_pose=np.array(poses))
    np.savez(run / 'analysis' / 'run.npz', scan_meta=np.array([amin, inc, 0.02, 30.0]),
             scan_t=np.array(stamps), scan=np.array(scans, dtype=np.float32))
    return str(tmp_path / 'room'), str(run)


def test_the_fit_recovers_the_offset_the_scans_were_taken_with(run_and_map):
    prefix, run = run_and_map
    residuals = lwo.Residuals(prefix, [run])
    assert residuals(0.0).size > 1000                          # non-vacuous
    assert np.median(residuals(0.0)) > 0.015                   # read long at the cell edges
    assert lwo.fit(residuals) == pytest.approx(TRUE_OFFSET, abs=5e-4)   # 0.5 mm: float32 scans


def test_a_run_in_another_frame_is_refused(run_and_map, tmp_path):
    prefix, run = run_and_map
    slam = dict(np.load(Path(run) / 'analysis' / 'slam.npz'))
    slam['map_meta'] = slam['map_meta'] + np.array([0.0, 0.01, 0.0])   # origin 1 cm off
    np.savez(Path(run) / 'analysis' / 'slam.npz', **slam)
    with pytest.raises(ValueError, match="not this map's frame"):
        lwo.Residuals(prefix, [run])


def test_write_records_the_offset_and_its_source_in_the_catalog(run_and_map, tmp_path):
    import yaml
    prefix, _run = run_and_map
    (tmp_path / 'catalog.yaml').write_text(yaml.safe_dump({'room': {'lap_length_m': 1.0}}))
    lwo.write(prefix, 0.02134, 'test source')
    entry = yaml.safe_load((tmp_path / 'catalog.yaml').read_text())['room']
    assert entry == {'lap_length_m': 1.0, 'lidar_wall_offset_m': 0.0213,
                     'lidar_wall_offset_source': 'test source'}
    assert exact_lidar.map_wall_offset(prefix) == 0.0213       # what the simulators then read
