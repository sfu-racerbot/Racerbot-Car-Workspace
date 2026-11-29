"""Calibrated physics reports wall contact from the plant's own contact walls."""
import math
from pathlib import Path
import shutil

import numpy as np
import pytest

from racerbot_sim import sim_bridge, tracks

ROOT = Path(__file__).resolve().parents[3]
TRACK = 'car2_course_2026_11_06a_scans'


def _require_gym():
    sim_bridge.add_sim_python_path()
    try:
        import f1tenth_gym  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name != 'f1tenth_gym':
            raise
        pytest.skip('needs the gym checkout at .sim/ (docs/ros-simulator.md)')


def _padded_body_on_beam_map(bridge, x, y, yaw):
    cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
    samples = bridge._body_samples
    xs = x + samples[:, 0] * cos_yaw - samples[:, 1] * sin_yaw
    ys = y + samples[:, 0] * sin_yaw + samples[:, 1] * cos_yaw
    return bool(bridge.occupied(xs, ys).any())


def test_calibrated_bridge_reports_a_wall_only_in_the_contact_map(tmp_path):
    _require_gym()
    from PIL import Image
    for path in (ROOT / 'tools/f1tenth_sim/maps').glob(TRACK + '*'):
        shutil.copy(path, tmp_path)
    bridge = sim_bridge.SimBridge(sim_bridge.SimConfig(
        track_path=str(tracks.resolve(TRACK, tmp_path)),
        centerline=tracks.load_centerline(tmp_path, TRACK),
        car='rb2', physics='calibrated', odom_speed_noise_std=0.0))
    try:
        assert not bridge.body_contact(0)  # Starts on the centreline, clear of every wall.
        beams = np.array(Image.open(tmp_path / f'{TRACK}.png').convert('L'))[::-1] <= 128
        assert np.array_equal(beams, bridge._occupancy <= 128)  # Gym lays the map bottom row first.
        walls = np.array(Image.open(tmp_path / f'{TRACK}_contact.png').convert('L'))[::-1] <= 128
        resolution, (origin_x, origin_y) = bridge._map_resolution, bridge._map_origin
        pose = None
        for row, col in zip(*np.nonzero(walls & ~beams)):
            x, y = origin_x + (col + 0.5) * resolution, origin_y + (row + 0.5) * resolution
            if not _padded_body_on_beam_map(bridge, x, y, 0.0):
                pose = (x, y, 0.0)
                break
        assert pose is not None, 'the contact map closes no gap wider than the padded body'
        bridge.reset([list(pose)])
        assert bridge.body_contact(0), pose
    finally:
        bridge.close()


def test_calibrated_bridge_stops_a_car_at_a_wall_instead_of_driving_through(tmp_path):
    """contact_stop, which the bridge turns on: the real chassis never enters the wall.

    Oracle: a room whose east wall face is on a cell edge at x = +2 m, and the
    chassis front computed here from the true pose and the calibrated body.
    """
    _require_gym()
    from PIL import Image
    wall, res = 2.0, 0.05
    cells = int(round(2 * wall / res)) + 2
    pixels = np.zeros((cells, cells), dtype=np.uint8)
    pixels[1:-1, 1:-1] = 255
    Image.fromarray(pixels).save(tmp_path / 'room.png')
    (tmp_path / 'room_map.yaml').write_text(
        f'image: room.png\nresolution: {res}\norigin: [{-wall - res}, {-wall - res}, 0]\n'
        'negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n')
    line = tracks.rounded_rectangle_centerline(1.0, 1.0, 0.5)
    np.savetxt(tmp_path / 'room_centerline.csv', line, delimiter=',', header='x_m,y_m', comments='')
    bridge = sim_bridge.SimBridge(sim_bridge.SimConfig(
        track_path=str(tmp_path / 'room'), centerline=line, car='rb2', physics='calibrated'))
    try:
        assert bridge.plant.profile.contact_stop
        bridge.reset([[0.0, 0.0, 0.0]])
        sim = bridge.env.unwrapped.sim
        half_length = bridge.plant.calibration.body_length / 2
        fronts, contact = [], []
        for _ in range(200):
            bridge.step(0.0, 2.5)
            x, _y, yaw = (float(v) for v in sim._collision_pose_from_base(sim.state.poses[0]))
            fronts.append(x + half_length * math.cos(yaw))
            contact.append(bridge.body_contact(0))
        assert max(fronts) > wall - 0.1           # it got to the wall
        assert max(fronts) <= wall + 1e-6         # and never into it (float32 poses)
        assert bridge.agent_state(0).speed == 0.0
        # The status counters read body_contact: held against the wall, the car is in contact.
        assert contact[-1] and sum(contact) > 50
    finally:
        bridge.close()
