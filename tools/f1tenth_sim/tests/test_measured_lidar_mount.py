"""A wall with a known position checks actual scans, not two copies of the transform."""
from dataclasses import replace
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_gap
from racerbot_sim import tracks
from racerbot_sim.sim_bridge import SimBridge, SimConfig


@pytest.fixture
def room(tmp_path):
    # East and north walls both start at +2.00 m. No obstacles in between.
    pixels = np.zeros((401, 401), dtype=np.uint8)
    pixels[1:-1, 1:-1] = 255
    Image.fromarray(pixels).save(tmp_path / 'room.png')
    (tmp_path / 'room_map.yaml').write_text(
        'image: room.png\nresolution: 0.01\norigin: [-2, -2, 0]\n'
        'negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n')
    line = tracks.rounded_rectangle_centerline(1.0, 1.0, 0.5)
    np.savetxt(tmp_path / 'room_centerline.csv', line, delimiter=',', header='x_m,y_m', comments='')
    return str(tmp_path / 'room'), line


# Gym's ST state is the CoG, lr ahead of the rear axle (simulator._build_scan_cache). The scanner
# sits lidar_offset_x ahead of the rear axle on the car (calibration provenance; car 2 measured
# 0.265 m on 2026-11-23), so the scan must come from there, not lidar_offset_x ahead of the CoG.
@pytest.mark.parametrize('car_id', ['rb1', 'rb2'])
@pytest.mark.parametrize('backend', ['levine', 'bridge'])
@pytest.mark.parametrize('options', [{}, {'measured_lidar_mount': True}, {'measured_lidar_mount': False}])
def test_forward_beam_from_rear_axle_at_room_origin(room, backend, options, car_id):
    path, line = room
    if backend == 'levine':
        car = eval_gap.make_plant(path, 12347, car_id=car_id, **options)
    else:
        car = SimBridge(SimConfig(path, line, seed=12347, car=car_id, **options))
    # Only the bridge keeps the old origin, and only when asked to (measured_lidar_mount=False).
    legacy = backend == 'bridge' and options.get('measured_lidar_mount') is False
    try:
        for yaw in (0.0, math.pi / 2):
            # Put the rear axle at (0, 0), independently of the caster: the levine plant's
            # pose is the CG, lr ahead of the axle (the calibration's lr); the bridge's stock car keeps 0.18.
            lr = car.calibration.lr if backend == 'levine' else 0.18
            if backend == 'levine':
                # Closed form: wall at 2.00 m, scanner lidar_offset_x ahead of the rear axle.
                expected = 2.00 - car.calibration.lidar_offset_x
            else:
                # Closed form: the bridge's 0.26 m TF ahead of the rear axle, or (legacy) of the CoG.
                expected = 2.00 - 0.26 - (lr if legacy else 0.0)
            car.reset(np.array([[lr * math.cos(yaw), lr * math.sin(yaw), yaw]]))
            if backend == 'levine':
                car.step([(0., 0.)])  # allow the delayed scan to arrive
                obs, *_ = car.step([(0., 0.)])
                scan = obs['agent_0']['scan']
            else:
                scan = car.ego_scan()
                # ROS keeps +0.26 m from odom's base_link to laser in both modes.
                odom = car.odometry(0)
                xy = np.array([odom.x, odom.y])
                expected_base = 0.18 if legacy else 0.0
                assert xy == pytest.approx(expected_base * np.array([math.cos(yaw), math.sin(yaw)]),
                                           abs=1e-6)  # m
            mid = len(scan) // 2
            # Five near-normal beams, 1 cm cells and 1 cm range noise.
            assert np.median(scan[mid-2:mid+3]) == pytest.approx(expected, abs=0.035)  # m
    finally:
        car.close()


def test_measured_origin_uses_active_rear_axle_distance_not_half_wheelbase(room):
    path, _ = room
    cal = replace(eval_gap.calibration_for_car('rb2'), car_id='rb2', cog_front_fraction=0.1)
    plant = eval_gap.make_plant(path, 12347, calibration=cal)
    try:
        # Rear axle at zero, CoG lr forward; with lf/L = 0.1 the scanner is *behind* the CoG.
        lr = cal.lr
        assert lr > cal.lidar_offset_x
        plant.reset(np.array([[lr, 0., 0.]]))
        plant.step([(0., 0.)])
        obs, *_ = plant.step([(0., 0.)])
        scan = obs['agent_0']['scan']
        assert scan[len(scan) // 2] == pytest.approx(2.00 - cal.lidar_offset_x, abs=0.035)  # m
    finally:
        plant.close()


def test_other_state_conventions_are_not_silently_translated():
    from f1tenth_gym.envs.dynamic_models import DynamicModel
    from f1tenth_gym.envs.lidar import LiDARConfig
    from racerbot_sim.lidar_geometry import measured_st_lidar

    with pytest.raises(ValueError, match='requires the ST state frame'):
        measured_st_lidar(LiDARConfig(), car_id='rb2', model=DynamicModel.KS, lr=0.18)


def test_explicit_profile_must_match_the_supplied_calibration(room):
    path, _ = room
    with pytest.raises(ValueError, match="must match the calibration"):
        eval_gap.make_plant(path, 1, calibration=eval_gap.calibration_for_car('rb2'),
                            car_id='rb1', measured_lidar_mount=True)
