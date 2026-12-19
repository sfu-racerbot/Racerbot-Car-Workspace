"""contact_stop: a car cannot drive into a wall or another car (sim_fidelity/plant.py).

Oracle: the wall faces of a room whose walls sit on known cell edges (x = +2 m),
and the real chassis corners computed here from the pose and the calibrated
body size; for two cars, gym's own separating-axis test on those corners. None
of it comes from the contact code under test.
"""
from dataclasses import replace
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_gap  # noqa: F401,E402  (bootstraps the gym and workspace packages onto the path)
from sim_fidelity import PROFILES
from racerbot_sim import tracks

WALL = 2.0
RES = 0.05


@pytest.fixture
def room(tmp_path):
    cells = int(round(2 * WALL / RES)) + 2
    pixels = np.zeros((cells, cells), dtype=np.uint8)
    pixels[1:-1, 1:-1] = 255
    Image.fromarray(pixels).save(tmp_path / 'room.png')
    origin = -WALL - RES
    (tmp_path / 'room_map.yaml').write_text(
        f'image: room.png\nresolution: {RES}\norigin: [{origin}, {origin}, 0]\n'
        'negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n')
    line = tracks.rounded_rectangle_centerline(1.0, 1.0, 0.5)
    np.savetxt(tmp_path / 'room_centerline.csv', line, delimiter=',', header='x_m,y_m', comments='')
    return str(tmp_path / 'room')


def build(room, profile, agents):
    import gymnasium as gym
    from f1tenth_gym.envs.dynamic_models import DynamicModel
    from f1tenth_gym.envs.env_config import EnvConfig, ObservationConfig, SimulationConfig
    from f1tenth_gym.envs.integrators import IntegratorType
    from f1tenth_gym.envs.observation import ObservationType
    from sim_fidelity import FidelityPlant, calibration_for_car
    from sim_fidelity.plant import env_components

    calibration = calibration_for_car('rb2')
    components = env_components(profile, calibration)
    config = EnvConfig(seed=1, map_name=room, num_agents=agents,
                       simulation_config=SimulationConfig(timestep=0.025, integrator_timestep=0.005,
                                                          integrator=IntegratorType.RK4,
                                                          dynamics_model=DynamicModel.ST),
                       observation_config=ObservationConfig(type=ObservationType.DIRECT),
                       render_enabled=False, **components)
    env = gym.make('f1tenth_gym:f1tenth-v0', config=config, render_mode=None)
    return env, FidelityPlant(env, profile, agents, 1, 0.025, calibration)


def corners(plant, index):
    """Real chassis corners from the pose, the calibrated body size and gym's frame offset."""
    sim = plant.env.unwrapped.sim
    x, y, yaw = (float(v) for v in sim._collision_pose_from_base(sim.state.poses[index]))
    half_l = plant.calibration.body_length / 2
    half_w = plant.calibration.body_width / 2
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([(x + c * u - s * v, y + s * u + c * v)
                     for u, v in ((half_l, half_w), (half_l, -half_w),
                                  (-half_l, -half_w), (-half_l, half_w))])


STOP = replace(PROFILES['plant'], contact_stop=True)


def test_profiles(room):
    # Off in this harness's profiles (see FidelityProfile); racerbot_sim's bridge turns it on.
    assert not any(p.contact_stop for p in PROFILES.values())
    with pytest.raises(ValueError, match='contact_stop needs body_collisions'):
        build(room, replace(STOP, body_collisions=False), 1)


def drive_at_wall(room, profile, ticks=200, speed=2.5):
    env, plant = build(room, profile, 1)
    try:
        plant.reset(np.array([[0.0, 0.0, 0.0]]))
        front, speeds, flags, scan_error = [], [], [], []
        sim = plant.env.unwrapped.sim
        for _ in range(ticks):
            obs, *_ = plant.step([(0.0, speed)])
            front.append(corners(plant, 0)[:, 0].max())
            speeds.append(float(plant.truth(0)[3]))
            flags.append(bool(obs['agent_0']['collision']))
            # Beams 60 deg either side of ahead, which reach the east wall (the straight-ahead
            # ones end inside the 5 cm minimum range here), against a noise-free cast from the
            # pose the car is actually at.
            lidar = sim._lidar_pose_from_base(sim.state.poses[0])
            here = sim.scan_sims[0].scan(lidar, rng=None)
            scan = np.asarray(obs['agent_0']['scan'], dtype=float)
            beams = np.r_[296:303, 778:785]          # -60 deg and +60 deg, 0.25 deg beams
            scan_error.append(abs(np.median(scan[beams]) - np.median(here[beams])))
        plant.scan_error = np.array(scan_error)
        backed = []
        for _ in range(40):
            plant.step([(0.0, -1.0)])
            backed.append(corners(plant, 0)[:, 0].max())
        return np.array(front), np.array(speeds), flags, np.array(backed), plant
    finally:
        env.close()


def test_a_car_driven_at_a_wall_stops_at_it_and_can_back_away(room):
    front, speeds, flags, backed, plant = drive_at_wall(room, STOP)
    # It reaches the wall: the bumper ends within one tick's travel of the face.
    assert front.max() > WALL - 2.5 * 0.025 * 1.5
    # And never goes into it (float32 poses: 1 um).
    assert front.max() <= WALL + 1e-6
    # Stopped there, and the contact is reported.
    first = int(np.argmax(front > WALL - 0.1))
    assert speeds[-1] == 0.0
    assert flags[-1] and any(flags[first:])
    assert plant.contact_stops > 0
    assert plant.report()['contact_stops'] == plant.contact_stops
    # Every scan, the stopped ticks included, is cast from where the car really is: 1 cm
    # range noise over 14 beams gave up to 2.4 cm in 200 ticks, and a scan left over from
    # the undone move is 5 cm off at the contact.
    assert plant.scan_error.max() < 0.04
    # Reversing works.
    assert backed[-1] < front[-1] - 0.05


def test_a_lidar_wall_offset_does_not_move_where_the_car_stops(room):
    """The offset moves what the LiDAR sees, not the walls a car hits: it still stops at x = 2."""
    import yaml
    (Path(room).parent / 'catalog.yaml').write_text(yaml.safe_dump({'room': {'lidar_wall_offset_m': 0.04}}))
    front, speeds, *_ = drive_at_wall(room, STOP)
    assert WALL - 2.5 * 0.025 * 1.5 < front.max() <= WALL + 1e-6
    assert speeds[-1] == 0.0


def test_without_contact_stop_the_car_drives_through(room):
    """The behaviour contact_stop replaces: the chassis ends up inside the wall."""
    front, *_ = drive_at_wall(room, PROFILES['plant'])
    assert front.max() > WALL + 0.1


def test_a_car_driven_into_a_parked_car_never_overlaps_it(room):
    from f1tenth_gym.envs.collision_models import collision

    env, plant = build(room, STOP, 2)
    try:
        plant.reset(np.array([[-1.5, 0.0, 0.0], [0.5, 0.05, 0.2]]))
        parked = corners(plant, 1).copy()
        touched = False
        for _ in range(160):
            obs, *_ = plant.step([(0.0, 2.0), (0.0, 0.0)])
            assert not collision(corners(plant, 0), corners(plant, 1))
            touched |= bool(obs['agent_0']['collision'])
        gap = corners(plant, 1)[:, 0].min() - corners(plant, 0)[:, 0].max()
        assert touched
        assert gap < 0.1                       # it got there
        assert float(plant.truth(0)[3]) == 0.0
        # The parked car is not shoved: stopping is all this models.
        np.testing.assert_allclose(corners(plant, 1), parked, atol=1e-5)
    finally:
        env.close()
