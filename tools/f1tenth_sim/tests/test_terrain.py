"""Ramps in the simulator (sim_fidelity/terrain.py).

Oracles: plane geometry and Newton's laws worked out in each test for the 1.2 m long, 18 cm high test ramp, a brute-force
march for the ray caster, and the flat simulator itself.
"""
from pathlib import Path
import math
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_gap  # noqa: E402,F401  (bootstraps gym and the import paths)
from ramp_support.geometry import Ramp, as_array, heights  # noqa: E402
from sim_fidelity import calibration_for_car  # noqa: E402
from sim_fidelity import terrain as T  # noqa: E402
from sim_fidelity.plant import PROFILES, FidelityPlant, env_components  # noqa: E402
from sim_fidelity.sensing import TiltImu  # noqa: E402

G = 9.81
SLOPE = math.atan(0.15)
Y = -5.5                    # asb_10000's bottom straight: y = -5.5, driven towards +x, 1.5 m wide


def ramp(x=2.5, up=1.2, top=1.0, down=1.2, height=0.18):
    return Ramp(x=x, y=Y, yaw=0.0, up=up, top=top, down=down, height=height, width=2.0)


def make(terrain, cars=1, seed=3):
    cal, profile = calibration_for_car(), PROFILES['car']
    parts = env_components(profile, cal)
    config = eval_gap.EnvConfig(
        seed=seed, map_name=eval_gap.track_path('asb_10000'), params=parts['params'], num_agents=cars,
        control_config=parts['control_config'],
        simulation_config=eval_gap.SimulationConfig(timestep=0.025, integrator_timestep=0.005,
                                                    integrator=eval_gap.IntegratorType.RK4,
                                                    dynamics_model=eval_gap.DynamicModel.ST, max_laps=9),
        observation_config=eval_gap.ObservationConfig(type=eval_gap.ObservationType.DIRECT),
        lidar_config=parts['lidar_config'], collision_check=parts['collision_check'], render_enabled=False)
    env = eval_gap.gym.make('f1tenth_gym:f1tenth-v0', config=config, render_mode=None)
    return FidelityPlant(env, profile, cars, seed, 0.025, cal, terrain=terrain)


@pytest.fixture
def plant(request):
    made = []

    def build(terrain, **kw):
        made.append(make(terrain, **kw))
        return made[-1]
    yield build
    for p in made:
        p.close()


def at(x, yaw=0.0):
    return np.array([[x, Y, yaw]])


def forward_beams(p):
    lidar = p.env.unwrapped.sim.scan_sims[0]
    a = lidar.angle_min + np.arange(lidar.num_beams) * lidar.get_increment()
    return a, np.column_stack((np.cos(a), np.sin(a), np.zeros(a.size)))


# --- nothing changes on the flat --------------------------------------------------------------------------------------

def test_a_terrain_without_ramps_drives_like_the_flat_simulator(plant):
    """Rolling start: from a standstill gym's own gains make the flat car's first tick five times weaker."""
    flat, level = plant(None), plant(T.Terrain())
    for p in (flat, level):
        p.reset(at(-3.0), speeds=[2.0])
    for k in range(160):
        command = [(0.12 * math.sin(k * 0.05), 2.5 if k < 100 else 0.0)]
        flat.step(command)
        level.step(command)
        if k == 110:
            np.testing.assert_allclose(level.truth(0)[:6], flat.truth(0)[:6], atol=1e-6)
    a, b = flat.truth(0), level.truth(0)
    assert a[0] > 2.0                                   # it did drive
    assert np.hypot(*(a[:2] - b[:2])) < 0.03            # flat creeps out the last centimetres, terrain holds


def test_level_beams_match_gyms_own(plant):
    p = plant(T.Terrain())
    p.reset(at(-3.0, yaw=0.1))
    _, beams = forward_beams(p)
    mine, kinds = p.cast_from(0, p.calibration.lidar_offset_x, 0.11, beams, 25.0)
    simulator = p.env.unwrapped.sim
    gyms = simulator.scan_sims[0].scan(simulator._lidar_pose_from_base(simulator.state.poses[0]), rng=None)
    assert np.all(kinds == T.HIT_WALL)
    # gym rounds each beam's angle to 2000 a turn (3 mrad) and both step through 5 cm cells
    assert np.percentile(np.abs(mine - gyms), 95) < 0.05
    assert abs(np.median(mine - gyms)) < 0.005


def test_level_walls_are_the_exact_flat_lidars_own(plant):
    """With and without a measured wall offset: the same beams the flat simulator casts, not half a cell longer."""
    from sim_fidelity.exact_lidar import wall_scan
    p = plant(T.Terrain())
    p.reset(at(-3.0, yaw=0.1))
    simulator = p.env.unwrapped.sim
    field = simulator.scan_sims[0]
    angles = field.angle_min + np.arange(field.num_beams) * field.angle_increment
    beams = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(angles.size)))
    free = np.ascontiguousarray(np.asarray(field.map_img) > 0)
    for offset in (0.0, 0.02):
        field.wall_offset = offset
        flat = wall_scan(np.asarray(simulator._lidar_pose_from_base(simulator.state.poses[0]), dtype=float),
                         float(field.angle_min), float(field.angle_increment), field.num_beams, free, field.orig_x,
                         field.orig_y, field.orig_c, field.orig_s, field.map_resolution, 25.0, offset)
        mine, kinds = p.cast_from(0, p.calibration.lidar_offset_x, 0.11, beams, 25.0)
        assert np.all(kinds == T.HIT_WALL)
        np.testing.assert_allclose(mine, flat, atol=1e-3)     # 1 mm


# --- what the LiDAR meets ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize('height', [0.11, 0.14])
def test_a_level_beam_meets_the_ramp_where_it_is_as_high_as_the_lidar(plant, height):
    p = plant(T.Terrain((ramp(),), T.TerrainConfig(lidar_height=height)))
    p.reset(at(0.0))
    a, beams = forward_beams(p)
    ranges, kinds = p.cast_from(0, p.calibration.lidar_offset_x, height, beams, 25.0)
    ahead = np.argmin(np.abs(a))
    sensor = p.truth(0)[0] - float(p.params.lr) + p.calibration.lidar_offset_x
    assert kinds[ahead] == T.HIT_GROUND
    assert ranges[ahead] == pytest.approx(2.5 + height / 0.15 - sensor, abs=1e-3)     # 73 or 93 cm past the foot
    scan = p.step([(0.0, 0.0)])[0]['agent_0']['scan']                                  # and that is what the drivers get
    assert np.median(np.abs(scan - ranges)) < 0.03
    assert scan[ahead] == pytest.approx(ranges[ahead], abs=0.1)


def test_a_ramp_lower_than_the_lidar_is_invisible_from_the_flat(plant):
    p = plant(T.Terrain((ramp(height=0.10),)))
    p.reset(at(0.0))
    _, beams = forward_beams(p)
    _, kinds = p.cast_from(0, p.calibration.lidar_offset_x, 0.11, beams, 25.0)
    assert np.all(kinds == T.HIT_WALL)


def test_coming_down_the_floor_beyond_reads_as_a_wall(plant):
    """Nose down on the slope, the beam runs parallel to it 11 cm up and meets the level floor past the foot."""
    p = plant(T.Terrain((ramp(x=-3.0, up=2.4, top=0.0, down=2.4, height=0.36),)))
    x = -3.0 + 2.4 + 1.0
    p.reset(at(x))
    a, beams = forward_beams(p)
    ranges, kinds = p.cast_from(0, p.calibration.lidar_offset_x, 0.11, beams, 25.0)
    car = p.terrain_cars[0]
    assert car.nose_up == pytest.approx(-SLOPE, abs=1e-6)
    origin, R = T.sensor_origin(car, x - float(p.params.lr), Y, 0.0, p.calibration.lidar_offset_x, 0.11)
    ahead = np.argmin(np.abs(a))
    assert kinds[ahead] == T.HIT_GROUND
    assert ranges[ahead] == pytest.approx(origin[2] / math.sin(SLOPE), rel=0.01)


def test_beams_pass_over_the_walls_once_they_are_higher(plant):
    """Climbing at 15 %, a beam 11 cm up clears a 30 cm wall on level ground once it has risen 19 cm more than the ground."""
    p = plant(T.Terrain((ramp(up=1.2, top=0.0, down=1.2),), T.TerrainConfig(wall_height=0.30)))
    p.reset(at(2.5 + 0.35))
    _, beams = forward_beams(p)
    _, low = p.cast_from(0, p.calibration.lidar_offset_x, 0.11, beams, 25.0)
    assert np.any(low == T.HIT_NONE)                     # ahead: over everything
    tall = plant(T.Terrain((ramp(up=1.2, top=0.0, down=1.2),), T.TerrainConfig(wall_height=3.0)))
    tall.reset(at(2.5 + 0.35))
    _, high = tall.cast_from(0, tall.calibration.lidar_offset_x, 0.11, beams, 25.0)
    assert np.all(high == T.HIT_WALL)


def test_another_car_on_the_ramp_is_seen_as_a_car_and_only_below_its_roof(plant):
    p = plant(T.Terrain((ramp(up=2.4, top=1.0, down=1.2, height=0.36),)), cars=2)
    p.reset(np.array([[2.5 + 0.6, Y, 0.0], [2.5 + 1.9, Y, 0.0]]))
    a, beams = forward_beams(p)
    ahead = np.argmin(np.abs(a))
    ranges, kinds = p.cast_from(0, p.calibration.lidar_offset_x, 0.11, beams, 25.0)
    cal = p.calibration
    centre = -float(p.params.lr) + cal.physical_wheelbase / 2
    gap = (1.3 + centre - cal.body_length / 2 * math.cos(SLOPE)) - (-float(p.params.lr) + cal.lidar_offset_x)
    assert kinds[ahead] == T.HIT_CAR
    assert ranges[ahead] == pytest.approx(gap / math.cos(SLOPE), abs=0.02)
    _, above = p.cast_from(0, cal.lidar_offset_x, 0.25, beams, 25.0)
    assert above[ahead] != T.HIT_CAR


@pytest.mark.parametrize('stand', [2.0, 4.7])
def test_caster_against_a_fine_march(stand):
    """Random rays from on a ramp and from beyond it, over two ramps between walls: the exact caster against stepping 1 mm at a time."""
    rng = np.random.default_rng(5)
    ramps = [ramp(x=1.0), Ramp(x=5.0, y=Y + 0.3, yaw=2.5, up=0.8, top=0.3, down=1.6, height=0.2, width=1.4)]
    rows, res = 120, 0.05
    free = np.full((rows, 200), 1.0)
    free[:3] = free[-3:] = 0.0
    free[:, :3] = free[:, -3:] = 0.0
    free[40:48, 90:96] = 0.0
    free[70:74, 60:66] = 0.0           # a post standing on the first ramp's top
    from scipy.ndimage import distance_transform_edt
    walls = distance_transform_edt(free) * res
    info = (0.0, Y - 3.0, 1.0, 0.0, float(rows), 200.0, res)
    origin = np.array([stand, Y - 0.2, float(heights(ramps, stand, Y - 0.2)) + 0.12])
    d = rng.normal(size=(300, 3)) * [1.0, 1.0, 0.15]
    d /= np.linalg.norm(d, axis=1)[:, None]
    ranges, kinds = T.cast(origin, d, as_array(ramps), 0.30, walls, info, 1e-4, 12.0, np.zeros((0, 15)))
    t = np.arange(0.001, 12.0, 0.001)
    checked = 0
    for i in range(len(d)):
        p = origin + t[:, None] * d[i]
        ground = heights(ramps, p[:, 0], p[:, 1])
        col, row = np.floor(p[:, 0] / res).astype(int), np.floor((p[:, 1] - Y + 3.0) / res).astype(int)
        inside = (col >= 0) & (row >= 0) & (col < 200) & (row < rows)
        solid = np.zeros(len(t), bool)
        solid[inside] = (free[row[inside], col[inside]] == 0) & (p[inside, 2] <= ground[inside] + 0.30)
        hit = np.nonzero((p[:, 2] <= ground) | solid)[0]
        gone = np.nonzero(~inside)[0]
        first = hit[0] if hit.size else len(t)
        if gone.size and gone[0] < first or first == len(t):
            continue
        checked += 1
        assert kinds[i] in (T.HIT_WALL, T.HIT_GROUND)
        # a wall cell is entered up to one cell early or late by the distance field; the ground is exact
        assert abs(ranges[i] - t[first]) < (0.005 if not solid[first] and kinds[i] == T.HIT_GROUND else 1.5 * res)
    assert checked > 150


# --- the car -----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('x, nose', [(0.0, 0.0), (2.5 + 0.7, SLOPE), (2.5 + 1.7, 0.0), (2.5 + 2.9, -SLOPE)])
def test_a_car_stands_at_the_slope_under_it(plant, x, nose):
    p = plant(T.Terrain((ramp(),)))
    p.reset(at(x))
    assert p.terrain_cars[0].nose_up == pytest.approx(nose, abs=1e-6)
    for _ in range(40):
        p.step([(0.0, 0.0)])
    assert p.terrain_cars[0].nose_up == pytest.approx(nose, abs=1e-3)
    assert abs(p.truth(0)[0] - x) < 0.01                 # commanded zero, it stays put on the slope


def test_a_car_across_a_ramp_leans(plant):
    p = plant(T.Terrain((ramp(),)))
    p.reset(np.array([[2.5 + 0.7, Y, math.pi / 2]]))      # climbing is to its right
    car = p.terrain_cars[0]
    assert car.nose_up == pytest.approx(0.0, abs=1e-6)
    assert car.left_up == pytest.approx(-SLOPE, abs=1e-6)


def stop(p, x, speed):
    """(hardest braking held over 0.2 s, distance to 0.5 m/s: car 1 coasts through its last 0.2 m/s) for a stop commanded at map x."""
    p.reset(at(x), speeds=[speed])
    for _ in range(3):
        p.step([(0.0, speed)])
    v = []
    while not v or v[-1] > 0.5:
        p.step([(0.0, 0.0)])
        v.append(p.truth(0)[3])
        assert len(v) < 400
    v = np.array(v)
    return np.max(v[:-8] - v[8:]) / 0.2, p.truth(0)[0] - x


def test_braking_takes_longer_downhill(plant):
    """The motor brakes at its measured limit b whatever the slope, so downhill the car slows at b - g sin(slope). Uphill
    gravity helps until the speed loop has learned the climb: between b and b + g sin(slope)."""
    long = ramp(x=-4.0, up=4.0, top=0.5, down=4.0, height=0.6)
    p, level = plant(T.Terrain((long,))), plant(T.Terrain())
    b, pull = p.calibration.speed_loop_brake_max, G * math.sin(SLOPE)
    (down, far), (up, near), (flat, distance) = stop(p, 0.8, 2.5), stop(p, -3.8, 2.5), stop(level, 0.0, 2.5)
    assert flat == pytest.approx(b, abs=0.02)
    assert down == pytest.approx(b - pull, abs=0.02)
    assert b < up < b + pull
    assert near < distance < far


def test_a_climb_slows_the_car_only_until_the_speed_loop_takes_it_up(plant):
    p = plant(T.Terrain((ramp(x=-3.0, up=6.0, top=1.0, down=6.0, height=0.9),)))
    p.reset(at(-3.9), speeds=[2.0])
    speeds = []
    for _ in range(100):
        p.step([(0.0, 2.0)])
        speeds.append(p.truth(0)[3])
    speeds = np.array(speeds)
    settled = np.mean(speeds[70:])
    assert min(speeds[20:60]) < settled - 0.03
    level = plant(T.Terrain())
    level.reset(at(-3.9), speeds=[2.0])
    for _ in range(100):
        level.step([(0.0, 2.0)])
    assert settled == pytest.approx(level.truth(0)[3], abs=0.02)


def test_a_fast_crest_lifts_the_car_and_a_slow_one_does_not(plant):
    """Over a peak where the slope changes by s, a wheel flies about 2 v s / g: at 4 m/s over a 15 % / 15 % peak 0.12 s."""
    flights = {}
    for v in (0.8, 4.0):
        p = plant(T.Terrain((ramp(x=-1.0, up=1.2, top=0.0, down=1.2),)))
        p.reset(at(-2.5), speeds=[v])
        light = 0
        while p.truth(0)[0] < 1.6:
            p.step([(0.0, v)])
            light += p.terrain_cars[0].load[0] == 0.0 or p.terrain_cars[0].load[1] == 0.0
        flights[v] = light * 0.025
    assert flights[0.8] == 0.0
    assert 0.5 * 2 * 4.0 * 0.30 / G < flights[4.0] < 3.0 * 2 * 4.0 * 0.30 / G


def test_a_car_in_the_air_does_not_turn(plant):
    """Steering only works through tyres that touch: with no load the yaw rate stays what it was."""
    p = plant(T.Terrain())
    p.reset(at(-3.0), speeds=[3.0])
    for _ in range(8):
        p.step([(0.0, 3.0)])
    car = p.terrain_cars[0]
    car.front[0] = car.rear[0] = 0.25                      # dropped from 25 cm: 0.22 s of fall
    yaw = p.truth(0)[4]
    for _ in range(6):
        p.step([(0.3, 3.0)])
        assert max(car.load) == 0.0
    assert abs(p.truth(0)[4] - yaw) < math.radians(0.5)
    for _ in range(12):
        p.step([(0.3, 3.0)])
    assert abs(p.truth(0)[4] - yaw) > math.radians(8)


def test_the_body_leans_out_of_a_corner_and_takes_the_lidar_with_it(plant):
    """A steady turn at v and w: v w m/s^2 of cornering leans the body 1 degree for each, either way. Leaning 5.5
    degrees, as recorded in the hardest turns, inside beams clear a 20 cm wall from 0.93 m on that the level car sees."""
    def turn(side, speed, **config):
        p = plant(T.Terrain((), T.TerrainConfig(**config)))
        p.reset(np.array([[-3.0, Y - 0.3 * side, 0.0]]), speeds=[speed])
        for _ in range(9):
            p.step([(0.32 * side, speed)])
        x = p.truth(0)
        return p, x[3] * x[5]
    for side in (1, -1):
        p, cornering = turn(side, 1.5)
        car = p.terrain_cars[0]
        assert 1.2 < side * cornering < 5.0
        assert math.degrees(car.lean) == pytest.approx(cornering, rel=0.15)
        assert car.left_up == 0.0                       # the ground is level: gravity does not pull it sideways
    p, _ = turn(1, 1.5, lean=math.radians(10), lean_s=0.005)
    assert math.degrees(p.terrain_cars[0].lean) == pytest.approx(5.5, abs=0.01)
    p, _ = turn(1, 1.5, wall_height=0.20)
    car = p.terrain_cars[0]
    car.lean = math.radians(5.5)
    angles, beams = forward_beams(p)
    ranges, kinds = p.cast_from(0, p.calibration.lidar_offset_x, 0.11, beams, 25.0)
    car.lean = 0.0
    level, _ = p.cast_from(0, p.calibration.lidar_offset_x, 0.11, beams, 25.0)
    k = int(np.argmin(np.abs(angles - math.pi / 2)))      # straight to the inside
    clears = 0.09 / math.tan(math.radians(5.5))           # 0.93 m
    inside = (angles > math.radians(60)) & (angles < math.radians(120))
    over = inside & (level * np.sin(angles) > clears + 0.10)
    under = inside & (level * np.sin(angles) < clears - 0.10)
    assert over.sum() + under.sum() > 50, (level[k], clears)
    assert np.all(ranges[over] > level[over] + 0.05)
    np.testing.assert_allclose(ranges[under], level[under], atol=0.06)


# --- the IMU ----------------------------------------------------------------------------------------------------------

def test_the_imu_feels_the_slope(plant):
    """Standing on the ramp the accelerometer reads g sin(slope) forward and g cos(slope) up; the noise averages out."""
    p = plant(T.Terrain((ramp(),)))
    p.reset(at(2.5 + 0.7))
    imu = TiltImu(p, wander=(0.0, 0.0), offset=0.0)
    acc = []
    for k in range(120):
        p.step([(0.0, 0.0)])
        acc += [a for _, a, _ in imu.samples((k + 1) * 0.025)]
    mean = np.mean(acc[20:], axis=0)
    error = 4 * p.calibration.imu_accel_noise / math.sqrt(len(acc))
    assert mean == pytest.approx([G * math.sin(SLOPE), 0.0, G * math.cos(SLOPE)], abs=error)


def test_the_gyro_turns_with_the_nose(plant):
    """Driving from the flat onto the slope, the pitch rate integrates to the slope: nose up is negative about +y."""
    p = plant(T.Terrain((ramp(up=2.4, height=0.36),)))
    p.reset(at(2.0), speeds=[1.0])
    imu = TiltImu(p, wander=(0.0, 0.0), offset=0.0)
    total, last = 0.0, 0.0
    for k in range(60):
        p.step([(0.0, 1.0)])
        for t, _, gyro in imu.samples((k + 1) * 0.025):
            total += gyro[1] * (t - last)
            last = t
    assert -total == pytest.approx(p.terrain_cars[0].nose_up, abs=0.03)
    assert p.terrain_cars[0].nose_up == pytest.approx(SLOPE, abs=0.01)


def test_yawing_on_a_slope_turns_about_the_vertical(plant):
    """A car turning on the ramp turns about the map's up, wherever its own axes point: at every sample the gyro's vector,
    turned into the map by the plant's attitude, has the yaw rate along z. Nose up and turning left, that shows as a turn
    about the car's own forward axis too: + yaw rate x sin(nose)."""
    p = plant(T.Terrain((ramp(x=-3.0, up=3.0, top=2.0, down=3.0, height=0.45),)))
    p.reset(at(-2.4), speeds=[1.0])
    imu = TiltImu(p, wander=(0.0, 0.0), offset=0.0)
    along = []
    for k in range(40):
        p.step([(0.25, 1.0)])
        car, truth = p.terrain_cars[0], p.truth(0)
        got = imu.samples((k + 1) * 0.025)
        if k > 15 and car.front[0] < 0.44:
            gyro = np.mean([w for _, _, w in got], axis=0)
            world = T.rotation(truth[4], car.nose_up, car.left_up + car.lean) @ gyro
            along.append((world[2], truth[5], abs(car.nose_up), gyro[0] - car.rates[1], truth[5] * math.sin(car.nose_up)))
    along = np.array(along)
    assert len(along) > 10 and along[:, 1].min() > 0.5 and along[:, 2].max() > 0.1
    noise = 4 * p.calibration.imu_gyro_noise / math.sqrt(5)
    np.testing.assert_allclose(along[:, 0], along[:, 1], atol=noise + 0.03)
    assert np.mean(along[:, 3]) == pytest.approx(np.mean(along[:, 4]), abs=0.04)


# --- refusals -----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('field, value', [('wall_height', 0.0), ('lidar_height', float('nan')), ('suspension_hz', -1.0),
                                          ('body_top', 0.01)])
def test_impossible_settings_are_refused(field, value):
    with pytest.raises(ValueError):
        T.TerrainConfig(**{field: value})
