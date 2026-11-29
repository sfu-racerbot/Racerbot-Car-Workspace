"""The exact LiDAR (sim_fidelity/exact_lidar.py) against geometry known in closed form.

Oracles:
* walls: a room whose wall faces sit on known cell edges, so a beam's range is
  (wall - scanner) / cos(angle), recomputed here;
* cars: a point-in-rectangle march along each beam, in 1 mm steps, written here
  independently of the ray-segment algebra under test.
"""
from dataclasses import replace
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_gap
from sim_fidelity import PROFILES, exact_lidar
from racerbot_sim import tracks

RES = 0.05          # m per cell, as on every club map in tools/f1tenth_sim/maps
WALL = 2.0          # m: inner face of the east and north walls
N_BEAMS = 1081
FOV = math.radians(270.0)
ANGLE_MIN = -FOV / 2
INCREMENT = FOV / (N_BEAMS - 1)


@pytest.fixture
def room(tmp_path):
    """A free square with wall faces at x = +-2 m and y = +-2 m, on 5 cm cells."""
    cells = int(round(2 * WALL / RES)) + 2          # one wall cell each side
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


def closed_form_room(x, y, yaw, wall=WALL):
    """Range from (x, y) to the room's walls along every beam: the nearest of the four faces."""
    angles = yaw + ANGLE_MIN + INCREMENT * np.arange(N_BEAMS)
    c, s = np.cos(angles), np.sin(angles)
    with np.errstate(divide='ignore'):
        tx = np.where(c > 0, (wall - x) / c, np.where(c < 0, (-wall - x) / c, np.inf))
        ty = np.where(s > 0, (wall - y) / s, np.where(s < 0, (-wall - y) / s, np.inf))
    return np.minimum(tx, ty)


def free_grid():
    cells = int(round(2 * WALL / RES)) + 2
    free = np.zeros((cells, cells), dtype=bool)
    free[1:-1, 1:-1] = True
    return free, -WALL - RES


@pytest.mark.parametrize('x,y,yaw', [
    (0.0, 0.0, 0.0),
    (0.37, -1.12, 0.6),           # off the cell centres, beams at every angle
    (1.97, 0.013, -2.9),          # 3 cm from a wall
    (-1.5, 1.8, math.pi / 2),
])
def test_wall_ranges_match_the_closed_form(x, y, yaw):
    free, origin = free_grid()
    got = exact_lidar.wall_scan(np.array([x, y, yaw]), ANGLE_MIN, INCREMENT, N_BEAMS, free,
                                origin, origin, 1.0, 0.0, RES, 30.0)
    # Float rounding only: the walls are on cell edges, which the caster finds exactly.
    np.testing.assert_allclose(got, closed_form_room(x, y, yaw), atol=1e-9)  # 1 nm


def test_a_rotated_map_frame_gives_the_same_ranges():
    """Map origins with a yaw: the scanner and beams must be rotated into the grid frame."""
    free, origin = free_grid()
    theta = 0.4
    c, s = math.cos(theta), math.sin(theta)
    # The same physical room, described in a world frame rotated by -theta.
    x_g, y_g, yaw_g = 0.37, -1.12, 0.6                       # pose in the grid frame
    ox_g, oy_g = origin, origin
    world = lambda u, v: (u * c - v * s, u * s + v * c)
    ox_w, oy_w = world(ox_g, oy_g)
    x_w, y_w = world(x_g, y_g)
    got = exact_lidar.wall_scan(np.array([x_w, y_w, yaw_g + theta]), ANGLE_MIN, INCREMENT,
                                N_BEAMS, free, ox_w, oy_w, c, s, RES, 30.0)
    np.testing.assert_allclose(got, closed_form_room(x_g, y_g, yaw_g), atol=1e-9)  # 1 nm


def test_edges_of_the_caster():
    free, origin = free_grid()
    args = (ANGLE_MIN, INCREMENT, N_BEAMS, free, origin, origin, 1.0, 0.0, RES)
    # Inside a wall cell: every beam is 0 (clipped to range_min by the scan wrapper).
    assert np.all(exact_lidar.wall_scan(np.array([2.02, 0.0, 0.0]), *args, 30.0) == 0.0)
    # Off the map: nothing to hit, every beam reads max range.
    assert np.all(exact_lidar.wall_scan(np.array([9.0, 9.0, 0.0]), *args, 30.0) == 30.0)
    # Walls beyond max range read max range, not the wall.
    near = exact_lidar.wall_scan(np.array([0.0, 0.0, 0.0]), *args, 1.5)
    np.testing.assert_allclose(near, np.minimum(closed_form_room(0.0, 0.0, 0.0), 1.5), atol=1e-9)
    assert near.max() == 1.5
    # Exactly at a wall face, looking at it: zero.
    assert exact_lidar.wall_scan(np.array([WALL - 1e-12, 0.0, -ANGLE_MIN]), *args, 30.0)[0] == \
        pytest.approx(0.0, abs=1e-9)  # 1 nm


@pytest.mark.parametrize('d', [0.012, 0.03, RES])        # m: from the measured range, to one cell
@pytest.mark.parametrize('x,y,yaw', [(0.37, -1.12, 0.6), (1.97, 0.013, -2.9), (-1.5, 1.8, math.pi / 2)])
def test_a_wall_offset_moves_every_face_that_far_into_the_wall(d, x, y, yaw):
    """wall_offset: the room's faces at +-(2 + d), in closed form, at every angle.

    Many beams enter a wall cell near its corner and reach the moved face in the
    next cell along the wall, and a beam into a room corner meets whichever moved
    face comes first: free space grows by a square, so the corner stays square.
    """
    free, origin = free_grid()
    got = exact_lidar.wall_scan(np.array([x, y, yaw]), ANGLE_MIN, INCREMENT, N_BEAMS, free,
                                origin, origin, 1.0, 0.0, RES, 30.0, d)
    np.testing.assert_allclose(got, closed_form_room(x, y, yaw, WALL + d), atol=1e-9)  # 1 nm


@pytest.mark.parametrize('d,y,a,expected', [
    # Thick enough: the face moves d. A lone 5 cm cell is a wall for any d under half a cell.
    (0.02, 0.025, 0.0, 2.02),
    # Too thin to hold d from both sides: each side takes half, and the beam stops mid-wall.
    (0.03, 0.025, 0.0, 2.025),
    (RES, 0.025, 0.0, 2.025),
    # Clipping a corner: in at the west face (y 0.0498), stopped where it comes out (y 0.05).
    (0.03, 0.04, math.atan2(0.0098, 2.0), (0.05 - 0.04) / math.sin(math.atan2(0.0098, 2.0))),
])
def test_a_wall_offset_never_takes_a_beam_through_a_thin_wall(d, y, a, expected):
    """One wall cell, x 2 to 2.05 and y 0 to 0.05, in free space; beams from (0, y). Closed form.

    Club maps have such cells (24 to 664 one-cell-thick wall cells per measured map).
    """
    free = np.ones((100, 100), dtype=bool)
    origin = -2.5
    free[int(round((0.0 - origin) / RES)), int(round((2.0 - origin) / RES))] = False
    got = exact_lidar.wall_scan(np.array([0.0, y, a]), 0.0, 1.0, 1, free,
                                origin, origin, 1.0, 0.0, RES, 30.0, d)[0]
    assert got == pytest.approx(expected, abs=1e-7)   # 0.1 um: the sides stop 1e-6 cell short of meeting


@pytest.mark.parametrize('d', [0.0096, 0.0292, RES])
def test_no_beam_crosses_a_diagonal_wall_one_cell_thick(d):
    """A staircase of single cells along y = x (each touching the next at a corner): every
    beam from one side, at every angle that reaches the line, stops at it.

    Invariant: no beam ends past the line's cells. Where two cells touch at a corner,
    the free space grown from either side overlaps; a beam must still stop.
    """
    n = 100
    free = np.ones((n, n), dtype=bool)
    for i in range(n):
        free[i, i] = False
    origin = 0.0
    angles = np.linspace(-0.5, 2.0, 4001) + math.pi / 4 - 0.75   # beams up-left of the line
    leaks = 0
    for start in ((2.6, 2.1), (3.3, 1.2), (1.05, 0.95)):          # below the line (y < x)
        got = exact_lidar.wall_scan(np.array([*start, 0.0]), float(angles[0]),
                                    float(angles[1] - angles[0]), len(angles), free,
                                    origin, origin, 1.0, 0.0, RES, 30.0, d)
        ex, ey = start[0] + got * np.cos(angles), start[1] + got * np.sin(angles)
        # Beams that meet y = x inside the grid, away from its ends.
        with np.errstate(divide='ignore'):
            meet = (start[0] - start[1]) / (np.sin(angles) - np.cos(angles))
        mx = start[0] + meet * np.cos(angles)
        reaches = (meet > 0) & (mx > 0.1) & (mx < n * RES - 0.1)
        assert reaches.sum() > 1000                                   # non-vacuous: 1397 to 1844 of 4001
        # The line's cells reach y - x = RES at their top-left corners; past that is through.
        leaks += int(np.count_nonzero(reaches & (ey - ex > RES + 1e-9)))
    assert leaks == 0


def test_map_wall_offset_reads_the_catalog(room, tmp_path):
    """The offset lives in the map's catalog entry; gym refuses unknown map-yaml keys."""
    import yaml
    assert exact_lidar.map_wall_offset(room) == 0.0                     # no catalog
    catalog = tmp_path / 'catalog.yaml'
    catalog.write_text(yaml.safe_dump({'other': {'lidar_wall_offset_m': 0.02}}))
    assert exact_lidar.map_wall_offset(room) == 0.0                     # no entry
    catalog.write_text(yaml.safe_dump({'room': {'lap_length_m': 1.0}}))
    assert exact_lidar.map_wall_offset(room) == 0.0                     # not measured
    for good in (0.0, 0.0215, RES):
        catalog.write_text(yaml.safe_dump({'room': {'lidar_wall_offset_m': good}}))
        assert exact_lidar.map_wall_offset(room) == good
    for bad in (-0.001, RES + 0.001, 'x', True, None, float('nan')):
        catalog.write_text(yaml.safe_dump({'room': {'lidar_wall_offset_m': bad}}))
        with pytest.raises(ValueError, match='lidar_wall_offset_m'):
            exact_lidar.map_wall_offset(room)
    assert exact_lidar.map_wall_offset(None) == 0.0                     # a gym built-in map


def test_the_club_maps_carry_the_offsets_measured_from_their_runs():
    """Recorded measurement (lidar_wall_offset.py, 2026-11-29): each map's catalog entry.

    Real side beams read 1.3 to 4.8 cm past the cell edges on seven runs; the four maps
    with a run in their own frame were measured, and the rest have no offset.
    """
    measured = {'car2_course_2026_11_11': 0.0273, 'course_2026_10_30': 0.0292,
                'course_2026_10_30_scans': 0.0096, 'car1_course_2026_10_26': 0.0192}
    names = eval_gap.map_tracks()
    assert set(measured) <= set(names)
    for name in names:
        assert exact_lidar.map_wall_offset(str(eval_gap.MAPS_DIR / name)) == measured.get(name, 0.0), name


def test_plant_scans_are_exact_and_gym_reads_half_a_cell_long(room):
    """The plant's scan of the room equals the closed form; gym's own caster does not.

    Measured on this room, gym's raster reads about half a cell (2.5 cm) long,
    as upstream measured on its tracks (docs/scan_measurements.md, dev-features).
    """
    plant = eval_gap.make_plant(room, 1, car_id='rb2')
    try:
        scan_sim = plant.env.unwrapped.sim.scan_sims[0]
        pose = np.array([0.37, -1.12, 0.6])
        exact = scan_sim.scan(pose, rng=None)
        expected = np.clip(closed_form_room(*pose), scan_sim.min_range, scan_sim.max_range)
        np.testing.assert_allclose(exact, expected, atol=1e-9)  # 1 nm

        gym = type(scan_sim).scan(scan_sim, pose, None)           # the pinned gym's method
        error = np.median(gym - expected)
        assert 0.4 * RES < error < 0.6 * RES                      # documents the bias fixed
    finally:
        plant.close()


def test_the_plant_casts_to_the_walls_its_catalog_entry_moves(room, tmp_path):
    """FidelityPlant reads the map's lidar_wall_offset_m and its scans see the moved walls.

    Oracle: closed form, the room's faces at +-(2 + 0.03) m.
    """
    import yaml
    (tmp_path / 'catalog.yaml').write_text(yaml.safe_dump({'room': {'lidar_wall_offset_m': 0.03}}))
    env, plant = build(room, 'plant', 1)
    try:
        scan_sim = env.unwrapped.sim.scan_sims[0]
        pose = np.array([0.37, -1.12, 0.6])
        expected = np.clip(closed_form_room(*pose, WALL + 0.03), scan_sim.min_range, scan_sim.max_range)
        np.testing.assert_allclose(scan_sim.scan(pose, rng=None), expected, atol=1e-9)  # 1 nm
    finally:
        env.close()


def test_the_legacy_profile_keeps_gyms_caster(room):
    """legacy reproduces the checked-in results bit for bit, so it must not change."""
    env, plant = build(room, 'legacy', 1)
    try:
        scan_sim = env.unwrapped.sim.scan_sims[0]
        pose = np.array([0.37, -1.12, 0.6])
        np.testing.assert_array_equal(scan_sim.scan(pose, rng=None),
                                      type(scan_sim).scan(scan_sim, pose, None))
    finally:
        env.close()


def on_box_edge(pose, angle, t, cx, cy, yaw, length=0.535, width=0.30):
    """Is the point t along the beam on the box's outline (to 1 um)? For grazing hits the march skips."""
    a = pose[2] + angle
    px, py = pose[0] + t * math.cos(a) - cx, pose[1] + t * math.sin(a) - cy
    u = px * math.cos(yaw) + py * math.sin(yaw)
    v = -px * math.sin(yaw) + py * math.cos(yaw)
    return abs(max(abs(u) - length / 2, abs(v) - width / 2)) < 1e-6


def build(room, profile, agents):
    """A plant on the room for any profile, with LiDAR noise off."""
    import gymnasium as gym
    from f1tenth_gym.envs.env_config import EnvConfig, ObservationConfig, SimulationConfig
    from f1tenth_gym.envs.integrators import IntegratorType
    from f1tenth_gym.envs.observation import ObservationType
    from f1tenth_gym.envs.dynamic_models import DynamicModel
    from sim_fidelity import FidelityPlant, calibration_for_car
    from sim_fidelity.plant import env_components

    calibration = calibration_for_car('rb2')
    components = env_components(PROFILES[profile], calibration)
    components['lidar_config'] = replace(components['lidar_config'], noise_std=0.0)
    config = EnvConfig(seed=1, map_name=room, num_agents=agents,
                       simulation_config=SimulationConfig(timestep=0.025, integrator_timestep=0.005,
                                                          integrator=IntegratorType.RK4,
                                                          dynamics_model=DynamicModel.ST),
                       observation_config=ObservationConfig(type=ObservationType.DIRECT),
                       render_enabled=False, **components)
    env = gym.make('f1tenth_gym:f1tenth-v0', config=config, render_mode=None)
    return env, FidelityPlant(env, PROFILES[profile], agents, 1, 0.025, calibration)


def box_corners(cx, cy, yaw, length=0.535, width=0.30):
    c, s = math.cos(yaw), math.sin(yaw)
    pts = [(length / 2, width / 2), (length / 2, -width / 2), (-length / 2, -width / 2),
           (-length / 2, width / 2)]
    return np.array([(cx + c * u - s * v, cy + s * u + c * v) for u, v in pts])


def marched_range(pose, angle, cx, cy, yaw, length=0.535, width=0.30, limit=4.0, step=1e-3):
    """First point along the beam inside the box, by brute force: independent of occlude()."""
    a = pose[2] + angle
    t = np.arange(0.0, limit, step)
    px, py = pose[0] + t * math.cos(a) - cx, pose[1] + t * math.sin(a) - cy
    u = px * math.cos(yaw) + py * math.sin(yaw)
    v = -px * math.sin(yaw) + py * math.cos(yaw)
    inside = (np.abs(u) <= length / 2) & (np.abs(v) <= width / 2)
    return t[np.argmax(inside)] if inside.any() else math.inf


@pytest.mark.parametrize('cx,cy,yaw', [
    (1.2, 0.3, 0.4),               # ahead
    (-0.1, 0.9, 1.7),              # alongside
    (-0.9, -0.95, -0.3),           # behind-right, near the end of the field of view
    (0.04 + 0.535 / 2, 0.0, 0.0),  # bumper 4 cm ahead of the scanner
    # Close behind and overlapping: the one kind of pose where gym's culled
    # ray_cast misses beams for a 270 deg scanner (checked on 178,266 random
    # non-overlapping poses: no misses; this one misses 36 beams).
    (0.35408252684975416 * math.cos(2.7036981441859407),
     0.35408252684975416 * math.sin(2.7036981441859407), -2.044336084735569),
])
def test_every_beam_that_reaches_a_car_is_shortened(cx, cy, yaw):
    pose = np.zeros(3)
    got = exact_lidar.occlude(pose, np.full(N_BEAMS, 30.0), ANGLE_MIN, INCREMENT,
                              box_corners(cx, cy, yaw))
    angles = ANGLE_MIN + INCREMENT * np.arange(N_BEAMS)
    marched = np.array([marched_range(pose, a, cx, cy, yaw) for a in angles])
    hit = np.isfinite(marched)
    assert hit.sum() >= 5                                    # the car is in view
    np.testing.assert_allclose(got[hit], marched[hit], atol=1.5e-3)   # the 1 mm march step
    # A beam the 1 mm march skips is untouched, or grazes the outline exactly where it says.
    for i in np.flatnonzero(~hit):
        assert got[i] == 30.0 or on_box_edge(pose, angles[i], got[i], cx, cy, yaw)
    assert np.count_nonzero(~hit & (got < 30.0)) <= 2


def test_plant_sees_a_car_overlapping_close_behind(room):
    """The pose where gym's culled ray_cast misses 36 beams: the plant's scan must not."""
    env, plant = build(room, 'plant', 2)
    try:
        sim = env.unwrapped.sim
        # Put car 1's collision box where test_every_beam_that_reaches_a_car_is_shortened's
        # last case has it, relative to car 0's scanner.
        plant.reset(np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))
        lidar = sim._lidar_pose_from_base(sim.state.poses[0]).astype(float)
        d, b, yaw = 0.35408252684975416, 2.7036981441859407, -2.044336084735569
        box = (lidar[0] + d * math.cos(b), lidar[1] + d * math.sin(b), yaw)
        offset = np.asarray(sim._collision_pose_from_base(np.array([0.0, 0.0, yaw])), dtype=float)
        sim.state.poses[1] = np.array([box[0] - offset[0], box[1] - offset[1], yaw], dtype=np.float32)
        sim._update_scans()
        scan = np.asarray(sim.state.scans[0], dtype=float)
        opponent = sim._collision_pose_from_base(sim.state.poses[1])
        angles = ANGLE_MIN + INCREMENT * np.arange(N_BEAMS)
        car = np.array([marched_range(lidar, a, opponent[0], opponent[1], opponent[2],
                                      sim.vehicle_params.length, sim.vehicle_params.width)
                        for a in angles])
        hit = np.isfinite(car)
        assert hit.sum() >= 30
        np.testing.assert_allclose(scan[hit], np.maximum(car[hit], sim.scan_sims[0].min_range),
                                   atol=2e-3)   # march step + float32
    finally:
        env.close()


def test_occlusion_never_lengthens_a_beam():
    scan = np.linspace(0.1, 5.0, N_BEAMS)
    got = exact_lidar.occlude(np.zeros(3), scan.copy(), ANGLE_MIN, INCREMENT,
                              box_corners(2.0, 0.0, 0.0))
    assert np.all(got <= scan)
    assert np.any(got < scan)


def test_two_car_plant_sees_the_other_car_from_the_exact_caster(room):
    """In the plant, a second car shortens the scan exactly where the march says it should."""
    env, plant = build(room, 'plant', 2)
    try:
        plant.reset(np.array([[-1.0, 0.0, 0.0], [0.2, 0.35, 0.3]]))
        sim = env.unwrapped.sim
        sim._update_scans()
        scan = np.asarray(sim.state.scans[0], dtype=float)
        lidar = sim._lidar_pose_from_base(sim.state.poses[0]).astype(float)
        opponent = sim._collision_pose_from_base(sim.state.poses[1])
        walls = np.clip(closed_form_room(*lidar), 0.0, None)
        angles = ANGLE_MIN + INCREMENT * np.arange(N_BEAMS)
        car = np.array([marched_range(lidar, a, opponent[0], opponent[1], opponent[2],
                                      sim.vehicle_params.length, sim.vehicle_params.width)
                        for a in angles])
        expected = np.clip(np.minimum(walls, car), sim.scan_sims[0].min_range,
                           sim.scan_sims[0].max_range)
        assert np.isfinite(car).sum() >= 20
        close = np.abs(scan - expected) <= 2e-3                   # march step + float32
        for i in np.flatnonzero(~close):                          # grazing hits the march skips
            assert on_box_edge(lidar, angles[i], scan[i], opponent[0], opponent[1], opponent[2],
                               sim.vehicle_params.length, sim.vehicle_params.width)
        assert np.count_nonzero(~close) <= 2
    finally:
        env.close()
