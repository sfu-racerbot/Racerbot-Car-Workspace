"""Ramps in the batched simulator, held to the CPU simulator's (tools/f1tenth_sim/sim_fidelity/terrain.py, which has its own
tests against plane geometry) and to the flat batched simulator.

Runner: PYTHONPATH=<torch> python3 -m pytest tools/neural_racer/tests/test_terrain.py -v   (CPU)
"""
import hashlib
import math
from dataclasses import replace

import conftest  # noqa: F401
import numpy as np
import pytest
import torch
from ramp_support.geometry import Ramp, as_array, heights
from test_sim import _open_room, _open_wrapper, _ring_spec

from neural_racer_train import fidelity, tracks
from neural_racer_train.gpu_sim import terrain as T
from neural_racer_train.gpu_sim.sim import BatchedRaceSim, Level
from neural_racer_train.track_pool import TrackPool

torch.set_num_threads(1)
RAMP = Ramp(x=20.0, y=1.5, yaw=math.pi / 2, up=1.2, top=1.0, down=1.8, height=0.18, width=8.0)    # across the ring's edge
SLOPE = math.atan(0.15)
LEVEL_LIDAR = T.TerrainParams(lidar_height_spread=0.0)


def pool_of(spec, max_ramps=0):
    r = tracks.rasterize(spec)
    pool = TrackPool(1, canvas=r.sdf.shape, max_points=len(spec.centre) + 1, dtype=torch.float32, max_ramps=max_ramps)
    pool.insert(r, 0)
    return pool


@pytest.fixture(scope='module')
def ring():
    return _ring_spec(radius=20.0, half_width=6.0)


def start(sim, y=0.0, x=20.0, yaw=math.pi / 2):
    lr, E = sim.car.lr, sim.x.shape[0]
    pose = np.array([[x - lr * math.cos(yaw), y - lr * math.sin(yaw), yaw]] * sim.x.shape[1])
    sim.reset_envs(list(range(E)), [Level(slot=0, poses=pose, start_idx=np.zeros(len(pose), int), v_cap=10.0)] * E)


def drive(sim, commands):
    out = []
    for steer, speed in commands:
        sim.step(torch.tensor([[[steer, speed]]], dtype=torch.float32))
        out.append(sim.x[0, 0].double().numpy().copy())
    return np.array(out)


def test_heights_match_the_shared_geometry():
    rng = np.random.default_rng(0)
    ramps = [RAMP, Ramp(x=18.0, y=3.0, yaw=-0.7, up=0.9, top=0.0, down=2.0, height=0.3, width=3.0)]
    xy = rng.uniform([14, -3], [26, 9], (4000, 2))
    rows = torch.tensor(as_array(ramps), dtype=torch.float32)[None]
    mine = T.ramp_heights(rows, torch.tensor(xy[:, 0], dtype=torch.float32)[None],
                          torch.tensor(xy[:, 1], dtype=torch.float32)[None])[0].numpy()
    theirs = heights(ramps, xy[:, 0], xy[:, 1])
    assert np.count_nonzero(theirs) > 500
    np.testing.assert_allclose(mine, theirs, atol=2e-6)


def test_terrain_on_a_flat_track_drives_like_no_terrain(ring):
    """From a rolling start: at a standstill gym's own gains (copied by the flat simulator) make the first tick of a launch
    five times weaker, and a car on a slope could then not start at all, so the terrain does not copy that."""
    commands = [(0.20 * math.sin(k * 0.08), 2.5) for k in range(120)]
    runs = []
    for terrain in (None, LEVEL_LIDAR):
        sim = BatchedRaceSim(1, 1, pool_of(ring, 1), randomize=False, wrapper_cfg=_open_wrapper(), car_id='rb2', terrain=terrain)
        start(sim)
        sim.x[..., 3] = 2.0
        runs.append(drive(sim, commands))
        assert bool(sim.alive[0, 0])
    assert np.hypot(*(runs[0][-1, :2] - runs[0][0, :2])) > 3.0
    np.testing.assert_allclose(runs[1], runs[0], atol=1e-4)


@pytest.mark.skipif(not fidelity.gym_available(), reason='needs the pinned gym: tools/f1tenth_sim/setup.sh')
@pytest.mark.parametrize('car_id', ['rb1', 'rb2'])
@pytest.mark.parametrize('speed', [1.5, 3.5])
def test_a_drive_over_a_ramp_matches_the_cpu_simulator(ring, car_id, speed, monkeypatch, request, tmp_path):
    """Up, over and down again, steering a little, then a stop on a second slope: within 3 cm, 0.05 m/s and half a degree of
    nose angle all the way, at a speed that keeps the wheels down and at one where an axle leaves the ground."""
    monkeypatch.setenv('RACERBOT_CAR', car_id)
    fidelity.ensure_paths()
    import run_validation as rv
    from sim_fidelity.plant import FidelityPlant
    from sim_fidelity.terrain import Terrain
    second = Ramp(x=20.0, y=8.0, yaw=math.pi / 2, up=6.0, top=1.0, down=6.0, height=0.9, width=8.0)
    flat = rv.make_plant(_open_room(tmp_path), 1, 0)
    request.addfinalizer(flat.close)
    plant = FidelityPlant(flat.env, flat.profile, 1, 0, 0.025, flat.calibration, terrain=Terrain((RAMP, second)))
    plant.reset(np.array([[20.0, 0.0, math.pi / 2]]))
    sim = BatchedRaceSim(1, 1, pool_of(replace(ring, ramps=(RAMP, second)), 2), randomize=False,
                         wrapper_cfg=_open_wrapper(), car_id=car_id, terrain=LEVEL_LIDAR)
    start(sim)
    lightest, highest = 1.0, 0.0
    for k in range(600):
        done = plant.truth(0)[1] > 9.5
        command = (0.06 * math.sin(k * 0.08), 0.0 if done else speed)
        plant.step([command])
        sim.step(torch.tensor([[command]], dtype=torch.float32))
        a, b, car = plant.truth(0), sim.x[0, 0].double().numpy(), plant.terrain_cars[0]
        nose = float(sim.land.nose_up(sim.p.wheelbase.view(-1, 1))[0, 0])
        assert np.hypot(*(a[:2] - b[:2])) < 0.03
        assert abs(a[3] - b[3]) < 0.05
        assert abs(car.nose_up - nose) < math.radians(0.5)
        assert abs(car.lean - float(sim.land.lean[0, 0])) < math.radians(0.3)
        lightest, highest = min(lightest, *car.load), max(highest, car.front[0])
        if done and a[3] == 0.0:
            break
    assert highest > 0.2                                        # it did climb both
    assert (lightest == 0.0) == (speed > 3.0)


@pytest.mark.skipif(not fidelity.gym_available(), reason='needs the pinned gym: tools/f1tenth_sim/setup.sh')
def test_beams_match_the_cpu_caster():
    """Random rays from cars standing all over two ramps between walls: same thing hit, same range. Where a beam grazes an
    edge the two may differ (they step differently), so 1 % of the kinds may."""
    fidelity.ensure_paths()
    from sim_fidelity.terrain import cast
    spec = replace(_ring_spec(radius=6.0, half_width=1.0), ramps=(
        Ramp(x=6.0, y=-1.0, yaw=math.pi / 2, up=1.2, top=0.5, down=1.2, height=0.18, width=3.0),
        Ramp(x=0.0, y=6.0, yaw=math.pi, up=1.0, top=0.0, down=1.0, height=0.2, width=3.0)))
    raster, pool = tracks.rasterize(spec), pool_of(spec, 2)
    H, W = raster.sdf.shape
    info = (raster.origin[0], raster.origin[1], 1.0, 0.0, float(H), float(W), 0.05)
    walls = np.where(raster.sdf > 0, raster.sdf, 0.0).astype(np.float64)
    rng = np.random.default_rng(1)
    E, B = 40, 60
    around = np.concatenate([rng.uniform(-0.3, 0.6, E // 2), rng.uniform(1.4, 2.0, E // 2)])
    x, y = 6 * np.cos(around), 6 * np.sin(around)
    origin = np.stack([x, y, heights(spec.ramps, x, y) + 0.11], 1)
    yaw, nose, left = rng.uniform(-3, 3, E), rng.uniform(-0.2, 0.2, E), rng.uniform(-0.1, 0.1, E)
    a = np.linspace(-2.3, 2.3, B)
    beams = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
    t = lambda v: torch.tensor(v, dtype=torch.float32)       # noqa: E731
    R = T.rotation(t(yaw), t(nose), t(left)).view(E, 1, 3, 3)
    mine, kind = T.cast(pool, torch.zeros(E, dtype=torch.long), pool.ramps[torch.zeros(E, dtype=torch.long)],
                        t(origin).view(E, 1, 3), R, t(beams), 0.30)
    same, error = 0, []
    for e in range(E):
        r, k = cast(origin[e], beams @ R[e, 0].double().numpy().T, as_array(spec.ramps), 0.30, walls, info, 1e-4, 12.0,
                    np.zeros((0, 15)))
        agree = k == kind[e, 0].numpy()
        same += agree.sum()
        error += [np.abs(r - mine[e, 0].numpy())[agree & (k == 2)]]
    kinds = np.bincount(kind.numpy().ravel(), minlength=4)
    assert np.all(kinds[[T.NONE, T.WALL, T.GROUND]] > 0.05 * E * B)      # all three really occur
    assert same > 0.99 * E * B
    assert np.percentile(np.concatenate(error), 99) < 0.002             # the ground is exact in both


def test_another_car_hides_what_is_behind_it(ring):
    sim = BatchedRaceSim(1, 2, pool_of(replace(ring, ramps=(RAMP,)), 1), randomize=False, wrapper_cfg=_open_wrapper(), car_id='rb2',
                         terrain=LEVEL_LIDAR)
    lr = sim.car.lr
    pose = np.array([[20.0, 1.5 + 0.2, math.pi / 2], [20.0, 1.5 + 1.8, math.pi / 2]])
    sim.reset_envs([0], [Level(slot=0, poses=pose - [0, lr, 0], start_idx=np.array([0, 0]), v_cap=9.0)])
    ahead = int(np.argmin(np.abs(sim.angles.numpy())))
    assert int(sim.scan_kind[0, 0, ahead]) == T.CAR
    rear_bumper = 1.8 - lr + float(sim.p.wheelbase[0]) / 2 - sim.car.body_length / 2
    lidar = 0.2 - lr + float(sim.p.lidar_offset_x[0])
    # the car behind is on the slope (nose up), the one in front on the flat top, 18 cm up
    assert float(sim.scan_now[0, 0, ahead]) == pytest.approx((rear_bumper - lidar) / math.cos(SLOPE), abs=0.05)


def test_the_reported_tilt_has_the_recorded_error(ring):
    """Standing on the slope, the tilt the network reads scatters about the truth by the sizes measured on the cars'
    recordings (1.5 and 1.7 deg) and forgets an error in 0.45 s."""
    E = 64
    sim = BatchedRaceSim(E, 1, pool_of(replace(ring, ramps=(RAMP,)), 1), randomize=False, wrapper_cfg=_open_wrapper(), car_id='rb2',
                         terrain=LEVEL_LIDAR)
    start(sim, y=1.5 + 0.7)
    seen = []
    for _ in range(240):
        nose = sim.land.nose_up(sim.p.wheelbase.view(-1, 1))
        seen.append(sim.land.read_tilt(nose, 0.025)[:, 0].numpy().copy())
    e = np.degrees(np.array(seen)[40:] - [SLOPE, 0.0])
    assert np.abs(e.mean((0, 1))).max() < 0.35
    np.testing.assert_allclose(e.std((0, 1)), [1.5, 1.7], rtol=0.12)
    lag = 18                                             # 0.45 s: the correlation has fallen to 1/e
    c = np.mean(e[lag:] * e[:-lag], axis=(0, 1)) / e.var((0, 1))
    np.testing.assert_allclose(c, math.exp(-1), atol=0.12)


def test_resetting_one_race_leaves_the_others_ramps_alone(ring):
    sim = BatchedRaceSim(2, 1, pool_of(replace(ring, ramps=(RAMP,)), 1), randomize=False, wrapper_cfg=_open_wrapper(), car_id='rb2',
                         terrain=LEVEL_LIDAR)
    start(sim, y=1.5 + 0.7)
    for _ in range(10):
        sim.step(torch.full((2, 1, 2), 0.0))
    kept = sim.land.axles[1].clone()
    pose = np.array([[20.0, -3.0, math.pi / 2]])
    sim.reset_envs([0], [Level(slot=0, poses=pose, start_idx=np.array([0]), v_cap=9.0)])
    assert float(sim.land.axles[0].abs().max()) == 0.0
    assert torch.equal(sim.land.axles[1], kept)
    assert float(kept.min()) > 0.05


def test_generated_ramps_fit_their_track():
    placed = 0
    for seed in range(12):
        rng = np.random.default_rng(seed)
        flat = tracks.generate(seed)
        spec = tracks.with_ramps(flat, rng)
        again = tracks.with_ramps(flat, np.random.default_rng(1000 + seed))
        assert again.ramps == tracks.with_ramps(flat, np.random.default_rng(1000 + seed)).ramps
        for r in spec.ramps:
            placed += 1
            assert 0.06 <= r.up_slope <= 0.25 and 0.06 <= r.down_slope <= 0.25
            # right across: at every point of the lap that is on the ramp, both walls are inside its width
            local = np.array([r.local(*p) for p in flat.centre])
            on = (local[:, 0] >= 0) & (local[:, 0] <= r.up + r.top + r.down) & (np.abs(local[:, 1]) < r.width / 2)
            assert on.sum() >= 0.9 * (r.up + r.top + r.down) / tracks.SPACING
            assert np.all(np.abs(local[on, 1]) + np.maximum(flat.w_left, flat.w_right)[on] <= r.width / 2 + 1e-6)
    assert placed >= 10


def test_a_ramp_makes_it_another_track_and_a_flat_track_keeps_its_name(ring):
    """The digest names a track in the evaluation results. For a flat one it stays the hash it was before ramps existed:
    the occupancy grid, the resolution and origin, and the shape."""
    flat = tracks.rasterize(ring)
    old = hashlib.sha256(flat.occupancy.tobytes() + np.array([flat.resolution, *flat.origin], np.float64).tobytes()
                         + np.array(flat.occupancy.shape, np.int64).tobytes()).hexdigest()[:16]
    assert flat.digest == old
    assert tracks.rasterize(replace(ring, ramps=(RAMP,))).digest != old


def test_a_pool_without_room_for_ramps_refuses_them(ring):
    with pytest.raises(ValueError):
        pool_of(replace(ring, ramps=(RAMP,)), 0)
    with pytest.raises(ValueError):
        BatchedRaceSim(1, 1, pool_of(ring, 0), randomize=False, car_id='rb2', terrain=LEVEL_LIDAR)
