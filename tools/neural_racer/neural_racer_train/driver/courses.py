"""Courses to train on, each with the racing line the map racer would drive.

The older generators (tracks.py) make long, wide loops whose tightest bend is about 2 to 5 m. The club's courses are
20 to 35 m folded into a room, 0.9 to 1.5 m wide, with hairpins under 1 m. `folded` makes those: it traces round a
random tree on a grid, which always gives one closed lane that doubles back on itself.

    python -m neural_racer_train.driver.courses --out courses.npz --folded 300 --loops 100 --workers 8
"""
import argparse
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

from neural_racer_train import common, learn, tracks

for _rel in ('src/pure_pursuit', 'src/racerbot_car', 'src/ramp_support', 'src/neural_racer'):
    if str(common.REPO / _rel) not in sys.path:
        sys.path.insert(0, str(common.REPO / _rel))

from neural_racer.driver import ramps as slopes  # noqa: E402
from pure_pursuit.min_time_line import CarPhysics, speed_profile  # noqa: E402
from pure_pursuit.raceline_optimizer import optimize_minimum_curvature  # noqa: E402
from ramp_support.geometry import as_array  # noqa: E402

LINE_POINTS = 512                               # equally spaced round every lap, so a place is an index
REFERENCE_GRIP = 3.0                            # m/s^2 the stored speeds are planned for; others scale by sqrt
TIGHTEST = 0.92                                 # 1/m; car 1's steering holds 0.95 at the most
# go: planned acceleration / REFERENCE_GRIP. most: m/s, faster than which a crest throws the car; ANY where there is none.
COLUMNS = ('x', 'y', 'speed', 'curvature', 'left', 'right', 'slope', 'bank', 'go', 'most')
ANY = 99.0
RAMPS = tracks.RampGenConfig(height=(0.06, 0.30), top=(0.0, 1.2), min_radius=2.5, clear=1.0)
WITH_RAMPS = 3                                  # every third made-up course has ramps, where it has the room
FOLDED = tracks.TrackGenConfig(lap_min=14.0, lap_max=60.0, width_min=0.9, width_max=1.7, min_radius=0.92, max_obstacles=0,
                               min_free=0.85, max_extent=25.0)
LOOPS = tracks.TrackGenConfig(max_obstacles=0)
# Car 1's own course and the race-day course are left out: each car then has one that the network never saw.
CLUB = ('course_2026_10_30_scans', 'car2_course_2026_11_06a_scans', 'car2_course_2026_11_06b_scans')


def _tree_outline(rng, nodes: int) -> np.ndarray:
    """The closed lane round a random tree of grid cells, as corner points in units of half a cell."""
    tree, edges = [(0, 0)], set()
    while len(tree) < nodes:
        a = tree[int(rng.integers(len(tree)))]
        step = [(1, 0), (-1, 0), (0, 1), (0, -1)][int(rng.integers(4))]
        b = (a[0] + step[0], a[1] + step[1])
        if b not in tree:
            tree.append(b)
            edges |= {(a, b), (b, a)}
    # Each cell is a 2 x 2 block of lane points; walk them keeping the tree on the left.
    lane = {}
    for (i, j) in tree:
        block = {(0, 0): (1, 0), (1, 0): (1, 1), (1, 1): (0, 1), (0, 1): (0, 0)}      # anticlockwise inside a cell
        out = {(0, 0): (0, -1), (1, 0): (1, 0), (1, 1): (0, 1), (0, 1): (-1, 0)}      # the neighbour each side opens to
        for corner, nxt in block.items():
            d = out[corner]
            here = (2 * i + corner[0], 2 * j + corner[1])
            if ((i, j), (i + d[0], j + d[1])) in edges:
                lane[here] = (here[0] + d[0], here[1] + d[1])
            else:
                lane[here] = (2 * i + nxt[0], 2 * j + nxt[1])
    start = next(iter(lane))
    path, p = [start], lane[start]
    while p != start:
        path.append(p)
        p = lane[p]
    pts = np.array(path, dtype=float)
    turn = [k for k in range(len(pts)) if np.any(pts[k] - pts[k - 1] != pts[(k + 1) % len(pts)] - pts[k])]
    return pts[turn]


def folded(seed: int, cfg=FOLDED) -> tracks.TrackSpec:
    """One valid folded course, or RuntimeError."""
    rng = np.random.default_rng(seed)
    cells = int(rng.integers(2, 10))                                                  # drawn once: big ones fail more often
    for _ in range(600):
        corners = _tree_outline(rng, cells)
        pitch = rng.uniform(1.7, 2.7)                                                 # m between neighbouring lanes
        corners = corners * pitch * np.array([1.0, rng.uniform(0.9, 1.25)])
        shear = np.array([[1.0, rng.uniform(-0.25, 0.25)], [rng.uniform(-0.25, 0.25), 1.0]])
        a = rng.uniform(0, 2 * math.pi)
        corners = corners @ shear @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
        corners = corners + rng.uniform(-0.12, 0.12, corners.shape) * pitch
        if rng.random() < 0.5:
            corners = corners[::-1]
        radii = np.exp(rng.uniform(math.log(cfg.min_radius), math.log(2.5), len(corners)))
        path = None
        for shrink in (1.0, 0.8, 0.65, 0.5):
            path = tracks._fillet_path(corners, np.maximum(radii * shrink, cfg.min_radius * 1.02))
            if path is not None:
                break
        if path is None:
            continue
        centre = tracks.resample_closed(path)
        width = tracks.smooth_periodic(len(centre), rng, cfg.width_min, min(cfg.width_max, pitch - 0.1))
        split = tracks.smooth_periodic(len(centre), rng, 0.4, 0.6, terms=2)
        spec = tracks.TrackSpec('folded', seed, centre, width * split, width * (1 - split))
        if not tracks.check(spec, cfg):
            return spec
    raise RuntimeError(f'no folded course from seed {seed}')


def racing_line(spec: tracks.TrackSpec, wheelbase: float = 0.36) -> np.ndarray:
    """(LINE_POINTS, len(COLUMNS)): the line, equally spaced, with its speed at REFERENCE_GRIP and the room each side."""
    for margin in (0.15, 0.10, 0.05):
        try:
            line = optimize_minimum_curvature(spec.centre, spec.w_left, spec.w_right, 0.155, margin, 0.2, iterations=6)['line']
        except ValueError:
            continue
        break
    else:
        raise RuntimeError('no racing line fits')
    physics = CarPhysics(a_lat_left=REFERENCE_GRIP, a_lat_right=REFERENCE_GRIP, a_accel=4.0, a_brake=REFERENCE_GRIP,
                         v_max=9.0, v_min=0.6, wheelbase=wheelbase, max_steering_angle=0.42)
    speed, curvature, seg = speed_profile(line, physics)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    at = np.arange(LINE_POINTS) * s[-1] / LINE_POINTS
    xy = np.column_stack([np.interp(at, s, np.append(line[:, k], line[0, k])) for k in (0, 1)])
    left, right = _room(spec, xy)
    out = np.zeros((LINE_POINTS, len(COLUMNS)), dtype=np.float32)
    out[:, :2] = xy
    rows = as_array(spec.ramps)
    ahead = np.roll(xy, -1, axis=0) - np.roll(xy, 1, axis=0)
    out[:, 6], out[:, 7], most = slopes.along_line(rows, xy, np.arctan2(ahead[:, 1], ahead[:, 0]))
    out[:, 2] = slopes.plan_speed(np.interp(at, s, np.append(speed, speed[0])), out[:, 6], most, s[-1] / LINE_POINTS, REFERENCE_GRIP)
    out[:, 9] = np.minimum(most, ANY)
    out[:, 3] = np.interp(at, s, np.append(curvature, curvature[0]))
    out[:, 4], out[:, 5] = left, right
    step = s[-1] / LINE_POINTS
    out[:, 8] = np.clip((np.roll(out[:, 2], -1) ** 2 - out[:, 2] ** 2) / (2 * step) / REFERENCE_GRIP, -1.0, 1.0)
    return out


def _room(spec, xy):
    """Room to the left and right wall from each line point, from its offset to the centreline."""
    c, nrm = spec.centre, tracks.normals(spec.centre)
    k = np.argmin(((xy[:, None, :] - c[None, :, :]) ** 2).sum(-1), axis=1)
    offset = ((xy - c[k]) * nrm[k]).sum(1)
    return np.clip(spec.w_left[k] - offset, 0.0, 3.0), np.clip(spec.w_right[k] + offset, 0.0, 3.0)


def make(job):
    """(name, raster, line) for ('folded'|'loop', seed) or ('club', map name); None when it can't be made."""
    kind, key = job
    try:
        if kind == 'club':
            if key not in CLUB or key in learn.heldout_real():
                raise ValueError(f'{key} is held out')
            raster = tracks.from_gym_map(learn.CLUB_MAP_DIR, key)
        else:
            if key >= learn.HELDOUT_SEED_BASE:
                raise ValueError('held-out seed requested for training')
            spec = folded(key) if kind == 'folded' else tracks.generate(key, LOOPS)
            if key % WITH_RAMPS == 0:
                spec = tracks.with_ramps(spec, np.random.default_rng([key, 5]), RAMPS)
            raster = tracks.rasterize(spec)
        line = racing_line(raster.spec)
        if kind != 'club' and np.abs(line[:, 3]).max() > TIGHTEST:
            return None                                              # car 1 could not steer it
        return f'{kind}:{key}', raster, line
    except RuntimeError:
        return None


def entry(made) -> tuple:
    """One course from make(), as load() gives it."""
    name, raster, line = made
    return name, raster.sdf, raster.origin, line, as_array(raster.spec.ramps)


def build(jobs, workers: int = 0) -> list:
    if workers > 1:
        with mp.get_context('spawn').Pool(workers) as pool:
            made = pool.map(make, jobs, chunksize=2)
    else:
        made = [make(j) for j in jobs]
    return [m for m in made if m is not None]


def save(path, made: list) -> None:
    data = {'names': np.array([m[0] for m in made])}
    for k, (_, r, line) in enumerate(made):
        data[f'sdf{k}'], data[f'line{k}'], data[f'ramps{k}'] = r.sdf.astype(np.float16), line, as_array(r.spec.ramps)
        data[f'meta{k}'] = np.array([r.origin[0], r.origin[1], r.resolution, r.lap_length])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)


def load(path) -> list:
    """[(name, sdf, origin, line, ramps)]"""
    with np.load(path) as z:
        return [(str(n), z[f'sdf{k}'], tuple(z[f'meta{k}'][:2]), z[f'line{k}'], z[f'ramps{k}']) for k, n in enumerate(z['names'])]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--folded', type=int, default=300)
    ap.add_argument('--loops', type=int, default=100)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--no-club', action='store_true')
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args(argv)
    jobs = [('folded', a.seed + k) for k in range(a.folded)] + [('loop', a.seed + k) for k in range(a.loops)]
    if not a.no_club:
        jobs = [('club', n) for n in CLUB] + jobs
    made = build(jobs, a.workers)
    save(a.out, made)
    print(f'{len(made)} of {len(jobs)} courses written to {a.out}')
    return 0 if len(made) >= 0.6 * len(jobs) else 1


if __name__ == '__main__':
    sys.exit(main())
