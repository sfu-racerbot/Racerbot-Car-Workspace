#!/usr/bin/env python3
"""Measure how far inside a SLAM map's wall cells the real walls are, from real scans.

    python3 tools/f1tenth_sim/lidar_wall_offset.py tools/f1tenth_sim/maps/car2_course_2026_11_11 \\
        data/rb2/racerbot_runs/20261111-151026

SLAM marks a cell occupied when beams end in it, so the real wall usually lies inside
the occupied cells, not on their free edge. Measured on seven runs of both cars
(2026-11-29), real side beams read 1.3 to 4.8 cm longer than an exact cast to the cell
edges. The exact LiDAR (sim_fidelity/exact_lidar.py) takes that as ``wall_offset``:
every wall face moved that far into its cells, along its normal.

This finds the offset that makes the median of (real range - simulated range) zero, on
side beams (within 30 degrees of straight left or right; a small heading error barely
changes their range) between 0.3 and 2.5 m, at every third scan of each run. A run
counts only if its own SLAM map has the map's origin and resolution, so its SLAM
poses are poses on this map: a map rebuilt from a run (``-rebuilt``, ``-fixed``,
``-clean``) keeps that run's frame. The SLAM pose is base_link; the scan is cast from
LASER_X ahead of it, the transform the run itself used.

Writes nothing unless --write, which records the offset and its provenance in the
map's maps/catalog.yaml entry (``lidar_wall_offset_m``, read by FidelityPlant's exact
LiDAR and the GPU simulator).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

LASER_X = 0.26                     # m ahead of base_link, docs/hardware-reference.md
SIDE = math.radians(30.0)          # beams within this of +-90 deg
NEAR, FAR = 0.3, 2.5               # m
MATCH = 0.15                       # m: further apart is a different object or a bad pose
POSE_DT = 0.006                    # s between a scan and its SLAM pose


def load_map(prefix):
    """(free, resolution, origin_x, origin_y) as gym lays a map out: row 0 at origin y."""
    import yaml
    from PIL import Image
    prefix = Path(prefix)
    meta = yaml.safe_load(Path(f'{prefix}_map.yaml').read_text())
    image = np.asarray(Image.open(prefix.parent / meta['image']).convert('L'))[::-1]
    origin = meta['origin']
    if abs(float(origin[2])) > 1e-9:
        raise ValueError(f'{prefix}: a rotated map origin is not supported here')
    return image > 128, float(meta['resolution']), float(origin[0]), float(origin[1])


def run_samples(run, resolution, ox, oy, every=3):
    """(laser poses, beam angles, real scans, scan meta) of a run whose SLAM map is this map's frame."""
    run = Path(run)
    slam = np.load(run / 'analysis' / 'slam.npz', allow_pickle=True)
    rec = np.load(run / 'analysis' / 'run.npz')
    res, sx, sy = (float(v) for v in slam['map_meta'][:3])
    if abs(res - resolution) > 1e-6 or abs(sx - ox) > 1e-3 or abs(sy - oy) > 1e-3:
        raise ValueError(f'{run.name}: its SLAM map (origin {sx:.3f}, {sy:.3f}, {res} m) '
                         f'is not this map\'s frame ({ox:.3f}, {oy:.3f}, {resolution} m)')
    amin, inc, _rmin, rmax = (float(v) for v in rec['scan_meta'][:4])
    stamps, scans = rec['scan_t'], rec['scan']
    poses, real = [], []
    for t, x, y, yaw in slam['slam_pose'][::every]:
        j = int(np.searchsorted(stamps, t))
        if j <= 0 or j >= len(stamps):
            continue
        if abs(stamps[j] - t) > abs(stamps[j - 1] - t):
            j -= 1
        if abs(stamps[j] - t) > POSE_DT:
            continue
        poses.append((x + LASER_X * math.cos(yaw), y + LASER_X * math.sin(yaw), yaw))
        real.append(scans[j].astype(float))
    angles = amin + inc * np.arange(scans.shape[1])
    return np.array(poses), angles, np.array(real), (amin, inc, rmax)


class Residuals:
    """Real minus simulated side-beam ranges over runs, for any wall offset."""

    def __init__(self, prefix, runs):
        from sim_fidelity.exact_lidar import wall_scan
        self._wall_scan = wall_scan
        self.free, self.resolution, self.ox, self.oy = load_map(prefix)
        self.samples = [run_samples(r, self.resolution, self.ox, self.oy) for r in runs]
        # The beams compared are chosen once, at offset 0, so the set cannot change with it.
        self.masks = []
        for poses, angles, real, _meta in self.samples:
            side = np.abs(np.abs(angles) - math.pi / 2) < SIDE
            sim = self._cast(poses, real.shape[1], _meta, 0.0)
            self.masks.append(side & (real > NEAR) & (real < FAR) & (sim > NEAR) & (sim < FAR)
                              & (np.abs(real - sim) < MATCH))

    def _cast(self, poses, beams, meta, offset):
        amin, inc, rmax = meta
        return np.array([self._wall_scan(np.asarray(p, float), amin, inc, beams, self.free,
                                         self.ox, self.oy, 1.0, 0.0, self.resolution, rmax, offset)
                         for p in poses])

    def __call__(self, offset):
        out = []
        for (poses, _angles, real, meta), mask in zip(self.samples, self.masks):
            out.append((real - self._cast(poses, real.shape[1], meta, offset))[mask])
        return np.concatenate(out) if out else np.zeros(0)


def fit(residuals, tolerance=1e-4):
    """The offset (m, 0 to one cell) whose median residual is zero; 0 or a cell if none is."""
    lo, hi = 0.0, residuals.resolution
    if np.median(residuals(lo)) <= 0.0:
        return lo
    if np.median(residuals(hi)) >= 0.0:
        return hi
    while hi - lo > tolerance:
        mid = 0.5 * (lo + hi)
        if np.median(residuals(mid)) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def write(prefix, offset, source):
    """Record ``offset`` and its ``source`` in the map's catalog entry."""
    from track_import import load_catalog, save_catalog
    prefix = Path(prefix)
    catalog_path = prefix.parent / 'catalog.yaml'
    catalog = load_catalog(catalog_path)
    if prefix.name not in catalog:
        raise SystemExit(f'{prefix.name} is not in {catalog_path}')
    catalog[prefix.name]['lidar_wall_offset_m'] = round(offset, 4)
    catalog[prefix.name]['lidar_wall_offset_source'] = source
    save_catalog(catalog, catalog_path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('map', help='map prefix, e.g. tools/f1tenth_sim/maps/car2_course_2026_11_11')
    ap.add_argument('runs', nargs='+', help='run directories with analysis/slam.npz and run.npz')
    ap.add_argument('--write', action='store_true', help='record the offset in the map yaml and catalog')
    args = ap.parse_args(argv)
    residuals = Residuals(args.map, args.runs)
    offset = fit(residuals)
    before, after = residuals(0.0), residuals(offset)
    names = ', '.join(Path(r).name for r in args.runs)
    print(f'{Path(args.map).name}: {before.size} side beams from {names}')
    print(f'  median real - exact at the cell edges {100 * np.median(before):+.2f} cm')
    print(f'  wall offset {100 * offset:.2f} cm -> median {100 * np.median(after):+.2f} cm, '
          f'MAD {100 * np.median(np.abs(after - np.median(after))):.2f} cm')
    if args.write:
        write(args.map, offset, f'lidar_wall_offset.py on {names}: median side-beam residual '
              f'{100 * np.median(before):+.1f} cm at the cell edges, {round(100 * np.median(after), 1) + 0.0:+.1f} cm with it')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
