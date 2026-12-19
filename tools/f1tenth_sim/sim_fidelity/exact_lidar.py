"""An exact LiDAR for the pinned gym: walls at the cell edges, opponents on every beam.

The pinned gym (dev-humble bdaec142) casts beams by sphere tracing on
``resolution * distance_transform_edt(map)``, the distance to the nearest
occupied cell *centre*. The wall face is half a cell nearer than that, so a
beam ends half a cell beyond the wall: about +2.5 cm on our 0.05 m maps, at
every range. Upstream measured the same bias (+0.49 to +0.51 cells on three
tracks, f1tenth_gym dev-features ``docs/scan_measurements.md``) and replaced
the caster with an exact one (commit fb543b0). Gym also rounds every beam's
angle to one of 2000 directions (0.18 deg steps), which moves a hit point
sideways by up to 1.6 cm at 10 m.

Its opponent occlusion (``laser_models.ray_cast``) only tests the beams
between the smallest and largest of the four corner bearings. For a car whose
outline crosses the ends of the field of view, that range can leave beams
that do hit it untested (upstream commit 827fbc4, "Cull opponent beams by
angular arc"), so a car close alongside or behind can vanish from parts of
the scan.

This module replaces both, for one simulator instance at a time:

* walls: a grid traversal (Amanatides and Woo) from the scanner to the first
  occupied cell, so the range is the exact distance to that cell's edge,
  which is where the occupancy grid puts the wall. A beam that leaves the map
  without a hit reads ``max_range``, as a beam with no echo within range does.
* opponents: every beam tested against all four edges of every other car.
* each beam at its exact angle, ``angle_min + i * angle_increment``.

Cell edges are where a drawn map has its walls, not where a SLAM map does. SLAM
marks a cell occupied when beams end in it, so the real wall usually lies inside
the occupied cells: real side beams read 1.3 to 4.8 cm past the cell edge on seven
runs of both cars (2026-11-29). A map whose runs measured that carries it as
``lidar_wall_offset_m`` in its catalog entry (``map_wall_offset``,
tools/f1tenth_sim/lidar_wall_offset.py), and every wall face moves that far into
its cells, along its normal. The offset only moves what the LiDAR sees; contact is
judged on the cells as they are.

Noise and clipping to ``[min_range, max_range]`` are unchanged, so everything
downstream (sensing.py, the bridge) sees the same kind of array as before.
"""

from __future__ import annotations

import math
from pathlib import Path
import types

import numpy as np
from numba import njit


@njit(cache=True)
def _box_exit(u0, v0, du, dv, lo_u, hi_u, lo_v, hi_v, t):
    """Where the ray leaves the box [lo_u, hi_u] x [lo_v, hi_v], if it is inside at ``t``; else -1."""
    t0 = -math.inf
    t1 = math.inf
    if du != 0.0:
        a = (lo_u - u0) / du
        b = (hi_u - u0) / du
        t0 = max(t0, min(a, b))
        t1 = min(t1, max(a, b))
    elif not lo_u <= u0 <= hi_u:
        return -1.0
    if dv != 0.0:
        a = (lo_v - v0) / dv
        b = (hi_v - v0) / dv
        t0 = max(t0, min(a, b))
        t1 = min(t1, max(a, b))
    elif not lo_v <= v0 <= hi_v:
        return -1.0
    if t0 <= t + 1e-12 and t1 > t:
        return t1
    return -1.0


@njit(cache=True)
def _cast_cells(u0, v0, du, dv, free, max_cells, offset_cells=0.0):
    """Distance, in cells, from (u0, v0) along (du, dv) to the first wall.

    ``free[r, c]`` is True for a free cell covering ``u in [c, c+1)``, ``v in
    [r, r+1)``. Returns 0 if the start cell is occupied and ``max_cells`` if
    nothing is hit within it or the ray leaves the grid.

    The wall is the edge of the occupied cells, moved ``offset_cells`` (0 to 1)
    into them: free space is grown by a square of that half-size, so a flat
    face moves that far along its normal and an inside corner stays square. A
    wall cell with free space on both sides along an axis is grown into from
    each side by at most half a cell along it, so a wall one cell thick stops
    the beam at its middle. A beam never comes out of a wall into free space:
    one that clips a corner, or crosses a wall thinner than the growth (cells
    touching at a corner), stops where it would come out. Grown free space on
    the far side of a thin wall would otherwise let beams through it.
    """
    height, width = free.shape
    c = int(math.floor(u0))
    r = int(math.floor(v0))
    if c < 0 or c >= width or r < 0 or r >= height:
        return max_cells
    if not free[r, c]:
        return 0.0
    inf = math.inf
    if du > 0.0:
        step_c = 1
        t_c = (c + 1 - u0) / du
        dt_c = 1.0 / du
    elif du < 0.0:
        step_c = -1
        t_c = (u0 - c) / -du
        dt_c = -1.0 / du
    else:
        step_c = 0
        t_c = inf
        dt_c = inf
    if dv > 0.0:
        step_r = 1
        t_r = (r + 1 - v0) / dv
        dt_r = 1.0 / dv
    elif dv < 0.0:
        step_r = -1
        t_r = (v0 - r) / -dv
        dt_r = -1.0 / dv
    else:
        step_r = 0
        t_r = inf
        dt_r = inf
    k = offset_cells
    inside_wall = False
    while True:
        if t_c < t_r:
            t = t_c
            c += step_c
            t_c += dt_c
        else:
            t = t_r
            r += step_r
            t_r += dt_r
        if t > max_cells:
            return max_cells
        if c < 0 or c >= width or r < 0 or r >= height:
            return t if inside_wall else max_cells
        if free[r, c]:
            if inside_wall:
                return t        # out of the wall's far side, or a corner it clipped
            continue
        if k <= 0.0:
            return t
        inside_wall = True
        # A cell with free space on both sides along an axis is a wall one cell
        # thick there: each side grows into it by at most half a cell.
        k_u = min(k, 0.5 - 1e-6) if (0 < c < width - 1 and free[r, c - 1] and free[r, c + 1]) else k
        k_v = min(k, 0.5 - 1e-6) if (0 < r < height - 1 and free[r - 1, c] and free[r + 1, c]) else k
        # How far into this cell the grown free space reaches along the ray: the
        # union of the free neighbours' squares, each grown by k, from t on.
        t_out = min(t_c, t_r)
        reach = t
        grown = True
        while grown:
            grown = False
            for dr in range(-1, 2):
                for dc in range(-1, 2):
                    rr = r + dr
                    cc = c + dc
                    if (dr == 0 and dc == 0) or rr < 0 or rr >= height or cc < 0 or cc >= width:
                        continue
                    if not free[rr, cc]:
                        continue
                    end = _box_exit(u0, v0, du, dv,
                                    cc - (k_u if dc == 1 else k), cc + 1 + (k_u if dc == -1 else k),
                                    rr - (k_v if dr == 1 else k), rr + 1 + (k_v if dr == -1 else k),
                                    reach)
                    if end > reach:
                        reach = end
                        grown = True
        if reach < t_out:
            return min(reach, max_cells)


@njit(cache=True)
def wall_scan(pose, angle_min, angle_increment, num_beams, free, orig_x, orig_y,
              orig_c, orig_s, resolution, max_range, wall_offset=0.0):
    """Exact ranges (m) to the walls of ``free`` for a scanner at ``pose`` (x, y, yaw).

    ``wall_offset`` (m, 0 to one cell) moves every wall face that far into its
    occupied cells: see ``_cast_cells`` and ``map_wall_offset``.
    """
    out = np.empty(num_beams)
    # The scanner and each beam, in the grid's own (unrotated, cell-unit) frame.
    x_t = pose[0] - orig_x
    y_t = pose[1] - orig_y
    u0 = (x_t * orig_c + y_t * orig_s) / resolution
    v0 = (-x_t * orig_s + y_t * orig_c) / resolution
    max_cells = max_range / resolution
    offset_cells = wall_offset / resolution
    for i in range(num_beams):
        a = pose[2] + angle_min + i * angle_increment
        wx = math.cos(a)
        wy = math.sin(a)
        du = wx * orig_c + wy * orig_s
        dv = -wx * orig_s + wy * orig_c
        out[i] = _cast_cells(u0, v0, du, dv, free, max_cells, offset_cells) * resolution
    return out


@njit(cache=True)
def occlude(pose, scan, angle_min, angle_increment, vertices):
    """Shorten ``scan`` in place where its beams hit the polygon ``vertices`` (k, 2) first.

    Every beam is tested against every edge: no culling by bearing.
    """
    ox = pose[0]
    oy = pose[1]
    k = vertices.shape[0]
    for i in range(scan.shape[0]):
        a = pose[2] + angle_min + i * angle_increment
        dx = math.cos(a)
        dy = math.sin(a)
        for j in range(k):
            ax = vertices[j, 0]
            ay = vertices[j, 1]
            ex = vertices[(j + 1) % k, 0] - ax
            ey = vertices[(j + 1) % k, 1] - ay
            denom = dx * ey - dy * ex
            if abs(denom) < 1e-12:
                continue
            wx = ax - ox
            wy = ay - oy
            t = (wx * ey - wy * ex) / denom      # along the beam
            s = (wx * dy - wy * dx) / denom      # along the edge
            if t >= 0.0 and 0.0 <= s <= 1.0 and t < scan[i]:
                scan[i] = t
    return scan


def _exact_scan(self, pose, rng):
    """Drop-in for ``ScanSimulator2D.scan``: same noise and clipping, exact geometry."""
    if self.map_height is None:
        raise ValueError("Map is not set for scan simulator.")
    if getattr(self, "_exact_source", None) is not self.map_img:   # a new map since last time
        self._exact_free = np.ascontiguousarray(np.asarray(self.map_img) > 0)
        self._exact_source = self.map_img
    scan = wall_scan(np.asarray(pose, dtype=np.float64), float(self.angle_min),
                     float(self.angle_increment), int(self.num_beams), self._exact_free,
                     float(self.orig_x), float(self.orig_y), float(self.orig_c),
                     float(self.orig_s), float(self.map_resolution), float(self.max_range),
                     float(getattr(self, "wall_offset", 0.0)))
    if rng is not None:
        scan = scan + rng.normal(0.0, self.std_dev, size=self.num_beams)
    return np.clip(scan, self.min_range, self.max_range)


def _exact_update_scans(self) -> None:
    """``Simulator._update_scans`` with exact walls and unculled opponent occlusion.

    Same steps and outputs as the pinned gym's (simulator.py, bdaec142): the
    TTC wall check on the clean wall scan, opponents cast into it, then noise
    and clipping for the observation.
    """
    from f1tenth_gym.envs.collision_models import get_vertices
    from f1tenth_gym.envs.lidar import check_ttc_jit

    all_vertices = []
    for i in range(self.num_agents):
        cp = self._collision_pose_from_base(self.state.poses[i])
        all_vertices.append(get_vertices(
            np.array([cp[0], cp[1], cp[2]], dtype=np.float64),
            self.vehicle_params.length,
            self.vehicle_params.width,
        ))
    self._all_vertices = all_vertices

    for agent_idx, simulator in enumerate(self.scan_sims):
        pose = self.state.poses[agent_idx]
        scan_pose = self._lidar_pose_from_base(pose)
        scan_clean = simulator.scan(scan_pose, rng=None)
        cache = self.scan_cache[agent_idx]
        if check_ttc_jit(scan_clean, self.state.standard_state[agent_idx, 3], cache.angles,
                         cache.cosines, cache.side_distances, self.ttc_threshold):
            self.state.state[agent_idx, 3:] = 0.0
            self.state.collisions[agent_idx] = 1.0
        else:
            self.state.collisions[agent_idx] = 0.0
        origin = scan_pose.astype(np.float64)
        adjusted = np.array(scan_clean, dtype=np.float64)
        for opp_idx in range(self.num_agents):
            if opp_idx != agent_idx:
                occlude(origin, adjusted, float(simulator.angle_min),
                        float(simulator.angle_increment), all_vertices[opp_idx])
        self._adjusted_scans[agent_idx] = adjusted
        noisy = adjusted + self.scan_rngs[agent_idx].normal(0.0, simulator.std_dev,
                                                            size=simulator.num_beams)
        self.state.scans[agent_idx] = np.clip(
            noisy, simulator.min_range, simulator.max_range).astype(np.float32)


def check_wall_offset(offset, resolution: float, where: str) -> float:
    """``offset`` (m) as a float, if it is a number from 0 to one cell; else ValueError."""
    if (isinstance(offset, bool) or not isinstance(offset, (int, float))
            or not 0.0 <= offset <= resolution):
        raise ValueError(f"{where}: lidar_wall_offset_m {offset!r} is not a number "
                         f"from 0 to one cell ({resolution} m)")
    return float(offset)


def map_wall_offset(map_name) -> float:
    """The map's measured wall offset (m): ``lidar_wall_offset_m`` in its catalog entry, or 0.

    ``map_name`` is a map path without ``_map.yaml``. The catalog beside it
    (tools/f1tenth_sim/maps/catalog.yaml) records the offset measured from the
    map's own runs by tools/f1tenth_sim/lidar_wall_offset.py; gym passes every key
    of the map yaml to its track loader, so the yaml cannot hold it. A map with no
    entry or no measurement (a drawn map, an unmeasured SLAM map) keeps its walls
    on the cell edges.
    """
    if not isinstance(map_name, str):
        return 0.0
    path = Path(map_name)
    catalog = path.parent / "catalog.yaml"
    if not catalog.exists():
        return 0.0
    import yaml
    entry = (yaml.safe_load(catalog.read_text()) or {}).get(path.name) or {}
    if "lidar_wall_offset_m" not in entry:
        return 0.0
    meta = yaml.safe_load(Path(map_name + "_map.yaml").read_text())
    return check_wall_offset(entry["lidar_wall_offset_m"], float(meta["resolution"]),
                             f"{catalog} {path.name}")


def install(env, wall_offset=None) -> None:
    """Give one gym environment the exact LiDAR, in place. Other environments are untouched.

    ``wall_offset`` (m) defaults to the map's measured one (``map_wall_offset``).
    """
    sim = env.unwrapped.sim
    if wall_offset is None:
        wall_offset = map_wall_offset(getattr(env.unwrapped, "map", None))
    sim._exact_wall_offset = float(wall_offset)
    if not sim.scan_enabled:
        return
    for scan_sim in sim.scan_sims:
        scan_sim.scan = types.MethodType(_exact_scan, scan_sim)
        scan_sim.wall_offset = float(wall_offset)
    sim._update_scans = types.MethodType(_exact_update_scans, sim)
    sim._exact_lidar = True
