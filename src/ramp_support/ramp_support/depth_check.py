"""What the depth camera says about the ground ahead: how far it can be driven, and where something stands on it. No ROS.

The question is only ever "is that a slope or a wall?". In the car's own axes the ground under the wheels is z = 0. Walking
outward in one direction, ground that can be driven rises or falls gently from one distance to the next, while a wall, a
car or a box fills many heights at one distance. So, per direction and distance cell:

* spread of heights inside the cell above ``max_spread`` -> something stands there (``obstacle``);
* a height the ground cannot have reached from the last cell at ``max_slope`` -> the same;
* no points for ``max_gap`` metres -> the camera does not know what is there, and the free stretch ends.

``free`` is only what was seen to be ground. Nothing here ever guesses past it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CameraMount:
    """The depth camera's place on the car. NOT MEASURED on car 2 yet (docs/realsense-camera.md)."""
    x: float = 0.32               # m ahead of the rear axle
    z: float = 0.15               # m above the ground
    pitch_up: float = 0.0         # rad


@dataclass(frozen=True)
class DepthPicture:
    stamp: float                  # s, when it was taken
    depth: np.ndarray             # (rows, columns), metres along the camera's axis; 0 or non-finite where it has none
    hfov: float
    vfov: float
    mount: CameraMount = CameraMount()


@dataclass(frozen=True)
class DepthCheckConfig:
    sector_deg: float = 4.0       # width of one direction
    cell: float = 0.15            # m, distance cell
    reach: float = 4.5            # m
    max_slope: float = 0.40       # the steepest ground that is still a ramp
    max_spread: float = 0.075     # m of height inside one cell beyond what max slope explains
    step: float = 0.05            # m the ground may differ from a smooth continuation
    max_gap: float = 0.45         # m without points before the free stretch ends
    min_points: int = 4           # in a cell, to call it anything
    bend_angle: float = math.radians(8.0)    # this close to straight ahead is looked at for a bend
    start: float = 0.55           # m from the LiDAR: the ground must be seen from here outward


@dataclass(frozen=True)
class GroundView:
    """Per direction, distances from the LiDAR (m)."""
    stamp: float
    angles: np.ndarray            # rad, sector centres, ascending
    free: np.ndarray              # seen to be drivable ground up to here; 0 where nothing was confirmed
    obstacle: np.ndarray          # where something stands on the ground; inf where nothing was seen to
    bend: float = 0.0             # m the ground straight ahead leaves the plane the car stands on: a ramp's foot or crest


def points(picture: DepthPicture):
    """(forward, left, up) of every pixel with a depth, in the car's axes from the rear axle on the ground."""
    z = np.asarray(picture.depth, dtype=float)
    rows, cols = z.shape
    fx, fy = cols / 2 / math.tan(picture.hfov / 2), rows / 2 / math.tan(picture.vfov / 2)
    u = (np.arange(cols) + 0.5 - cols / 2) / fx
    v = (np.arange(rows) + 0.5 - rows / 2) / fy
    ok = np.isfinite(z) & (z > 0.0)
    r, c = np.nonzero(ok)
    d = z[r, c]
    forward, left, up = d, -u[c] * d, -v[r] * d
    s, k = math.sin(picture.mount.pitch_up), math.cos(picture.mount.pitch_up)
    return picture.mount.x + k * forward - s * up, left, picture.mount.z + s * forward + k * up


def ground_view(picture: DepthPicture, lidar_x: float, cfg: DepthCheckConfig = DepthCheckConfig()) -> GroundView:
    x, y, z = points(picture)
    x = x - lidar_x
    bearing, dist = np.arctan2(y, x), np.hypot(x, y)
    width = math.radians(cfg.sector_deg)
    n = max(1, int(picture.hfov // width))
    edges_lo = -n * width / 2
    sector = np.floor((bearing - edges_lo) / width).astype(int)
    cells = int(round(cfg.reach / cfg.cell))
    cell = np.floor(dist / cfg.cell).astype(int)
    keep = (sector >= 0) & (sector < n) & (cell < cells) & (x > 0)
    sector, cell, z = sector[keep], cell[keep], z[keep]
    key = sector * cells + cell
    order = np.lexsort((z, key))
    key, z = key[order], z[order]
    count = np.bincount(key, minlength=n * cells)
    first = np.concatenate(([0], np.cumsum(count)[:-1]))
    has = count >= cfg.min_points
    low, mid, high = (np.full(n * cells, math.nan) for _ in range(3))
    k = np.nonzero(has)[0]
    if k.size:      # robust ends: the 10th and 90th percentile, and the median
        pick = lambda q: z[first[k] + np.minimum((count[k] * q).astype(int), count[k] - 1)]   # noqa: E731
        low[k], mid[k], high[k] = pick(0.1), pick(0.5), pick(0.9)
    low, mid, high = (a.reshape(n, cells) for a in (low, mid, high))

    free, obstacle, bends = np.zeros(n), np.full(n, math.inf), []
    first_cell = int(cfg.start / cfg.cell)
    for i in range(n):
        ground, at = 0.0, 0.0             # under the car
        heights = []
        for j in range(cells):
            if math.isnan(mid[i, j]):
                if j >= first_cell and (j + 1) * cfg.cell - max(at, cfg.start) > cfg.max_gap:
                    break
                continue
            here = (j + 0.5) * cfg.cell
            rise = cfg.max_slope * max(here - at, cfg.cell)
            if (high[i, j] - low[i, j] > cfg.max_spread + 0.5 * cfg.max_slope * cfg.cell
                    or mid[i, j] - ground > rise + cfg.step):
                obstacle[i] = j * cfg.cell
                break
            ground, at = mid[i, j], here
            heights.append((here, ground))
            free[i] = (j + 1) * cfg.cell
        if free[i] < cfg.start:
            free[i] = 0.0
        if abs(edges_lo + (i + 0.5) * width) <= cfg.bend_angle and len(heights) >= 6:
            bends.append(_bend(np.array(heights)))
    return GroundView(stamp=picture.stamp, angles=edges_lo + (np.arange(n) + 0.5) * width, free=free, obstacle=obstacle,
                      bend=float(np.median(bends)) if bends else 0.0)


def _bend(profile) -> float:
    """How far (m) the ground's far end lies off the straight line through its near half. The line takes out a camera that is
    bolted on crooked and a nose that dips under braking."""
    near = profile[:len(profile) // 2]
    slope, start = np.polyfit(near[:, 0], near[:, 1], 1)
    far = profile[len(profile) // 2:]
    return float(np.median(np.abs(far[-3:, 1] - (start + slope * far[-3:, 0]))))


def moved(view: GroundView, forward: float, turned: float) -> GroundView:
    """The view from where the car is now, ``forward`` metres further on and turned left by ``turned`` rad since the
    picture. Short distances, so each direction just gets nearer."""
    angles = view.angles - turned
    ahead = forward * np.cos(angles)
    return GroundView(stamp=view.stamp, angles=angles, free=np.where(view.free > 0, np.maximum(view.free - ahead, 0.0), 0.0),
                      obstacle=np.maximum(view.obstacle - ahead, 0.0), bend=view.bend)
