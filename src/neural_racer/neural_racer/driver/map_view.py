"""The map racer's own map and racing line, turned into the network's inputs. No ROS.

What the map gives: the scan the LiDAR should read from where the car thinks it is. A wall reads as expected; a car,
a box or a person reads nearer. So the network is told directly what is not part of the course. Ramps come from the
map's own ramp file, and change what the LiDAR should read (ramps.py).
"""
import math
from pathlib import Path

import numpy as np
from scipy import ndimage

from neural_racer.driver import inputs, ramps as slopes
from neural_racer.preview import free_widths, GridMap

CAST_STEPS = 24
TURN = 240                                      # headings in the looked-up table: one for each 1.5 degree bin
BIN = inputs.FOV / inputs.N_BINS
HIT = 0.03                                      # m from a wall that counts as reaching it


def load_ramps(map_yaml):
    """The course's ramps as ramp_support rows, or None for a flat one. A ramp file that cannot be read raises."""
    path = Path(map_yaml).with_name(f'{Path(map_yaml).stem.removesuffix("_map")}_ramps.yaml')
    if not path.exists():
        return None
    from ramp_support import geometry
    return geometry.as_array(geometry.load_ramps(path))


class MapView:
    """A frozen map: where the walls are, and what the LiDAR would read. Unknown cells are walls."""

    def __init__(self, blocked, resolution: float, origin_x: float, origin_y: float, ramps=None):
        self.grid = GridMap(blocked, resolution, origin_x, origin_y)
        b = self.grid.blocked
        self.h, self.w = b.shape
        padded = np.ones((self.h + 2, self.w + 2), dtype=bool)       # outside the map is wall
        padded[1:-1, 1:-1] = b
        dist = ndimage.distance_transform_edt(~padded) * resolution - resolution / 2
        self.distance = np.maximum(dist, 0.0).astype(np.float32).reshape(-1)
        self.res, self.ox, self.oy = float(resolution), float(origin_x), float(origin_y)
        self.angles = inputs.bin_angles()
        self.table = self.row_of = None
        self.ramps = None if ramps is None or len(ramps) == 0 else np.asarray(ramps, dtype=np.float64)

    @classmethod
    def from_yaml(cls, path) -> 'MapView':
        """The map_server yaml and image that the map racer loads, and its ramp file when it has one."""
        from pure_pursuit.occupancy_map import FREE, OccupancyMap
        m = OccupancyMap.from_yaml(str(path), inflate_cells=0)
        return cls(m.grid != FREE, m.resolution, m.origin_x, m.origin_y, load_ramps(path))

    def _at(self, x, y):
        col = np.clip(((x - self.ox) / self.res + 1.0).astype(np.int64), 0, self.w + 1)
        row = np.clip(((y - self.oy) / self.res + 1.0).astype(np.int64), 0, self.h + 1)
        return self.distance[row * (self.w + 2) + col]

    def expected_scan(self, x: float, y: float, yaw: float, laser_x: float) -> np.ndarray:
        """(N_BINS,) m for a LiDAR `laser_x` ahead of the rear axle at (x, y, yaw)."""
        x0, y0 = x + laser_x * math.cos(yaw), y + laser_x * math.sin(yaw)
        if self.table is not None:
            col, row = int((x0 - self.ox) / self.res), int((y0 - self.oy) / self.res)
            if 0 <= col < self.w and 0 <= row < self.h and self.row_of[row, col] >= 0:
                first = round((yaw + self.angles[0]) / BIN)
                return self.table[self.row_of[row, col], (first + np.arange(inputs.N_BINS)) % TURN] * 0.001
        a = yaw + self.angles
        return self._cast(x0, y0, np.cos(a), np.sin(a))

    def expected(self, x: float, y: float, yaw: float, cfg):
        """(expected_scan with the ramps in it, distance to the ground for each bin, nose up). The last two None when flat."""
        walls = self.expected_scan(x, y, yaw, cfg.laser_x)
        if self.ramps is None:
            return walls, None, 0.0
        seen, ground = slopes.look(self.ramps, walls, x, y, yaw, self.angles, cfg.laser_x, cfg.laser_z, cfg.wheelbase, inputs.R_MAX)
        return seen, ground, slopes.attitude(self.ramps, x, y, yaw, cfg.wheelbase)[1]

    def prepare(self, xy, reach: float = 1.5, most: int = 60000) -> int:
        """Work out every scan near the racing line once, at launch, so that a tick only looks one up (2% of the time a
        cast takes). A place is then right to half a map cell and three quarters of a degree. Elsewhere it still casts."""
        rows, cols = np.nonzero(self.distance.reshape(self.h + 2, self.w + 2)[1:-1, 1:-1] > 0.05)
        cx, cy = self.ox + (cols + 0.5) * self.res, self.oy + (rows + 0.5) * self.res
        near = np.full(len(cx), np.inf)
        for px, py in np.asarray(xy)[::3]:
            near = np.minimum(near, np.hypot(cx - px, cy - py))
        order = np.argsort(near)[:most]
        order = order[near[order] < reach]
        self.row_of = np.full((self.h, self.w), -1, dtype=np.int32)
        self.row_of[rows[order], cols[order]] = np.arange(len(order))
        angles = np.arange(TURN) * BIN
        dx, dy = np.cos(angles)[None], np.sin(angles)[None]
        table = np.empty((len(order), TURN), dtype=np.uint16)
        for k in range(0, len(order), 1000):
            part = order[k:k + 1000]
            table[k:k + 1000] = np.rint(1000 * self._cast(cx[part, None], cy[part, None], dx, dy))
        self.table = table
        return len(order)

    def _cast(self, x0, y0, dx, dy):
        t = np.zeros(np.broadcast(x0, dx).shape)
        for _ in range(CAST_STEPS):
            d = self._at(x0 + t * dx, y0 + t * dy)
            step = np.where(d > HIT, np.maximum(d, 0.02), 0.0)
            if not step.any():
                break
            t = np.minimum(t + step, inputs.R_MAX)
        return t


class Line:
    """The race line file, sampled by distance along the lap. Closed."""

    def __init__(self, xy, speed, left, right, ramps=None, brake: float = 3.0):
        xy = np.asarray(xy, dtype=np.float64)
        n = len(xy)
        cols = [np.asarray(c, dtype=np.float64) for c in
                (speed, left, right)]
        if xy.ndim != 2 or xy.shape[1] != 2 or n < 8 or any(c.shape != (n,) for c in cols):
            raise ValueError('a racing line needs at least 8 points, and one speed and width for each')
        if not (np.isfinite(xy).all() and all(np.isfinite(c).all() for c in cols)):
            raise ValueError('the racing line is not finite')
        if np.hypot(*(xy[-1] - xy[0])) < 1e-6:                       # drop a repeated first point
            xy, cols = xy[:-1], [c[:-1] for c in cols]
        seg = np.hypot(*(np.roll(xy, -1, axis=0) - xy).T)
        self.length = float(seg.sum())
        self.s = np.concatenate([[0.0], np.cumsum(seg)])
        t = np.roll(xy, -1, axis=0) - np.roll(xy, 1, axis=0)
        heading = np.unwrap(np.arctan2(t[:, 1], t[:, 0]))
        turn = heading[0] + 2 * math.pi * round((math.atan2(*t[0][::-1]) + self._winding(t) - heading[0]) / (2 * math.pi))
        curvature = np.gradient(np.concatenate([heading, [turn]]))[:-1] / np.maximum(seg, 1e-6)
        self.xy = xy
        slope, bank, most = slopes.along_line([] if ramps is None else ramps, xy, np.arctan2(t[:, 1], t[:, 0]))
        speed = slopes.plan_speed(cols[0], slope, most, seg, brake)
        self.table = np.column_stack([xy, speed, curvature, cols[1], cols[2], slope, bank])                  # the order of LINE
        self.most = np.append(most, most[0])                         # m/s: faster than this, a crest throws the car
        self.table = np.vstack([self.table, self.table[:1]])
        self.hint = None

    @staticmethod
    def _winding(t):
        a = np.arctan2(t[:, 1], t[:, 0])
        return float(np.sum((np.diff(np.append(a, a[0])) + math.pi) % (2 * math.pi) - math.pi))

    @classmethod
    def load(cls, csv_path, view: MapView, brake: float = 3.0):
        """raceline_profiled.csv (x, y, speed), with the room to each wall measured on the map."""
        rows = np.loadtxt(csv_path, delimiter=',', skiprows=1, ndmin=2)
        left, right = free_widths(rows[:, :2], view.grid)
        return cls(rows[:, :2], rows[:, 2], left, right, view.ramps, brake)

    def locate(self, x: float, y: float) -> float:
        """Distance along the lap of the closest point, m, looking near the last one first."""
        n = len(self.xy)
        idx = np.arange(n)
        if self.hint is not None:
            near = (self.hint + np.arange(-40, 41)) % n
            if np.hypot(self.xy[near, 0] - x, self.xy[near, 1] - y).min() < 1.0:
                idx = near
        a, b = self.xy[idx], self.xy[(idx + 1) % n]
        ab = b - a
        t = np.clip(((x - a[:, 0]) * ab[:, 0] + (y - a[:, 1]) * ab[:, 1]) / np.maximum((ab ** 2).sum(1), 1e-12), 0, 1)
        k = int(np.argmin(np.hypot(a[:, 0] + t * ab[:, 0] - x, a[:, 1] + t * ab[:, 1] - y)))
        self.hint = int(idx[k])
        return float(self.s[self.hint] + t[k] * (self.s[self.hint + 1] - self.s[self.hint]))

    def ahead(self, x: float, y: float, yaw: float):
        """((COURSE_ROWS, LINE_POINTS) in SI units, in the car's frame, distance along the lap)."""
        s0 = self.locate(x, y)
        s = (s0 + inputs.LINE_AT) % self.length
        out = np.stack([np.interp(s, self.s, self.table[:, k]) for k in range(self.table.shape[1])])
        dx, dy = out[0] - x, out[1] - y
        c, sn = math.cos(yaw), math.sin(yaw)
        out[0], out[1] = c * dx + sn * dy, -sn * dx + c * dy
        return out, s0

    def near(self, x: float, y: float, yaw: float, s0: float, length: float = 10.0, spacing: float = 0.2) -> np.ndarray:
        """(N, 5): x, y in the car's frame, curvature, slope and the fastest speed for a crest, evenly spaced from the
        closest point `s0` on. For the guard."""
        s = (s0 + np.arange(0.0, length + 1e-9, spacing)) % self.length
        px, py, v, slope = (np.interp(s, self.s, self.table[:, k]) for k in (0, 1, 3, 6))
        k = np.searchsorted(self.s, s, side='right') - 1
        most = np.minimum(self.most[k], self.most[np.minimum(k + 1, len(self.most) - 1)])
        c, sn = math.cos(yaw), math.sin(yaw)
        return np.column_stack([c * (px - x) + sn * (py - y), -sn * (px - x) + c * (py - y), v, slope, most])
