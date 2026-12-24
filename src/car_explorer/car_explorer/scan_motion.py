"""How far the car really moved, from its LiDAR alone: no ROS, no map, no wheel speed.

``track_motion`` follows a short, nearly straight run scan by scan (point-to-line matching against a recent key
scan). ``heading_change`` compares two scans taken at about the same place. Both refuse, with a reason, when the room
cannot answer the question: a bare corridor does not show how fast a car drives along it.
"""

from __future__ import annotations

import math

import numpy as np

MAX_RANGE = 10.0          # m
KEY_DISTANCE = 0.30       # m moved before a new key scan
MATCH_BEAMS = 6           # beams searched either side of a point's bearing in the key scan
GATE = 0.25               # m, a match further than this is not one
MIN_POINTS = 60
MIN_FORWARD_POINTS = 12   # points on surfaces that face the car: they carry the forward motion


class MotionError(ValueError):
    pass


def _points(scan, stride=3):
    """(points, bearings index) of a scan's valid returns in the LiDAR's frame, every ``stride`` beams."""
    r = scan.ranges
    keep = np.zeros(len(r), bool)
    keep[::stride] = True
    ok = np.isfinite(r) & (r > 0.15) & (r <= MAX_RANGE) & keep
    a = scan.angle_min + np.flatnonzero(ok) * scan.angle_increment
    return np.column_stack((r[ok] * np.cos(a), r[ok] * np.sin(a)))


class _Key:
    """A scan to match against: its points in beam order with the surface normal at each."""

    def __init__(self, scan):
        r = np.asarray(scan.ranges, float)
        self.angle_min, self.inc, self.n = scan.angle_min, scan.angle_increment, len(r)
        a = self.angle_min + np.arange(self.n) * self.inc
        ok = np.isfinite(r) & (r > 0.15) & (r <= MAX_RANGE)
        safe = np.where(ok, r, 0.0)
        self.xy = np.column_stack((safe * np.cos(a), safe * np.sin(a)))
        # The normal from a line through the neighbours up to 5 beams away, where they are one surface.
        lo, hi = np.clip(np.arange(self.n) - 5, 0, self.n - 1), np.clip(np.arange(self.n) + 5, 0, self.n - 1)
        d = self.xy[hi] - self.xy[lo]
        length = np.hypot(d[:, 0], d[:, 1])
        middle = 0.5 * (self.xy[hi] + self.xy[lo]) - self.xy
        flat = np.hypot(middle[:, 0], middle[:, 1]) < 0.05
        self.ok = ok & ok[lo] & ok[hi] & (length > 1e-3) & (length < 0.8) & flat
        length = np.where(length > 1e-3, length, 1.0)
        self.normal = np.column_stack((-d[:, 1] / length, d[:, 0] / length))

    def match(self, pts):
        """(index of the key point nearest each point, or -1)."""
        bearing = np.arctan2(pts[:, 1], pts[:, 0])
        base = np.rint((bearing - self.angle_min) / self.inc).astype(int)
        best, dist = np.full(len(pts), -1), np.full(len(pts), GATE)
        for k in range(-MATCH_BEAMS, MATCH_BEAMS + 1):
            j = base + k
            inside = (j >= 0) & (j < self.n)
            jj = np.where(inside, j, 0)
            d = np.hypot(self.xy[jj, 0] - pts[:, 0], self.xy[jj, 1] - pts[:, 1])
            better = inside & self.ok[jj] & (d < dist)
            best[better], dist[better] = jj[better], d[better]
        return best


def _align(key, pts, guess):
    """The pose (x, y, yaw) of ``pts``' scanner in the key's frame, from ``guess``."""
    x, y, yaw = guess
    for turn in range(12):
        c, s = math.cos(yaw), math.sin(yaw)
        world = np.column_stack((x + c * pts[:, 0] - s * pts[:, 1], y + s * pts[:, 0] + c * pts[:, 1]))
        index = key.match(world)
        hit = index >= 0
        if hit.sum() < MIN_POINTS:
            raise MotionError('too few walls or objects in view')
        n, q, p = key.normal[index[hit]], key.xy[index[hit]], world[hit]
        off = np.einsum('ij,ij->i', n, p - q)
        w = 1.0 / np.maximum(1.0, np.abs(off) / 0.03)       # Huber: a moving person is not the room
        lever = n[:, 1] * (p[:, 0] - x) - n[:, 0] * (p[:, 1] - y)
        jac = np.column_stack((n, lever))
        ahead = np.abs(n[:, 0] * math.cos(yaw) + n[:, 1] * math.sin(yaw)) > 0.7
        if ahead.sum() < MIN_FORWARD_POINTS:
            raise MotionError('nothing ahead to measure against; point the car at a wall or stand a board across the end')
        step = np.linalg.solve(jac.T @ (jac * w[:, None]) + 1e-9 * np.eye(3), -jac.T @ (w * off))
        x, y, yaw = x + step[0], y + step[1], yaw + step[2]
        if np.abs(step).max() < 1e-4:
            break
    return np.array([x, y, yaw])


def _compose(a, b):
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], a[2] + b[2]])


def track_motion(scans):
    """(times, poses) of the scanner over ``scans`` [(seconds, Scan), ...], in the first scan's frame."""
    if len(scans) < 3:
        raise MotionError('fewer than 3 scans')
    key, key_pose = _Key(scans[0][1]), np.zeros(3)
    times, poses, rel = [scans[0][0]], [np.zeros(3)], np.zeros(3)
    for when, scan in scans[1:]:
        dt = when - times[-1]
        if len(poses) >= 2:
            pace = (poses[-1] - poses[-2]) / max(times[-1] - times[-2], 1e-6)
            c, s = math.cos(key_pose[2]), math.sin(key_pose[2])
            guess = rel + dt * np.array([c * pace[0] + s * pace[1], -s * pace[0] + c * pace[1], pace[2]])
        else:
            guess = rel
        rel = _align(key, _points(scan), guess)
        pose = _compose(key_pose, rel)
        times.append(when)
        poses.append(pose)
        if math.hypot(rel[0], rel[1]) > KEY_DISTANCE:
            key, key_pose, rel = _Key(scan), pose, np.zeros(3)
    return np.asarray(times), np.asarray(poses)


def heading_change(before, after, window=math.radians(40.0)):
    """How far the scanner turned (rad, left positive, within ``window``) between two scans from about one place."""
    a = np.where(np.isfinite(before.ranges) & (before.ranges < MAX_RANGE), before.ranges, np.nan)
    b = np.where(np.isfinite(after.ranges) & (after.ranges < MAX_RANGE), after.ranges, np.nan)
    if len(a) != len(b):
        raise MotionError('the two scans have different sizes')
    most = int(window / before.angle_increment)
    shifts = np.arange(-most, most + 1, 2)
    cost = np.full(len(shifts), np.inf)
    for i, k in enumerate(shifts):
        # Turning left by k beams moves everything k beams to the right: after[j] = before[j + k].
        x, y = (a[k:], b[:len(b) - k]) if k >= 0 else (a[:k], b[-k:])
        gap = np.abs(x - y)
        gap = gap[np.isfinite(gap)]
        if len(gap) >= MIN_POINTS:
            cost[i] = float(np.mean(np.minimum(gap, 0.5)))
    if not np.isfinite(cost).any():
        raise MotionError('too few walls or objects in view')
    best = int(np.argmin(cost))
    if not cost[best] < 0.6 * np.median(cost[np.isfinite(cost)]):
        raise MotionError('the room looks the same in every direction')
    return float(shifts[best] * before.angle_increment)
