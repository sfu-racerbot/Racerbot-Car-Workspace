"""What the course map's ramps do to the car: which beams hit the floor, and how fast the line may be. No ROS.

A LiDAR 11 cm up sees a ramp as a wall across the track, and from the ramp it looks over the real walls. The map knows
where every ramp is (ramp_support, <map>_ramps.yaml), so from the car's place each beam's meeting with the ground can be
worked out. Those beams are marked as floor for the network, and the guard does not brake for them. Anything that reads
clearly nearer than the ground does is still something in the way.

Without a ramp file, or without a position, nothing here applies and the guard treats a ramp as a wall: the car stops.
Ramps are ramp_support.geometry.as_array rows: x, y, cos, sin, up, top, down, height, half width.
"""
import math

import numpy as np

G = 9.81
WALL_HEIGHT = 0.30                              # m: a beam higher than this over the ground has passed over the wall
FLOOR_NEARER, FLOOR_FURTHER = 0.75, 1.30        # a beam that reads within these shares of its floor distance is floor
FLOOR_SLACK = 0.10                              # m more, each way
JUMP_PLANNED, JUMP_MOST = 0.15, 0.50            # m the wheels may leave the ground for after a crest: planned, and at the most


def height(ramps, x, y):
    """Ground height (m) at map points."""
    x, y = np.asarray(x, dtype=float)[..., None], np.asarray(y, dtype=float)[..., None]
    u, v, r = _local(ramps, x, y)
    z = np.minimum(np.minimum(u * r[7] / r[4], (r[4] + r[5] + r[6] - u) * r[7] / r[6]), r[7])
    return np.where(np.abs(v) <= r[8], np.clip(z, 0.0, None), 0.0).max(axis=-1, initial=0.0)


def _local(ramps, x, y):
    r = np.asarray(ramps, dtype=float).T                                 # columns, one entry per ramp
    dx, dy = x - r[0], y - r[1]
    return r[2] * dx + r[3] * dy, -r[3] * dx + r[2] * dy, r


def attitude(ramps, x: float, y: float, yaw: float, wheelbase: float, track: float = 0.23):
    """(height of the rear axle, nose up, left up) of a car standing with its rear axle at (x, y)."""
    c, s, nose = math.cos(yaw), math.sin(yaw), 0.0
    for _ in range(3):
        ahead = wheelbase * math.cos(nose)
        px = np.array([ahead, ahead, 0.0, 0.0]) * c - np.array([1, -1, 1, -1]) * track / 2 * s + x
        py = np.array([ahead, ahead, 0.0, 0.0]) * s + np.array([1, -1, 1, -1]) * track / 2 * c + y
        fl, fr, rl, rr = height(ramps, px, py)
        nose = math.asin(min(max(((fl + fr) - (rl + rr)) / 2 / wheelbase, -1.0), 1.0))
    return (rl + rr) / 2, nose, math.atan2((fl + rl - fr - rr) / 2, track)


def look(ramps, walls, x: float, y: float, yaw: float, angles, laser_x: float, laser_z: float, wheelbase: float, reach: float):
    """(what the LiDAR should read, distance to the ground or inf), one per beam, from the rear axle's place on the map.

    walls: the flat map's reading for the same beams (MapView.expected_scan). A beam that passes over its wall reads `reach`.
    """
    z0, nose, left = attitude(ramps, x, y, yaw, wheelbase)
    a = np.asarray(angles, dtype=float)
    # Slope of each beam: metres up per metre along the map, for a car nose up and left side up.
    rise = np.cos(a) * math.sin(nose) + np.sin(a) * math.cos(nose) * math.sin(left)
    rise = rise / np.sqrt(np.maximum(1.0 - rise ** 2, 1e-6))
    ahead = laser_x * math.cos(nose) - laser_z * math.sin(nose)
    ox, oy = x + ahead * math.cos(yaw), y + ahead * math.sin(yaw)
    oz = z0 + laser_x * math.sin(nose) + laser_z * math.cos(nose)
    c, s = np.cos(yaw + a), np.sin(yaw + a)
    ground = _ground(ramps, ox, oy, oz, c, s, rise)
    walls = np.asarray(walls, dtype=float)
    over = oz + rise * walls > height(ramps, ox + walls * c, oy + walls * s) + WALL_HEIGHT
    seen = np.minimum(np.where(over, reach, walls), ground)
    return np.minimum(seen, reach), np.where(ground < np.where(over, reach, walls), ground, np.inf)


def _ground(ramps, x0, y0, z0, c, s, m):
    """Map distance to the ground along each beam: the flat floor, or one of a ramp's three faces."""
    with np.errstate(divide='ignore', invalid='ignore'):
        flat = np.where(m < -1e-9, -z0 / m, np.inf)
        near = np.where(np.isfinite(flat), flat, 0.0)
        best = np.where(np.isfinite(flat) & (height(ramps, x0 + near * c, y0 + near * s) <= 1e-4), flat, np.inf)
        for rx, ry, rc, rs, up, top, down, h, hw in np.asarray(ramps, dtype=float):
            u0, v0 = rc * (x0 - rx) + rs * (y0 - ry), -rs * (x0 - rx) + rc * (y0 - ry)
            du, dv, length = rc * c + rs * s, -rs * c + rc * s, up + top + down
            for a, b, lo, hi in ((0.0, h / up, 0.0, up), (h, 0.0, up, up + top), (length * h / down, -h / down, up + top, length)):
                rate = m - b * du
                t = np.where(rate < -1e-9, (a + b * u0 - z0) / rate, np.inf)
                u, v = u0 + t * du, v0 + t * dv
                ok = (rate < -1e-9) & (hi > lo) & (t >= 0) & (u >= lo - 1e-6) & (u <= hi + 1e-6) & (np.abs(v) <= hw)
                best = np.where(ok & (t < best), t, best)
    return best


def is_floor(ranges, valid, ground):
    """(beams,) bool: a return that is where the ground is."""
    with np.errstate(invalid='ignore'):
        return np.asarray(valid, dtype=bool) & np.isfinite(ground) & (ranges > FLOOR_NEARER * ground - FLOOR_SLACK) & (
            ranges < FLOOR_FURTHER * ground + FLOOR_SLACK)


def along_line(ramps, xy, heading):
    """(slope, bank, fastest speed) at each point of a closed line: rise per metre forwards and to the left, and the speed
    at which the wheels leave the ground for JUMP_MOST at a crest there (inf elsewhere)."""
    xy, heading = np.asarray(xy, dtype=float), np.asarray(heading, dtype=float)
    slope, bank, most = np.zeros(len(xy)), np.zeros(len(xy)), np.full(len(xy), np.inf)
    for r in np.asarray(ramps, dtype=float).reshape(-1, 9):
        x, y, c, s, up, top, down, h, hw = r
        u, v = c * (xy[:, 0] - x) + s * (xy[:, 1] - y), -s * (xy[:, 0] - x) + c * (xy[:, 1] - y)
        on = np.abs(v) <= hw
        rise = np.where((u > 0) & (u < up), h / up, np.where((u > up + top) & (u < up + top + down), -h / down, 0.0)) * on
        turn = heading - math.atan2(s, c)
        slope, bank = slope + rise * np.cos(turn), bank - rise * np.sin(turn)
        # A crest falls away under the wheels. A jump of length J over a break of `fall` rad needs v^2 = g J / (2 fall).
        for at, fall in (((up, h / up + h / down),) if top < 0.4 else ((up, h / up), (up + top, h / down))):
            crest = on & (np.abs(u - at - top / 2 * (top < 0.4)) < 0.35)
            most[crest] = np.minimum(most[crest], math.sqrt(G * JUMP_MOST / (2 * math.atan(fall))))
    return slope, bank, most


def plan_speed(speed, slope, most, step, brake: float, speed_up: float = 4.0):
    """The planned speed of a closed line, brought down for its ramps: crests taken at the planned jump, and room to brake
    for whatever comes at the foot of a descent, where gravity takes part of the brakes. step: m to the next point."""
    out = np.minimum(np.asarray(speed, dtype=float), most * math.sqrt(JUMP_PLANNED / JUMP_MOST))
    if not (np.any(slope) or np.isfinite(most).any()):
        return out
    step = np.broadcast_to(np.asarray(step, dtype=float), out.shape)
    slow = np.maximum(brake + G * np.asarray(slope), 0.3)
    fast = np.maximum(speed_up - G * np.asarray(slope), 0.3)
    n = len(out)
    for k in range(2 * n - 1, -1, -1):
        i, j = k % n, (k + 1) % n
        out[i] = min(out[i], math.sqrt(out[j] ** 2 + 2 * step[i] * slow[i]))
    for k in range(2 * n):
        i, j = k % n, (k + 1) % n
        out[j] = min(out[j], math.sqrt(out[i] ** 2 + 2 * step[i] * fast[i]))
    return out
