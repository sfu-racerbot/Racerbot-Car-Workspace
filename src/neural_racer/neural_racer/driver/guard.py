"""The last check before a command goes out: an emergency brake for something in the car's path. No ROS.

It is not a second driver. It never steers for the network, and it leaves the speed alone unless the car could no
longer stop for what the LiDAR sees on every path it could still take. What it does, in order:

    1. stop on a broken scan or a broken network output
    2. hold the steering to the limit, the speed to the cap and the steering to the servo's own rate
    3. cap the speed at one the car can stop from, before whatever is on its path (gap_follow's own formulas). Its
       paths are the arcs it could steer now and, when it knows where it is, the racing line ahead: on a fast bend
       every fixed arc ends in a wall that the car is about to turn away from, and braking for that wall is what kept
       the older safety layer slow. The racing line counts only while the LiDAR sees it clear for the car's whole body,
       and only up to a speed from which every corner on it can still be made.
    4. cap the speed for the bend it is steering, at the grip measured for this floor
"""
import math
from dataclasses import dataclass, replace

import numpy as np

from gap_follow import gap_logic


@dataclass(frozen=True)
class GuardConfig:
    max_speed: float = 1.0                      # m/s, set by the speed ladder
    steer_limit: float = 0.33                   # rad
    steer_rate: float = 3.0                     # rad/s
    wheelbase: float = 0.36
    half_width: float = 0.155                   # m, gap_follow.yaml car_width / 2
    side_margin: float = 0.03                   # m each side of the body
    car_length: float = 0.58
    laser_x: float = 0.26
    laser_z: float = 0.11                       # m above the floor
    reserve: float = 0.10                       # m still free after stopping
    brake: float = 3.0                          # m/s^2, never above what this floor was measured to give
    brake_delay: float = 0.25                   # s
    look: float = 10.0                          # m; must cover a stop from max_speed
    reach: float = 0.25                         # rad of further steering credited, if the car could hold it
    max_lateral_accel: float = 2.5              # m/s^2, from the venue file, or the car's own
    creep_speed: float = 0.4                    # m/s away from a wall alongside, when the body itself is free
    creep_length: float = 0.5
    max_invalid: float = 0.5                    # share of beams that may be missing
    rear: float = 0.13                          # m of body behind the rear axle
    join: float = 1.0                           # m over which the car comes back onto the racing line
    max_off_line: float = 0.6                   # m from the line beyond which it is not the car's path

    def fastest(self) -> float:
        """m/s from which it can still stop within what it looks at."""
        late = self.brake * self.brake_delay
        return math.sqrt(late ** 2 + 2.0 * self.brake * (self.look - self.reserve)) - late

    def problem(self) -> str | None:
        """Why this guard must not be used, or None."""
        need = self.max_speed * self.brake_delay + self.max_speed ** 2 / (2 * self.brake) + self.reserve
        if self.look < need:
            return f'looks {self.look:.1f} m ahead, but a stop from {self.max_speed:.1f} m/s takes {need:.1f} m'
        for name in ('steer_limit', 'steer_rate', 'wheelbase', 'half_width', 'car_length', 'brake', 'max_lateral_accel'):
            if not (math.isfinite(getattr(self, name)) and getattr(self, name) > 0.0):
                return f'{name} must be positive'
        if not 0.0 <= self.creep_speed <= 0.5:
            return 'creep_speed must be within 0 and 0.5 m/s'
        return None


@dataclass(frozen=True)
class Verdict:
    steering: float
    speed: float
    stop: str | None = None                     # the reason, when the car must stop
    held_by: str = 'network'                    # what set the speed: network, brake, creep, grip or cap
    free: float = math.inf                      # m free along the path


def line_speed(cfg: GuardConfig, line, measured_speed, ranges, valid, angles, braking: bool = False) -> tuple[float, float]:
    """(fastest speed at which the racing line is still open to the car, m of it that is clear); (0, 0) when it is not.

    line: Line.near's rows: x, y (car's frame), curvature, slope, crest speed; the first point the closest one to the car.
    braking: the last command was already well under the measured speed, so the brakes have been told and need no delay.
    """
    line = np.asarray(line, dtype=np.float64)
    off = line[0, :2]
    start = math.atan2(line[1, 1] - line[0, 1], line[1, 0] - line[0, 0])
    if math.hypot(*off) > cfg.max_off_line or abs(start) > 0.7:
        return 0.0, 0.0
    step = np.hypot(*np.diff(line[:, :2], axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(step)])
    path = line[:, :2] - off * np.exp(-s / cfg.join)[:, None]            # from where the car is, back onto the line
    d = np.gradient(path, axis=0)
    c, sn = d[:, 0] / np.hypot(*d.T), d[:, 1] / np.hypot(*d.T)
    use = valid.astype(bool) & (ranges < s[-1] + 1.0)
    px, py = cfg.laser_x + ranges[use] * np.cos(angles[use]), ranges[use] * np.sin(angles[use])
    dx, dy = px[None] - path[:, :1], py[None] - path[:, 1:]
    along, across = c[:, None] * dx + sn[:, None] * dy, np.abs(-sn[:, None] * dx + c[:, None] * dy)
    inside = (across < cfg.half_width) & (along > -cfg.rear) & (along < cfg.car_length - cfg.rear)
    hit = np.flatnonzero(inside.sum(axis=1) >= 2)                        # one beam alone is a speck, not a thing
    free = s[-1] if len(hit) == 0 else s[max(hit[0] - 1, 0)]
    late = 0.0 if braking else measured_speed * cfg.brake_delay
    # Every corner on the line must still be makeable: its own limit on this floor, plus what braking until there takes off.
    limit = np.minimum(cfg.max_lateral_accel / np.maximum(np.abs(line[:, 2]), 1e-3), line[:, 4] ** 2)
    corners = np.sqrt(limit
                      + 2.0 * cfg.brake * np.maximum(s - late, 0.0)).min()
    if len(hit) == 0:                                                    # beyond the end of the line: must be able to stop
        return float(min(corners, math.sqrt(2.0 * cfg.brake * free))), float(free)
    return float(min(corners, gap_logic.braking_speed_limit(free, cfg.reserve, cfg.brake, cfg.max_speed, cfg.brake_delay))), float(free)


def check(cfg: GuardConfig, steering, speed, prev_steering, measured_speed, ranges, valid, angles, dt, line=None,
          prev_speed=math.inf, floor=None) -> Verdict:
    """`ranges` in metres with `valid` flags, at `angles` from straight ahead (every beam, not the network's bins).

    line: the racing line as line_speed takes it, only while localization is trusted; None without a map.
    floor: beams that read the ground of a mapped ramp, and so are nothing to stop for.
    """
    if valid.mean() < 1.0 - cfg.max_invalid:
        return Verdict(0.0, 0.0, 'too many LiDAR beams missing')
    if not all(math.isfinite(v) for v in (steering, speed, prev_steering, measured_speed, dt)) or dt < 0.0:
        return Verdict(0.0, 0.0, 'the network or the clock gave a broken number')
    if floor is not None:
        ranges, valid = np.where(floor, cfg.look + 1.0, ranges), valid | floor
    if line is not None:                                                 # downhill, gravity takes its part of the brakes
        need = measured_speed * cfg.brake_delay + measured_speed ** 2 / cfg.brake + 1.0
        down = min(float(line[:max(int(need / 0.2), 1), 3].min()), 0.0)
        cfg = replace(cfg, brake=max(cfg.brake + 9.81 * down, 0.5)) if down < 0.0 else cfg
    asked = min(max(steering, -cfg.steer_limit), cfg.steer_limit)
    step = cfg.steer_rate * min(dt, 0.1)
    steer = min(max(asked, prev_steering - step), prev_steering + step)
    caps = {'network': max(speed, 0.0), 'cap': cfg.max_speed}

    front = np.abs(angles) <= math.pi / 2 + 1e-9
    r, v, a = ranges[front], valid[front], angles[front]
    arcs = (asked, steer) if asked != steer else (steer,)
    # The best path it could still take, to either side, that the tyres can hold at this speed.
    free = max(gap_logic.escape_arc_clearance(
        r, v, a, arcs, cfg.reach, side, max(measured_speed, 0.0), cfg.steer_rate, cfg.brake_delay,
        cfg.max_lateral_accel, cfg.half_width + cfg.side_margin, cfg.car_length, cfg.wheelbase, cfg.laser_x, 0.0,
        cfg.look, cfg.steer_limit) for side in (1.0, -1.0))
    # escape_arc_clearance charges the distance driven before a tighter arc is reached, so it can go below zero.
    caps['brake'] = gap_logic.braking_speed_limit(max(free, 0.0) if math.isfinite(free) else free, cfg.reserve, cfg.brake,
                                                  cfg.max_speed, cfg.brake_delay)
    if line is not None and caps['brake'] < min(caps['network'], caps['cap']):
        fast, along = line_speed(cfg, line, max(measured_speed, 0.0), r, v, a, prev_speed < measured_speed - 0.3)
        if fast > caps['brake']:
            caps['brake'], free = fast, along
    if caps['brake'] <= 0.0 and cfg.creep_speed > 0.0:
        body = [gap_logic.body_arc_free_distance(r, v, a, math.tan(s) / cfg.wheelbase, cfg.half_width, cfg.car_length,
                                                 cfg.wheelbase, cfg.laser_x, 0.0, max_length=cfg.creep_length) for s in arcs]
        if min(body) == math.inf:
            del caps['brake']
            caps['creep'] = cfg.creep_speed
    bend = abs(math.tan(steer)) / cfg.wheelbase
    if bend > 1e-9:
        caps['grip'] = math.sqrt(cfg.max_lateral_accel / bend)
    by = min(caps, key=caps.get)
    return Verdict(steer, caps[by], None, by, free)
