"""Ramps for the simulated car: height, tilt, gravity, crests, wall tops and beams that hit the floor.

The gym is flat. With a :class:`Terrain`, ``FidelityPlant`` adds what a ramp changes, on top of the same
calibrated car; without one, none of this runs and every flat result is what it was.

* **Attitude.** Each axle rides on the ground under it through a spring and damper (one vertical state per
  axle), so the car pitches as each axle meets the slope, and leaves the ground over a crest taken fast. Roll
  follows the height difference between the left and right wheels.
* **Lean.** In a corner the body, LiDAR and IMU with it, leans outward on its springs: ``lean`` per m/s^2 of cornering,
  as the gyros of both cars recorded it. The inside beams rise and the outside ones drop.
* **Forces.** Gravity along and across the slope acts on the car's speed and slip. Each axle's tyre force
  scales with the load on it: light over a crest, nothing in the air.
* **Speed loop.** The VESC's speed loop has an integral, so a climb slows the car only until it has built up
  the extra current (``grade_settle_s``). Its measured acceleration and braking limits still bound the motor,
  so braking downhill takes longer and climbing accelerates less.
* **Beams.** The LiDAR's scan plane tilts with the car. A beam ends at the first of: the ground, another car's
  body (a box standing on the ground under it), or a wall it does not pass over.

Position is the map position: driving along a slope covers cos(slope) of the distance on the map.

Not modelled: a second level (a track that passes under a bridge), the sides of a ramp narrower than the track,
the underbody touching a crest, and weight transfer from the slope itself (h/L x slope, 3 % at 15 %).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numba import njit

from ramp_support.geometry import DEFAULT_WALL_HEIGHT, as_array, heights

from .exact_lidar import _cast_cells

G = 9.81
HOLD_SPEED = 0.1     # m/s: slower than this with zero commanded, the car is stopped
HIT_NONE, HIT_WALL, HIT_GROUND, HIT_CAR = 0, 1, 2, 3


@dataclass(frozen=True)
class TerrainConfig:
    """Everything about the slope model that is not the ramp. ASSUMED means nobody has measured it on our cars."""

    wall_height: float = DEFAULT_WALL_HEIGHT   # m above the ground they stand on
    lidar_height: float = 0.11                 # m above the ground, car level (car 1: 0.14, tape, 2026-12-21)
    track_width: float = 0.23                  # m between left and right tyre centres (car 2: 0.27 outer less a tyre)
    suspension_hz: float = 5.0                 # ASSUMED: bounce frequency of each axle
    suspension_damping: float = 0.5            # ASSUMED: fraction of critical
    lean: float = math.radians(1.0)            # rad of outward body lean per m/s^2 of cornering (five runs, 2026-11-11)
    lean_max: float = math.radians(5.5)        # rad, where the recorded lean levels off
    lean_s: float = 0.05                       # s it lags the cornering
    grade_settle_s: float = 0.2                # ASSUMED: the VESC speed loop's integral takes up a slope this fast
    holds_when_stopped: bool = True            # ASSUMED: commanded zero, the drivetrain holds the car on the slope
    body_bottom: float = 0.03                  # m: the other car's body as a box standing on the ground
    body_top: float = 0.18

    def __post_init__(self):
        for name in ("wall_height", "lidar_height", "track_width", "suspension_hz", "suspension_damping",
                     "grade_settle_s"):
            value = getattr(self, name)
            if not (value > 0.0 and not math.isnan(value)):
                raise ValueError(f"{name} must be > 0, got {value!r}")
        if not (0.0 <= self.lean < math.inf and 0.0 <= self.lean_max < math.pi / 4 and self.lean_s > 0.0):
            raise ValueError("lean must be >= 0, lean_max below 45 degrees and lean_s > 0")
        if not 0.0 <= self.body_bottom < self.body_top:
            raise ValueError("need 0 <= body_bottom < body_top")


@dataclass(frozen=True)
class Terrain:
    ramps: tuple = ()
    config: TerrainConfig = field(default_factory=TerrainConfig)

    def __post_init__(self):
        object.__setattr__(self, "ramps", tuple(self.ramps))
        object.__setattr__(self, "array", as_array(self.ramps))

    def height(self, x, y):
        return heights(self.ramps, x, y)


@njit(cache=True)
def _height(ramps, x, y):
    out = 0.0
    for k in range(ramps.shape[0]):
        rx, ry, c, s, up, top, down, h, hw = ramps[k]
        dx, dy = x - rx, y - ry
        if abs(-s * dx + c * dy) > hw:
            continue
        u = c * dx + s * dy
        z = min(u * h / up, (up + top + down - u) * h / down, h)
        if z > out:
            out = z
    return out


@njit(cache=True)
def rotation(yaw, nose_up, left_up):
    """Body to map: Rz(yaw) Ry(-nose_up) Rx(left_up); columns are the car's forward, left and up."""
    cy, sy, cp, sp, cr, sr = (np.cos(yaw), np.sin(yaw), np.cos(nose_up), np.sin(nose_up), np.cos(left_up),
                              np.sin(left_up))
    return np.array([[cy * cp, -cy * sp * sr - sy * cr, -cy * sp * cr + sy * sr],
                     [sy * cp, -sy * sp * sr + cy * cr, -sy * sp * cr - cy * sr],
                     [sp, cp * sr, cp * cr]])


@njit(cache=True)
def _ground_distance(ramps, x0, y0, z0, c, s, m, limit):
    """Map distance along a ray (heading c, s; climbing m per metre) to where it first meets the ground, else inf.
    Exact: every ramp face and the floor are planes."""
    best = np.inf
    if m < 0.0:
        t = -z0 / m
        if t < limit and _height(ramps, x0 + t * c, y0 + t * s) <= 1e-6:
            best = t
    for k in range(ramps.shape[0]):
        rx, ry, rc, rs, up, top, down, h, hw = ramps[k]
        dx, dy = x0 - rx, y0 - ry
        u0, v0 = rc * dx + rs * dy, -rs * dx + rc * dy
        du, dv = rc * c + rs * s, -rs * c + rc * s
        length = up + top + down
        for face in range(3):
            if face == 0:
                a, b, lo, hi = 0.0, h / up, 0.0, up
            elif face == 1:
                a, b, lo, hi = h, 0.0, up, up + top
            else:
                a, b, lo, hi = length * h / down, -h / down, up + top, length
            rate = m - b * du
            if hi <= lo or rate >= 0.0:      # the ray does not close on this face from above
                continue
            t = (a + b * u0 - z0) / rate
            if t < 0.0 or t >= best:
                continue
            u, v = u0 + t * du, v0 + t * dv
            if lo - 1e-9 <= u <= hi + 1e-9 and abs(v) <= hw:
                best = t
        # the sides of the ramp, where a beam reaches it from beside
        if abs(v0) > hw and dv != 0.0:
            t = (np.sign(v0) * hw - v0) / dv
            if 0.0 < t < best:
                u = u0 + t * du
                z = min(u * h / up, (length - u) * h / down, h)
                if z0 + m * t < z:
                    best = t
    return best


@njit(cache=True)
def _box_distance(origin, direction, centre, axes, half):
    """Distance along a unit ray to a box (axes: columns forward, left, up), else inf."""
    near, far = -np.inf, np.inf
    for k in range(3):
        o = d = 0.0
        for j in range(3):
            o += axes[j, k] * (origin[j] - centre[j])
            d += axes[j, k] * direction[j]
        if abs(d) < 1e-12:
            if abs(o) > half[k]:
                return np.inf
            continue
        a, b = (-half[k] - o) / d, (half[k] - o) / d
        if a > b:
            a, b = b, a
        near, far = max(near, a), min(far, b)
    if near > far or far <= 0.0:
        return np.inf
    return max(near, 0.0)


@njit(cache=True)
def _cast(origin, directions, ramps, wall_height, walls, map_info, eps, max_range, boxes, free, wall_offset):
    """``cast``, compiled. An empty ``free`` means gym's own walls."""
    exact = free.shape[0] > 0
    ox, oy, oc, os_, rows, cols, res = map_info
    n = directions.shape[0]
    ranges = np.full(n, max_range)
    kinds = np.zeros(n, dtype=np.int8)
    for i in range(n):
        dx, dy, dz = directions[i]
        flat = np.sqrt(dx * dx + dy * dy)
        flat = max(flat, 1e-9)
        c, s, m = dx / flat, dy / flat, dz / flat
        limit, kind = max_range * flat, HIT_NONE
        t = _ground_distance(ramps, origin[0], origin[1], origin[2], c, s, m, limit)
        if t < limit:
            limit, kind = t, HIT_GROUND
        for k in range(boxes.shape[0]):
            b = _box_distance(origin, directions[i], boxes[k, :3], boxes[k, 3:12].copy().reshape(3, 3), boxes[k, 12:15])
            if b * flat < limit:
                limit, kind = b * flat, HIT_CAR
        t = 0.0
        while t < limit:
            px, py = origin[0] + t * c - ox, origin[1] + t * s - oy
            col, row = px * oc + py * os_, -px * os_ + py * oc
            if col < 0.0 or row < 0.0 or col >= cols * res or row >= rows * res:
                break
            if exact and free[int(row / res), int(col / res)]:
                # One cell past the limit, so rounding can't turn "nothing before the limit" into a wall at it.
                d = _cast_cells(col / res, row / res, c * oc + s * os_, -c * os_ + s * oc, free,
                                (limit - t) / res + 1.0, wall_offset / res) * res
                if t + d >= limit:
                    break
                t += d
            elif not exact:
                d = walls[int(row / res), int(col / res)]
                if d > eps:
                    t += d
                    continue
            top = _height(ramps, origin[0] + t * c, origin[1] + t * s) + wall_height
            if origin[2] + m * t <= top:
                limit, kind = t, HIT_WALL
                break
            t += res          # over the top of this cell
        ranges[i] = min(limit / flat, max_range)
        kinds[i] = kind
    return ranges, kinds


def cast(origin, directions, ramps, wall_height, walls, map_info, eps, max_range, boxes,
         free=None, wall_offset=0.0):
    """Range and what was hit for each 3D ray.

    origin (3,), directions (B, 3) unit, ramps (R, 9) from geometry.as_array, walls: gym's distance field with
    map_info = (orig_x, orig_y, orig_c, orig_s, height, width, resolution), boxes (K, 15): centre, 9 axis terms, half
    sizes. A wall the ray clears is passed over. With ``free`` (True for a free cell) walls are where the exact flat
    LiDAR has them, ``wall_offset`` m into their cells (exact_lidar.py); without it they are sphere-traced on ``walls``
    exactly as gym traces its flat beams, half a cell long.
    """
    return _cast(origin, directions, ramps, wall_height, walls, map_info, eps, max_range, boxes,
                 np.zeros((0, 0), dtype=np.bool_) if free is None else free, wall_offset)


@njit(cache=True)
def _axle(ground, before, z, w, k, c, dt):
    """One axle's vertical step: (height, vertical speed, load as a fraction of standing)."""
    push = max(0.0, G + k * (ground - z) + c * ((ground - before) / dt - w))
    w = w + (push - G) * dt
    return z + w * dt, w, push / G


class TerrainCar:
    """One car's height, tilt and load, stepped with the gym's integrator."""

    def __init__(self, terrain: Terrain, calibration):
        cfg = terrain.config
        self.terrain, self.cal = terrain, calibration
        omega = 2.0 * math.pi * cfg.suspension_hz
        self._k, self._c = omega * omega, 2.0 * cfg.suspension_damping * omega
        self.wheelbase = calibration.physical_wheelbase
        self.friction = max(calibration.surface_friction * G, calibration.speed_loop_accel_max)
        self.reset(0.0, 0.0, 0.0)

    def reset(self, x, y, yaw, lr=0.0):
        """Standing on the ground at the rear axle's pose (x, y, yaw)."""
        front, rear, left_up = self._ground(x, y, yaw, 0.0)
        for _ in range(3):      # the axles' map distance depends on the tilt they produce
            front, rear, left_up = self._ground(x, y, yaw, self._tilt(front, rear))
        self.front, self.rear, self.left_up = [front, 0.0], [rear, 0.0], left_up
        self._ground_before = (front, rear)
        self.load = (1.0, 1.0)
        self.grade_effort = 0.0
        self.airborne_s = 0.0
        self.acceleration = np.zeros(3)       # of the last substep, car axes, without gravity
        self.rates = np.zeros(2)              # nose_up and left_up rates, rad/s
        self.min_load = 1.0
        self.lean = 0.0                       # rad, left side up: the body on its springs, on top of the ground's left_up

    @property
    def nose_up(self) -> float:
        return self._tilt(self.front[0], self.rear[0])

    def _tilt(self, front, rear) -> float:
        return math.asin(min(max((front - rear) / self.wheelbase, -1.0), 1.0))

    @property
    def height(self) -> float:
        """Ground level under the rear axle, as the car rides it (m)."""
        return self.rear[0]

    def _ground(self, x, y, yaw, nose_up):
        """Heights under the front and rear axle, and the roll the wheels give."""
        cfg, ramps = self.terrain.config, self.terrain.array
        c, s, reach, half = math.cos(yaw), math.sin(yaw), self.wheelbase * math.cos(nose_up), cfg.track_width / 2
        h = [_height(ramps, x + a * c - b * s, y + a * s + b * c)
             for a in (reach, 0.0) for b in (half, -half)]
        return (h[0] + h[1]) / 2, (h[2] + h[3]) / 2, math.atan2((h[0] + h[2] - h[1] - h[3]) / 2, cfg.track_width)

    def step(self, x, y, yaw, dt):
        """Ride the ground for dt with the rear axle now at (x, y, yaw)."""
        front, rear, left_up = self._ground(x, y, yaw, self.nose_up)
        before = self.nose_up, self.left_up
        self.front[0], self.front[1], lf = _axle(front, self._ground_before[0], *self.front, self._k, self._c, dt)
        self.rear[0], self.rear[1], lr = _axle(rear, self._ground_before[1], *self.rear, self._k, self._c, dt)
        self._ground_before = (front, rear)
        self.load = (lf, lr)
        self.min_load = min(self.min_load, 0.5 * (lf + lr))
        # Roll has no spring of its own: a first-order follow at the bounce rate keeps a step from being instant.
        self.left_up += (left_up - self.left_up) * min(1.0, dt * math.sqrt(self._k))
        cfg, lean = self.terrain.config, self.lean
        target = min(max(cfg.lean * self.acceleration[1], -cfg.lean_max), cfg.lean_max)
        self.lean += (target - lean) * min(1.0, dt / cfg.lean_s)
        self.rates = np.array([(self.nose_up - before[0]) / dt, (self.left_up + self.lean - before[1] - lean) / dt])
        if lf == 0.0 and lr == 0.0:
            self.airborne_s += dt

    def gravity(self):
        """Gravity's pull along the car's forward and left axes (m/s^2)."""
        return -G * math.sin(self.nose_up), -G * math.cos(self.nose_up) * math.sin(self.left_up)

    def motor_accel(self, asked: float, dt: float) -> float:
        """What the motor delivers for the speed loop's ``asked`` acceleration: the loop's integral adds the slope's
        pull as it learns it, inside the same measured limits."""
        pull = G * math.sin(self.nose_up)
        self.grade_effort += (pull - self.grade_effort) * min(1.0, dt / self.terrain.config.grade_settle_s)
        return min(max(asked + self.grade_effort, -self.cal.speed_loop_brake_max), self.cal.speed_loop_accel_max)


def install(plant, terrain: Terrain) -> list:
    """Put ``plant``'s cars on ``terrain``: wraps the gym's integrator, one call per car per substep, in car order."""
    simulator = plant.env.unwrapped.sim
    if simulator.state.state.shape[1] != 7:
        raise ValueError("terrain needs the single-track state (x, y, steer, v, yaw, yaw rate, slip)")
    if not (plant.profile.calibrated_vehicle and plant.profile.speed_loop_model):
        raise ValueError("terrain needs a profile with the calibrated car and its speed loop")
    cars = [TerrainCar(terrain, plant.calibration) for _ in range(plant.num_agents)]
    integrate, substeps, lr = simulator.integrator_fn, simulator.substeps, float(plant.params.lr)
    names = _stiffness_columns(simulator)
    count = [0]
    commanded = plant.terrain_commands = [0.0] * plant.num_agents

    def step(dynamics, state, control, dt, params):
        index = (count[0] // substeps) % len(cars)
        count[0] += 1
        car = cars[index]
        lf, lrear = car.load
        control = np.array(control, dtype=np.float64)
        # Tyres push only as hard as the load on them; the motor cannot use grip the car does not have.
        limit = car.friction * 0.5 * (lf + lrear)
        control[1] = min(max(control[1], -limit), limit)
        if lf != 1.0 or lrear != 1.0:
            params = np.array(params, copy=True)
            params[names[0]] *= lf
            params[names[1]] *= lrear
        before = np.asarray(state, dtype=np.float64)
        after = np.array(integrate(dynamics, before, control, dt, params), dtype=np.float64)
        along, across = car.gravity()
        beta, speed = after[6], after[3]
        grounded = lf > 0.0 or lrear > 0.0
        if grounded:
            after[3] = speed + (along * math.cos(beta) + across * math.sin(beta)) * dt
            if speed > 0.5:
                after[6] = beta + (across * math.cos(beta) - along * math.sin(beta)) / speed * dt
        if terrain.config.holds_when_stopped and commanded[index] <= 0.0 and 0.0 <= before[3]:
            if after[3] < 0.0 or (before[3] <= HOLD_SPEED and after[3] <= HOLD_SPEED):
                after[3] = 0.0
        shrink = math.cos(car.nose_up)
        after[0] = before[0] + (after[0] - before[0]) * shrink
        after[1] = before[1] + (after[1] - before[1]) * shrink
        u0, w0 = before[3] * math.cos(before[6]), before[3] * math.sin(before[6])
        u1, w1 = after[3] * math.cos(after[6]), after[3] * math.sin(after[6])
        rate = after[5]
        car.acceleration = np.array([(u1 - u0) / dt - rate * (w0 + w1) / 2, (w1 - w0) / dt + rate * (u0 + u1) / 2,
                                     0.5 * (lf + lrear) * G - G])
        yaw = after[4]
        car.step(after[0] - lr * shrink * math.cos(yaw), after[1] - lr * shrink * math.sin(yaw), yaw, dt)
        return after

    def restart():
        count[0] = 0

    simulator.integrator_fn = step
    step.restart = restart
    return cars


def _stiffness_columns(simulator):
    """Where C_Sf and C_Sr sit in the gym's parameter array, found by value so a reorder cannot go unnoticed."""
    params = simulator.vehicle_params
    array = np.asarray(simulator.params_array)
    if not (math.isclose(array[1], params.C_Sf, rel_tol=1e-5) and math.isclose(array[2], params.C_Sr, rel_tol=1e-5)):
        raise ValueError("the gym's parameter array no longer has C_Sf and C_Sr second and third")
    return 1, 2


def sensor_origin(car: TerrainCar, x, y, yaw, forward: float, up: float):
    """(position, body-to-map rotation) of a sensor ``forward`` of the rear axle and ``up`` above the ground."""
    R = rotation(yaw, car.nose_up, car.left_up + car.lean)
    return np.array([x, y, car.height]) + R @ np.array([forward, 0.0, up]), R


def body_box(car: TerrainCar, x, y, yaw, centre_forward: float, length: float, width: float) -> np.ndarray:
    """The car's body as one row for ``cast``'s boxes."""
    cfg = car.terrain.config
    middle, R = sensor_origin(car, x, y, yaw, centre_forward, 0.5 * (cfg.body_bottom + cfg.body_top))
    return np.concatenate((middle, R.ravel(), [length / 2, width / 2, (cfg.body_top - cfg.body_bottom) / 2]))
