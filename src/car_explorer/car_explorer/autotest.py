"""The staged autotester's decisions, with no ROS: which manoeuvre to drive next,
whether there is room for it, and when to stop.

Unlike the explorer (explorer.py), the autotester drives the car itself. It
publishes steering and speed on ``/drive`` so that it can drive the manoeuvres
the simulator fit needs and ordinary laps never contain: steady circles at
several speeds and steering angles in both directions, speed steps and hard
stops, and steering steps and slaloms (docs/autotester.md).

Every stage works the same way:

1. **Stand still and look.** The car must be stopped and its scan fresh. The
   autotester measures the free space around the car from the scan (and from
   the SLAM map, where one is given) and reports it.
2. **Go or no-go.** Each manoeuvre is planned as a path in the car's own frame
   before it starts. The plan is checked against that free space with the
   car's body, a margin, and a wider version of every turn (the car turns less
   than asked at speed). Anything on the path is a no-go; the manoeuvre is
   skipped and the report says why. Space the scanner cannot see is allowed
   only beyond the car's stopping distance, because the live guard below
   watches it as it comes into view.
3. **Drive, with a guard every tick.** While a manoeuvre runs, the guard
   projects the car's current arc forward by its full stopping distance plus a
   margin. If anything on that arc is in the way, or out of the scanner's
   sight, the car brakes at once and the manoeuvre is abandoned.

Safety, on top of the guard:

* **LB is the deadman.** Nothing but a zero-speed command leaves this module
  unless ``lb_held`` is true. Releasing LB mid-manoeuvre brakes, abandons
  that manoeuvre, and it is only retried from a standstill after a new room
  check (``Inputs.lb_held`` is the node's full deadman check: LB held *and*
  /joy fresh, as in gap_follow).
* **Stale inputs brake.** A scan or speed older than ``input_timeout`` brakes.
* **Hard caps.** No command above ``speed_cap`` (at most ``SPEED_CAP_MAX``)
  or outside the car's steering limits, whatever a stage asks for.
* **A spin brakes.** Turning more than ``spin_ratio`` times what the
  steering asks for, for ``spin_sec``, brakes and abandons the manoeuvre.
* **Wheels off first.** Stage 0 runs only with ``wheels_off`` true and the car
  on a stand: it checks the wheels turn while the scan stays still. If the
  scan moves, the car is on the floor, and the whole session ends.

The module never retries a manoeuvre by itself mid-way and never repositions
the car. Simulator-validated only (tools/f1tenth_sim/autotest_sim.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math

import numpy as np

# Above gap_follow's own slider maximum: the autotester refuses to exist above it.
SPEED_CAP_MAX = 5.0
STAGE_NAMES = {0: 'wheels_off', 1: 'straight', 2: 'circles', 3: 'speed_steps_and_stops',
               4: 'steering_steps_and_slalom', 5: 'explorer'}


class ConfigError(ValueError):
    pass


def _require(ok, message):
    if not ok:
        raise ConfigError(message)


def _finite(*values):
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)


@dataclass(frozen=True)
class Body:
    """The car's footprint in its rear-axle frame (x forward, y left), metres.

    Car 2's measurements (2026-11-23): 0.27 m tyre to tyre, LiDAR 0.265 m ahead
    of the rear hub. ``front_reach`` is the explorer's bound (0.445 m), and
    ``rear_reach`` the matching bound behind the axle: 0.495 m bumper to bumper
    minus the shortest front reach, 0.375 m, so 0.12 m.
    """
    half_width: float = 0.135
    front_reach: float = 0.445
    rear_reach: float = 0.12
    lidar_x: float = 0.265
    # The wheelbase the steering commands refer to (every controller uses 0.36;
    # docs/hardware-reference.md): a command delta drives radius wheelbase / tan(delta).
    wheelbase: float = 0.36

    def __post_init__(self):
        _require(_finite(self.half_width, self.front_reach, self.rear_reach, self.lidar_x,
                         self.wheelbase), 'body values must be finite')
        _require(min(self.half_width, self.front_reach, self.wheelbase) > 0 and self.rear_reach >= 0,
                 'body sizes must be positive')


@dataclass(frozen=True)
class Limits:
    """Caps and margins. Defaults are for a first floor session; raise
    ``speed_cap`` only after a session at the default has run clean."""
    speed_cap: float = 3.0          # m/s, never commanded above
    steer_left: float = 0.43        # rad, most left the car is commanded (rb2 full lock 0.509)
    steer_right: float = -0.43      # rad (rb2 full lock -0.448)
    margin: float = 0.25            # m of clear floor kept round the body on every plan
    guard_margin: float = 0.15      # m kept beyond the stopping distance by the live guard
    brake_decel: float = 3.0        # m/s^2 assumed for stopping distances (car 2 stops at ~4)
    brake_delay: float = 0.24       # s before braking bites (car 2, explorer's brake_delay)
    understeer_allowance: float = 0.6  # plans also check every turn this much wider (0.6: radius x 1.6)
    accel_cmd: float = 2.5          # m/s^2 ramp of the speed command up to a step's speed
    input_timeout: float = 0.25     # s; older scan or speed brakes
    stopped_speed: float = 0.05     # m/s
    still_sec: float = 0.5          # s stopped before a room check
    spin_ratio: float = 1.4         # turning this many times what is asked is a spin
    spin_sec: float = 0.3
    max_retries: int = 1            # a manoeuvre LB interrupted is retried this many times
    lidar_fov: float = math.radians(270.0)
    max_range: float = 10.0         # m, returns past this are treated as "no return"
    unseen_after_stop: float = 0.5  # m: plans may run into unseen space only this far past stopping

    def __post_init__(self):
        _require(_finite(self.speed_cap, self.steer_left, self.steer_right, self.margin,
                         self.guard_margin, self.brake_decel, self.brake_delay,
                         self.understeer_allowance, self.accel_cmd, self.input_timeout,
                         self.stopped_speed, self.still_sec, self.spin_ratio, self.spin_sec,
                         self.lidar_fov, self.max_range, self.unseen_after_stop),
                 'every limit must be a finite number')
        _require(0 < self.speed_cap <= SPEED_CAP_MAX,
                 f'speed_cap must be in (0, {SPEED_CAP_MAX}] m/s, got {self.speed_cap}')
        _require(self.steer_left > 0 > self.steer_right, 'steer_left > 0 > steer_right')
        _require(self.margin >= 0.1, 'margin must be at least 0.1 m')
        _require(self.guard_margin >= 0.05, 'guard_margin must be at least 0.05 m')
        _require(self.brake_decel > 0 and self.brake_delay >= 0, 'brake_decel > 0, brake_delay >= 0')
        _require(self.understeer_allowance >= 0, 'understeer_allowance must be >= 0')
        _require(self.accel_cmd > 0 and self.input_timeout > 0, 'accel_cmd and input_timeout > 0')
        _require(self.spin_ratio > 1 and self.spin_sec > 0, 'spin_ratio > 1, spin_sec > 0')
        _require(isinstance(self.max_retries, int) and self.max_retries >= 0, 'max_retries >= 0')

    def stopping_distance(self, speed: float) -> float:
        speed = max(0.0, speed)
        return speed * self.brake_delay + speed * speed / (2.0 * self.brake_decel)


def check_drive_topic(topic: str) -> None:
    """The only topics the autotester may drive on: /drive, which ackermann_mux
    ranks below /teleop, or a /test_only/ topic for tests. Never /teleop,
    /ackermann_cmd or the VESC's own command topics."""
    if topic == '/drive' or (isinstance(topic, str) and topic.startswith('/test_only/') and len(topic) > 11):
        return
    raise ConfigError(f'drive_topic must be /drive (or /test_only/... in tests), got {topic!r}')


def check_status_topic_name(topic: str) -> None:
    if not (isinstance(topic, str) and topic.startswith('/') and len(topic) > 1):
        raise ConfigError(f'status_topic must be an absolute topic name, got {topic!r}')
    last = topic.rstrip('/').rsplit('/', 1)[-1]
    if last in ('drive', 'teleop') or topic == '/ackermann_cmd' or topic.startswith('/commands/'):
        raise ConfigError(f'status_topic {topic!r} is named like a drive command topic')


# --- the scan, as points and as free space ----------------------------------------------

@dataclass(frozen=True)
class Scan:
    ranges: np.ndarray
    angle_min: float
    angle_increment: float

    @classmethod
    def of(cls, ranges, angle_min, angle_increment):
        return cls(np.asarray(ranges, dtype=float), float(angle_min), float(angle_increment))

    def valid(self, max_range):
        r = self.ranges
        return np.isfinite(r) & (r > 0.02) & (r <= max_range)

    def points(self, body: Body, max_range: float) -> np.ndarray:
        """Each valid return in the rear-axle frame, (N, 2), without the beams
        that hit the car itself (car 2 sees its own rear right corner)."""
        ok = self.valid(max_range)
        a = self.angle_min + np.arange(len(self.ranges))[ok] * self.angle_increment
        r = self.ranges[ok]
        pts = np.column_stack((body.lidar_x + r * np.cos(a), r * np.sin(a)))
        own = ((pts[:, 0] >= -body.rear_reach - 0.02) & (pts[:, 0] <= body.front_reach + 0.02)
               & (np.abs(pts[:, 1]) <= body.half_width + 0.02))
        return pts[~own]

    def free_distance(self, bearing: np.ndarray, max_range: float) -> np.ndarray:
        """How far the scan saw clear floor along each bearing from the LiDAR:
        the nearest return within one beam either side; ``max_range`` where
        the beam had no return (open space as far as the scanner trusts)."""
        raw = self.ranges
        # Past max_range, or +inf: clear as far as the scanner is trusted. NaN (no
        # echo, urg_node) or a too-short return is not evidence of open floor: 0.
        r = np.where(np.isposinf(raw) | (raw > max_range), max_range, raw)
        r = np.where(~np.isfinite(r) | (r <= 0.02), 0.0, r)
        index = np.rint((bearing - self.angle_min) / self.angle_increment).astype(int)
        n = len(r)
        out = np.full(bearing.shape, 0.0)
        inside = (index >= 0) & (index < n)
        lo = np.clip(index - 1, 0, n - 1)
        hi = np.clip(index + 1, 0, n - 1)
        near = np.minimum(np.minimum(r[np.clip(index, 0, n - 1)], r[lo]), r[hi])
        out[inside] = near[inside]
        return out


def body_outline(body: Body, margin: float, spacing: float = 0.05) -> np.ndarray:
    """Points round the body rectangle grown by ``margin``, in the rear-axle frame."""
    x0, x1 = -body.rear_reach - margin, body.front_reach + margin
    y0, y1 = -body.half_width - margin, body.half_width + margin
    nx = max(2, int(math.ceil((x1 - x0) / spacing)) + 1)
    ny = max(2, int(math.ceil((y1 - y0) / spacing)) + 1)
    xs, ys = np.linspace(x0, x1, nx), np.linspace(y0, y1, ny)
    return np.vstack([np.column_stack((xs, np.full(nx, y0))), np.column_stack((xs, np.full(nx, y1))),
                      np.column_stack((np.full(ny, x0), ys)), np.column_stack((np.full(ny, x1), ys))])


# --- a manoeuvre: commands over time, and the path it plans --------------------------------

@dataclass(frozen=True)
class Manoeuvre:
    """Commands to drive from a standstill, then a stop.

    ``segments`` is ((seconds, steering rad, speed m/s, kind), ...). ``kind``
    is 'hold' (constant), 'ramp' (speed rises at Limits.accel_cmd until it
    reaches the segment's speed, then holds), or 'sine' (steering is
    amplitude * sin(2 pi f t), with the amplitude in steering and the
    frequency in Hz given as the fifth item). A final zero-speed stop is
    always added by the autotester; it is not a segment.
    """
    stage: int
    name: str
    segments: tuple
    ask_lateral: float = 0.0   # m/s^2, the hardest steady corner the commands ask for

    @property
    def top_speed(self) -> float:
        return max(s[2] for s in self.segments)

    @property
    def seconds(self) -> float:
        return sum(s[0] for s in self.segments)

    def command(self, t: float, accel_cmd: float):
        """(steering, speed) the manoeuvre asks for ``t`` s after its start, or
        None once its segments are over (the stop follows)."""
        start, speed_before = 0.0, 0.0
        for seg in self.segments:
            seconds, steer, speed, kind = seg[:4]
            if t < start + seconds:
                local = t - start
                if kind == 'ramp':
                    speed = min(speed, speed_before + accel_cmd * local) if speed > speed_before \
                        else max(speed, speed_before - accel_cmd * local)
                if kind == 'sine':
                    steer = steer * math.sin(2.0 * math.pi * seg[4] * local)
                return steer, speed
            start += seconds
            speed_before = speed
        return None

    def plan(self, limits: Limits, body: Body, dt: float = 0.05, steer_scale: float = 1.0) -> np.ndarray:
        """Rear-axle poses (x, y, yaw) the commands would drive, then the stop,
        with each steering command divided by ``steer_scale`` (> 1 plans a car
        that turns less than asked). The speed follows the command with the
        car's braking delay; the stop uses the stopping distance."""
        poses, x, y, yaw, t = [(0.0, 0.0, 0.0)], 0.0, 0.0, 0.0, 0.0
        speed, steer = 0.0, 0.0
        while True:
            cmd = self.command(t, limits.accel_cmd)
            if cmd is None:
                break
            steer, target = cmd
            # A plan is a bound on room used: run at the commanded speed at once.
            speed = target
            k = math.tan(steer / steer_scale) / body.wheelbase
            x += speed * math.cos(yaw) * dt
            y += speed * math.sin(yaw) * dt
            yaw += speed * k * dt
            poses.append((x, y, yaw))
            t += dt
        # The stop: on the last steering, for the stopping distance from the top speed.
        stop = limits.stopping_distance(self.top_speed)
        k = math.tan(steer / steer_scale) / body.wheelbase
        steps = int(math.ceil(stop / 0.05))
        for _ in range(steps):
            x += 0.05 * math.cos(yaw)
            y += 0.05 * math.sin(yaw)
            yaw += 0.05 * k
            poses.append((x, y, yaw))
        return np.asarray(poses)


def path_length(poses: np.ndarray) -> np.ndarray:
    steps = np.hypot(np.diff(poses[:, 0]), np.diff(poses[:, 1]))
    return np.concatenate(([0.0], np.cumsum(steps)))


# --- the room check ---------------------------------------------------------------------

@dataclass
class RoomVerdict:
    go: bool
    reason: str
    blocked_at_m: float | None = None     # path distance of the first pose with something in the body
    unseen_from_m: float | None = None    # path distance of the first pose the scanner cannot vouch for
    path_m: float = 0.0
    needed_m: float = 0.0                 # how far the path must be known free before it starts

    def as_dict(self):
        return {k: (round(v, 2) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


def check_room(manoeuvre: Manoeuvre, scan: Scan, limits: Limits, body: Body,
               map_free=None) -> RoomVerdict:
    """Is there room for ``manoeuvre`` from where the car stands?

    The path is planned twice: as commanded, and with every turn
    ``understeer_allowance`` wider. A scan return inside the body (grown by
    ``margin``) anywhere on either path is a no-go. Along the path the body's
    outline must also be seen clear: inside the scanner's field of view and
    nearer than what the beam hit. ``map_free(points)`` (optional; points in
    the rear-axle frame) may vouch for outline points the scan cannot see,
    e.g. from the SLAM map; it must return False for anything not known free.
    The first pose nobody vouches for must lie beyond the stopping distance
    from the step's top speed plus ``unseen_after_stop`` after the step's
    start: the live guard watches the rest as it comes into view.
    """
    pts = scan.points(body, limits.max_range)
    # Only the front half needs to be seen: driving forward, the rear sweeps
    # inside what the front has already swept (the rear axle is the reference).
    outline = body_outline(body, limits.margin)
    outline = outline[outline[:, 0] >= 0.0]
    paths = [manoeuvre.plan(limits, body), manoeuvre.plan(limits, body, steer_scale=1.0 + limits.understeer_allowance)]
    first_blocked, first_unseen, total = math.inf, math.inf, 0.0
    for poses in paths:
        s = path_length(poses)
        total = max(total, float(s[-1]))
        # Thin the poses to one every 5 cm of path.
        keep = np.searchsorted(s, np.arange(0.0, s[-1] + 1e-9, 0.05))
        keep = np.unique(np.clip(keep, 0, len(poses) - 1))
        for i in keep:
            x, y, yaw = poses[i]
            c, sn = math.cos(yaw), math.sin(yaw)
            if len(pts):
                # Scan points into this pose's frame.
                dx, dy = pts[:, 0] - x, pts[:, 1] - y
                px, py = c * dx + sn * dy, -sn * dx + c * dy
                # No margin behind: the car drives forward, and its own rear needs no room.
                inside = ((px >= -body.rear_reach) & (px <= body.front_reach + limits.margin)
                          & (np.abs(py) <= body.half_width + limits.margin))
                if inside.any():
                    first_blocked = min(first_blocked, float(s[i]))
                    break
            if s[i] >= first_unseen:
                continue
            world = np.column_stack((x + c * outline[:, 0] - sn * outline[:, 1],
                                     y + sn * outline[:, 0] + c * outline[:, 1]))
            rel = world - (body.lidar_x, 0.0)
            bearing = np.arctan2(rel[:, 1], rel[:, 0])
            dist = np.hypot(rel[:, 0], rel[:, 1])
            in_view = np.abs(bearing) <= limits.lidar_fov / 2.0
            seen = in_view & (dist < scan.free_distance(bearing, limits.max_range))
            if not seen.all() and map_free is not None:
                seen = seen | np.asarray(map_free(world), bool)
            if not seen.all():
                first_unseen = min(first_unseen, float(s[i]))
    needed = limits.stopping_distance(manoeuvre.top_speed) + limits.unseen_after_stop
    verdict = RoomVerdict(go=True, reason='room', path_m=total, needed_m=needed,
                          blocked_at_m=first_blocked if math.isfinite(first_blocked) else None,
                          unseen_from_m=first_unseen if math.isfinite(first_unseen) else None)
    if math.isfinite(first_blocked):
        verdict.go, verdict.reason = False, f'something {first_blocked:.1f} m along the path'
    elif first_unseen < needed:
        verdict.go, verdict.reason = (False, f'cannot see the path past {first_unseen:.1f} m '
                                      f'(needs {needed:.1f} m seen clear)')
    return verdict


def free_space_summary(scan: Scan, limits: Limits, body: Body) -> dict:
    """What the scan shows around the stopped car, for the report: room
    straight ahead, and the widest circle left and right that fits."""
    def straight(length):
        return Manoeuvre(1, 'probe', ((length, 0.0, 1.0, 'hold'),))

    def circle(radius, side):
        steer = side * math.atan(body.wheelbase / radius)
        return Manoeuvre(2, 'probe', ((2 * math.pi * radius, steer, 1.0, 'hold'),))

    probe = replace(limits, understeer_allowance=0.0, unseen_after_stop=0.0, brake_delay=0.0)
    ahead = 0.0
    for length in np.arange(0.5, 15.01, 0.5):
        v = check_room(straight(float(length)), scan, probe, body)
        if not v.go or v.unseen_from_m is not None:
            break
        ahead = float(length)
    out = {'straight_m': ahead}
    for side, name in ((1, 'left'), (-1, 'right')):
        best = 0.0
        for radius in (0.7, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0):
            v = check_room(circle(radius, side), scan, probe, body)
            if v.blocked_at_m is not None:
                break
            best = radius
        out[f'circle_{name}_m'] = best
    return out


# --- the stages -------------------------------------------------------------------------

@dataclass(frozen=True)
class StagePlan:
    """What each stage drives. Speeds above ``Limits.speed_cap`` are dropped,
    and steering is clamped to the car's limits."""
    stages: tuple = (1, 2, 3, 4)
    wheels_off_speed: float = 0.8
    straight_speeds: tuple = (1.0, 1.5)
    straight_hold: float = 2.0
    circle_speeds: tuple = (1.0, 1.5, 2.0, 2.5, 3.0)
    circle_steer_fractions: tuple = (0.5, 0.8, 1.0)   # of the car's steering limit
    circle_laps: float = 1.25
    circle_settle: float = 1.5                          # s after the ramp before the measured laps
    lateral_cap: float = 6.0                            # m/s^2 asked; looks past the real ~3.7 on purpose
    step_speeds: tuple = (1.5, 2.5, 3.5)
    step_hold: float = 1.0
    turn_step_speeds: tuple = (1.5, 2.5)
    turn_step_rad: float = 0.2
    turn_step_sec: float = 0.6
    slalom_rad: float = 0.15
    slalom_hz: float = 0.75
    slalom_cycles: float = 2.0

    def __post_init__(self):
        _require(all(s in STAGE_NAMES for s in self.stages), f'stages must be from {sorted(STAGE_NAMES)}')
        _require(0 not in self.stages or self.stages == (0,), 'stage 0 (wheels off) runs alone')
        for name in ('straight_speeds', 'circle_speeds', 'step_speeds', 'turn_step_speeds'):
            _require(all(_finite(v) and v > 0 for v in getattr(self, name)), f'{name} must be > 0')
        _require(all(_finite(f) and 0 < f <= 1 for f in self.circle_steer_fractions),
                 'circle_steer_fractions must be in (0, 1]')
        _require(_finite(self.wheels_off_speed) and 0 < self.wheels_off_speed <= 1.0,
                 'wheels_off_speed must be in (0, 1] m/s')


def build_plan(plan: StagePlan, limits: Limits, body: Body) -> list:
    """Every manoeuvre the session will try, in order: gentlest first within a stage."""
    cap = limits.speed_cap
    out = []
    for stage in plan.stages:
        if stage == 0:
            v = min(plan.wheels_off_speed, cap)
            out.append(Manoeuvre(0, 'spin_up', ((1.5, 0.0, v, 'ramp'),)))
            for side in (1, -1):
                steer = limits.steer_left if side > 0 else limits.steer_right
                out.append(Manoeuvre(0, f'lock_{"left" if side > 0 else "right"}', ((1.0, steer, v, 'ramp'),)))
        elif stage == 1:
            for v in plan.straight_speeds:
                if v <= cap:
                    out.append(Manoeuvre(1, f'straight_{v:g}', ((v / limits.accel_cmd, 0.0, v, 'ramp'),
                                                                (plan.straight_hold, 0.0, v, 'hold'))))
        elif stage == 2:
            circles = []
            for v in plan.circle_speeds:
                for f in plan.circle_steer_fractions:
                    for side in (1, -1):
                        steer = f * (limits.steer_left if side > 0 else limits.steer_right)
                        ask = v * v * math.tan(abs(steer)) / body.wheelbase
                        if v > cap or ask > plan.lateral_cap:
                            continue
                        radius = body.wheelbase / math.tan(abs(steer))
                        ramp = v / limits.accel_cmd
                        laps = plan.circle_laps * 2 * math.pi * radius / v
                        circles.append((ask, Manoeuvre(
                            2, f'circle_{"left" if side > 0 else "right"}_{v:g}_{f:g}',
                            ((ramp, steer, v, 'ramp'), (plan.circle_settle + laps, steer, v, 'hold')),
                            ask_lateral=ask)))
            out.extend(m for _, m in sorted(circles, key=lambda c: (c[0], c[1].name)))
        elif stage == 3:
            for v in plan.step_speeds:
                if v > cap:
                    continue
                low = round(max(0.8, v / 2.0), 2)
                out.append(Manoeuvre(3, f'steps_and_stop_{v:g}', (
                    (low / limits.accel_cmd, 0.0, low, 'ramp'), (plan.step_hold, 0.0, low, 'hold'),
                    (plan.step_hold, 0.0, v, 'hold'), (plan.step_hold, 0.0, low, 'hold'),
                    (plan.step_hold, 0.0, v, 'hold'))))
        elif stage == 4:
            for v in plan.turn_step_speeds:
                if v > cap:
                    continue
                ramp = (v / limits.accel_cmd, 0.0, v, 'ramp')
                for side in (1, -1):
                    out.append(Manoeuvre(4, f'turn_step_{"left" if side > 0 else "right"}_{v:g}', (
                        ramp, (0.8, 0.0, v, 'hold'), (plan.turn_step_sec, side * plan.turn_step_rad, v, 'hold'),
                        (0.8, 0.0, v, 'hold'))))
                out.append(Manoeuvre(4, f'slalom_{v:g}', (
                    ramp, (0.5, 0.0, v, 'hold'),
                    (plan.slalom_cycles / plan.slalom_hz, plan.slalom_rad, v, 'sine', plan.slalom_hz),
                    (0.5, 0.0, v, 'hold'))))
    for m in out:
        for seg in m.segments:
            _require(seg[2] <= cap + 1e-9, f'{m.name} asks {seg[2]} m/s over the cap')
    return out


# --- the live guard -----------------------------------------------------------------------

def guard_clear(scan: Scan, speed: float, steering: float, limits: Limits, body: Body) -> tuple:
    """(clear, reason): is the arc the car is on clear, and seen clear, for its
    full stopping distance plus ``guard_margin``?"""
    stop = limits.stopping_distance(speed) + limits.guard_margin
    k = math.tan(steering) / body.wheelbase
    poses, x, y, yaw = [], 0.0, 0.0, 0.0
    for _ in range(int(math.ceil(stop / 0.05)) + 1):
        poses.append((x, y, yaw))
        x += 0.05 * math.cos(yaw)
        y += 0.05 * math.sin(yaw)
        yaw += 0.05 * k
    poses = np.asarray(poses)
    pts = scan.points(body, limits.max_range)
    outline = body_outline(body, limits.guard_margin)
    for x, y, yaw in poses:
        c, sn = math.cos(yaw), math.sin(yaw)
        if len(pts):
            dx, dy = pts[:, 0] - x, pts[:, 1] - y
            px, py = c * dx + sn * dy, -sn * dx + c * dy
            if (((px >= -body.rear_reach) & (px <= body.front_reach + limits.guard_margin)
                 & (np.abs(py) <= body.half_width + limits.guard_margin))).any():
                return False, 'something on the arc within stopping distance'
        # Only the front edge needs to be seen: the rest of the body follows it.
        front = np.column_stack((np.full(5, body.front_reach + limits.guard_margin),
                                 np.linspace(-body.half_width, body.half_width, 5)))
        world = np.column_stack((x + c * front[:, 0] - sn * front[:, 1], y + sn * front[:, 0] + c * front[:, 1]))
        rel = world - (body.lidar_x, 0.0)
        bearing = np.arctan2(rel[:, 1], rel[:, 0])
        dist = np.hypot(rel[:, 0], rel[:, 1])
        if not ((np.abs(bearing) <= limits.lidar_fov / 2) & (dist < scan.free_distance(bearing, limits.max_range))).all():
            return False, 'cannot see the arc within stopping distance'
    return True, ''


# --- the session --------------------------------------------------------------------------

@dataclass
class Inputs:
    now: float                       # s, monotonic
    lb_held: bool                    # the node's full deadman check: LB held and /joy fresh
    scan: Scan | None
    scan_age: float                  # s since the scan arrived
    speed: float | None              # m/s, wheel speed (odom)
    speed_age: float                 # s
    yaw_rate: float | None = None    # rad/s, gyro or odom; spin check only
    voltage: float | None = None     # V, battery; None if unknown
    map_free: object = None          # optional callable, see check_room


@dataclass
class Command:
    steering: float
    speed: float


IDLE, CHECK, RUN, BRAKE, WAIT, DONE = 'idle', 'check', 'run', 'brake', 'wait_for_room', 'done'


@dataclass
class Autotester:
    """Run the plan one manoeuvre at a time. Call ``update`` at the control rate;
    publish what it returns. It returns a Command every tick: speed zero unless
    a manoeuvre is running with LB held and every input fresh."""
    limits: Limits = field(default_factory=Limits)
    body: Body = field(default_factory=Body)
    plan: StagePlan = field(default_factory=StagePlan)
    wheels_off: bool = False
    # On a no-go, wait for the operator to move the car (LB released, then held
    # again) and check once more before skipping. False skips at once.
    wait_for_room: bool = True
    min_voltage: float = 10.5
    state: str = IDLE
    events: list = field(default_factory=list)
    results: list = field(default_factory=list)
    free_space: list = field(default_factory=list)
    _queue: list = field(default_factory=list)
    _current: Manoeuvre | None = None
    _start: float = 0.0
    _still_since: float | None = None
    _tries: dict = field(default_factory=dict)
    _steer: float = 0.0
    _spin_since: float | None = None
    _reference_scan: np.ndarray | None = None
    _wheel_seen: float = 0.0
    _end_reason: str = ''
    _waiting: Manoeuvre | None = None
    _waited: set = field(default_factory=set)

    def __post_init__(self):
        _require(isinstance(self.wheels_off, bool), 'wheels_off must be true or false')
        if self.wheels_off:
            _require(self.plan.stages == (0,), 'wheels_off runs stage 0 only')
        else:
            _require(0 not in self.plan.stages, 'stage 0 needs wheels_off true and the car on a stand')
        self._queue = build_plan(self.plan, self.limits, self.body)

    @property
    def done(self) -> bool:
        return self.state == DONE

    def _event(self, now, what, **extra):
        self.events.append({'t': round(now, 3), 'event': what,
                            'manoeuvre': self._current.name if self._current else None, **extra})

    def _finish(self, now, outcome, **extra):
        self.results.append({'manoeuvre': self._current.name, 'stage': self._current.stage,
                             'stage_name': STAGE_NAMES[self._current.stage], 'outcome': outcome,
                             'start': round(self._start, 3), 'end': round(now, 3), **extra})
        self._event(now, outcome, **extra)

    def _end(self, now, reason):
        self.state = DONE
        self._end_reason = reason
        self._event(now, 'session_end', reason=reason)

    def _brake(self, now, why):
        self._event(now, 'brake', reason=why)
        self.state = BRAKE

    def stop_command(self) -> Command:
        return Command(self._steer if self.state == BRAKE else 0.0, 0.0)

    def update(self, x: Inputs) -> Command:
        lim = self.limits
        fresh = (x.scan is not None and x.scan_age <= lim.input_timeout
                 and x.speed is not None and math.isfinite(x.speed) and x.speed_age <= lim.input_timeout)
        if self.state == DONE:
            return Command(0.0, 0.0)
        if x.voltage is not None and math.isfinite(x.voltage) and x.voltage < self.min_voltage:
            if self.state == RUN:
                self._finish(x.now, 'abandoned', reason='low battery')
            self._end(x.now, 'low battery')
            return Command(0.0, 0.0)
        # The deadman comes first. Releasing LB mid-manoeuvre brakes and abandons it.
        if not x.lb_held:
            if self.state == WAIT:
                self.state = IDLE   # the operator may move the car now; held again = check again
            if self.state == RUN:
                self._finish(x.now, 'interrupted', reason='LB released')
                tries = self._tries.get(self._current.name, 0)
                if tries < lim.max_retries:
                    self._tries[self._current.name] = tries + 1
                    self._queue.insert(0, self._current)
                self.state = BRAKE
            self._still_since = None
            return Command(self._steer if self.state == BRAKE else 0.0, 0.0)
        if not fresh:
            if self.state == RUN:
                self._finish(x.now, 'abandoned', reason='stale scan or speed')
                self._brake(x.now, 'stale scan or speed')
            self._still_since = None
            return self.stop_command()
        stopped = abs(x.speed) <= lim.stopped_speed
        if self.state == WAIT:
            return Command(0.0, 0.0)
        if self.state in (IDLE, BRAKE):
            if not stopped:
                self._still_since = None
                return self.stop_command()
            if self._still_since is None:
                self._still_since = x.now
            if x.now - self._still_since < lim.still_sec:
                return self.stop_command()
            self.state, self._steer = CHECK, 0.0
        if self.state == CHECK:
            return self._check(x)
        return self._run(x)

    def _check(self, x: Inputs) -> Command:
        if not self._queue:
            self._end(x.now, 'plan complete')
            return Command(0.0, 0.0)
        self._current = self._queue.pop(0)
        if self._current.stage == 0:
            self._reference_scan = np.asarray(x.scan.ranges, float).copy()
            self._wheel_seen = 0.0
        else:
            if not self.free_space or self.free_space[-1]['stage'] != self._current.stage:
                # Measured once per stage, from a standstill: what the car has to work with.
                self.free_space.append({'t': round(x.now, 3), 'stage': self._current.stage,
                                        **free_space_summary(x.scan, self.limits, self.body)})
            verdict = check_room(self._current, x.scan, self.limits, self.body, x.map_free)
            if not verdict.go:
                self._start = x.now
                if self.wait_for_room and self._current.name not in self._waited:
                    self._waited.add(self._current.name)
                    self._queue.insert(0, self._current)
                    self._event(x.now, 'need_room', reason=verdict.reason, room=verdict.as_dict(),
                                ask='release LB, move the car to open floor, hold LB again')
                    self.state = WAIT
                    return Command(0.0, 0.0)
                self._finish(x.now, 'skipped', reason=verdict.reason, room=verdict.as_dict())
                self._still_since = x.now  # still stopped: the next check may run next tick
                return Command(0.0, 0.0)
            self._event(x.now, 'go', room=verdict.as_dict())
        self.state, self._start, self._spin_since = RUN, x.now, None
        return self._run(x)

    def _run(self, x: Inputs) -> Command:
        lim, m = self.limits, self._current
        t = x.now - self._start
        cmd = m.command(t, lim.accel_cmd)
        if cmd is None:
            if m.stage == 0 and self._wheel_seen == 0:
                self._finish(x.now, 'failed', reason='the wheels never reached 70% of the commanded speed')
            else:
                self._finish(x.now, 'completed')
            self.state = BRAKE
            self._still_since = None
            return self.stop_command()
        steer, speed = cmd
        steer = min(max(steer, lim.steer_right), lim.steer_left)
        speed = min(max(speed, 0.0), lim.speed_cap)
        self._steer = steer
        clear, why = guard_clear(x.scan, max(x.speed, speed), steer, lim, self.body)
        if not clear:
            self._finish(x.now, 'abandoned', reason=why)
            self._brake(x.now, why)
            return self.stop_command()
        if x.yaw_rate is not None and math.isfinite(x.yaw_rate) and x.speed > 0.5:
            asked = abs(x.speed * math.tan(steer) / self.body.wheelbase)
            if abs(x.yaw_rate) > lim.spin_ratio * asked + 0.3:
                self._spin_since = x.now if self._spin_since is None else self._spin_since
                if x.now - self._spin_since >= lim.spin_sec:
                    self._finish(x.now, 'abandoned', reason='spin')
                    self._brake(x.now, 'spin')
                    return self.stop_command()
            else:
                self._spin_since = None
        if m.stage == 0:
            return self._wheels_off(x, t, steer, speed)
        return Command(steer, speed)

    def _wheels_off(self, x: Inputs, t, steer, speed) -> Command:
        # On a stand nothing in the scan moves. Rolling on the floor moves every wall
        # the car drives towards or away from (walls it drives along do not change), so
        # count beams that changed by more than 5 cm plus three times their range noise
        # (car 2: 1 cm + 1.5 mm per metre, docs/sim-calibration.md).
        ranges = np.asarray(x.scan.ranges, float)
        change = np.abs(ranges - self._reference_scan)
        ok = np.isfinite(change) & (self._reference_scan > 0.02)
        sigma = 0.01 + 0.0015 * self._reference_scan
        moved_share = float(np.mean(change[ok] > 0.05 + 3.0 * sigma[ok])) if ok.any() else 1.0
        if moved_share > 0.08:
            self._finish(x.now, 'abandoned', reason='the scan moved: the car is on the floor, not a stand')
            self._end(x.now, 'wheels-off check failed: the car is not on a stand')
            return Command(0.0, 0.0)
        if abs(x.speed) >= 0.7 * speed > 0:
            self._wheel_seen += 1
        return Command(steer, speed)

    def report(self) -> dict:
        counts = {}
        for r in self.results:
            counts[r['outcome']] = counts.get(r['outcome'], 0) + 1
        return {'state': self.state, 'end_reason': self._end_reason, 'wheels_off': self.wheels_off,
                'limits': {k: v for k, v in self.limits.__dict__.items()},
                'stages': [STAGE_NAMES[s] for s in self.plan.stages], 'counts': counts,
                'results': self.results, 'free_space': self.free_space, 'events': self.events,
                'remaining': [m.name for m in self._queue],
                'next': 'stage 5: run the explorer (docs/explorer.md) for limit probing on the course'}
