"""The venue tuner's driving: find this floor's grip limit in small steps, with no ROS.

Built on the staged autotester (autotest.py), which keeps every safety rule: LB on every tick, stale inputs, low
battery, the caps and the live guard. What is new is the driving itself (docs/venue-tuner.md):

1. **Steering steps** on a straight at 1.5 m/s: how late the steering answers, which way the gyro counts, and how
   wheel speed compares with the speed the LiDAR sees.
2. **Circle ladder**, left then right: one lap at 1.0 m/s to map the room, then 0.1 m/s faster at a time on the
   same steering. Each step compares the cornering the step asks for with the cornering the car delivers (gyro turn
   rate times speed). When two steps in a row deliver less than 30% of what they added, that is the limit: the car
   backs off at once, then climbs back once to confirm it.
3. **Stops** with a rising ask. Ground speed comes from the LiDAR, wheel speed from the motor controller. Wheels
   slower than the ground mean the tyres are slipping; a deceleration that stops rising without slip is the motor
   controller's limit, not the floor's.

A limit is only ever read from what the car did. The commanded values set the next step, never the result.

Anything wrong ends the whole session, and then there is no result: too little room, a slide, stale sensors, a low
battery, LB released twice in the same test, or two measurements that disagree. ``LimitTester.ok`` is True only
after every test finished cleanly, and nothing may be written for the drivers unless it is.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math

import numpy as np

from car_explorer import autotest
from car_explorer.autotest import (BRAKE, IDLE, RUN, WAIT, Autotester, Command, Inputs, Scan, _finite, _require,
                                   guard_clear)
from car_explorer.scan_motion import MotionError, heading_change, track_motion

autotest.STAGE_NAMES.update({6: 'steering_steps', 7: 'circle_ladder', 8: 'stops'})
STEER, CIRCLE, STOP = 6, 7, 8


class BadTest(Exception):
    """This test cannot give a trustworthy number; the message says why, for the operator."""


@dataclass
class LimitInputs(Inputs):
    """The autotester's inputs plus the IMU's sideways acceleration (m/s^2, left positive; None if unknown) and the
    age of the gyro reading. The tuner needs a real gyro: odometry's yaw rate is computed from the command."""
    lateral_accel: float | None = None
    yaw_rate_age: float = 0.0
    scan_stamp: float | None = None     # s, same clock as ``now``; None: now - scan_age


@dataclass(frozen=True)
class LimitPlan:
    # Which tests to drive, in order.
    tests: tuple = ('steer', 'left', 'right', 'stops')
    # --- Steering steps.
    steer_speed: float = 1.5            # m/s
    steer_step: float = 0.20            # rad each way
    steer_hold: float = 0.35            # s per step
    steer_cruise: float = 0.6           # s straight first: wheel speed against the LiDAR
    # --- Circle ladder.
    circle_radius: float = 1.0          # m
    start_speed: float = 1.0            # m/s, the mapping lap
    speed_step: float = 0.1             # m/s
    coarse_step: float = 0.2            # m/s, while the ask is under coarse_below
    coarse_below: float = 1.5           # m/s^2
    settle_sec: float = 0.6             # s after a step before measuring
    window_sec: float = 1.0             # s measured at least, and half a lap at least
    gain_floor: float = 0.30            # a step that delivers less than this share of what it added is at the limit
    steps_to_confirm: int = 2           # that many in a row
    back_off_decel: float = 1.5         # m/s^2, easing off with the wheels still turned
    repeat_tolerance: float = 0.10      # the second climb must agree this well
    # --- Slides.
    slide_ratio: float = 1.15           # turning this many times what the steering asks for is the rear letting go
    slide_rate: float = 0.12            # rad/s on top, above the gyro's noise
    slide_accel: float = 1.6            # m/s^2 between the sideways reading and speed x turn rate, filtered
    slide_ticks: int = 3
    # --- Stops.
    stop_speeds: tuple = (3.0, 2.5, 2.0)   # m/s; the fastest that fits is used
    stop_cruise: float = 0.4            # s at speed before braking
    stop_step: float = 0.5              # m/s^2 between asks
    stop_first: float = 2.5             # m/s^2, lower on a slippery floor
    stop_last: float = 6.0              # m/s^2, never asked above
    stop_shortfall: float = 0.85        # a stop that gets less than this share of its ask is past the limit
    slip_limit: float = 0.12            # wheels this much slower than the ground are slipping
    speed_loop_gain: float = 7.0        # 1/s, first guess of the VESC speed loop; measured after the first stop
    # --- What the sensors must agree on.
    gyro_tolerance: float = 0.05        # gyro lap against LiDAR lap
    wheel_tolerance: float = 0.15       # wheel speed against LiDAR speed
    max_scan_lag: float = 0.10          # s a scan's picture may be older than its time stamp, against the gyro
    stop_timeout: float = 6.0           # s a car told to stop may take to stand still
    # --- Room.
    expected_grip: float = 5.0          # m/s^2, the floor the first circle must have room for; each step is checked too
    drift_room: float = 0.3             # m the circle may wander during a climb
    room_tries: int = 3                 # times the operator may move the car before a test gives up on room
    ladder_margin: float = 0.25         # m kept clear past the worst case
    assumed_decel: float = 1.5          # m/s^2 for stopping distances until the floor has shown more
    decel_share: float = 0.7            # of the hardest cornering delivered so far

    def __post_init__(self):
        _require(len(self.tests) > 0 and all(t in ('steer', 'left', 'right', 'stops') for t in self.tests),
                 "tests must be from 'steer', 'left', 'right', 'stops'")
        _require(len(set(self.tests)) == len(self.tests), 'each test may be listed once')
        numbers = {k: v for k, v in self.__dict__.items() if k not in ('tests', 'stop_speeds')}
        for name, value in numbers.items():
            _require(_finite(value) and value > 0, f'{name} must be a positive number')
        _require(0.8 <= self.circle_radius <= 3.0, 'circle_radius must be 0.8 to 3.0 m')
        _require(self.start_speed <= 1.2, 'start_speed must be at most 1.2 m/s: the first lap maps the room')
        _require(self.speed_step <= 0.2 and self.coarse_step <= 0.2, 'speed steps must be at most 0.2 m/s')
        _require(self.gain_floor < 1 and self.stop_shortfall < 1 and self.slide_ratio > 1.05,
                 'gain_floor and stop_shortfall < 1, slide_ratio > 1.05')
        _require(self.ladder_margin >= 0.2, 'ladder_margin must be at least 0.2 m')
        _require(self.assumed_decel <= 2.0 and self.decel_share <= 0.85, 'assumed_decel <= 2.0, decel_share <= 0.85')
        _require(isinstance(self.stop_speeds, tuple) and self.stop_speeds
                 and all(_finite(v) and 1.5 <= v <= 3.0 for v in self.stop_speeds), 'stop_speeds must be 1.5 to 3.0 m/s')


@dataclass(frozen=True)
class Job:
    name: str
    stage: int
    side: int = 0


# --- room ----------------------------------------------------------------------------------

def circle_room_needed(radius: float, stop: float, body, margin: float) -> float:
    """Clear radius (m) round the circle's centre for a car on a circle of ``radius`` that stops in ``stop`` m.

    The worst case is the front letting go completely: the car leaves on the tangent and its outer front corner ends
    ``stop`` + front reach along it.
    """
    return math.hypot(radius + body.half_width, stop + body.front_reach) + margin


def ladder_room(plan, limits, body) -> float:
    """Clear radius (m) a whole climb needs on a floor of ``plan.expected_grip``: the most any of its steps needs, five
    steps past the limit included. Known before the car moves, so the operator finds the space once."""
    need, delivered, v = 0.0, 0.0, plan.start_speed
    top = min(limits.speed_cap, math.sqrt(plan.expected_grip * plan.circle_radius) + 5 * plan.speed_step)
    while v <= top + 1e-9:
        decel = assumed_decel(plan, delivered)
        stop = replace(limits, brake_decel=decel).stopping_distance(v)
        radius = max(plan.circle_radius, v * v / delivered if delivered else 0.0)
        need = max(need, circle_room_needed(radius, stop, body, plan.ladder_margin))
        delivered = min(plan.expected_grip, v * v / plan.circle_radius)
        v += plan.coarse_step if delivered < plan.coarse_below else plan.speed_step
    return need


def assumed_decel(plan, hardest) -> float:
    """The braking (m/s^2) stopping distances may count on, once the floor has delivered ``hardest`` in a corner."""
    return min(3.0, max(plan.assumed_decel, plan.decel_share * hardest))


def clear_radius(points: np.ndarray, centre) -> float:
    """Distance from ``centre`` to the nearest thing seen: the third nearest point, so one stray beam does not count
    as a wall and three do. inf with nothing seen."""
    if len(points) == 0:
        return math.inf
    d = np.hypot(points[:, 0] - centre[0], points[:, 1] - centre[1])
    k = min(2, len(d) - 1)
    return float(np.partition(d, k)[k])


def clear_ahead(scan: Scan, body, margin: float, max_range: float) -> float:
    """Clear floor (m from the rear axle) in the body's strip straight ahead; 0 when the scanner cannot see it."""
    pts = scan.points(body, max_range)
    strip = pts[(np.abs(pts[:, 1]) <= body.half_width + margin) & (pts[:, 0] > 0.0)] if len(pts) else pts
    seen = float(scan.free_distance(np.array([0.0]), max_range)[0])
    if seen <= 0.0:
        return 0.0
    return min(float(strip[:, 0].min()) if len(strip) else math.inf, body.lidar_x + max_range)


# --- one test's driving ----------------------------------------------------------------------

@dataclass
class Log:
    """What the car did, one row per tick, and the scans of the straight tests."""
    t: list = field(default_factory=list)
    steer: list = field(default_factory=list)
    speed_cmd: list = field(default_factory=list)
    speed: list = field(default_factory=list)
    yaw_rate: list = field(default_factory=list)
    lateral: list = field(default_factory=list)
    scans: list = field(default_factory=list)      # (stamp, Scan)

    def add(self, x: LimitInputs, steer, speed_cmd, keep_scan):
        self.t.append(x.now)
        self.steer.append(steer)
        self.speed_cmd.append(speed_cmd)
        self.speed.append(x.speed)
        self.yaw_rate.append(x.yaw_rate)
        self.lateral.append(math.nan if x.lateral_accel is None else x.lateral_accel)
        if keep_scan:
            stamp = x.scan_stamp if x.scan_stamp is not None else x.now - x.scan_age
            if not self.scans or stamp > self.scans[-1][0] + 1e-6:
                self.scans.append((stamp, x.scan))

    def array(self, name):
        return np.asarray(getattr(self, name), float)


class SteeringSteps:
    """Straight at one speed, then the wheels one way and the other."""

    def __init__(self, session):
        self.s, self.p, self.log = session, session.tests, Log()
        p, lim = self.p, session.limits
        ramp, hold = p.steer_speed / lim.accel_cmd + 0.3, p.steer_hold
        amp = min(p.steer_step, lim.steer_left, -lim.steer_right)
        edges, t = [(0.0, 0.0)], ramp + p.steer_cruise
        for k, seconds in enumerate((hold / 2, hold, hold, hold, hold, hold / 2)):
            edges.append((t, amp if k % 2 == 0 else -amp))
            t += seconds
        edges.append((t, 0.0))
        self.edges, self.end = edges, t + 0.2
        self.first_edge = edges[1][0]

    def room(self, scan):
        p, s = self.p, self.s
        length = p.steer_speed * self.end - p.steer_speed ** 2 / (2 * s.limits.accel_cmd) + s.stop_distance(p.steer_speed)
        have = clear_ahead(scan, s.body, s.limits.margin, s.limits.max_range) - s.body.front_reach - s.limits.margin
        return have >= length, f'steering steps need {length + s.body.front_reach + s.limits.margin:.1f} m clear ahead, '\
                               f'there is {have + s.body.front_reach + s.limits.margin:.1f} m'

    def command(self, x, t):
        if t >= self.end:
            return None
        steer = [a for when, a in self.edges if t >= when][-1]
        speed = min(self.p.steer_speed, self.s.limits.accel_cmd * t + 0.3)
        self.log.add(x, steer, speed, keep_scan=True)
        return steer, speed

    def analyse(self):
        log, p = self.log, self.p
        t = log.array('t') - log.t[0]
        cruise = (t > self.first_edge - p.steer_cruise) & (t < self.first_edge)
        stamps = [(when - log.t[0], scan) for when, scan in log.scans]
        ground, _ = ground_speed([z for z in stamps if self.first_edge - p.steer_cruise < z[0] < self.first_edge + 0.05],
                                 self.s.body)
        wheel = float(np.mean(log.array('speed')[cruise]))
        command = float(np.mean(log.array('speed_cmd')[cruise]))
        steps = t >= self.first_edge
        steer, yaw_rate = log.array('steer'), log.array('yaw_rate')
        turn = max((float(np.corrcoef(np.roll(steer, late)[steps], yaw_rate[steps])[0, 1]) for late in range(2, 13)),
                   default=0.0) if np.ptp(yaw_rate[steps]) > 0.2 else 0.0
        if not turn > 0.7:
            raise BadTest('the gyro does not follow the steering: its sign or mounting is wrong, or it is not running')
        self.s.set_wheel_scale(wheel / ground)
        self.s.trim = float(np.mean(log.array('yaw_rate')[cruise]) / wheel)   # 1/m the car turns with the wheels straight
        self.s.scan_lag = scan_lag(stamps, t, log.array('yaw_rate'), p.max_scan_lag)
        return dict(scan_lag=self.s.scan_lag, wheel_over_ground=wheel / ground, ground_over_command=ground / command,
                    trim_curvature=self.s.trim)


def scan_lag(scans, t, yaw_rate, most):
    """Seconds the LiDAR's picture is behind its time stamp, from the heading it saw against the gyro's. In a hard stop
    each 25 ms of it would read as about 5% wheel slip."""
    try:
        times, poses = track_motion(scans)
    except MotionError as exc:
        raise BadTest(f'cannot time the LiDAR against the gyro: {exc}') from exc
    seen = np.unwrap(poses[:, 2])
    turned = np.concatenate(([0.0], np.cumsum(0.5 * (yaw_rate[1:] + yaw_rate[:-1]) * np.diff(t))))
    lags, errors = np.arange(-most - 0.02, most + 0.0201, 0.0025), []
    for lag in lags:
        gyro = np.interp(times - lag, t, turned)
        basis = np.column_stack((gyro, times, np.ones(len(times))))
        errors.append(float(np.sum((seen - basis @ np.linalg.lstsq(basis, seen, rcond=None)[0]) ** 2)))
    lag = float(lags[int(np.argmin(errors))])
    if abs(lag) > most:
        raise BadTest(f'LiDAR and gyro are more than {1000 * most:.0f} ms apart: check the clocks and time stamps')
    return lag


class CircleLadder:
    """One side's climb. ``steps`` holds (asked, delivered, speed, turn rate, samples) per measured step."""

    def __init__(self, session, side):
        self.s, self.p, self.side, self.log = session, session.tests, side, Log()
        steer = math.atan(session.body.wheelbase / self.p.circle_radius)
        limit = session.limits.steer_left if side > 0 else -session.limits.steer_right
        _require(steer <= limit, f'a {self.p.circle_radius} m circle needs {steer:.3f} rad, over the limit {limit:.3f}')
        self.steer = side * steer
        self.v_cmd = self.p.start_speed
        self.phase, self.phase_t, self.phase_yaw = 'map', 0.0, 0.0
        self.x = self.y = self.yaw = 0.0
        self.last_t, self.tick = None, 0
        self.points, self.first_scan = [], None
        self.window, self.window_yaw, self.steps, self.low = [], None, [], 0
        self.repeat, self.kind, self.gyro_error = None, None, None
        self.slide_count, self.lateral_lp, self.lateral_bias, self.bias = 0, 0.0, [], None
        self.k_ref = self.k_last = None

    @property
    def best(self):
        return max((d for _, d, *_ in self.steps), default=0.0)

    def room(self, scan):
        s, p = self.s, self.p
        # Once one side is measured, the other needs room for that floor, not for the grippiest one.
        known = replace(p, expected_grip=s.hardest) if s.hardest > 1.0 else p
        need = ladder_room(known, s.limits, s.body) + p.drift_room
        have = clear_radius(scan.points(s.body, s.limits.max_range), (0.0, self.side * p.circle_radius))
        side = 'left' if self.side > 0 else 'right'
        return have >= need, (f'the {side} circle is centred {p.circle_radius:.1f} m to the car\'s {side}; it needs '
                              f'{need:.1f} m clear all round that point and has {have:.1f} m')

    # -- each tick
    def command(self, x, t):
        dt = 0.0 if self.last_t is None else min(0.1, t - self.last_t)
        self.last_t, self.tick = t, self.tick + 1
        v, r = x.speed / self.s.wheel_scale, x.yaw_rate
        self.yaw += r * dt
        self.x += v * math.cos(self.yaw) * dt
        self.y += v * math.sin(self.yaw) * dt
        if self.tick % 5 == 0:
            self._see(x.scan)
        self._watch_for_a_slide(x, v, r)
        steer, speed = self._phase(x, t, v, r)
        self.log.add(x, steer, speed if speed is not None else 0.0, keep_scan=False)
        if speed is None:
            return None
        return steer, speed

    def _go(self, phase, t):
        self.phase, self.phase_t, self.phase_yaw, self.window, self.window_yaw = phase, t, self.yaw, [], None

    def _phase(self, x, t, v, r):
        p, turned = self.p, abs(self.yaw - self.phase_yaw)
        since = t - self.phase_t
        if self.phase == 'map':
            if since < 1.5:      # reach speed before the lap counts
                self.phase_yaw = self.yaw
                self.first_scan = None
                return self.steer, min(self.v_cmd, 0.3 + self.s.limits.accel_cmd * t)
            if self.first_scan is None:
                self.first_scan = x.scan
            self.window.append((v, r))
            self.lateral_bias.append((x.lateral_accel or 0.0) - v * r)
            if turned >= 2.0 * math.pi:
                self._check_gyro(x.scan)
                self.bias = float(np.mean(self.lateral_bias))
                self._measure()
                self._raise(t)
            elif since > 25.0:
                raise BadTest('the car did not complete a lap in 25 s: check the drive and the gyro')
        elif self.phase in ('step', 'repeat_low', 'repeat'):
            if since >= p.settle_sec:
                if self.window_yaw is None:
                    self.window_yaw = self.yaw
                self.window.append((v, r))
                if since - p.settle_sec >= p.window_sec and abs(self.yaw - self.window_yaw) >= math.pi:
                    self._step_done(t)
        elif self.phase == 'ease':
            speed = max(0.0, self.ease_from - p.back_off_decel * since)
            return (self.steer, speed) if speed > 0.6 else (self.steer, None)
        return self.steer, self.v_cmd

    def _measure(self):
        w = np.asarray(self.window)
        v, r = float(np.mean(w[:, 0])), float(abs(np.mean(w[:, 1])))
        if not self.steps:
            self.k_ref = r / v           # what this steering turns when nothing slips, 1/m
        self.k_last = r / v
        out = (v * v * self.k_ref, v * r, v, r, len(w))
        return out

    def _raise(self, t):
        """After a clean step: the next speed, if there is room for it."""
        step = self._measure() if not self.steps else None
        if step is not None:
            self.steps.append(step)
        s, p = self.s, self.p
        asked, delivered, v, _r, _n = self.steps[-1]
        dv = p.coarse_step if asked < p.coarse_below else p.speed_step
        nxt = round(self.v_cmd + dv, 3)
        if nxt > s.limits.speed_cap + 1e-9:
            raise BadTest(f'no limit found up to the {s.limits.speed_cap:.1f} m/s cap: the car delivered '
                          f'{self.best:.1f} m/s^2 and was still gaining. Use a tighter circle_radius')
        s.learn(delivered)
        v_next = v * nxt / self.v_cmd
        self._need_room(v_next, delivered)
        self.v_cmd = nxt
        self._go('step', t)

    def _need_room(self, v_next, delivered):
        """Room for the next step, if it adds no grip at all: the circle then grows to v^2 / delivered."""
        s, p = self.s, self.p
        radius_now = 1.0 / self.k_last
        radius = max(radius_now, v_next * v_next / delivered)
        centre = (self.x - self.side * radius_now * math.sin(self.yaw), self.y + self.side * radius_now * math.cos(self.yaw))
        need = circle_room_needed(radius, s.stop_distance(v_next), s.body, p.ladder_margin)
        have = clear_radius(np.vstack([q for _, q in self.points]) if self.points else np.zeros((0, 2)), centre)
        self.room_have, self.room_need = have, need
        if have < need:
            raise BadTest(f'too little room: {v_next:.1f} m/s needs {need:.1f} m clear round the circle\'s centre and '
                          f'there is {have:.1f} m (delivered {self.best:.1f} m/s^2 so far, limit not reached)')

    def _step_done(self, t):
        p, step = self.p, self._measure()
        if self.phase == 'repeat_low':
            self.v_cmd = self.v_best
            return self._go('repeat', t)
        if self.phase == 'repeat':
            self.repeat = step[1]
            if abs(self.repeat - self.best) > p.repeat_tolerance * self.best:
                raise BadTest(f'the two climbs disagree: {self.best:.2f} then {self.repeat:.2f} m/s^2')
            return self._ease(t)
        asked0, delivered0, *_ = self.steps[-1]
        gain = (step[1] - delivered0) / max(step[0] - asked0, 1e-6)
        self.steps.append(step)
        self.low = self.low + 1 if gain < p.gain_floor else 0
        if self.low >= p.steps_to_confirm or step[1] < 0.9 * self.best:
            return self._limit_found(t)
        self._raise(t)

    def _limit_found(self, t):
        self.kind = 'front'
        index = int(np.argmax([d for _, d, *_ in self.steps]))
        self.v_best = round(self.steps[index][2] / self.steps[-1][2] * self.v_cmd, 3)
        self.v_cmd = max(self.p.start_speed, self.v_best - 0.4)   # back off at once, wheels still turned
        self._go('repeat_low', t)

    def _ease(self, t):
        self.ease_from = self.v_cmd
        self._go('ease', t)

    # -- the room, the gyro, a slide
    def _see(self, scan):
        pts = scan.points(self.s.body, self.s.limits.max_range)[::4]
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        world = np.column_stack((self.x + c * pts[:, 0] - s * pts[:, 1], self.y + s * pts[:, 0] + c * pts[:, 1]))
        self.points.append((self.yaw, world))
        # Only the last lap: the frame drifts, and people and boxes move.
        self.points = [q for q in self.points if abs(self.yaw - q[0]) <= 2.0 * math.pi + 0.3]

    def _check_gyro(self, scan):
        """The gyro says one lap: the room must look the way it did when the lap began."""
        try:
            left_over = heading_change(self.first_scan, scan)
        except MotionError as exc:
            raise BadTest(f'cannot check the gyro against the LiDAR: {exc}') from exc
        self.gyro_error = self.side * left_over / (2.0 * math.pi)
        if abs(self.gyro_error) > self.p.gyro_tolerance:
            raise BadTest(f'gyro and LiDAR disagree by {100 * abs(self.gyro_error):.0f}% over a lap: '
                          'calibrate the IMU first')

    def _watch_for_a_slide(self, x, v, r):
        if self.k_ref is None or v < 0.8:
            return
        p = self.p
        # The front letting go turns the car less than the steering asks; turning more than that is the rear.
        too_much = self.side * r > p.slide_ratio * self.k_ref * v + p.slide_rate
        if x.lateral_accel is not None and self.bias is not None:
            gap = (x.lateral_accel - self.bias) - v * r
            self.lateral_lp += 0.1 * (gap - self.lateral_lp)       # 0.25 s at 40 Hz
            too_much = too_much or abs(self.lateral_lp) > p.slide_accel
        self.slide_count = self.slide_count + 1 if too_much else 0
        if self.slide_count >= p.slide_ticks:
            self.kind = 'rear'
            raise Slide(f'the rear let go at {v:.1f} m/s, after a clean {self.best:.1f} m/s^2')

    def analyse(self):
        if self.kind != 'front' or self.repeat is None:
            raise BadTest('the circle ended before the limit was confirmed')
        return dict(steps=[tuple(round(v, 4) for v in s) for s in self.steps], limit=self.best, repeat=self.repeat,
                    kind=self.kind, gyro_error=self.gyro_error, k_ref=self.k_ref, steer=self.steer,
                    radius=self.p.circle_radius)


class Slide(BadTest):
    """The rear let go: straighten the wheels and stop (the shortest way out in the simulator)."""


class HardStop:
    """Run up, hold, then ramp the speed command down at the asked deceleration.

    The ramp starts ``ask / loop_gain`` below the car's speed, so the speed loop brakes at the asked rate at once. It
    runs on the clock, not on the wheels: when the tyres slip and the wheels slow too much, the command is above them
    and the motor controller lets go by itself."""

    def __init__(self, session, ask):
        self.s, self.p, self.ask, self.log = session, session.tests, ask, Log()
        self.speed = None
        self.brake_t = None

    def _length(self, v):
        lim = self.s.limits
        # A gentle stop is longer than the hardest one the floor allows.
        stop = replace(lim, brake_decel=min(lim.brake_decel, 0.9 * self.ask)).stopping_distance(v)
        return v * v / (2 * lim.accel_cmd) + 0.25 * v + v * self.p.stop_cruise + stop

    def room(self, scan):
        s = self.s
        extra = s.body.front_reach + s.limits.margin + 0.2      # the guard trips 0.15 m early
        have = clear_ahead(scan, s.body, s.limits.margin, s.limits.max_range)
        speeds = [v for v in sorted(self.p.stop_speeds, reverse=True) if v <= s.limits.speed_cap]
        if s.stop_speed is not None:       # every stop of a session starts from the same speed
            speeds = [s.stop_speed]
        for v in speeds:
            if have >= self._length(v) + extra:
                self.speed = s.stop_speed = v
                return True, 'room'
        need = self._length(speeds[-1]) + extra if speeds else math.inf
        return False, f'the stops need {need:.1f} m clear ahead and there is {have:.1f} m; turn the car round'

    def command(self, x, t):
        lim, v = self.s.limits, self.speed
        steer = -math.atan(self.s.trim * self.s.body.wheelbase)
        ramp = v / lim.accel_cmd
        if t < ramp + 0.25 + self.p.stop_cruise:
            speed = min(v, 0.3 + lim.accel_cmd * t)
        else:
            if self.brake_t is None:
                self.brake_t = x.now
            speed = max(0.0, v - self.ask * (x.now - self.brake_t) - self.ask / self.s.loop_gain)
            if x.speed < 0.08 or x.now - self.brake_t > 4.0:
                return None
        self.log.add(x, steer, speed, keep_scan=t > ramp)
        return steer, speed

    def analyse(self):
        s, log = self.s, self.log
        if self.brake_t is None:
            raise BadTest('the stop ended before the car braked')
        t = log.array('t')
        scans = [(when, scan) for when, scan in log.scans if when >= self.brake_t - self.p.stop_cruise]
        times, along = ground_track(scans, s.body)
        times = times - s.scan_lag
        before = times <= self.brake_t + 0.02
        if before.sum() < 5:
            raise BadTest('too few LiDAR scans before the stop')
        v0 = float(np.polyfit(times[before], along[before], 1)[0])
        # The steady part of the stop, on the ground: from 80% to 30% of the starting speed.
        speed = np.gradient(along, times)
        speed = np.convolve(np.pad(speed, 2, mode='edge'), np.ones(5) / 5, 'valid')
        after = times > self.brake_t
        inside = np.flatnonzero(after & (speed <= 0.80 * v0) & (speed >= 0.30 * v0))
        if len(inside) < 6:
            raise BadTest('too few LiDAR scans during the stop')
        a, b = times[inside[0]], times[inside[-1]]
        part = (times >= a) & (times <= b)
        c, cov = np.polyfit(times[part] - a, along[part], 2, cov=True)
        decel, sd = -2.0 * float(c[0]), 2.0 * float(math.sqrt(max(cov[0, 0], 0.0)))
        wheel = log.array('speed') / s.wheel_scale
        ticks = (t >= a) & (t <= b)
        fit = np.polyval(np.polyder(c), t[ticks] - a)
        slip = float(1.0 - np.mean(wheel[ticks]) / np.mean(fit))
        wheel_decel = -float(np.polyfit(t[ticks], wheel[ticks], 1)[0])
        # How late braking bites, as gap_follow counts it: distance = v0 * T + (v0^2 - v1^2) / (2 a).
        v1 = float(np.polyval(np.polyder(c), b - a))
        start = float(np.interp(self.brake_t, times, along))
        distance = float(np.interp(b, times, along)) - start
        late = (distance - (v0 * v0 - v1 * v1) / (2.0 * decel)) / v0
        before = (t >= self.brake_t - self.p.stop_cruise + 0.1) & (t <= self.brake_t)
        scale = float(np.mean(log.array('speed')[before])) / v0
        # How far the car is behind the command, both as speeds over the ground: a command need not be in the
        # units odometry reports.
        offset = float(np.mean(wheel[ticks] - log.array('speed_cmd')[ticks] * v0 / self.speed))
        return dict(ask=self.ask, decel=decel, decel_sd=sd, wheel_decel=wheel_decel, slip=slip, start_speed=v0,
                    transport=late, offset=offset, distance=distance, wheel_over_ground=scale,
                    command_speed=self.speed)


def ground_track(scans, body):
    """(times, metres along the car's own heading) of the LiDAR's motion over ``scans``."""
    try:
        times, poses = track_motion(scans)
    except MotionError as exc:
        raise BadTest(f'cannot measure ground speed from the LiDAR: {exc}') from exc
    steps = np.diff(poses[:, :2], axis=0)
    mid = 0.5 * (poses[1:, 2] + poses[:-1, 2])
    along = np.concatenate(([0.0], np.cumsum(steps[:, 0] * np.cos(mid) + steps[:, 1] * np.sin(mid))))
    return times, along


def ground_speed(scans, body):
    """(speed m/s, standard error) over ``scans``, which must be at a steady speed."""
    times, along = ground_track(scans, body)
    if len(times) < 6:
        raise BadTest('too few LiDAR scans to measure ground speed')
    c, cov = np.polyfit(times, along, 1, cov=True)
    if c[0] < 0.3:
        raise BadTest('the LiDAR does not see the car moving')
    return float(c[0]), float(math.sqrt(cov[0, 0]))


# --- the session ------------------------------------------------------------------------------

@dataclass
class LimitTester(Autotester):
    """The tuner's session. Call ``update`` every tick with LimitInputs, as the autotester's.

    ``ok`` is True once every test has finished cleanly; ``measurements`` holds one dict per test. Any other end
    leaves ``ok`` False and ``why`` with the reason, in words for the operator."""
    tests: LimitPlan = field(default_factory=LimitPlan)
    measurements: dict = field(default_factory=dict)
    ok: bool = False
    why: str = ''
    wheel_scale: float = 1.0      # wheel speed over ground speed
    trim: float = 0.0             # 1/m
    scan_lag: float = 0.0         # s
    loop_gain: float = 0.0        # 1/s, deceleration per m/s of speed offset
    stop_speed: float | None = None
    hardest: float = 0.0          # m/s^2, hardest clean cornering so far
    _runner: object = None
    _asked: dict = field(default_factory=dict)
    _slow: float = 0.0            # m/s, the wheel speed smoothed over 0.25 s, for judging a standstill
    _braking_since: float | None = None

    def __post_init__(self):
        _require(isinstance(self.tests, LimitPlan), 'tests must be a LimitPlan')
        _require(self.wheels_off is False, 'the tuner has no stand stage of its own: run the autotester with wheels_off')
        self.loop_gain = self.tests.speed_loop_gain
        table = {'steer': Job('steering_steps', STEER), 'left': Job('circle_left', CIRCLE, 1),
                 'right': Job('circle_right', CIRCLE, -1), 'stops': Job('stop_1', STOP)}
        self._queue = [table[name] for name in self.tests.tests]
        self._set_decel()

    # -- what the session has learnt
    def learn(self, delivered):
        self.hardest = max(self.hardest, delivered)
        self._set_decel()

    def _set_decel(self):
        """Stopping distances use a deceleration this floor has already shown it can give, never the shipped guess."""
        self.limits = replace(self.limits, brake_decel=assumed_decel(self.tests, self.hardest))

    def stop_distance(self, speed):
        return self.limits.stopping_distance(speed)

    def set_wheel_scale(self, scale):
        if abs(scale - 1.0) > self.tests.wheel_tolerance:
            raise BadTest(f'wheel speed is {100 * (scale - 1):+.0f}% off the LiDAR\'s ground speed: '
                          'calibrate odometry first')
        self.wheel_scale = scale

    # -- the autotester's hooks
    def update(self, x: LimitInputs) -> Command:
        # The gyro is as necessary as the scan here, so a missing one is a stale input.
        if x.yaw_rate is None or not math.isfinite(x.yaw_rate) or x.yaw_rate_age > self.limits.input_timeout:
            x = replace(x, speed_age=math.inf)
        if x.speed is not None and math.isfinite(x.speed):
            self._slow += 0.1 * (x.speed - self._slow)
            if self.state in (IDLE, BRAKE) and abs(x.speed) < 0.3:
                x = replace(x, speed=self._slow)          # one noisy reading must not restart the wait for a standstill
        out = super().update(x)
        if self.state != BRAKE:
            self._braking_since = None
        elif self._braking_since is None:
            self._braking_since = x.now
        elif x.now - self._braking_since > self.tests.stop_timeout:
            self.why = self.why or (f'the car still reads {self._slow:.2f} m/s {self.tests.stop_timeout:.0f} s after it was '
                                    'told to stop: let go of LB, and check the drive before trying again')
            self._end(x.now, f'stopped, nothing written: {self.why}')
        return out

    def _bad(self, now, why):
        self.why = self.why or why

    def _check(self, x: LimitInputs) -> Command:
        if self._runner is not None:
            done, self._runner = self._runner, None
            if self.results and self.results[-1]['outcome'] == 'completed':
                self._analyse(done, x.now)
        bad = next((r for r in self.results if r['outcome'] in ('abandoned', 'failed', 'skipped')), None)
        if bad or self.why:
            self.why = self.why or bad.get('reason', bad['outcome'])
            self._end(x.now, f'stopped, nothing written: {self.why}')
            return Command(0.0, 0.0)
        cut = [r['manoeuvre'] for r in self.results if r['outcome'] == 'interrupted']
        if any(cut.count(name) > self.limits.max_retries for name in cut):
            self.why = 'LB released twice in the same test'
            self._end(x.now, f'stopped, nothing written: {self.why}')
            return Command(0.0, 0.0)
        if not self._queue:
            self._agree()
            self.ok = not self.why
            self._end(x.now, 'plan complete' if self.ok else f'stopped, nothing written: {self.why}')
            return Command(0.0, 0.0)
        self._current = self._queue.pop(0)
        runner = self._make(self._current)
        go, why = runner.room(x.scan)
        if not go:
            self._start = x.now
            self._asked[self._current.name] = self._asked.get(self._current.name, 0) + 1
            if self.wait_for_room and self._asked[self._current.name] <= self.tests.room_tries:
                self._queue.insert(0, self._current)
                self._event(x.now, 'need_room', reason=why, ask='release LB, move the car, hold LB again')
                self.state = WAIT
                return Command(0.0, 0.0)
            self._finish(x.now, 'skipped', reason=why)
            self.why = why
            self._end(x.now, f'stopped, nothing written: {why}')
            return Command(0.0, 0.0)
        self._event(x.now, 'go')
        self._runner = runner
        self.state, self._start, self._spin_since = RUN, x.now, None
        return self._run(x)

    def _make(self, test):
        if test.stage == STEER:
            return SteeringSteps(self)
        if test.stage == CIRCLE:
            return CircleLadder(self, test.side)
        return HardStop(self, self._next_ask())

    def _next_ask(self):
        p, stops = self.tests, self.measurements.get('stops', [])
        if not stops:
            return min(p.stop_first, max(1.5, 0.6 * self.hardest)) if self.hardest else 1.5
        return stops[-1]['ask'] + p.stop_step

    def _run(self, x: LimitInputs) -> Command:
        lim, runner = self.limits, self._runner
        t = x.now - self._start
        try:
            cmd = runner.command(x, t)
        except Slide as exc:
            self.why = str(exc)
            self._finish(x.now, 'abandoned', reason=str(exc))
            self._brake(x.now, 'slide')
            self._steer = 0.0          # wheels straight and a full stop: under 0.9 m to a standstill in the simulator
            return self.stop_command()
        except BadTest as exc:
            self.why = str(exc)
            self._finish(x.now, 'failed', reason=str(exc))
            self._brake(x.now, str(exc))
            return self.stop_command()
        if cmd is None:
            self._finish(x.now, 'completed')
            self.state, self._still_since = BRAKE, None
            return self.stop_command()
        steer = min(max(cmd[0], lim.steer_right), lim.steer_left)
        speed = min(max(cmd[1], 0.0), lim.speed_cap)
        self._steer = steer
        # The guard follows the arc the wheels ask for and the wider one the car is really on.
        braking = getattr(runner, 'brake_t', None) is not None
        arcs = [steer]
        if x.speed > 0.8:
            real = math.atan(x.yaw_rate / x.speed * self.body.wheelbase)
            if abs(real - steer) > 0.01:       # the same arc needs no second look: 40 Hz on the car's computer
                arcs.append(real)
        for arc in arcs:
            clear, why = guard_clear(x.scan, max(x.speed, 0.0 if braking else speed), arc, lim, self.body)
            if not clear:
                self._finish(x.now, 'abandoned', reason=why)
                self._brake(x.now, why)
                return self.stop_command()
        return Command(steer, speed)

    # -- after each test, standing still
    def _analyse(self, runner, now):
        try:
            result = runner.analyse()
        except BadTest as exc:
            self.why = str(exc)
            self._event(now, 'bad_result', reason=self.why)
            return
        name = self._current.name
        self._event(now, 'measured', **{k: v for k, v in result.items() if k != 'steps'})
        if self._current.stage != STOP:
            self.measurements[name] = result
            if self._current.stage == STEER:
                self.measurements['steer_log'] = runner.log
            return
        stops = self.measurements.setdefault('stops', [])
        stops.append(result)
        if len(stops) == 1:
            self.loop_gain = min(20.0, max(1.0, result['wheel_decel'] / max(result['offset'], 0.05)))
        if self._stops_done(stops):
            return
        self._queue.insert(0, Job(f'stop_{len(stops) + 1}', STOP))

    def _stops_done(self, stops) -> bool:
        p, last = self.tests, stops[-1]
        if last['slip'] > p.slip_limit:
            self.measurements['stop_kind'] = 'tyres'
            return True
        # Two stops in a row that got clearly less than they asked for, with the wheels still gripping.
        if len(stops) >= 2 and all(s['decel'] < p.stop_shortfall * s['ask'] for s in stops[-2:]):
            self.measurements['stop_kind'] = 'motor controller'
            return True
        if last['ask'] + p.stop_step > p.stop_last:
            self.measurements['stop_kind'] = 'not reached'
            return True
        return False

    def _agree(self):
        """Left against right, and cornering against braking: a floor has one grip, so a big gap is a bad test."""
        left, right = self.measurements.get('circle_left'), self.measurements.get('circle_right')
        if left and right:
            a, b = left['limit'], right['limit']
            if abs(a - b) > 0.35 * max(a, b):
                self.why = f'left and right disagree too much to trust: {a:.1f} and {b:.1f} m/s^2'

    def report(self) -> dict:
        out = super().report()
        out.update(ok=self.ok, why=self.why, next='',
                   measurements={k: v for k, v in self.measurements.items() if k != 'steer_log'})
        return out
