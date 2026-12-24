"""A car small enough to read, for the venue tuner's tests: no simulator, no ROS.

A bicycle whose cornering stops at a set limit and whose braking stops at another, in an empty rectangular room it sees
with a LiDAR. The limits are the test's own numbers, so they are the answer the tuner must find (TEST_QUALITY_STANDARDS
A1); the real check against sliding tyres is tools/f1tenth_sim/tests/test_tune_sim.py.
"""

from dataclasses import dataclass, field
import math

import numpy as np

from car_explorer.autotest import DONE, WAIT, Body, Limits, Scan
from car_explorer.limit_test import CIRCLE, LimitInputs, LimitPlan, LimitTester

TICK, ANGLE_MIN, INC, BEAMS = 0.025, -math.radians(135.0), math.radians(0.5), 541


@dataclass
class FakeCar:
    left: float = 4.0            # m/s^2, the most it corners
    right: float = 4.0
    brakes: float = 4.0          # m/s^2, the motor controller's hardest stop
    tyres: float = 9.0           # m/s^2, the tyres' hardest stop: past it the wheels slow by themselves
    rear_lets_go_at: float = 99.0        # m/s^2 of cornering at which it suddenly turns too much
    wheel_scale: float = 1.0
    gyro_scale: float = 1.0
    gyro_noise: float = 0.0
    room: tuple = (8.0, 8.0)
    post: tuple = ()             # (x, y, radius) of something round standing in the room
    steering_delay: int = 2      # ticks
    speed_gain: float = 6.0      # 1/s
    pose: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    v: float = 0.0
    wheel: float = 0.0
    steer: float = 0.0
    yaw_rate: float = 0.0
    queue: list = field(default_factory=list)
    spun: float = 0.0

    def step(self, steering, speed):
        self.queue.append(steering)
        target = self.queue.pop(0) if len(self.queue) > self.steering_delay else 0.0
        self.steer += min(max(15.0 * (target - self.steer), -2.5), 2.5) * TICK
        before = self.v
        pull = min(max(self.speed_gain * (speed - self.wheel), -self.brakes), 4.0)
        if pull < -self.tyres:                  # the wheels go on slowing, the car only as the tyres let it
            self.v += -self.tyres * TICK
            self.wheel = max(0.0, self.v * 0.7)
        else:
            self.v = self.wheel = self.v + pull * TICK
        self.v = max(0.0, self.v)
        k = math.tan(self.steer) / 0.36
        asked, most = self.v * self.v * abs(k), self.left if k > 0 else self.right
        self.yaw_rate = math.copysign(min(asked, most) / max(self.v, 0.1), k)
        if asked > self.rear_lets_go_at:
            self.spun += TICK
            self.yaw_rate *= 1.0 + 6.0 * self.spun
        x, y, yaw = self.pose
        yaw += self.yaw_rate * TICK
        middle = 0.5 * (before + self.v)
        self.pose = [x + middle * math.cos(yaw) * TICK, y + middle * math.sin(yaw) * TICK, yaw]

    def scan(self):
        x, y, yaw = self.pose
        a = ANGLE_MIN + np.arange(BEAMS) * INC
        lx, ly = x + 0.265 * math.cos(yaw), y + 0.265 * math.sin(yaw)
        dx, dy = np.cos(a + yaw), np.sin(a + yaw)
        with np.errstate(divide='ignore'):
            tx = np.where(dx > 0, (self.room[0] / 2 - lx) / dx, (-self.room[0] / 2 - lx) / dx)
            ty = np.where(dy > 0, (self.room[1] / 2 - ly) / dy, (-self.room[1] / 2 - ly) / dy)
        ranges = np.minimum(np.where(tx > 0, tx, np.inf), np.where(ty > 0, ty, np.inf))
        if self.post:
            px, py = self.post[0] - lx, self.post[1] - ly
            along, across = px * dx + py * dy, px * dy - py * dx
            hit = (np.abs(across) < self.post[2]) & (along > 0)
            depth = np.sqrt(np.maximum(self.post[2] ** 2 - across ** 2, 0.0))
            ranges = np.where(hit, np.minimum(ranges, along - depth), ranges)
        return Scan.of(ranges, ANGLE_MIN, INC)

    def corner_gap(self):
        """Metres from the nearest body corner to a wall or to the post."""
        x, y, yaw = self.pose
        gaps = []
        for along, across in ((0.445, 0.135), (0.445, -0.135), (-0.12, 0.135), (-0.12, -0.135)):
            cx = x + along * math.cos(yaw) - across * math.sin(yaw)
            cy = y + along * math.sin(yaw) + across * math.cos(yaw)
            gaps += [self.room[0] / 2 - abs(cx), self.room[1] / 2 - abs(cy)]
            if self.post:
                gaps.append(math.dist((cx, cy), self.post[:2]) - self.post[2])
        return min(gaps)


def drive(car, *, plan=None, limits=None, seconds=400.0, spoil=None, operator=True):
    """One session. ``spoil(t, inputs, tester)`` may return changed inputs. Returns (tester, log): log has one row per
    tick (time, commanded speed, true speed, LB, state, metres to a wall)."""
    tester = LimitTester(limits or Limits(steer_left=0.43, steer_right=-0.43), Body(), tests=plan or LimitPlan())
    rng, log, lb_back, now = np.random.default_rng(3), [], 0.0, 0.0
    car.pose = [-car.room[0] / 2 + 0.3, 0.0, 0.0]
    for tick in range(int(seconds / TICK)):
        now = 100.0 + tick * TICK
        gyro = car.yaw_rate * car.gyro_scale + rng.normal(0.0, car.gyro_noise)
        x = LimitInputs(now=now, lb_held=now >= lb_back, scan=car.scan(), scan_age=0.0, scan_stamp=now,
                        speed=car.wheel * car.wheel_scale, speed_age=0.0, yaw_rate=gyro, voltage=11.5,
                        lateral_accel=car.v * car.yaw_rate)
        if spoil is not None:
            x = spoil(now - 100.0, x, tester) or x
        out = tester.update(x)
        log.append((now - 100.0, out.speed, car.v, x.lb_held, tester.state, car.corner_gap()))
        if tester.state == DONE:
            break
        if tester.state == WAIT and x.lb_held and operator:
            lb_back = now + 0.5
            job = tester._queue[0]
            car.v = car.wheel = car.steer = car.yaw_rate = 0.0
            car.queue.clear()
            if job.stage == CIRCLE:
                car.pose = [0.0, -job.side * tester.tests.circle_radius, 0.0]
            else:
                right_end = car.pose[0] > 0
                car.pose = [car.room[0] / 2 - 0.3, 0.0, math.pi] if right_end else [-car.room[0] / 2 + 0.3, 0.0, 0.0]
            continue
        car.step(out.steering, out.speed)
    return tester, np.array([(a, b, c, d, f) for a, b, c, d, _, f in log], float)
