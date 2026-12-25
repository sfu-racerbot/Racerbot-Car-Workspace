"""The car's tilt from the IMU and the wheels: nose up, left side up, and gravity's share of the accelerometer. No ROS.

An accelerometer alone cannot tell a slope from speeding up, and in a corner it reads several m/s^2 sideways. So:

1. The gyro turns the last known "up" with the car, sample by sample.
2. The accelerometer, less what the wheels and the yaw rate say the car itself is doing, pulls it back slowly
   (``correction_s``), so noise and drift stay bounded.
3. Driving on a level floor the result still sits a few degrees off (measured on five runs of 2026-11-11: up to 3.3 deg on
   car 2, 1 deg on car 1, steady through a run). ``level`` learns that offset slowly and a slope only counts as what is
   above it. A ramp lasts a second or two; the offset is learned over ``level_s``, and not while standing on a slope.

The first sample is taken as level ground: start it with the car on the flat.

Everything is in the car's axes: x forward, y left, z up (imu_bridge's /imu/data).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

G = 9.80665


@dataclass(frozen=True)
class TiltConfig:
    imu_x: float = 0.32               # m, IMU ahead of the rear axle
    correction_s: float = 8.0         # how slowly the accelerometer corrects the gyro
    level_s: float = 8.0              # how slowly the level offset follows
    level_step: float = math.radians(2.5)   # a tilt beyond this moves the offset no faster than this does
    level_hold: float = math.radians(4.0)   # standing still with more tilt than this is standing on a slope: nothing is learned
    still: float = 0.05               # m/s
    speed_filter_s: float = 0.08      # low-pass on the wheel speed before it is differentiated
    max_gap_s: float = 0.05           # a longer gap between samples restarts from the accelerometer
    accel_band: tuple = (0.6, 1.4)    # x g: a bump or a landing outside this is not used as "up"


class TiltEstimator:
    def __init__(self, config: TiltConfig = TiltConfig()):
        self.cfg = config
        self.reset()

    def reset(self):
        self.up = None                # the vertical in the car's axes
        self.level = np.zeros(2)      # learned (nose_up, left_up) offset on level ground
        self.t = None
        self.rates = np.zeros(2)
        self._speed = None
        self._accel = 0.0
        self._yaw_rate = 0.0

    @property
    def ready(self) -> bool:
        return self.up is not None

    @property
    def raw(self):
        """(nose_up, left_up) as integrated, level offset included."""
        x, y, z = self.up
        return math.atan2(x, math.hypot(y, z)), math.atan2(y, z)

    @property
    def nose_up(self) -> float:
        return self.raw[0] - self.level[0]

    @property
    def left_up(self) -> float:
        return self.raw[1] - self.level[1]

    def update(self, t: float, acc, gyro, wheel_speed: float) -> bool:
        """One IMU sample. Returns whether the tilt is usable. Non-finite input is skipped, not used."""
        ax, ay, az = (float(v) for v in acc)
        gx, gy, gz = (float(v) for v in gyro)
        v = float(wheel_speed)
        if not all(map(math.isfinite, (t, ax, ay, az, gx, gy, gz, v))):
            return self.ready
        dt = None if self.t is None else t - self.t
        if dt is not None and dt <= 0.0:
            return self.ready
        if dt is None or dt > self.cfg.max_gap_s:
            return self._start(t, (ax, ay, az), v, gz)
        self.t = t
        k = dt / (self.cfg.speed_filter_s + dt)
        step = k * (v - self._speed)
        self._speed += step
        self._accel += k * (step / dt - self._accel)
        self._yaw_rate += k * (gz - self._yaw_rate)
        # 1. gyro: du/dt = u x w
        ux, uy, uz = self.up
        ux, uy, uz = (ux + (uy * gz - uz * gy) * dt, uy + (uz * gx - ux * gz) * dt, uz + (ux * gy - uy * gx) * dt)
        # 2. what is left of the accelerometer once the car's own motion is out
        w = self._yaw_rate
        mx = ax - self._accel + w * w * self.cfg.imu_x
        my = ay - self._speed * w
        size = math.sqrt(mx * mx + my * my + az * az)
        lo, hi = self.cfg.accel_band
        if lo * G < size < hi * G:
            pull = dt / self.cfg.correction_s
            ux, uy, uz = ux + pull * (mx / size - ux), uy + pull * (my / size - uy), uz + pull * (az / size - uz)
        size = math.sqrt(ux * ux + uy * uy + uz * uz)
        self.up = (ux / size, uy / size, uz / size)
        # 3. the level offset
        rate = dt / self.cfg.level_s
        for i, value in enumerate(self.raw):
            off = value - self.level[i]
            if abs(v) < self.cfg.still and abs(off) > self.cfg.level_hold:
                continue
            self.level[i] += rate * min(max(off, -self.cfg.level_step), self.cfg.level_step)
        self.rates = np.array([-gy, gx])
        return True

    def _start(self, t, acc, v, gz) -> bool:
        size = math.sqrt(sum(a * a for a in acc))
        if not 0.8 * G < size < 1.2 * G:
            return self.ready
        fresh = self.up is None
        self.up = tuple(a / size for a in acc)
        if fresh:
            self.level = np.array(self.raw)      # it starts standing on level ground, as the start-up check asks
        self.t, self._speed, self._accel, self._yaw_rate = t, v, 0.0, gz
        return True


SLOPE = math.radians(4.0)             # less than this is not a slope: on real flat drives the tilt is off by up to 3.5 deg


class GravityOut:
    """The accelerometer's forward reading without a slope's share: on a climb it reads +g sin(nose_up), 1.5 m/s^2 on the 15 %
    test ramp. On the flat nothing is taken out, so nothing changes there."""

    def __init__(self, config: TiltConfig = TiltConfig()):
        self.tilt = TiltEstimator(config)

    def __call__(self, t: float, acc, gyro, wheel_speed: float) -> float:
        nose = self.tilt.nose_up if self.tilt.update(t, acc, gyro, wheel_speed) else 0.0
        return float(acc[0]) - (G * math.sin(nose) if abs(nose) >= SLOPE else 0.0)
