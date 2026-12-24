"""imu_noise: the per-tick IMU noise and the knock finder, on signals with known noise.

Runner: python3 -m pytest tools/run_analysis/tests/test_imu_noise.py -q
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from run_analysis import imu_noise  # noqa: E402


def _signal(gyro_std, accel_std, seconds=60.0, rate=200.0):
    rng = np.random.default_rng(3)
    t = np.arange(0.0, seconds, 1.0 / rate)
    # A weave at 0.5 Hz: real motion, two orders of magnitude above the parked noise.
    turn = np.sin(2 * np.pi * 0.5 * t)
    return np.column_stack([t, 2.0 * turn + rng.normal(0, gyro_std, len(t)),
                            1.0 * turn + rng.normal(0, accel_std, len(t)),
                            4.0 * turn + rng.normal(0, accel_std, len(t))])


def test_recovers_the_injected_noise_under_real_turning():
    # Oracle: the injected standard deviations. 2400 ticks give about 1.5% sampling error; the
    # weave leaves under 0.02 of its amplitude after a 0.2 s quadratic trend.
    imu = _signal(gyro_std=0.05, accel_std=1.2)
    odom = np.array([[0.0, 2.0], [60.0, 2.0]])
    out = imu_noise.noise(imu, odom)
    assert out['driving']['gyro'] == pytest.approx(0.05, rel=0.08)   # rad/s
    assert out['driving']['accel'] == pytest.approx(1.2, rel=0.05)   # m/s^2
    assert out['parked']['ticks'] == 0


def test_parked_and_driving_ticks_are_kept_apart():
    # Oracle: construction. Noise 0.01 for the first 30 s at rest, 1.0 for the next 30 s at 3 m/s.
    quiet, loud = _signal(0.001, 0.01, 30.0), _signal(0.05, 1.0, 30.0)
    quiet[:, 1:] -= _signal(0.0, 0.0, 30.0)[:, 1:]      # parked: no weave
    loud[:, 0] += 30.0
    odom = np.array([[0.0, 0.0], [29.9, 0.0], [30.1, 3.0], [60.0, 3.0]])
    out = imu_noise.noise(np.vstack([quiet, loud]), odom)
    assert out['parked']['accel'] == pytest.approx(0.01, rel=0.2)    # m/s^2, plus the few ticks at the step
    assert out['driving']['accel'] == pytest.approx(1.0, rel=0.06)   # m/s^2


def test_knocks_are_separate_events_in_order_of_size():
    # Oracle: construction. Two samples of one knock 50 ms apart count once.
    t = np.arange(0.0, 10.0, 0.005)
    imu = np.column_stack([t, np.zeros((len(t), 3))])
    for at, x, y in ((2.0, 3.0, 4.0), (2.05, 0.0, 4.5), (7.0, -12.0, 5.0)):
        imu[int(round(at / 0.005)), 2:] = x, y
    found = imu_noise.knocks(imu)
    assert [round(size, 6) for _, size in found] == [13.0, 5.0]      # m/s^2, 5-12-13 and 3-4-5
    assert [round(at, 3) for at, _ in found] == [7.0, 2.0]           # s
