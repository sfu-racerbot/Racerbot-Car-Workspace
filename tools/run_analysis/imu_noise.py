#!/usr/bin/env python3
"""How noisy a car's primary IMU (/imu/data) is, parked and driving, and how hard it is ever shaken.

Noise is what one control tick sees: the newest sample every 25 ms, as neural_racer_node uses it, minus its own
0.2 s quadratic trend, so real turns and braking do not count. Read-only; needs no ROS.

    python3 tools/run_analysis/imu_noise.py data/rb2/racerbot_runs/20261111-*
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from run_analysis import bagread  # noqa: E402

TICK = 0.025          # s, the 40 Hz control tick
TREND_TICKS = 9       # 0.2 s
DRIVING = 1.5         # m/s
PARKED = 0.05         # m/s
STALE = 0.03          # s; a tick with no fresher sample is dropped
EVENT_GAP = 0.5       # s between two separate knocks


def detrend(values: np.ndarray) -> np.ndarray:
    """Residual about a centred 0.2 s quadratic, scaled so white noise keeps its own spread."""
    from scipy.signal import savgol_coeffs, savgol_filter
    own_share = savgol_coeffs(TREND_TICKS, 2)[TREND_TICKS // 2]
    return (values - savgol_filter(values, TREND_TICKS, 2, axis=0)) / np.sqrt(1.0 - own_share)


def noise(imu: np.ndarray, odom: np.ndarray) -> dict:
    """imu: (t, gyro z, accel x, accel y) rows; odom: (t, speed) rows. Per state: ticks, gyro and per-axis accel std."""
    ticks = np.arange(imu[0, 0], imu[-1, 0], TICK)
    newest = np.searchsorted(imu[:, 0], ticks, side='right') - 1
    fresh = ticks - imu[newest, 0] < STALE
    speed = np.abs(np.interp(ticks, odom[:, 0], odom[:, 1]))
    residual = detrend(imu[newest, 1:4])
    out = {}
    for state, mask in (('parked', speed < PARKED), ('driving', speed >= DRIVING)):
        r = residual[mask & fresh]
        out[state] = dict(ticks=len(r), gyro=float(np.sqrt(np.mean(r[:, 0] ** 2))) if len(r) else None,
                          accel=float(np.sqrt(np.mean(r[:, 1:] ** 2))) if len(r) else None)
    return out


def knocks(imu: np.ndarray, count: int = 8) -> list:
    """The ``count`` largest horizontal accelerations at least EVENT_GAP apart: (seconds from start, m/s^2)."""
    size = np.hypot(imu[:, 2], imu[:, 3])
    found = []
    for _ in range(count):
        i = int(np.argmax(size))
        if size[i] <= 0.0:
            break
        found.append((float(imu[i, 0] - imu[0, 0]), float(size[i])))
        size[np.abs(imu[:, 0] - imu[i, 0]) < EVENT_GAP] = 0.0
    return found


def read(run) -> tuple:
    imu, odom = [], []
    for topic, stamp, msg in bagread.messages(run, ['/imu/data', '/odom']):
        if topic == '/odom':
            odom.append((stamp, msg.twist.twist.linear.x))
        else:
            imu.append((stamp, msg.angular_velocity.z, msg.linear_acceleration.x, msg.linear_acceleration.y))
    # A bench bag has no /odom: the car stood still.
    return np.array(imu), np.array(odom or [(0.0, 0.0)])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('runs', nargs='+', type=Path)
    parser.add_argument('--json', type=Path)
    args = parser.parse_args(argv)
    report, pooled = {}, {}
    for run in args.runs:
        imu, odom = read(run)
        if len(imu) < TREND_TICKS:
            print(f'{run.name}: no /imu/data')
            continue
        row = noise(imu, odom)
        report[run.name] = dict(row, knocks=knocks(imu))
        for state, r in row.items():
            if r['ticks']:
                print(f"{run.name} {state:7} {r['ticks']:6} ticks  gyro {r['gyro']:.4f} rad/s  accel {r['accel']:.3f} m/s^2 per axis")
                pooled.setdefault(state, []).append((r['ticks'], r['gyro'] ** 2, r['accel'] ** 2))
        print(f'{run.name} largest: ' + ', '.join(f'{size:.1f} at {t:.1f} s' for t, size in report[run.name]['knocks']))
    for state, rows in pooled.items():
        n, gyro, accel = np.array(rows).T
        report[f'pooled {state}'] = dict(ticks=int(n.sum()), gyro=float(np.sqrt(np.average(gyro, weights=n))),
                                         accel=float(np.sqrt(np.average(accel, weights=n))))
        print(f"pooled {state}: gyro {report[f'pooled {state}']['gyro']:.4f} rad/s, accel {report[f'pooled {state}']['accel']:.3f} m/s^2")
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
