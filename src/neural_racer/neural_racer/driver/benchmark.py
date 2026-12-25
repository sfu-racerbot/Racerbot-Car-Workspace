"""How long Neural Racer takes on this car's Jetson, and how much memory, with everything else running.

    ros2 run neural_racer driver_benchmark                      # the final size, untrained weights: before any training
    ros2 run neural_racer driver_benchmark --model FOLDER       # a real model; writes FOLDER/jetson_<car>.json

It never publishes and never opens a ROS topic, so nothing can move. Run it with the wheels off the ground anyway, because
the honest number is with the whole race stack up: bringup, localization, the IMU stack, the camera if it will race, and
a recording. It runs the driver's own tick at 40 Hz for a minute, late ticks and all.
"""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(_name, '1')           # one core, as the node runs

import numpy as np  # noqa: E402
from ramp_support.depth_check import DepthPicture  # noqa: E402

from neural_racer.driver import camera, core, guard, inputs, store  # noqa: E402
from neural_racer.driver.map_view import Line, MapView  # noqa: E402
from neural_racer.driver.network import Network  # noqa: E402
from neural_racer.driver.practice import Table  # noqa: E402

# The gates, set before any full training. A tick is 25 ms and other nodes need the same cores.
P99_MS, WORST_MS, MEMORY_MB, LATE_SHARE = 15.0, 20.0, 300.0, 0.001
FREE_MB = 1000.0                                # memory the car must still have while everything runs
BEAMS = 1081


def untrained(seed: int = 0) -> dict:
    """Random weights of the final size."""
    rng = np.random.default_rng(seed)
    n, h, line = inputs.N_NOW, len(inputs.HISTORY), len(inputs.LINE) * inputs.LINE_POINTS
    shapes = {'scan.c0': (24, len(inputs.SCAN), 7), 'scan.c1': (32, 24, 5), 'scan.c2': (48, 32, 5), 'scan.c3': (48, 48, 3),
              'scan.fc': (128, 576), 'history.c0': (24, h, 5), 'history.c1': (32, 24, 5), 'history.fc': (64, 480),
              'line.fc0': (128, line), 'line.fc1': (64, 128), 'now.fc0': (96, n), 'now.fc1': (64, 96),
              'cars.fc0': (32, len(inputs.CARS)), 'cars.fc1': (32, 32), 'depth.fc': (48, inputs.DEPTH_DIM),
              'colour.fc': (32, inputs.COLOUR_DIM), 'fuse.fc0': (256, 432), 'fuse.fc1': (128, 256), 'head.act': (2, 128),
              'head.cars': (3 * inputs.CAR_SLOTS, 128)}
    w = {}
    for name, s in shapes.items():
        w[f'{name}.weight'] = rng.normal(0, 1 / math.sqrt(np.prod(s[1:])), s).astype(np.float32)
        w[f'{name}.bias'] = np.zeros(s[0], dtype=np.float32)
    w['fuse.ln.weight'], w['fuse.ln.bias'] = np.ones(352, dtype=np.float32), np.zeros(352, dtype=np.float32)
    return w


def course():
    """A 20 x 20 m map at 5 cm with a ring to drive round: about the size of a race-day map."""
    n, res = 400, 0.05
    yy, xx = np.mgrid[0:n, 0:n] * res - n * res / 2
    r = np.hypot(xx, yy)
    view = MapView((r > 5.0) | (r < 3.0), res, -n * res / 2, -n * res / 2)
    a = np.linspace(0, 2 * math.pi, 170, endpoint=False)
    xy = 4.0 * np.column_stack([np.cos(a), np.sin(a)])
    ones = np.ones(len(a))
    return view, Line(xy, 3.0 * ones, ones, ones)


def memory_mb(field: str = 'VmRSS') -> float:
    for row in Path('/proc/self/status').read_text().splitlines():
        if row.startswith(field + ':'):
            return int(row.split()[1]) / 1024
    return math.nan


def free_mb() -> float:
    for row in Path('/proc/meminfo').read_text().splitlines():
        if row.startswith('MemAvailable:'):
            return int(row.split()[1]) / 1024
    return math.nan


def run(weights: dict, seconds: float, rate: float = 40.0, everything: bool = True) -> dict:
    view, line = course()
    cfg = core.DriverConfig(guard.GuardConfig(max_speed=5.0))
    table = Table.from_line(line, 0.3, 0.08, 3.0)
    d = core.Driver(Network(weights), cfg, view, line, table)
    angles = np.linspace(-inputs.FOV / 2, inputs.FOV / 2, BEAMS)
    rng = np.random.default_rng(1)
    names = [n for n, (g, _, _) in inputs.NOW.items() if g not in (None, 'colour')]
    eye, z = camera.Camera(0.26), np.fromfunction(lambda r, c: np.minimum(0.15 * 109 / np.maximum(r - 59.5, 0.5), 4.0), (120, 106))
    ticks, waits, seen = [], [], None
    before = free_mb()
    start = time.perf_counter()
    for k in range(int(seconds * rate)):
        a = 0.01 * k
        pose = (4.0 * math.cos(a), 4.0 * math.sin(a), a + math.pi / 2)
        near = np.interp(angles, np.linspace(-inputs.FOV / 2, inputs.FOV / 2, inputs.N_BINS), view.expected_scan(*pose, 0.26))
        ranges = near + rng.normal(0, 0.01, BEAMS)
        scalars = {n: 0.1 for n in names}
        scalars['speed'] = 3.0
        cars = [{'present': 1.0, 'x': 3.0, 'y': 0.2, 'vx': 1.0, 'vy': 0.0, 'heading_sin': 0.0, 'heading_cos': 1.0,
                 'confidence': 0.9, 'age': 0.03}] * 3
        due = start + k / rate
        while (left := due - time.perf_counter()) > 0:
            time.sleep(min(left, 0.002))
        waits.append(time.perf_counter() - due)
        t = time.perf_counter()
        if everything:                                                   # 15 depth pictures a second, in the same thread
            if k % 3 == 0:
                eye.put(DepthPicture(k / rate, z, math.radians(87), math.radians(58)))
            eye.drove(k / rate, 3.0, 0.75, 1 / rate)
            seen = eye.look(k / rate)
        out = d.tick(ranges, angles, scalars, pose, cars if everything else None, camera=seen)
        ticks.append(1e3 * (time.perf_counter() - t))
        if not (math.isfinite(out.steering) and math.isfinite(out.speed)):
            raise RuntimeError('the driver gave a broken command')
    ticks = np.array(ticks[int(rate):] or ticks)                         # the first second warms the caches
    late = float((np.array(waits) > 0.005).mean())
    return {'ticks': len(ticks), 'median_ms': float(np.median(ticks)), 'p99_ms': float(np.percentile(ticks, 99)),
            'worst_ms': float(ticks.max()), 'late_starts': late, 'over_25ms': float((ticks > 25.0).mean()),
            'memory_mb': memory_mb(), 'peak_memory_mb': memory_mb('VmHWM'), 'free_mb': min(before, free_mb()),
            'load': os.getloadavg()[0], 'cores': os.cpu_count()}


def verdict(r: dict) -> list[str]:
    """What fails the gates, in words. Empty is a pass."""
    out = []
    for name, most, what in (('p99_ms', P99_MS, '99% of ticks take'), ('worst_ms', WORST_MS, 'the slowest tick took'),
                             ('peak_memory_mb', MEMORY_MB, 'it uses')):
        unit = 'MB' if name.endswith('mb') else 'ms'
        if not r[name] <= most:
            out.append(f'{what} {r[name]:.1f} {unit}, over the {most:.0f} {unit} limit')
    if not r['over_25ms'] <= LATE_SHARE:
        out.append(f"{100 * r['over_25ms']:.2f}% of ticks missed the next scan")
    if not r['free_mb'] >= FREE_MB:
        out.append(f"the car has only {r['free_mb']:.0f} MB of memory left, under {FREE_MB:.0f} MB")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog='driver_benchmark', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', type=Path, help='a model folder; default: untrained weights of the final size')
    ap.add_argument('--seconds', type=float, default=60.0)
    ap.add_argument('--out', type=Path, help='where to write the report without --model')
    a = ap.parse_args(argv)
    from racerbot_car import paths
    try:
        car = paths.current_car_id()
        weights, model = (untrained(), 'untrained') if a.model is None else (lambda w, c: (w, c['id']))(*store.read(a.model))
    except (store.StoreError, RuntimeError) as exc:
        print(f'driver_benchmark: {exc}', file=sys.stderr)
        return 2
    r = run(weights, a.seconds)
    problems = verdict(r)
    jetson = Path('/etc/nv_tegra_release').exists()
    if not jetson:
        problems.append('this is not a Jetson')
    report = {'model': model, 'car': car, 'at': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'machine': platform.machine(),
              'pass': not problems, 'problems': problems, **{k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}}
    print(f"One tick: median {r['median_ms']:.1f} ms, 99% under {r['p99_ms']:.1f} ms, worst {r['worst_ms']:.1f} ms of the 25 ms it has.")
    print(f"Memory: {r['peak_memory_mb']:.0f} MB, no GPU. The car has {r['free_mb']:.0f} MB left. Load {r['load']:.1f} on {r['cores']} cores.")
    print('PASS' if not problems else 'FAIL: ' + '; '.join(problems))
    target = a.out or (None if a.model is None else a.model / f'jetson_{car}.json')
    if target is not None:
        target.write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
        print(f'Written to {target}')
    return 0 if not problems else 1


if __name__ == '__main__':
    sys.exit(main())
