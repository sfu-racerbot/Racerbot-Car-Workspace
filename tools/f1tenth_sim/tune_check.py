#!/usr/bin/env python3
"""How well does the venue tuner measure floors it has never seen? Random hidden floors and cars, one session each.

Every world is drawn from ranges at least as wide as the ones measured on the club's floors, and past them at both ends:
grip 0.25 to 0.70 with sliding or sharp tyres, left and right up to 12% different, wheels that can lock, steering and
braking delays, servo and speed-loop strength, sensor noise, gyro and wheel-speed errors and a late LiDAR time stamp.
The tuner gets none of it. Truth is the plant's own: tune_sim.true_limit for cornering, the smaller of the tyres' and the
motor controller's limit for stops, and chassis contact.

    python3 tools/f1tenth_sim/tune_check.py --car rb2 --worlds 24 --out .sim/venue/check_rb2.json
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tune_sim  # noqa: E402  (bootstraps the simulator)

import numpy as np  # noqa: E402

from car_explorer import venue_fit  # noqa: E402
from racerbot_car.layers import effective_config  # noqa: E402

G = 9.81
USUAL = (0.375, 0.60)       # the grips measured on club floors (racerbot_sim sim_fidelity PLAUSIBLE_FLOOR)


def draw(car_id, seed, weak_rear=False):
    """(World, what was drawn) for one seed."""
    rng = np.random.default_rng(7000 + seed)
    pick = lambda low, high: float(rng.uniform(low, high))  # noqa: E731
    grip, sliding = pick(0.25, 0.70), bool(rng.random() < 0.65)
    drawn = dict(
        grip=grip, sliding=sliding, left=pick(0.94, 1.06), right=pick(0.94, 1.06), wheel_grip=grip * pick(0.9, 1.15),
        gyro_scale=pick(0.98, 1.02), gyro_bias=pick(-0.01, 0.01), scan_delay=pick(0.0, 0.03),
        steering_delay_ticks=int(rng.integers(0, 5)), steering_servo_gain=pick(12.0, 32.0),
        steering_rate_max=pick(1.75, 3.2), speed_delay_ticks=int(rng.integers(1, 5)),
        speed_loop_brake_gain=pick(3.5, 10.0), speed_loop_brake_max=pick(2.5, 4.5),
        odom_speed_scale=pick(0.96, 1.06), speed_command_scale=pick(0.97, 1.05))
    if weak_rear:
        drawn['sliding'] = True
    calibration = tune_sim.floor(car_id, grip, drawn['sliding'])
    calibration = replace(calibration, **{k: v for k, v in drawn.items() if hasattr(calibration, k)})
    if weak_rear:
        tyres = calibration.tyre_model
        calibration = replace(calibration, tyre_model=replace(tyres, peak_rear=0.80 * tyres.peak_front, shape=1.5))
    world = tune_sim.World(calibration, drawn['left'], drawn['right'], drawn['wheel_grip'], drawn['gyro_scale'],
                           drawn['gyro_bias'], drawn['scan_delay'])
    return world, drawn


def one(job):
    car_id, seed, weak_rear, room = job
    world, drawn = draw(car_id, seed, weak_rear)
    tester, info = tune_sim.run(world, car_id, room, seed=seed)
    cal = world.calibration
    out = dict(seed=seed, weak_rear=weak_rear, drawn=drawn, ok=tester.ok, why=tester.why, contact=info['contact_ticks'],
               clearance=round(info['min_clearance'], 3), slip_deg=round(info['max_slip_deg'], 1), moves=info['moves'],
               minutes=round(info['sim_seconds'] / 60, 1))
    if tester.ok:
        assumed = effective_config('pure_pursuit.yaml', 'pure_pursuit_node', car_id)
        got = venue_fit.summarise(tester.measurements, servo_gain=float(assumed['delay_lqr.servo_gain']),
                                  servo_rate=float(assumed['delay_lqr.servo_rate']))
        out['got'] = {k: (v.value, v.low, v.high) for k, v in got.items() if isinstance(v, venue_fit.Reading)}
        out['by'] = got['braking_limited_by']
        out['true'] = dict(
            cornering_left=tune_sim.true_limit(cal, car_id, 1, grip=world.left_grip),
            cornering_right=tune_sim.true_limit(cal, car_id, -1, grip=world.right_grip),
            braking=min(world.wheel_grip * G, cal.speed_loop_brake_max),
            # The transport, the tick the command itself takes, the loop's lag, and the speed it lets the car keep.
            braking_delay=((cal.speed_delay_ticks + 1) * tune_sim.DT + 1.0 / cal.speed_loop_brake_gain
                           + cal.speed_loop_brake_deadband / got['braking'].value),
            wheel_over_ground=cal.odom_speed_scale)
    return out


def summary(rows) -> str:
    """The errors and what went wrong, in lines a person can read."""
    ran, lines = [r for r in rows if r['ok']], []
    lines.append(f'{len(ran)} of {len(rows)} sessions gave a result; wall contact in {sum(r["contact"] > 0 for r in rows)}, '
                 f'spin (over 25 degrees) in {sum(r["slip_deg"] > 25 for r in rows)}; closest to a wall '
                 f'{min(r["clearance"] for r in rows):.2f} m; most sideways {max(r["slip_deg"] for r in rows):.0f} degrees')
    if ran:
        lines.append(f'{np.mean([r["minutes"] for r in ran]):.1f} minutes and {np.mean([r["moves"] for r in ran]):.0f} '
                     'moves by the operator on average')
    for name in ran[0]['true'] if ran else ():
        got = np.array([r['got'][name] for r in ran])
        true = np.array([r['true'][name] for r in ran])
        error = (got[:, 0] - true) if 'delay' in name else 100 * (got[:, 0] / true - 1)
        unit = 's' if 'delay' in name else '%'
        covered = np.mean((got[:, 1] <= true) & (true <= got[:, 2]))
        high = np.mean(got[:, 1] > true)
        lines.append(f'{name}: average {error.mean():+.3g}{unit}, worst {error.min():+.3g} to {error.max():+.3g}{unit}; '
                     f'truth inside the range in {100 * covered:.0f}%, range wholly above it in {100 * high:.0f}%')
    for r in rows:
        if not r['ok'] or r['contact']:
            d = r['drawn']
            lines.append(f'  seed {r["seed"]} (grip {d["grip"]:.2f}, {"sliding" if d["sliding"] else "sharp"}'
                         f'{", weak rear" if r["weak_rear"] else ""}): {r["why"] or "ok"}; contact ticks {r["contact"]}, '
                         f'{r["slip_deg"]} degrees')
    return '\n'.join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    tune_sim.add_car_argument(parser)
    parser.add_argument('--worlds', type=int, default=24)
    parser.add_argument('--first', type=int, default=1, help='first seed')
    parser.add_argument('--weak-rear', action='store_true',
                        help='tyres whose rear lets go first: every session must end safely')
    parser.add_argument('--room', default='8x7.5')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    car_id = tune_sim.car_from_args(parser, args)
    room = tuple(float(v) for v in args.room.lower().split('x'))
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(one, [(car_id, s, args.weak_rear, room) for s in range(args.first, args.first + args.worlds)]))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rows, indent=1, default=float) + '\n')
    print(summary(rows))
    return 1 if any(r['contact'] for r in rows) else 0


if __name__ == '__main__':
    sys.exit(main())
