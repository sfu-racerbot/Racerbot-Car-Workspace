#!/usr/bin/env python3
"""Run the staged autotester in the simulator, closed loop, no ROS.

The autotester (src/car_explorer/car_explorer/autotest.py) is called exactly
as autotest_node calls it, at 40 Hz: the simulated scan and wheel speed in,
steering and speed out, LB held. The plant (FidelityPlant) is the car. Wall
contact is judged by the plant's own chassis check, never by the autotester
(TEST_QUALITY_STANDARDS A7).

When the autotester asks for room ("release LB, move the car to open floor,
hold LB again"), this harness plays the operator: it releases LB for a
second and puts the car back at the start of the room.

It answers three questions before any floor time (docs/autotester.md):

1. Does every stage stop itself when the room is too small, without touching
   anything? (``--track`` with a small room, or a club course.)
2. Does it drive what it planned when there is room?
3. Is what it drove enough to fit the car? ``--fit`` plants numbers in the
   simulated car that the fit never sees, fits the recording with
   sim_fidelity.explorer_fit, and prints how close each lands.

    python3 tools/f1tenth_sim/autotest_sim.py --car rb2 --room 16x12 --fit
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parents[1]))
from sim_fidelity.bootstrap import bootstrap  # noqa: E402

ROOT = bootstrap()
sys.path.insert(0, str(ROOT / 'src' / 'car_explorer'))

import numpy as np  # noqa: E402

import eval_gap  # noqa: E402
from sim_fidelity.calibration import add_car_argument, calibration_for_car, car_from_args  # noqa: E402
from car_explorer.autotest import (Autotester, Body, Inputs, Limits, Scan, StagePlan,  # noqa: E402
                                   DONE, WAIT)

CONTROL_DT = eval_gap.CONTROL_DT
RESOLUTION = 0.05


def room_map(directory, width, height, pillars=()):
    """A rectangular room ``width`` x ``height`` m with 0.2 m walls, and
    square pillars ((x, y, side), ...) in metres from the room's centre.
    Returns the track path for make_plant; the room's centre is (0, 0)."""
    from PIL import Image
    directory = Path(directory)
    margin = 1.0
    nx, ny = int(round((width + 2 * margin) / RESOLUTION)), int(round((height + 2 * margin) / RESOLUTION))
    image = np.full((ny, nx), 255, dtype=np.uint8)
    wall = int(round(0.2 / RESOLUTION))
    x0, y0 = int(round(margin / RESOLUTION)), int(round(margin / RESOLUTION))
    x1, y1 = nx - x0, ny - y0
    image[:, :] = 0
    image[y0 + wall:y1 - wall, x0 + wall:x1 - wall] = 255
    for px, py, side in pillars:
        cx = int(round((px + width / 2 + margin) / RESOLUTION))
        cy = ny - int(round((py + height / 2 + margin) / RESOLUTION))
        h = int(round(side / 2 / RESOLUTION))
        image[cy - h:cy + h, cx - h:cx + h] = 0
    Image.fromarray(image).save(directory / 'room.png')
    ox, oy = -(width / 2 + margin), -(height / 2 + margin)
    (directory / 'room_map.yaml').write_text(
        f'image: room.png\nresolution: {RESOLUTION}\norigin: [{ox}, {oy}, 0.0]\n'
        'negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n')
    angles = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    r = 0.3 * min(width, height)
    np.savetxt(directory / 'room_centerline.csv', np.c_[r * np.cos(angles), r * np.sin(angles)],
               delimiter=',', header='x_m,y_m', comments='')
    return str(directory.resolve() / 'room')


def run(track, calibration, car_id, *, start, limits=None, plan=None, seed=1, max_minutes=20.0,
        wait_for_room=True, operator_moves=50, wheels_off=False):
    """Drive the autotester until its plan is done. ``start`` is the pose the
    operator puts the car at (x, y, yaw). Returns (report, recording)."""
    plant = eval_gap.make_plant(track, seed, calibration=calibration, car_id=car_id, max_laps=1000)
    start = np.array([start], dtype=float)
    obs, _ = plant.reset(start)
    body = Body(lidar_x=calibration.lidar_offset_x, wheelbase=calibration.wheelbase)
    tester = Autotester(limits or Limits(), body, plan or StagePlan(), wait_for_room=wait_for_room,
                        wheels_off=wheels_off)
    angle_min = -float(eval_gap.components_half_fov(car_id))
    increment = float(eval_gap.components_increment(car_id))
    rec = {k: [] for k in ('t', 'steer', 'speed_cmd', 'speed', 'yaw_rate', 'good')}
    contact_steps, min_clear, moves, lb_off_until, segment_start = 0, math.inf, 0, -1.0, True
    steps = int(round(max_minutes * 60.0 / CONTROL_DT))
    now, settle = 0.0, 3
    for step in range(steps):
        now = step * CONTROL_DT
        ego = obs['agent_0']
        state = np.asarray(ego['std_state'], dtype=float)
        lb = now >= lb_off_until
        out = tester.update(Inputs(now=now, lb_held=lb,
                                   scan=Scan.of(ego['scan'], angle_min, increment),
                                   # Just after a (re)placement the plant's delayed scan is still empty.
                                   scan_age=0.0 if settle <= 0 else 1.0,
                                   speed=float(state[3]), speed_age=0.0, yaw_rate=float(state[5])))
        if tester.state == WAIT and lb:
            if moves >= operator_moves:
                lb_off_until = math.inf if not wait_for_room else now + 1.0
            else:
                # The operator: let go of LB, carry the car back to the start, hold LB again.
                moves += 1
                lb_off_until = now + 1.0
                obs, _ = plant.reset(start)
                segment_start, settle = True, 3
                continue
        obs, _r, _done, _t, _info = plant.step([(out.steering, out.speed)])
        after = plant.truth(0)
        for key, value in (('t', now), ('steer', out.steering), ('speed_cmd', out.speed),
                           ('speed', float(after[3])), ('yaw_rate', float(after[5])),
                           ('good', not segment_start)):
            rec[key].append(value)
        segment_start = False
        settle -= 1
        clear = plant.chassis_map_clearance(0)
        if math.isfinite(clear):
            min_clear = min(min_clear, clear)
        if plant.wall_contacts():
            contact_steps += 1
        if tester.state == DONE:
            break
    plant.close()
    report = tester.report()
    report.update({'track': track, 'seed': seed, 'sim_seconds': round(now, 1), 'operator_moves': moves,
                   'contact_steps': contact_steps,
                   'min_chassis_clearance_m': round(min_clear, 3) if math.isfinite(min_clear) else None})
    return report, {k: np.asarray(v, float) for k, v in rec.items()}


FIT_NAMES = ('surface_friction', 'cornering_stiffness_front', 'cornering_stiffness_rear',
             'steering_delay_ticks', 'speed_loop_brake_max')
# Numbers planted in the simulated car for --fit: none is the calibration's own.
PLANTED = dict(surface_friction=0.48, cornering_stiffness_front=6.0, cornering_stiffness_rear=7.0,
               steering_delay_ticks=4, speed_loop_brake_max=3.3)


def fit_recording(rec, start_calibration, names=FIT_NAMES, workers=4, maxiter=12):
    from sim_fidelity import explorer_fit as ef
    windows = ef.windows_from_series(rec['t'], rec['steer'], rec['speed_cmd'], rec['speed'],
                                     rec['yaw_rate'], rec['good'].astype(bool),
                                     horizon=2.0, spacing=1.0, min_speed=0.8)
    result = ef.fit(start_calibration, windows, list(names), maxiter=maxiter, popsize=6,
                    workers=workers, holdout_every=5, with_intervals=True)
    return result, len(windows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_car_argument(parser)
    parser.add_argument('--room', default='18x14', help='open room W x H in metres (default %(default)s)')
    parser.add_argument('--pillar', action='append', default=[], help='x,y,side in metres from the centre')
    parser.add_argument('--track', help='a club map instead of a room (eval_gap track name)')
    parser.add_argument('--start', help='x,y,yaw start pose (default: the room centre facing +x, '
                                        'or the track line start)')
    parser.add_argument('--speed-cap', type=float, default=Limits().speed_cap)
    parser.add_argument('--stages', default='1,2,3,4')
    parser.add_argument('--no-wait', action='store_true', help='skip at once on a no-go (no operator)')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--fit', action='store_true', help='plant numbers, then fit the recording')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output')
    args = parser.parse_args(argv)
    car_id = car_from_args(parser, args)
    base = calibration_for_car(car_id)
    truth = replace(base, **PLANTED) if args.fit else base
    limits = Limits(speed_cap=args.speed_cap)
    plan = StagePlan(stages=tuple(int(s) for s in args.stages.split(',')))
    with tempfile.TemporaryDirectory() as tmp:
        if args.track:
            track = eval_gap.track_path(args.track)
            line = None
        else:
            w, h = (float(v) for v in args.room.lower().split('x'))
            pillars = [tuple(float(v) for v in p.split(',')) for p in args.pillar]
            track = room_map(tmp, w, h, pillars)
        if args.start:
            start = tuple(float(v) for v in args.start.split(','))
        elif args.track:
            probe = eval_gap.make_plant(track, 1, calibration=base, car_id=car_id)
            line = probe.env.unwrapped.track.raceline
            start = (line.xs[0], line.ys[0], line.yaws[0])
            probe.close()
        else:
            start = (-w / 2 + 3.0, 0.0, 0.0)
        report, rec = run(track, truth, car_id, start=start, limits=limits, plan=plan, seed=args.seed,
                          wait_for_room=not args.no_wait)
    report.pop('events')
    if args.fit:
        result, n = fit_recording(rec, base, workers=args.workers)
        report['fit'] = {'windows': n, 'values': result.values, 'truth': {k: PLANTED[k] for k in result.values},
                         'start': {k: getattr(base, k) for k in result.values},
                         'range_90': result.intervals, 'not_learned': result.unpinned,
                         'held_back_before': round(result.holdout_before, 4),
                         'held_back_after': round(result.holdout_after, 4)}
    text = json.dumps(report, indent=1, default=float)
    if args.output:
        Path(args.output).write_text(text + '\n')
    print(text)
    return 0 if report['contact_steps'] == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
