#!/usr/bin/env python3
"""Run the explorer against gap_follow in the simulator, closed loop, no ROS.

The car_explorer conductor (src/car_explorer/car_explorer/explorer.py) is
called exactly as explorer_node calls it, at 20 Hz, and every setting it
returns is written into the gap_follow mirror's parameters, as the node's
set_parameters call does on the car. gap_follow (gap_mirror.GapController)
drives; the plant (FidelityPlant) is the car.

It answers two questions before any floor time (docs/explorer.md):

1. Does the explorer find the limit and back off, without the car touching a
   wall? Contact is judged by the plant's own chassis-against-map check, never
   by the explorer or gap_follow (TEST_QUALITY_STANDARDS A7).
2. Is what it drives enough to fit the car? ``--record`` saves the commands
   and true motion; ``--fit`` hands them to sim_fidelity.explorer_fit and
   prints how close the fit lands to the numbers the simulated car really has.

    python3 tools/f1tenth_sim/explore_sim.py --car rb2 --track car2_course_2026_11_11 \
        --floor sfu_course_2026_11_11_rb2 --minutes 6 --fit
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parents[1]))
from sim_fidelity.bootstrap import bootstrap  # noqa: E402

ROOT = bootstrap()
sys.path.insert(0, str(ROOT / 'src' / 'car_explorer'))

import numpy as np  # noqa: E402

import eval_gap  # noqa: E402
from gap_mirror import GapController  # noqa: E402
from sim_fidelity.calibration import (FLOORS, add_car_argument, calibration_for_car,  # noqa: E402
                                      car_from_args, with_floor)
from car_explorer.explorer import (LATERAL, MIN_SPEED, SPEED, Conductor, Fence,  # noqa: E402
                                   Inputs, Rules, path_stop_margin, straight_room)

CONTROL_DT = eval_gap.CONTROL_DT


def run(track, calibration, car_id, *, minutes, seed=1, rules=None, fence=None, geometry=None,
        grip_scale=None, use_pose=True, faults=None):
    """Drive ``minutes`` of simulated time with the explorer tuning gap_follow.

    Returns (report, recording). The recording holds 40 Hz arrays of the
    commands and the true speed and turn rate, for the fitter.

    ``faults`` (a Faults) spoils what the car's sensors report, never the
    plant: the verdicts (contact, clearance) still come from the true state.
    """
    faults = faults or Faults()
    rng = np.random.default_rng(seed + 1000)
    plant = eval_gap.make_plant(track, seed, calibration=calibration, car_id=car_id, max_laps=1000)
    line = plant.env.unwrapped.track.raceline
    obs, _ = plant.reset(np.array([[line.xs[0], line.ys[0], line.yaws[0]]], dtype=float))
    if grip_scale is not None:
        plant.set_grip_scale(grip_scale)

    class _Lidar:
        angle_min = float(-eval_gap.components_half_fov(car_id))
        angle_increment = float(eval_gap.components_increment(car_id))
        range_min = float(eval_gap.components_range_min(car_id))
    params = eval_gap.parse_set([], car_id)
    ctrl = GapController(params, _Lidar)

    rules = rules or Rules()
    # gap_follow's own min_speed, as explorer_node reads it through get_parameters.
    conductor = Conductor(fence or Fence(), rules, {MIN_SPEED: float(ctrl.p[MIN_SPEED])})
    for name, value in conductor.start().items():
        ctrl.p[name] = value
    geometry = geometry or dict(wheelbase=calibration.wheelbase, half_width=0.135, lidar_x=0.265,
                                front_reach=0.445, delay=rules.brake_delay)
    steps = int(round(minutes * 60.0 / CONTROL_DT))
    rec = {k: [] for k in ('t', 'steer', 'speed_cmd', 'speed', 'yaw_rate', 'max_speed', 'max_lateral',
                           'min_speed')}
    contact_steps, min_clear, applied, contacts = 0, math.inf, [], []
    info = {'lap_counts': [0]}
    for step in range(steps):
        ego = obs['agent_0']
        truth = plant.truth(0)
        state = np.asarray(ego['std_state'], dtype=float)
        scan = faults.scan(ego['scan'], rng)
        steering, speed_cmd = ctrl.command(scan, float(state[3]), step,
                                           horizontal_accel=0.0, lb_pressed=True,
                                           fused_speed=float(truth[3]), yaw_rate=float(state[5]),
                                           measured_steering=None)
        now = step * CONTROL_DT
        if step % 2 == 0:  # the node's 20 Hz
            seen_speed = float(state[3]) + faults.speed_sigma * rng.standard_normal()
            seen_yaw = float(state[5]) + faults.yaw_sigma * rng.standard_normal()
            margin = path_stop_margin(scan, _Lidar.angle_min, _Lidar.angle_increment,
                                      speed=seen_speed, steering=steering, **geometry)
            room = straight_room(scan, _Lidar.angle_min, _Lidar.angle_increment,
                                 half_width=geometry['half_width'], lidar_x=geometry['lidar_x'],
                                 front_reach=geometry['front_reach'])
            # The pose SLAM would give on the car: here the plant's true one.
            pose = (faults.pose((float(truth[0]), float(truth[1]), float(truth[4])), now, rng)
                    if use_pose else None)
            out = conductor.update(Inputs(
                now=now, lb_held=True, speed=seen_speed, steering=steering,
                yaw_rate=seen_yaw, stop_margin=margin, voltage=None,
                safety_state=ctrl.stop_reason if ctrl.stopped else 'gap_follow',
                speed_cmd=float(speed_cmd), pose=pose, straight_room=room))
            if out is not None:
                applied.append({'t': round(now, 2), **out})
                for name, value in out.items():
                    ctrl.p[name] = value
        obs, _r, done, _t, info = plant.step([(steering, speed_cmd)])
        # The motion each command produced: the state after this tick, as the
        # fitter's replay (fit_sim.simulate_commands) reports it.
        after = plant.truth(0)
        for key, value in (('t', now), ('steer', steering), ('speed_cmd', speed_cmd),
                           ('speed', float(after[3])), ('yaw_rate', float(after[5])),
                           ('max_speed', ctrl.p[SPEED]), ('max_lateral', ctrl.p[LATERAL]),
                           ('min_speed', ctrl.p[MIN_SPEED])):
            rec[key].append(value)
        clear = plant.chassis_map_clearance(0)
        if math.isfinite(clear):
            min_clear = min(min_clear, clear)
        if plant.wall_contacts():
            contact_steps += 1
            if len(contacts) < 50:
                contacts.append({'t': round(now, 2), 'speed': round(float(after[3]), 2),
                                 'setting': {k: ctrl.p[k] for k in (SPEED, LATERAL, MIN_SPEED)}})
        if done or conductor.done:
            break
    plant.close()
    report = conductor.report()
    sim_seconds = now if conductor.done else steps * CONTROL_DT
    report.update({'track': track, 'seed': seed, 'sim_seconds': round(sim_seconds, 1),
                   'laps': float(info['lap_counts'][0]), 'contact_steps': contact_steps,
                   'contacts': contacts,
                   'min_chassis_clearance_m': round(min_clear, 3) if math.isfinite(min_clear) else None,
                   'applied': applied})
    return report, {k: np.asarray(v, float) for k, v in rec.items()}


@dataclass(frozen=True)
class Faults:
    """What can go wrong with the car's sensors, for stress runs.

    scan_sigma: Gaussian range noise (m) on every beam. dropout: share of
    beams with no echo, drawn fresh each scan, reading
    ``dropout_value`` (NaN; +inf would claim open space). speed_sigma,
    yaw_sigma: noise on the speed (m/s) and turn rate (rad/s) the explorer
    reads. pose_drift: SLAM pose error growing at this many m/s along x, with
    yaw drifting at pose_yaw_drift rad/s. pose_gaps: (start, end) seconds with
    no pose (SLAM lost)."""
    scan_sigma: float = 0.0
    dropout: float = 0.0
    speed_sigma: float = 0.0
    yaw_sigma: float = 0.0
    pose_drift: float = 0.0
    pose_yaw_drift: float = 0.0
    pose_gaps: tuple = ()
    dropout_value: float = math.nan   # how a beam with no echo reads (urg_node: NaN)

    def scan(self, ranges, rng):
        if not (self.scan_sigma or self.dropout):
            return ranges
        out = np.asarray(ranges, float).copy()
        if self.scan_sigma:
            out = np.maximum(out + self.scan_sigma * rng.standard_normal(out.shape), 0.02)
        if self.dropout:
            out[rng.random(out.shape) < self.dropout] = self.dropout_value
        return out

    def pose(self, pose, now, rng):
        if any(a <= now < b for a, b in self.pose_gaps):
            return None
        x, y, yaw = pose
        return (x + self.pose_drift * now, y, yaw + self.pose_yaw_drift * now)


FIT_NAMES = ('surface_friction', 'steering_delay_ticks', 'speed_loop_brake_max')


def fit_recording(rec, start_calibration, names=FIT_NAMES, workers=4, maxiter=12):
    """Fit the recording: values, a 90% range for each, the score on held-back
    windows, and whether grip changed between the start and end of the session."""
    from sim_fidelity import explorer_fit as ef
    windows = ef.windows_from_series(rec['t'], rec['steer'], rec['speed_cmd'], rec['speed'],
                                     rec['yaw_rate'], np.ones(len(rec['t']), bool),
                                     horizon=2.0, spacing=3.0, min_speed=1.0)
    result = ef.fit(start_calibration, windows, list(names), maxiter=maxiter, popsize=6,
                    workers=workers, holdout_every=5, with_intervals=True)
    fitted = replace(start_calibration, **result.values)
    try:
        change = ef.drift(fitted, windows, 'surface_friction', workers=workers)
    except ValueError as exc:   # too short a session to split
        change = {'skipped': str(exc)}
    return result, len(windows), change


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_car_argument(parser)
    parser.add_argument('--track', default='car2_course_2026_11_11')
    parser.add_argument('--floor', choices=sorted(FLOORS))
    parser.add_argument('--minutes', type=float, default=6.0, help='simulated minutes')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--segment-sec', type=float, default=Rules().segment_sec)
    parser.add_argument('--friction', type=float,
                        help="the simulated car's true floor grip (default: the calibration's). "
                             'The fit starts from the calibration and must find this')
    parser.add_argument('--fit', action='store_true', help='fit the recording afterwards')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output', help='write the JSON report here')
    parser.add_argument('--record', help='write the 40 Hz recording (.npz) here')
    args = parser.parse_args(argv)
    car_id = car_from_args(parser, args)
    base = with_floor(args.floor, calibration_for_car(car_id))
    truth = base if args.friction is None else replace(base, surface_friction=args.friction)
    eval_gap.track_path(args.track)
    report, rec = run(args.track, truth, car_id, minutes=args.minutes, seed=args.seed,
                      rules=Rules(segment_sec=args.segment_sec))
    if args.record:
        np.savez(args.record, **rec)
    if args.fit:
        result, n, change = fit_recording(rec, base, workers=args.workers)
        report['fit'] = {'windows': n, 'values': result.values,
                         'truth': {k: getattr(truth, k) for k in result.values},
                         'range_90': result.intervals,
                         'not_learned': result.unpinned,
                         'cost_before': round(result.cost_before, 4),
                         'cost_after': round(result.cost_after, 4),
                         'held_back_before': round(result.holdout_before, 4),
                         'held_back_after': round(result.holdout_after, 4),
                         'sensitivity': {k: round(v, 4) for k, v in result.sensitivity.items()},
                         'grip_change': change}
    text = json.dumps(report, indent=1, default=float)
    if args.output:
        Path(args.output).write_text(text + '\n')
    print(text)
    return 0 if report['contact_steps'] == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
