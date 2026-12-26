#!/usr/bin/env python3
"""Fit car 2's steering response, grip and rotation by replaying recorded commands, then judge once on other days.

    loc.py on every run first (docs/sim-calibration.md "Run the three stages"), then:
    python3 tools/f1tenth_sim/fit_replay.py fit --model clamp --out clamp.json        # 6 to 10 min on 4 cores
    python3 tools/f1tenth_sim/fit_replay.py leave-one-out clamp.json                  # to choose between models
    python3 tools/f1tenth_sim/fit_replay.py judge clamp.json --out judged.json        # once, after choosing
    python3 tools/f1tenth_sim/fit_replay.py floors clamp.json                         # grip number per day

The loss is the mean over 2 s and 4 s windows of (yaw rate RMS / 0.30 rad/s + slip RMS / 0.10 rad + end position error /
(0.25 m per s of window)) / 3. Fitting sees only FIT's race stretches. JUDGE is opened by ``judge`` and ``floors`` alone,
under the rule SLAM_TYRE_FIT.md set: at 2 and 4 s, yaw, slip and position means improve with no median worse, and speed
is no more than 0.02 m/s worse, on every set separately. Mass, balance, wheelbase and the speed loop are measured and
stay fixed. The clamp model is the default plant's; ``sliding`` swaps its friction clamp for a TyreModel.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

import slam_rollout as sr
from replay_fast import Track
from sim_fidelity.calibration import RB2_REPLAY_FIT_RUNS as FIT, calibration_for_car, with_floor
from sim_fidelity.tyres import TyreModel

HORIZONS = (2., 4.)
METRICS = ('yaw', 'slip', 'position')
SPEED_TOLERANCE = .02
FRICTION = .55            # stiffnesses are fitted as if at this friction, so grip and stiffness do not trade places


def _day(day, times):
    return tuple(f'{day}-{t}' for t in times.split())


JUDGE = {
    'race day, other runs': _day('20261111', '134135 134326 140804 141227 142036 152844 154204'),
    'October 30': _day('20261030', '181003 181819 183134 184316 184826'),
    'November 9': _day('20261109', '174404 174810 175013 175440 175931 180254 180543 180903 181516 182029 182219 182446 '
                                   '183131 183319 183455 183910 184255 190617 190837'),
    'November 6': _day('20261106', '165112 165244 170130 173557 173721 173906 174028 174209 175018 180341 180723 180844'),
}
_SHARED = dict(front=(1.5, 16.), rear=(1.5, 18.), coupling=(0., 1.), inertia=(.5, 2.5), delay=(.5, 5.49),
               trim=(-.03, .05), steer=(.85, 1.2), servo=(5., 38.), rate=(2., 12.))
MODELS = {'clamp': dict(friction=(.25, 1.), **_SHARED),
          'sliding': dict(peak_front=(.25, 1.1), peak_rear=(.25, 1.1), shape=(1.05, 1.95), **_SHARED)}


def base():
    """The plant every candidate is measured against: car 2 before this fit."""
    return with_floor('before_replay_2026_12_rb2', calibration_for_car('rb2'))


def build(model, values):
    cal, v = base(), dict(values)
    low, high = cal.steering_max_right, cal.steering_max_left
    line = lambda c: v['steer'] * c + v['trim']   # noqa: E731
    common = dict(
        yaw_inertia=cal.yaw_inertia * v['inertia'], steering_delay_ticks=int(round(v['delay'])),
        steering_servo_gain=v['servo'], steering_rate_max=v['rate'],
        steering_linkage=((-.6, max(low, line(-.6))), (-.4, line(-.4)), (.4, line(.4)), (.6, min(high, line(.6)))))
    if model == 'clamp':
        scale = FRICTION / v['friction']
        return replace(cal, surface_friction=v['friction'], cornering_stiffness_front=v['front'] * scale,
                       cornering_stiffness_rear=v['rear'] * scale, longitudinal_grip_coupling=v['coupling'], **common)
    return replace(cal, cornering_stiffness_front=v['front'], cornering_stiffness_rear=v['rear'],
                   tyre_model=TyreModel(v['peak_front'], v['peak_rear'], v['shape'], v['coupling']), **common)


def losses(tracks, cal):
    """Summed loss, (run, horizon), and the windows it is over. A replay that blows up counts 10."""
    total, count = np.zeros((len(tracks), 2)), np.zeros((len(tracks), 2))
    for i, track in enumerate(tracks):
        for h, m in track.score(cal).items():
            each = (m['yaw'] / .30 + m['slip'] / .10 + m['position'] / (.25 * h)) / 3
            total[i, HORIZONS.index(h)] = np.nan_to_num(each, nan=10., posinf=10.).sum()
            count[i, HORIZONS.index(h)] = len(each)
    return total, count


def mean_loss(total, count, runs=slice(None)):
    return float((total[runs].sum(0) / count[runs].sum(0)).mean())


def table(tracks, cal):
    scores = [t.score(cal) for t in tracks]
    out = {}
    for h in HORIZONS:
        out[h] = dict(windows=sum(len(s[h]['yaw']) for s in scores if h in s))
        for key in (*METRICS, 'speed'):
            values = np.concatenate([s[h][key] for s in scores if h in s])
            out[h][key] = (float(np.nanmean(values)), float(np.nanmedian(values)))
    return out


def failures(before, after):
    """What breaks the acceptance rule; empty means accepted."""
    bad = []
    for h in HORIZONS:
        for key in METRICS:
            if not after[h][key][0] < before[h][key][0]:
                bad.append(f'{h:.0f} s {key} mean')
            if not after[h][key][1] <= before[h][key][1]:
                bad.append(f'{h:.0f} s {key} median')
        if any(b > a + SPEED_TOLERANCE for a, b in zip(before[h]['speed'], after[h]['speed'])):
            bad.append(f'{h:.0f} s speed')
    return bad


def race_stretches(run, segments):
    s = segments[run]
    spans = [(s['first_scan_epoch'] + a['start_s'], s['first_scan_epoch'] + a['end_s'])
             for a in s['stretches'] if a['kind'] == 'race']
    return lambda start, end: any(a <= start and end <= b for a, b in spans)


def load_fit(args):
    import yaml
    path = Path(args.data) / 'race_days/2026-11-11-uvic/segments.yaml'
    segments = {s['run'].split('/')[-1]: s for s in yaml.safe_load(path.read_text())}
    return [Track.load(r, args.loc, args.data, 'rb2', base().lr, keep=race_stretches(r, segments)) for r in FIT]


def load_judge(args, name):
    return [Track.load(r, args.loc, args.data, 'rb2', base().lr) for r in JUDGE[name]]


def search(model, tracks, seed=0, iterations=35, population=8, polish=500):
    from scipy.optimize import differential_evolution, minimize
    names, bounds = list(MODELS[model]), list(MODELS[model].values())
    loss = lambda x: mean_loss(*losses(tracks, build(model, zip(names, map(float, x)))))   # noqa: E731
    wide = differential_evolution(loss, bounds, maxiter=iterations, popsize=population, seed=seed, tol=1e-4,
                                  polish=False, init='sobol')
    fine = minimize(loss, wide.x, method='Nelder-Mead', bounds=bounds,
                    options=dict(maxfev=polish, xatol=1e-3, fatol=1e-5))
    best = fine if fine.fun < wide.fun else wide
    return dict(zip(names, map(float, best.x))), float(best.fun)


def leave_one_out(model, values, tracks, polish=150):
    """Loss on each run by a model refitted without it: what choosing between models goes by."""
    from scipy.optimize import minimize
    names, bounds = list(MODELS[model]), list(MODELS[model].values())
    total, count = np.zeros((len(tracks), 2)), np.zeros((len(tracks), 2))
    for held in range(len(tracks)):
        rest = [i for i in range(len(tracks)) if i != held]
        loss = lambda x: mean_loss(*losses([tracks[i] for i in rest], build(model, zip(names, x))))   # noqa: E731
        found = minimize(loss, [values[n] for n in names], method='Nelder-Mead', bounds=bounds,
                         options=dict(maxfev=polish, xatol=1e-3, fatol=1e-5))
        total[held:held + 1], count[held:held + 1] = losses([tracks[held]], build(model, zip(names, found.x)))
    return mean_loss(total, count)


def judge(model, values, args):
    cal, report = build(model, values), {}
    for name in JUDGE:
        tracks = load_judge(args, name)
        before, after = table(tracks, base()), table(tracks, cal)
        report[name] = dict(runs=list(JUDGE[name]), before=before, after=after, failures=failures(before, after))
        for h in HORIZONS:
            print(f"{name}, {h:.0f} s, {before[h]['windows']} windows: " + ', '.join(
                f'{k} {before[h][k][0]:.3f} -> {after[h][k][0]:.3f}' for k in (*METRICS, 'speed')))
        print('   ', 'ACCEPTED' if not report[name]['failures'] else 'REJECTED: ' + ', '.join(report[name]['failures']))
    return dict(model=model, values=values, sets=report, accepted=not any(r['failures'] for r in report.values()))


def floors(values, args, grid=np.arange(.30, 1.001, .025), resamples=1000):
    """The clamp model's friction, alone, on each day: the best value and its spread over resampled runs."""
    rng, out = np.random.default_rng(1), {}
    for name in JUDGE:
        tracks = load_judge(args, name)
        scored = [losses(tracks, build('clamp', dict(values, friction=float(mu)))) for mu in grid]
        total, count = np.array([t for t, _ in scored]), scored[0][1]
        best = lambda runs: float(grid[(total[:, runs].sum(1) / np.maximum(count[runs].sum(0), 1)).mean(1).argmin()])   # noqa: E731
        spread = [best(rng.integers(0, len(tracks), len(tracks))) for _ in range(resamples)]
        out[name] = dict(best=best(np.arange(len(tracks))), low=float(np.quantile(spread, .05)),
                         high=float(np.quantile(spread, .95)))
        print(name, {k: round(v, 3) for k, v in out[name].items()}, flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--loc', type=Path, default=Path.home() / '.cache/racerbot/loc')
    ap.add_argument('--data', type=Path, default=sr.ROOT / 'data')
    sub = ap.add_subparsers(dest='command', required=True)
    p = sub.add_parser('fit')
    p.add_argument('--model', choices=MODELS, required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', type=Path, required=True)
    for name in ('leave-one-out', 'judge', 'floors'):
        p = sub.add_parser(name)
        p.add_argument('fitted', type=Path)
        p.add_argument('--out', type=Path)
    args = ap.parse_args(argv)
    if args.command == 'fit':
        values, loss = search(args.model, load_fit(args), args.seed)
        result = dict(model=args.model, fit_runs=list(FIT), values=values, loss=loss)
    else:
        fitted = json.loads(args.fitted.read_text())
        model, values = fitted['model'], fitted['values']
        if args.command == 'leave-one-out':
            result = dict(model=model, leave_one_out_loss=leave_one_out(model, values, load_fit(args)))
        elif args.command == 'judge':
            result = judge(model, values, args)
        else:
            if model != 'clamp':
                ap.error('floors reads the clamp model')
            result = floors(values, args)
    text = json.dumps(result, indent=2) + '\n'
    if args.out:
        args.out.write_text(text)
    if args.command != 'judge':
        print(text)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
