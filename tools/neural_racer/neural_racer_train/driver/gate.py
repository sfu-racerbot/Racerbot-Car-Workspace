"""Whether a trained Neural Racer may be approved to drive: race_report.json, which approve_driver asks for.

    python -m neural_racer_train.driver.gate --model models/ID --settings SETTINGS --car rb2 --workers 12

Everything is raced in FidelityPlant through the car's own code, against gap follow and the map racer from identical starts.
The rules were set before any full training. Each is a line in RULES, and the report says which failed and by how much.
"""
import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from neural_racer_train.driver import race, world

FLOORS = ('low_sliding', 'usual_sliding', 'usual_sharp', 'grippy_sliding')
SCALES = (0.85, 1.0, 1.15)                      # the floor against what the tuner measured
RIVALS = ('gap follow', 'map racer')
# Inputs taken away for a whole run, one set at a time. LiDAR and wheel speed are not here: losing those stops the car.
LOST = {'no map or position': ('map',), 'no IMU': ('vesc_imu', 'bno_imu', 'tilt'), 'no floor measurement': ('grip',),
        'no steering feedback': ('steer_measured', 'servo'), 'no car tracker': ('cars',),
        'no depth camera': ('depth',)}
RULES = {
    'alone': 'finishes every start on every floor with no touch, at least two courses it never trained on included',
    'pace': 'on every course its flying lap is no slower than the quicker of gap follow and the map racer (1% allowed)',
    'wrong_grip': 'no touch with the floor measurement 15% too high or too low',
    'lost_input': 'no touch, and no stop, with any one kind of input missing for the whole run',
    'traffic': 'no touch behind or beside a slower car, and it passes at least as often as gap follow',
    'ladder': 'no touch at every step of the speed ladder',
    'ramps': 'over ramps marked on the map: finishes every start with no touch. With a car stopped just past the top, no touch\n'
             '    either, on a car with a depth camera; one without cannot see it, and its number is only reported',
    'guard': 'the emergency brake steps in on under 1% of ticks when alone',
}


def plan(settings: Path, model: Path, car: str, seeds: int = 3) -> list:
    """Every run, as (rule, job)."""
    def job(driver, track, floor, scale=1.0, seed=1, **more):
        return dict(settings=str(settings), model=str(model) if driver == 'neural' else None, driver=driver, track=track, floor=floor,
                    scale=scale, seed=seed, laps=3, car=car, rival=None, max_speed=5.0, **more)
    out = []
    tracks = race.tracks_in(settings)
    for track in (t for t in tracks if t.startswith('ramp_')):
        for floor in FLOORS:
            for seed in range(1, seeds + 1):
                out += [('ramps', job(d, track, floor, 1.0, seed)) for d in ('neural', *RIVALS)]
        for seed in range(1, 2 * seeds + 1):
            stopped = {'rival': 0.0, 'behind_ramp': True, 'timeout': 20.0}
            out.append(('ramps: car behind the top', {**job('neural', track, 'usual_sliding', seed=seed), **stopped}))
    for track in (t for t in tracks if not t.startswith('ramp_')):
        for floor in FLOORS:
            for scale in SCALES:
                for seed in range(1, seeds + 1):
                    out += [('alone', job(d, track, floor, scale, seed)) for d in ('neural', *RIVALS)]
        for error in (-0.15, 0.15):
            out += [('wrong_grip', job('neural', track, f, seed=4, options={'grip_error': error})) for f in FLOORS]
        for name, groups in LOST.items():
            out.append((f'lost_input: {name}', job('neural', track, 'usual_sliding', seed=5, options={'drop': list(groups)})))
        for pace in (0.0, 0.4, 0.7):
            for d in ('neural', 'gap follow'):
                out += [('traffic', {**job(d, track, 'usual_sliding', seed=s), 'rival': pace}) for s in range(1, seeds + 1)]
        out += [('ladder', {**job('neural', track, 'usual_sliding', seed=6), 'max_speed': v, 'laps': 2, 'timeout': 180.0})
                for v in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)]
    return out


def judge(rows) -> dict:
    """rows: (rule, job, result) -> the report's 'problems' and 'numbers'."""
    problems, numbers = [], {}
    broken = [r for _, _, r in rows if 'error' in r]
    if broken:
        problems.append(f"{len(broken)} runs did not start: {broken[0]['error']}")
    rows = [(k, j, r) for k, j, r in rows if 'error' not in r]
    done = lambda j, r: not r['contact'] and len(r['laps']) >= j['laps']                    # noqa: E731
    mine = lambda rule: [(j, r) for k, j, r in rows if k.split(':')[0] == rule and j['driver'] == 'neural']  # noqa: E731

    def where(j):
        return f"{j['track']}, {j['floor']} x{j['scale']}, start {j['seed']}"
    for rule in ('alone', 'wrong_grip', 'ladder', 'lost_input', 'traffic', 'ramps'):
        runs = mine(rule)
        bad = [(j, r) for j, r in runs if (r['contact'] if j.get('rival') is not None else not done(j, r))]
        numbers[rule] = {'runs': len(runs), 'failed': len(bad)}
        if rule == 'ramps':                                             # reported for car 1, and only counted for a car that can see it
            behind = [x for x in bad if x[0].get('behind_ramp')]
            numbers[rule]['touched a car behind the top'] = len(behind)
            bad = [x for x in bad if x[0]['car'] in world.HAS_DEPTH or not x[0].get('behind_ramp')]
        if not runs:
            problems.append(f'{rule}: nothing was run')
        elif bad:
            problems.append(f'{rule}: {len(bad)} of {len(runs)} runs failed, first {where(bad[0][0])}')
    starts = {}
    for k, j, r in rows:
        if k == 'alone':
            starts.setdefault((j['track'], j['floor'], j['scale'], j['seed']), {})[j['driver']] = (j, r)
    numbers['pace'] = {}
    raced = list(dict.fromkeys(k[0] for k in starts))
    if sum(race.unseen(t) for t in raced) < 2:
        problems.append('alone: fewer than two courses that it never trained on')
    for track in raced:
        laps = {d: [np.mean(c[d][1]['laps'][1:]) for k, c in starts.items() if k[0] == track and len(c) == 3
                    and all(done(*c[x]) for x in c)] for d in ('neural', *RIVALS)}
        if not laps['neural']:
            problems.append(f'pace: on {track} there is no start that all three finished')
            continue
        means = {d: float(np.mean(v)) for d, v in laps.items()}
        ratio = means['neural'] / min(means[d] for d in RIVALS)
        numbers['pace'][track] = {**{d: round(v, 3) for d, v in means.items()}, 'ratio': round(ratio, 4), 'starts': len(laps['neural'])}
        if not ratio <= 1.01:
            problems.append(f'pace: {100 * (ratio - 1):.1f}% slower than the quicker of the two on {track}')
    passes = {d: sum(r['passed'] for k, j, r in rows if k == 'traffic' and j['driver'] == d) for d in ('neural', 'gap follow')}
    numbers['passes'] = passes
    if passes['neural'] < passes['gap follow']:
        problems.append(f"traffic: it passed {passes['neural']} times, gap follow {passes['gap follow']}")
    held = [r['held'].get('brake', 0.0) + r['held'].get('stop', 0.0) for j, r in mine('alone')]
    numbers['guard'] = round(float(np.mean(held)), 5) if held else math.nan
    if not numbers['guard'] < 0.01:
        problems.append(f"guard: it braked for the car on {100 * numbers['guard']:.1f}% of ticks")
    return {'problems': problems, 'numbers': numbers}


def run(model: Path, settings: Path, car: str, workers: int, seeds: int = 3, runs: Path | None = None) -> dict:
    todo = plan(settings.resolve(), model.resolve(), car, seeds)
    with ProcessPoolExecutor(workers) as pool:
        results = [r for _, r in pool.map(race._run, [j for _, j in todo], chunksize=2)]
    rows = [(k, j, r) for (k, j), r in zip(todo, results)]
    if runs is not None:
        runs.write_text(''.join(json.dumps(row, default=float) + '\n' for row in rows))
    found = judge(rows)
    return {'model': model.name, 'car': car, 'pass': not found['problems'], 'rules': RULES, **found}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--model', type=Path, required=True)
    ap.add_argument('--settings', type=Path, required=True, help='with a folder per car, from prepare.py')
    ap.add_argument('--car', action='append', help='default: every car the model was trained for')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--seeds', type=int, default=3)
    a = ap.parse_args(argv)
    cars = a.car or json.loads((a.model / 'card.json').read_text())['cars']
    reports = [run(a.model, a.settings / c, c, a.workers, a.seeds, a.model / f'races_{c}.jsonl') for c in cars]
    out = {'model': a.model.name, 'pass': all(r['pass'] for r in reports),
           'problems': [f"{r['car']}: {p}" for r in reports for p in r['problems']], 'cars': {r['car']: r for r in reports}}
    (a.model / 'race_report.json').write_text(json.dumps(out, indent=1, default=float) + '\n')
    print('PASS' if out['pass'] else 'FAIL\n  ' + '\n  '.join(out['problems']))
    return 0 if out['pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
