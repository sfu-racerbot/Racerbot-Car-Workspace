"""Practice in the simulator: what it finds on a course, and whether each corner's brake, turn-in and speed-up points earn
their place beside the practised speeds.

    python -m neural_racer_train.driver.practise --model models/ID --settings SETTINGS/rb2 --out practice.jsonl

For every course: the network practises with the car's own session code, once moving speeds and points and once speeds alone.
A touch ends the lap as LB would, and the car is put back. Then it races four ways from the same starts: with no practice,
with each of the two tables, and with the longer table's points taken off. The points stay only if they are quicker.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import json
from pathlib import Path
import sys

import numpy as np

from neural_racer_train.driver import race
from neural_racer.driver import floor, session
from neural_racer.driver.map_view import Line, MapView
from neural_racer.driver.practice import Table

STARTS = (1, 2, 3, 4)


def table_for(job: dict) -> Table:
    """The table a practice launch starts from: the planned line and what the tuner measured."""
    root = Path(job['settings'])
    view = MapView.from_yaml(root / 'raw' / job['track'] / 'run' / 'map.yaml')
    with race.venue_compare.settings_of(root / 'floors' / job['floor']):
        today = floor.for_car(job['car'])
    line = Line.load(root / 'lines' / job['floor'] / job['track'] / 'raceline_profiled.csv', view, today.brake)
    return Table.from_line(line, today.brake_delay, today.steer_delay, today.brake)


def practise(job: dict, weights, points: bool, top: float, most_laps: int = 120) -> session.Session:
    s = session.Session(table_for(job), top, 'sim', job['car'], points=points)
    clock = 0
    while not s.finished and len(s.laps) < most_laps:
        clock += 1
        before = len(s.laps)
        r = race.drive({**job, 'seed': 10 + clock, 'laps': most_laps, 'timeout': 3000.0, 'max_speed': s.speed}, weights, s.table, s)
        s.interrupted(1e6 * clock)                                      # it touched, or the time ran out
        if len(s.laps) == before and not r['contact']:
            break
    return s


def _one(job: dict) -> dict:
    with np.load(Path(job['model']) / 'driver.npz') as z:
        weights = {k: z[k] for k in z.files if k != 'card'}
    top, out = job['max_speed'], {k: job[k] for k in ('car', 'track', 'floor')}
    tables, proven = {'no practice': None}, []
    for name, points in (('speeds', False), ('speeds and points', True)):
        s = practise(job, weights, points, top)
        out[name] = {'laps': len(s.laps), 'clean': sum(n['clean'] for n in s.laps), 'proven': s.clean_speed, 'ended': s.finished,
                     'corners': [[round(getattr(c, k), 2) for k in ('speed', 'brake', 'turn', 'go')] for c in s.table.corners]}
        tables[name] = s.table
        proven.append(s.clean_speed)
    bare = copy.deepcopy(tables['speeds and points'])
    for c in bare.corners:
        c.brake = c.turn = c.go = 0.0
    bare.refresh()
    tables['points taken off'] = bare
    cap = min(proven)                                                   # the same top speed for all four, one that both proved
    out['raced at'] = cap
    for name, table in tables.items():
        runs = [race.drive({**job, 'seed': seed, 'laps': 3, 'max_speed': max(cap, 1.0)}, weights, table) for seed in STARTS]
        out.setdefault('race', {})[name] = [{'flying': round(float(np.mean(r['laps'][1:])), 3) if len(r['laps']) == 3 else None,
                                             'contact': r['contact']} for r in runs]
    return out


def verdict(rows: list) -> dict:
    """{comparison: mean change in flying lap, %, over the starts that both finished}. Negative is quicker."""
    out = {}
    for name, against in (('speeds', 'no practice'), ('speeds and points', 'speeds'), ('speeds and points', 'points taken off')):
        change = [100 * (a['flying'] / b['flying'] - 1) for r in rows for a, b in zip(r['race'][name], r['race'][against])
                  if a['flying'] and b['flying']]
        out[f'{name} against {against}'] = {'change_percent': round(float(np.mean(change)), 2) if change else None, 'starts': len(change)}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', type=Path, required=True)
    ap.add_argument('--settings', type=Path, required=True, help="one car's, from prepare.py")
    ap.add_argument('--car', default='rb2')
    ap.add_argument('--floor', default='usual_sliding')
    ap.add_argument('--tracks')
    ap.add_argument('--max-speed', type=float, default=5.0)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args(argv)
    names = a.tracks.split(',') if a.tracks else race.tracks_in(a.settings)
    jobs = [dict(settings=str(a.settings.resolve()), model=str(a.model.resolve()), driver='neural', track=t, floor=a.floor, scale=1.0, car=a.car,
                 rival=None, max_speed=a.max_speed) for t in names]
    rows = []
    with ProcessPoolExecutor(a.workers) as pool, open(a.out, 'w') as log:
        for r in pool.map(_one, jobs):
            rows.append(r)
            log.write(json.dumps(r) + '\n')
            log.flush()
            print(json.dumps(r), flush=True)
    print(json.dumps(verdict(rows), indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
