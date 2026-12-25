"""Races every snapshot while training goes on, on the cores the GPU leaves free (slurm/fir_train.sbatch starts it).

    python -m neural_racer_train.driver_eval --archive DIR --settings SETTINGS --workers 6 [--once]

For each DIR/<seed>/<step>.pt it writes DIR/eval/<seed>-<step>.json: how many starts it finished without a touch, and its lap
times beside gap follow and the map racer from the same starts. `best()` reads those to choose what goes to the full gate.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import time

import numpy as np

FLOORS, SCALES, SEEDS = ('low_sliding', 'usual_sliding', 'grippy_sliding'), (0.85, 1.0), (1, 2)


def jobs(settings: Path, car: str, model: str | None, driver: str) -> list:
    from neural_racer_train.driver import race
    return [dict(settings=str(settings / car), model=model, driver=driver, track=t, floor=f, scale=k, seed=s, laps=2, car=car, rival=None,
                 max_speed=6.0) for t in race.tracks_in(settings / car) for f in FLOORS for k in SCALES for s in SEEDS]


def score(runs: list) -> dict:
    """runs: (job, result) of one driver, best first in `key`: starts finished, then speed over what it finished."""
    ok = [(j, r) for j, r in runs if 'error' not in r and not r['contact'] and len(r['laps']) >= j['laps']]
    pace = [r['length'] / np.mean(r['laps'][1:]) for _, r in ok]
    return {'runs': len(runs), 'finished': len(ok), 'touched': sum(bool(r.get('contact')) for _, r in runs),
            'mean_speed': round(float(np.mean(pace)), 4) if pace else 0.0, 'errors': [r['error'] for _, r in runs if 'error' in r][:3]}


def best(archive: Path) -> dict | None:
    """The snapshot to take further: the most starts finished, then the quickest."""
    rows = [json.loads(p.read_text()) for p in sorted((archive / 'eval').glob('*-*.json'))]
    rows = [r for r in rows if r.get('score')]
    return max(rows, key=lambda r: (r['score']['finished'], r['score']['mean_speed']), default=None)


def race_all(todo: list, workers: int) -> list:
    from neural_racer_train.driver import race
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(race._run, todo))


def write(path: Path, d: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(d, indent=1, default=float) + '\n')
    os.replace(tmp, path)


def evaluate(snapshot: Path, archive: Path, settings: Path, cars: list, workers: int) -> dict:
    from neural_racer_train.driver import export
    with tempfile.TemporaryDirectory() as tmp:
        folder = export.export(snapshot, Path(tmp))
        runs = race_all([j for c in cars for j in jobs(settings, c, str(folder), 'neural')], workers)
    out = {'snapshot': str(snapshot.relative_to(archive)), 'score': score(runs), 'by_car': {c: score([x for x in runs if x[0]['car'] == c]) for c in cars}}
    write(archive / 'eval' / f'{snapshot.parent.name}-{snapshot.stem}.json', out)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--archive', type=Path, required=True)
    ap.add_argument('--settings', type=Path, default=os.environ.get('NR_SETTINGS'))
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--once', action='store_true', help='stop when every snapshot has been raced')
    a = ap.parse_args(argv)
    if a.settings is None:
        ap.error('--settings, or NR_SETTINGS, must name what prepare.py made')
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    settings = Path(a.settings).resolve()
    cars = sorted(p.name for p in settings.iterdir() if (p / 'lines').is_dir())
    base = a.archive / 'eval' / 'rivals.json'
    while True:
        waiting = [p for p in sorted(a.archive.glob('seed*/*.pt'), key=lambda p: p.stem, reverse=True)
                   if not (a.archive / 'eval' / f'{p.parent.name}-{p.stem}.json').exists()]
        if waiting:                                                                          # the newest first
            out = evaluate(waiting[0], a.archive, settings, cars, a.workers)
            print(out['snapshot'], out['score'], flush=True)
        elif not base.exists():
            runs = race_all([j for c in cars for d in ('gap follow', 'map racer') for j in jobs(settings, c, None, d)], a.workers)
            write(base, {d: score([x for x in runs if x[0]['driver'] == d]) for d in ('gap follow', 'map racer')})
        elif a.once:
            return 0
        else:
            time.sleep(20)


if __name__ == '__main__':
    sys.exit(main())
