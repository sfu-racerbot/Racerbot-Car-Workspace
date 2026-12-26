#!/usr/bin/env python3
"""Do the venue tuner's settings make the drivers faster or safer? Tune on hidden floors, then race the club courses.

For each floor: the tuner drives in an open room on that floor (tune_sim.py) and its draft is approved, exactly as on a
car. Then gap follow and the map racer (delay_lqr, the car's own law) lap each course on the same floor with

    today    the car's own settings, and a racing line planned with them
    tuned    the approved file loaded as the last config layer, and a line planned with it

each at the floor's grip and at 15% less and 15% more, as if the floor changed after the tuning. Every number is from the
plant: lap times, contact and closest approach to a wall. What a run cannot do is said by leaving laps out of it, never
by averaging over it.

    python3 tools/f1tenth_sim/venue_compare.py --out .sim/venue --stage tune    # then lines, race, table
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / 'course_suite')]
import tune_sim  # noqa: E402  (bootstraps the simulator)

import numpy as np  # noqa: E402

import eval_gap  # noqa: E402
import gap_mirror  # noqa: E402
import run_validation as rv  # noqa: E402
from car_explorer import venue_fit  # noqa: E402
from pure_pursuit import race_line  # noqa: E402
from racerbot_car import layers, venue  # noqa: E402

CAR = os.environ.get('VENUE_CAR', 'rb2')        # the car whose settings are tuned and raced
# name: (grip, sliding tyres). 'sharp' floors are the plant's default tyres, with a hard grip limit.
FLOORS = {'slick_sliding': (0.30, True), 'slick_sharp': (0.30, False), 'low_sliding': (0.39, True),
          'usual_sliding': (0.477, True), 'usual_sharp': (0.477, False), 'grippy_sliding': (0.60, True)}
TRACKS = ('course_2026_10_30_scans', 'car2_course_2026_11_06a_scans', 'car2_course_2026_11_06b_scans',
          'car2_course_2026_11_11')
GRIPS = (0.85, 1.0, 1.15)
LAPS = 3


@contextmanager
def settings_of(root):
    """Load configs as a launch does with this venue directory: the approved file on top, or none."""
    keep = venue.DATA_ROOT, rv.effective_config, gap_mirror.effective_config, venue.VALID_FOR
    venue.DATA_ROOT = Path(root)
    venue.VALID_FOR = timedelta(days=3650)       # a comparison may be re-run the next day
    rv.effective_config = gap_mirror.effective_config = (
        lambda config, node, car_id=None: layers.effective_config(config, node, car_id, venue=True))
    try:
        yield
    finally:
        venue.DATA_ROOT, rv.effective_config, gap_mirror.effective_config, venue.VALID_FOR = keep


@contextmanager
def watched(module, seen):
    """Note the plant's own closest approach to a wall and largest slide for every run ``module`` starts."""
    make = module.make_plant

    def make_plant(*args, **kwargs):
        plant = make(*args, **kwargs)
        step = plant.step

        def stepped(commands):
            out = step(commands)
            state = plant.truth(0)
            gap = plant.chassis_map_clearance(0)
            seen['clearance'] = min(seen['clearance'], gap if math.isfinite(gap) else math.inf)
            if state[3] > 0.8:
                seen['slide_deg'] = max(seen['slide_deg'], abs(math.degrees(state[6])))
            return out
        plant.step = stepped
        return plant
    module.make_plant = make_plant
    try:
        yield seen
    finally:
        module.make_plant = make


def tune(job):
    """Tune on one floor and approve the draft. {'ok', 'why', measured, true}."""
    out, name, seed = job
    grip, sliding = FLOORS[name]
    world = tune_sim.World(tune_sim.floor(CAR, grip, sliding), wheel_grip=1.05 * grip)
    tester, info = tune_sim.run(world, CAR, (8.0, 7.5), seed=seed)
    root = Path(out) / 'floors' / name
    shutil.rmtree(root, ignore_errors=True)
    truth = [tune_sim.true_limit(world.calibration, CAR, side) for side in (1, -1)]
    with settings_of(root):
        draft, lines = venue_fit.finish(tester, CAR, name, measured_at=datetime.now(timezone.utc))
        if draft is not None:
            venue.approve(draft, CAR, 'simulator')
    return name, dict(ok=draft is not None, why=tester.why, lines=lines, true_limit=truth, truth=info)


def build(job):
    """Plan the racing line of one course with one set of settings, as race_line's command does."""
    out, track, arm = job
    source, target = Path(out) / 'raw' / track / 'run', Path(out) / 'lines' / arm / track
    target.mkdir(parents=True, exist_ok=True)
    with settings_of(Path(out) / 'floors' / arm):
        values = race_line.load_params(CAR)
        grid = race_line.OccupancyMap.from_yaml(source / 'map.yaml', inflate_cells=0)
        line = race_line.build_race_line(grid, race_line.load_xy_csv(source / 'raceline_raw.csv'),
                                         race_line.RaceLineConfig.from_params(values))
        if line.ok:
            race_line.write_race_line(target, line, values['floor_test_speed'], race_line.planned_limits(values, CAR))
    return f'{arm} {track}: {line.reason if not line.ok else round(line.est_lap_s, 2)}'


def race(job):
    """One run: {'laps', 'contact', 'clearance', 'stopped'}, or None when there is no line for it."""
    out, floor_name, driver, track, arm, scale, seed = job
    grip, sliding = FLOORS[floor_name]
    calibration = tune_sim.floor(CAR, grip, sliding)
    name = floor_name if arm == 'tuned' else 'today'
    rv.RACELINE_SOURCE = 'plan'
    path = Path(out) / 'lines' / name / track / 'raceline_profiled.csv'
    if driver == 'map racer' and not path.exists():
        return job, None
    seen = dict(clearance=math.inf, slide_deg=0.0)
    with settings_of(Path(out) / 'floors' / name):
        if driver == 'gap follow':
            with watched(eval_gap, seen):
                r = eval_gap.run_track(track, gap_mirror.node_params(car_id=CAR), seed, 75.0, calibration=calibration,
                                       car_id=CAR, max_laps=LAPS, grip_scale=scale)
        else:
            rows = np.loadtxt(path, delimiter=',', skiprows=1)
            plan = rv.PathPlan(rows[:, :2], np.hypot(*(np.roll(rows[:, :2], -1, axis=0) - rows[:, :2]).T), rows[:, 2])
            with watched(rv, seen):
                r = rv.run_pure_solo(eval_gap.track_path(track), seed, 75.0, 'delay_lqr', None, CAR, calibration, plan,
                                     safety='map', laps=LAPS, grip_schedule=((0.0, scale),))
    return job, dict(laps=[round(v, 3) for v in r['lap_times_s']], contact=bool(r['collision']), stopped=r['stop_steps'],
                     clearance=round(seen['clearance'], 3), slide_deg=round(seen['slide_deg'], 1))


def table(results, floors, tracks) -> str:
    """One line per floor, grip and driver: today against tuned, the slowest lap and the riskiest runs included."""
    cells = {}
    for (_, floor_name, driver, track, arm, scale, seed), r in results:
        if r is not None and floor_name in floors and track in tracks:
            cells.setdefault((driver, floor_name, scale), {}).setdefault((track, seed), {})[arm] = r
    rows = ['| Driver | Floor | Grip after tuning | Flying lap, tuned against today | Slowest course | Laps finished | '
            'Runs that hit a wall | Closest to a wall |', '|---|---|---|---|---|---|---|---|']
    for (driver, floor_name, scale), runs in sorted(cells.items()):
        pairs = {k: v for k, v in runs.items() if {'today', 'tuned'} <= set(v)}
        by_track = {}
        for (track, _), v in pairs.items():
            if all(not v[a]['contact'] and len(v[a]['laps']) == LAPS for a in v):
                by_track.setdefault(track, []).append(np.mean(v['tuned']['laps'][1:]) / np.mean(v['today']['laps'][1:]) - 1)
        change = {t: 100 * float(np.mean(v)) for t, v in by_track.items()}
        worst = max(change, key=change.get) if change else None
        def both(f, runs=pairs):  # noqa: E306
            return ' → '.join(f([v[a] for v in runs.values()]) for a in ('today', 'tuned'))
        rows.append(
            f'| {driver} | {floor_name} | {100 * (scale - 1):+.0f}% | '
            + (f'{np.mean(list(change.values())):+.1f}% ({len(change)} of {len({t for t, _ in pairs})} courses) | '
               f'{change[worst]:+.1f}% ({worst}) | ' if change else 'no course both could lap | | ')
            + both(lambda rs: f'{sum(len(r["laps"]) for r in rs)}/{LAPS * len(rs)}') + ' | '
            + both(lambda rs: f'{sum(r["contact"] for r in rs)}/{len(rs)}') + ' | '
            + both(lambda rs: f'{min((r["clearance"] for r in rs), default=math.nan):.2f} m')
            + ' |')
    return '\n'.join(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stage', choices=('tune', 'lines', 'race', 'table'), required=True)
    parser.add_argument('--floors', default=','.join(FLOORS))
    parser.add_argument('--tracks', default=','.join(TRACKS))
    parser.add_argument('--seeds', type=int, default=3)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args(argv)
    out, floors, tracks = args.out.resolve(), args.floors.split(','), args.tracks.split(',')
    out.mkdir(parents=True, exist_ok=True)
    results_path = out / 'races.jsonl'

    if args.stage == 'tune':
        with ProcessPoolExecutor(args.workers) as pool:
            tuned = dict(pool.map(tune, [(str(out), name, 1) for name in floors]))
        (out / 'tuning.json').write_text(json.dumps(tuned, indent=1, default=float) + '\n')
        for name, r in tuned.items():
            print(name, 'true limit', [round(v, 2) for v in r['true_limit']], *r['lines'], sep='\n  ')
        return 0 if all(r['ok'] for r in tuned.values()) else 1
    if args.stage == 'lines':
        jobs = [(str(out), t, arm) for arm in ('today', *floors) for t in tracks
                if not (out / 'lines' / arm / t / 'raceline_profiled.csv').exists()]
        with ProcessPoolExecutor(args.workers) as pool:
            for line in pool.map(build, jobs):
                print(line, flush=True)
        return 0
    done = [json.loads(line) for line in results_path.read_text().splitlines()] if results_path.exists() else []
    if args.stage == 'race':
        have = {tuple(job[1:]) for job, _ in done}
        jobs = [(str(out), f, d, t, arm, s, seed) for seed in range(1, args.seeds + 1) for f in floors for t in tracks
                for d in ('gap follow', 'map racer') for s in GRIPS for arm in ('today', 'tuned')]
        jobs = [j for j in jobs if j[1:] not in have]
        with ProcessPoolExecutor(args.workers) as pool, results_path.open('a') as log:
            for k, row in enumerate(pool.map(race, jobs), 1):
                log.write(json.dumps(row, default=float) + '\n')
                log.flush()
                if k % 50 == 0:
                    print(f'{k} of {len(jobs)}', flush=True)
        return 0
    print(table(done, floors, tracks))
    return 0


if __name__ == '__main__':
    sys.exit(main())
