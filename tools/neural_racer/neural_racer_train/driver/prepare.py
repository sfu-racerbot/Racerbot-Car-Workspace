"""The floors, courses and racing lines every comparison races on, for each car: the venue tuner run on hidden floors, and a
line planned from what it found and from a lap gap follow drove, exactly as on race day.

Each car gets the courses it can steer. Car 1 turns less tightly than car 2, and no line that keeps its limits fits
round any of car 2's courses, so car 1 races its own course and made-up ones instead. Both also get made-up courses with
ramps, marked on the map as on race day. OUT/<car>/tracks.json lists them.

    python -m neural_racer_train.driver.prepare --out SETTINGS --car rb1 --car rb2 --workers 12
"""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from PIL import Image
import numpy as np

from neural_racer_train import common, learn, tracks
from neural_racer_train.driver import courses, gate, race
from ramp_support import geometry

WANTED = {'made_': 3, 'ramp_': 2}               # made-up courses per car, flat and with ramps, from seeds that training refuses

TRIES = 120


def course_folder(source: Path, target: Path) -> None:
    """A mapped run directory made from a saved course (source: its path without _map.yaml)."""
    target.mkdir(parents=True, exist_ok=True)
    text = source.with_name(f'{source.name}_map.yaml').read_text()
    (target / 'map.yaml').write_text(text)
    image = next(line.split(':', 1)[1].strip().strip('"\'') for line in text.splitlines() if line.startswith('image:'))
    shutil.copy2(source.parent / image, target / image)
    marked = geometry.ramps_file(source.with_name(f'{source.name}_map.yaml'))
    if marked.exists():
        shutil.copy2(marked, geometry.ramps_file(target / 'map.yaml'))
    rows = [r for r in source.with_name(f'{source.name}_centerline.csv').read_text().splitlines() if r and not r.startswith('#')]
    xy = [','.join(r.replace(';', ',').split(',')[:2]) for r in rows if r.lstrip()[0] in '-0123456789.']
    (target / 'raceline_raw.csv').write_text('x,y\n' + '\n'.join(xy) + '\n')


def driven_lap(rows: list):
    """The second lap of a gap follow trace, as map_course records it on race day, or None if it did not lap twice cleanly."""
    if not rows or any(r['contact'] == '1' for r in rows):
        return None
    xy = np.array([[float(r['x']), float(r['y'])] for r in rows])
    away, cuts = False, []
    for i, d in enumerate(np.hypot(*(xy - xy[0]).T)):
        away = away or d > 3.0
        if away and d < 0.6:
            cuts.append(i)
            away = False
    return xy[cuts[0]:cuts[1]] if len(cuts) >= 2 else None


def drive_line(car: str, source: Path, target: Path) -> str:
    """Replace a course's centre line by the lap gap follow drives at mapping pace, where it drives one. Says which it is."""
    trace = target / 'trace.csv'
    subprocess.run([sys.executable, str(common.REPO / 'tools/f1tenth_sim/trace_gap.py'), '--car', car, '--track', str(source), '--laps', '2',
                    '--timeout', '180', '--set', 'enable_opponent_awareness=false', '--out', str(trace)],
                   env={**os.environ, 'RACERBOT_CAR': car}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    lap = None
    if trace.exists():
        with open(trace) as f:
            lap = driven_lap(list(csv.DictReader(f)))
        trace.unlink()
    if lap is None:
        return 'centre line'
    (target / 'raceline_raw.csv').write_text('x,y\n' + ''.join(f'{x:.4f},{y:.4f}\n' for x, y in lap))
    return "gap follow's second lap"


def write_course(folder: Path, name: str, raster: tracks.RasterTrack) -> Path:
    """A made-up course in the simulator's own files. Returns its path without _map.yaml."""
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.where(raster.sdf[::-1] > 0, 254, 0).astype(np.uint8)).save(folder / f'{name}.png')
    (folder / f'{name}_map.yaml').write_text(
        f'image: {name}.png\nresolution: {raster.resolution}\norigin: [{float(raster.origin[0])}, {float(raster.origin[1])}, 0.0]\n'
        'negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n')
    spec = raster.spec
    rows = np.column_stack([spec.centre, spec.w_right, spec.w_left])
    (folder / f'{name}_centerline.csv').write_text('# x_m, y_m, w_tr_right_m, w_tr_left_m\n'
                                                   + ''.join(', '.join(f'{v:.4f}' for v in r) + '\n' for r in rows))
    if spec.ramps:
        geometry.save_ramps(geometry.ramps_file(folder / f'{name}_map.yaml'), spec.ramps)
    return folder / name


def made_up(seed: int, tightest: float, ramps: bool):
    """A held-out folded course whose own line turns no tighter than `tightest`, with a ramp if asked, or None."""
    try:
        spec = courses.folded(learn.HELDOUT_SEED_BASE + seed)
        if ramps:
            spec = tracks.with_ramps(spec, np.random.default_rng([seed, 7]), courses.RAMPS)
            if not spec.ramps:
                return None
        raster = tracks.rasterize(spec)
        line = courses.racing_line(raster.spec)
    except RuntimeError:
        return None
    return raster if np.abs(line[:, 3]).max() <= tightest else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--car', action='append')
    ap.add_argument('--floors', default=','.join(gate.FLOORS))
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args(argv)
    bad = 0
    for car in a.car or ['rb1', 'rb2']:
        root = a.out.resolve() / car
        names = list(race.TRACKS_FOR[car])
        for track in names:
            target = root / 'raw' / track / 'run'
            if not (target / 'raceline_raw.csv').exists():
                course_folder(race.eval_gap.MAPS_DIR / track, target)
                print(f'{car} {track}: from the {drive_line(car, race.eval_gap.MAPS_DIR / track, target)}', flush=True)

        def stage(what, some):
            return subprocess.run([sys.executable, str(common.REPO / 'tools/f1tenth_sim/venue_compare.py'), '--out', str(root),
                                   '--stage', what, '--floors', a.floors, '--workers', str(a.workers), '--tracks', ','.join(some)],
                                  env={**os.environ, 'VENUE_CAR': car, 'RACERBOT_CAR': car}).returncode

        def usable(track):
            return all((root / 'lines' / f / track / 'raceline_profiled.csv').exists() for f in a.floors.split(','))
        bad += stage('tune', names)
        bad += stage('lines', names)
        found = [n for n in names if usable(n)]
        for kind, want in WANTED.items():
            seed, good = 0, []
            while len(good) < want and seed < TRIES:
                batch = []
                while len(batch) < want and seed < TRIES:
                    raster = made_up(seed, race.TIGHTEST[car], kind == 'ramp_')
                    if raster is not None:
                        batch.append(f'{kind}{seed}')
                        course_folder(write_course(root / 'courses', batch[-1], raster), root / 'raw' / batch[-1] / 'run')
                    seed += 1
                if batch:
                    bad += stage('lines', batch)
                names += batch
                good += [n for n in batch if usable(n)]
            found += good[:want]
        (root / 'tracks.json').write_text(json.dumps({'race': found, 'no line': [n for n in names if not usable(n)]}, indent=1) + '\n')
        print(f"{car}: races on {', '.join(found)}", flush=True)
        bad += len([n for n in found if race.unseen(n)]) < 3 or not any(n.startswith('ramp_') for n in found)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
