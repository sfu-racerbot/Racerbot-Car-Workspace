"""The floors, courses and racing lines every comparison races on, for each car: the venue tuner run on hidden floors, and a
line planned from what it found, exactly as on race day.

Each car gets the courses it can steer. Car 1 turns less tightly than car 2, and no line that keeps its limits fits
round any of car 2's courses, so car 1 races its own course and made-up ones instead. OUT/<car>/tracks.json lists them.

    python -m neural_racer_train.driver.prepare --out SETTINGS --car rb1 --car rb2 --workers 12
"""
import argparse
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

MADE = 3                                        # made-up courses per car, from seeds that training refuses


def course_folder(source: Path, target: Path) -> None:
    """A mapped run directory made from a saved course (source: its path without _map.yaml)."""
    target.mkdir(parents=True, exist_ok=True)
    text = source.with_name(f'{source.name}_map.yaml').read_text()
    (target / 'map.yaml').write_text(text)
    image = next(line.split(':', 1)[1].strip().strip('"\'') for line in text.splitlines() if line.startswith('image:'))
    shutil.copy2(source.parent / image, target / image)
    rows = [r for r in source.with_name(f'{source.name}_centerline.csv').read_text().splitlines() if r and not r.startswith('#')]
    xy = [','.join(r.replace(';', ',').split(',')[:2]) for r in rows if r.lstrip()[0] in '-0123456789.']
    (target / 'raceline_raw.csv').write_text('x,y\n' + '\n'.join(xy) + '\n')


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
    return folder / name


def made_up(seed: int, tightest: float):
    """A held-out folded course whose own line turns no tighter than `tightest`, or None."""
    try:
        raster = tracks.rasterize(courses.folded(learn.HELDOUT_SEED_BASE + seed))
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
            course_folder(race.eval_gap.MAPS_DIR / track, root / 'raw' / track / 'run')

        def stage(what, some):
            return subprocess.run([sys.executable, str(common.REPO / 'tools/f1tenth_sim/venue_compare.py'), '--out', str(root),
                                   '--stage', what, '--floors', a.floors, '--workers', str(a.workers), '--tracks', ','.join(some)],
                                  env={**os.environ, 'VENUE_CAR': car, 'RACERBOT_CAR': car}).returncode

        def usable(track):
            return all((root / 'lines' / f / track / 'raceline_profiled.csv').exists() for f in a.floors.split(','))
        bad += stage('tune', names)
        bad += stage('lines', names)
        seed = 0
        while sum(n.startswith('made_') and usable(n) for n in names) < MADE and seed < 60:
            batch = []
            while len(batch) < MADE and seed < 60:
                raster = made_up(seed, race.TIGHTEST[car])
                if raster is not None:
                    batch.append(f'made_{seed}')
                    course_folder(write_course(root / 'courses', batch[-1], raster), root / 'raw' / batch[-1] / 'run')
                seed += 1
            if batch:
                bad += stage('lines', batch)
                names += batch
        found = [n for n in names if usable(n)]
        found = [n for n in found if not n.startswith('made_')] + [n for n in found if n.startswith('made_')][:MADE]
        (root / 'tracks.json').write_text(json.dumps({'race': found, 'no line': [n for n in names if not usable(n)]}, indent=1) + '\n')
        print(f"{car}: races on {', '.join(found)}", flush=True)
        bad += len([n for n in found if race.unseen(n)]) < 2
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
