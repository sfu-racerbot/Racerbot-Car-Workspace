"""Everything a race needs, in one folder: the course, today's floor and what practice learnt.

    ros2 run racerbot_car race_save save atrium                  # the course last practised on
    ros2 run racerbot_car race_save list atrium
    ros2 run racerbot_car race_save show atrium
    ros2 run racerbot_car race_save use atrium 20270410-101500   # go back to an earlier save

One folder per save, data/<car>/race_saves/<track>/<date-time>/, and a new save never overwrites an old one. A race launch
with track:=atrium loads the one in use, and refuses it when a file was changed, it is another car's, or the floor was
measured again or too long ago. No ROS.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

import yaml

from . import paths, venue

PRACTICE = 'neural_racer_practice.json'
LAST = 'last_practice.json'                     # data/<car>/race_saves/: the run directory last practised on
NEEDED = ('map.yaml', 'raceline_raw.csv', 'raceline_profiled.csv', PRACTICE)
EXTRA = ('race_line.json', 'raceline_floor_test.csv', 'start_pose.yaml', 'map_ramps.yaml')        # the last one: ramp_support's ramps_file(map.yaml)
CLEAN_LAPS = 3
NAME = re.compile(r'[a-z0-9][a-z0-9_-]{0,39}')


class SaveError(RuntimeError):
    """This save cannot be made or raced. The message says why and what to do."""


def root(car: str) -> Path:
    return paths.workspace_root() / 'data' / car / 'race_saves'


def folder(car: str, track: str) -> Path:
    if not NAME.fullmatch(track or ''):
        raise SaveError(f'{track!r} is not a track name: use small letters, digits, - and _')
    return root(car) / track


def saves(car: str, track: str) -> list[Path]:
    """Every save of a track, newest first."""
    return sorted((p.parent for p in folder(car, track).glob('*/save.json')), reverse=True)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict:
    try:
        d = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(d, dict):
            raise ValueError('it is not a mapping')
        return d
    except (OSError, ValueError) as exc:
        raise SaveError(f'{path} cannot be read: {exc}') from exc


def floor_digest(car: str) -> str:
    """Which venue file is on, or '' for the car's own settings."""
    path = venue.active_path(car)
    return '' if path is None else str(venue.read(path)[0].get('digest', ''))


def note_practice(car: str, run_dir) -> None:
    """Remember where the car last practised, so that `save` needs no path."""
    path = root(car) / LAST
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'run_dir': str(Path(run_dir).resolve())}) + '\n', encoding='utf-8')


def save(car: str, track: str, by: str, run_dir=None, now=None) -> Path:
    """Copy a practised course into a new save and put it in use."""
    if not by.strip():
        raise SaveError('a save needs the name of who made it')
    home = folder(car, track)
    source = Path(run_dir) if run_dir else Path(_read(root(car) / LAST)['run_dir'])
    missing = [n for n in NEEDED if not (source / n).is_file()]
    if missing:
        raise SaveError(f"{source} has no {', '.join(missing)}. Map the course and practise on it first")
    practice = _read(source / PRACTICE)
    if practice.get('car') != car:
        raise SaveError(f"the practice in {source} was car {practice.get('car')}'s, not {car}'s")
    clean = [lap for lap in practice.get('laps', []) if lap.get('clean')]
    if len(clean) < CLEAN_LAPS or not practice.get('clean_speed', 0.0) > 0.0:
        raise SaveError(f'only {len(clean)} clean practice laps: it takes {CLEAN_LAPS} in a row at one speed')
    if practice.get('floor', '') != floor_digest(car):
        raise SaveError('the floor settings changed since this practice. Practise again on these, then save')
    now = now or datetime.now(timezone.utc)
    target = home / f'{now.astimezone():%Y%m%d-%H%M%S}'
    if target.exists():
        raise SaveError(f'{target} is already there')
    partial = target.with_name(target.name + '.partial')
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    image = Path(str((yaml.safe_load((source / 'map.yaml').read_text()) or {}).get('image', '')))
    if image.is_absolute() or image.name != str(image) or not (source / image).is_file():
        raise SaveError(f"{source / 'map.yaml'} does not name an image beside it")
    for name in (*NEEDED, image.name, *(n for n in EXTRA if (source / n).is_file())):
        shutil.copy2(source / name, partial / name)
    active = venue.active_path(car)
    if active is not None:
        shutil.copy2(active, partial / 'venue.yaml')
    record = {'version': 1, 'car': car, 'track': track, 'by': by.strip(), 'at': now.isoformat(timespec='seconds'),
              'model': practice.get('model'), 'floor': practice.get('floor', ''), 'clean_speed': practice['clean_speed'],
              'best_lap_s': min(lap['time'] for lap in clean), 'clean_laps': len(clean), 'laps': len(practice['laps']),
              'files': {p.name: _digest(p) for p in sorted(partial.iterdir())}}
    (partial / 'save.json').write_text(json.dumps(record, indent=1) + '\n', encoding='utf-8')
    partial.replace(target)
    use(car, track, target.name)
    return target


def use(car: str, track: str, stamp: str) -> Path:
    path = folder(car, track) / stamp
    if path not in saves(car, track):
        raise SaveError(f'there is no save {stamp!r} of {track}')
    pointer = folder(car, track) / 'in_use'
    temporary = pointer.with_suffix('.tmp')
    temporary.write_text(stamp + '\n', encoding='utf-8')
    temporary.replace(pointer)
    return path


def in_use(car: str, track: str) -> Path:
    pointer = folder(car, track) / 'in_use'
    if not pointer.is_file():
        raise SaveError(f'{track} was never saved on car {car}. Practise on it, then: ros2 run racerbot_car race_save save {track}')
    path = folder(car, track) / pointer.read_text(encoding='utf-8').strip()
    if not (path / 'save.json').is_file():
        raise SaveError(f'the save in use, {path}, is gone. Pick another: ros2 run racerbot_car race_save list {track}')
    return path


def problems(path: Path, car: str) -> list[str]:
    """Why this save must not be raced now. Empty when it may."""
    r = _read(path / 'save.json')
    out = []
    if r.get('car') != car:
        out.append(f"it is car {r.get('car')}'s, and this is car {car}. Never race on the other car's speeds")
    changed = [n for n, d in r.get('files', {}).items() if not (path / n).is_file() or _digest(path / n) != d]
    if changed or not set(NEEDED) <= set(r.get('files', {})):
        out.append(f"files in it changed or are gone: {', '.join(changed) or 'the list of files'}")
    active = venue.active_path(car)
    if active is not None:
        out += [f'the floor settings: {w}' for w in venue.problems(active, car)]
    if r.get('floor', '') != floor_digest(car):
        out.append('the floor was measured again, or its settings turned off, since this save. Practise again, then save')
    return out


def resolve(car: str, track: str) -> Path:
    """The save a race launch loads, checked; SaveError otherwise."""
    path = in_use(car, track)
    wrong = problems(path, car)
    if wrong:
        raise SaveError(f"the save of {track} from {path.name} cannot be raced: {'; '.join(wrong)}")
    return path


def describe(path: Path, car: str) -> str:
    r = _read(path / 'save.json')
    wrong = problems(path, car)
    return '\n'.join([f"{r['track']}, saved {path.name} by {r['by']} on car {r['car']}",
                      f"  model {r['model']}, up to {r['clean_speed']:.1f} m/s",
                      f"  best clean lap {r['best_lap_s']:.2f} s, {r['clean_laps']} of {r['laps']} laps clean",
                      '  ready to race' if not wrong else '  CANNOT be raced: ' + '; '.join(wrong)])


def main(argv=None, *, ask=input, out=None) -> int:
    out = out or sys.stdout
    ap = argparse.ArgumentParser(prog='race_save', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('action', choices=('save', 'list', 'show', 'use'))
    ap.add_argument('track')
    ap.add_argument('stamp', nargs='?', help='for use: which save')
    ap.add_argument('--run-dir', type=Path, help='for save: a practised run directory (default: the last one)')
    a = ap.parse_args(argv)
    try:
        car = paths.current_car_id()
        if a.action == 'save':
            path = save(car, a.track, ask('Your name: '), a.run_dir)
            print(describe(path, car), file=out)
            print(f'\nRace on it: ros2 launch racerbot_launch neural_race_launch.py track:={a.track}', file=out)
        elif a.action == 'use':
            if not a.stamp:
                raise SaveError(f'say which: ros2 run racerbot_car race_save list {a.track}')
            print(describe(use(car, a.track, a.stamp), car), file=out)
        elif a.action == 'show':
            print(describe(in_use(car, a.track), car), file=out)
        else:
            current = in_use(car, a.track) if saves(car, a.track) else None
            for path in saves(car, a.track):
                r = _read(path / 'save.json')
                print(f"{'*' if path == current else ' '} {path.name}  {r['best_lap_s']:.2f} s, up to {r['clean_speed']:.1f} m/s, "
                      f"by {r['by']}", file=out)
            if current is None:
                print(f'No saves of {a.track} on car {car}.', file=out)
        return 0
    except (SaveError, venue.VenueError, OSError) as exc:
        print(f'race_save: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
