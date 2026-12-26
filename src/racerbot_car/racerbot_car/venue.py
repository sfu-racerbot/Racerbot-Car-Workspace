"""One day's driver settings for one car on one floor: measured by the venue tuner, approved by a person.

    ros2 run racerbot_car venue status            what the drivers will use at the next launch
    ros2 run racerbot_car venue show [FILE]       a draft, every value with today's and the reason
    ros2 run racerbot_car venue approve [FILE]    use it (asks for your name and the car's id)
    ros2 run racerbot_car venue off               go back to the car's own settings, in one step

The tuner writes a **draft** (data/<car>/venue/drafts/). No driver ever reads a draft. ``approve`` copies it to
data/<car>/venue/active.yaml, and only that file is loaded, as the last layer over the shared config and the car's
calibration and tuning (layers.py). With no active file every driver gets exactly the layers it always had.

The active file is checked in full every time a driver is launched. Anything wrong with it (another car's, not approved,
edited after the approval, older than a day, a value outside BOUNDS or on the less careful side) refuses the launch and
names the command that fixes it, rather than quietly racing on other settings than the operator expects.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import math
from pathlib import Path
import re
import shutil
import sys

import yaml

from . import guards, paths

VALID_FOR = timedelta(hours=18)      # from the measurement: a race day, never the next one
RECORD = 'venue_record'

# Everything a venue file may set, and the hard bounds. 'any' may move both ways inside them; 'lower' and 'higher' may
# only move that way from the car's own value: the car never trusts its brakes more, or reacts later than it plans for,
# because of one afternoon's test (docs/venue-tuner.md).
BOUNDS = {
    'gap_follow.yaml': {'gap_follow_node': {
        'max_lateral_accel': (1.0, 4.0, 'any'),
        'adaptive_grip_ceiling': (1.0, 4.0, 'lower'),
        'braking_latency_sec': (0.0, 1.0, 'higher')}},
    'pure_pursuit.yaml': {'pure_pursuit_node': {
        'max_lateral_accel': (1.0, 4.0, 'any'),
        'arc_braking_decel': (0.8, 3.0, 'lower'),
        'arc_braking_response_sec': (0.0, 0.8, 'higher'),
        'following_response_sec': (0.0, 1.2, 'higher'),
        'delay_lqr.actuation_delay': (0.0, 0.15, 'any')}},
    'auto_map_race.yaml': {'auto_map_race_node': {
        'profile_max_lateral_accel': (1.0, 4.0, 'any'),
        'profile_max_lateral_accel_right': (1.0, 4.0, 'any'),
        'profile_max_brake': (0.8, 3.0, 'lower'),
        'profile_speed_delay': (0.0, 0.8, 'higher')}},
}
# Values the tuner must know and may not change, because each has a second job in its driver (venue_fit.lateness).
READ_ONLY = {'gap_follow_node': ('max_braking_decel',), 'pure_pursuit_node': ('following_brake',)}
CONFIG_OF = {node: config for config, nodes in BOUNDS.items() for node in nodes}

# Tests point this somewhere empty (the workspace conftest.py), so a car's active file never changes a test.
DATA_ROOT: Path | None = None


class VenueError(RuntimeError):
    """The active venue file cannot be used. The message says why and how to go on."""


def directory(car_id: str) -> Path:
    root = DATA_ROOT if DATA_ROOT is not None else paths.workspace_root() / 'data'
    return Path(root) / car_id / 'venue'


def active_path(car_id: str) -> Path | None:
    path = directory(car_id) / 'active.yaml'
    return path if path.is_file() else None


def drafts(car_id: str) -> list[Path]:
    """Every draft, newest first."""
    return sorted((directory(car_id) / 'drafts').glob('*.yaml'), reverse=True)


# --- reading and checking ------------------------------------------------------------------------

def read(path: Path) -> tuple[dict, list]:
    """(record, [(node, key, value, why)]) of a draft or active file."""
    try:
        blocks = guards.overlay_blocks(Path(path))
        rows = guards.tuning_overrides(Path(path))
    except (OSError, ValueError, RuntimeError) as exc:
        raise VenueError(f'{path}: cannot be read: {exc}') from exc
    return blocks.get(RECORD, {}), [row for row in rows if row[0] != RECORD]


def digest(car_id, rows) -> str:
    """What the approval covers: the car, and every setting with its value."""
    text = car_id + ''.join(f'\n{node}.{key}={value!r}' for node, key, value, _ in sorted(rows, key=lambda r: r[:2]))
    return hashlib.sha256(text.encode()).hexdigest()


def _when(record, key):
    try:
        when = datetime.fromisoformat(str(record.get(key)))
    except ValueError:
        return None
    return when if when.tzinfo is not None else None


def current(car_id: str) -> dict:
    """{node: {key: value}} the car uses without any venue file, for the keys a venue may set or must know."""
    from . import layers
    out = {}
    for config, nodes in BOUNDS.items():
        for node, keys in nodes.items():
            values = layers.effective_config(config, node, car_id)
            out[node] = {key: values.get(key) for key in (*keys, *READ_ONLY.get(node, ()))}
    return out


def problems(path: Path, car_id: str, *, now: datetime | None = None, approved: bool = True,
             today: dict | None = None) -> list[str]:
    """Every reason not to drive on this file; empty when it is fine."""
    now = now or datetime.now(timezone.utc)
    record, rows = read(path)
    today = today or current(car_id)
    out = []
    if record.get('car') != car_id:
        out.append(f"it is for car {record.get('car')!r} and this is {car_id!r}")
    measured = _when(record, 'measured_at')
    if measured is None:
        out.append('it does not say when it was measured')
    elif now - measured > VALID_FOR:
        out.append(f'it was measured {(now - measured).total_seconds() / 3600:.0f} h ago, and floors change: '
                   f'it counts for {VALID_FOR.total_seconds() / 3600:.0f} h')
    elif measured - now > timedelta(minutes=10):
        out.append("its measurement time is in the future: check this computer's clock")
    if approved:
        if not str(record.get('approved_by') or '').strip() or _when(record, 'approved_at') is None:
            out.append('nobody has approved it')
        elif record.get('digest') != digest(car_id, rows):
            out.append('it was changed after it was approved')
    if not rows:
        out.append('it sets nothing')
    values = {}
    for node, key, value, why in rows:
        label = f'{node}.{key}'
        bounds = BOUNDS.get(CONFIG_OF.get(node), {}).get(node, {}).get(key)
        if bounds is None:
            out.append(f'{label} is not a setting a venue may change')
            continue
        if type(value) not in (int, float) or not math.isfinite(value):
            out.append(f'{label} must be a number, not {value!r}')
            continue
        values[label] = value
        low, high, way = bounds
        now_uses = today[node][key]
        if not low <= value <= high:
            out.append(f'{label} = {value} is outside {low} to {high}')
        if way == 'lower' and value > now_uses:
            out.append(f"{label} = {value} is above the car's own {now_uses}, and may only be lowered")
        if way == 'higher' and value < now_uses:
            out.append(f"{label} = {value} is below the car's own {now_uses}, and may only be raised")
        if not why:
            out.append(f'{label} has no # why: line above it')
    limit = values.get('gap_follow_node.max_lateral_accel')
    ceiling = values.get('gap_follow_node.adaptive_grip_ceiling', today['gap_follow_node']['adaptive_grip_ceiling'])
    if limit is not None and limit < ceiling:
        out.append(f'gap_follow_node.adaptive_grip_ceiling = {ceiling} would let the car climb past max_lateral_accel '
                   f'= {limit}')
    return out


def overlay(config_name: str, car_id: str) -> list[str]:
    """The active venue file as the last layer for ``config_name``: a list with its path, or an empty one."""
    if config_name not in BOUNDS:
        return []
    path = active_path(car_id)
    if path is None:
        return []
    wrong = problems(path, car_id)
    if wrong:
        raise VenueError(f"Today's venue settings ({path}) cannot be used: {'; '.join(wrong)}. Run 'ros2 run racerbot_car "
                         "venue off' to race on the car's own settings, or run the venue tuner again. Refusing to start.")
    return [str(path.resolve())]


def active_keys(config_name: str, car_id: str) -> set:
    """The parameters of ``config_name`` the active venue file sets. Launch arguments must not override these."""
    return {key for path in overlay(config_name, car_id) for node, key, _, _ in read(Path(path))[1]
            if CONFIG_OF[node] == config_name}


# --- writing -----------------------------------------------------------------------------------

def _clean(text) -> str:
    """One comment line: a stray newline must not end a comment and start a setting."""
    return ' '.join(str(text).split())


def _number(value) -> str:
    text = f'{float(value):.4f}'.rstrip('0')
    return text + '0' if text.endswith('.') else text


def render(car_id, venue, settings, readings, *, measured_at, report='', approved_by='', approved_at='', today=None):
    """The YAML text. ``settings`` rows are (node, key, value, why); ``readings`` is {name: (value, low, high, unit)}."""
    today = today or {}
    rows = [(node, key, float(_number(value)), _clean(why)) for node, key, value, why in settings]
    lines = [f'# Driver settings for car {car_id} at {_clean(venue)}, measured by the venue tuner (docs/venue-tuner.md).',
             "# A draft until a person approves it: 'ros2 run racerbot_car venue approve'. Do not edit an approved file:",
             '# it would be refused. The settings come first; what was measured is in venue_record at the end.', '']
    for node in [n for n in CONFIG_OF if any(r[0] == n for r in rows)]:
        lines += [f'{node}:', '  ros__parameters:']
        for _, key, value, why in [r for r in rows if r[0] == node]:
            was = today.get(node, {}).get(key)
            lines += [f'    # why: {why}' + (f' (was {was})' if was is not None else ''), f'    {key}: {_number(value)}']
        lines.append('')
    record = dict(car=car_id, venue=_clean(venue), measured_at=measured_at.isoformat(timespec='seconds'),
                  approved_by=_clean(approved_by), approved_at=approved_at,
                  digest=digest(car_id, rows) if approved_by else '', report=str(report))
    lines += [f'{RECORD}:', '  ros__parameters:']
    lines += [f'    {k}: {yaml.safe_dump(v, default_style=chr(34), width=10 ** 6).strip()}' for k, v in record.items()]
    if readings:
        lines.append('    # measured: [value, lowest and highest it could be]')
        lines.append('    measured:')
        for name, (value, low, high, unit) in readings.items():
            numbers = ', '.join(_number(v) for v in (value, low, high))
            lines.append(f'      {name}: [{numbers}]' + (f'  # {unit}' if unit else ''))
    return '\n'.join(lines) + '\n'


def write_draft(car_id, venue, settings, readings, *, measured_at=None, report='', today=None) -> Path:
    """Write a draft for a person to look at. Refuses one that could not be approved, so a bad fit is found here."""
    measured_at = measured_at or datetime.now(timezone.utc)
    today = today or current(car_id)
    text = render(car_id, venue, settings, readings, measured_at=measured_at, report=report, today=today)
    slug = re.sub(r'[^a-z0-9]+', '-', str(venue).lower()).strip('-')[:40] or 'venue'
    path = directory(car_id) / 'drafts' / f'{measured_at.astimezone(timezone.utc):%Y%m%d-%H%M%S}-{slug}.yaml'
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(text, encoding='utf-8')
    wrong = problems(temporary, car_id, now=measured_at, approved=False, today=today)
    if wrong:
        temporary.unlink()
        raise VenueError(f"these settings cannot be used: {'; '.join(wrong)}")
    temporary.replace(path)
    return path


def approve(path: Path, car_id: str, by: str, *, now=None) -> Path:
    """Make a draft the active file. The previous one, if any, is kept in history/."""
    now = now or datetime.now(timezone.utc)
    if not _clean(by):
        raise VenueError('an approval needs a name')
    wrong = problems(path, car_id, now=now, approved=False)
    if wrong:
        raise VenueError(f"{path} cannot be approved: {'; '.join(wrong)}")
    record, rows = read(path)
    text = Path(path).read_text(encoding='utf-8')
    for key, value in (('approved_by', _clean(by)), ('approved_at', now.isoformat(timespec='seconds')),
                       ('digest', digest(car_id, rows))):
        quoted = yaml.safe_dump(value, default_style='"', width=10 ** 6).strip()
        text, count = re.subn(rf'(?m)^    {key}:.*$', lambda _: f'    {key}: {quoted}', text)
        if count != 1:
            raise VenueError(f'{path} has no {key} line in {RECORD}: run the tuner again')
    active = directory(car_id) / 'active.yaml'
    active.parent.mkdir(parents=True, exist_ok=True)
    temporary = active.with_suffix('.tmp')
    temporary.write_text(text, encoding='utf-8')
    wrong = problems(temporary, car_id, now=now)
    if wrong:
        temporary.unlink()
        raise VenueError(f"{path} cannot be approved: {'; '.join(wrong)}")
    off(car_id, now=now)
    temporary.replace(active)
    return active


def off(car_id: str, *, now=None) -> Path | None:
    """Back to the car's own settings. The file moves to history/; None when there was none."""
    path = active_path(car_id)
    if path is None:
        return None
    now = now or datetime.now(timezone.utc)
    kept = path.parent / 'history' / f'{now.astimezone(timezone.utc):%Y%m%d-%H%M%S-%f}.yaml'
    kept.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(path), str(kept))
    return kept


# --- the command -------------------------------------------------------------------------------

def table(path: Path, car_id: str) -> str:
    """A file as an operator reads it: every setting with the car's own value and the reason, then the measurements."""
    record, rows = read(path)
    today = current(car_id)
    out = [f"{record.get('venue')}, car {record.get('car')}, measured {record.get('measured_at')}"]
    if record.get('approved_by'):
        out.append(f"approved by {record['approved_by']} at {record.get('approved_at')}")
    out.append('')
    for node, key, value, why in rows:
        own = today.get(node, {}).get(key)
        out += [f'  {node}.{key}: {own} -> {value}', '      ' + re.sub(r' \(was [^()]*\)$', '', why)]
    out += ['', '  measured (value, lowest, highest):']
    for name, numbers in record.items():
        if name.startswith('measured.'):
            out.append(f"  {name.partition('.')[2]:<22}" + '  '.join(f'{v:7.3f}' for v in numbers))
    return '\n'.join(out)


def main(argv=None, *, ask=input, out=None) -> int:
    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog='venue', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', nargs='?', default='status', choices=('status', 'show', 'approve', 'off', 'list'))
    parser.add_argument('file', nargs='?', type=Path, help='a draft (default: the newest)')
    args = parser.parse_args(argv)

    def say(text):
        print(text, file=out)

    try:
        car_id = paths.current_car_id()
        if args.action == 'off':
            kept = off(car_id)
            say(f"Car {car_id} races on its own settings from the next launch." if kept is None else
                f"Venue settings are off. Car {car_id} races on its own settings from the next launch (kept in {kept}).")
            return 0
        if args.action == 'list':
            for path in drafts(car_id):
                say(str(path))
            return 0
        if args.action == 'status':
            path = active_path(car_id)
            if path is None:
                say(f'No venue settings: car {car_id} races on its own.')
                return 0
            say(table(path, car_id))
            wrong = problems(path, car_id)
            if wrong:
                say(f"\nNOT USABLE, launches will refuse: {'; '.join(wrong)}.\nRun 'ros2 run racerbot_car venue off'.")
            return 1 if wrong else 0
        path = args.file or next(iter(drafts(car_id)), None)
        if path is None:
            say(f'No draft for car {car_id}: run the venue tuner first.')
            return 1
        say(table(path, car_id))
        wrong = problems(path, car_id, approved=False)
        if wrong:
            say(f"\nCannot be used: {'; '.join(wrong)}.")
            return 1
        if args.action == 'show':
            return 0
        by = ask('\nYour name: ').strip()
        if ask(f'Type {car_id} to race on these settings from the next launch: ').strip() != car_id or not by:
            say('Not approved, nothing changed.')
            return 1
        approve(path, car_id, by)
        say("Approved. Rebuild any racing line before racing it. 'ros2 run racerbot_car venue off' goes back.")
        return 0
    except (VenueError, RuntimeError, OSError, ValueError) as exc:
        say(str(exc))
        return 2
    except (EOFError, KeyboardInterrupt):
        say('\nNot approved, nothing changed.')
        return 1


if __name__ == '__main__':
    sys.exit(main())
