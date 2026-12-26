"""One description of a ramp, shared by the simulators, the course map and the drivers. No ROS.

A ramp is a straight up-slope, an optional flat top and a down-slope, laid across the whole track:

            ______________
          /|              |\\
         / |              | \\            height
    ____/__|______________|__\\_____
        <up>  <-- top -->  <down>        horizontal lengths, along `yaw`

`x, y` is the middle of the foot of the up-slope and `yaw` the direction that climbs it, both in the map
frame. The car may drive it either way. Lengths are horizontal, so slope = height / up: a ramp 1.2 m
long and 18 cm high is a 15 % slope (8.5 deg).

Signs used everywhere in this package: `nose_up` is positive when the nose points up, `left_up` when the
left side is up, both in radians. (REP-103's pitch, a rotation about +y, is -nose_up; its roll is left_up.)
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import yaml

# ICRA 2026's rules asked for walls of at least 30 cm on the bridge.
DEFAULT_WALL_HEIGHT = 0.30
MAX_SLOPE = 0.60          # steeper than any ramp a car like this climbs; a typing error, not a ramp


@dataclass(frozen=True)
class Ramp:
    x: float
    y: float
    yaw: float
    up: float
    top: float
    down: float
    height: float
    width: float
    name: str = 'ramp'

    def __post_init__(self):
        for f in fields(self):
            if f.name == 'name':
                continue
            if not math.isfinite(float(getattr(self, f.name))):
                raise ValueError(f'ramp {self.name!r}: {f.name} must be finite')
        for key in ('up', 'down', 'height', 'width'):
            if not getattr(self, key) > 0.0:
                raise ValueError(f'ramp {self.name!r}: {key} must be > 0')
        if self.top < 0.0:
            raise ValueError(f'ramp {self.name!r}: top must be >= 0')
        if max(self.up_slope, self.down_slope) > MAX_SLOPE:
            raise ValueError(f'ramp {self.name!r}: a slope of {max(self.up_slope, self.down_slope):.0%} is steeper '
                             f'than {MAX_SLOPE:.0%}; lengths and height are in metres')

    @property
    def length(self) -> float:
        return self.up + self.top + self.down

    @property
    def up_slope(self) -> float:
        return self.height / self.up

    @property
    def down_slope(self) -> float:
        return self.height / self.down

    def local(self, x, y):
        """(u, v): metres along the climb from the foot, and to its left."""
        dx, dy = np.asarray(x, dtype=float) - self.x, np.asarray(y, dtype=float) - self.y
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return c * dx + s * dy, -s * dx + c * dy

    def profile(self, u):
        """Height at `u` metres from the foot; 0 off either end."""
        u = np.asarray(u, dtype=float)
        rise = u * self.up_slope
        fall = (self.length - u) * self.down_slope
        return np.clip(np.minimum(np.minimum(rise, fall), self.height), 0.0, None)

    def slope_at(self, u):
        """dz/du at `u`: +up_slope climbing, 0 on the top and off the ramp, -down_slope coming down."""
        u = np.asarray(u, dtype=float)
        return np.where((u > 0) & (u < self.up), self.up_slope,
                        np.where((u > self.up + self.top) & (u < self.length), -self.down_slope, 0.0))


def heights(ramps, x, y):
    """Ground height at map points; overlapping ramps take the higher."""
    x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    out = np.zeros(x.shape)
    for r in ramps:
        u, v = r.local(x, y)
        out = np.maximum(out, np.where(np.abs(v) <= r.width / 2, r.profile(u), 0.0))
    return out


def as_array(ramps) -> np.ndarray:
    """(R, 9) for the compiled ray caster: x, y, cos, sin, up, top, down, height, half width."""
    return np.array([[r.x, r.y, math.cos(r.yaw), math.sin(r.yaw), r.up, r.top, r.down, r.height, r.width / 2]
                     for r in ramps], dtype=float).reshape(-1, 9)


# --- the course map's ramp file: <map name>_ramps.yaml beside <map name>.yaml ------------------------------

_KEYS = {'name', 'x', 'y', 'yaw_deg', 'up', 'top', 'down', 'height', 'width'}


def load_ramps(path) -> list:
    """Ramps from a course's <map>_ramps.yaml. A missing or malformed key raises: a ramp the drivers
    silently don't know about is worse than one they refuse to start with."""
    data = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(data, dict) or not isinstance(data.get('ramps', []), list):
        raise ValueError(f'{path}: expected a mapping with a "ramps" list')
    out = []
    for i, entry in enumerate(data.get('ramps') or []):
        if not isinstance(entry, dict):
            raise ValueError(f'{path}: ramp {i} is not a mapping')
        unknown, missing = set(entry) - _KEYS, _KEYS - {'name', 'top'} - set(entry)
        if unknown or missing:
            raise ValueError(f'{path}: ramp {i}: missing {sorted(missing)}, unknown {sorted(unknown)}')
        values = {k: float(v) for k, v in entry.items() if k not in ('name', 'yaw_deg')}
        out.append(Ramp(yaw=math.radians(float(entry['yaw_deg'])), name=str(entry.get('name', f'ramp {i + 1}')),
                        **{'top': 0.0, **values}))
    return out


def save_ramps(path, ramps) -> None:
    rows = []
    for r in ramps:
        row = {k: (v if k == 'name' else round(float(v), 4)) for k, v in asdict(r).items() if k != 'yaw'}
        row['yaw_deg'] = round(math.degrees(r.yaw), 3)
        rows.append(row)
    Path(path).write_text(yaml.safe_dump({'ramps': rows}, sort_keys=False))


def ramps_file(map_yaml) -> Path:
    """The ramp file that belongs to a map: levels.yaml -> levels_ramps.yaml."""
    p = Path(map_yaml)
    stem = p.name[:-len('.yaml')] if p.name.endswith('.yaml') else p.name
    if stem.endswith('_map'):
        stem = stem[:-len('_map')]
    return p.with_name(f'{stem}_ramps.yaml')
