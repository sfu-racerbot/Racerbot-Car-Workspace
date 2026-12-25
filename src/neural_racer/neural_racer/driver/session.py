"""A practice session: which top speed to drive at, when a lap counts, and what to change next. No ROS.

    1. top speed      three clean laps at 1.0 m/s, then at the next step, up to the speed asked for
    2. corners        the coach (practice.py) moves each corner's speed and its brake, turn-in and speed-up points

A lap that is not clean takes the top speed down a step in part 1, and puts the coach's last changes back in part 2.
Letting go of LB on the way round counts as one, because that is how a person stops a car that has hit something. A step that
goes wrong twice is too fast for this course, and part 2 starts at the last step that worked. Two laps in a row that are not
clean at a speed that had worked end the session: the car drives on at that speed, and says so.
Race launches then allow no more than `clean_speed`, the fastest step with three clean laps in a row.
"""
import json
import math
import os
from pathlib import Path

import numpy as np

from neural_racer.driver.practice import Coach, inside, Table

STEPS = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0)     # m/s
CLEAN_LAPS = 3
HELD_MOST = 0.01                                # share of a lap's ticks the guard may have braked for something
FILE = 'neural_racer_practice.json'
UNDER_WAY = 1.0                                 # m into a lap from which a stop counts against it
HELD = ('brake', 'creep', 'stop')               # 'grip' and 'cap' are limits doing their job, not trouble


class Session:
    def __init__(self, table: Table, max_speed: float, model: str, car: str, floor_digest: str = '', points: bool = True,
                 start_speed: float = STEPS[0]):
        self.table, self.max_speed = table, float(max_speed)
        self.model, self.car, self.floor_digest = model, car, floor_digest
        self.steps = [v for v in STEPS if v < max_speed - 1e-9] + [float(max_speed)]
        self.k = max([i for i, v in enumerate(self.steps) if v <= start_speed + 1e-9], default=0)
        self.coach = Coach(table, points)
        self.phase, self.run, self.bad = 'speed', 0, 0
        self.failed = [0] * len(self.steps)     # laps not clean at each step
        self.clean_speed = 0.0
        self.laps = []                          # {time, clean, speed, why}
        self.finished = None                    # why the session ended
        self._new_lap(None)

    @property
    def speed(self) -> float:
        return self.steps[self.k]

    def _new_lap(self, t):
        self.t0, self.held, self.ticks, self.trouble, self.trouble_at = t, 0, 0, None, None
        self.splits = np.zeros(len(self.table.corners))
        self.last_s, self.last_t, self.covered = None, t, 0.0

    def interrupted(self, t: float) -> str | None:
        """The car was stopped at time t, by LB or by itself. In the middle of a lap that means something went wrong there, and
        only the person knows what: the lap counts as not clean, its changes go back, and the next one starts afresh."""
        line = None
        if self.t0 is not None and self.covered > UNDER_WAY:
            self.trouble = self.trouble or 'stopped on the way'
            line = self._finish(t)
        self._new_lap(None)
        return line

    def tick(self, t: float, s: float | None, held_by: str, stopped: bool = False) -> str | None:
        """One driven tick at time t (s), s metres round the lap (None without a position). Returns a line when a lap ends."""
        if s is None:
            self._new_lap(None)
            return None
        L = self.table.length
        if self.last_s is None:
            self.last_s, self.last_t = s, t
            if self.t0 is None:
                self.t0 = math.nan              # the first lap starts at the line, not here
            return None
        step = (s - self.last_s + L / 2) % L - L / 2
        crossed = step > 0 and s < self.last_s
        self.ticks += 1
        self.covered += step
        if held_by in HELD or stopped:
            self.held += 1
            if self.trouble_at is None:
                self.trouble_at = s
        if stopped:
            self.trouble = 'emergency stop'
        for k, c in enumerate(self.table.corners):
            if inside(np.array([s]), c.start, c.end, L)[0]:
                self.splits[k] += t - self.last_t
                break
        self.last_s, self.last_t = s, t
        if not crossed:
            return None
        whole = not math.isnan(self.t0) and self.covered > 0.9 * L
        line = self._finish(t) if whole else None
        self._new_lap(t)
        self.last_s = s
        return line

    def _finish(self, t):
        why = self.trouble
        if why is None and self.held > HELD_MOST * self.ticks:
            why = f'braked for something {100 * self.held / self.ticks:.0f}% of the lap'
        clean, lap_s = why is None, 0.0 if math.isnan(self.t0) else t - self.t0
        self.laps.append({'time': round(lap_s, 3), 'clean': clean, 'speed': self.speed, 'why': why or '', 'phase': self.phase})
        said = f'lap {len(self.laps)}: {lap_s:.2f} s at up to {self.speed:.1f} m/s, ' + ('clean' if clean else f'not clean ({why})')
        if self.finished:
            return said
        if self.phase == 'corners':
            self.coach.lap(self.splits, clean, self.trouble_at)
        self.bad = 0 if clean else self.bad + 1
        self.run = self.run + 1 if clean else 0
        if self.run >= CLEAN_LAPS:
            self.clean_speed = max(self.clean_speed, self.speed)
        proven = max([i for i, v in enumerate(self.steps) if v <= self.clean_speed + 1e-9], default=0)
        self.failed[self.k] += not clean
        if self.phase == 'speed' and self.clean_speed > 0.0 and (self.bad >= 2 or self.failed[self.k] >= 2):
            self.k, self.run, self.bad, self.phase = proven, 0, 0, 'corners'        # fast enough: now the corners, at a speed that works
            said += f'. {self.speed:.1f} m/s is as fast as it stays clean here'
        elif self.bad >= 2:
            self.finished, self.k = 'two laps in a row were not clean', proven
            return f'{said}. Practice is over: {self.finished}'
        if self.phase == 'speed':
            if not clean:
                self.k = max(self.k - 1, 0)
            elif self.run >= CLEAN_LAPS:
                self.run = 0
                if self.k + 1 < len(self.steps):
                    self.k += 1
                    return f'{said}. Next: {self.speed:.1f} m/s'
                self.phase = 'corners'
        if self.phase == 'corners' and not self.coach.plan_next():
            self.finished = 'no corner got any quicker'
            return f'{said}. Practice is done: {self.finished}'
        return said

    # --- the file -------------------------------------------------------------------------------------------------------

    def as_dict(self) -> dict:
        return {'version': 1, 'car': self.car, 'model': self.model, 'floor': self.floor_digest, 'clean_speed': self.clean_speed,
                'finished': self.finished, 'laps': self.laps, 'table': self.table.as_dict()}

    def write(self, folder) -> Path:
        path = Path(folder) / FILE
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.as_dict(), indent=1) + '\n', encoding='utf-8')
        os.replace(tmp, path)
        return path


def read(folder) -> dict:
    """The practice file of a run or a save. ValueError when it cannot be used."""
    path = Path(folder) / FILE
    try:
        d = json.loads(path.read_text(encoding='utf-8'))
        table = Table.from_dict(d['table'])
        speed = float(d['clean_speed'])
        if d['version'] != 1 or not 0.0 <= speed <= STEPS[-1]:
            raise ValueError('it is from another version')
        return {**d, 'table': table, 'clean_speed': speed}
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f'{path} cannot be used: {exc}') from exc
