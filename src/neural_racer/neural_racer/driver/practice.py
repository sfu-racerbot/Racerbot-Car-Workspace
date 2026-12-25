"""What practice laps teach the car about one course. No ROS, and the network's weights never change.

A course is cut into its corners. For each one the table keeps how fast to take it and three points: where to brake,
where to turn in and where to speed up again. Practice starts from the planned line, changes one thing in each corner
per lap, and keeps a change only if the lap was clean and that corner, with the straight after it, got quicker. The
table goes to the network as an input (inputs.LINE, the `practised_*` rows), so the network still drives: it can leave
the table for another car or a slippery patch.
"""
import math
from dataclasses import asdict, dataclass, field

import numpy as np

from neural_racer.driver import inputs

BINS = 128                                      # places round the lap that the table is kept at
SPEED_STEP = 0.03                               # share of the corner's speed tried per lap
POINT_STEP = 0.10                               # m a point moves per lap
POINT_MOST = 0.60                               # m a point may end up from where the plan had it
SPEED_LEAST, SPEED_MOST = 0.70, 1.08            # of the planned speed. The line is planned at 85% of the measured grip: 1.08 is all of it
KNOBS = ('speed', 'brake', 'turn', 'go')
GAIN = 0.005                                    # a corner must get at least this share quicker for a change to stay


@dataclass
class Corner:
    start: float                                # m along the lap: the end of the corner before
    apex: float
    end: float                                  # m: where the next corner's braking starts, so the straight belongs to it
    speed: float = 1.0                          # times the planned speed
    brake: float = 0.0                          # m later (+) or earlier (-) than planned
    turn: float = 0.0
    go: float = 0.0                             # m earlier is negative
    best_s: float = math.inf                    # the quickest clean time from start to end
    tried: dict = field(default_factory=dict)   # knob -> direction that last helped, or 0 when neither did


class Table:
    """The practised course: what the network is shown, built from the planned line and the corners' settings."""

    def __init__(self, length: float, speed, curvature, brake_delay: float, steer_delay: float, brake: float,
                 corners: list | None = None):
        """speed, curvature: the planned line at BINS places evenly round the lap. Delays in s, brake in m/s^2."""
        self.length = float(length)
        self.speed, self.curvature = np.asarray(speed, dtype=float), np.asarray(curvature, dtype=float)
        if self.speed.shape != (BINS,) or self.curvature.shape != (BINS,) or not (
                np.isfinite(self.speed).all() and np.isfinite(self.curvature).all() and self.speed.min() > 0 and length > 0):
            raise ValueError(f'a table needs {BINS} finite speeds above zero and as many curvatures')
        self.brake_delay, self.steer_delay, self.brake = float(brake_delay), float(steer_delay), float(brake)
        self.s = np.arange(BINS) * self.length / BINS
        self.corners = find_corners(self.s, self.speed, self.length) if corners is None else corners
        self.refresh()

    @classmethod
    def from_line(cls, line, brake_delay, steer_delay, brake):
        s = np.arange(BINS) * line.length / BINS
        return cls(line.length, np.interp(s, line.s, line.table[:, 2]), np.interp(s, line.s, line.table[:, 3]),
                   brake_delay, steer_delay, brake)

    def refresh(self):
        """Work the rows out again after a corner changed."""
        owner = np.zeros(BINS, dtype=int)
        for k, c in enumerate(self.corners):
            owner[inside(self.s, c.start, c.end, self.length)] = k
        scale = np.array([c.speed for c in self.corners])[owner]
        shift = {n: np.array([getattr(c, n) for c in self.corners])[owner] for n in ('brake', 'turn', 'go')}
        v = _smooth(self.speed * scale)
        step = self.length / BINS
        change = (np.roll(v, -1) ** 2 - v ** 2) / (2 * step) / self.brake
        self.practised_speed = v
        # A command has to go out one delay before its place, and a later point sits further round the lap.
        go = self._shifted(np.clip(change, -1.0, 1.0), v * self.brake_delay - np.where(change < 0, shift['brake'], shift['go']))
        self.practised_go = _smooth(go, 1)
        self.practised_turn = self._shifted(self.curvature, v * self.steer_delay - shift['turn'])

    def _shifted(self, values, metres):
        return np.interp((self.s + metres) % self.length, np.append(self.s, self.length), np.append(values, values[0]))

    def ahead(self, s0: float):
        """(practised speed (LINE_POINTS,), corner points (2, LINE_POINTS)) from `s0` m along the lap."""
        at, s = (s0 + inputs.LINE_AT) % self.length, np.append(self.s, self.length)
        row = lambda v: np.interp(at, s, np.append(v, v[0]))                                # noqa: E731
        return row(self.practised_speed), np.stack([row(self.practised_go), row(self.practised_turn)])

    def as_dict(self) -> dict:
        corners = [{k: (None if v == math.inf else v) for k, v in asdict(c).items()} for c in self.corners]
        return {'length': self.length, 'speed': self.speed.tolist(), 'curvature': self.curvature.tolist(),
                'brake_delay': self.brake_delay, 'steer_delay': self.steer_delay, 'brake': self.brake, 'corners': corners}

    @classmethod
    def from_dict(cls, d: dict) -> 'Table':
        corners = [Corner(**{k: (math.inf if v is None else v) for k, v in c.items()}) for c in d['corners']]
        for c in corners:
            if not (SPEED_LEAST <= c.speed <= SPEED_MOST and all(abs(getattr(c, n)) <= POINT_MOST for n in KNOBS[1:])):
                raise ValueError('a corner is outside what practice may set')
        return cls(d['length'], d['speed'], d['curvature'], d['brake_delay'], d['steer_delay'], d['brake'], corners)


def inside(s, start, end, length):
    """Whether places `s` lie from start to end, going round the lap."""
    return (s - start) % length < (end - start) % length if (end - start) % length > 0 else np.ones_like(s, dtype=bool)


def _smooth(v, reach: int = 2):
    return sum(np.roll(v, k) for k in range(-reach, reach + 1)) / (2 * reach + 1)


def find_corners(s, speed, length, least: float = 2.0) -> list:
    """A corner is a low point of the planned speed. It runs from the fastest place before it to the fastest after."""
    v = _smooth(np.asarray(speed, dtype=float))
    n = len(v)
    low = [k for k in range(n) if v[k] <= v[k - 1] and v[k] < v[(k + 1) % n]]
    low.sort(key=lambda k: v[k])
    keep = []
    for k in low:                                                                           # the slowest first
        gap = lambda j: min((s[k] - s[j]) % length, (s[j] - s[k]) % length)                 # noqa: E731, B023
        if all(gap(j) >= least for j in keep):
            keep.append(k)
    keep.sort()
    if not keep:
        return [Corner(0.0, 0.0, 0.0)]
    peaks = []
    for a, b in zip(keep, keep[1:] + [keep[0] + n]):
        span = np.arange(a, b + 1) % n
        peaks.append(float(s[span[int(np.argmax(v[span]))]]))
    return [Corner(peaks[k - 1], float(s[k_low]), peaks[k]) for k, k_low in enumerate(keep)]


class Coach:
    """Runs practice: watches laps, and changes one knob per corner between them.

    Knobs: a corner's speed first, then its brake, turn-in and speed-up points. A lap with a wall touch, an emergency
    stop or more than 1% of ticks held back undoes everything the lap tried and takes 5% off the corner it happened in.
    """

    def __init__(self, table: Table, points: bool = True):
        self.table, self.knobs = table, KNOBS if points else KNOBS[:1]
        self.trial = {}                         # corner -> (knob, old value, direction)
        self.turn = 0
        self.clean_laps = 0
        self.log = []

    def lap(self, splits, clean: bool, trouble_at: float | None = None) -> str:
        """One finished lap: seconds in each corner's stretch, whether it was clean, and where it went wrong."""
        corners = self.table.corners
        if len(splits) != len(corners):
            raise ValueError(f'{len(splits)} times for {len(corners)} corners')
        kept = undone = 0
        for k, c in enumerate(corners):
            knob, old, way = self.trial.get(k, (None, None, 0))
            better = clean and math.isfinite(splits[k]) and splits[k] < c.best_s * (1 - GAIN if math.isfinite(c.best_s) else 1)
            if better:
                c.best_s = float(splits[k])
            if knob is None:
                continue
            if better:
                c.tried[knob] = way
                kept += 1
            else:
                setattr(c, knob, old)
                # Only a first try that failed is worth trying the other way round; after that this knob is settled.
                c.tried[knob] = -way if knob not in c.tried and knob != 'speed' else 0
                undone += 1
        self.trial = {}
        if not clean:
            self.clean_laps = 0
            if trouble_at is not None:
                for c in corners:
                    if bool(inside(np.array([trouble_at]), c.start, c.end, self.table.length)[0]):
                        c.speed = max(SPEED_LEAST, c.speed * 0.95)
                        c.tried['speed'] = 0
        else:
            self.clean_laps += 1
        self.table.refresh()
        text = f'{"clean" if clean else "not clean"}: kept {kept}, undid {undone}'
        self.log.append(text)
        return text

    def plan_next(self) -> bool:
        """Set up the next lap's trial. False when no corner has anything left to try."""
        busy = False
        for k, c in enumerate(self.table.corners):
            if len(self.table.corners) > 1 and (k + self.turn) % 2:                         # neighbours never change together
                busy = busy or self._next(c) is not None
                continue
            pick = self._next(c)
            if pick is None:
                continue
            knob, way = pick
            old = getattr(c, knob)
            new = (min(max(old * (1 + SPEED_STEP * way), SPEED_LEAST), SPEED_MOST) if knob == 'speed'
                   else min(max(old + POINT_STEP * way, -POINT_MOST), POINT_MOST))
            if new == old:
                c.tried[knob] = 0
                continue
            setattr(c, knob, new)
            self.trial[k] = (knob, old, way)
            busy = True
        self.turn += 1
        self.table.refresh()
        return busy

    def _next(self, c: Corner):
        first = {'speed': 1, 'brake': 1, 'turn': -1, 'go': -1}                              # brake later, turn and go earlier
        for knob in self.knobs:
            way = c.tried.get(knob, first[knob])
            if way:
                return knob, way
        return None
