"""One tick of Neural Racer driving by itself: sensors in, one steering angle and one speed out. No ROS.

The node, the simulator's referee and the Jetson benchmark all call `Driver.tick`, so what is tested is what drives.

What stops the car: no LiDAR, no speed at all, or a broken number. Everything else that goes missing, the map and the
position included, only turns its input off, and the network drives on with what is left.
"""
import math
from dataclasses import dataclass, replace

import numpy as np

from neural_racer.driver import guard, inputs, ramps
from neural_racer.driver.network import Network
from neural_racer.driver.others import Finder

AGREE_M = 0.30                                  # m a beam may differ from the map before it counts as a mismatch
MISMATCH = 0.25                                 # share of beams that see through a mapped wall before the map is dropped
MAP_TICKS = 8                                   # ticks in a row it takes to drop the map; four times as many to take it back


@dataclass(frozen=True)
class DriverConfig:
    guard: guard.GuardConfig
    time_trial: bool = False                    # nothing may assume that another car exists
    range_min: float = 0.05
    range_max: float = 30.0


@dataclass(frozen=True)
class Decision:
    steering: float
    speed: float
    stop: str | None = None                     # the reason the car is stopped
    held_by: str = 'network'
    missing: tuple = ()                         # groups the network drove without
    map_ok: bool = False
    asked: tuple = (0.0, 0.0)                   # what the network wanted before the guard
    s: float | None = None                      # m along the lap


class Driver:
    def __init__(self, network: Network, cfg: DriverConfig, view=None, line=None, table=None):
        problem = cfg.guard.problem()
        if problem:
            raise ValueError(problem)
        if line is not None and view is None:
            raise ValueError('a racing line needs its map')
        self.net, self.cfg, self.view, self.line, self.table = network, cfg, view, line, table
        if view is not None and line is not None:
            view.prepare(line.xy)
        self.finder = None if view is None or cfg.time_trial else Finder(view)
        self.clock = 0.0
        self.memory = inputs.Memory()
        self.prev = (0.0, 0.0)
        self.bad_map = MAP_TICKS                                         # the map has to earn its first use too
        self.good_map = 0

    def reset(self):
        """After a stop: the past no longer describes the car."""
        self.memory.reset()
        self.prev = (0.0, 0.0)

    def _stop(self, why: str) -> Decision:
        self.reset()
        return Decision(0.0, 0.0, why, 'stop')

    def tick(self, ranges, angles, scalars: dict, pose=None, cars=None, dt: float = inputs.TICK, floor=None, depth=None,
             colour=None) -> Decision:
        """scalars: SI values by inputs.NOW name; leave out what is missing or old. pose: (x, y, yaw) of the rear axle.
        cars: from another tracker, as inputs.CARS dicts; None uses the driver's own, which needs the map."""
        self.clock += dt
        try:
            binned, seen = inputs.bin_scan(ranges, angles, self.cfg.range_min, self.cfg.range_max)
        except inputs.InputError as e:
            return self._stop(str(e))
        if seen.mean() < 0.5:
            return self._stop('no LiDAR')
        speed = scalars.get('speed')
        if speed is None:
            speed = scalars.get('fused_speed')
        if speed is None or not math.isfinite(speed):
            return self._stop('no wheel speed')
        g = self.cfg.guard
        values = {k: v for k, v in scalars.items() if v is not None and math.isfinite(v)}
        values.update(prev_steer=self.prev[0], prev_speed=self.prev[1], v_cap=g.max_speed, steer_limit=g.steer_limit,
                      cars_possible=0.0 if self.cfg.time_trial else 1.0)
        signals = inputs.Signals(binned, seen, values, floor=floor, cars=None if self.cfg.time_trial else cars, depth=depth,
                                 colour=colour)
        near = s0 = floor_beams = None
        if pose is not None and self.view is not None and all(math.isfinite(v) for v in pose):
            expected, ground, nose = self.view.expected(*pose, g)
            if self._map_agrees(expected, binned, seen, abs(nose) > 0.02):
                signals.map_ranges = expected
                clear = seen
                if ground is not None:
                    on_floor = ramps.is_floor(binned, seen, ground)
                    signals.floor, clear = on_floor.astype(np.float32), seen * ~on_floor
                    floor_beams = ground
                if self.finder is not None and cars is None:
                    signals.cars = self.finder.look(self.clock, pose, binned, clear, expected, g.laser_x)
                if self.line is not None:
                    signals.line, s0 = self.line.ahead(*pose)
                    near = self.line.near(*pose, s0, g.look)
                    if self.table is not None:
                        signals.practised_speed, signals.corner_points = self.table.ahead(s0)
        if signals.map_ranges is None:
            for name in ('lap_sin', 'lap_cos', 'pose_age', 'pose_sigma'):
                values.pop(name, None)
        elif s0 is not None:
            a = 2 * math.pi * s0 / self.line.length
            values.update(lap_sin=math.sin(a), lap_cos=math.cos(a))
        try:
            o = inputs.build(self.memory, signals)
        except inputs.InputError as e:
            return self._stop(str(e))
        out = self.net.step(o)
        raw = np.asarray(ranges, dtype=np.float64)
        with np.errstate(invalid='ignore'):
            good = np.isfinite(raw) & (raw > self.cfg.range_min) & (raw < self.cfg.range_max)
        raw, at = np.where(good, raw, np.inf), np.asarray(angles, dtype=np.float64)
        if floor_beams is not None:
            k = np.clip((at + inputs.FOV / 2) / inputs.FOV * inputs.N_BINS, 0, inputs.N_BINS - 1).astype(int)
            floor_beams = ramps.is_floor(raw, good, floor_beams[k])
        v = guard.check(g, out.steering, out.speed, self.prev[0], speed, raw, good, at, dt, near, self.prev[1], floor_beams)
        if v.stop:
            return self._stop(v.stop)
        self.prev = (v.steering, v.speed)
        missing = tuple(n for n, i in inputs.FLAG_INDEX.items() if o['now'][i] == 0.0)
        return Decision(v.steering, v.speed, None, v.held_by, missing, signals.map_ranges is not None,
                        (out.steering, out.speed), s0)

    def _map_agrees(self, expected, binned, seen, tilted: bool = False) -> bool:
        """Whether the LiDAR fits the map from here. A beam that reads nearer may be a car or a person, and says nothing in
        a race; one that reads through a mapped wall can only mean a wrong place or a changed track. In a time trial
        nothing else should be on the course, so nearer beams count as well, at half the weight. On a ramp a small error in
        the tilt sends beams over the walls or under them, so the last answer stands there."""
        if tilted:
            return self.bad_map < MAP_TICKS
        use = (seen > 0) & (expected < inputs.R_MAX - 1.0)
        if use.sum() < inputs.N_BINS // 4:
            wrong = 0.0
        else:
            slack = AGREE_M + 0.05 * expected[use]
            far = (binned[use] - expected[use] > slack).mean()
            near = (expected[use] - binned[use] > slack).mean()
            wrong = far + (0.5 * near if self.cfg.time_trial else 0.0)
        if wrong > MISMATCH:
            self.bad_map, self.good_map = self.bad_map + 1, 0
        else:
            self.good_map += 1
            if self.bad_map < MAP_TICKS or self.good_map >= 4 * MAP_TICKS or not self.memory.scans:
                self.bad_map = 0
        return self.bad_map < MAP_TICKS

    def with_speed(self, max_speed: float) -> None:
        """Change the top speed without forgetting the past (practice steps it up between laps)."""
        g = replace(self.cfg.guard, max_speed=max_speed)
        if g.problem():
            raise ValueError(g.problem())
        self.cfg = replace(self.cfg, guard=g)
