"""Build and compare racing lines against the same final-waypoint limits."""

from dataclasses import dataclass
import argparse
import json
import math
from pathlib import Path

import numpy as np

from pure_pursuit import recorded_path
from pure_pursuit.min_time_line import (
    CarPhysics, body_floor_at, cone_clearance, footprint_clearance, lap_time, optimize_min_time,
    speed_floor_extra, speed_profile,
)
from pure_pursuit.occupancy_map import OccupancyMap
from pure_pursuit.racing_math import load_xy_csv
from pure_pursuit.raceline_optimizer import (
    optimize_minimum_curvature, refine_centerline, resample_closed_path,
    signed_curvature,
)


@dataclass(frozen=True)
class RaceLineConfig:
    physics: CarPhysics = CarPhysics()
    mode: str = 'fastest'
    spacing: float = 0.15
    optimize_spacing: float = 0.25
    wall_margin: float = 0.15
    cone_margin: float = 0.10
    emergency_stop_distance: float = 0.35
    body_floor: float = 0.08
    # Body floor near the steering limit (min_time_line.body_floor_at); None = body_floor.
    body_floor_tight: float | None = None
    half_width: float = 0.155
    laser_x: float = 0.26
    max_track_width: float = 6.0
    min_feature_wavelength: float = 1.5
    curvature_margin: float = 1.0
    max_deviation: float = 0.35
    # Where the minimum-time optimizer starts; the fastest result that passes is kept (_min_time_starts).
    min_time_starts: tuple = ('min_curvature', 'recorded', 'shortest')
    # Extra body room for planned speed: gain * max(v - from, 0) m (min_time_line.speed_floor_extra).
    speed_floor_gain: float = 0.0
    speed_floor_from: float = 3.0

    @classmethod
    def from_params(cls, values: dict):
        """Build from effective supervisor values plus the controller's stop distance.

        Use load_params() to combine those two effective node blocks. Required
        keys deliberately have no CarPhysics fallback from a different car.
        """
        physics_keys = {
            'max_steering_angle': 'profile_max_steering_angle',
            'wheelbase': 'profile_wheelbase', 'a_lat_left': 'profile_max_lateral_accel',
            'a_lat_right': 'profile_max_lateral_accel_right', 'a_accel': 'profile_max_accel',
            'a_brake': 'profile_max_brake', 'v_max': 'profile_max_speed',
            'v_min': 'profile_min_speed', 'linkage_gain': 'profile_steering_linkage_gain',
            'steering_rate': 'profile_steering_rate', 'steering_delay': 'profile_steering_delay',
            'speed_delay': 'profile_speed_delay',
        }
        config_keys = {
            'mode': 'race_line_mode', 'spacing': 'waypoint_spacing',
            'wall_margin': 'race_line_wall_margin', 'cone_margin': 'race_line_cone_margin',
            'body_floor': 'race_line_body_floor',
            'min_feature_wavelength': 'profile_min_feature_wavelength',
            'curvature_margin': 'profile_curvature_margin', 'max_deviation': 'profile_max_deviation',
            'emergency_stop_distance': 'emergency_stop_distance',
        }
        tight = values.get('race_line_body_floor_tight')   # optional: absent = constant floor
        return cls(physics=CarPhysics(**{k: values[v] for k, v in physics_keys.items()}),
                   body_floor_tight=None if tight is None else float(tight),
                   speed_floor_gain=float(values.get('race_line_speed_floor_gain', 0.0)),
                   speed_floor_from=float(values.get('race_line_speed_floor_from', 3.0)),
                   **{k: values[v] for k, v in config_keys.items()})

    def __post_init__(self):
        if self.mode not in ('fastest', 'recorded', 'min_curvature', 'min_time'):
            raise ValueError(f'unknown mode: {self.mode}')
        for name in ('spacing', 'optimize_spacing', 'half_width', 'max_track_width',
                     'min_feature_wavelength', 'curvature_margin'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be finite and positive')
        for name in ('wall_margin', 'cone_margin', 'emergency_stop_distance',
                     'body_floor', 'laser_x', 'max_deviation'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f'{name} must be finite and non-negative')
        if self.body_floor_tight is not None and not (
                math.isfinite(self.body_floor_tight) and self.body_floor_tight >= self.body_floor):
            raise ValueError('body_floor_tight must be finite and at least body_floor')


@dataclass(frozen=True)
class Candidate:
    source: str
    xy: np.ndarray | None
    speed: np.ndarray | None
    est_lap_s: float
    min_cone_m: float
    min_body_m: float
    max_curvature: float
    ok: bool
    reason: str


@dataclass(frozen=True)
class RaceLine:
    ok: bool
    source: str | None
    xy: np.ndarray | None
    speed: np.ndarray | None
    est_lap_s: float
    candidates: tuple
    reason: str


def check_line(field_at, xy, cfg: RaceLineConfig) -> tuple[bool, float, float, float, str]:
    """Check the given waypoints, including the closing station."""
    xy = np.asarray(xy, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 4 or not np.isfinite(xy).all():
        raise ValueError('need at least 4 finite xy points')
    if np.any(np.linalg.norm(np.roll(xy, -1, axis=0) - xy, axis=1) <= 0):
        raise ValueError('duplicate consecutive points')
    cone = float(np.min(cone_clearance(field_at, xy, laser_x=cfg.laser_x)))
    bodies = np.asarray(footprint_clearance(field_at, xy, half_width=cfg.half_width), dtype=float)
    floors = body_floor_at(xy, cfg.body_floor, cfg.body_floor_tight, cfg.physics.curvature_limit) \
        + speed_floor_extra(xy, cfg.physics, cfg.speed_floor_gain, cfg.speed_floor_from)
    # Judged station by station: the floor is higher near the steering limit. Reported as the
    # station with the least room over its own floor.
    worst = int(np.argmin(bodies - floors))
    body, body_limit = float(bodies.min()), float(floors[worst])
    body_at_worst = float(bodies[worst])
    curvature = float(np.max(np.abs(signed_curvature(xy))))
    limits = (('forward cone', cone, cfg.emergency_stop_distance + cfg.cone_margin, True),
              ('body', body_at_worst, body_limit, True),
              ('curvature', curvature, cfg.physics.curvature_limit + 0.02, False))
    failures = []
    for name, value, limit, minimum in limits:
        if not math.isfinite(value) or (value < limit if minimum else value > limit):
            failures.append(f'{name} {value:.4f}, limit {limit:.4f}, '
                            f'{"shortfall" if minimum else "excess"} '
                            f'{(limit - value if minimum else value - limit):.4f}')
    values = f'forward cone {cone:.4f} m, body {body:.4f} m, curvature {curvature:.4f}/m'
    return not failures, cone, body, curvature, '; '.join(failures) if failures else values


def _failed(source, reason):
    return Candidate(source, None, None, math.inf, math.nan, math.nan, math.nan, False, str(reason))


def _candidate(source, xy, field_at, cfg):
    ok, cone, body, curvature, reason = check_line(field_at, xy, cfg)
    speed = speed_profile(xy, cfg.physics)[0]
    return Candidate(source, xy, speed, lap_time(xy, cfg.physics), cone, body, curvature, ok, reason)


def _min_time_from(start_offsets, mc, field_at, cfg):
    """One minimum-time line from these start offsets on the minimum-curvature corridor.

    The optimizer checks its own stations (optimize_spacing); the line is judged again on the final,
    denser waypoints, where a clearance a few cm short can show. Each retry asks the optimizer for more
    room than the final check needs: cone margin +3 cm and both body floors +1 cm per retry. The judgement
    always uses the configured limits (2026-11-07: course 06b's line failed the final body check by 1.4 cm
    with no body headroom on retry).
    """
    tight = cfg.body_floor_tight if cfg.body_floor_tight is not None else cfg.body_floor
    for run in range(5):
        result = optimize_min_time(
            mc['line'], mc['remaining_left'], mc['remaining_right'], cfg.physics, field_at,
            start=start_offsets, half_width=cfg.half_width, wall_margin=cfg.wall_margin,
            emergency_stop_distance=cfg.emergency_stop_distance,
            cone_margin=cfg.cone_margin + 0.03 * run, body_floor=cfg.body_floor + 0.01 * run,
            body_floor_tight=tight + 0.01 * run,
            laser_x=cfg.laser_x, speed_floor_gain=cfg.speed_floor_gain, speed_floor_from=cfg.speed_floor_from)
        candidate = _candidate('min_time', resample_closed_path(result.xy, cfg.spacing), field_at, cfg)
        if candidate.ok:
            break
    return candidate


def _min_time_starts(mc, prepared, field_at, cfg):
    """(name, offsets) the minimum-time optimizer starts from.

    Its solver is local: started from the minimum-curvature line alone it stays near that line, which
    swings wide round every corner. On the 6 Nov course 06a that line was 35.0 m against the 31.6 m
    gap_follow drove, and the planner's own model rated gap_follow's path faster (10.53 s against 10.58 s);
    started there it found a line that keeps every limit at 10.15 s (2026-11-09). So it also starts from
    the recorded lap (the mapping laps' own path) and from the shortest line the steering allows, found by
    the same optimizer with grip that never binds, and keeps whichever finishes fastest.
    """
    for name in _start_names(prepared, cfg):
        yield name, _start_offsets(name, mc, prepared, field_at, cfg)


def _start_names(prepared, cfg):
    return [name for name in cfg.min_time_starts
            if name in ('min_curvature', 'shortest') or (name == 'recorded' and prepared is not None)]


def _start_offsets(name, mc, prepared, field_at, cfg):
    from dataclasses import replace
    from pure_pursuit.min_time_line import offsets_of
    center = np.asarray(mc['line'], dtype=float)
    if name == 'min_curvature':
        return np.zeros(len(center))
    if name == 'recorded':
        return offsets_of(center, prepared.xy)
    loose = replace(cfg.physics, a_lat_left=SHORTEST_GRIP, a_lat_right=SHORTEST_GRIP)
    short = optimize_min_time(
        center, mc['remaining_left'], mc['remaining_right'], loose, field_at,
        half_width=cfg.half_width, wall_margin=cfg.wall_margin,
        emergency_stop_distance=cfg.emergency_stop_distance, cone_margin=cfg.cone_margin,
        body_floor=cfg.body_floor, body_floor_tight=cfg.body_floor_tight, laser_x=cfg.laser_x)
    return offsets_of(center, short.xy)


# What each forked start worker reads: the corridor, field and config are closures and arrays that need not
# be pickled when the worker is a fork of this process (_start_results).
_FORK_INPUTS = None


def _start_in_worker(name):
    mc, prepared, field_at, cfg = _FORK_INPUTS
    return _min_time_from(_start_offsets(name, mc, prepared, field_at, cfg), mc, field_at, cfg)


def _start_results(names, mc, prepared, field_at, cfg):
    """[(name, candidate)] in `names` order. The starts are independent, so each runs in its own forked
    process when there is more than one and the platform can fork (the builder always runs as its own
    CLI process, never inside a ROS node, so there are no DDS threads to fork). Each start computes
    exactly what it would in turn; anything going wrong with the workers falls back to running them here.
    """
    import multiprocessing
    import os
    global _FORK_INPUTS
    workers = min(len(names), os.cpu_count() or 1)
    if workers > 1 and 'fork' in multiprocessing.get_all_start_methods():
        _FORK_INPUTS = (mc, prepared, field_at, cfg)
        try:
            with multiprocessing.get_context('fork').Pool(workers) as pool:
                return list(zip(names, pool.map(_start_in_worker, names)))
        except (OSError, multiprocessing.ProcessError):
            pass
        finally:
            _FORK_INPUTS = None
    return [(name, _min_time_from(_start_offsets(name, mc, prepared, field_at, cfg), mc, field_at, cfg))
            for name in names]


# Lateral grip for the 'shortest' start, m/s^2: far above any car's, so only length, the steering
# limit and the clearances shape that line.
SHORTEST_GRIP = 50.0


def _best_min_time(mc, prepared, field_at, cfg):
    """The fastest minimum-time line over every start that passes the final checks; else the first tried."""
    best, best_name = None, None
    tried = []
    for name, candidate in _start_results(_start_names(prepared, cfg), mc, prepared, field_at, cfg):
        tried.append(f'{name} {candidate.est_lap_s:.3f} s{"" if candidate.ok else " (failed)"}')
        if best is None or (candidate.ok and (not best.ok or candidate.est_lap_s < best.est_lap_s)):
            best, best_name = candidate, name
    if best is None:
        raise ValueError('no minimum-time start available')
    return Candidate(best.source, best.xy, best.speed, best.est_lap_s, best.min_cone_m, best.min_body_m,
                     best.max_curvature, best.ok,
                     f'{best.reason}; start {best_name} of: {", ".join(tried)}')


def build_race_line(grid: OccupancyMap, seed_xy, cfg: RaceLineConfig) -> RaceLine:
    field = grid.clearance_field()

    def field_at(x, y):
        return grid.clearance_at(x, y, field)

    prepared = None
    candidates = []
    try:
        prepared = recorded_path.prepare(
            seed_xy, spacing=cfg.spacing, max_steering_angle=cfg.physics.max_steering_angle,
            wheelbase=cfg.physics.wheelbase, min_feature_wavelength=cfg.min_feature_wavelength,
            curvature_margin=cfg.curvature_margin, max_deviation=cfg.max_deviation,
            clearance_fn=field_at, required_clearance=cfg.half_width + cfg.body_floor)
        candidates.append(_candidate('recorded', prepared.xy, field_at, cfg))
    except Exception as exc:
        candidates.append(_failed('recorded', exc))

    mc = None
    corridor_error = None
    try:
        center, left, right = refine_centerline(
            grid, prepared.xy if prepared is not None else seed_xy,
            cfg.optimize_spacing, cfg.max_track_width)
        width = np.asarray(left) + np.asarray(right)
        needed = 2 * (cfg.half_width + cfg.wall_margin)
        if np.any(width < needed):
            raise ValueError(f'corridor too narrow: {width.min():.3f} m, needs {needed:.3f} m')
        mc = optimize_minimum_curvature(
            center, left, right, vehicle_half_width=cfg.half_width,
            safety_margin=cfg.wall_margin, spacing=cfg.optimize_spacing)
        candidates.append(_candidate('min_curvature', resample_closed_path(mc['line'], cfg.spacing),
                                     field_at, cfg))
    except Exception as exc:
        corridor_error = str(exc)
        candidates.append(_failed('min_curvature', exc))

    try:
        if mc is None:
            raise ValueError(f'minimum-curvature corridor unavailable: {corridor_error}')
        candidates.append(_best_min_time(mc, prepared, field_at, cfg))
    except Exception as exc:
        candidates.append(_failed('min_time', exc))

    eligible = [c for c in candidates if c.ok and (cfg.mode == 'fastest' or c.source == cfg.mode)]
    if eligible:
        best = min(eligible, key=lambda c: c.est_lap_s)
        return RaceLine(True, best.source, best.xy, best.speed, best.est_lap_s,
                        tuple(candidates), f'chosen {best.source}: {best.est_lap_s:.3f} s')
    reason = '; '.join(f'{c.source}: {c.reason}' for c in candidates)
    return RaceLine(False, None, None, None, math.inf, tuple(candidates), reason)


def write_race_line(out_dir, line: RaceLine, floor_test_speed: float = 1.5, limits=None) -> dict:
    """Write the selected waypoints without rounding away the checked geometry. ``limits`` (planned_limits) records
    what the speeds were planned with, for line_problem."""
    if not line.ok:
        raise ValueError(f'cannot write a failed race line: {line.reason}')
    if not math.isfinite(floor_test_speed) or floor_test_speed < 0:
        raise ValueError('floor_test_speed must be finite and non-negative')
    xy, speed = np.asarray(line.xy, float), np.asarray(line.speed, float)
    if (xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 4 or speed.shape != (len(xy),)
            or not np.isfinite(xy).all() or not np.isfinite(speed).all() or np.any(speed < 0)):
        raise ValueError('invalid selected waypoints or speeds')
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    floor_speed = np.minimum(speed, floor_test_speed)
    for name, velocities in (('raceline_profiled.csv', speed),
                             ('raceline_floor_test.csv', floor_speed)):
        np.savetxt(out / name, np.column_stack((xy, velocities)), delimiter=',',
                   header='x,y,speed', comments='', fmt='%.17g')

    def finite(value):
        return value if math.isfinite(value) else None

    report = {
        'choice': line.source, 'ok': line.ok, 'est_lap_s': finite(line.est_lap_s),
        'reason': line.reason,
        'candidates': [dict(source=c.source, ok=c.ok, est_lap_s=finite(c.est_lap_s),
                            min_cone_m=finite(c.min_cone_m), min_body_m=finite(c.min_body_m),
                            max_curvature=finite(c.max_curvature), reason=c.reason)
                       for c in line.candidates],
    }
    if limits is not None:
        report['limits'] = limits
    (out / 'race_line.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return {'raceline_profiled.csv': float(speed.max()),
            'raceline_floor_test.csv': float(floor_speed.max())}


def load_params(car_id=None, supervisor_config=None, venue=True) -> dict:
    """Read the same car layers as launch, including the unchanged controller stop. ``venue=False`` leaves out today's
    approved venue settings (simulators)."""
    from racerbot_car.identity import current_car_id
    from racerbot_car.layers import effective_config, effective_values, layered
    car_id = current_car_id() if car_id is None else car_id
    if supervisor_config is None:
        values = effective_config('auto_map_race.yaml', 'auto_map_race_node', car_id, venue=venue)
    else:
        values = effective_values(layered(str(supervisor_config), 'auto_map_race.yaml', car_id, venue=venue),
                                  'auto_map_race_node')
    values['emergency_stop_distance'] = effective_config(
        'pure_pursuit.yaml', 'pure_pursuit_node', car_id)['emergency_stop_distance']
    return values


# What a line's speeds promise about the floor, and whether more of it is bolder (+1) or more careful (-1).
VENUE_LIMITS = {'profile_max_lateral_accel': 1, 'profile_max_lateral_accel_right': 1, 'profile_max_brake': 1,
                'profile_speed_delay': -1}


def planned_limits(values, car_id=None) -> dict:
    """The part of ``values`` that depends on the floor, and whether today's venue file set any of it."""
    from racerbot_car import venue
    from racerbot_car.identity import current_car_id
    measured = venue.active_keys('auto_map_race.yaml', current_car_id() if car_id is None else car_id)
    return dict({key: float(values[key]) for key in VENUE_LIMITS}, venue=bool(measured))


def line_problem(run_dir, car_id=None) -> str:
    """Why the saved line in ``run_dir`` must be rebuilt before it is raced on today's settings; '' when it is fine.

    A line carries its speeds, so one planned on a grippy day stays fast on a slippery one. Only checked when a venue
    file is in use now or was when the line was built: without either, a line races exactly as it always has."""
    from racerbot_car import venue
    from racerbot_car.identity import current_car_id
    car_id = current_car_id() if car_id is None else car_id
    try:
        planned = json.loads((Path(run_dir) / 'race_line.json').read_text()).get('limits')
    except (OSError, ValueError, AttributeError):
        planned = None
    today_measured = bool(venue.active_keys('auto_map_race.yaml', car_id))
    if not today_measured and not (planned or {}).get('venue'):
        return ''
    fix = f'Rebuild it: python3 -m pure_pursuit.race_line --run-dir {run_dir}'
    if not planned:
        return f"the line in {run_dir} does not say which grip it was planned for, and today's floor was measured. {fix}"
    values = load_params(car_id)
    bolder = [f'{key} {planned.get(key)} against {float(values[key])} today' for key, way in VENUE_LIMITS.items()
              if key not in planned or way * (float(planned[key]) - float(values[key])) > 1e-6]
    if bolder:
        return f"the line in {run_dir} was planned for another floor ({'; '.join(bolder)}). {fix}"
    return ''


ADOPTED_FILES = ('map.yaml', 'raceline_raw.csv')
OPTIONAL_ADOPTED_FILES = ('start_pose.yaml',)


def adopt_run_dir(source: Path, target: Path, car_id: str) -> list:
    """Start ``target`` from another mapping run's course: copy its map (yaml and image), its recorded path
    (``raceline_raw.csv``) and its start pose, nothing it built for its own car (``raceline_profiled.csv`` carries
    that car's limits). ``target`` must not exist or must be empty, so no run is ever overwritten. Writes
    ``adopted_from.yaml`` naming the source. Returns the copied file names. The line is then rebuilt for
    ``car_id`` by main(), with that car's layered limits (docs/racing-autonomy.md#racing-on-another-cars-map)."""
    import shutil
    import yaml
    source, target = Path(source), Path(target)
    if source.resolve() == target.resolve():
        raise ValueError('--from-run-dir and --run-dir are the same directory')
    missing = [name for name in ADOPTED_FILES if not (source / name).is_file()]
    if missing:
        raise FileNotFoundError(f'{source} has no {", ".join(missing)}: not a mapping run directory')
    meta = yaml.safe_load((source / 'map.yaml').read_text())
    image = meta.get('image') if isinstance(meta, dict) else None
    if not isinstance(image, str) or Path(image).name != image or not (source / image).is_file():
        raise FileNotFoundError(f'{source}/map.yaml names no image beside it ({image!r})')
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f'{target} is not empty: choose a new directory')
    target.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in (*ADOPTED_FILES, image, *OPTIONAL_ADOPTED_FILES):
        if (source / name).is_file():
            shutil.copy2(source / name, target / name)
            copied.append(name)
    (target / 'adopted_from.yaml').write_text(yaml.safe_dump(
        dict(source=str(source.resolve()), car=car_id, files=copied), sort_keys=False))
    return copied


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--from-run-dir', type=Path,
                        help="another mapping run (another car's, typically) to take the map and recorded path from; "
                             '--run-dir must then be new or empty, and the line is built for --car')
    parser.add_argument('--car', help='Car ID (default: current car).')
    parser.add_argument('--config', type=Path, help='Supervisor base YAML, before car calibration.')
    parser.add_argument('--mode',
                        choices=('fastest', 'recorded', 'min_curvature', 'min_time'))
    overrides = dict(a_lat_left='profile_max_lateral_accel',
                     a_lat_right='profile_max_lateral_accel_right', a_brake='profile_max_brake',
                     a_accel='profile_max_accel', v_max='profile_max_speed',
                     max_steering_angle='profile_max_steering_angle', wall_margin='race_line_wall_margin')
    for name in overrides:
        parser.add_argument('--' + name.replace('_', '-'), type=float)
    args = parser.parse_args(argv)
    if args.from_run_dir is not None:
        from racerbot_car.identity import current_car_id
        copied = adopt_run_dir(args.from_run_dir, args.run_dir, args.car or current_car_id())
        print(f'adopted {", ".join(copied)} from {args.from_run_dir} into {args.run_dir}')
    values = load_params(args.car, args.config)
    values.update({key: getattr(args, name) for name, key in overrides.items()
                   if getattr(args, name) is not None})
    if args.mode is not None:
        values['race_line_mode'] = args.mode
    cfg = RaceLineConfig.from_params(values)
    grid = OccupancyMap.from_yaml(args.run_dir / 'map.yaml', inflate_cells=0)
    seed = load_xy_csv(args.run_dir / 'raceline_raw.csv')
    line = build_race_line(grid, seed, cfg)
    for candidate in line.candidates:
        print(f'{candidate.source}: {"pass" if candidate.ok else "fail"}; '
              f'{candidate.est_lap_s:.3f} s; {candidate.reason}')
    print(f'choice: {line.source if line.ok else "none"}; {line.reason}')
    if not line.ok:
        return 1
    write_race_line(args.run_dir, line, values['floor_test_speed'], planned_limits(values, args.car))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
