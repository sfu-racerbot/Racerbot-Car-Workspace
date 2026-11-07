"""Build and compare map-constrained racing lines without ROS.

On 2026-11-06 the recorded lap needed 1.07/m against a 0.859/m
planner limit. Refusing it before optimization prevented the optimizer from
reducing its curvature. Judge both finished lines against the same limits.
"""

from dataclasses import dataclass
import math

import numpy as np

from pure_pursuit import recorded_path, racing_math
from pure_pursuit.raceline_optimizer import (
    optimize_minimum_curvature, refine_centerline, resample_closed_path,
)


@dataclass(frozen=True)
class RaceLineConfig:
    max_steering_angle: float
    wheelbase: float = 0.36
    car_width: float = 0.31
    safety_margin: float = 0.10
    wall_clearance: float = 0.20
    waypoint_spacing: float = 0.15
    optimize: bool = True
    optimize_spacing: float = 0.30
    optimize_iterations: int = 8
    optimize_trust_region: float = 0.30
    optimize_max_track_width: float = 6.0
    centerline_passes: int = 4
    centerline_smoothing: int = 3
    smoothing_weight: float = 0.0
    min_feature_wavelength: float = 1.5
    curvature_margin: float = 1.0
    max_deviation: float = 0.35
    v_max: float = 4.0
    v_min: float = 0.5
    a_lat_max: float = 2.5
    a_accel_max: float = 6.0
    a_brake_max: float = 3.0
    smoothing_passes: int = 5

    @classmethod
    def from_params(cls, value):
        """Read the corresponding auto_map_race parameters via value(name)."""
        names = {
            'max_steering_angle': 'profile_max_steering_angle',
            'wheelbase': 'profile_wheelbase',
            'car_width': 'optimize_car_width',
            'safety_margin': 'optimize_safety_margin',
            'wall_clearance': 'profile_wall_clearance',
            'waypoint_spacing': 'waypoint_spacing',
            'optimize': 'optimize_raceline',
            'optimize_spacing': 'optimize_spacing',
            'optimize_iterations': 'optimize_iterations',
            'optimize_trust_region': 'optimize_trust_region',
            'optimize_max_track_width': 'optimize_max_track_width',
            'centerline_passes': 'optimize_centerline_passes',
            'centerline_smoothing': 'optimize_centerline_smoothing',
            'smoothing_weight': 'optimize_smoothing_weight',
            'min_feature_wavelength': 'profile_min_feature_wavelength',
            'curvature_margin': 'profile_curvature_margin',
            'max_deviation': 'profile_max_deviation',
            'v_max': 'profile_max_speed',
            'v_min': 'profile_min_speed',
            'a_lat_max': 'profile_max_lateral_accel',
            'a_accel_max': 'profile_max_accel',
            'a_brake_max': 'profile_max_brake',
            'smoothing_passes': 'profile_smoothing_passes',
        }
        return cls(**{field: value(name) for field, name in names.items()})


@dataclass(frozen=True)
class Candidate:
    source: str
    xy: np.ndarray | None
    est_lap_s: float
    min_clearance_m: float
    max_curvature: float
    feasible: bool
    reason: str


@dataclass(frozen=True)
class RaceLine:
    ok: bool
    xy: np.ndarray | None
    speed: np.ndarray | None
    source: str | None
    est_lap_s: float
    candidates: tuple
    reason: str


def _profile(xy, cfg):
    seg = racing_math.compute_segment_lengths(xy, closed=True)
    curvature = racing_math.estimate_path_curvature(xy, closed=True)
    speed = racing_math.compute_velocity_profile(
        seg, curvature, v_max=cfg.v_max, v_min=cfg.v_min,
        a_lat_max=cfg.a_lat_max, a_accel_max=cfg.a_accel_max,
        a_brake_max=cfg.a_brake_max, closed=True,
        smoothing_passes=cfg.smoothing_passes)
    return curvature, speed, racing_math.estimate_lap_time(seg, speed)


def build_race_line(grid, seed_xy, cfg):
    limit = recorded_path.curvature_limit(cfg.max_steering_angle, cfg.wheelbase)
    try:
        seed = np.asarray(seed_xy, dtype=float)
        if seed.ndim != 2 or seed.shape[1] != 2 or len(seed) < 10:
            raise ValueError('seed needs at least 10 xy points')
        if not np.isfinite(seed).all():
            raise ValueError('seed contains non-finite points')
    except (ValueError, TypeError) as exc:
        return RaceLine(False, None, None, None, math.inf, (), str(exc))

    field = grid.clearance_field()

    def clearance(xs, ys):
        return grid.clearance_at(xs, ys, field)

    def evaluate(source, xy, detail=''):
        curvature, _, lap = _profile(xy, cfg)
        minimum = float(np.min(clearance(xy[:, 0], xy[:, 1])))
        maximum = float(np.max(np.abs(curvature)))
        reasons = []
        if not minimum >= cfg.wall_clearance:
            reasons.append(f'passes {minimum:.2f} m from a wall, under the '
                           f'{cfg.wall_clearance:.2f} m required')
        if not maximum <= limit:
            reasons.append(f'needs {maximum:.2f}/m of curvature, the rack reaches '
                           f'{limit:.2f}/m at {cfg.max_steering_angle:.3f} rad')
        if not reasons:
            reasons.append(f'{lap:.2f} s, clearance {minimum:.2f} m, '
                           f'curvature {maximum:.2f}/m')
        if detail:
            reasons.append(detail)
        return Candidate(source, xy, float(lap), minimum, maximum,
                         minimum >= cfg.wall_clearance and maximum <= limit,
                         '; '.join(reasons))

    def failed(source, exc):
        return Candidate(source, None, math.inf, -math.inf, math.inf, False, str(exc))

    candidates = []
    prepared = None
    try:
        prepared = recorded_path.prepare(
            seed, spacing=cfg.waypoint_spacing,
            max_steering_angle=cfg.max_steering_angle, wheelbase=cfg.wheelbase,
            min_feature_wavelength=cfg.min_feature_wavelength,
            curvature_margin=cfg.curvature_margin, max_deviation=cfg.max_deviation,
            clearance_fn=clearance, required_clearance=cfg.wall_clearance)
        candidates.append(evaluate('recorded', prepared.xy))
    except ValueError as exc:
        candidates.append(failed('recorded', exc))

    if cfg.optimize:
        try:
            center, left, right = refine_centerline(
                grid, prepared.xy if prepared is not None else seed,
                cfg.optimize_spacing, cfg.optimize_max_track_width,
                iterations=cfg.centerline_passes,
                smoothing_window=cfg.centerline_smoothing)
            margin = cfg.safety_margin
            attempts = []
            for _ in range(3):
                result = optimize_minimum_curvature(
                    center, left, right, vehicle_half_width=cfg.car_width / 2,
                    safety_margin=margin, spacing=cfg.optimize_spacing,
                    iterations=cfg.optimize_iterations, smoothing_weight=cfg.smoothing_weight,
                    trust_region=cfg.optimize_trust_region)
                line = resample_closed_path(result['line'], cfg.waypoint_spacing)
                fraction = result['clamped_fraction']
                detail = f'optimizer margin {margin:.3f} m'
                if fraction > 0:
                    detail += (f'; {fraction:.1%} of the track too narrow for the car plus '
                               'its margin: the line takes the middle there')
                attempt = evaluate('optimized', line, detail)
                attempts.append(attempt)
                if attempt.min_clearance_m >= cfg.wall_clearance:
                    break
                margin += cfg.wall_clearance - attempt.min_clearance_m + 0.02
            feasible_attempts = [attempt for attempt in attempts if attempt.feasible]
            if feasible_attempts:
                candidate = min(feasible_attempts, key=lambda attempt: attempt.est_lap_s)
            else:
                candidate = max(attempts, key=lambda attempt: attempt.min_clearance_m)
                if candidate.min_clearance_m < cfg.wall_clearance:
                    from dataclasses import replace
                    candidate = replace(candidate, reason=(
                        f'{candidate.reason}; {len(attempts)} attempts, best clearance '
                        f'{candidate.min_clearance_m:.3f} m'))
            candidates.append(candidate)
        except Exception as exc:
            candidates.append(failed('optimized', exc))

    feasible = [candidate for candidate in candidates if candidate.feasible]
    if not feasible:
        reason = '; '.join(f'{c.source}: {c.reason}' for c in candidates)
        return RaceLine(False, None, None, None, math.inf, tuple(candidates), reason)
    chosen = min(feasible, key=lambda c: (c.est_lap_s, c.source != 'recorded'))
    _, speed, lap = _profile(chosen.xy, cfg)
    return RaceLine(True, chosen.xy, speed, chosen.source, float(lap),
                    tuple(candidates), f'chose {chosen.source}: {chosen.reason}')
