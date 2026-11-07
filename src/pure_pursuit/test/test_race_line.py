"""Race-line selection against a measured course and synthetic corridors."""
from pathlib import Path
import sys
from dataclasses import replace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pure_pursuit.occupancy_map import OccupancyMap  # noqa: E402
from pure_pursuit.race_line import RaceLineConfig, build_race_line  # noqa: E402
from pure_pursuit.recorded_path import curvature_limit  # noqa: E402
from pure_pursuit.racing_math import estimate_path_curvature  # noqa: E402


def course():
    path = Path(__file__).parent / 'data/course_20261106a'
    return (OccupancyMap.from_yaml(str(path / 'map.yaml')),
            np.loadtxt(path / 'raceline_raw.csv', delimiter=',', skiprows=1,
                       usecols=(0, 1)))


def oval(inner=(3.5, 1.5), outer=(5.0, 3.0), pinch=False, block=False):
    resolution = 0.05
    axis = np.arange(-6.0, 6.0, resolution)
    x, y = np.meshgrid(axis, axis)
    free = ((x / outer[0]) ** 2 + (y / outer[1]) ** 2 < 1.0) & (
        (x / inner[0]) ** 2 + (y / inner[1]) ** 2 > 1.0)
    if pinch:
        free &= ~((abs(x) < 0.25) & (y > 2.25) & (y < 3.1))
    if block:
        free &= ~((abs(x) < 0.5) & (y > 1.0) & (y < 3.1))
    grid = OccupancyMap(np.where(free, 0, 1), resolution, -6.0, -6.0)
    theta = np.linspace(0, 2 * np.pi, 280, endpoint=False)
    seed = np.column_stack(((inner[0] + outer[0]) / 2 * np.cos(theta),
                            (inner[1] + outer[1]) / 2 * np.sin(theta)))
    return grid, seed


def assert_safe(grid, result, cfg):
    # Invariant: every returned waypoint respects the configured hard floor
    # and the bicycle-model rack limit.
    assert result.ok
    clearance = grid.clearance_at(result.xy[:, 0], result.xy[:, 1],
                                  grid.clearance_field())
    assert np.all(clearance >= cfg.wall_clearance)
    assert np.max(np.abs(estimate_path_curvature(result.xy, closed=True))) <= (
        curvature_limit(cfg.max_steering_angle, cfg.wheelbase))


def test_the_real_course_gives_a_feasible_line_at_car_2s_lock():
    grid, seed = course()
    cfg = RaceLineConfig(max_steering_angle=0.39, a_lat_max=3.0, v_max=5.0,
                         a_brake_max=4.0, a_accel_max=4.0)
    result = build_race_line(grid, seed, cfg)
    assert_safe(grid, result, cfg)
    # Recorded measurement, car 2 2026-11-06 fixture: optimizer margins
    # 0.100/0.162/0.224 m, clearances 0.158/0.158/0.200 m, curvatures
    # 0.984/1.109/1.190 /m; recorded 1.06 /m, 0.30 m, 11.42 s.
    assert result.source == 'recorded'
    assert result.est_lap_s == min(c.est_lap_s for c in result.candidates if c.feasible)
    optimized = next(c for c in result.candidates if c.source == 'optimized')
    assert not optimized.feasible
    assert 'attempts' in optimized.reason


def test_at_the_old_planner_limit_the_recorded_line_is_refused_on_curvature():
    grid, seed = course()
    cfg = RaceLineConfig(max_steering_angle=0.30)
    result = build_race_line(grid, seed, cfg)
    recorded = next(c for c in result.candidates if c.source == 'recorded')
    # Recorded measurement: car 2 2026-11-06, approximately 1.06/m
    # exceeds tan(0.30)/0.36 = 0.859/m; this run refused both lines.
    assert not recorded.feasible
    assert 'curvature' in recorded.reason
    if result.ok:
        assert_safe(grid, result, cfg)


def test_every_point_keeps_the_wall_clearance():
    # Invariant: the hard floor holds on both a measured and synthetic map.
    cfg = RaceLineConfig(max_steering_angle=0.7)
    for grid, seed in (course(), oval()):
        assert_safe(grid, build_race_line(grid, seed, cfg), cfg)


def test_a_pinch_point_takes_the_middle_and_is_not_refused():
    grid, seed = oval(pinch=True)
    cfg = RaceLineConfig(max_steering_angle=0.9, safety_margin=0.25)
    result = build_race_line(grid, seed, cfg)
    assert_safe(grid, result, cfg)
    # Closed form: half of the 0.75 m neck less one 0.05 m grid cell.
    at_neck = (np.abs(result.xy[:, 0]) < 0.25) & (result.xy[:, 1] > 1.0)
    assert at_neck.any()
    clearance = grid.clearance_at(result.xy[at_neck, 0], result.xy[at_neck, 1],
                                  grid.clearance_field())
    assert np.min(clearance) >= 0.75 / 2 - 0.05
    assert 'too narrow' in result.reason


def test_the_faster_feasible_candidate_wins():
    grid, seed = oval()
    result = build_race_line(grid, seed, RaceLineConfig(max_steering_angle=0.9))
    # Invariant: the fastest feasible candidate wins, with recorded ties.
    candidates = [c for c in result.candidates if c.feasible]
    assert result.ok and len(candidates) == 2
    best = min(candidates, key=lambda c: (c.est_lap_s, c.source != 'recorded'))
    assert result.est_lap_s == best.est_lap_s
    assert result.source == best.source


def test_a_line_through_a_wall_is_never_chosen():
    grid, seed = oval(block=True)
    result = build_race_line(grid, seed, RaceLineConfig(max_steering_angle=0.9,
                                                        optimize=False))
    # Invariant: wall intersections are refused regardless of speed.
    assert not result.ok
    assert 'wall' in result.reason


def test_speeds_respect_the_lateral_limit_and_bounds():
    grid, seed = oval()
    cfg = RaceLineConfig(max_steering_angle=0.9)
    result = build_race_line(grid, seed, cfg)
    assert result.ok
    k = np.abs(estimate_path_curvature(result.xy, closed=True))
    # Closed form: a_lat = v² |k|; speed bounds are the configured limits.
    assert len(result.speed) == len(result.xy)
    assert np.all(result.speed >= cfg.v_min)
    assert np.all(result.speed <= cfg.v_max)
    assert np.all(result.speed <= np.sqrt(cfg.a_lat_max / np.maximum(k, 1e-9)) + 1e-6)


def test_bad_seed_is_a_refusal_not_a_raise():
    grid, seed = oval()
    # Spec: fewer than ten points and non-finite data are refused.
    for invalid in (seed[:5], np.full((10, 2), np.nan), np.full((10, 2), np.inf)):
        result = build_race_line(grid, invalid, RaceLineConfig(max_steering_angle=0.3))
        assert not result.ok and result.reason


def test_bad_steering_limit_raises():
    grid, seed = oval()
    # Spec: non-positive or non-finite steering is a programming error.
    for angle in (0.0, -0.1, np.nan, np.inf):
        with pytest.raises(ValueError, match='max_steering_angle'):
            build_race_line(grid, seed, RaceLineConfig(max_steering_angle=angle))


def test_from_params_reads_auto_map_race_yaml_keys():
    # Spec: names are the auto_map_race parameter keys in the task interface.
    keys = ['profile_max_steering_angle', 'profile_wheelbase', 'optimize_car_width',
            'optimize_safety_margin', 'profile_wall_clearance', 'waypoint_spacing',
            'optimize_raceline', 'optimize_spacing', 'optimize_iterations',
            'optimize_trust_region', 'optimize_max_track_width',
            'optimize_centerline_passes', 'optimize_centerline_smoothing',
            'optimize_smoothing_weight', 'profile_min_feature_wavelength',
            'profile_curvature_margin', 'profile_max_deviation', 'profile_max_speed',
            'profile_min_speed', 'profile_max_lateral_accel', 'profile_max_accel',
            'profile_max_brake', 'profile_smoothing_passes']
    values = dict(zip(keys, range(1, len(keys) + 1)))
    values['optimize_raceline'] = False
    cfg = RaceLineConfig.from_params(values.__getitem__)
    assert cfg.max_steering_angle == values['profile_max_steering_angle']
    assert cfg.optimize is False
    assert cfg.optimize_iterations == values['optimize_iterations']


def test_the_optimizer_retry_never_trades_the_floor():
    grid, seed = oval(inner=(4.4, 2.4))
    cfg = RaceLineConfig(max_steering_angle=0.9, wall_clearance=0.30)
    result = build_race_line(grid, seed, cfg)
    candidate = next(c for c in result.candidates if c.source == 'optimized')
    # Invariant: a 0.6 m corridor loses width to inflation and cannot meet
    # the 0.30 m floor on both sides; retries cannot relax the floor.
    assert not candidate.feasible
    assert candidate.min_clearance_m < cfg.wall_clearance
    assert '3 attempts' in candidate.reason


def test_a_retry_that_reaches_both_limits_is_used():
    grid, seed = oval()
    cfg = RaceLineConfig(max_steering_angle=0.9, safety_margin=0.0)
    result = build_race_line(grid, seed, cfg)
    candidate = next(c for c in result.candidates if c.source == 'optimized')
    # Invariant: the real optimizer's increased margin reaches both limits;
    # with a zero floor the first attempt is retained and misses 0.20 m.
    initial = build_race_line(grid, seed, replace(cfg, wall_clearance=0.0))
    first = next(c for c in initial.candidates if c.source == 'optimized')
    assert first.min_clearance_m < cfg.wall_clearance
    assert candidate.feasible
    assert candidate.min_clearance_m >= cfg.wall_clearance
    assert candidate.max_curvature <= curvature_limit(cfg.max_steering_angle, cfg.wheelbase)
    assert 'optimizer margin 0.000 m' not in candidate.reason
