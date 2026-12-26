"""Neural Racer driving by itself: inputs, map, guard, tick, practice, saves, approval. ROS-free.

Runner: python3 -m pytest src/neural_racer/test/test_driver.py -v   (unsourced)
"""
import json
import math
from pathlib import Path

import nr_testutil  # noqa: F401  (puts the source packages on the path)
import numpy as np
import pytest

from neural_racer.driver import benchmark, core, floor, guard, inputs, panel, practice, session, setup_check, store
from neural_racer.driver.map_view import Line, MapView
from neural_racer.driver.network import Network, Output
from neural_racer.driver.others import Finder
from racerbot_car import race_save, venue
from ramp_support.geometry import ramps_file

ANGLES = np.linspace(-inputs.FOV / 2, inputs.FOV / 2, 1081)
EVERYTHING = {n: 0.1 for n, (g, _, _) in inputs.NOW.items() if g is not None}


class Fixed:
    """A network that always asks for the same thing, and remembers what it was shown."""

    def __init__(self, steering=0.0, speed=5.0):
        self.ask, self.seen = (steering, speed), []

    def step(self, o):
        self.seen.append(o)
        return Output(*self.ask, np.zeros((3, 3)))


@pytest.fixture(scope='module')
def ring():
    """A 20 x 20 m map with a ring to drive round: road between 3 and 5 m from the middle."""
    return benchmark.course()


def on_ring(a, r=4.0):
    return r * math.cos(a), r * math.sin(a), a + math.pi / 2


def scan_at(view, pose, noise=0.0, boxes=()):
    """What the LiDAR reads from a pose on a map: a cast for every one of its 1081 beams, not the driver's own bins."""
    x, y, yaw = pose
    x0, y0 = x + 0.26 * math.cos(yaw), y + 0.26 * math.sin(yaw)
    out = np.zeros(1081)
    dx, dy = np.cos(yaw + ANGLES), np.sin(yaw + ANGLES)
    alive = np.ones(1081, dtype=bool)
    while alive.any() and out.max() < 15:
        px, py = x0 + out * dx, y0 + out * dy
        hit = view._at(px, py) <= 0.0
        for bx, by, half in boxes:
            hit |= (np.abs(px - bx) < half) & (np.abs(py - by) < half)
        alive &= ~hit
        out[alive] += 0.02
    return out + np.random.default_rng(1).normal(0, noise, 1081) if noise else out


def driver(net=None, view=None, line=None, table=None, time_trial=False, **g):
    cfg = core.DriverConfig(guard.GuardConfig(**{'max_speed': 3.0, 'max_lateral_accel': 6.0, **g}), time_trial=time_trial)
    return core.Driver(net or Fixed(), cfg, view, line, table)


# --- inputs ------------------------------------------------------------------------------------------------------------

def test_every_group_can_go_missing_alone_and_says_so(ring):
    view, line = ring
    table = practice.Table.from_line(line, 0.3, 0.1, 3.0)
    pose = on_ring(0.0)
    scan = scan_at(view, pose)
    for group in {g for g, _, _ in inputs.NOW.values() if g} - {'pose', 'wheel', 'fused'}:
        net = Fixed()
        d = driver(net, view, line, table)
        for _ in range(4):
            out = d.tick(scan, ANGLES, {n: v for n, v in EVERYTHING.items() if inputs.NOW[n][0] != group}, pose, [],
                         camera=None if group == 'depth' else (np.ones(inputs.DEPTH_DIM), 0.1, None), colour=np.ones(inputs.COLOUR_DIM))
            assert out.stop is None, group
        now = net.seen[-1]['now']
        flags = {g: now[i] for g, i in inputs.FLAG_INDEX.items()}
        assert [g for g, f in flags.items() if f == 0.0] == [group], group
        for name, (g, _, _) in inputs.NOW.items():
            if g == group:
                assert now[inputs.NOW_INDEX[name]] == 0.0
        assert group in out.missing


def test_a_half_filled_group_counts_as_missing():
    have = inputs.scalar_groups({'vesc_gyro_z': 1.0, 'vesc_acc_x': 0.0, 'speed': 1.0})
    assert have['wheel'] and not have['vesc_imu']


def test_an_old_reading_is_a_missing_one():
    p = panel.Panel()
    p.put(10.0, speed=2.0, battery_v=11.0)
    assert set(p.fresh(10.05)) == {'speed', 'battery_v'}
    assert set(p.fresh(10.5)) == {'battery_v'}
    p.put(10.5, speed=math.nan)
    assert 'speed' not in p.fresh(10.5)
    with pytest.raises(KeyError):
        p.put(1.0, sped=1.0)


# --- what stops the car, and what does not --------------------------------------------------------------------------

def test_only_lidar_speed_and_broken_numbers_stop_it(ring):
    view, line = ring
    pose, scan = on_ring(0.3), scan_at(view, on_ring(0.3))
    assert driver(view=view, line=line).tick(scan, ANGLES, {'speed': 1.0}, None).stop is None       # nothing but LiDAR and wheels
    assert driver().tick(scan, ANGLES, {'fused_speed': 1.0}).stop is None
    for scan_, values, net in ((np.full(1081, np.inf), EVERYTHING, None), (np.zeros(1081), EVERYTHING, None),
                               (scan[:100], EVERYTHING, None), (scan, {'battery_v': 11.0}, None),
                               (scan, {**EVERYTHING, 'speed': math.nan, 'fused_speed': None}, None),
                               (scan, EVERYTHING, Fixed(math.nan, 1.0)), (scan, EVERYTHING, Fixed(0.0, math.inf))):
        d = driver(net, view, line)
        out = d.tick(scan_, ANGLES[:len(scan_)], values, pose)
        assert out.stop and (out.steering, out.speed) == (0.0, 0.0)
        assert d.prev == (0.0, 0.0) and not d.memory.scans, 'the past must be forgotten after a stop'


def test_a_wrong_position_drops_the_map_and_drives_on(ring):
    view, line = ring
    net = Fixed()
    d = driver(net, view, line)
    a = 0.0
    for k in range(60):
        a += 0.005
        truth = on_ring(a)
        told = truth if k < 20 else on_ring(a, 4.0)[:2] + (truth[2] + 0.9,)       # localization turns 50 degrees wrong
        out = d.tick(scan_at(view, truth), ANGLES, {'speed': 1.0}, told)
        assert out.stop is None
        if k == 19:
            assert out.map_ok and net.seen[-1]['line'].any()
    assert not out.map_ok and 'line' in out.missing and 'map_scan' in out.missing
    assert not net.seen[-1]['line'].any() and net.seen[-1]['now'][inputs.NOW_INDEX['lap_cos']] == 0.0
    for _ in range(4 * core.MAP_TICKS + 1):                                        # found again: it earns the map back
        out = d.tick(scan_at(view, truth), ANGLES, {'speed': 1.0}, truth)
    assert out.map_ok


def test_another_car_does_not_make_it_drop_the_map(ring):
    view, line = ring
    d = driver(view=view, line=line)
    x, y, _ = on_ring(0.35)
    scan = scan_at(view, on_ring(0.0), boxes=[(x, y, 0.2)])
    assert all(d.tick(scan, ANGLES, {'speed': 1.0}, on_ring(0.0)).map_ok for _ in range(30))


# --- the guard -------------------------------------------------------------------------------------------------------------

def test_it_brakes_for_something_on_the_racing_line(ring):
    view, line = ring
    pose = on_ring(0.0)
    turn = math.atan(0.36 / 4.0)
    x, y, _ = on_ring(2.0 / 4.0)                                                   # a box 2 m ahead along the line
    clear = scan_at(view, pose)
    blocked = scan_at(view, pose, boxes=[(x, y, 0.15), (*on_ring(0.5, 3.4)[:2], 0.3), (*on_ring(0.5, 4.6)[:2], 0.3)])
    out = {}
    for name, scan in (('clear', clear), ('blocked', blocked)):
        d = driver(Fixed(turn, 5.0), view, line, max_speed=5.0)
        for _ in range(12):
            out[name] = d.tick(scan, ANGLES, {'speed': 3.0}, pose)
    assert out['clear'].speed > 2.9 and out['blocked'].held_by == 'brake'
    room = 2.0 - 0.15 - (0.58 - 0.13)
    assert out['blocked'].speed <= math.sqrt(2 * 3.0 * room), 'it could not stop before the box'
    assert out['blocked'].speed > 0.5


def hairpin_course(straight=8.0, r=1.2, half=0.6, res=0.05):
    """Two straights joined by hairpins: the shape that made the older safety layer slow."""
    n = int((straight + 2 * r + 4) / res), int((2 * r + 4) / res)
    x = (np.arange(n[0]) + 0.5) * res - (r + 2)
    y = (np.arange(n[1]) + 0.5) * res - (r + 2)
    xx, yy = np.meshgrid(x, y)
    from_axis = np.hypot(xx - np.clip(xx, 0.0, straight), yy)                      # the lane is r from this segment
    view = MapView(np.abs(from_axis - r) > half, res, -(r + 2), -(r + 2))
    a = np.linspace(-math.pi / 2, math.pi / 2, 24)[1:-1]
    along = np.arange(0.0, straight + 1e-9, 0.2)
    xy = np.vstack([np.column_stack([along, np.full(len(along), -r)]), np.column_stack([straight + r * np.cos(a), r * np.sin(a)]),
                    np.column_stack([along[::-1], np.full(len(along), r)]), np.column_stack([-r * np.cos(a), -r * np.sin(a)])[:]])
    return view, Line(xy, np.full(len(xy), 3.0), np.full(len(xy), half), np.full(len(xy), half))


def test_the_line_lets_it_brake_for_the_corner_instead_of_the_wall_behind_it():
    view, line = hairpin_course()
    grip, brake, room = 4.0, 3.4, 3.0
    corner = math.sqrt(grip * 1.2)
    limit = math.sqrt(corner ** 2 + 2 * brake * room)                              # the most from which the corner can still be made
    pose = (8.0 - room, -1.2, 0.0)
    scan = scan_at(view, pose)
    make = dict(max_speed=6.0, max_lateral_accel=grip, brake=brake, brake_delay=0.3)
    speeds = {}
    for name, d in (('with', driver(Fixed(0.0, 6.0), view, line, **make)), ('without', driver(Fixed(0.0, 6.0), **make))):
        for _ in range(12):
            out = d.tick(scan, ANGLES, {'speed': 4.0}, pose)
        speeds[name] = out.speed
    assert speeds['without'] < speeds['with'] - 0.3
    assert limit - 0.3 * 4.0 <= speeds['with'] <= limit + 0.05, (speeds, limit)
    told = guard.line_speed(d.cfg.guard, line.near(*pose, line.locate(*pose[:2])), 4.0, scan, np.ones(1081), ANGLES, braking=True)
    assert told[0] == pytest.approx(limit, rel=0.05), 'once the brakes are on, no second delay is charged'


def test_the_guard_refuses_a_speed_it_cannot_see_far_enough_to_stop_from():
    with pytest.raises(ValueError, match='stop from'):
        driver(max_speed=8.0, look=6.0)
    d = driver(max_speed=2.0, look=3.0)
    with pytest.raises(ValueError):
        d.with_speed(6.0)
    d.with_speed(3.0)
    assert d.cfg.guard.max_speed == 3.0


def test_the_guard_holds_the_limits():
    scan = np.full(1081, 9.0)
    d = driver(Fixed(1.0, 9.0), max_speed=2.5, steer_limit=0.33, steer_rate=3.0, max_lateral_accel=2.0)
    first = d.tick(scan, ANGLES, {'speed': 1.0})
    assert first.steering == pytest.approx(0.075) and first.speed <= 2.5
    for _ in range(10):
        out = d.tick(scan, ANGLES, {'speed': 1.0})
    assert out.steering == pytest.approx(0.33)
    assert out.speed == pytest.approx(math.sqrt(2.0 * 0.36 / math.tan(0.33)), rel=1e-3) and out.held_by == 'grip'


def test_one_speck_on_the_line_is_not_a_wall():
    line = np.column_stack([np.arange(0, 10.1, 0.2), np.zeros((51, 3)), np.full(51, np.inf)])
    cfg = guard.GuardConfig(max_speed=4.0)
    r = np.full(1081, 9.9)
    r[540] = 2.0
    speck = guard.line_speed(cfg, line, 3.0, r, np.ones(1081), ANGLES)
    r[538:543] = 2.0
    thing = guard.line_speed(cfg, line, 3.0, r, np.ones(1081), ANGLES)
    assert speck[1] > 5.0 and thing[1] < 2.0 and thing[0] < speck[0]


# --- time trial, other cars ---------------------------------------------------------------------------------------------------

def test_a_time_trial_never_looks_for_another_car(ring):
    view, line = ring
    x, y, _ = on_ring(0.5)
    pose, scan = on_ring(0.0), scan_at(view, on_ring(0.0), boxes=[(x, y, 0.2)])
    for trial in (True, False):
        net = Fixed()
        d = driver(net, view, line, time_trial=trial)
        for _ in range(12):
            d.tick(scan, ANGLES, {'speed': 1.0}, pose, None if not trial else [{n: 1.0 for n in inputs.CARS}])
        now, cars = net.seen[-1]['now'], net.seen[-1]['cars']
        assert bool(cars.any()) != trial and (d.finder is None) == trial
        assert now[inputs.NOW_INDEX['cars_possible']] == (0.0 if trial else 1.0)
        assert now[inputs.FLAG_INDEX['cars']] == (0.0 if trial else 1.0)


def test_another_cars_place_and_speed_are_found(ring):
    view, _ = ring
    f = Finder(view)
    pose = on_ring(0.0)
    for k in range(40):
        a = 0.45 + 1.0 * k * 0.025 / 4.0                                            # 1 m/s round the ring, 1.8 m ahead
        x, y, _ = on_ring(a)
        r, seen = inputs.bin_scan(scan_at(view, pose, boxes=[(x, y, 0.18)]), ANGLES, 0.05, 30.0)
        rows = f.look(k * 0.025, pose, r, seen, view.expected_scan(*pose, 0.26), 0.26)
        if k < 2:
            assert rows == [], 'one look is not enough'
    dx, dy = x - pose[0], y - pose[1]
    c, s = math.cos(pose[2]), math.sin(pose[2])
    assert len(rows) == 1
    assert math.hypot(rows[0]['x'] - (c * dx + s * dy), rows[0]['y'] - (-s * dx + c * dy)) < 0.25
    assert math.hypot(rows[0]['vx'], rows[0]['vy']) == pytest.approx(1.0, abs=0.4)


def test_walls_alone_are_no_cars(ring):
    view, _ = ring
    f = Finder(view)
    for k in range(30):
        pose = on_ring(0.01 * k)
        r, seen = inputs.bin_scan(scan_at(view, pose, noise=0.02), ANGLES, 0.05, 30.0)
        assert f.look(k * 0.025, pose, r, seen, view.expected_scan(*pose, 0.26), 0.26) == []


# --- map and line ---------------------------------------------------------------------------------------------------------------

def test_the_looked_up_scan_is_the_cast_one(ring):
    view, line = benchmark.course()
    poses = [on_ring(a, r) for a, r in ((0.1, 4.0), (1.7, 3.6), (3.0, 4.4), (5.5, 4.1))]
    cast = [view.expected_scan(*p, 0.26) for p in poses]
    assert view.prepare(line.xy) > 1000
    for p, want in zip(poses, cast):
        got = view.expected_scan(*p, 0.26)
        assert np.median(np.abs(got - want)) < 0.05 and np.percentile(np.abs(got - want), 95) < 0.25
        true, _ = inputs.bin_scan(scan_at(view, p), ANGLES, 0.05, 30.0)
        assert np.median(np.abs(got - true)) < 0.08


def test_the_line_ahead_reaches_far_enough_to_brake_in_time():
    assert np.all(np.diff(inputs.LINE_AT) > 0) and inputs.LINE_AT[0] < 0.35
    assert inputs.LINE_AT[-1] >= 8.0 * 0.3 + 8.0 ** 2 / (2 * 3.0)


# --- practice --------------------------------------------------------------------------------------------------------------------

def two_corners():
    s = np.arange(practice.BINS) * 40.0 / practice.BINS
    speed = 4.0 - 2.0 * np.exp(-((s - 10) / 3) ** 2) - 1.5 * np.exp(-((s - 30) / 3) ** 2)
    turn = 0.8 * np.exp(-((s - 10) / 2) ** 2) - 0.6 * np.exp(-((s - 30) / 2) ** 2)
    return practice.Table(40.0, speed, turn, brake_delay=0.3, steer_delay=0.1, brake=3.0)


def test_corners_are_found_and_cover_the_lap():
    t = two_corners()
    assert [round(c.apex) for c in t.corners] == [10, 30]
    for s in np.arange(0.0, 40.0, 0.37):
        assert sum(bool(practice.inside(np.array([s]), c.start, c.end, 40.0)[0]) for c in t.corners) == 1


def test_points_move_the_way_they_say():
    t = two_corners()
    def first(row, sign, near):                                                         # noqa: E306
        k = np.flatnonzero((np.sign(row) == sign) & (np.abs(row) > 0.3) & (np.abs(t.s - near) < 8))
        return t.s[k[0]]
    brake, turn = first(t.practised_go, -1, 10), first(t.practised_turn, 1, 10)
    t.corners[0].brake = 0.6
    t.corners[0].turn = -0.6
    t.refresh()
    assert first(t.practised_go, -1, 10) > brake and first(t.practised_turn, 1, 10) < turn
    braking = t.speed[np.argmin(np.abs(t.s - brake))] * 0.3
    plan = np.roll(t.speed, -1) ** 2 - t.speed ** 2
    planned = t.s[np.flatnonzero((plan / (2 * 40 / practice.BINS) / 3.0 < -0.3) & (np.abs(t.s - 10) < 8))[0]]
    assert planned - brake > 0.3 * braking, 'the command must go out ahead of the delay'


def test_the_coach_keeps_what_is_quicker_and_undoes_the_rest():
    """A made-up car whose first corner is quickest with 0.2 m later braking and 6% more speed."""
    t = two_corners()
    coach = practice.Coach(t)
    def lap():                                                                          # noqa: E306
        a, b = t.corners
        return [6.0 + 8 * (a.brake - 0.2) ** 2 + 30 * (a.speed - 1.06) ** 2 + 3 * (a.turn + 0.1) ** 2 + 3 * a.go ** 2, 7.0 + 30 * (b.speed - 1.0) ** 2]
    coach.lap(lap(), True)
    start = sum(lap())
    for n in range(80):
        if not coach.plan_next():
            break
        coach.lap(lap(), True)
    assert n < 79, 'practice never ends'
    assert t.corners[0].brake == pytest.approx(0.2, abs=0.11) and 1.02 < t.corners[0].speed <= practice.SPEED_MOST
    assert sum(lap()) < start - 0.2


def test_a_lap_with_trouble_puts_everything_back_and_slows_that_corner():
    t = two_corners()
    coach = practice.Coach(t)
    coach.lap([6.0, 7.0], True)
    assert coach.plan_next()
    changed = [c.speed for c in t.corners]
    assert max(changed) > 1.0
    coach.lap([5.0, 6.0], False, trouble_at=30.0)
    assert t.corners[0].speed == 1.0 and t.corners[1].speed == pytest.approx(0.95)
    assert t.corners[0].best_s == 6.0, 'a lap that touched is no record'


def test_the_table_goes_to_a_file_and_back_unchanged():
    t = two_corners()
    t.corners[1].go = -0.3
    t.refresh()
    again = practice.Table.from_dict(json.loads(json.dumps(t.as_dict())))
    assert np.array_equal(again.practised_go, t.practised_go)
    bad = t.as_dict()
    bad['corners'][0]['speed'] = 1.6
    with pytest.raises(ValueError):
        practice.Table.from_dict(bad)


def laps(s, n, speed=2.0, held=(), touch=(), t=0.0, dt=0.025):
    """Drive n laps of a 40 m course; `held` laps brake for something for 1 s, `touch` laps hit something."""
    said, L = [], 40.0
    for k in range(n):
        m = 0.0
        while m < L:
            if k in touch and 20.0 < m <= 20.0 + speed * dt:             # it hits something, and LB is let go
                said.append(s.interrupted(t))
                break
            line = s.tick(t, m, 'brake' if k in held and 20.0 < m < 20.0 + speed else 'network')
            if line:
                said.append(line)
            m += speed * dt
            t += dt
    return said, t


def test_practice_goes_up_a_step_after_three_clean_laps_and_down_after_a_bad_one():
    s = session.Session(two_corners(), 2.0, 'm', 'rb2')
    assert s.speed == 1.0
    _, t = laps(s, 4)
    assert s.speed == 1.0 and len(s.laps) == 2 and s.clean_speed == 0.0         # the first part lap counts for nothing
    _, t = laps(s, 1, t=t)
    assert s.speed == 1.5 and s.clean_speed == 1.0
    _, t = laps(s, 3, held=(1,), t=t)
    assert s.speed == 1.0 and not s.laps[-1]['clean'] or not s.laps[-2]['clean']
    assert s.clean_speed == 1.0


def test_a_speed_that_goes_wrong_twice_is_left_alone_and_the_corners_are_next():
    s = session.Session(two_corners(), 3.0, 'm', 'rb2')
    _, t = laps(s, 8)
    assert s.speed == 2.0 and s.clean_speed == 1.5
    said, t = laps(s, 3, touch=(0, 1), t=t)
    assert sum('stopped on the way' in line for line in said) == 2 and any('1.5 m/s is as fast as it stays clean' in line for line in said)
    assert s.finished is None and s.phase == 'corners' and s.speed == s.clean_speed == 1.5 and s.coach.trial
    s = session.Session(two_corners(), 3.0, 'm', 'rb2')                    # the same with clean laps in between
    _, t = laps(s, 8)
    for _ in range(2):
        assert s.speed == 2.0 and s.phase == 'speed'
        _, t = laps(s, 1, touch=(0,), t=t)
        if s.phase == 'speed':
            assert s.speed == 1.5
            _, t = laps(s, 5, t=t)
    assert s.phase == 'corners' and s.speed == 1.5


def test_two_bad_laps_at_a_speed_that_worked_end_practice():
    s = session.Session(two_corners(), 1.0, 'm', 'rb2')
    _, t = laps(s, 5)
    assert s.phase == 'corners'
    said, t = laps(s, 3, touch=(0, 1), t=t)
    assert s.finished and any('Practice is over' in line for line in said) and s.speed == s.clean_speed == 1.0
    never = session.Session(two_corners(), 2.0, 'm', 'rb2')
    laps(never, 2, touch=(0, 1))
    assert never.finished and never.speed == 1.0 and never.clean_speed == 0.0
    never = session.Session(two_corners(), 2.0, 'm', 'rb2', start_speed=2.0)
    laps(never, 2, touch=(0, 1))
    assert never.finished and never.speed == 1.0, 'nothing was proven, so it goes at the slowest'


def test_letting_go_of_lb_counts_only_on_the_way_round():
    s = session.Session(two_corners(), 2.0, 'm', 'rb2')
    assert s.interrupted(0.0) is None and s.laps == []                   # before the first metre
    s.tick(0.0, 5.0, 'network')
    assert s.interrupted(0.1) is None and s.laps == [] and s.bad == 0
    _, t = laps(s, 2)
    s.interrupted(t)
    assert [n['clean'] for n in s.laps] == [False] and s.bad == 1
    laps(s, 3, t=t)
    assert s.bad == 0 and s.laps[-1]['clean']


def test_a_stop_on_the_way_puts_back_what_that_lap_tried():
    s = session.Session(two_corners(), 1.0, 'm', 'rb2')
    _, t = laps(s, 5)
    assert s.phase == 'corners' and s.coach.trial
    tried = {k: (n, v) for k, (n, v, _) in s.coach.trial.items()}
    laps(s, 1, touch=(0,), t=t)
    assert all(getattr(s.table.corners[k], n) != v or k in s.coach.trial for k, (n, v) in tried.items()) and s.laps[-1]['clean'] is False


# --- floor, saves, what a launch may do --------------------------------------------------------------------------------------------

MEASURED = {f'measured.{k}': [v, v, v] for k, v in (('cornering_left', 4.0), ('cornering_right', 3.6), ('braking', 3.8),
                                                    ('braking_delay', 0.34), ('steering_delay', 0.05))}


def test_the_measured_floor_sets_the_guard_and_the_inputs():
    f = floor.from_record(MEASURED)
    g = f.guard(max_speed=3.0)
    assert g.max_lateral_accel == pytest.approx(0.95 * 3.6) and g.brake == pytest.approx(0.9 * 3.8) and g.brake_delay == 0.34
    assert f.scalars()['grip_left'] == 4.0 and floor.NONE.scalars() == {}
    assert floor.NONE.guard().max_lateral_accel == pytest.approx(2.5)
    for bad in ({}, {**MEASURED, 'measured.braking': [math.nan]}, {**MEASURED, 'measured.cornering_left': [40.0]}):
        with pytest.raises(ValueError):
            floor.from_record(bad)


@pytest.fixture
def car(tmp_path, monkeypatch):
    """A practised run directory of car rb2, in an empty workspace."""
    monkeypatch.setenv('RACERBOT_WS', str(tmp_path / 'ws'))
    monkeypatch.setattr(venue, 'DATA_ROOT', None)
    run = tmp_path / 'run'
    run.mkdir()
    (run / 'map.yaml').write_text('image: map.pgm\nresolution: 0.05\norigin: [0, 0, 0]\n')
    for name in ('map.pgm', 'raceline_raw.csv', 'raceline_profiled.csv', 'race_line.json', ramps_file('map.yaml').name):
        (run / name).write_text(name)
    s = session.Session(two_corners(), 2.0, 'model-1', 'rb2')
    laps(s, 8)
    s.write(run)
    race_save.note_practice('rb2', run)
    return run


def test_a_save_is_loaded_back_whole_and_old_ones_stay(car):
    from datetime import datetime, timezone
    first = race_save.save('rb2', 'atrium', 'Sam', now=datetime(2027, 4, 10, 17, tzinfo=timezone.utc))
    second = race_save.save('rb2', 'atrium', 'Sam', now=datetime(2027, 4, 10, 18, tzinfo=timezone.utc))
    assert race_save.resolve('rb2', 'atrium') == second and race_save.saves('rb2', 'atrium') == [second, first]
    race_save.use('rb2', 'atrium', first.name)
    assert race_save.resolve('rb2', 'atrium') == first
    assert ramps_file(first / 'map.yaml').is_file(), 'a save without its ramps is a course the driver thinks is flat'
    assert (first / 'map.pgm').read_text() == 'map.pgm' and session.read(first)['clean_speed'] == 1.5
    with pytest.raises(race_save.SaveError, match='no save'):
        race_save.use('rb2', 'atrium', '../../x')
    with pytest.raises(race_save.SaveError, match='track name'):
        race_save.save('rb2', '../atrium', 'Sam')


def test_a_save_that_changed_or_is_another_cars_is_refused(car, monkeypatch):
    path = race_save.save('rb2', 'atrium', 'Sam')
    assert any('Never race' in w for w in race_save.problems(path, 'rb1'))
    monkeypatch.setattr(race_save, 'floor_digest', lambda c: 'other')
    with pytest.raises(race_save.SaveError, match='measured again'):
        race_save.resolve('rb2', 'atrium')
    monkeypatch.undo()
    (path / 'raceline_profiled.csv').write_text('faster')
    assert any('changed' in w for w in race_save.problems(path, 'rb2'))


def test_too_few_clean_laps_cannot_be_saved(car):
    s = session.Session(two_corners(), 2.0, 'model-1', 'rb2')
    laps(s, 3)
    s.write(car)
    with pytest.raises(race_save.SaveError, match='clean practice laps'):
        race_save.save('rb2', 'atrium', 'Sam')


def test_a_race_is_no_faster_than_practice_proved(car):
    f = floor.from_record(MEASURED)
    assert setup_check.plan('rb2', car, 0.0, False, 'model-1', f).max_speed == 1.5
    with pytest.raises(ValueError, match='faster than clean practice'):
        setup_check.plan('rb2', car, 2.0, False, 'model-1', f)
    with pytest.raises(ValueError, match='another model'):
        setup_check.plan('rb2', car, 0.0, False, 'model-2', f)
    with pytest.raises(ValueError, match='another car'):
        setup_check.plan('rb1', car, 0.0, False, 'model-1', f)
    (car / session.FILE).unlink()
    assert setup_check.plan('rb2', car, 0.0, False, 'model-1', f).max_speed == 1.0
    with pytest.raises(ValueError, match='nobody measured'):
        setup_check.plan('rb2', car, 3.0, True, 'model-1', floor.NONE)
    with pytest.raises(ValueError, match='needs a mapped course'):
        setup_check.plan('rb2', None, 3.0, True, 'model-1', f)


def test_a_floor_it_could_not_stop_on_is_refused_before_it_drives(car):
    """And not by the step up in the middle of practice that asks for too much."""
    slick = floor.from_record({**MEASURED, 'measured.braking': [2.0, 2.0, 2.0]})
    v = slick.guard().fastest()
    assert v * 0.34 + v ** 2 / (2 * 1.8) == pytest.approx(10.0 - 0.1) and slick.guard(max_speed=v - 0.01).problem() is None
    assert slick.guard(max_speed=v + 0.01).problem()
    with pytest.raises(ValueError, match='max_speed:=5.3 or less'):
        setup_check.plan('rb2', car, 6.0, True, 'model-1', slick)
    top = setup_check.plan('rb2', car, 5.3, True, 'model-1', slick).max_speed
    driver(max_speed=1.0, brake=1.8, brake_delay=0.34).with_speed(top)


# --- approval and the Jetson benchmark ---------------------------------------------------------------------------------------------

def model(tmp_path, reports=True, tweak=None):
    w = benchmark.untrained(3)
    name = store.model_id(w)
    folder = tmp_path / 'incoming' / name
    folder.mkdir(parents=True)
    np.savez(folder / 'driver.npz', card=np.array(json.dumps({'spec': inputs.SPEC_VERSION, 'id': name, 'cars': ['rb2']})), **w)
    rng = np.random.default_rng(0)
    blocks = {k: rng.normal(0, 0.5, (16, *s)).astype(np.float32) for k, s in inputs.SHAPES.items()}
    net = Network(w)
    out = [net.step({k: v[i] for k, v in blocks.items()}) for i in range(16)]
    np.savez(folder / 'golden.npz', command=np.array([[o.steering, o.speed] for o in out]) + (tweak or 0.0), **blocks)
    if reports:
        for r in ('race_report.json', 'jetson_rb2.json'):
            (folder / r).write_text(json.dumps({'model': name, 'pass': True}))
    return folder


def test_only_an_approved_model_drives_and_only_its_own_car(tmp_path):
    home = tmp_path / 'drivers'
    folder = model(tmp_path)
    with pytest.raises(store.StoreError, match='not approved'):
        store.load(folder.name, 'rb2', True, home)
    store.approve(folder, 'rb2', 'Sam', drivers=home)
    net, card = store.load('', 'rb2', True, home)
    assert card['id'] == folder.name and isinstance(net, Network)
    with pytest.raises(store.StoreError, match='approved for rb2, not rb1'):
        store.load(folder.name, 'rb1', True, home)
    w = dict(np.load(home / folder.name / 'driver.npz'))
    w['head.act.bias'] = w['head.act.bias'] + 0.1
    np.savez(home / folder.name / 'driver.npz', **w)
    with pytest.raises(store.StoreError, match='not the ones'):
        store.load(folder.name, 'rb2', True, home)


@pytest.mark.parametrize('report, text', [('race_report.json', None), ('jetson_rb2.json', None),
                                          ('jetson_rb2.json', {'pass': False, 'problems': ['too slow']}),
                                          ('race_report.json', {'pass': True, 'model': 'another'})])
def test_a_missing_failed_or_borrowed_report_blocks_driving_but_not_shadow(tmp_path, report, text):
    folder = model(tmp_path)
    if text is None:
        (folder / report).unlink()
    else:
        (folder / report).write_text(json.dumps({'model': folder.name, **text}))
    with pytest.raises(store.StoreError, match=report):
        store.approve(folder, 'rb2', 'Sam', drivers=tmp_path / 'd')
    store.approve(folder, 'rb2', 'Sam', shadow_only=True, drivers=tmp_path / 'd')
    store.load(folder.name, 'rb2', False, tmp_path / 'd')
    with pytest.raises(store.StoreError, match='shadow mode only'):
        store.load(folder.name, 'rb2', True, tmp_path / 'd')


def test_other_answers_than_pytorch_gave_are_refused(tmp_path):
    with pytest.raises(store.StoreError, match='other commands than PyTorch'):
        store.approve(model(tmp_path, tweak=0.01), 'rb2', 'Sam', drivers=tmp_path / 'd')


def test_the_benchmark_gates_fail_one_at_a_time():
    good = {'p99_ms': 8.0, 'worst_ms': 15.0, 'peak_memory_mb': 120.0, 'over_25ms': 0.0, 'free_mb': 1800.0}
    assert benchmark.verdict(good) == []
    for name, bad in (('p99_ms', 15.5), ('worst_ms', 21.0), ('peak_memory_mb', 400.0), ('over_25ms', 0.01), ('free_mb', 500.0),
                      ('p99_ms', math.nan)):
        assert len(benchmark.verdict({**good, name: bad})) == 1, name


def test_the_benchmark_runs_the_final_size():
    w = benchmark.untrained()
    assert Network(w).parameters() == sum(v.size for v in w.values()) and 300_000 < Network(w).parameters() < 400_000
    r = benchmark.run(w, 2.0)
    assert r['ticks'] == 40 and 0.0 < r['median_ms'] <= r['p99_ms'] <= r['worst_ms']
    assert Path('/proc/self/status').exists() is False or 20 < r['memory_mb'] < 4000
