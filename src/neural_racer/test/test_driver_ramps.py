"""Ramps, body lean and the depth camera, as the driver sees them: neural_racer/driver/ramps.py, camera.py and what the
guard and core do with them. ROS-free. Expected numbers are worked out here by hand, not taken from the code.

Runner: python3 -m pytest src/neural_racer/test/test_driver_ramps.py -v   (unsourced)
"""
import math

import nr_testutil  # noqa: F401  (puts the source packages on the path)
import numpy as np
import pytest

from neural_racer.driver import camera, core, guard, inputs, ramps
from neural_racer.driver.map_view import Line, MapView
from neural_racer.driver.network import Output
from ramp_support.depth_check import CameraMount, DepthPicture
from ramp_support.geometry import as_array, Ramp

ANGLES = np.linspace(-inputs.FOV / 2, inputs.FOV / 2, 1081)
SLOPE = 0.15
RAMP = as_array([Ramp(x=8.0, y=0.0, yaw=0.0, up=2.0, top=1.0, down=2.0, height=2.0 * SLOPE, width=10.0)])     # across the road
AHEAD = np.array([0.0])
LASER = dict(laser_x=0.26, laser_z=0.11, wheelbase=0.36, reach=10.0)


class Fast:
    """A network that asks for full speed, straight on, and keeps what it was shown."""

    def step(self, o):
        self.seen = o
        return Output(0.0, 9.0, np.zeros((3, 3)))


def look(x, walls=30.0, angles=AHEAD, leaning=0.0, rows=RAMP):
    return ramps.look(rows, np.full(len(angles), walls), x, 0.0, 0.0, angles, leaning=leaning, **LASER)


# --- where the beams come down --------------------------------------------------------------------------------------------

def test_a_level_beam_meets_a_ramp_where_the_ramp_is_as_high_as_the_lidar():
    expected, ground, nose = look(4.0)
    where = 8.0 + 0.11 / SLOPE - (4.0 + 0.26)
    assert nose == 0.0 and expected[0] == pytest.approx(where) and ground[0] == pytest.approx(where)
    assert look(4.0, walls=2.0)[1][0] == math.inf, 'a wall in front of it hides it'


def test_on_the_way_up_the_beams_pass_over_the_wall_and_on_the_way_down_they_meet_the_floor():
    up = look(8.8, walls=8.0)
    assert up[2] == pytest.approx(math.atan(SLOPE), abs=1e-3) and up[0][0] == 10.0 and up[1][0] == math.inf
    down = look(11.6, walls=8.0)                                        # nose down on the last slope: the floor behind its foot
    lens = 2.0 * SLOPE - 0.6 * SLOPE - 0.26 * math.sin(math.atan(SLOPE)) + 0.11 * math.cos(math.atan(SLOPE))
    assert down[2] < 0.0 and down[1][0] == pytest.approx(lens / SLOPE, abs=0.02)


def test_a_leaning_car_sees_the_floor_on_the_low_side_and_over_the_wall_on_the_high_side():
    side = np.array([-math.pi / 2, math.pi / 2])
    tilt = math.radians(5.0)
    expected, ground, _ = look(2.0, walls=3.0, angles=side, leaning=tilt, rows=RAMP[:0])
    assert ground[0] == pytest.approx(0.11 * 1.0 / math.tan(tilt), rel=0.02) and ground[1] == math.inf
    assert expected[1] == 10.0, '3 m away the beam is 37 cm up, over a 30 cm wall'
    assert look(2.0, walls=2.0, angles=side, leaning=tilt, rows=RAMP[:0])[0][1] == 2.0
    assert ramps.lean(4.0, 1.0) == pytest.approx(math.radians(4.0)) and ramps.lean(6.0, -3.0) == pytest.approx(-math.radians(5.5))


def test_only_a_reading_at_the_ground_counts_as_ground():
    ground = np.array([4.0, 4.0, 4.0, np.inf, 0.5])
    got = ramps.is_floor(np.array([4.3, 3.2, 4.3, 4.0, 0.62]), np.array([1, 1, 0, 1, 1]), ground)
    assert got.tolist() == [True, False, False, False, True]


# --- how fast over it ---------------------------------------------------------------------------------------------------------

def straight(length=30.0, speed=5.0, rows=RAMP, y=0.0):
    """A closed line whose first `length` m run straight along the x axis, over the ramp."""
    n, r = int(length / 0.2), 3.0
    a = np.arange(-math.pi / 2, math.pi / 2, 0.2 / r)[1:]
    top = np.column_stack([np.linspace(0, length, n), np.full(n, y)])
    xy = np.vstack([top, np.column_stack([length + r * np.cos(a), y + r + r * np.sin(a)]), (top + [0, 2 * r])[::-1],
                    np.column_stack([-r * np.cos(a), y + r - r * np.sin(a)])])
    return Line(xy, np.full(len(xy), speed), np.full(len(xy), 1.0), np.full(len(xy), 1.0), rows)


def test_the_crest_speed_is_the_one_a_thrown_ball_gives():
    peak = as_array([Ramp(x=8.0, y=0.0, yaw=0.0, up=2.0, top=0.0, down=2.0, height=2.0 * SLOPE, width=2.4)])
    x = np.arange(6.0, 14.0, 0.05)
    slope, bank, most = ramps.along_line(peak, np.column_stack([x, 0 * x]), 0 * x)
    v = most[np.abs(x - 10.0) < 0.1].min()
    t = np.arange(0.0, 1.0, 1e-4)                                       # it leaves the crest along the way up, and falls
    c, s = math.cos(math.atan(SLOPE)), math.sin(math.atan(SLOPE))
    over = v * s * t - 9.81 * t ** 2 / 2 + SLOPE * v * c * t            # height over the way down
    lands = v * c * t[np.flatnonzero(over[1:] < 0)[0]]
    assert lands == pytest.approx(0.5, rel=0.06)
    assert slope[x < 7.9].max() == 0 and slope[(x > 8.1) & (x < 9.9)] == pytest.approx(SLOPE) and not bank.any()
    back = ramps.along_line(peak, np.column_stack([x, 0 * x]), 0 * x + math.pi)[0]
    assert back == pytest.approx(-slope), 'driven the other way round, up is down'
    across = ramps.along_line(peak, np.column_stack([x, 0 * x]), 0 * x + math.pi / 2)
    assert np.abs(across[0]).max() < 1e-9 and across[1][(x > 8.1) & (x < 9.9)] == pytest.approx(-SLOPE), 'up the ramp is to its right'


def test_the_plan_brakes_no_harder_than_a_slope_leaves_it():
    n, step, brake = 300, 0.1, 3.0
    want, slope = np.full(n, 6.0), np.zeros(n)
    want[200:] = 1.0
    slope[150:200] = -SLOPE
    out = ramps.plan_speed(want, slope, np.full(n, np.inf), step, brake)
    down = (out[150] ** 2 - out[199] ** 2) / (2 * step * 49)
    flat = (out[130] ** 2 - out[149] ** 2) / (2 * step * 19)
    assert down == pytest.approx(brake - 9.81 * SLOPE) and flat == pytest.approx(brake)
    assert np.array_equal(ramps.plan_speed(want, 0 * slope, np.full(n, np.inf), step, brake), want), 'a flat course keeps its plan'


# --- the depth picture ------------------------------------------------------------------------------------------------------------

def picture(box=None, stamp=0.0, rows=120, cols=212, free=30.0):
    """What a RealSense 15 cm up sees of a flat floor, with a wide 30 cm box `box` m ahead of the lens."""
    hfov, vfov = math.radians(87.0), math.radians(58.0)
    down = -((rows - 1) / 2 - np.arange(rows)) / (rows / 2) * math.tan(vfov / 2)          # per metre ahead, downwards
    with np.errstate(divide='ignore'):
        z = np.where(down > 0, 0.15 / np.maximum(down, 1e-9), 0.0)
    z[z > free] = 0.0
    if box is not None:
        hits = (0.15 - down * box > 0.0) & (0.15 - down * box < 0.30)
        z = np.where(hits, box, z)
    return DepthPicture(stamp, np.repeat(z[:, None], cols, axis=1), hfov, vfov, CameraMount(0.32, 0.15, 0.0))


def seen(pic, now=0.05, moves=()):
    cam = camera.Camera(0.26)
    for m in moves:
        cam.drove(*m)
    cam.put(pic)
    return cam.look(now)


def test_the_networks_picture_is_the_near_side_of_each_cell():
    z = np.full((24, 16), 4.0)
    z[0:2, 0:2] = [[1.0, 0.0], [np.nan, 3.0]]
    z[2:4, 2:4] = 0.0
    cells = camera.pool(z).reshape(inputs.DEPTH_ROWS, inputs.DEPTH_COLS)
    assert cells[0, 0] == 1.0 and cells[1, 1] == inputs.R_MAX and cells[5, 5] == 4.0
    with pytest.raises(ValueError):
        camera.pool(np.ones((6, 6)))


def test_an_old_picture_says_nothing_and_a_late_one_is_moved_on():
    assert seen(picture(), now=0.3) is None and seen(picture(stamp=1.0), now=0.9) is None
    still = camera.seen_ahead(seen(picture(2.0))[2]())
    moved = camera.seen_ahead(seen(picture(2.0), now=0.1, moves=[(0.05, 3.0, 0.0, 0.1)])[2]())
    assert 1.7 < still <= 2.06 and still - moved == pytest.approx(0.3, abs=1e-6)


def test_what_stands_on_the_ground_is_seen_where_it_stands():
    box, floor = seen(picture(2.0))[2](), seen(picture())[2]()
    at = camera.stands_at(box, np.array([0.0, 0.2, 1.5]))
    assert at[:2] == pytest.approx(2.06, abs=0.16) and at[2] == math.inf, 'and nothing is claimed where it does not look'
    assert not np.isfinite(camera.stands_at(floor, np.array([0.0]))).any() and camera.seen_ahead(floor) > 3.0
    v = camera.stopping_speed(2.4, 3.0, 0.25)
    assert v * 0.25 + v ** 2 / 6.0 == pytest.approx(2.0), 'it stops 40 cm short'


MEETS = 8.0 + 0.11 / SLOPE                      # m along the road where a level beam 11 cm up reaches the ramp
WALLS = np.minimum(5.0 / np.maximum(np.abs(np.sin(ANGLES)), 1e-3), 9.9)      # 5 m to each side


# --- what the car does with it ------------------------------------------------------------------------------------------------

def reads_ramp(distance):
    """A LiDAR reading of a ramp across the whole road ahead."""
    return np.where(np.abs(ANGLES) < 1.2, distance / np.cos(ANGLES), 9.9)


def drive(x, speed=2.0, time_trial=False, cam=None, rows=RAMP, scan=None, **g):
    """The last of 12 ticks standing at x on the straight, the LiDAR reading just what the map and ramp say."""
    empty = np.zeros((240, 800), dtype=bool)
    empty[:20], empty[-20:] = True, True                                # walls 5 m to each side, none ahead for 30 m
    view = MapView(empty, 0.05, -6.0, -6.0, rows)
    cfg = core.DriverConfig(guard.GuardConfig(**{'max_speed': 4.0, 'brake': 3.0, 'max_lateral_accel': 4.0, **g}), time_trial=time_trial)
    d = core.Driver(Fast(), cfg, view, straight(rows=rows))
    beams = np.minimum(reads_ramp(MEETS - x - 0.26) if scan is None else scan, WALLS)
    for _ in range(12):
        out = d.tick(beams, ANGLES, {'speed': speed}, (x, 0.0, 0.0), camera=cam)
    return out, d.net.seen


def test_a_mapped_ramp_is_no_wall_and_an_unmapped_one_is():
    x, meets = 6.0, MEETS - 6.26
    known, shown = drive(x, speed=3.5, time_trial=True, scan=reads_ramp(meets))
    unknown, _ = drive(x, speed=3.5, time_trial=True, scan=reads_ramp(meets), rows=RAMP[:0])
    assert unknown.held_by == 'brake' and unknown.speed < known.speed - 0.5
    floor = shown['scan'][inputs.SCAN.index('floor')]
    assert floor[inputs.N_BINS // 2] == 1.0 and floor[10] == 0.0, 'the network is told which beams are ground'
    nearer, _ = drive(x, speed=3.5, time_trial=True, scan=reads_ramp(meets - 0.8))
    assert nearer.speed < known.speed - 0.5, 'something standing before the ramp is still something'


def test_a_car_may_be_behind_the_crest_unless_nobody_else_can_be_there():
    alone, _ = drive(6.5, time_trial=True)
    blind, _ = drive(6.5)
    assert blind.speed <= core.UNSEEN_CREST < alone.speed
    far, _ = drive(1.0, speed=1.0)
    assert far.speed > core.UNSEEN_CREST, 'far from the ramp nothing changes'


def test_the_camera_lets_it_go_as_fast_as_it_can_see():
    free, _ = drive(6.5, cam=seen(picture()))
    blocked, _ = drive(6.5, cam=seen(picture(1.6)))
    assert free.speed > core.UNSEEN_CREST + 0.5
    room = 1.6 + 0.32 - (0.58 - 0.13)
    assert 0.0 < blocked.speed < math.sqrt(2 * 3.0 * room) and blocked.speed < free.speed - 0.5


def test_going_down_it_counts_on_less_brake():
    line = np.column_stack([np.arange(0, 10.1, 0.2), np.zeros((51, 2)), np.full(51, 0.0), np.full(51, np.inf)])
    beams = np.where(np.abs(ANGLES) < 1.2, 2.5 / np.cos(ANGLES), 9.9)
    flat = guard.check(guard.GuardConfig(max_speed=5.0), 0.0, 5.0, 0.0, 4.0, beams, np.ones(1081), ANGLES, 0.025, line)
    line[:, 3] = -SLOPE
    down = guard.check(guard.GuardConfig(max_speed=5.0), 0.0, 5.0, 0.0, 4.0, beams, np.ones(1081), ANGLES, 0.025, line)
    assert flat.speed - down.speed > 0.4
    free = 2.76 - 0.45 - 0.10
    assert down.speed * 0.25 + down.speed ** 2 / (2 * (3.0 - 9.81 * SLOPE)) <= free + 0.05


def test_a_crest_is_a_speed_limit_like_a_corner():
    line = np.column_stack([np.arange(0, 10.1, 0.2), np.zeros((51, 3)), np.full(51, np.inf)])
    line[10:13, 4] = 2.0                                                # 2 m ahead
    fast, _ = guard.line_speed(guard.GuardConfig(max_speed=6.0, brake=3.0, brake_delay=0.0), line, 3.0, np.full(1081, 12.0),
                               np.ones(1081), ANGLES)
    assert fast == pytest.approx(math.sqrt(2.0 ** 2 + 2 * 3.0 * 2.0), rel=0.02)


def test_what_the_camera_sees_over_the_crest_goes_into_the_scan():
    d = core.Driver(Fast(), core.DriverConfig(guard.GuardConfig(max_speed=4.0)))
    near = np.column_stack([np.arange(0, 10.1, 0.2), np.zeros((51, 2)), np.full(51, SLOPE), np.full(51, np.inf)])
    raw, good, on_floor = np.full(1081, 3.0), np.zeros(1081, dtype=bool), np.ones(1081, dtype=bool)
    _, raw, good, on_floor = d._behind_crests(d.cfg.guard, 2.0, near, seen(picture(1.6)), raw, good, ANGLES, on_floor)
    ahead = np.abs(ANGLES) < 0.15
    assert raw[ahead] == pytest.approx(1.7, abs=0.2) and good[ahead].all() and not on_floor[ahead].any()
    assert (raw[~(np.abs(ANGLES) < 0.6)] == 3.0).all() and on_floor[0]
