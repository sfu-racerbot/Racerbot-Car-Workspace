"""What the drivers are given on and around a ramp. The scans are drawn here from plane geometry (a level corridor 1.5 m wide,
the 15 % test ramp across it), the camera's view is written down by hand, and the numbers expected are the rules'."""
import math

import numpy as np
import pytest

from ramp_support.awareness import CAMERA, KEPT, MAP, OVER_WALL, SEEN, TILT, AwarenessConfig, RampAwareness
from ramp_support.depth_check import GroundView
from ramp_support.geometry import Ramp
from ramp_support.zones import G, RampZones

ANGLES = np.radians(np.arange(-135, 135.01, 0.25))
AHEAD = int(np.argmin(np.abs(ANGLES)))
CAR2, CAR1 = AwarenessConfig(), AwarenessConfig(has_depth_camera=False, unconfirmed_speed=1.0, lidar_height=0.14)
TILT_85 = math.radians(8.53)


def corridor(floor=None, thing=None):
    """Side walls at +/- 0.75 m, an end wall at 12 m; ``floor``: a line right across at that distance; ``thing``: (distance,
    half width) of something standing in the middle."""
    with np.errstate(divide='ignore'):
        r = np.minimum(np.where(np.abs(np.sin(ANGLES)) > 1e-9, 0.75 / np.abs(np.sin(ANGLES)), np.inf),
                       np.where(np.cos(ANGLES) > 1e-9, 12.0 / np.cos(ANGLES), np.inf))
        for at, half in [(floor, 9.0)] * (floor is not None) + [thing] * (thing is not None):
            across = np.where(np.cos(ANGLES) > 1e-9, at / np.cos(ANGLES), np.inf)
            r = np.where((across < r) & (np.abs(across * np.sin(ANGLES)) <= half), across, r)
    return r


def view(stamp=0.0, free=3.0, obstacle=math.inf, bend=0.0, blocked=()):
    """Twenty-one 4 degree sectors in the corridor, its side walls included. ``blocked``: {sector angle in degrees: obstacle
    distance}, nearest sector."""
    a = np.radians(np.arange(-40, 41, 4.0))
    with np.errstate(divide='ignore'):
        wall = np.where(np.abs(a) > 1e-9, 0.75 / np.abs(np.sin(a)), np.inf)
    o = np.where(wall < free, wall, float(obstacle))
    f = np.minimum(float(free), wall)
    for deg, at in dict(blocked).items():
        i = int(np.argmin(np.abs(np.degrees(a) - deg)))
        o[i], f[i] = at, min(f[i], at)
    return GroundView(stamp=stamp, angles=a, free=f, obstacle=o, bend=bend)


def seeing(v, cfg=CAR2, zones=None):
    aware = RampAwareness(cfg, zones)
    aware._view = v
    return aware


def stopping(room, decel, delay=0.30, reserve=0.40):
    """Speed from which ``delay`` s of coasting and then ``decel`` end ``reserve`` m short of ``room``."""
    v = np.linspace(0, 10, 100001)
    return v[np.searchsorted(v * delay + v * v / (2 * decel), room - reserve)]


# --- nothing without evidence ------------------------------------------------------------------------------------------

def test_a_flat_corridor_passes_through_untouched():
    scan = corridor()
    out = seeing(view()).process(0.0, scan, ANGLES, 2.0, tilt=(0.0, 0.0))
    np.testing.assert_array_equal(out.ranges, scan)
    assert out.speed_limit == math.inf and out.decel_loss == 0.0 and np.all(out.kind == KEPT) and not out.on_ramp


@pytest.mark.parametrize('cfg', [CAR2, AwarenessConfig(has_depth_camera=False)])
def test_with_no_camera_picture_a_wall_across_the_track_stays_one(cfg):
    scan = corridor(floor=1.5)
    out = RampAwareness(cfg).process(0.0, scan, ANGLES, 2.0, tilt=(0.0, 0.0))
    np.testing.assert_array_equal(out.ranges, scan)


# --- the camera --------------------------------------------------------------------------------------------------------

def test_a_ramp_the_camera_sees_over_is_cleared():
    out = seeing(view(free=3.0)).process(0.0, corridor(floor=1.5), ANGLES, 2.0, tilt=(0.0, 0.0))
    assert out.kind[AHEAD] == CAMERA and out.ranges[AHEAD] == math.inf
    walls = np.abs(ANGLES) > math.radians(45)
    np.testing.assert_array_equal(out.ranges[walls], corridor(floor=1.5)[walls])
    assert out.speed_limit == pytest.approx(stopping(3.0, 3.0), abs=0.01)


def test_the_camera_must_see_past_the_return():
    scan = corridor(floor=1.5)
    out = seeing(view(free=1.65)).process(0.0, scan, ANGLES, 2.0)
    np.testing.assert_array_equal(out.ranges, scan)


def test_a_car_on_the_ramp_stays_in_the_scan():
    """Its tail 2.2 m out, 0.7 m behind the point where the beams meet the ramp: that is where the car reads."""
    v = view(free=3.0, blocked={0: 2.2, -4: 2.2, 4: 2.2})
    out = seeing(v).process(0.0, corridor(floor=1.5), ANGLES, 2.0, tilt=(0.0, 0.0))
    assert out.ranges[AHEAD] == pytest.approx(2.2)
    assert out.speed_limit == pytest.approx(stopping(2.2, 3.0), abs=0.01)


def test_something_standing_at_the_return_is_not_cleared():
    v = view(free=1.4, obstacle=1.45)
    scan = corridor(floor=1.5)
    out = seeing(v).process(0.0, scan, ANGLES, 2.0)
    np.testing.assert_array_equal(out.ranges[np.abs(ANGLES) < 0.4], scan[np.abs(ANGLES) < 0.4])


@pytest.mark.parametrize('age, cleared', [(0.24, True), (0.26, False), (-0.05, False)])
def test_an_old_picture_says_nothing(age, cleared):
    out = seeing(view(stamp=5.0)).process(5.0 + age, corridor(floor=1.5), ANGLES, 0.0)
    assert out.camera_ok is cleared
    assert (out.ranges[AHEAD] == math.inf) == cleared


def test_a_few_beams_at_a_walls_edge_are_not_a_ramp():
    scan = corridor()
    v = view(free=0.0)
    v.free[10:12] = 4.4                       # the camera sees far in one narrow direction
    scan[AHEAD + 2:AHEAD + 5] = 3.0
    out = seeing(v).process(0.0, scan, ANGLES, 2.0, tilt=(0.0, 0.0))
    np.testing.assert_array_equal(out.ranges, scan)
    assert out.speed_limit == math.inf


def test_what_was_seen_comes_nearer_as_the_car_drives():
    """A picture showing 3 m free, 0.2 s and 0.4 m ago, is 2.6 m of ground."""
    aware = seeing(view(stamp=0.0, free=3.0))
    for k in range(9):
        out = aware.process(k * 0.025, corridor(floor=1.5), ANGLES, 2.0, tilt=(k * 0.025, 0.0))
    assert out.speed_limit == pytest.approx(stopping(2.6, 3.0), abs=0.02)


# --- near a ramp, what the LiDAR looks over ----------------------------------------------------------------------------

def test_a_car_the_lidar_looks_over_is_put_in_the_scan():
    """Climbing, every beam ahead is far over the car standing past the top; the camera sees it 1.2 m out."""
    v = view(free=1.2, blocked={0: 1.2, 4: 1.2, -4: 1.2})
    out = seeing(v).process(0.0, corridor(), ANGLES, 1.5, tilt=(0.0, TILT_85))
    assert out.kind[AHEAD] == SEEN and out.ranges[AHEAD] == pytest.approx(1.2)
    assert out.on_ramp


def test_on_a_flat_floor_the_camera_adds_nothing():
    v = view(free=1.2, blocked={0: 1.2, 4: 1.2, -4: 1.2})
    scan = corridor()
    out = seeing(v).process(0.0, scan, ANGLES, 1.5, tilt=(0.0, 0.0))
    np.testing.assert_array_equal(out.ranges, scan)


def test_the_ramp_is_remembered_for_three_metres():
    aware = seeing(view(stamp=0.0))
    aware.process(0.0, corridor(floor=1.5), ANGLES, 2.0, tilt=(0.0, 0.0))
    limits, t = [], 0.0
    while t < 2.0:
        t = round(t + 0.05, 3)
        aware._view = view(stamp=t)
        aware._view_travel = 0.0
        limits.append((2.0 * t, aware.process(t, corridor(), ANGLES, 2.0, tilt=(t, 0.0)).speed_limit))
    last = max(d for d, limit in limits if limit < math.inf)
    assert last == pytest.approx(3.0, abs=0.11)


def test_two_bent_pictures_make_a_ramp_and_one_does_not():
    class Picture:
        def __init__(self, stamp, bend):
            self.stamp, self.bend = stamp, bend
    import ramp_support.awareness as module
    real = module.ground_view
    try:
        module.ground_view = lambda p, x, c: view(stamp=p.stamp, bend=p.bend)
        for bends, expected in (((0.0, 0.2), False), ((0.2, 0.2), True), ((0.2, 0.0), False), ((0.035, 0.035), False), ((0.045, 0.045), True)):
            aware = RampAwareness(CAR2)
            for k, bend in enumerate(bends):
                aware.on_depth(Picture(0.07 * (k + 1), bend))
            out = aware.process(0.15, corridor(), ANGLES, 1.0, tilt=(0.15, 0.0))
            assert (out.speed_limit < math.inf) is expected, bends
    finally:
        module.ground_view = real


@pytest.mark.parametrize('nose, limit', [(TILT_85, 0.0), (-TILT_85, 0.0), (0.0, 1.0)])
def test_the_camera_going_quiet_on_a_ramp_stops_the_car(nose, limit):
    aware = seeing(view(stamp=0.0))
    aware.process(0.0, corridor(floor=1.5), ANGLES, 1.0)
    out = aware.process(0.4, corridor(floor=1.5), ANGLES, 1.0, tilt=(0.4, nose))
    assert out.speed_limit == limit
    assert out.ranges[AHEAD] == pytest.approx(1.5)


# --- the tilt ----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('nose, loss', [(-TILT_85, G * math.sin(TILT_85)), (TILT_85, 0.0), (math.radians(-3), 0.0), (-0.5, 2.5)])
def test_braking_lost_to_the_slope(nose, loss):
    out = seeing(view()).process(0.0, corridor(), ANGLES, 1.0, tilt=(0.0, nose))
    assert out.decel_loss == pytest.approx(loss, abs=1e-6)


def test_going_down_the_speed_allows_for_the_slope():
    out = seeing(view(free=2.5)).process(0.0, corridor(), ANGLES, 1.0, tilt=(0.0, -TILT_85))
    assert out.speed_limit == pytest.approx(stopping(2.5, 3.0 - G * math.sin(TILT_85)), abs=0.01)


@pytest.mark.parametrize('tilt', [None, (-1.0, TILT_85), (0.0, math.nan)])
@pytest.mark.parametrize('cfg, pictures, limit', [(CAR2, True, 1.0), (CAR2, False, 0.0), (CAR1, False, 1.0)])
def test_an_old_or_broken_tilt_is_not_used_and_holds_the_speed(tilt, cfg, pictures, limit):
    aware = seeing(view(), cfg) if pictures else RampAwareness(cfg)
    out = aware.process(0.0, corridor(), ANGLES, 1.0, tilt=tilt)
    assert out.nose_up == 0.0 and out.speed_limit == limit


def test_an_unmarked_crest_is_taken_slowly():
    out = seeing(view(free=6.0)).process(0.0, corridor(), ANGLES, 3.0, tilt=(0.0, TILT_85))
    assert out.speed_limit == 2.0


# --- cars without a camera ---------------------------------------------------------------------------------------------

def down_the_ramp(thing=None, cfg=CAR1):
    """0.5 m up the slope, nose down 8.5 degrees: the level floor crosses the beams (0.14 + height) / sin(8.5) ahead."""
    aware = RampAwareness(cfg)
    for k in range(20):                          # climbed 0.12 m at 1 m/s, so it knows how high it is
        aware.process(k * 0.05, corridor(), ANGLES, 1.0, tilt=(k * 0.05, math.asin(0.12)))
    floor = (0.14 + 0.075) / math.sin(TILT_85)
    return aware.process(1.0, corridor(floor=floor, thing=thing), ANGLES, 1.0, tilt=(1.0, -TILT_85)), floor


def test_the_tilt_clears_the_level_floor_and_holds_the_speed():
    out, floor = down_the_ramp()
    assert floor < 2.0
    assert out.kind[AHEAD] == TILT and out.ranges[AHEAD] == math.inf
    assert out.speed_limit == 1.0


@pytest.mark.parametrize('cfg', [AwarenessConfig(lidar_height=0.14, unconfirmed_speed=1.0),
                                 AwarenessConfig(lidar_height=0.14, has_depth_camera=False)])
def test_a_car_with_a_camera_waits_for_it_and_a_car_without_one_is_not_asked_to_guess(cfg):
    out, floor = down_the_ramp(cfg=cfg)
    assert out.ranges[AHEAD] == pytest.approx(floor) and np.all(out.kind == KEPT)
    assert out.speed_limit == (0.0 if cfg.has_depth_camera else math.inf)


def test_a_box_before_the_floor_line_stays():
    out, _ = down_the_ramp(thing=(0.8, 0.15))
    assert out.ranges[AHEAD] == pytest.approx(0.8) and out.kind[AHEAD] == KEPT


def test_a_level_car_never_clears_by_tilt():
    scan = corridor(floor=1.5)
    out = RampAwareness(CAR1).process(0.0, scan, ANGLES, 1.0, tilt=(0.0, math.radians(-2)))
    np.testing.assert_array_equal(out.ranges, scan)


RAMP = Ramp(x=0.0, y=0.0, yaw=0.0, up=1.2, top=1.0, down=1.2, height=0.18, width=2.0)


def test_a_marked_ramp_clears_the_face_where_it_should_be():
    lidar = -1.0 + CAR1.lidar_x
    face = -lidar + 0.14 / 0.15
    aware = RampAwareness(CAR1, RampZones([RAMP]))
    out = aware.process(0.0, corridor(floor=face), ANGLES, 1.0, pose=(0.0, -1.0, 0.0, 0.0))
    assert out.kind[AHEAD] == MAP and out.ranges[AHEAD] == math.inf and out.speed_limit == 1.0
    near = corridor(floor=face * 0.7)
    out = RampAwareness(CAR1, RampZones([RAMP])).process(0.0, near, ANGLES, 1.0, pose=(0.0, -1.0, 0.0, 0.0))
    np.testing.assert_array_equal(out.ranges, near)            # 30 % nearer than the ramp's face: something else


@pytest.mark.parametrize('pose', [None, (-1.0, -1.0, 0.0, 0.0), (0.0, math.nan, 0.0, 0.0), (0.0, -9.0, 0.0, 0.0)])
def test_without_a_fresh_position_near_it_the_map_clears_nothing(pose):
    scan = corridor(floor=-(-1.0 + CAR1.lidar_x) + 0.14 / 0.15)
    out = RampAwareness(CAR1, RampZones([RAMP])).process(0.0, scan, ANGLES, 1.0, pose=pose)
    np.testing.assert_array_equal(out.ranges, scan)


def test_a_marked_ramp_limits_the_speed_for_its_crest():
    aware = seeing(view(free=9.0), zones=RampZones([RAMP]))
    out = aware.process(0.0, corridor(), ANGLES, 3.0, pose=(0.0, 1.0, 0.0, 0.0), tilt=(0.0, TILT_85))
    assert out.speed_limit == pytest.approx(RampZones([RAMP]).speed_limit(1.0, 0.0, 0.0))
    assert np.any(out.kind == OVER_WALL)


# --- broken input ------------------------------------------------------------------------------------------------------

def test_broken_ranges_stay_as_they_are():
    scan = corridor(floor=1.5)
    scan[AHEAD - 3:AHEAD + 3] = [math.nan, math.inf, -1.0, 0.0, -math.inf, math.nan]
    out = seeing(view()).process(0.0, scan, ANGLES, math.nan, yaw_rate=math.inf)
    np.testing.assert_array_equal(out.ranges[AHEAD - 3:AHEAD + 3], scan[AHEAD - 3:AHEAD + 3])


def test_nothing_nearer_than_35_cm_is_ever_cleared():
    scan = corridor(floor=0.34)
    out = seeing(view(free=3.0)).process(0.0, scan, ANGLES, 0.5)
    close = scan < 0.35
    np.testing.assert_array_equal(out.ranges[close], scan[close])


def test_a_scan_and_angles_that_do_not_match_are_refused():
    with pytest.raises(ValueError):
        RampAwareness().process(0.0, np.ones(10), ANGLES, 0.0)


@pytest.mark.parametrize('camera, limit', [(True, 3.0), (False, math.inf)])
def test_a_top_speed_holds_a_car_with_a_camera_on_the_flat_too(camera, limit):
    aware = seeing(view(), AwarenessConfig(has_depth_camera=camera, top_speed=3.0))
    assert aware.process(0.0, corridor(), ANGLES, 2.0, tilt=(0.0, 0.0)).speed_limit == limit


@pytest.fixture
def filmed(monkeypatch):
    """A car standing on the slope, shown one ready-made view per picture."""
    import ramp_support.awareness as module
    monkeypatch.setattr(module, 'ground_view', lambda picture, x, c: picture)
    aware = RampAwareness(CAR2)

    def show(t, speed=0.0, **what):
        aware.on_depth(view(stamp=t, **what))
        return aware.process(t, corridor(), ANGLES, speed, tilt=(t, TILT_85)).speed_limit
    return show


def test_a_car_close_ahead_that_the_camera_loses_is_still_there_for_two_seconds(filmed):
    blocked = dict(blocked=[(0, 0.45)])
    assert filmed(0.0, **blocked) == 0.0
    assert filmed(1.0) == 0.0
    assert filmed(1.9) == 0.0
    assert filmed(2.1) > 1.0
    assert filmed(2.2, **blocked) == 0.0 and filmed(4.1) == 0.0       # seen again: two more seconds


@pytest.mark.parametrize('where', [(0, 0.75), (24, 0.45)])
def test_something_further_off_or_beside_the_path_is_not_held(filmed, where):
    filmed(0.0, blocked=[where])
    assert filmed(0.1) > 1.0


def test_backing_away_lets_go_of_it(filmed):
    filmed(0.0, blocked=[(0, 0.45)])
    for k in range(1, 6):
        limit = filmed(0.1 * k, speed=-0.5)
    assert limit > 1.0                                                # 0.25 m further back it is 0.70 m away
