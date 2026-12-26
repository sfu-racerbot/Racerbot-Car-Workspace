"""ramp_node's logic without ROS. Pictures are written byte by byte with struct, and the numbers expected are worked by hand."""
import math
import struct

import numpy as np
import pytest

from ramp_support.awareness import AwarenessConfig, RampState
from ramp_support.core import STATE_NAMES, RampCore, RampLimit, picture_from, state_values
from ramp_support.depth_check import CameraMount
from ramp_support.settings import DRIVER_PARAMETERS, check_outputs

MOUNT = CameraMount()
ANGLES = np.radians(np.arange(-135, 135.01, 0.25))
G = 9.81


def packed(rows, code, big=False, pad=0):
    return b''.join(struct.pack(('>' if big else '<') + f'{len(r)}{code}', *r) + b'\xff' * pad for r in rows)


@pytest.mark.parametrize('encoding, code, value, metres', [('16UC1', 'H', 1500, 1.5), ('mono16', 'H', 250, 0.25), ('32FC1', 'f', 2.5, 2.5)])
@pytest.mark.parametrize('big', [False, True])
def test_a_depth_image_is_read_in_metres(encoding, code, value, metres, big):
    rows = [[value, 0, value], [0, value, 0]]
    data = packed(rows, code, big, pad=6)
    step = 3 * struct.calcsize('<' + code) + 6
    p = picture_from(7.0, data, encoding, 2, 3, step, 3.0, 1.0, MOUNT, big)
    assert p.stamp == 7.0
    np.testing.assert_allclose(p.depth, [[metres, 0, metres], [0, metres, 0]], rtol=1e-6)
    # half the width over the focal length: atan(1.5 / 3), and atan(1 / 1) = 45 degrees
    assert p.hfov == pytest.approx(2 * math.atan(0.5)) and p.vfov == pytest.approx(math.pi / 2)


def test_a_big_picture_is_shrunk_evenly():
    image = np.zeros((240, 424), dtype='<u2')
    image[:, 212:] = 1000                 # the right half is 1 m away
    image[120:] += 1000                   # the bottom half a metre further
    p = picture_from(0.0, image.tobytes(), '16UC1', 240, 424, 848, 213.0, 213.0, MOUNT)
    assert p.depth.shape == (120, 106)
    np.testing.assert_allclose(p.depth[:60, :53], 0.0)
    np.testing.assert_allclose(p.depth[:60, 53:], 1.0)
    np.testing.assert_allclose(p.depth[60:, 53:], 2.0)
    assert p.hfov == pytest.approx(2 * math.atan(212 / 213))      # of the whole picture, not the shrunken one


@pytest.mark.parametrize('change', [dict(encoding='rgb8'), dict(fx=0.0), dict(fy=math.nan), dict(fx=math.inf), dict(step=5),
                                    dict(data=b'\0' * 11), dict(height=0), dict(width=0)])
def test_a_picture_that_makes_no_sense_is_refused(change):
    ok = dict(stamp=0.0, data=b'\0' * 12, encoding='16UC1', height=2, width=3, step=6, fx=3.0, fy=3.0, mount=MOUNT)
    picture_from(**ok)
    with pytest.raises(ValueError):
        picture_from(**{**ok, **change})


def flat_floor(height=0.15, rows=60, columns=53, f=30.0):
    """A level floor from a level camera: depth = f * height / (rows below the middle)."""
    down = np.arange(rows) + 0.5 - rows / 2
    with np.errstate(divide='ignore'):
        z = np.where(down > 0, f * height / down, 0.0)
    return np.repeat(np.round(np.where(z < 6.0, z, 0.0) * 1000)[:, None], columns, axis=1).astype('<u2'), f


def level(core, until=1.0):
    for k in range(int(until * 100) + 1):
        core.on_imu(k * 0.01, (0.0, 0.0, G), (0.0, 0.0, 0.0))


def test_a_level_car_with_everything_running_is_left_alone():
    core = RampCore()
    image, f = flat_floor()
    scan = np.full(ANGLES.size, 5.0)
    core.on_odom(1.0, 0.0)
    assert core.on_depth(0.9, image.tobytes(), '16UC1', 60, 53, 106, 0) is False    # no focal length yet
    core.on_camera_info(f, f)
    level(core)
    for at in (0.93, 1.0):
        assert core.on_depth(at, image.tobytes(), '16UC1', 60, 53, 106) is True
    state = core.on_scan(1.0, scan, ANGLES)
    np.testing.assert_array_equal(state.ranges, scan)
    assert state.camera_ok and state.speed_limit > 5.0 and abs(state.nose_up) < 1e-3


@pytest.mark.parametrize('imu_until, depth_until, limit', [(1.0, 1.0, math.inf), (0.8, 1.0, 1.0), (0.8, 0.5, 0.0), (None, None, 0.0),
                                                           (None, 1.0, 1.0)])
def test_a_car_that_lost_its_imu_slows_down_and_stops_when_the_camera_is_gone_too(imu_until, depth_until, limit):
    core = RampCore()
    image, f = flat_floor()
    core.on_camera_info(f, f)
    if imu_until:
        level(core, imu_until)
    if depth_until:
        core.on_depth(depth_until, image.tobytes(), '16UC1', 60, 53, 106)
    assert core.on_scan(1.0, np.full(ANGLES.size, 5.0), ANGLES).speed_limit == limit


def test_a_car_with_no_camera_slows_down_when_it_loses_its_imu():
    core = RampCore(AwarenessConfig(has_depth_camera=False))
    level(core, 0.8)
    assert core.on_scan(0.9, np.full(ANGLES.size, 5.0), ANGLES).speed_limit == math.inf
    assert core.on_scan(1.0, np.full(ANGLES.size, 5.0), ANGLES).speed_limit == 1.0


def test_the_wheel_speed_reaches_the_tilt():
    """Speeding up at 3 m/s2 on the level tips the accelerometer by 17 degrees; the wheels say it is not a slope."""
    told, untold = RampCore(), RampCore()
    for core in (told, untold):
        level(core, 1.0)
        for k in range(1, 101):
            if core is told:
                core.on_odom(0.03 * k, 0.0)
            core.on_imu(1.0 + 0.01 * k, (3.0, 0.0, G), (0.0, 0.0, 0.0))
    assert abs(math.degrees(told.tilt.nose_up)) < 1.0 < abs(math.degrees(untold.tilt.nose_up))


@pytest.mark.parametrize('yaw, x, y', [(0.0, 9.7, 5.0), (math.pi / 2, 10.0, 4.7), (math.pi, 10.3, 5.0)])
def test_the_filters_pose_is_the_lidars_and_the_rules_get_the_rear_axles(yaw, x, y):
    core = RampCore(AwarenessConfig(lidar_x=0.3))
    seen = {}
    core.awareness.process = lambda *a, **k: seen.update(k)
    core.on_laser_pose(3.0, 10.0, 5.0, yaw)
    core.on_scan(3.0, [1.0], [0.0])
    assert seen['pose'] == pytest.approx((3.0, x, y, yaw))


def test_the_state_goes_out_under_its_names():
    state = RampState(np.zeros(1), np.zeros(1), nose_up=0.1, speed_limit=2.0, decel_loss=0.5, on_ramp=True, camera_ok=False)
    assert dict(zip(STATE_NAMES, state_values(state))) == {
        'nose_up': 0.1, 'speed_limit': 2.0, 'decel_loss': 0.5, 'on_ramp': 1.0, 'camera_ok': 0.0}


def limit_of(value, at=10.0):
    limit = RampLimit(0.3)
    limit.update(at, STATE_NAMES, [0.0, value, 0.0, 0.0, 1.0])
    return limit


@pytest.mark.parametrize('value, asked, given', [(2.0, 5.0, 2.0), (2.0, 1.0, 1.0), (math.inf, 5.0, 5.0), (0.0, 5.0, 0.0),
                                                 (-1.0, 5.0, 0.0), (math.nan, 5.0, 0.0), (0.0, -0.5, -0.5)])
def test_a_driver_is_held_to_the_limit(value, asked, given):
    assert limit_of(value).cap(10.1, asked) == given


def test_a_driver_stops_before_the_first_message_after_the_last_and_when_the_clock_jumps_back():
    assert RampLimit().cap(10.0, 3.0) == 0.0
    limit = limit_of(4.0)
    assert limit.cap(10.29, 3.0) == 3.0
    assert limit.cap(10.31, 3.0) == 0.0
    assert limit.cap(9.9, 3.0) == 0.0
    assert limit.cap(10.31, -0.5) == -0.5


def test_a_message_without_a_limit_stops_the_driver():
    limit = RampLimit()
    limit.update(10.0, ['nose_up'], [0.0])
    assert limit.cap(10.0, 3.0) == 0.0


@pytest.mark.parametrize('timeout', [0.0, -1.0, math.nan, math.inf])
def test_a_timeout_that_would_never_stop_is_refused(timeout):
    with pytest.raises(ValueError):
        RampLimit(timeout)


@pytest.mark.parametrize('out, state', [('/drive', '/ramp/state'), ('/scan/ramps', '/ackermann_cmd'), ('/commands/motor/speed', '/s'),
                                        ('/auto_race/Drive', '/s'), ('', '/s'), ('/o', '/'), ('/scan', '/s'), ('scan', '/s'),
                                        ('/o', '/scan'), ('/o', '/o')])
def test_the_node_refuses_outputs_that_could_move_the_car_or_feed_itself(out, state):
    with pytest.raises(ValueError):
        check_outputs('/scan', out, state)


def test_the_drivers_listen_to_what_the_node_publishes():
    import re
    from pathlib import Path
    source = (Path(__file__).resolve().parents[1] / 'ramp_support/ramp_node.py').read_text()
    defaults = dict(re.findall(r"\('(\w+)', '([^']*)'\)", source))
    assert DRIVER_PARAMETERS == {'scan_topic': defaults['out_scan_topic'], 'ramp_topic': defaults['state_topic']}
    check_outputs(defaults['scan_topic'], *DRIVER_PARAMETERS.values())
