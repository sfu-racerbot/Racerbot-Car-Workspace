"""The tilt from IMU and wheels. Every motion here is made up exactly: the readings are what an ideal accelerometer and gyro
feel on it (specific force and turn rate in the car's axes), so the true tilt is known."""
import math

import numpy as np
import pytest

from ramp_support.tilt import G, GravityOut, TiltConfig, TiltEstimator

DT = 0.005
CFG = TiltConfig(imu_x=0.0)


def ride(est, seconds, nose=0.0, left=0.0, accel=0.0, speed=0.0, yaw_rate=0.0, t0=0.0, bias=(0.0, 0.0, 0.0), last=(0.0, 0.0)):
    """Drive for ``seconds``. nose and left: rad, numbers or functions of time; returns (time, speed, attitude) at the end."""
    f = lambda v, t: v(t) if callable(v) else v       # noqa: E731
    n0, l0 = last
    v = speed
    for k in range(1, int(round(seconds / DT)) + 1):
        t = k * DT
        n, l = f(nose, t), f(left, t)                 # noqa: E741
        v += accel * DT
        acc = (accel + G * math.sin(n), v * yaw_rate + G * math.cos(n) * math.sin(l), G * math.cos(n) * math.cos(l))
        dn, dl = (n - n0) / DT, (l - l0) / DT
        gyro = (dl + yaw_rate * math.sin(n) + bias[0],
                -dn * math.cos(l) + yaw_rate * math.sin(l) * math.cos(n) + bias[1],
                yaw_rate * math.cos(n) * math.cos(l) + dn * math.sin(l) + bias[2])
        est.update(t0 + t, acc, gyro, v)
        n0, l0 = n, l
    return t0 + seconds, v, (n0, l0)


def standing():
    est = TiltEstimator(CFG)
    t, v, a = ride(est, 0.5)
    return est, t


def rolling(speed=1.5):
    """Stood still, sped up on level ground, and settled."""
    est, t = standing()
    t, _, _ = ride(est, 1.0, accel=speed, t0=t)
    t, _, _ = ride(est, 1.0, speed=speed, t0=t)
    return est, t


def test_level_and_still_reads_zero():
    est, _ = standing()
    assert est.nose_up == pytest.approx(0.0, abs=1e-9) and est.left_up == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize('degrees', [8.5, -8.5, 14.0])
def test_a_slope_is_read_as_the_car_drives_onto_it(degrees):
    """Up (or down) in 0.25 s, 1.5 s on the slope: within half a degree all the way, and back to level after."""
    est, t = rolling()
    top = math.radians(degrees)
    t, v, a = ride(est, 0.25, nose=lambda s: top * min(s / 0.25, 1.0), speed=1.5, t0=t)
    assert est.nose_up == pytest.approx(top, abs=math.radians(0.5))
    t, v, a = ride(est, 0.75, nose=top, speed=1.5, t0=t, last=a)
    assert est.nose_up == pytest.approx(top, abs=math.radians(0.5))
    t, v, a = ride(est, 0.25, nose=lambda s: top * (1 - min(s / 0.25, 1.0)), speed=1.5, t0=t, last=a)
    assert est.nose_up == pytest.approx(0.0, abs=math.radians(0.7))


def test_speeding_up_is_not_a_slope():
    """3 m/s^2 for 1 s tips a bare accelerometer 17 degrees."""
    est, t = standing()
    ride(est, 1.0, accel=3.0, t0=t)
    assert abs(est.nose_up) < math.radians(0.5)
    assert math.degrees(math.atan2(3.0, G)) > 16


def test_cornering_is_not_a_lean():
    """4 m/s^2 of cornering for 2 s tips a bare accelerometer 22 degrees sideways."""
    est, t = standing()
    t, v, a = ride(est, 1.0, accel=2.0, t0=t)
    ride(est, 2.0, speed=2.0, yaw_rate=2.0, t0=t, last=a)
    assert abs(est.left_up) < math.radians(1.0) and abs(est.nose_up) < math.radians(0.5)


def test_slope_while_turning():
    est, t = rolling()
    top = math.radians(8.5)
    t, v, a = ride(est, 0.3, nose=lambda s: top * min(s / 0.3, 1.0), speed=1.5, yaw_rate=1.0, t0=t)
    assert est.nose_up == pytest.approx(top, abs=math.radians(0.7))
    assert est.left_up == pytest.approx(0.0, abs=math.radians(0.7))


def test_a_gyro_that_drifts_stays_bounded():
    """0.005 rad/s of bias is 17 degrees after a minute, integrated alone."""
    est, t = standing()
    ride(est, 60.0, speed=1.0, bias=(0.005, 0.005, 0.0), t0=t)
    assert abs(est.nose_up) < math.radians(1.6) and abs(est.left_up) < math.radians(1.6)
    assert max(abs(v) for v in est.raw) < math.radians(3.0)          # the accelerometer holds it to bias x 8 s


def test_a_mount_that_is_not_level_is_zeroed_standing():
    est = TiltEstimator(CFG)
    ride(est, 0.5, nose=0.04, left=-0.03, last=(0.04, -0.03))
    assert est.nose_up == pytest.approx(0.0, abs=1e-6)
    assert est.raw[0] == pytest.approx(0.04, abs=1e-6) and est.raw[1] == pytest.approx(-0.03, abs=1e-6)


def test_broken_samples_change_nothing():
    est, t = standing()
    ride(est, 0.3, nose=lambda s: 0.1 * min(s / 0.2, 1.0), speed=1.0, t0=t)
    before = est.nose_up
    for bad in (math.nan, math.inf):
        assert est.update(t + 0.31, (bad, 0, G), (0, 0, 0), 1.0)
        assert est.update(t + 0.31, (0, 0, G), (0, bad, 0), 1.0)
        assert est.update(t + 0.31, (0, 0, G), (0, 0, 0), bad)
    est.update(t + 0.1, (0, 0, G), (9, 9, 9), 1.0)             # an old sample
    est.update(t + 0.3, (0, 0, G), (9, 9, 9), 1.0)             # the same time again
    assert est.nose_up == before


def test_a_hit_does_not_pull_the_tilt():
    """100 ms of 40 m/s^2 sideways is outside anything gravity could be."""
    est, t = standing()
    for k in range(1, 21):
        est.update(t + k * DT, (0.0, 40.0, G), (0, 0, 0), 0.0)
    assert est.left_up == pytest.approx(0.0, abs=1e-9)


def test_a_gap_starts_again_from_gravity():
    est, t = standing()
    tilted = (G * math.sin(0.1), 0.0, G * math.cos(0.1))
    est.update(t + 1.0, tilted, (0, 0, 0), 0.0)
    assert est.nose_up == pytest.approx(0.1, abs=1e-6)         # and the level learnt before the gap still holds


def test_not_ready_before_it_has_stood_still():
    est = TiltEstimator(CFG)
    assert not est.update(0.0, (0, 0, 25.0), (0, 0, 0), 0.0)
    assert not est.ready


class Ideal(GravityOut):
    """Stands in for the estimator in ride(): notes how far the cleaned reading is from the car's true acceleration."""
    truth, off = 0.0, ()

    def update(self, t, acc, gyro, v):
        self.off += (self(t, acc, gyro, v) - self.truth,)


@pytest.mark.parametrize('degrees', [8.5, -8.5])
def test_a_slope_comes_out_of_the_forward_reading(degrees):
    nose, out = math.radians(degrees), Ideal(CFG)
    t, v, last = ride(out, 0.5)
    t, v, last = ride(out, 0.25, nose=lambda s: nose * s / 0.25, speed=1.5, t0=t, last=last)
    out.truth, out.off = 1.0, ()
    ride(out, 1.0, nose=nose, accel=1.0, speed=v, t0=t, last=last)
    assert max(map(abs, out.off)) < 0.25             # with the slope left in it would be 1.45


def test_on_the_flat_the_reading_is_the_accelerometers_own():
    """3 degrees is what a flat floor and a crooked mount can look like: not taken for a slope."""
    out = GravityOut(CFG)
    out(0.0, (0.0, 0.0, G), (0.0, 0.0, 0.0), 1.0)
    for k in range(1, 21):
        turn = (0.0, -math.radians(3.0) / 0.1, 0.0)
        reading = out(k * 0.005, (0.7, 0.0, G), turn, 1.0)
        assert reading == 0.7
    assert math.degrees(out.tilt.nose_up) > 2.5


def test_the_gyro_leads_and_the_accelerometer_only_corrects():
    """With the accelerometer saying level throughout, a real turn of the nose must still come through."""
    est, t = standing()
    for k in range(1, 41):
        est.update(t + k * DT, (0.0, 0.0, G), (0.0, -0.5, 0.0), 0.0)
    assert np.degrees(est.nose_up) == pytest.approx(np.degrees(0.1), abs=0.3)


@pytest.mark.parametrize('degrees', [8.5, -8.5, 5.0])
def test_a_car_standing_on_a_slope_for_a_minute_still_knows_it(degrees):
    est, t = standing()
    nose = math.radians(degrees)
    t, _, last = ride(est, 0.5, nose=lambda s: nose * min(s / 0.4, 1.0), speed=1.0, t0=t)
    ride(est, 60.0, nose=nose, t0=t, last=last)
    assert math.degrees(est.nose_up) == pytest.approx(degrees, abs=0.7)


def test_a_small_offset_is_still_learned_standing():
    est, t = standing()
    t, _, last = ride(est, 0.5, nose=lambda s: math.radians(2.0) * min(s / 0.4, 1.0), speed=1.0, t0=t)
    ride(est, 60.0, nose=math.radians(2.0), t0=t, last=last)
    assert abs(math.degrees(est.nose_up)) < 0.1


def test_one_that_was_started_on_a_slope_finds_level_again_while_driving():
    est = TiltEstimator(CFG)
    t, _, last = ride(est, 0.5, nose=math.radians(8.5))
    assert abs(est.nose_up) < 1e-6                              # it took the slope for level ground
    t, _, last = ride(est, 0.5, nose=lambda s: math.radians(8.5) * (1 - min(s / 0.4, 1.0)), speed=1.0, t0=t, last=last)
    ride(est, 60.0, speed=1.0, t0=t, last=last)
    assert abs(math.degrees(est.nose_up)) < 0.5
