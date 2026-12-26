"""Each car's measured body in the simulator (docs/sim-calibration.md, 2026-11-23 and 2026-12-21).

Runner: python3 -m pytest tools/f1tenth_sim/tests/ (the tool suites line in CLAUDE.md).
"""

import math
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim_fidelity.calibration import Provenance, calibration_for_car, describe  # noqa: E402


def test_cg_follows_the_axle_weights():
    # Oracle: statics. Each axle carries the weight share of the CG's distance from the *other*
    # axle, so front/total = lr/L. Scale readings 1.673 kg front, 2.283 kg rear (2026-11-23).
    cal = calibration_for_car('rb2')
    assert cal.physical_wheelbase == pytest.approx(0.325, abs=1e-9)  # m, tape hub to hub
    assert cal.lf + cal.lr == pytest.approx(0.325, abs=1e-9)  # m
    assert cal.lr / cal.physical_wheelbase == pytest.approx(1.673 / (1.673 + 2.283), abs=1e-9)
    assert cal.mass == pytest.approx(1.673 + 2.283, abs=1e-9)  # kg


@pytest.mark.parametrize('angle', [0.0, 0.2, -0.3, 0.42])
def test_a_command_keeps_its_circle_on_the_real_axles(angle):
    # Oracle: the circle definition the October steering calibration used,
    # radius = 0.36 / tan(command) (docs/hardware-reference.md). On 0.325 m axles the wheels
    # must turn to the angle with that same radius, and so must be smaller unless straight.
    cal = calibration_for_car('rb2')
    physical = cal.physical_steering(angle)
    assert math.tan(physical) / 0.325 == pytest.approx(math.tan(angle) / 0.36, abs=1e-12)  # 1/m
    if angle:
        assert abs(physical) < abs(angle)


def test_car_1_has_its_own_weight_and_tape_values():
    # Oracle: the 2026-12-21 scale photos (4.419 kg whole car, 2.037 kg front and 2.360 kg rear axle,
    # battery in) and tape: 43 cm over both tyres less one 11.5 cm tyre, 29 cm over the tyre edges, LiDAR
    # 23 to 24.5 cm ahead of the rear axle. Front/total = lr/L, as for car 2.
    cal = calibration_for_car('rb1')
    assert cal.mass == pytest.approx(4.419, abs=1e-9)  # kg
    assert cal.physical_wheelbase == pytest.approx(0.43 - 0.115, abs=1e-9)  # m
    assert cal.lr / cal.physical_wheelbase == pytest.approx(2.037 / (2.037 + 2.360), abs=1e-9)
    assert 0.23 <= cal.lidar_offset_x <= 0.245  # m
    assert cal.body_width == pytest.approx(0.29, abs=1e-9)  # m
    assert cal.wheelbase == 0.36  # commands keep meaning the circles they were fitted with


def test_an_assumed_length_is_never_called_measured():
    # Oracle: car 1's bumpers were never measured; the team chose car 2's length (2026-12-24).
    rows = {name: (kind, source) for kind, name, _value, source in describe(calibration_for_car('rb1'))}
    kind, source = rows['body_length']
    assert kind is Provenance.ESTIMATED and 'ASSUMED' in source
    assert rows['mass'][0] is Provenance.MEASURED
    assert rows['yaw_inertia'][0] is Provenance.ESTIMATED


def test_a_car_without_a_measured_axle_distance_steers_unchanged():
    cal = replace(calibration_for_car('rb1'), physical_wheelbase=None)
    assert cal.physical_wheelbase == cal.wheelbase
    for angle in (-0.3, 0.0, 0.25):
        assert cal.physical_steering(angle) == angle


def test_physical_wheelbase_must_be_positive_and_finite():
    cal = calibration_for_car('rb2')
    for bad in (0.0, -0.325, math.nan, math.inf):
        with pytest.raises(ValueError, match='physical_wheelbase must be finite and positive'):
            replace(cal, physical_wheelbase=bad)


@pytest.mark.parametrize('car', ['rb1', 'rb2'])
def test_the_plant_turns_each_command_on_the_calibrated_circle(car):
    # Oracle: kinematic yaw rate u * tan(command) / 0.36 at a crawl (0.5 m/s, about
    # 0.15 m/s^2 lateral, where tyre slip is negligible). Driving the raw command on
    # the real axles instead would turn 11% (0.36 / 0.325) or 14% (0.36 / 0.315) faster.
    pytest.importorskip('f1tenth_gym')
    import slam_rollout as sr
    # Without car 2's fitted trim and slope, which move the circle on purpose.
    cal = replace(calibration_for_car(car), steering_delay_ticks=0, speed_delay_ticks=0, steering_linkage=None)
    command, speed = 0.2, 0.5
    plant = sr.make_plant(cal)
    try:
        state = np.array([sr.ANCHOR[0] + cal.lr, sr.ANCHOR[1], cal.physical_steering(command),
                          speed, 0.0, 0.0, 0.0])
        plant.reset(state[None, [0, 1, 4]], speeds=[speed])
        obs, _ = plant.env.reset(options={'states': state[None, :]})
        plant._observe(obs)
        for _ in range(120):  # 3 s
            plant.step([(command, speed / cal.speed_command_scale)])
        truth = plant.truth(0)
    finally:
        plant.close()
    u = truth[3] * math.cos(truth[6])
    expected = u * math.tan(command) / 0.36
    assert truth[5] == pytest.approx(expected, rel=0.02)  # rad/s, 2%
