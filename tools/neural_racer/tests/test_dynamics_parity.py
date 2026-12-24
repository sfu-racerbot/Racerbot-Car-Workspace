"""GPU simulator dynamics and actuation vs. the CPU referee's own code.

Runner: PYTHONPATH=<torch> python3 -m pytest tools/neural_racer/tests/test_dynamics_parity.py -v
(needs PyTorch, and the pinned gym in .sim/ from tools/f1tenth_sim/setup.sh; runs on CPU).

Oracles, all independent implementations: gym's numba vehicle_dynamics_st,
steering_constraint, accl_constraints, pid_accl; sim_fidelity's
SteeringServo, GripEnvelope and FidelityPlant._measured_speed_loop. Plan,
Phase 3: no training result counts until these pass.
"""
import math

import conftest  # noqa: F401
import numpy as np
import pytest
import torch

from neural_racer_train import fidelity
from neural_racer_train.gpu_sim import actuation, dynamics
from neural_racer_train.gpu_sim.params import BatchParams, CarParams, from_calibration

pytestmark = pytest.mark.skipif(not fidelity.gym_available(),
                                reason='needs the pinned gym: run tools/f1tenth_sim/setup.sh')


@pytest.fixture(scope='module')
def gym():
    fidelity.ensure_paths()
    from f1tenth_gym.envs.dynamic_models import single_track, utils
    from f1tenth_gym.envs.dynamic_models import F1TENTH_VEHICLE_PARAMETERS
    return single_track, utils, F1TENTH_VEHICLE_PARAMETERS


def _gym_param_vector(p: CarParams):
    """The 16-entry vector gym's vehicle_dynamics_st reads, in its order."""
    return np.array([p.mu, p.C_Sf, p.C_Sr, p.lf, p.lr, p.h, p.m, p.I,
                     p.steering_max_right, p.steering_max_left,
                     -p.steering_rate_max, p.steering_rate_max,
                     p.v_switch, p.a_max, p.gym_v_min, p.gym_v_max], dtype=np.float64)


def _states(n, rng):
    x = np.zeros((n, 7))
    x[:, 0:2] = rng.uniform(-5, 5, (n, 2))
    x[:, 2] = rng.uniform(-0.45, 0.45, n)
    x[:, 3] = np.concatenate([rng.uniform(-0.3, 0.49, n // 4), rng.uniform(0.51, 7.0, n - n // 4)])
    x[:, 4] = rng.uniform(-math.pi, math.pi, n)
    x[:, 5] = rng.uniform(-3, 3, n)
    x[:, 6] = rng.uniform(-0.3, 0.3, n)
    u = np.stack([rng.uniform(-5, 5, n), rng.uniform(-12, 12, n)], axis=1)
    return x, u


def test_derivative_matches_gym_both_branches(gym):
    single_track, _, _ = gym
    p = CarParams()
    vec = _gym_param_vector(p)
    rng = np.random.default_rng(0)
    x, u = _states(400, rng)
    bp = BatchParams.constant(p, 400, 'cpu', dtype=torch.float64)
    ours = dynamics.st_derivative(torch.tensor(x), torch.tensor(u), bp).numpy()
    theirs = np.array([single_track.vehicle_dynamics_st(x[i], u[i], vec) for i in range(400)])
    assert np.allclose(ours, theirs, rtol=1e-9, atol=1e-9)


def test_constraints_match_gym(gym):
    _, utils, _ = gym
    rng = np.random.default_rng(1)
    T = lambda v: torch.tensor(v, dtype=torch.float64)   # noqa: E731
    for _ in range(300):
        d, sv = rng.uniform(-0.6, 0.6), rng.uniform(-6, 6)
        ours = dynamics.steering_constraint(T(d), T(sv), -0.388, 0.401, -3.2, 3.2)
        assert float(ours) == pytest.approx(utils.steering_constraint(d, sv, -0.388, 0.401, -3.2, 3.2), abs=1e-12)
        v, a = rng.uniform(-6, 22), rng.uniform(-15, 15)
        ours = dynamics.accl_constraints(T(v), T(a), 7.319, 5.4, -5.0, 20.0)
        assert float(ours) == pytest.approx(utils.accl_constraints(v, a, 7.319, 5.4, -5.0, 20.0), abs=1e-12)
        cmd = rng.uniform(-6, 7)
        ours = dynamics.pid_accl(T(cmd), T(v), 5.4, 20.0, -5.0)
        assert float(ours) == pytest.approx(utils.pid_accl(cmd, v, 5.4, 20.0, -5.0), abs=1e-12)


def test_rk4_matches_gym_integrator(gym):
    single_track, _, _ = gym
    fidelity.ensure_paths()
    from f1tenth_gym.envs.integrators import rk4_integration
    p = CarParams()
    vec = _gym_param_vector(p)
    x, u = _states(50, np.random.default_rng(2))
    bp = BatchParams.constant(p, 50, 'cpu', dtype=torch.float64)
    ours = dynamics.rk4(torch.tensor(x), torch.tensor(u), bp, 0.005).numpy()
    theirs = np.array([rk4_integration(single_track.vehicle_dynamics_st, x[i], u[i], 0.005, vec)
                       for i in range(50)])
    assert np.allclose(ours, theirs, rtol=1e-9, atol=1e-9)


def test_servo_matches_sim_fidelity():
    fidelity.ensure_paths()
    from sim_fidelity.actuation import SteeringServo
    p = CarParams()
    servo = SteeringServo(gain=p.servo_gain, rate_max=p.steering_rate_max,
                          angle_min=p.steering_max_right, angle_max=p.steering_max_left)
    bp = BatchParams.constant(p, 1, 'cpu')
    rng = np.random.default_rng(3)
    for _ in range(200):
        t, c = rng.uniform(-0.6, 0.6), rng.uniform(-0.4, 0.4)
        ours = float(actuation.servo_velocity(torch.tensor([t]), torch.tensor([c]), bp))
        assert ours == pytest.approx(servo.velocity(t, c), abs=1e-6)


@pytest.mark.parametrize('car_id', ['rb1', 'rb2'])
def test_speed_loop_matches_plant(car_id):
    """Oracle: FidelityPlant._measured_speed_loop's body, called with a stub
    `self` carrying the same calibration and gym parameters."""
    fidelity.ensure_paths()
    from types import SimpleNamespace
    from sim_fidelity.plant import FidelityPlant
    p = from_calibration(car_id)
    stub = SimpleNamespace(
        calibration=fidelity.calibration_module().calibration_for_car(car_id),
        params=SimpleNamespace(a_max=p.a_max, v_max=p.gym_v_max, v_min=p.gym_v_min))
    bp = BatchParams.constant(p, 1, 'cpu')
    rng = np.random.default_rng(4)
    for _ in range(300):
        cmd, meas = rng.uniform(-2, 6.5), rng.uniform(-1, 6.5)
        ours = float(actuation.measured_speed_loop(torch.tensor([cmd]), torch.tensor([meas]), bp))
        assert ours == pytest.approx(FidelityPlant._measured_speed_loop(stub, cmd, meas), abs=1e-5)


def test_grip_matches_sim_fidelity():
    fidelity.ensure_paths()
    from sim_fidelity.grip import GripEnvelope
    p = CarParams()
    env = GripEnvelope(friction_accel_limit=p.a_max, wheelbase=p.wheelbase,
                       longitudinal_coupling=p.longitudinal_grip_coupling)
    bp = BatchParams.constant(p, 1, 'cpu')
    rng = np.random.default_rng(5)
    for _ in range(300):
        s, v, a = rng.uniform(-0.45, 0.45), rng.uniform(0.0, 6.5), rng.uniform(-6, 6)
        ours = float(actuation.grip_clamp(torch.tensor([s]), torch.tensor([v]), torch.tensor([a]), bp))
        assert ours == pytest.approx(env.apply(s, v, a), abs=1e-6)


def test_delay_line_matches_transport_delay():
    fidelity.ensure_paths()
    from sim_fidelity.actuation import TransportDelay
    for ticks in (0, 1, 3):
        ref = TransportDelay(ticks)
        line = actuation.DelayLine((1,), 4, torch.tensor([ticks]))
        for k in range(12):
            x = float(k + 1)
            assert float(line.push(torch.tensor([x]))) == pytest.approx(ref.push(x))


def test_car1_overrides_applied():
    """Oracle: vesc.yaml speed_max 23250 eRPM at car 1's 4600 gain (2026-11-02), and car 1's
    2026-10-21 circles (docs/hardware-reference.md)."""
    p = CarParams()
    assert p.speed_max == pytest.approx(23250 / 4600, abs=1e-12)   # m/s
    assert (p.steering_max_left, p.steering_max_right) == (0.401, -0.388)


@pytest.mark.parametrize('car_id', ['rb1', 'rb2'])
def test_from_calibration_carries_the_plants_geometry_and_speed_scales(car_id, monkeypatch):
    """Oracle: the CPU referee's own CarCalibration for the same car. The physics runs on the
    real axles (physical_wheelbase), steering commands keep the wheelbase they were fitted on,
    the full-lock limits are real wheel angles (physical_steering), and the measured speed
    scales come across (car 2's are the accepted 2026-11 SLAM fit; car 1's are 1)."""
    monkeypatch.setenv('RACERBOT_CAR', car_id)
    fidelity.ensure_paths()
    cal = fidelity.calibration_module().calibration_for_car(car_id)
    p = from_calibration(car_id)
    assert p.wheelbase == cal.physical_wheelbase
    assert p.command_wheelbase == cal.wheelbase
    assert p.lr == pytest.approx(cal.lr, abs=1e-12)   # m
    assert p.steering_max_left == pytest.approx(cal.physical_steering(cal.steering_max_left), abs=1e-12)  # rad
    assert p.steering_max_right == pytest.approx(cal.physical_steering(cal.steering_max_right), abs=1e-12)  # rad
    assert p.speed_command_scale == cal.speed_command_scale
    assert p.odom_speed_scale == cal.odom_speed_scale
    # The IMU sits over the front axle on both cars and shakes far more driving than the 0.15 m/s^2 once guessed
    # (tools/run_analysis/imu_noise.py: 1.15 m/s^2 on car 2, 1.45 on car 1).
    assert p.imu_offset_x == cal.physical_wheelbase                               # m
    assert (p.imu_gyro_noise, p.imu_accel_noise) == (cal.imu_gyro_noise, cal.imu_accel_noise)
    assert p.imu_accel_noise > 1.0                                                # m/s^2


def test_wheel_angle_matches_physical_steering():
    """Oracle: CarCalibration.physical_steering, and the closed form behind it: the real wheel
    angle on 0.325 m axles drives the circle a command means on 0.36 m, radius 0.36 / tan(cmd)."""
    fidelity.ensure_paths()
    cal = fidelity.calibration_module().calibration_for_car('rb2')
    p = BatchParams.constant(CarParams(wheelbase=0.325, command_wheelbase=0.36), 1, 'cpu', dtype=torch.float64)
    for cmd in (-0.42, -0.1, 0.0, 0.05, 0.3, 0.42):
        ours = float(actuation.wheel_angle(torch.tensor([cmd], dtype=torch.float64), p))
        assert ours == pytest.approx(cal.physical_steering(cmd), abs=1e-12)   # rad
        if cmd == 0.0:
            assert ours == 0.0
        else:
            assert 0.325 / math.tan(ours) == pytest.approx(0.36 / math.tan(cmd), rel=1e-9)   # m, same circle


def test_linkage_matches_the_plants_interpolation():
    """Oracle: np.interp, which FidelityPlant.step uses on CarCalibration.steering_linkage."""
    p = from_calibration('rb2')
    assert len(p.linkage_commands) == len(p.linkage_angles) >= 2, 'car 2 has a fitted linkage'
    cmd = np.linspace(-0.8, 0.8, 97)
    bp = BatchParams.constant(p, 97, 'cpu', dtype=torch.float64)
    ours = actuation.linkage(torch.tensor(cmd), bp).numpy()
    assert np.allclose(ours, np.interp(cmd, p.linkage_commands, p.linkage_angles), atol=1e-12)   # rad
    none = BatchParams.constant(CarParams(), 97, 'cpu', dtype=torch.float64)
    assert np.array_equal(actuation.linkage(torch.tensor(cmd), none).numpy(), cmd)


@pytest.mark.parametrize('car_id', ['rb1', 'rb2'])
def test_a_whole_drive_matches_the_referees_plant(car_id):
    """Oracle: FidelityPlant itself on the empty replay floor, through slam_rollout.make_plant: 2 s of swerving, launching
    and braking commands, delays, linkage, speed loop, friction clamp, servo and tyres together."""
    fidelity.ensure_paths()
    import slam_rollout as sr
    cal = fidelity.calibration_module().calibration_for_car(car_id)
    t = np.arange(80) * 0.025
    commands = np.stack([0.4 * np.sin(4.0 * t), np.where(t < 1.2, 4.5, 1.5)], axis=1)
    start = np.array([[0.0, -25.0, 0.0]])
    plant = sr.make_plant(cal)
    try:
        plant.reset(start, speeds=[2.0])
        x = torch.tensor(plant.env.unwrapped.sim.state.state.copy(), dtype=torch.float64)
        truth = []
        for command in commands:
            plant.step([command])
            truth.append(plant.env.unwrapped.sim.state.state[0].copy())
    finally:
        plant.close()
    bp = BatchParams.constant(from_calibration(car_id), 1, 'cpu', dtype=torch.float64)
    lines = [actuation.DelayLine((1,), 8, ticks) for ticks in (bp.steer_delay_ticks, bp.speed_delay_ticks)]
    ours = []
    for steer, speed in commands:
        steer, speed = (line.push(torch.tensor([v], dtype=torch.float32)).double() for line, v in zip(lines, (steer, speed)))
        u = actuation.actuate(steer, speed, x[:, 3], x[:, 2], bp)
        for _ in range(5):
            x = dynamics.rk4(x, u, bp, 0.005)
        ours.append(x[0].numpy().copy())
    truth, ours = np.array(truth), np.array(ours)
    assert np.ptp(truth[:, 5]) > 2.0 and np.ptp(truth[:, 3]) > 1.0, 'the drive must turn both ways and change speed'
    assert np.allclose(ours[:, :4], truth[:, :4], atol=2e-3)      # m, m, rad, m/s
    assert np.allclose(ours[:, 5:], truth[:, 5:], atol=5e-3)      # rad/s, rad
