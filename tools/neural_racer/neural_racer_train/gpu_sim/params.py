"""Vehicle and sensor parameters, batched per environment, with randomization
keyed to how well each number is known (plan A7).

The nominal vehicle uses the selected car's base calibration from the CPU
referee. CarParams() provides standalone fixtures for component tests.
"""
import math
from dataclasses import dataclass, fields, replace

import torch

G = 9.81                   # gym's and calibration.py's gravity
CONTROL_DT = 0.025         # 40 Hz, run_validation.CONTROL_DT
INTEGRATOR_DT = 0.005      # run_validation.INTEGRATOR_DT, RK4

# Car 1 fixture values for component tests that construct CarParams directly.
CAR1_OVERRIDES = {
    'speed_max': 23250.0 / 4600.0,     # vesc.yaml speed_max / car 1's command gain (4600 since 2026-11-02) = 5.05 m/s
    'speed_min': -23250.0 / 4600.0,
    'steering_max_left': 0.401,        # car 1 circles at full stick, 2026-10-21 (hardware-reference.md)
    'steering_max_right': -0.388,
}


@dataclass(frozen=True)
class CarParams:
    # gym single-track parameter vector (calibration.vehicle_parameters)
    mu: float = 0.55
    C_Sf: float = 4.718
    C_Sr: float = 5.4562
    # The real distance between the axles: lf, lr, the tyres and the grip limit use it.
    wheelbase: float = 0.36
    # The wheelbase the car's steering commands refer to (CarCalibration.wheelbase): a command of
    # angle a means a circle of radius command_wheelbase / tan(a). None = the same as wheelbase.
    # steering_max_left/right below are real wheel angles on `wheelbase`.
    command_wheelbase: float | None = None
    cog_front_fraction: float = 0.5
    h: float = 0.074
    m: float = 3.74
    I: float = 0.04712
    steering_max_left: float = CAR1_OVERRIDES['steering_max_left']
    steering_max_right: float = CAR1_OVERRIDES['steering_max_right']
    steering_rate_max: float = 3.2
    v_switch: float = 7.319            # gym stock, not overridden by calibration
    gym_v_min: float = -5.0            # gym stock; sets pid_accl's gain, see calibration.py
    gym_v_max: float = 20.0
    # FidelityPlant's actuation layer
    # True speed per unit of commanded speed, and what /odom reads per unit of true speed
    # (CarCalibration.speed_command_scale / odom_speed_scale; car 2's are measured).
    speed_command_scale: float = 1.0
    odom_speed_scale: float = 1.0
    speed_max: float = CAR1_OVERRIDES['speed_max']
    speed_min: float = CAR1_OVERRIDES['speed_min']
    servo_gain: float = 15.0
    steer_delay_ticks: int = 3
    # Command to wheel angle, straight lines between points (CarCalibration.steering_linkage); empty = as commanded.
    linkage_commands: tuple = ()
    linkage_angles: tuple = ()
    steer_trim_error: float = 0.0      # rad added to every command: a servo horn that sits off centre
    speed_delay_ticks: int = 2
    speed_loop_accel_gain: float = 5.0
    speed_loop_accel_max: float = 4.5
    speed_loop_brake_gain: float = 4.0
    speed_loop_brake_deadband: float = 0.0
    speed_loop_brake_max: float = 4.0
    longitudinal_grip_coupling: float = 1.0
    # bodies
    body_width: float = 0.30
    body_length: float = 0.535
    envelope_width: float = 0.31
    envelope_length: float = 0.58
    lidar_offset_x: float = 0.26
    # sensors
    lidar_noise_std: float = 0.01
    lidar_dropout_rate: float = 0.002
    lidar_delay_ticks: int = 1
    odom_speed_noise: float = 0.05     # fractional
    # These three are fixture values; from_calibration uses the car's measured ones (CarCalibration.imu_*).
    imu_offset_x: float = 0.45         # primary IMU, ahead of the rear axle
    imu_gyro_noise: float = 0.005
    imu_accel_noise: float = 0.15
    imu_delay_ticks: int = 1           # ESTIMATED until P0.5
    imu_gyro_bias: float = 0.005

    def __post_init__(self):
        if self.command_wheelbase is None:
            object.__setattr__(self, 'command_wheelbase', self.wheelbase)

    @property
    def lf(self) -> float:
        return self.wheelbase * self.cog_front_fraction

    @property
    def lr(self) -> float:
        return self.wheelbase * (1.0 - self.cog_front_fraction)

    @property
    def a_max(self) -> float:
        return self.mu * G                       # calibration: friction_accel_limit


def from_calibration(car_id: str | None = None) -> CarParams:
    """Resolve the same base car as the CPU referee; never guess a profile."""
    from neural_racer_train.fidelity import calibration_module
    cal = calibration_module().calibration_for_car(car_id)
    # FidelityPlant runs the physics on the real axles (physical_wheelbase) and turns each command
    # into the real wheel angle that drives the same circle (CarCalibration.physical_steering).
    physical, to_wheel = cal.physical_wheelbase, cal.physical_steering
    if cal.tyre_model is not None or cal.grip_curve is not None:
        raise ValueError('this simulator has linear tyres under a friction clamp; no tyre_model or grip_curve')
    linkage_commands, linkage_angles = zip(*cal.steering_linkage) if cal.steering_linkage else ((), ())
    return CarParams(
        linkage_commands=linkage_commands, linkage_angles=linkage_angles,
        mu=cal.surface_friction, C_Sf=cal.cornering_stiffness_front,
        C_Sr=cal.cornering_stiffness_rear, wheelbase=physical, command_wheelbase=cal.wheelbase,
        cog_front_fraction=cal.cog_front_fraction, h=cal.cog_height, m=cal.mass,
        I=cal.yaw_inertia, steering_rate_max=cal.steering_rate_max,
        steering_max_left=to_wheel(cal.steering_max_left), steering_max_right=to_wheel(cal.steering_max_right),
        speed_min=cal.speed_min, speed_max=cal.speed_max,
        speed_command_scale=cal.speed_command_scale, odom_speed_scale=cal.odom_speed_scale,
        servo_gain=cal.steering_servo_gain, steer_delay_ticks=cal.steering_delay_ticks,
        speed_delay_ticks=cal.speed_delay_ticks,
        speed_loop_accel_gain=cal.speed_loop_accel_gain, speed_loop_accel_max=cal.speed_loop_accel_max,
        speed_loop_brake_gain=cal.speed_loop_brake_gain, speed_loop_brake_max=cal.speed_loop_brake_max,
        speed_loop_brake_deadband=cal.speed_loop_brake_deadband,
        longitudinal_grip_coupling=cal.longitudinal_grip_coupling,
        body_width=cal.body_width, body_length=cal.body_length,
        envelope_width=cal.width, envelope_length=cal.length, lidar_offset_x=cal.lidar_offset_x,
        lidar_noise_std=cal.lidar_noise_std, lidar_dropout_rate=cal.lidar_dropout_rate,
        lidar_delay_ticks=cal.lidar_delay_ticks, odom_speed_noise=cal.odom_speed_noise,
        imu_offset_x=cal.imu_offset_x, imu_gyro_noise=cal.imu_gyro_noise, imu_accel_noise=cal.imu_accel_noise,
    )


# Randomization by provenance (plan A7): (kind, spread). 'rel' = +/- fraction,
# 'abs' = +/- absolute, 'ticks' = integer range, 'tick_jitter' = +/- nominal ticks.
SPEED_DELAY_JITTER = 1
RANDOMIZATION = {
    'speed_loop_accel_gain': ('rel', 0.05), 'speed_loop_accel_max': ('rel', 0.05),
    'speed_loop_brake_gain': ('rel', 0.05), 'speed_loop_brake_max': ('rel', 0.05),
    'lidar_noise_std': ('rel', 0.10), 'lidar_dropout_rate': ('rel', 0.30),
    'mu': ('range', (0.40, 1.10)),             # STOCK-grade knowledge of the floor
    'C_Sf': ('rel', 0.30), 'C_Sr': ('rel', 0.30), 'h': ('rel', 0.30), 'I': ('rel', 0.30),
    'servo_gain': ('rel', 0.30),
    'steer_delay_ticks': ('tick_jitter', 1), 'speed_delay_ticks': ('tick_jitter', SPEED_DELAY_JITTER),
    'lidar_offset_x': ('abs', 0.02), 'imu_offset_x': ('abs', 0.02),
    'imu_gyro_noise': ('rel', 0.30), 'imu_accel_noise': ('rel', 0.30),
    'imu_delay_ticks': ('ticks', (0, 2)),
}
# Steering-gain error of +/-10% (car 1's gain was 30% off until 2026-10-21):
STEER_GAIN_ERROR = 0.10

# Narrow randomization around the selected car's own fit (arXiv 2504.02420's
# recipe): every spread is centred on the calibrated value, friction included,
# and both actuator lags jitter one tick around the measured delay.
FITTED_RANDOMIZATION = {
    'speed_loop_accel_gain': ('rel', 0.05), 'speed_loop_accel_max': ('rel', 0.05),
    'speed_loop_brake_gain': ('rel', 0.05), 'speed_loop_brake_max': ('rel', 0.05),
    'lidar_noise_std': ('rel', 0.10), 'lidar_dropout_rate': ('rel', 0.30),
    'mu': ('rel', 0.10),
    'C_Sf': ('rel', 0.10), 'C_Sr': ('rel', 0.10), 'h': ('rel', 0.10), 'I': ('rel', 0.10),
    'servo_gain': ('rel', 0.05),
    'steer_delay_ticks': ('tick_jitter', 1), 'speed_delay_ticks': ('tick_jitter', SPEED_DELAY_JITTER),
    'lidar_offset_x': ('abs', 0.02), 'imu_offset_x': ('abs', 0.02),
    'imu_gyro_noise': ('rel', 0.30), 'imu_accel_noise': ('rel', 0.30),
    'imu_delay_ticks': ('tick_jitter', 1),
}
FITTED_STEER_GAIN_ERROR = 0.03

# One car on any floor: what belongs to the car stays as near its fit as the replays pin it down, what belongs to the
# floor covers every floor measured and grippier ones (calibration.PLAUSIBLE_CAR and PLAUSIBLE_FLOOR, 2026-12-24:
# friction 0.375 to 0.60 over four days). No policy has been trained with it yet.
FLOORS_RANDOMIZATION = {
    **FITTED_RANDOMIZATION,
    'mu': ('range', (0.35, 0.90)), 'C_Sf': ('rel', 0.30), 'C_Sr': ('rel', 0.35),
    'I': ('rel', 0.25), 'servo_gain': ('rel', 0.30), 'steering_rate_max': ('rel', 0.25),
    'steer_trim_error': ('abs', 0.008),
}
# name -> (spreads, steering-gain error)
RANDOMIZATION_PROFILES = {
    'wide': (RANDOMIZATION, STEER_GAIN_ERROR),
    'fitted': (FITTED_RANDOMIZATION, FITTED_STEER_GAIN_ERROR),
    'floors': (FLOORS_RANDOMIZATION, FITTED_STEER_GAIN_ERROR),
}


def max_delay_ticks(p: 'CarParams', name: str, profile: str = 'wide') -> int:
    """The longest delay a profile can draw for `name`, so delay lines are sized to hold it."""
    kind, spread = RANDOMIZATION_PROFILES[profile][0].get(name, ('fixed', 0))
    nominal = int(getattr(p, name))
    if kind == 'ticks':
        return max(nominal, int(spread[1]))
    if kind == 'tick_jitter':
        return nominal + int(spread)
    return nominal


class BatchParams:
    """Every CarParams field as an (E,) tensor, plus derived fields; the linkage's points as (E, points)."""

    def __init__(self, values: dict, device):
        self.device = device
        for k, v in values.items():
            setattr(self, k, v)

    @classmethod
    def constant(cls, p: CarParams, n: int, device='cpu', dtype=torch.float32):
        def every(value):
            if isinstance(value, tuple):
                return torch.tensor(value, device=device, dtype=dtype).expand(n, len(value)).clone()
            return torch.full((n,), float(value), device=device, dtype=dtype)
        vals = {f.name: every(getattr(p, f.name)) for f in fields(CarParams)}
        vals['steer_gain'] = torch.ones(n, device=device, dtype=dtype)
        out = cls(vals, device)
        out._derive()
        return out

    @classmethod
    def randomized(cls, p: CarParams, n: int, gen: torch.Generator, device='cpu', profile: str = 'wide'):
        spreads, gain_error = RANDOMIZATION_PROFILES[profile]
        out = cls.constant(p, n, device)
        for name, (kind, spread) in spreads.items():
            base = getattr(out, name)
            u = torch.rand(n, generator=gen, device=gen.device).to(device)
            if kind == 'rel':
                val = base * (1.0 + spread * (2 * u - 1))
            elif kind == 'abs':
                val = base + spread * (2 * u - 1)
            elif kind == 'range':
                val = spread[0] + (spread[1] - spread[0]) * u
            else:
                if kind == 'tick_jitter':
                    nominal = getattr(p, name)
                    lo, hi = max(0, nominal - spread), nominal + spread
                else:
                    lo, hi = spread
                val = torch.floor(lo + (hi - lo + 1) * u).clamp(lo, hi)
            setattr(out, name, val)
        out.steer_gain = 1.0 + gain_error * (2 * torch.rand(n, generator=gen, device=gen.device).to(device) - 1)
        out._derive()
        return out

    def _derive(self):
        self.lf = self.wheelbase * self.cog_front_fraction
        self.lr = self.wheelbase * (1.0 - self.cog_front_fraction)
        self.a_max = self.mu * G

    def index(self, idx):
        vals = {k: v[idx] for k, v in vars(self).items() if isinstance(v, torch.Tensor)}
        out = BatchParams(vals, self.device)
        return out

    def assign(self, idx, other: 'BatchParams'):
        for k, v in vars(other).items():
            if isinstance(v, torch.Tensor):
                getattr(self, k)[idx] = v


def with_overrides(p: CarParams, **kw) -> CarParams:
    return replace(p, **kw)
