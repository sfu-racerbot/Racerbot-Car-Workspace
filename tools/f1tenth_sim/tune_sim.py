#!/usr/bin/env python3
"""Run the venue tuner in the simulator on a floor it is not told about, closed loop, no ROS.

The tuner (src/car_explorer/car_explorer/limit_test.py) is called exactly as venue_tuner_node calls it, at 40 Hz: scan,
wheel speed, gyro and sideways acceleration in; steering and speed out; LB held. The plant is FidelityPlant, with one
thing it lacks added here: wheels that can turn at another speed than the ground (``WheelSlip``), so that a stop can
lock them and the tuner has something to tell apart from the motor controller's own limit.

Wall contact comes from the plant's chassis check and a spin from its true slip angle, never from the tuner
(TEST_QUALITY_STANDARDS A7). The harness also plays the operator: when the tuner asks for room, it lets go of LB, puts
the car where the message asks, and holds LB again.

    python3 tools/f1tenth_sim/tune_sim.py --car rb2 --grip 0.40 --room 9x7
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import autotest_sim as harness  # noqa: E402  (bootstraps gym and the sim path)

import numpy as np  # noqa: E402
import yaml  # noqa: E402

import eval_gap  # noqa: E402
from sim_fidelity.actuation import TransportDelay, speed_loop_accel  # noqa: E402
from sim_fidelity.calibration import (add_car_argument, calibration_for_car, car_from_args,  # noqa: E402
                                      with_floor, with_friction)
from sim_fidelity.sensing import ImuSensor, OdomSensor, body_acceleration  # noqa: E402
from car_explorer.autotest import DONE, WAIT, Body, Limits, Scan  # noqa: E402
from car_explorer.limit_test import CIRCLE, LimitInputs, LimitPlan, LimitTester  # noqa: E402

DT = eval_gap.CONTROL_DT
G = 9.81
SLIDING_GRIP = 0.4774      # the grip number the sliding tyre profile was fitted at (car 2's default floor)


@dataclass(frozen=True)
class World:
    """One floor, one car and its sensors: everything the tuner must find out by itself."""
    calibration: object
    left_grip: float = 1.0          # times the floor's grip in left turns
    right_grip: float = 1.0
    wheel_grip: float | None = None     # friction coefficient the wheels brake with; None: enough that they never slip
    gyro_scale: float = 1.0
    gyro_bias: float = 0.0011       # rad/s, car 2 parked (docs/sim-calibration.md)
    scan_delay: float = 0.0         # s, an error in the scan's time stamp
    lb_release: tuple = ()          # seconds of the session at which the operator lets go of LB for 1 s
    blackout: tuple = ()            # ((sensor, from s, to s), ...) sensors 'scan', 'speed', 'gyro'
    voltage: tuple = ()             # ((from s, volts), ...)
    intruder: tuple = ()            # ((from s, to s, metres ahead), ...): someone steps into the scan


def floor(car_id, grip, sliding=True, base=None):
    """The selected car on a floor of this grip: with tyres that can slide, or the default's sharp limit. The sliding
    profile is car 2's fit; another car borrows its tyres, which is a stand-in and says so in the report."""
    base = calibration_for_car(car_id) if base is None else base
    if base.stop_brake_gain is None and base.speed_loop_brake_deadband > 0.0:
        # Car 1's model lets go 0.2 m/s above any command, so on a zero one it would roll at 0.2 m/s for ever. A real
        # car stops: borrow car 2's measured stop tail (calibration.py, STOP_FLOOR).
        base = replace(base, stop_brake_gain=3.0)
    if not sliding:
        return with_friction(grip, base)
    tyres = with_floor('sliding_2026_12_rb2', base)
    tyres = replace(tyres, tyre_model=tyres.tyre_model.scaled(grip / SLIDING_GRIP))
    if car_id == 'rb2':
        return tyres
    return replace(base, surface_friction=tyres.surface_friction, tyre_model=tyres.tyre_model,
                   cornering_stiffness_front=tyres.cornering_stiffness_front,
                   cornering_stiffness_rear=tyres.cornering_stiffness_rear)


def _wheel_tick(v_wheel, v_ground, target, gain_up, max_up, gain_down, max_down, deadband, peak, dt):
    """One control tick of the wheels against the floor: (wheel speed, mean ground acceleration)."""
    inertia, steps = 0.10, 100       # wheels, axles and motor as a share of the car's mass (estimate)
    shape, stiff = 1.6, math.tan(math.pi / 3.2) / 0.12        # force peaks at 12% slip and falls to 0.59 of it
    h, start = dt / steps, v_ground
    for _ in range(steps):
        gap = target - v_wheel
        if gap >= 0.0:
            motor = min(gain_up * gap, max_up)
        else:
            motor = max(-gain_down * max(0.0, -gap - deadband), -max_down)
        slip = (v_wheel - v_ground) / max(v_ground, 0.8)
        tyre = peak * math.sin(shape * math.atan(stiff * slip))
        v_wheel = max(0.0, v_wheel + h * ((1.0 + inertia) * motor - tyre) / inertia)
        v_ground = max(0.0, v_ground + h * tyre)
    return v_wheel, (v_ground - start) / dt


class WheelSlip:
    """The driven wheels as their own mass: the motor controller holds *their* speed, the tyres move the car."""

    def __init__(self, calibration, wheel_grip):
        self.cal, self.peak = calibration, None if wheel_grip is None else wheel_grip * G
        self.delay = TransportDelay(calibration.speed_delay_ticks)
        self.v = 0.0
        from numba import njit
        self.tick = njit(cache=False)(_wheel_tick) if self.peak is not None else None

    def reset(self):
        self.delay.reset()
        self.v = 0.0

    def step(self, command, ground):
        """The speed command that makes the bare plant accelerate as the tyres do."""
        cal = self.cal
        target = min(self.delay.push(command), cal.speed_max) * cal.speed_command_scale
        if self.peak is None:
            accel, self.v = speed_loop_accel(cal, target, ground), ground
        else:
            gain, deadband = cal.speed_loop_brake_gain, cal.speed_loop_brake_deadband
            if target == 0.0 and cal.stop_brake_gain is not None:
                gain, deadband = cal.stop_brake_gain, 0.0
            self.v, accel = self.tick(self.v, ground, target, cal.speed_loop_accel_gain, cal.speed_loop_accel_max,
                                      gain, cal.speed_loop_brake_max, deadband, self.peak, DT)
        return ground + accel / 10.0


def bare(calibration):
    """``calibration`` with its speed loop opened: WheelSlip has already decided the acceleration."""
    return replace(calibration, speed_delay_ticks=0, speed_command_scale=1.0, speed_loop_accel_gain=10.0,
                   speed_loop_accel_max=30.0, speed_loop_brake_gain=10.0, speed_loop_brake_max=30.0,
                   speed_loop_brake_deadband=0.0, stop_brake_gain=None, speed_max=20.0, speed_min=-20.0)


def shipped(car_id):
    """(Limits, Body, LimitPlan) from the config files the car itself loads."""
    values = {}
    for name in ('venue_tuner', f'venue_tuner_{car_id}'):
        text = (Path(__file__).resolve().parents[2] / 'src/car_explorer/config' / f'{name}.yaml').read_text()
        values.update(yaml.safe_load(text)['venue_tuner']['ros__parameters'])
    def pick(kind):  # noqa: E306
        return kind(**{k: values[k] for k in kind.__dataclass_fields__ if k in values and k != 'tests'})
    return pick(Limits), pick(Body), pick(LimitPlan)


def run(world, car_id, room=(9.0, 7.0), *, limits=None, plan=None, seed=1, max_minutes=12.0, pillars=()):
    """Drive one tuning session. Returns (tester, truth): truth holds what only the simulator knows."""
    cal, (shipped_limits, body, shipped_plan) = world.calibration, shipped(car_id)
    limits, plan = limits or shipped_limits, plan or shipped_plan
    tester = LimitTester(limits, body, tests=plan)
    rng = np.random.default_rng(seed + 991)
    imu = ImuSensor(cal.imu_offset_x, cal.imu_gyro_noise, cal.imu_accel_noise, world.gyro_bias, 0, rng)
    odom = OdomSensor(cal.odom_speed_noise, rng, cal.odom_speed_scale)
    with tempfile.TemporaryDirectory() as tmp:
        track = harness.room_map(tmp, room[0] + 0.4, room[1] + 0.4, pillars)      # room_map's size includes its walls
        plant = eval_gap.make_plant(track, seed, calibration=bare(cal), car_id=car_id, max_laps=100000)
        wheels = WheelSlip(cal, world.wheel_grip)
        half, r = room[0] / 2, plan.circle_radius
        angle_min, increment = -float(eval_gap.components_half_fov(car_id)), float(eval_gap.components_increment(car_id))
        lr = float(plant.params.lr)

        def place(x, y, yaw):
            """Put the rear axle there; the plant's state is the centre of gravity."""
            wheels.reset()
            obs, _ = plant.reset(np.array([[x + lr * math.cos(yaw), y + lr * math.sin(yaw), yaw]]))
            return obs

        def operator():
            """Where the operator puts the car for the test that is waiting."""
            job = tester._queue[0]
            if job.stage == CIRCLE:
                return 0.0, -job.side * r, 0.0          # so that the circle's centre is the room's centre
            state = plant.truth(0)
            end = -1.0 if state[0] < 0.0 else 1.0       # at the nearer end wall, facing the other way
            return end * (half - body.rear_reach - 0.15), 0.0, 0.0 if end < 0 else math.pi

        obs = place(-half + body.rear_reach + 0.15, 0.0, 0.0)
        info = dict(contact_ticks=0, min_clearance=math.inf, max_slip_deg=0.0, top_speed=0.0, moves=0, drive_seconds=0.0,
                    hardest_true=0.0)
        now, lb_back, settle, last, ay_true, dv = 0.0, 0.0, 3, plant.truth(0).copy(), 0.0, 0.0
        seen, grip_now, yaw_acc = {}, None, 0.0
        for step in range(int(max_minutes * 60.0 / DT)):
            now = step * DT
            state = plant.truth(0)
            gyro, _ax, ay = imu.update(float(state[5]), yaw_acc, dv, ay_true)
            values = dict(scan=Scan.of(obs['agent_0']['scan'], angle_min, increment),
                          speed=odom.update(wheels.v), gyro=gyro * world.gyro_scale)
            for start, stop, ahead in world.intruder:
                if start <= now < stop:
                    ranges = values['scan'].ranges.copy()
                    middle = len(ranges) // 2
                    ranges[middle - 30:middle + 30] = np.minimum(ranges[middle - 30:middle + 30], ahead)
                    values['scan'] = replace(values['scan'], ranges=ranges)
            for name in values:
                if not any(s == name and a <= now < b for s, a, b in world.blackout):
                    seen[name] = (now, values[name])
            lb = now >= lb_back and not any(a <= now < a + 1.0 for a in world.lb_release)
            volts = [v for start, v in world.voltage if now >= start]
            scan_at, scan = seen['scan']
            out = tester.update(LimitInputs(
                now=now, lb_held=lb, scan=scan, scan_age=(now - scan_at) if settle <= 0 else 1.0,
                speed=seen['speed'][1], speed_age=now - seen['speed'][0], yaw_rate=seen['gyro'][1],
                yaw_rate_age=now - seen['gyro'][0], lateral_accel=ay, voltage=volts[-1] if volts else None,
                scan_stamp=scan_at + world.scan_delay))
            if tester.state == DONE:
                break
            if tester.state == WAIT and lb:
                info['moves'] += 1
                lb_back = now + 1.0
                obs, settle, last = place(*operator()), 3, plant.truth(0).copy()
                ay_true = dv = yaw_acc = 0.0
                continue
            wanted = world.left_grip if state[5] >= 0.0 else world.right_grip
            if wanted != grip_now and (world.left_grip, world.right_grip) != (1.0, 1.0):
                plant.set_grip_scale(wanted)
                grip_now = wanted
            obs, *_ = plant.step([(out.steering, wheels.step(out.speed, float(state[3])))])
            state = plant.truth(0)
            dv, ay_true = body_acceleration(float(last[3]), float(last[6]), float(state[3]), float(state[6]),
                                            float(state[5]), DT)
            yaw_acc = float(state[5] - last[5]) / DT
            last = state.copy()
            settle -= 1
            if state[3] > 0.05:
                info['drive_seconds'] += DT
            if state[3] > 0.8:
                info['max_slip_deg'] = max(info['max_slip_deg'], abs(math.degrees(state[6])))
                info['hardest_true'] = max(info['hardest_true'], abs(float(state[3] * state[5])))
            info['top_speed'] = max(info['top_speed'], float(state[3]))
            clear = plant.chassis_map_clearance(0)
            if math.isfinite(clear):
                info['min_clearance'] = min(info['min_clearance'], clear)
            info['contact_ticks'] += bool(plant.wall_contacts())
        plant.close()
    info['sim_seconds'] = now
    return tester, info


def true_limit(calibration, car_id, side, radius=1.0, grip=1.0, top=3.0):
    """The most cornering (m/s^2) the plant holds on this steering anywhere up to ``top`` m/s: a slow, noise-free climb
    in an empty 40 m room, judged on the true state. For a car whose rear lets go, the last steady value."""
    with tempfile.TemporaryDirectory() as tmp:
        plant = eval_gap.make_plant(harness.room_map(tmp, 40, 40), 1, calibration=calibration, car_id=car_id,
                                    max_laps=100000)
        plant.reset(np.zeros((1, 3)))
        if grip != 1.0:
            plant.set_grip_scale(grip)
        steer, best = side * math.atan(calibration.wheelbase / radius), 0.0
        for v in np.arange(1.0, top + 0.01, 0.05):
            held = []
            for k in range(50):
                plant.step([(steer, v)])
                state = plant.truth(0)
                if abs(state[6]) > math.radians(25):
                    plant.close()
                    return best
                if k >= 30:
                    held.append(abs(float(state[3] * state[5])))
            best = max(best, float(np.mean(held)))
        plant.close()
    return best


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_car_argument(parser)
    parser.add_argument('--grip', type=float, default=SLIDING_GRIP, help='the floor to hide (default %(default)s)')
    parser.add_argument('--sharp', action='store_true', help="the default plant's sharp grip limit, not sliding tyres")
    parser.add_argument('--wheel-grip', type=float, help='friction the wheels brake with (default: the same as --grip)')
    parser.add_argument('--room', default='9x7', help='open room W x H in metres (default %(default)s)')
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args(argv)
    car_id = car_from_args(parser, args)
    cal = floor(car_id, args.grip, not args.sharp)
    room = tuple(float(v) for v in args.room.lower().split('x'))
    tester, info = run(World(cal, wheel_grip=args.wheel_grip or args.grip), car_id, room, seed=args.seed)
    report = tester.report()
    report.pop('events')
    print(json.dumps(dict(report, simulator=info), indent=1, default=float))
    return 0 if tester.ok and not info['contact_ticks'] else 1


if __name__ == '__main__':
    sys.exit(main())
