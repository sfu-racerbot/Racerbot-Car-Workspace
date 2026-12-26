"""slam_rollout's replays, thousands of times faster: FidelityPlant on an empty floor, compiled with numba.

``slam_rollout.py`` builds a real Gym environment for every window, about a second each. A fit needs hundreds of
thousands of windows, so this module repeats the same arithmetic (command delays, linkage, speed loop, friction clamp or
``TyreModel``, servo, gym's constraints and RK4, and gym's float32 rounding between ticks) in one compiled loop.
``tests/test_replay_fast.py`` holds it to slam_rollout's own numbers. Anything it does not model is refused by ``pack``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numba import njit, prange

import slam_rollout as sr

G = 9.81
HISTORY = 8          # control ticks of commands kept from before a window, for the delays
SUBSTEP = .005       # s, gym's RK4 step inside a 25 ms tick


@njit(cache=True)
def _derivative(x, steer_rate, accel, p, sliding, out):
    delta, v, psi, r, beta = x[2], x[3], x[4], x[5], x[6]
    (mu, cf, cr, lf, lr, h, m, inertia, s_min, s_max, sv_max, v_switch, a_max, v_min, v_max,
     peak_f, peak_r, shape, coupling) = p
    # gym's steering_constraint and accl_constraints
    if (delta <= s_min and steer_rate <= 0) or (delta >= s_max and steer_rate >= 0):
        sv = 0.
    else:
        sv = min(max(steer_rate, -sv_max), sv_max)
    ceiling = a_max * v_switch / v if v > v_switch else a_max
    if (v <= v_min and accel <= 0) or (v >= v_max and accel >= 0):
        a = 0.
    else:
        a = min(max(accel, -a_max), ceiling)
    L = lf + lr
    out[2], out[3] = sv, a
    if v < .5:                                             # gym's kinematic branch
        t = np.tan(delta)
        hat = np.arctan(t * lr / L)
        hat_dot = (1 / (1 + (t * (lr / L)) ** 2)) * (lr / (L * np.cos(delta) ** 2)) * sv
        out[0], out[1] = v * np.cos(psi + hat), v * np.sin(psi + hat)
        out[4] = v * np.cos(hat) * t / L
        out[5] = (1 / L) * (a * np.cos(beta) * t - v * np.sin(beta) * t * hat_dot
                            + v * np.cos(beta) * sv / np.cos(delta) ** 2)
        out[6] = hat_dot
        return
    out[0], out[1], out[4] = v * np.cos(psi + beta), v * np.sin(psi + beta), r
    if not sliding:                                        # gym's linear tyres
        front, rear = G * lr - a * h, G * lf + a * h
        out[5] = (mu * m / (inertia * L)) * (lf * cf * front * delta + (lr * cr * rear - lf * cf * front) * beta
                                             - (lf * lf * cf * front + lr * lr * cr * rear) * (r / v))
        out[6] = (mu / (v * L)) * (cf * front * delta - (cr * rear + cf * front) * beta
                                   + (cr * rear * lr - cf * front * lf) * (r / v)) - r
        return
    # tyres.make_dynamics
    load_f, load_r = m * (G * lr - a * h) / L, m * (G * lf + a * h) / L
    vx, vy = v * np.cos(beta), v * np.sin(beta)
    slip_f, slip_r = delta - np.arctan2(vy + lf * r, vx), -np.arctan2(vy - lr * r, vx)
    used = coupling * a / G
    top_f = peak_f * np.sqrt(max(0., 1 - (used / peak_f) ** 2))
    top_r = peak_r * np.sqrt(max(0., 1 - (used / peak_r) ** 2))
    fy_f = 0. if top_f <= 1e-6 else load_f * top_f * np.sin(shape * np.arctan(mu * cf / (shape * top_f) * slip_f))
    fy_r = 0. if top_r <= 1e-6 else load_r * top_r * np.sin(shape * np.arctan(mu * cr / (shape * top_r) * slip_r))
    out[5] = (lf * fy_f * np.cos(delta) - lr * fy_r) / inertia
    out[6] = (fy_f * np.cos(delta) + fy_r) / (m * v) - r


@njit(cache=True)
def _rk4(x, sv, a, p, sliding):
    k1, k2, k3, k4 = np.empty(7), np.empty(7), np.empty(7), np.empty(7)
    _derivative(x, sv, a, p, sliding, k1)
    _derivative(x + SUBSTEP * (k1 / 2), sv, a, p, sliding, k2)
    _derivative(x + SUBSTEP * (k2 / 2), sv, a, p, sliding, k3)
    _derivative(x + SUBSTEP * k3, sv, a, p, sliding, k4)
    return x + SUBSTEP / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


@njit(cache=True)
def _pid_accl(diff, v, a_max, v_max, v_min):
    gain = 10. if v > 0 else 2.
    return gain * a_max / (v_max if diff > 0 else -v_min) * diff


@njit(cache=True)
def _drive(x0, steering, speed, p, q, linkage, sliding, ticks):
    (steer_delay, speed_delay, servo_gain, rate_max, angle_min, angle_max, up_gain, up_max, down_gain, down_max,
     deadband, fade_from, no_load, stop_gain, speed_min, speed_max, speed_scale, command_wheelbase, wheelbase,
     friction_accel, coupling) = q
    steer_delay, speed_delay = int(steer_delay), int(speed_delay)
    v_switch, a_max, v_min, v_max = p[11], p[12], p[13], p[14]
    x, out = x0.copy(), np.empty((ticks, 7))
    for i in range(7):
        x[i] = np.float32(x[i])
    for k in range(ticks):
        angle = steering[HISTORY + k - steer_delay]
        command = min(max(speed[HISTORY + k - speed_delay], speed_min), speed_max) * speed_scale
        if linkage.shape[0]:
            angle = np.interp(angle, linkage[:, 0], linkage[:, 1])
        if wheelbase != command_wheelbase:
            angle = np.arctan(np.tan(angle) * wheelbase / command_wheelbase)
        v = x[3]
        # FidelityPlant._measured_speed_loop: the gym speed command giving the measured loop's acceleration
        diff = command - v
        if not (v <= 0 and command <= 0):
            if diff >= 0:
                fades = np.isfinite(fade_from) and v > fade_from
                wanted = min(up_gain * diff, up_max * max(no_load - v, 0.) / (no_load - fade_from) if fades else up_max)
            elif command == 0 and stop_gain > 0:
                wanted = -min(stop_gain * v, down_max)
            else:
                wanted = max(-down_gain * max(0., -diff - deadband), -down_max)
            command = v + wanted / (10 * a_max / v_max if diff >= 0 else 10 * a_max / -v_min)
        if not sliding and v >= .5:                        # GripEnvelope
            demand = _pid_accl(command - v, v, a_max, v_max, v_min)
            ceiling = a_max * v_switch / v if v > v_switch else a_max
            a = 0. if v >= v_max and demand >= 0 else min(max(demand, -a_max), ceiling)
            left = friction_accel ** 2 - (a * coupling) ** 2
            limit = np.arctan(wheelbase * (np.sqrt(left) if left > 0 else 0.) / (v * v))
            if abs(angle) > limit:
                angle = np.copysign(limit, angle)
        # gym takes its actions, and keeps its state between ticks, as float32
        sv = np.float64(np.float32(min(max(servo_gain * (min(max(angle, angle_min), angle_max) - x[2]), -rate_max), rate_max)))
        accel = np.float64(np.float32(_pid_accl(np.float64(np.float32(command)) - v, v, a_max, v_max, v_min)))
        for _ in range(5):
            x = _rk4(x, sv, accel, p, sliding)
        x[4] = (x[4] + np.pi) % (2 * np.pi) - np.pi
        for i in range(7):
            x[i] = np.float32(x[i])
        out[k] = x
    return out


@njit(parallel=True, cache=True)
def _batch(states, steering, speed, p, q, linkage, sliding, ticks):
    out = np.empty((len(states), ticks, 7))
    for i in prange(len(states)):
        out[i] = _drive(states[i], steering[i], speed[i], p, q, linkage, sliding, ticks)
    return out


def pack(cal):
    """The calibration as the arrays the compiled loop takes."""
    from f1tenth_gym.envs.dynamic_models import F1TENTH_VEHICLE_PARAMETERS as STOCK
    if cal.grip_curve is not None or cal.accel_by_speed:
        raise ValueError('replay_fast has no grip_curve or accel_by_speed; use slam_rollout.py')
    if max(cal.steering_delay_ticks, cal.speed_delay_ticks) > HISTORY:
        raise ValueError(f'replay_fast keeps {HISTORY} ticks of command history')
    v, tyre = cal.vehicle_parameters(STOCK), cal.tyre_model
    tyres = (1., 1., 1.5, 0.) if tyre is None else (tyre.peak_front, tyre.peak_rear, tyre.shape, tyre.coupling)
    p = np.array([v.mu, v.C_Sf, v.C_Sr, v.lf, v.lr, v.h, v.m, v.I, v.s_min, v.s_max, v.sv_max, v.v_switch, v.a_max,
                  v.v_min, v.v_max, *tyres], float)
    q = np.array([cal.steering_delay_ticks, cal.speed_delay_ticks, cal.steering_servo_gain, cal.steering_rate_max,
                  v.s_min, v.s_max, cal.speed_loop_accel_gain, cal.speed_loop_accel_max, cal.speed_loop_brake_gain,
                  cal.speed_loop_brake_max, cal.speed_loop_brake_deadband, cal.speed_loop_accel_fade_from,
                  cal.speed_loop_accel_no_load, cal.stop_brake_gain or 0., cal.speed_min, cal.speed_max,
                  cal.speed_command_scale, cal.wheelbase, cal.physical_wheelbase, cal.friction_accel_limit,
                  cal.longitudinal_grip_coupling], float)
    linkage = np.empty((0, 2)) if cal.steering_linkage is None else np.array(cal.steering_linkage, float)
    return p, q, linkage, tyre is not None


def start_angle(command, cal):
    """slam_rollout.replay_window's initial wheel angle: where the last command would have put it."""
    if cal.steering_linkage is not None:
        command = np.interp(command, *np.array(cal.steering_linkage).T)
    return cal.physical_steering(float(np.clip(command, cal.steering_max_right, cal.steering_max_left)))


class Track:
    """One located run: its measured motion, its commands, and the windows that can be replayed."""

    def __init__(self, run, motion, drive, lr, horizons=(2., 4.), keep=None):
        self.run, self.lr = run, lr
        before = HISTORY * sr.CONTROL_DT
        self.batches = {}
        eligible = [w for w in sr.windows(motion, horizons) if motion['t'][w[1]] - before >= drive[0, 0]
                    and motion['t'][w[1]] + w[0] <= drive[-1, 0]
                    and (keep is None or keep(motion['t'][w[1]], motion['t'][w[1]] + w[0]))]
        for horizon in horizons:
            chosen = [w for w in eligible if w[0] == horizon]
            if chosen:
                self.batches[horizon] = self._arrays(motion, drive, chosen, int(round(horizon / sr.CONTROL_DT)))

    @classmethod
    def load(cls, run, loc, data, car, lr, **kw):
        with np.load(Path(loc) / f'{run}.npz', allow_pickle=False) as saved:
            motion = sr.extract_motion(saved['a'], lr)
        drive, _topic = sr.read_commands(Path(data) / car / 'racerbot_runs' / run)
        return cls(run, motion, drive, lr, **kw)

    def _arrays(self, motion, drive, chosen, ticks):
        elapsed = np.arange(1, ticks + 1) * sr.CONTROL_DT
        steering, speed, last, states, measured = [], [], [], [], []
        for _horizon, i, ids in chosen:
            start = motion['t'][i]
            at = np.searchsorted(drive[:, 0], start + np.arange(-HISTORY, ticks) * sr.CONTROL_DT + 1e-9, side='right') - 1
            at = np.maximum(at, 0)
            steering.append(drive[at, 2])
            speed.append(drive[at, 3])
            last.append(drive[max(0, np.searchsorted(drive[:, 0], start, side='right') - 1), 2])
            states.append(sr.initial_state(motion, i, 0., self.lr))
            time = motion['t'][ids] - start
            value = lambda key: np.interp(elapsed, time, motion[key][ids])   # noqa: E731
            dx, dy, yaw = value('x') - motion['x'][i], value('y') - motion['y'][i], motion['yaw'][i]
            measured.append(np.stack([value('ground_speed'), value('yaw_rate'), value('slip_cg'),
                                      np.cos(yaw) * dx + np.sin(yaw) * dy, np.cos(yaw) * dy - np.sin(yaw) * dx], 1))
        return dict(steering=np.array(steering), speed=np.array(speed), last=np.array(last), states=np.array(states),
                    measured=np.array(measured), ticks=ticks)

    def score(self, cal):
        """{horizon: {'yaw', 'slip', 'speed', 'position': one value per window}}, slam_rollout.score_window's numbers."""
        packed, result = pack(cal), {}
        for horizon, b in self.batches.items():
            states = b['states'].copy()
            states[:, 2] = [start_angle(c, cal) for c in b['last']]
            x, m = _batch(states, b['steering'], b['speed'], *packed, b['ticks']), b['measured']
            u, v = x[..., 3] * np.cos(x[..., 6]), x[..., 3] * np.sin(x[..., 6]) - self.lr * x[..., 5]
            slip = (x[..., 6] - m[..., 2] + np.pi) % (2 * np.pi) - np.pi
            end = x[:, -1, :2] - sr.ANCHOR - self.lr * np.stack([np.cos(x[:, -1, 4]), np.sin(x[:, -1, 4])], 1)
            rms = lambda e: np.sqrt(np.nanmean(e ** 2, 1))   # noqa: E731
            result[horizon] = dict(speed=rms(np.hypot(u, v) - m[..., 0]), yaw=rms(x[..., 5] - m[..., 1]), slip=rms(slip),
                                   position=np.linalg.norm(end - m[:, -1, 3:5], axis=1))
        return result
