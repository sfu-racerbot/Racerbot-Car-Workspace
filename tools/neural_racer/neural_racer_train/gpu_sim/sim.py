"""BatchedRaceSim: E environments x up to C cars, every tensor on one device.

One step() is one 25 ms control tick, in FidelityPlant's order:

    safety wrapper -> command delays -> actuation (speed loop, grip, servo,
    pid_accl) -> 5 x RK4 at 5 ms (IMU sampled every 20 ms) -> contacts ->
    race progress and reward -> sensors (scan one tick stale) -> history

Car state is gym's single-track state at the centre of gravity. Poses handed
in and out (levels, base_link for the preview) are the rear axle, as on the
car. Nothing in a rollout leaves the device.
"""
import math
from dataclasses import dataclass, field

import numpy as np
import torch

from neural_racer import observation as obs
from neural_racer.safety_wrapper import WrapperConfig
from neural_racer_train.gpu_sim import actuation, contact, imu as imu_mod, lidar, race as race_mod
from neural_racer_train.gpu_sim import observation_torch as ot
from neural_racer_train.gpu_sim import terrain as terrain_mod
from neural_racer_train.gpu_sim.dynamics import rk4, st_derivative
from neural_racer_train.gpu_sim.params import (CONTROL_DT, INTEGRATOR_DT, SPEED_DELAY_JITTER,
                                             RANDOMIZATION_PROFILES, BatchParams, CarParams,
                                             from_calibration, max_delay_ticks)
from neural_racer_train.gpu_sim.safety_torch import SafetyTorch, nominal_angles

SUBSTEPS = int(round(CONTROL_DT / INTEGRATOR_DT))       # 5
IMU_EVERY = 4                                           # substeps: 20 ms, 50 Hz
RANGE_MIN, RANGE_MAX = 0.05, 30.0                       # sim scan validity, as the car's driver reports
G_SLOPE = terrain_mod.G
HOLD_SPEED = 0.1                                        # m/s: with zero commanded, slower than this is stopped
PRIV_DIM = 256 + 8 + 18 + 4
EPISODE_REACTIVE, EPISODE_MAP, EPISODE_HANDOVER = 0, 1, 2


@dataclass
class Level:
    """One environment's episode: a track slot, a grid, a mode, a speed cap."""
    slot: int
    poses: np.ndarray                      # (n_cars, 3) rear-axle x, y, yaw
    start_idx: np.ndarray                  # (n_cars,) centreline indices
    episode_type: int = EPISODE_REACTIVE
    v_cap: float = 1.0
    imu_present: bool = True
    ref_offset: np.ndarray = field(default_factory=lambda: np.zeros((3, 2)))  # harmonics: amplitude, phase
    slam_drift: float = 0.0                # m, constant lateral error of the reference
    slam_heading: float = 0.0              # rad, heading error of the reference
    level_id: int = -1

    @property
    def n_cars(self) -> int:
        return len(self.poses)


class BatchedRaceSim:

    def __init__(self, num_envs: int, max_cars: int, pool, car: CarParams | None = None,
                 device='cpu', seed: int = 0, randomize: bool = True, laps: int = 3,
                 max_seconds: float = 90.0, cast_limit: float = 12.0, cast_iters: int = 48,
                 reward_cfg: race_mod.RewardConfig = race_mod.RewardConfig(),
                 wrapper_cfg: WrapperConfig = WrapperConfig(max_speed=6.37),
                 car_id: str | None = None, randomization: str = 'wide',
                 terrain: terrain_mod.TerrainParams | None = None):
        E, C = num_envs, max_cars
        if randomization not in RANDOMIZATION_PROFILES:
            raise ValueError(f'unknown randomization profile {randomization!r}')
        if car is None:
            car = from_calibration(car_id)
        self.randomization = randomization
        self.E, self.C, self.pool, self.car, self.device = E, C, pool, car, device
        self.gen = torch.Generator(device=device).manual_seed(seed)   # on-device: no host copies per tick
        self.randomize = randomize
        self.laps, self.max_ticks = laps, int(round(max_seconds / CONTROL_DT))
        self.cast_limit, self.cast_iters = cast_limit, cast_iters
        self.reward_cfg = reward_cfg
        self.p = BatchParams.constant(car, E, device)
        self.angles = lidar.beam_angles(obs.N_BEAMS, device=device)
        self.safety = SafetyTorch(wrapper_cfg, nominal_angles(), device)

        z = lambda *s, dt=torch.float32: torch.zeros(*s, device=device, dtype=dt)  # noqa: E731
        self.x = z(E, C, 7)
        self.active = z(E, C, dt=torch.bool)      # in this race
        self.alive = z(E, C, dt=torch.bool)       # still racing: not crashed, not finished
        self.slot = z(E, dt=torch.long)
        self.ep_type = z(E, dt=torch.long)
        self.v_cap = z(E)
        self.imu_on = z(E, dt=torch.bool)
        self.ref_offset = z(E, 3, 2)
        self.slam_drift, self.slam_heading = z(E), z(E)
        self.level_id = torch.full((E,), -1, dtype=torch.long, device=device)
        self.t = z(E, dt=torch.long)
        self.substep = z(E, dt=torch.long)
        self.prev_steer = z(E, C)
        self.imu_held = z(E, C, 3)
        self.gyro_bias = z(E, C)
        self.scan_now = torch.full((E, C, obs.N_BEAMS), RANGE_MAX, device=device)
        self.scan_next = self.scan_now.clone()
        self.hist = ot.ObsHistory(E, C, device)
        self.race = race_mod.RaceState(E, C, device)
        self._make_delays()
        # Ramps: None is the flat simulator, unchanged. `tilt` is what the car's own estimator reports (nose up, left
        # up, rad), `scan_kind` what each beam of the newest scan met (terrain.WALL, GROUND, CAR, NONE).
        self.terrain = terrain
        self.land = None
        if terrain is not None:
            if pool.max_ramps < 1:
                raise ValueError('terrain needs a TrackPool with max_ramps >= 1')
            self.land = terrain_mod.TerrainState(E, C, terrain, device, self.gen)
            self.tilt = z(E, C, 2)
            self.scan_kind = z(E, C, obs.N_BEAMS, dt=torch.uint8)
            self.kind_now = z(E, C, obs.N_BEAMS, dt=torch.uint8)
            a = self.angles
            self._beam_dirs = torch.stack([torch.cos(a), torch.sin(a), torch.zeros_like(a)], -1)

    # --- parameters, per car -----------------------------------------------------------

    def _make_delays(self):
        E, C, d = self.E, self.C, self.device
        per_car = lambda v: v.view(E, 1).expand(E, C)     # noqa: E731
        most = lambda name: max_delay_ticks(self.car, name, self.randomization)   # noqa: E731
        self.steer_delay = actuation.DelayLine((E, C), max(4, most('steer_delay_ticks')),
                                               per_car(self.p.steer_delay_ticks), device=d)
        self.speed_delay = actuation.DelayLine((E, C), max(self.car.speed_delay_ticks + SPEED_DELAY_JITTER,
                                                           most('speed_delay_ticks')),
                                              per_car(self.p.speed_delay_ticks), device=d)
        self.imu_delay = actuation.DelayLine((E, C, 3), max(2, most('imu_delay_ticks')),
                                             per_car(self.p.imu_delay_ticks), device=d)

    def _pc(self):
        """BatchParams viewed (E, 1), to broadcast against (E, C)."""
        vals = {k: v.unsqueeze(1) for k, v in vars(self.p).items() if isinstance(v, torch.Tensor)}
        return BatchParams(vals, self.device)

    # --- reset ---------------------------------------------------------------------------------

    def reset_envs(self, env_ids, levels):
        """Start a new episode in each env in env_ids, from its Level."""
        if len(env_ids) == 0:
            return
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        n = len(levels)
        if self.randomize:
            fresh = BatchParams.randomized(self.car, n, self.gen, self.device, self.randomization)
        else:
            fresh = BatchParams.constant(self.car, n, self.device)
        self.p.assign(ids, fresh)
        mask = torch.zeros(self.E, dtype=torch.bool, device=self.device)
        mask[ids] = True
        idx0 = torch.zeros(self.E, self.C, dtype=torch.long, device=self.device)
        for k, (e, lv) in enumerate(zip(ids.tolist(), levels)):
            if lv.n_cars > self.C:
                raise ValueError(f'level has {lv.n_cars} cars; the sim holds {self.C}')
            self.slot[e] = lv.slot
            self.ep_type[e] = lv.episode_type
            self.v_cap[e] = lv.v_cap
            self.imu_on[e] = lv.imu_present
            self.ref_offset[e] = torch.as_tensor(lv.ref_offset, dtype=torch.float32)
            self.slam_drift[e], self.slam_heading[e] = lv.slam_drift, lv.slam_heading
            self.level_id[e] = lv.level_id
            self.active[e] = False
            self.active[e, :lv.n_cars] = True
            self.x[e] = 0.0
            lr = float(self.p.lr[e])
            for c in range(lv.n_cars):
                px, py, yaw = (float(v) for v in lv.poses[c])
                self.x[e, c, 0] = px + lr * math.cos(yaw)       # rear axle -> CoG
                self.x[e, c, 1] = py + lr * math.sin(yaw)
                self.x[e, c, 4] = yaw
                idx0[e, c] = int(lv.start_idx[c])
        self.alive[ids] = self.active[ids]
        self.t[ids] = 0
        self.substep[ids] = 0
        self.prev_steer[ids] = 0.0
        self.imu_held[ids] = 0.0
        g = torch.randn(n, self.C, generator=self.gen, device=self.device)
        self.gyro_bias[ids] = g * self.p.imu_gyro_bias[ids].view(-1, 1)
        self._make_delays_for(ids)
        if self.land is not None:
            self.land.reset(mask, self.pool.ramps[self.slot], *self._rear_axle_flat(), self.p.wheelbase.view(-1, 1),
                            self.randomize)
            self.tilt = torch.where(mask.view(-1, 1, 1), self.land.tilt_line[-1], self.tilt)
        car_mask = mask.view(-1, 1).expand(self.E, self.C)
        self.hist.reset(car_mask)
        cx, cy = self.x[..., 0], self.x[..., 1]
        idx, s, _ = race_mod.project(self.pool, self.slot, cx, cy, idx0, window=5)
        self.race.reset(mask, idx, s)
        ranges = self._scan()
        self.scan_now[ids], self.scan_next[ids] = ranges[ids], ranges[ids]
        if self.land is not None:
            self.kind_now[ids] = self.scan_kind[ids]
        self._push_sensors(mask)

    def _make_delays_for(self, ids):
        for line, field_name in ((self.steer_delay, 'steer_delay_ticks'), (self.speed_delay, 'speed_delay_ticks'),
                                 (self.imu_delay, 'imu_delay_ticks')):
            d = getattr(self.p, field_name).long().clamp(0, line.max)
            line.delay[ids] = d[ids].view(-1, 1).expand(-1, self.C)
            line.reset(ids)

    # --- geometry --------------------------------------------------------------------------

    def _rear_axle(self):
        if self.land is not None:
            return self._rear_axle_flat(torch.cos(self.land.nose_up(self.p.wheelbase.view(-1, 1))))
        return self._rear_axle_flat()

    def _rear_axle_flat(self, shrink=1.0):
        lr = self.p.lr.view(-1, 1) * shrink
        yaw = self.x[..., 4]
        return self.x[..., 0] - lr * torch.cos(yaw), self.x[..., 1] - lr * torch.sin(yaw), yaw

    def _body_centre(self):
        """Chassis centres: midway between the axles, as FidelityPlant puts them
        (collision_body_center_x = physical_wheelbase / 2 from the rear axle), not at the CoG."""
        fwd = (self.p.wheelbase / 2 - self.p.lr).view(-1, 1)
        yaw = self.x[..., 4]
        return self.x[..., 0] + fwd * torch.cos(yaw), self.x[..., 1] + fwd * torch.sin(yaw)

    def _sensor(self, forward, up):
        """(position, body-to-map rotation) of a point `forward` of the rear axle and `up` off the ground, (E, C, ...)."""
        x, y, yaw = self._rear_axle()
        R = terrain_mod.rotation(yaw, self.land.nose_up(self.p.wheelbase.view(-1, 1)), self.land.left_up + self.land.lean)
        offset = torch.stack([forward.expand_as(x), torch.zeros_like(x), up.expand_as(x)], -1)
        return torch.stack([x, y, self.land.axles[..., 1]], -1) + (R * offset.unsqueeze(-2)).sum(-1), R

    def cast_from(self, forward, up, directions, cast_limit=None):
        """Exact (ranges, what was hit) of rays (B, 3) in the cars' axes from a sensor at (forward, up): (E, C, B)."""
        origin, R = self._sensor(forward, up)
        t = self.terrain
        centre, axes = self._sensor((self.p.wheelbase / 2).view(-1, 1),
                                    torch.full((1, 1), (t.body_bottom + t.body_top) / 2, device=self.device))
        half = torch.tensor([self.car.body_length / 2, self.car.body_width / 2, (t.body_top - t.body_bottom) / 2],
                            device=self.device)
        return terrain_mod.cast(self.pool, self.slot, self.pool.ramps[self.slot], origin, R, directions, t.wall_height,
                                (centre, axes, half, self.active) if self.C > 1 else None,
                                cast_limit=self.cast_limit if cast_limit is None else cast_limit, iters=self.cast_iters)

    def _scan(self):
        if self.land is not None:
            r, kind = self.cast_from(self.p.lidar_offset_x.view(-1, 1), self.land.lidar_height.view(-1, 1), self._beam_dirs)
            self.scan_kind = kind.to(torch.uint8)
            return lidar.add_noise(r, self.p.lidar_noise_std, self.p.lidar_dropout_rate, self.gen, RANGE_MAX)
        yaw = self.x[..., 4]
        fwd = (self.p.lidar_offset_x - self.p.lr).view(-1, 1)
        ox = self.x[..., 0] + fwd * torch.cos(yaw)
        oy = self.x[..., 1] + fwd * torch.sin(yaw)
        hx = torch.full_like(ox, self.car.body_length / 2)
        hy = torch.full_like(ox, self.car.body_width / 2)
        bx, by = self._body_centre()
        cars = (bx, by, yaw, hx, hy, self.active)
        r = lidar.cast(self.pool, self.slot, ox, oy, yaw, self.angles, cars,
                       cast_limit=self.cast_limit, iters=self.cast_iters)
        return lidar.add_noise(r, self.p.lidar_noise_std, self.p.lidar_dropout_rate, self.gen, RANGE_MAX)

    def _push_sensors(self, mask=None):
        enc, valid = ot.pool_scan(self.scan_now, RANGE_MIN, RANGE_MAX)
        n = torch.randn(self.E, self.C, generator=self.gen, device=self.device)
        speed = self.x[..., 3] * self.p.odom_speed_scale.view(-1, 1) * (1.0 + n * self.p.odom_speed_noise.view(-1, 1))
        # The delay line is shared by every env: only a real tick may advance it.
        # A reset env's first entry is its (zeroed) held sample, undelayed.
        imu = self.imu_delay.push(self.imu_held) if mask is None else self.imu_held
        if mask is None:
            self.hist.push_tick(enc, valid, speed, imu)
        else:
            # only the envs being reset get a first entry
            saved = {k: getattr(self.hist, k).clone() for k in ('scans', 'valid', 'speeds', 'imu', 'count')}
            self.hist.push_tick(enc, valid, speed, imu)
            keep = ~mask
            for k, v in saved.items():
                getattr(self.hist, k)[keep] = v[keep]

    # --- what the policies see -----------------------------------------------------------

    def mode(self):
        laps_done = torch.floor(self.race.total / self.pool.length[self.slot].view(-1, 1))
        handover = (self.ep_type == EPISODE_HANDOVER).view(-1, 1) & (laps_done >= 1)
        return ((self.ep_type == EPISODE_MAP).view(-1, 1) | handover).long().expand(self.E, self.C)

    def _centre_at(self, s):
        """Interpolated centreline (x, y, wl, wr, nx, ny) at arc lengths s (E, C, K)."""
        E = self.E
        n = self.pool.n_points[self.slot].view(E, 1, 1).float()
        L = self.pool.length[self.slot].view(E, 1, 1)
        u = torch.remainder(s, L) / L * n
        i0 = torch.floor(u).long()
        f = (u - i0).unsqueeze(-1)
        i0 = torch.remainder(i0, n.long())
        i1 = torch.remainder(i0 + 1, n.long())
        tab = self.pool.centre[self.slot]
        g = lambda i: torch.gather(tab, 1, i.reshape(E, -1, 1).expand(-1, -1, 5)).reshape(*s.shape, 5)  # noqa: E731
        a, b = g(i0), g(i1)
        p = a * (1 - f) + b * f
        t = b[..., :2] - a[..., :2]
        t = t / torch.linalg.norm(t, dim=-1, keepdim=True).clamp(min=1e-9)
        return p[..., 0], p[..., 1], p[..., 3], p[..., 4], -t[..., 1], t[..., 0]

    def _preview_and_race(self):
        E, C = self.E, self.C
        L = self.pool.length[self.slot].view(E, 1, 1)
        s = self.race.s.unsqueeze(-1) + obs.PREVIEW_SPACING * torch.arange(
            1, obs.PREVIEW_POINTS + 1, device=self.device).view(1, 1, -1)
        cx, cy, wl, wr, nx, ny = self._centre_at(s)
        off = torch.zeros_like(cx)
        for k in range(3):
            amp, ph = self.ref_offset[:, k, 0].view(E, 1, 1), self.ref_offset[:, k, 1].view(E, 1, 1)
            off = off + amp * torch.sin(2 * math.pi * (k + 1) * s / L + ph)
        off = torch.maximum(torch.minimum(off, 0.4 * torch.minimum(wl, wr)), -0.4 * torch.minimum(wl, wr))
        off = off + self.slam_drift.view(E, 1, 1)
        px, py = cx + nx * off, cy + ny * off
        u = torch.rand(cx.shape, generator=self.gen, device=self.device)
        wl2, wr2 = (wl - off) * (1 - 0.1 * u), (wr + off) * (1 - 0.1 * u)
        bx, by, yaw = self._rear_axle()
        yaw = yaw + self.slam_heading.view(E, 1)
        dx, dy = px - bx.unsqueeze(-1), py - by.unsqueeze(-1)
        c, sn = torch.cos(yaw).unsqueeze(-1), torch.sin(yaw).unsqueeze(-1)
        prev = torch.stack([(c * dx + sn * dy) / obs.PREVIEW_XY_SCALE, (-sn * dx + c * dy) / obs.PREVIEW_XY_SCALE,
                            wl2.clamp(min=0) / obs.PREVIEW_WIDTH_SCALE, wr2.clamp(min=0) / obs.PREVIEW_WIDTH_SCALE], dim=2)
        race = torch.zeros(E, C, obs.RACE_DIM, device=self.device)
        race[..., 0] = torch.remainder(self.race.s, L.view(E, 1)) / L.view(E, 1)
        race[..., 1] = 0.25          # v1: the car's node sends place 1 of 4, no gaps (plan B0 note)
        return prev, race

    def observe(self):
        prev, race = self._preview_and_race()
        imu_present = self.imu_on.view(-1, 1).expand(self.E, self.C)
        v_cap = self.v_cap.view(-1, 1).expand(self.E, self.C)
        return ot.build(self.hist, imu_present, self.mode(), v_cap, prev, race)

    def privileged(self):
        E, C = self.E, self.C
        s = self.race.s.unsqueeze(-1) + 0.25 * torch.arange(1, 65, device=self.device).view(1, 1, -1)
        cx, cy, wl, wr, _, _ = self._centre_at(s)
        bx, by, yaw = self._rear_axle()
        dx, dy = cx - bx.unsqueeze(-1), cy - by.unsqueeze(-1)
        c, sn = torch.cos(yaw).unsqueeze(-1), torch.sin(yaw).unsqueeze(-1)
        track = torch.cat([(c * dx + sn * dy) / 16, (-sn * dx + c * dy) / 16, wl / 2, wr / 2], dim=-1)
        ego = torch.stack([
            self.x[..., 3] / 5, self.x[..., 6], self.x[..., 5] / 3, self.x[..., 2] / 0.33,
            self.p.mu.view(-1, 1).expand(E, C), self.p.steer_delay_ticks.view(-1, 1).expand(E, C) / 4,
            self.p.speed_delay_ticks.view(-1, 1).expand(E, C) / 4, self.v_cap.view(-1, 1).expand(E, C) / 5], dim=-1)
        others = []
        for j in range(1, C):
            k = (torch.arange(C, device=self.device) + j) % C
            ox, oy = bx[:, k] - bx, by[:, k] - by
            oyaw = yaw[:, k] - yaw
            others.append(torch.stack([
                (torch.cos(yaw) * ox + torch.sin(yaw) * oy) / 10, (-torch.sin(yaw) * ox + torch.cos(yaw) * oy) / 10,
                torch.sin(oyaw), torch.cos(oyaw), self.x[:, k, 3] / 5, self.active[:, k].float()], dim=-1))
        while len(others) < 3:
            others.append(torch.zeros(E, C, 6, device=self.device))
        L = self.pool.length[self.slot].view(E, 1)
        racef = torch.stack([torch.remainder(self.race.s, L) / L, self.race.place(self.active).float() / 4,
                             (self.race.total / L) / self.laps,
                             (1 - self.t.float() / self.max_ticks).view(-1, 1).expand(E, C)], dim=-1)
        return torch.cat([track, ego, *others[:3], racef], dim=-1)

    def opponent_targets(self):
        """(E, C, 4, 13) ground truth for the opponent forecast head: the other
        cars sorted by distance, presence, then positions now in the car frame.
        (The future positions are filled in by the trainer from later ticks.)"""
        E, C = self.E, self.C
        bx, by, yaw = self._rear_axle()
        out = torch.zeros(E, C, obs.OPP_SLOTS, 3, device=self.device)
        d = torch.cdist(torch.stack([bx, by], -1), torch.stack([bx, by], -1))
        d = d + torch.eye(C, device=self.device) * 1e6
        d = torch.where(self.active.unsqueeze(1), d, torch.full_like(d, 1e6))
        order = d.argsort(-1)[..., :obs.OPP_SLOTS]
        for slot in range(min(obs.OPP_SLOTS, C - 1)):
            k = order[..., slot]
            ox = torch.gather(bx, 1, k) - bx
            oy = torch.gather(by, 1, k) - by
            present = torch.gather(d, 2, k.unsqueeze(-1)).squeeze(-1) < 1e5
            out[..., slot, 0] = present.float()
            out[..., slot, 1] = torch.cos(yaw) * ox + torch.sin(yaw) * oy
            out[..., slot, 2] = -torch.sin(yaw) * ox + torch.cos(yaw) * oy
        return out

    # --- one control tick -------------------------------------------------------------------

    def _actuate_on_terrain(self, steer, speed, pc):
        """actuation.actuate on a slope: the speed loop's integral carries the car's weight up it, inside the measured
        limits, and the grip clamp knows how much load the tyres have."""
        p, v = pc, self.x[..., 3]
        command = torch.clamp(speed, p.speed_min, p.speed_max) * p.speed_command_scale
        diff = command - v
        up = torch.minimum(p.speed_loop_accel_gain * diff, p.speed_loop_accel_max)
        down = -torch.minimum(p.speed_loop_brake_gain * (-diff - p.speed_loop_brake_deadband).clamp_min(0), p.speed_loop_brake_max)
        asked = torch.where(diff >= 0, up, down)
        pull = G_SLOPE * torch.sin(self.land.nose_up(p.wheelbase))
        effort = self.land.grade_effort
        self.land.grade_effort = effort + (pull - effort) * min(1.0, CONTROL_DT / self.terrain.grade_settle_s)
        accel = torch.minimum(torch.maximum(asked + self.land.grade_effort, -p.speed_loop_brake_max), p.speed_loop_accel_max)
        accel = actuation.accl_constraints(v, accel, p.v_switch, p.a_max, p.gym_v_min, p.gym_v_max)
        load = self.land.load.mean(-1).clamp(0.02, 1.5)
        lighter = BatchParams({**{k: t for k, t in vars(p).items() if isinstance(t, torch.Tensor)}, 'a_max': p.a_max * load},
                              self.device)
        wheel = actuation.wheel_angle(actuation.linkage(steer * p.steer_gain + p.steer_trim_error, p), p)
        wheel = actuation.grip_clamp(wheel, v, accel, lighter)
        return torch.stack([actuation.servo_velocity(wheel, self.x[..., 2], p), accel], -1), command <= 0.0

    def _ride_terrain(self, u, pc, held):
        """One integrator step on the slope (sim_fidelity/terrain.py's order): tyres by load, gravity, the map distance a
        slope shortens, then the axles."""
        land, before = self.land, self.x
        lf, lr = land.load[..., 0], land.load[..., 1]
        limit = torch.maximum(pc.a_max, pc.speed_loop_accel_max) * 0.5 * (lf + lr)
        u = torch.stack([u[..., 0], torch.minimum(torch.maximum(u[..., 1], -limit), limit)], -1)
        loaded = BatchParams({**{k: t for k, t in vars(pc).items() if isinstance(t, torch.Tensor)},
                              'C_Sf': pc.C_Sf * lf, 'C_Sr': pc.C_Sr * lr}, self.device)
        after = rk4(before, u, loaded, INTEGRATOR_DT)
        nose = land.nose_up(pc.wheelbase)
        along, across = land.gravity(nose)
        beta, v = after[..., 6], after[..., 3]
        ground = (lf > 0) | (lr > 0)
        v2 = torch.where(ground, v + (along * torch.cos(beta) + across * torch.sin(beta)) * INTEGRATOR_DT, v)
        beta2 = torch.where(ground & (v > 0.5), beta + (across * torch.cos(beta) - along * torch.sin(beta))
                            / v.clamp(min=0.5) * INTEGRATOR_DT, beta)
        stop = held & (before[..., 3] >= 0) & ((v2 < 0) | ((before[..., 3] <= HOLD_SPEED) & (v2 <= HOLD_SPEED)))
        v2 = torch.where(stop, torch.zeros_like(v2), v2)
        shrink = torch.cos(nose)
        xy = before[..., :2] + (after[..., :2] - before[..., :2]) * shrink.unsqueeze(-1)
        x = torch.stack([xy[..., 0], xy[..., 1], after[..., 2], v2, after[..., 4], after[..., 5], beta2], -1)
        back = pc.lr * shrink
        (u0, w0), (u1, w1) = ((q[..., 3] * torch.cos(q[..., 6]), q[..., 3] * torch.sin(q[..., 6])) for q in (before, x))
        cornering = (w1 - w0) / INTEGRATOR_DT + x[..., 5] * (u0 + u1) / 2
        land.ride(self.pool.ramps[self.slot], x[..., 0] - back * torch.cos(x[..., 4]), x[..., 1] - back * torch.sin(x[..., 4]),
                  x[..., 4], pc.wheelbase, cornering, INTEGRATOR_DT)
        return x, u, loaded

    def step(self, actions):
        """actions (E, C, 2): the networks' (steering, speed). Returns a dict of (E, C) / (E,) tensors."""
        E, C = self.E, self.C
        pc = self._pc()
        alive_before = self.alive.clone()
        v_cap = self.v_cap.view(-1, 1).expand(E, C)
        steer, speed, stopped, intervened = self.safety.apply(
            actions[..., 0], actions[..., 1], self.scan_now, RANGE_MIN, RANGE_MAX, self.prev_steer, CONTROL_DT, v_cap)
        steer = torch.where(self.alive, steer, torch.zeros_like(steer))
        speed = torch.where(self.alive, speed, torch.zeros_like(speed))
        d_steer = steer - self.prev_steer
        self.prev_steer = steer

        d_s = self.steer_delay.push(steer)
        d_v = self.speed_delay.push(speed)
        if self.land is None:
            u = actuation.actuate(d_s, d_v, self.x[..., 3], self.x[..., 2], pc)
        else:
            u, held = self._actuate_on_terrain(d_s, d_v, pc)
        dist = (self.p.imu_offset_x - self.p.lr).view(-1, 1)
        for _ in range(SUBSTEPS):
            before = self.x
            if self.land is None:
                self.x = rk4(self.x, u, pc, INTEGRATOR_DT)
            else:
                self.x, u_now, pc_now = self._ride_terrain(u, pc, held)
            self.substep += 1
            # Computed every substep and masked, rather than `if take.any():` --
            # that test is a GPU->host sync, five times a tick.
            take = (self.substep % IMU_EVERY == 0).view(-1, 1)
            f = st_derivative(self.x, u, pc) if self.land is None else st_derivative(self.x, u_now, pc_now)
            gz, ax, ay = imu_mod.specific_force(self.x, f, dist)
            if self.land is not None:      # the IMU also feels the slope, and turns with the car
                nose = self.land.nose_up(self.p.wheelbase.view(-1, 1))
                ax = ax + (self.x[..., 3] - before[..., 3]) / INTEGRATOR_DT - f[..., 3] + G_SLOPE * torch.sin(nose)
                ay = ay + G_SLOPE * torch.cos(nose) * torch.sin(self.land.left_up + self.land.lean)
                gz = gz * torch.cos(nose) * torch.cos(self.land.left_up + self.land.lean)
            noise = torch.randn(E, C, 3, generator=self.gen, device=self.device)
            sample = torch.stack([
                gz + self.gyro_bias + noise[..., 0] * self.p.imu_gyro_noise.view(-1, 1),
                ax + noise[..., 1] * self.p.imu_accel_noise.view(-1, 1),
                ay + noise[..., 2] * self.p.imu_accel_noise.view(-1, 1)], dim=-1)
            self.imu_held = torch.where(take.unsqueeze(-1), sample, self.imu_held)
        self.x[..., 4] = actuation.wrap_angle(self.x[..., 4])
        bad = ~torch.isfinite(self.x).all(-1)
        self.x = torch.where(bad.unsqueeze(-1), torch.zeros_like(self.x), self.x)

        yaw = self.x[..., 4]
        hx = torch.full_like(yaw, self.car.body_length / 2)
        hy = torch.full_like(yaw, self.car.body_width / 2)
        cx, cy = self._body_centre()
        wall = contact.wall_contact(self.pool, self.slot, cx, cy, yaw, hx, hy) & self.active
        vx = self.x[..., 3] * torch.cos(yaw + self.x[..., 6])
        vy = self.x[..., 3] * torch.sin(yaw + self.x[..., 6])
        touch, fault = contact.car_contacts(cx, cy, yaw, vx, vy, hx, hy, self.active)

        bx, by, _ = self._rear_axle()
        idx, s, _ = race_mod.project(self.pool, self.slot, self.x[..., 0], self.x[..., 1], self.race.idx)
        ds, gained = self.race.update(idx, s, self.pool.length[self.slot], self.alive, self.active)
        L = self.pool.length[self.slot].view(-1, 1)
        done_laps = (self.race.total >= self.laps * L) & self.alive
        n_cars = self.active.sum(-1, keepdim=True).float()
        place = self.race.place(self.active).float()
        bonus = torch.where(n_cars > 1, self.reward_cfg.finish * (n_cars - place) / (n_cars - 1).clamp(min=1),
                            torch.zeros_like(place))
        r = race_mod.reward(self.reward_cfg, ds, gained, fault & alive_before, touch & alive_before,
                            wall & alive_before, intervened & alive_before, d_steer, CONTROL_DT)
        r = r + torch.where(done_laps, bonus, torch.zeros_like(bonus))
        crashed = alive_before & (wall | fault | bad)
        r = torch.where(alive_before, r, torch.zeros_like(r))
        self.alive = self.alive & ~crashed & ~done_laps

        self.t += 1
        timeout = self.t >= self.max_ticks
        env_done = timeout | ~self.alive.any(-1)
        # sensors for the next tick: the scan is one tick stale, like the car's
        self.scan_now = self.scan_next
        if self.land is not None:
            self.kind_now = self.scan_kind
            self.tilt = self.land.read_tilt(self.land.nose_up(self.p.wheelbase.view(-1, 1)), CONTROL_DT)
        self.scan_next = self._scan()
        self.hist.push_command(steer, speed)
        self._push_sensors()
        return {'reward': r, 'terminal': crashed | done_laps, 'alive': alive_before,
                'env_done': env_done, 'timeout': timeout, 'wall': wall, 'fault': fault, 'touch': touch,
                'intervened': intervened & alive_before, 'finished': done_laps, 'progress': ds,
                'place': place, 'speed': self.x[..., 3]}
