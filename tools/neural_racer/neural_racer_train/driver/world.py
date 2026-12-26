"""The batched training simulator: many races at once, on the club's kind of course.

The car model is the one gpu_sim already has (gym's single-track car, this car's fitted speed loop, servo and delays);
its functions are imported, not copied. What is new here:

    the course    every lap has the map racer's line beside it, and the network's map can be a little wrong
    the floor     grip that differs between runs and round the lap, left and right, and falls past its peak
    other cars    parked, slow, quick, weaving and braking ones, and copies of the network itself
    the ground    ramps, and a body that leans out of corners: beams meet the floor, or pass over the walls and see nothing
                  (gpu_sim.terrain, the ramps thread's model, with this simulator's quick rays)
    the sensors   any of them can be missing for a whole run or fail partway
    both cars     each run draws car 1 or car 2, so one network learns to drive either

One step is one 25 ms tick. Shapes: E runs, C cars in each; car 0 is the learner's.
"""
import math
from dataclasses import dataclass, field, replace

import torch

from neural_racer.driver import inputs
from neural_racer.driver import ramps as slopes
from neural_racer_train.driver import courses
from neural_racer_train.gpu_sim import actuation, contact, lidar, terrain
from neural_racer_train.gpu_sim.dynamics import accl_constraints, rk4, st_derivative
from neural_racer_train.gpu_sim.imu import specific_force
from neural_racer_train.gpu_sim.params import (CONTROL_DT, FLOORS_RANDOMIZATION, G, INTEGRATOR_DT, RANDOMIZATION_PROFILES,
                                               BatchParams, from_calibration)
from neural_racer_train.track_pool import TrackPool

SUBSTEPS = int(round(CONTROL_DT / INTEGRATOR_DT))
MAX_DELAY = 8                                   # ticks a delay line can hold
STEER_LIMIT = {'rb1': 0.33, 'rb2': 0.42}        # rad, the cars' own max_steering_angle (gap_follow.yaml per car)
NOBODY, POLICY, PARKED, STEADY, WEAVE, STOPPER, PAST = range(7)      # who drives a seat; PAST is an older copy of the network

# Spreads round each car's own fit. Wider than the older 'floors' profile wherever the replays or the venue tuner found the
# simulator wrong, so that the real car falls inside: docs/neural-racer-driver.md, "What the simulator gets wrong".
RANDOMIZATION = {
    **FLOORS_RANDOMIZATION,
    'mu': ('range', (0.28, 0.85)),
    'm': ('rel', 0.10), 'cog_front_fraction': ('abs', 0.04), 'I': ('rel', 0.35), 'h': ('rel', 0.30),
    'speed_command_scale': ('rel', 0.05), 'odom_speed_scale': ('rel', 0.05),
    'speed_loop_accel_gain': ('rel', 0.40), 'speed_loop_accel_max': ('rel', 0.25),
    'speed_loop_brake_gain': ('rel', 0.35), 'speed_loop_brake_max': ('range', (2.0, 4.5)),
    'speed_loop_brake_deadband': ('range', (0.0, 0.4)),
    # Car 1's model spends all of its cornering grip on braking, car 2's fit almost none. Neither is certain.
    'longitudinal_grip_coupling': ('range', (0.1, 1.0)),
    'steer_delay_ticks': ('tick_jitter', 2), 'speed_delay_ticks': ('tick_jitter', 2),
    'lidar_noise_std': ('range', (0.005, 0.03)), 'lidar_dropout_rate': ('range', (0.0, 0.03)),
    'imu_accel_noise': ('range', (0.1, 1.5)), 'imu_gyro_noise': ('range', (0.003, 0.05)),
}
RANDOMIZATION_PROFILES['driver'] = (RANDOMIZATION, 0.08)

# Chance a group of inputs is missing for a whole run, and chance per run that it fails partway.
MISSING = {'map_scan': 0.12, 'line': 0.12, 'cars': 0.40, 'vesc_imu': 0.15, 'bno_imu': 0.25, 'fused': 0.30, 'steer_measured': 0.30,
           'servo': 0.30, 'grip': 0.25, 'tilt': 0.25, 'wheel': 0.03, 'depth': 0.30, 'practice': 0.45, 'corner_points': 0.35}
FAILS = 0.10
LIDAR_Z = {'rb1': 0.14, 'rb2': 0.11}            # m; drawn 2 cm either way
HAS_DEPTH = ('rb2',)                            # car 1 has no depth camera
MAX_RAMPS = 2
HOLD = 0.1                                      # m/s: told to stand still and slower than this, a car stands
# The RealSense: 87 x 58 degrees, 6 m, its lens 15 cm up (a guess: docs/ramps.md). Two rays across and one down per cell.
EYE_X, EYE_Z, EYE_H, EYE_V, EYE_REACH = 0.32, 0.15, math.radians(87.0), math.radians(58.0), 6.0
EYE_EVERY = 3                                   # ticks between pictures: 13 a second
EYE_LATE = 3                                    # ticks a picture is old when it arrives
TRAINED = tuple(MISSING) + ('pose', 'scan_previous')


@dataclass(frozen=True)
class WorldConfig:
    cars: tuple = ('rb2',)                      # which real cars a run may draw
    beams: int = 180                            # LiDAR beams cast (a multiple of 180)
    cast_steps: int = 24
    sensing: int = 1                            # cars that read sensors; all of them only for self-play
    seconds: float = 30.0
    laps: float = 3.0
    v_cap: tuple = (1.0, 5.0)                   # m/s, drawn per run: the speed ladder is part of training
    grip_scale: float = 1.0                     # shrinks or widens every spread, for a curriculum
    seats: dict = field(default_factory=lambda: {NOBODY: 0.5, PARKED: 0.1, STEADY: 0.25, WEAVE: 0.1, STOPPER: 0.05})
    time_trial: float = 0.35                    # share of runs alone, told no other car can exist
    fixed: dict | None = None                   # overrides for tests and checks: any drawn value by name


@dataclass(frozen=True)
class Reward:
    progress: float = 1.0                       # per metre along the lap
    crash: float = 25.0                         # in metres of progress. At 8 it paid to go a little faster and touch something every 40 m
    crash_speed: float = 4.0                    # more per m/s
    near: float = 0.15                          # per tick, at a wall; none beyond near_m
    near_m: float = 0.08
    jerk: float = 0.02
    idle: float = 0.02
    passed: float = 3.0
    flying: float = 0.05                        # per tick with every wheel off the ground


def cast(pool, slot, ox, oy, yaw, angles, limit: float = inputs.R_MAX, steps: int = 18, fine: int = 4):
    """gpu_sim.lidar.cast for training: distances (E, K, B) to the walls for the first K cars, within a few cm of the exact
    one and four times as quick. It strides on the nearest map cell, and only interpolates for the last steps to the wall."""
    E, K = ox.shape
    a = yaw.unsqueeze(-1) + angles
    dx, dy = torch.cos(a), torch.sin(a)
    x0, y0 = ox.unsqueeze(-1).expand_as(a), oy.unsqueeze(-1).expand_as(a)
    H, W = pool.sdf.shape[-2:]
    res = pool.res
    origin = pool.origin[slot]
    gx, gy = (x0 - origin[:, 0].view(E, 1, 1)) / res, (y0 - origin[:, 1].view(E, 1, 1)) / res   # in cells
    flat, base = pool.sdf.view(-1), (slot * H * W).view(E, 1, 1)
    t = torch.zeros_like(a)
    for _ in range(steps):
        col, row = (gx + t * dx / res).long().clamp(0, W - 1), (gy + t * dy / res).long().clamp(0, H - 1)
        d = flat[base + row * W + col].float()
        t = torch.minimum(t + (d - 0.04).clamp(min=0.0) + 0.01 * (d > 0.0), torch.full_like(t, limit))
    where = slot.view(E, 1, 1).expand_as(a)
    for _ in range(fine):
        t = (t + pool.sample(where, x0 + t * dx, y0 + t * dy)).clamp(0.0, limit)
    return t


def cars_in(ox, oy, yaw, angles, cars):
    """[(distance (E, K, B) or inf, j)] to each other car's outline. cars: (cx, cy, yaw, half length, half width, active),
    each (E, C); car k never sees itself."""
    E, K = ox.shape
    a = yaw.unsqueeze(-1) + angles
    dx, dy = torch.cos(a), torch.sin(a)
    x0, y0 = ox.unsqueeze(-1).expand_as(a), oy.unsqueeze(-1).expand_as(a)
    cx, cy, cyaw, hx, hy, active = cars
    out = []
    for j in range(cx.shape[1]):
        one = lambda v: v[:, j].view(E, 1, 1)                                               # noqa: E731, B023
        hit = lidar.ray_box(x0, y0, dx, dy, one(cx), one(cy), one(cyaw), one(hx), one(hy))
        hit = torch.where(one(active), hit, math.inf)
        if j < K:
            hit[:, j] = math.inf
        out.append(hit)
    return out


def beam_rise(nose, left, angles, up=0.0):
    """Metres up per metre along the map, (E, K, B), for beams at `angles` and `up` (tan of their own height) on a tilted car."""
    n, m = nose.unsqueeze(-1), left.unsqueeze(-1)
    c, s = torch.cos(angles), torch.sin(angles)
    z = c * torch.sin(n) + s * torch.cos(n) * torch.sin(m) + up * torch.cos(n) * torch.cos(m)
    return z / torch.sqrt((1.0 + up ** 2 - z ** 2).clamp(min=1e-3))


def _same_linkage(models: list) -> list:
    """The same cars, with steering tables of one length, so a batch can hold both. A car without one gets a straight one."""
    points = max(len(m.linkage_commands) for m in models)
    straight = tuple(-1.0 + 2.0 * k / (points - 1) for k in range(points)) if points else ()
    out = [m if m.linkage_commands else replace(m, linkage_commands=straight, linkage_angles=straight) for m in models]
    if any(len(m.linkage_commands) != points for m in out):
        raise ValueError('steering tables of different lengths')
    return out


class World:
    def __init__(self, envs: int, cars: int, library: list, cfg: WorldConfig = WorldConfig(), device='cpu', seed: int = 0,
                 reward: Reward = Reward()):
        self.E, self.C, self.cfg, self.device, self.reward_cfg = envs, cars, cfg, device, reward
        self.K = min(cfg.sensing, cars)
        self.gen = torch.Generator(device=device).manual_seed(seed)
        size = [max(16, *(int(item[1].shape[k]) for item in library)) for k in (0, 1)]
        self.pool = TrackPool(len(library), canvas=tuple(size), max_points=8, device=device, max_ramps=MAX_RAMPS)
        self.pool.ramps[..., 4:7] = 1.0                                                     # an empty row: no height, no 0/0
        self.lines = torch.zeros(len(library), courses.LINE_POINTS, len(courses.COLUMNS), device=device)
        for k, (_, sdf, origin, line, ramps) in enumerate(library):
            if len(ramps):
                self.pool.ramps[k, :len(ramps)] = torch.as_tensor(ramps, dtype=torch.float32, device=device)
            h, w = sdf.shape
            self.pool.sdf[k, :h, :w] = torch.as_tensor(sdf, device=device).to(self.pool.sdf.dtype)
            self.pool.origin[k] = torch.tensor(origin, device=device)
            self.lines[k] = torch.as_tensor(line, device=device)
        d = torch.roll(self.lines[..., :2], -1, 1) - self.lines[..., :2]
        self.length = torch.linalg.norm(d, dim=-1).sum(-1)
        self.heading = torch.atan2(d[..., 1], d[..., 0])
        self.names = [n for n, *_ in library]
        self.models = _same_linkage([from_calibration(c) for c in cfg.cars])
        self.limits = torch.tensor([STEER_LIMIT[c] for c in cfg.cars], device=device)
        self.heights = torch.tensor([LIDAR_Z[c] for c in cfg.cars], device=device)
        self.eyes = torch.tensor([c in HAS_DEPTH for c in cfg.cars], device=device)
        self.angles = (torch.arange(cfg.beams, device=device) + 0.5) * inputs.FOV / cfg.beams - inputs.FOV / 2
        self.map_angles = torch.as_tensor(inputs.bin_angles(), dtype=torch.float32, device=device)
        E, C = envs, cars
        z = lambda *s, dt=torch.float32: torch.zeros(*s, device=device, dtype=dt)          # noqa: E731
        self.p = BatchParams.constant(self.models[0], E, device)
        self.x = z(E, C, 7)
        self.active, self.alive = z(E, C, dt=torch.bool), z(E, C, dt=torch.bool)
        self.slot, self.t = z(E, dt=torch.long), z(E, dt=torch.long)
        self.driver, self.trait = z(E, C, dt=torch.long), z(E, C, 3)
        self.s, self.total = z(E, C), z(E, C)
        self.v_cap, self.steer_limit = z(E), z(E)
        self.alone = z(E, dt=torch.bool)
        self.lidar_z, self.heights_told, self.wall_h, self.beyond, self.leans = z(E), z(E), z(E), z(E), z(E, 1)
        self.land = terrain.TerrainState(E, C, replace(terrain.TerrainParams(), lean=self.leans), device, self.gen)
        self.tilt = z(E, C, 2)
        cols = (torch.arange(2 * inputs.DEPTH_COLS, device=device) + 0.5 - inputs.DEPTH_COLS) / inputs.DEPTH_COLS
        rows = (torch.arange(inputs.DEPTH_ROWS, device=device) + 0.65 - inputs.DEPTH_ROWS / 2) / (inputs.DEPTH_ROWS / 2)
        self.eye_angles = -torch.atan(cols * math.tan(EYE_H / 2))                           # left of the picture first
        self.eye_up = -(rows * math.tan(EYE_V / 2)).view(-1, 1) * torch.cos(self.eye_angles)  # metres up per metre along the map
        self.pictures = torch.full((EYE_LATE + 1, E, self.K, inputs.DEPTH_DIM), inputs.R_MAX, device=device)     # newest first
        self.picture, self.picture_age = torch.full((E, self.K, inputs.DEPTH_DIM), inputs.R_MAX, device=device), z(E)
        self.grip = {k: z(E) for k in ('left', 'fall', 'patch', 'patch_at', 'patch_len')}
        self.told = z(E, 5)                                                                 # the grip numbers it is given
        self.have = {g: z(E, dt=torch.bool) for g in MISSING}
        self.fails_at = {g: z(E) for g in MISSING}
        self.map_error, self.map_walk, self.map_shift = z(E, 3), z(E, C, 3), z(E)
        self.line_error, self.yaw_bias = z(E, 2), z(E, C)
        self.table_error = z(E, 4)                                                          # practised speed, go, turn; ripple
        self.cmd, self.steer_old = z(E, C, 2), z(E, C)
        self.imu, self.yaw_rate_old = z(E, C, 3), z(E, C)
        lines = lambda *shape: actuation.DelayLine((E, C, *shape), MAX_DELAY, torch.zeros(E, C, dtype=torch.long, device=device), device=device)  # noqa: E731,E501
        self.steer_line, self.speed_line, self.imu_line = lines(), lines(), lines(3)
        self.scans = torch.full((3, E, self.K, inputs.N_BINS), inputs.R_MAX, device=device)      # newest first
        self.valid = z(E, self.K, inputs.N_BINS)
        self.hist = z(E, self.K, len(inputs.HISTORY), inputs.HIST_TICKS)
        self.ahead = z(E, C, dt=torch.bool)
        self.outcome = {k: 0 for k in ('runs', 'finished', 'wall', 'car', 'late', 'passes')}
        self.lap_seconds = []
        self.ticks = 0
        self.reset(torch.ones(E, dtype=torch.bool, device=device))
        if not cfg.fixed:                                                                   # so that they do not all end at once
            self.t = torch.randint(0, int(cfg.seconds / CONTROL_DT), (E,), generator=self.gen, device=device)

    # --- drawing a run ---------------------------------------------------------------------------------------------

    def _u(self, *shape, lo=0.0, hi=1.0):
        return lo + (hi - lo) * torch.rand(*shape, generator=self.gen, device=self.device)

    def _fixed(self, name, value):
        fixed = self.cfg.fixed or {}
        return torch.full_like(value, fixed[name]) if name in fixed else value

    def reset(self, mask):
        ids = mask.nonzero().flatten()
        n = len(ids)
        if n == 0:
            return
        cfg, C, dev = self.cfg, self.C, self.device
        which = torch.randint(len(self.models), (n,), generator=self.gen, device=dev)
        fresh = BatchParams.randomized(self.models[0], n, self.gen, dev, 'driver')
        for k, model in enumerate(self.models[1:], start=1):
            other, take = BatchParams.randomized(model, n, self.gen, dev, 'driver'), which == k
            for name, v in vars(other).items():
                if isinstance(v, torch.Tensor):
                    getattr(fresh, name)[take] = v[take]
        for name, v in (cfg.fixed or {}).items():
            if isinstance(getattr(fresh, name, None), torch.Tensor):
                getattr(fresh, name)[:] = v
        fresh._derive()
        self.p.assign(ids, fresh)
        self.steer_limit[ids] = self.limits[which]
        self.heights_told[ids] = self.heights[which]
        self.lidar_z[ids] = self.heights[which] + self._u(n, lo=-0.02, hi=0.02)
        self.wall_h[ids] = self._fixed('wall_h', self._u(n, lo=0.15, hi=0.40))               # nobody has measured the club's walls
        self.leans[ids] = self._fixed('lean', math.radians(1.0) * self._u(n, lo=0.5, hi=1.5)).view(n, 1)
        self.beyond[ids] = self._fixed('beyond', self._u(n, lo=2.0, hi=16.0))                # what a beam over the wall meets, if anything
        self.slot[ids] = self._fixed('slot', torch.randint(self.pool.slots, (n,), generator=self.gen, device=dev))
        self.v_cap[ids] = self._fixed('v_cap', self._u(n, lo=cfg.v_cap[0], hi=cfg.v_cap[1]))
        # the floor: left against right, how much grip goes once it slides, and one stretch that is slicker or grippier
        self.grip['left'][ids] = self._fixed('left', self._u(n, lo=-0.06, hi=0.06))
        self.grip['fall'][ids] = self._fixed('fall', self._u(n, lo=0.0, hi=0.12))
        self.grip['patch'][ids] = self._fixed('patch', self._u(n, lo=-0.18, hi=0.12) * (self._u(n) < 0.6))
        self.grip['patch_at'][ids] = self._u(n)
        self.grip['patch_len'][ids] = self._u(n, lo=0.05, hi=0.5)
        # what the venue tuner tells it: up to 15% wrong either way
        wrong = 1.0 + self._fixed('grip_error', self._u(n, lo=-0.15, hi=0.15))
        limit = self.p.mu[ids] * G
        side = self.grip['left'][ids]
        self.told[ids] = torch.stack([limit * (1 + side) * wrong, limit * (1 - side) * wrong,
                                      torch.minimum(limit, self.p.speed_loop_brake_max[ids]) * wrong,
                                      (self.p.speed_delay_ticks[ids] + 1) * CONTROL_DT + self._u(n, lo=0.0, hi=0.05)
                                      + 1.0 / self.p.speed_loop_brake_gain[ids],
                                      self.p.steer_delay_ticks[ids] * CONTROL_DT], -1)
        for g, share in MISSING.items():
            always = (cfg.fixed or {}).get(f'have_{g}')
            self.have[g][ids] = (self._u(n) >= share) if always is None else bool(always)
            if g == 'depth':
                self.have[g][ids] &= self.eyes[which]
            self.fails_at[g][ids] = torch.where(self._u(n) < (FAILS if always is None else 0.0), self._u(n, hi=cfg.seconds),
                                                torch.full((n,), math.inf, device=dev))
        # the map: a constant offset, a wander, and walls drawn a little thick or thin
        scale = torch.tensor([0.05, 0.05, math.radians(1.0)], device=dev)
        self.map_error[ids] = (2 * self._u(n, 3) - 1) * scale * (0.0 if (cfg.fixed or {}).get('perfect_map') else 1.0)
        self.map_shift[ids] = self._u(n, lo=-0.04, hi=0.06) * (0.0 if (cfg.fixed or {}).get('perfect_map') else 1.0)
        self.map_walk[ids] = 0.0
        self.line_error[ids] = torch.stack([self._u(n, lo=0.85, hi=1.12), self._u(n, lo=-0.05, hi=0.05)], -1)
        # a practised table is close, not perfect: the speeds up to 12% low or 4% high, the points up to 30 cm out
        self.table_error[ids] = torch.stack([self._u(n, lo=0.88, hi=1.04), self._u(n, lo=-0.3, hi=0.3),
                                             self._u(n, lo=-0.3, hi=0.3), 6.28 * self._u(n)], -1)
        # the grid: the learner anywhere on the lap, the others ahead of or behind it
        who = torch.tensor(list(cfg.seats), device=dev)
        chance = torch.tensor([float(v) for v in cfg.seats.values()], device=dev)
        seat = who[torch.multinomial(chance, n * C, replacement=True, generator=self.gen)].view(n, C)
        self.alone[ids] = self._u(n) < cfg.time_trial if 'alone' not in (cfg.fixed or {}) else bool(cfg.fixed['alone'])
        seat[self.alone[ids]] = NOBODY
        seat[:, 0] = POLICY
        self.driver[ids], self.trait[ids] = seat, self._u(n, C, 3)
        self.active[ids] = seat != NOBODY
        L = self.length[self.slot[ids]].view(n, 1)
        start = self._fixed('start', self._u(n)).view(n, 1) * L
        gap = 1.2 + 3.5 * self._u(n, C)
        sign = torch.where(self._u(n, C) < 0.75, 1.0, -1.0)                                 # mostly in front, to be passed
        gap[:, 0] = 0.0
        s = torch.remainder(start + torch.cumsum(gap, 1) * sign, L)
        self.s[ids], self.total[ids] = s, 0.0
        row = self._line_at(s.unsqueeze(-1), self.slot[ids]).squeeze(2)
        yaw = self._heading_at(s, self.slot[ids])
        room = torch.where(self._u(n, C) < 0.5, row[..., 4], -row[..., 5])
        hard = self._fixed('hard', self._u(n, 1) ** 2)                                      # most starts are easy ones
        off = hard * (room.abs() - 0.25).clamp(min=0) * torch.sign(room) * self._u(n, 1)
        off = torch.where(seat == PARKED, off * 1.2, off)
        yaw = yaw + hard * self._u(n, C, lo=-0.3, hi=0.3)
        self.x[ids] = 0.0
        lr = self.p.lr[ids].view(n, 1)
        h = self._heading_at(s, self.slot[ids])
        self.x[ids, :, 0] = row[..., 0] - off * torch.sin(h) + lr * torch.cos(yaw)
        self.x[ids, :, 1] = row[..., 1] + off * torch.cos(h) + lr * torch.sin(yaw)
        self.x[ids, :, 4] = yaw
        v0 = self._u(n, C) * (self._u(n, C) < 0.6) * torch.minimum(0.6 * row[..., 2] * torch.sqrt(limit.view(n, 1) / 3), self.v_cap[ids].view(n, 1))
        self.x[ids, :, 3] = self._fixed('v0', torch.where(seat == PARKED, 0.0, v0))
        self.alive[ids] = self.active[ids]
        for name in ('t',):
            getattr(self, name)[ids] = 0
        for a in (self.cmd, self.steer_old, self.imu, self.yaw_rate_old, self.hist):
            a[ids] = 0.0
        self.land.reset(mask, self.pool.ramps[self.slot], *self.rear_axle(), self.p.wheelbase.view(-1, 1), True)
        self.tilt[ids] = self.land.tilt_line[-1, ids]
        self.yaw_bias[ids] = 0.005 * (2 * self._u(n, C) - 1)
        self.ahead[ids] = self.total[ids] > self.total[ids][:, :1]
        self._mark_ahead(ids, s, L)
        for line, name in ((self.steer_line, 'steer_delay_ticks'), (self.speed_line, 'speed_delay_ticks'),
                           (self.imu_line, 'imu_delay_ticks')):
            line.delay[ids] = getattr(self.p, name)[ids].long().clamp(0, MAX_DELAY).view(n, 1).expand(n, C)
            line.reset(ids)
        self.cmd[ids, :, 1] = self.x[ids, :, 3]
        self.speed_line.buf[:, ids] = self.x[ids, :, 3]
        self._sense(ids)
        self.scans[1, ids] = self.scans[2, ids] = self.scans[0, ids]
        self._look(ids)
        self.pictures[:, ids] = self.pictures[0, ids]
        self.picture[ids], self.picture_age[ids] = self.pictures[0, ids], EYE_LATE * CONTROL_DT

    def _mark_ahead(self, ids, s, L):
        d = torch.remainder(s - s[:, :1] + L / 2, L) - L / 2
        self.ahead[ids] = d > 0

    # --- the line -------------------------------------------------------------------------------------------------

    def _line_at(self, s, slot):
        """(n, C, K, columns) of the race line at distances s (n, C, K)."""
        n, N = s.shape[0], courses.LINE_POINTS
        u = torch.remainder(s / self.length[slot].view(n, 1, 1), 1.0) * N
        i = u.floor().long() % N
        f = (u - u.floor()).unsqueeze(-1)
        tab = self.lines[slot]
        at = lambda k: torch.gather(tab, 1, k.reshape(n, -1, 1).expand(-1, -1, tab.shape[-1])).view(*s.shape, tab.shape[-1])  # noqa: E731,E501
        return at(i) * (1 - f) + at((i + 1) % N) * f

    def _heading_at(self, s, slot):
        i = (torch.remainder(s / self.length[slot].view(-1, 1), 1.0) * courses.LINE_POINTS).long() % courses.LINE_POINTS
        return torch.gather(self.heading[slot], 1, i)

    def _project(self, s, x, y, window: int = 12):
        """Distance along the lap of the closest line point, looking near the last one."""
        N, E = courses.LINE_POINTS, self.E
        ds = (self.length[self.slot] / N).view(E, 1)
        i0 = (s / ds).round().long()
        k = torch.remainder(i0.unsqueeze(-1) + torch.arange(-window, window + 1, device=self.device), N)
        tab = self.lines[self.slot][..., :2]
        pts = torch.gather(tab, 1, k.view(E, -1, 1).expand(-1, -1, 2)).view(*k.shape, 2)
        d = (pts[..., 0] - x.unsqueeze(-1)) ** 2 + (pts[..., 1] - y.unsqueeze(-1)) ** 2
        j = d.argmin(-1, keepdim=True)
        i = torch.gather(k, 2, j).squeeze(-1)
        p, h = torch.gather(pts, 2, j.unsqueeze(-1).expand(-1, -1, -1, 2)).squeeze(2), torch.gather(self.heading[self.slot], 1, i)
        along = (x - p[..., 0]) * torch.cos(h) + (y - p[..., 1]) * torch.sin(h)
        return torch.remainder(i * ds + along.clamp(-ds, ds), self.length[self.slot].view(E, 1))

    def rear_axle(self):
        lr, yaw = self.p.lr.view(-1, 1), self.x[..., 4]
        return self.x[..., 0] - lr * torch.cos(yaw), self.x[..., 1] - lr * torch.sin(yaw), yaw

    def _line_ahead(self, s, x, y, yaw):
        """((E, C, COURSE_ROWS, K) in SI units, the crest speeds): the line ahead of poses the car believes, at the stored speeds."""
        k = torch.as_tensor(inputs.LINE_AT, dtype=torch.float32, device=self.device)
        row = self._line_at(s.unsqueeze(-1) + k, self.slot)
        dx, dy = row[..., 0] - x.unsqueeze(-1), row[..., 1] - y.unsqueeze(-1)
        c, sn = torch.cos(yaw).unsqueeze(-1), torch.sin(yaw).unsqueeze(-1)
        return torch.stack([c * dx + sn * dy, -sn * dx + c * dy, row[..., 2], row[..., 3], row[..., 4], row[..., 5],
                            row[..., 6], row[..., 7]], dim=2), row[..., 9]

    HOP = math.sqrt(slopes.JUMP_PLANNED / slopes.JUMP_MOST)                                 # crests are planned slower than `most`

    def _planned(self, speed, most):
        """A stored line speed, planned instead for the floor the venue tuner reported and for the cap."""
        grip = torch.minimum(self.told[:, 0], self.told[:, 1]) * 0.85
        shape = (self.E,) + (1,) * (speed.dim() - 1)
        return torch.minimum(torch.minimum(speed * torch.sqrt(grip / courses.REFERENCE_GRIP).view(shape), self.v_cap.view(shape)),
                             most * self.HOP)

    def practised(self, s):
        """(E, C, 3, K): what practice laps would have left in the table for the line ahead of `s`."""
        at = s.unsqueeze(-1) + torch.as_tensor(inputs.LINE_AT, dtype=torch.float32, device=self.device)
        one = lambda v: v.view(self.E, 1, 1)                                                # noqa: E731
        side = 1.0 - self.grip['left'].abs()
        ripple = 1.0 + 0.03 * torch.sin(at * 1.7 + one(self.table_error[:, 3]))
        grip = self._floor(at) * one(side) * 0.92
        speed = self._line_at(at, self.slot)[..., 2] * torch.sqrt(grip / courses.REFERENCE_GRIP) * one(self.table_error[:, 0]) * ripple
        speed = torch.minimum(torch.minimum(speed, one(self.v_cap)), self._line_at(at, self.slot)[..., 9] * 1.2 * self.HOP)
        brake_late = one((self.p.speed_delay_ticks + 1) * CONTROL_DT)
        steer_late = one((self.p.steer_delay_ticks + 1) * CONTROL_DT)
        go = self._line_at(at + speed * brake_late + one(self.table_error[:, 1]), self.slot)[..., 8]
        go = torch.where((speed >= one(self.v_cap)) & (go > 0), torch.zeros_like(go), go)
        turn = self._line_at(at + speed * steer_late + one(self.table_error[:, 2]), self.slot)[..., 3]
        return torch.stack([speed, go, turn], dim=2)

    # --- sensing ---------------------------------------------------------------------------------------------------

    def _bodies(self):
        yaw = self.x[..., 4]
        fwd = (self.p.wheelbase / 2 - self.p.lr).view(-1, 1)
        half = lambda v: (v / 2).view(-1, 1).expand_as(yaw)                                # noqa: E731
        return (self.x[..., 0] + fwd * torch.cos(yaw), self.x[..., 1] + fwd * torch.sin(yaw), yaw,
                half(self.p.body_length), half(self.p.body_width))

    def _sense(self, ids=None):
        """Read every sensor. With `ids`, only those runs' readings are replaced."""
        K, B = self.K, self.cfg.beams
        x, y, yaw = (v[:, :K] for v in self.rear_axle())
        ox, oy = x + self.p.lidar_offset_x.view(-1, 1) * torch.cos(yaw), y + self.p.lidar_offset_x.view(-1, 1) * torch.sin(yaw)
        some = slice(None) if ids is None else ids
        bodies = tuple(b[some] for b in self._bodies()) + (self.active[some],)
        where = ox[some], oy[some], yaw[some], self.angles
        walls = cast(self.pool, self.slot[some], *where, steps=self.cfg.cast_steps)
        attitude, z0 = self._attitude(K)
        r, ground, others = self._meets(self.pool.ramps[self.slot[some]], x[some], y[some], yaw[some], z0[some], attitude[some][..., 0],
                                        attitude[some][..., 1], self.p.lidar_offset_x[some].view(-1, 1), self.lidar_z[some].view(-1, 1),
                                        self.angles, walls, self.wall_h[some], self.beyond[some], cars=cars_in(*where, bodies))
        r = torch.minimum(torch.minimum(r, ground), others)
        r = torch.where(r >= inputs.R_MAX, math.inf, r)                                     # no return
        noise = torch.randn(r.shape, generator=self.gen, device=self.device) * self.p.lidar_noise_std[some].view(-1, 1, 1)
        lost = torch.rand(r.shape, generator=self.gen, device=self.device) < self.p.lidar_dropout_rate[some].view(-1, 1, 1)
        r = torch.where(lost, math.inf, (r + noise).clamp(min=0.0)).view(-1, K, inputs.N_BINS, B // inputs.N_BINS).amin(-1)
        ok = torch.isfinite(r)
        if ids is None:
            self.scans = torch.roll(self.scans, 1, 0)
        self.scans[0, some] = torch.where(ok, r.clamp(max=inputs.R_MAX), inputs.R_MAX)
        self.valid[some] = ok.float()

    def _attitude(self, K):
        """((E, K, 2) nose up and left up of the first K cars, the height of their rear axles)."""
        nose = self.land.nose_up(self.p.wheelbase.view(-1, 1))
        return torch.stack([nose, self.land.left_up + self.land.lean], -1)[:, :K], self.land.axles[:, :K, 1]

    def _look(self, ids=None):
        """Take a depth picture: the nearest thing in each of 12 x 8 cells, along the camera's axis."""
        K = self.K
        some = slice(None) if ids is None else ids
        x, y, yaw = (v[some, :K] for v in self.rear_axle())
        n = len(x)
        ox, oy = x + EYE_X * torch.cos(yaw), y + EYE_X * torch.sin(yaw)
        bodies = tuple(b[some] for b in self._bodies()) + (self.active[some],)
        where = ox, oy, yaw, self.eye_angles
        R, wide = inputs.DEPTH_ROWS, len(self.eye_angles)
        rows = lambda v: v.unsqueeze(2).expand(n, K, R, wide).flatten(2)                    # noqa: E731
        walls = rows(cast(self.pool, self.slot[some], *where, limit=EYE_REACH, steps=self.cfg.cast_steps))
        attitude, z0 = self._attitude(K)
        far, ground, others = self._meets(
            self.pool.ramps[self.slot[some]], x, y, yaw, z0[some], attitude[some][..., 0], attitude[some][..., 1],
            torch.full((n, 1), EYE_X, device=self.device), torch.full((n, 1), EYE_Z, device=self.device), self.eye_angles.repeat(R), walls,
            self.wall_h[some], inputs.R_MAX, own_rise=self.eye_up.flatten(), cars=[rows(h) for h in cars_in(*where, bodies)])
        d = torch.minimum(torch.minimum(far, ground), others) * torch.cos(self.eye_angles).repeat(R)
        noise = torch.randn(d.shape, generator=self.gen, device=self.device)
        d = d + 0.007 * d.clamp(max=EYE_REACH) ** 2 * noise                                 # stereo: worse with the square of the distance
        d = d.view(n, K, R, inputs.DEPTH_COLS, 2).amin(-1).flatten(2)
        lost = torch.rand(d.shape, generator=self.gen, device=self.device) < 0.02
        self.pictures[0, some] = torch.where(lost | (d > EYE_REACH) | (d < 0.2), inputs.R_MAX, d)

    def _flag(self, group):
        return self.have[group] & (self.t.float() * CONTROL_DT < self.fails_at[group])

    def signals(self):
        """Every scalar the car could read, (E, C) in SI units, and which groups are there (E,)."""
        E, C = self.E, self.C
        n = torch.randn(E, C, 6, generator=self.gen, device=self.device)
        every = lambda v: v.view(E, 1).expand(E, C)                                         # noqa: E731
        v = self.x[..., 3]
        wheel = v * every(self.p.odom_speed_scale) * (1 + n[..., 0] * every(self.p.odom_speed_noise))
        measured = torch.atan(every(self.p.command_wheelbase) * self.imu[..., 0] / v.clamp(min=0.3)) * (v > 0.3)
        L = every(self.length[self.slot])
        zero = torch.zeros(E, C, device=self.device)
        out = {'prev_steer': self.cmd[..., 0], 'prev_speed': self.cmd[..., 1], 'v_cap': every(self.v_cap),
               'steer_limit': every(self.steer_limit), 'cars_possible': every((~self.alone).float()),
               'speed': wheel, 'fused_speed': 0.5 * (wheel + v), 'steer_measured': measured.clamp(-0.6, 0.6),
               'servo_angle': self.cmd[..., 0],
               'vesc_gyro_z': self.imu[..., 0] + 0.02 * n[..., 1], 'vesc_acc_x': self.imu[..., 1] + 0.3 * n[..., 2],
               'vesc_acc_y': self.imu[..., 2] + 0.3 * n[..., 3],
               'bno_gyro_z': self.imu[..., 0], 'bno_acc_x': self.imu[..., 1], 'bno_acc_y': self.imu[..., 2], 'bno_acc_z': zero + G,
               'pitch': self.tilt[..., 0], 'roll': self.tilt[..., 1], 'pitch_rate': self.land.rates[..., 0].clamp(-9, 9) + 0.03 * n[..., 4],
               'roll_rate': self.land.rates[..., 1].clamp(-9, 9) + 0.03 * n[..., 5], 'depth_age': every(self.picture_age),
               **{k: every(self.told[:, i]) for i, k in enumerate(('grip_left', 'grip_right', 'grip_brake', 'brake_delay',
                                                                  'steer_delay'))},
               'pose_age': zero + 0.03, 'pose_sigma': zero + 0.05,
               'lap_sin': torch.sin(2 * math.pi * self.s / L), 'lap_cos': torch.cos(2 * math.pi * self.s / L)}
        flags = {g: self._flag(g) for g in MISSING}
        flags['pose'] = flags['line'] | flags['map_scan']
        flags['cars'] = flags['cars'] & ~self.alone
        flags['practice'] = flags['practice'] & flags['line']
        flags['corner_points'] = flags['corner_points'] & flags['practice']
        flags['scan_previous'] = self.t >= inputs.SCAN_PREV_TICKS
        return out, flags

    def believed(self):
        """Where localization says each car is: the truth, plus an offset and a wander."""
        x, y, yaw = self.rear_axle()
        e = self.map_error.unsqueeze(1) + self.map_walk
        return x + e[..., 0], y + e[..., 1], yaw + e[..., 2]

    def map_scan(self, pose, leaning):
        """(what the LiDAR should read from a pose, distance to the ground or inf): the car's own MapView.expected."""
        x, y, yaw = pose
        off = self.p.lidar_offset_x.view(-1, 1)
        walls = cast(self.pool, self.slot, x + off * torch.cos(yaw), y + off * torch.sin(yaw), yaw, self.map_angles,
                     steps=self.cfg.cast_steps)
        walls = (walls - self.map_shift.view(-1, 1, 1)).clamp(0.0, inputs.R_MAX)
        ramps, wheelbase = self.pool.ramps[self.slot], self.p.wheelbase.view(-1, 1)
        nose = torch.zeros_like(x)
        for _ in range(3):
            under, roll = self.land.under(ramps, x, y, yaw, wheelbase, nose)
            nose = self.land._nose(under, wheelbase)
        left = roll + leaning.clamp(-slopes.LEAN_MOST, slopes.LEAN_MOST)
        # The car knows its own LiDAR's height to a centimetre or two, and takes the walls to be 30 cm.
        walls, ground = self._meets(ramps, x, y, yaw, under[..., 1], nose, left, off, self.heights_told.view(-1, 1), self.map_angles, walls,
                                    slopes.WALL_HEIGHT, inputs.R_MAX)
        floor = torch.where(ground < walls - slopes.BEFORE_WALL, ground, math.inf)
        return torch.minimum(walls, ground).clamp(max=inputs.R_MAX), floor

    @staticmethod
    def _meets(ramps, x, y, yaw, z0, nose, left, forward, up, angles, walls, wall_height, reach, own_rise=0.0, cars=None):
        """Beams from a sensor `forward` of the rear axle and `up` on a tilted car: (distance to the wall, or `reach` when the
        beam passes over it, distance to the ground or inf). With `cars`, their distances where the beam does not pass over."""
        ahead = forward * torch.cos(nose) - up * torch.sin(nose)
        ox, oy = (x + ahead * torch.cos(yaw)).unsqueeze(-1), (y + ahead * torch.sin(yaw)).unsqueeze(-1)
        oz = (z0 + forward * torch.sin(nose) + up * torch.cos(nose)).unsqueeze(-1)
        rise = beam_rise(nose, left, angles, own_rise)
        a = yaw.unsqueeze(-1) + angles
        c, s = torch.cos(a).expand_as(rise), torch.sin(a).expand_as(rise)
        E = len(x)
        ground = terrain.ground_distance(ramps, *(q.expand_as(rise) for q in (ox, oy, oz)), c, s, rise)
        high = wall_height.view(E, 1, 1) if isinstance(wall_height, torch.Tensor) else wall_height
        over = oz + rise * walls > terrain.ramp_heights(ramps, ox + walls * c, oy + walls * s) + high
        out = torch.where(over, reach.view(E, 1, 1) if isinstance(reach, torch.Tensor) else reach, walls)
        if cars is None:
            return out, ground
        seen = torch.full_like(rise, math.inf)
        for hit in cars:
            t = torch.where(torch.isfinite(hit), hit, 0.0)
            clear = oz + rise * t > terrain.ramp_heights(ramps, ox + t * c, oy + t * s) + 0.18
            seen = torch.minimum(seen, torch.where(clear, math.inf, hit))
        return out, ground, seen

    def other_cars(self):
        """What a tracker would report: up to three others in each car's frame, late, noisy and sometimes missed."""
        E, C, S = self.E, self.C, inputs.CAR_SLOTS
        out = torch.zeros(E, C, S, len(inputs.CARS), device=self.device)
        x, y, yaw = self.rear_axle()
        far = torch.full((E, C, C), math.inf, device=self.device)
        d = torch.hypot(x.unsqueeze(1) - x.unsqueeze(2), y.unsqueeze(1) - y.unsqueeze(2))
        eye = torch.eye(C, dtype=torch.bool, device=self.device)
        d = torch.where(self.active.unsqueeze(1) & ~eye, d, far)
        order = d.argsort(-1)
        for k in range(min(S, C - 1)):
            j = order[..., k]
            seen = torch.gather(d, 2, j.unsqueeze(-1)).squeeze(-1) < 8.0
            seen &= self._u(E, C) > 0.08
            g = lambda v: torch.gather(v, 1, j)                                             # noqa: E731
            n = torch.randn(E, C, 5, generator=self.gen, device=self.device)
            dx, dy = g(x) - x + 0.06 * n[..., 0], g(y) - y + 0.06 * n[..., 1]
            vx, vy = g(self.x[..., 3]) * torch.cos(g(yaw)) + 0.3 * n[..., 2], g(self.x[..., 3]) * torch.sin(g(yaw)) + 0.3 * n[..., 3]
            c, sn, rel = torch.cos(yaw), torch.sin(yaw), g(yaw) - yaw + 0.1 * n[..., 4]
            row = torch.stack([torch.ones_like(dx), c * dx + sn * dy, -sn * dx + c * dy, c * vx + sn * vy, -sn * vx + c * vy,
                               torch.sin(rel), torch.cos(rel), self._u(E, C, lo=0.5), self._u(E, C, hi=0.1)], -1)
            out[..., k, :] = row * seen.unsqueeze(-1)
        return out

    def observe(self):
        """The network's inputs for the cars that sense, (E, K, ...), after adding this tick to the history. Once a tick."""
        E, C, clip = self.E, self.K, inputs.NOW_CLIP
        value, flags = self.signals()
        value = {k: v[:, :C] for k, v in value.items()}
        every = lambda f: f.view(E, 1).expand(E, C).float()                                 # noqa: E731
        gated = lambda name: value[name] * every(flags[inputs.NOW[name][0]]) if inputs.NOW[name][0] else value[name]  # noqa: E731
        def either(name):  # noqa: E306
            return torch.where(every(flags['bno_imu']) > 0, value[f'bno_{name}'], value[f'vesc_{name}'] * every(flags['vesc_imu']))
        rows = {'speed': gated('speed'), 'speed_cmd': value['prev_speed'], 'steer_cmd': value['prev_steer'],
                'gyro_z': either('gyro_z'), 'acc_x': either('acc_x'), 'acc_y': either('acc_y'),
                'motor_current': torch.zeros(E, C, device=self.device), 'steer_measured': gated('steer_measured'),
                'pitch': gated('pitch'), 'pitch_rate': gated('pitch_rate'), 'recorded': torch.ones(E, C, device=self.device)}
        row = torch.stack([rows[k] / scale for k, scale in inputs.HISTORY.items()], -1).clamp(-clip, clip)
        self.hist = torch.cat([self.hist[..., 1:], row.unsqueeze(-1)], -1)

        now = torch.zeros(E, C, inputs.N_NOW, device=self.device)
        for name, (group, scale, offset) in inputs.NOW.items():
            if name in value:
                f = 1.0 if group is None else every(flags[group])
                now[..., inputs.NOW_INDEX[name]] = ((value[name] - offset) / scale).clamp(-clip, clip) * f
        for g, f in flags.items():
            now[..., inputs.FLAG_INDEX[g]] = every(f)

        enc = lambda r: torch.log(r.clamp(inputs.R_MIN, inputs.R_MAX) / inputs.R_MIN) / inputs.LOG_SPAN                # noqa: E731
        pose = tuple(v[:, :C] for v in self.believed())
        scan = torch.zeros(E, C, len(inputs.SCAN), inputs.N_BINS, device=self.device)
        scan[:, :, 0], scan[:, :, 1] = enc(self.scans[0]), self.valid
        scan[:, :, 2] = enc(self.scans[inputs.SCAN_PREV_TICKS]) * every(flags['scan_previous']).unsqueeze(-1)
        expected, floor = self.map_scan(pose, slopes.LEAN * (value['speed'] * every(flags['wheel']) + value['fused_speed'] * every(
            ~flags['wheel'] & flags['fused'])) * either('gyro_z'))
        on = every(flags['map_scan']).unsqueeze(-1)
        scan[:, :, 3] = enc(expected) * on
        scan[:, :, 4] = ((expected - self.scans[0]) / inputs.NEARER_SCALE).clamp(-1, 1) * self.valid * on
        scan[:, :, 5] = on
        near = (self.scans[0] - floor).abs() < (slopes.FLOOR_SHARE * floor).clamp(min=slopes.FLOOR_SLACK)
        scan[:, :, 6] = (near & torch.isfinite(floor)) * self.valid * on

        line, most = self._line_ahead(self.s[:, :C], *pose)
        line[:, :, 2] = self._planned(line[:, :, 2], most) * self.line_error[:, 0].view(E, 1, 1)
        line[:, :, 4:6] = (line[:, :, 4:6] + self.line_error[:, 1].view(E, 1, 1, 1)).clamp(min=0.0)
        table = self.practised(self.s[:, :C]) * torch.stack([every(flags[g]) for g in ('practice', 'corner_points', 'corner_points')],
                                                     -1).unsqueeze(-1)
        line = torch.cat([line * every(flags['line']).view(E, C, 1, 1), table], dim=2)
        scales = torch.tensor(list(inputs.LINE.values()), device=self.device).view(1, 1, -1, 1)
        line = (line / scales).clamp(-clip, clip)
        cars = self.other_cars()[:, :C] / torch.tensor(list(inputs.CARS.values()), device=self.device)
        cars = cars.clamp(-clip, clip) * every(flags['cars']).view(E, C, 1, 1)
        return {'scan': scan, 'history': self.hist[..., ::inputs.HIST_STRIDE], 'now': now, 'line': line, 'cars': cars,
                'depth': enc(self.picture) * every(flags['depth']).unsqueeze(-1),
                'colour': torch.zeros(E, C, inputs.COLOUR_DIM, device=self.device)}

    PRIVILEGED = 24 * 7 + 19 + 3 * 7

    def privileged(self, share: float = 0.0):
        """The truth, for the critic: car 0 only, (E, PRIVILEGED)."""
        E = self.E
        x, y, yaw = self.rear_axle()
        line = self._line_ahead(self.s, x, y, yaw)[0][:, 0, :7]
        line = line / torch.tensor([10.0, 10.0, 5.0, 1.0, 2.0, 2.0, 0.3], device=self.device).view(1, 7, 1)
        me = torch.stack([self.x[:, 0, 3] / 5, self.x[:, 0, 5] / 3, self.x[:, 0, 6], self.x[:, 0, 2] / 0.42, self.cmd[:, 0, 0] / 0.42,
                          self.cmd[:, 0, 1] / 5, self.v_cap / 5, self.p.mu, self.p.speed_loop_brake_max / 5,
                          self.p.steer_delay_ticks / 5, self.p.speed_delay_ticks / 5, self.steer_limit / 0.42,
                          self.alone.float(), self._flag('line').float(), self._flag('map_scan').float(), torch.full((E,), share, device=self.device), *self._attitude(1)[0][:, 0].unbind(-1),
                          self.land.load[:, 0].mean(-1)], -1)
        others = torch.zeros(E, 3, 7, device=self.device)
        for k in range(1, min(self.C, 4)):
            dx, dy = x[:, k] - x[:, 0], y[:, k] - y[:, 0]
            c, sn, rel = torch.cos(yaw[:, 0]), torch.sin(yaw[:, 0]), yaw[:, k] - yaw[:, 0]
            others[:, k - 1] = torch.stack([(c * dx + sn * dy) / 5, (-sn * dx + c * dy) / 5, self.x[:, k, 3] / 5, torch.sin(rel),
                                            torch.cos(rel), torch.ones(E, device=self.device), self.driver[:, k] / 5.0],
                                           -1).clamp(-3, 3) * self.active[:, k:k + 1]
        return torch.cat([line.flatten(1), me, others.flatten(1)], -1)

    PULL = 0.8                                  # rad per m off the line
    LOOK = (0.35, 0.15)                         # m, and m per m/s, the line follower aims ahead

    # --- drivers that are not the network ------------------------------------------------------------------------------

    def follow_line(self, pace, offset):
        """Pure pursuit on the race line at `pace` times the planned speed, `offset` (-1..1) of the way to a wall."""
        x, y, yaw = self.rear_axle()
        v, w = self.x[..., 3], self.x[..., 5]
        late = (self.p.steer_delay_ticks.view(-1, 1) + 2) * CONTROL_DT                      # where it will be when this acts
        yaw = yaw + w * late
        x, y = x + v * late * torch.cos(yaw - w * late / 2), y + v * late * torch.sin(yaw - w * late / 2)
        here = self.s + v * late
        reach = (self.LOOK[0] + self.LOOK[1] * v).unsqueeze(-1)
        near = self._line_at(here.unsqueeze(-1) + reach, self.slot).squeeze(2)
        h = self._heading_at(torch.remainder(here + reach.squeeze(-1), self.length[self.slot].view(-1, 1)), self.slot)
        room = torch.where(offset >= 0, near[..., 4], near[..., 5]) - 0.22
        off = offset * room.clamp(min=0.0)
        tx, ty = near[..., 0] - off * torch.sin(h) - x, near[..., 1] + off * torch.cos(h) - y
        lx, ly = torch.cos(yaw) * tx + torch.sin(yaw) * ty, -torch.sin(yaw) * tx + torch.cos(yaw) * ty
        steer = torch.atan(self.p.command_wheelbase.view(-1, 1) * 2 * ly / (lx * lx + ly * ly).clamp(min=0.04))
        # Pure pursuit alone runs a hand's width wide in a long bend: pull back towards the line as well.
        now, along = self._line_at(here.unsqueeze(-1), self.slot).squeeze(2), self._heading_at(here, self.slot)
        wide = -(x - now[..., 0]) * torch.sin(along) + (y - now[..., 1]) * torch.cos(along) - off
        steer = steer - (self.PULL * wide).clamp(-0.15, 0.15)
        when = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5], device=self.device) + self.p.speed_delay_ticks.view(-1, 1, 1) * CONTROL_DT
        soon = self._line_at(self.s.unsqueeze(-1) + v.unsqueeze(-1) * when, self.slot)
        soon, crest = soon[..., 2].amin(-1), soon[..., 9].amin(-1) * self.HOP
        grip = torch.minimum(self._floor(self.s + v * 0.4), self._floor()) * 0.8
        lim = self.steer_limit.view(-1, 1)
        speed = torch.minimum(torch.minimum(soon * torch.sqrt(grip / courses.REFERENCE_GRIP), self.v_cap.view(-1, 1)), crest) * pace
        speed = speed * (0.95 * lim / steer.abs().clamp(min=1e-3)).clamp(0.4, 1.0) ** 2             # out of steering: slow down
        # Tyres that are cornering have that much less left for speeding up and braking.
        one = lambda v: v.view(-1, 1)                                                       # noqa: E731
        cornering = v * v * torch.tan(steer.clamp(-lim, lim)).abs() / one(self.p.wheelbase)
        left = torch.sqrt((self._floor() ** 2 * 0.8 - cornering ** 2).clamp(min=0.25)) / one(self.p.longitudinal_grip_coupling).clamp(min=0.2)
        speed = torch.minimum(speed, v + left / one(self.p.speed_loop_accel_gain) + 0.05)
        speed = torch.maximum(speed, v - left / one(self.p.speed_loop_brake_gain) - 0.05) * (speed > 0.05)
        return torch.stack([steer.clamp(-lim, lim), speed], -1)

    def others_drive(self):
        """(E, C, 2) for every seat the network does not drive."""
        a, b, c = self.trait.unbind(-1)
        clock = self.t.view(-1, 1) * CONTROL_DT
        pace, off = 0.35 + 0.75 * a, 0.7 * (2 * b - 1)
        weave = self.driver == WEAVE
        off = torch.where(weave, 0.7 * torch.sin(6.28 * c + 0.9 * clock), off)
        stops = (self.driver == STOPPER) & (torch.remainder(clock + 8 * c, 8.0) > 5.5)
        pace = torch.where(stops, 0.0, pace)
        out = self.follow_line(pace, off)
        return torch.where((self.driver == PARKED).unsqueeze(-1), torch.zeros_like(out), out)

    # --- one tick ----------------------------------------------------------------------------------------------------------

    def _floor(self, s=None):
        """Grip limit in m/s^2 at distances `s` round the lap (E, C, ...), or where each car is."""
        s = self.s if s is None else s
        one = lambda v: v.view(-1, *([1] * (s.dim() - 1)))                                  # noqa: E731
        there = torch.remainder(s / one(self.length[self.slot]) - one(self.grip['patch_at']), 1.0) < one(self.grip['patch_len'])
        return one(self.p.mu) * (1 + one(self.grip['patch']) * there) * G

    def step(self, commands):
        """commands (E, C, 2): steering rad and speed m/s to send. Returns the tick's results for car 0."""
        E, C, cfg = self.E, self.C, self.reward_cfg
        moving = self.alive.unsqueeze(-1)
        limit = self.steer_limit.view(-1, 1)
        steer = torch.clamp(commands[..., 0], self.cmd[..., 0] - 3.0 * CONTROL_DT, self.cmd[..., 0] + 3.0 * CONTROL_DT)
        sent = torch.stack([steer.clamp(-limit, limit), commands[..., 1].clamp(min=0.0)], -1)
        sent = torch.minimum(sent, torch.stack([limit.expand(E, C), self.v_cap.view(-1, 1).expand(E, C)], -1)) * moving
        turned = sent[..., 0] - self.cmd[..., 0]
        self.cmd = sent
        floor = self._floor()
        pc = BatchParams({k: v.unsqueeze(1) for k, v in vars(self.p).items() if isinstance(v, torch.Tensor)}, self.device)
        pc.a_max, pc.mu = floor, floor / G
        u, held = self._actuate(self.steer_line.push(sent[..., 0]), self.speed_line.push(sent[..., 1]), pc)
        ramps = self.pool.ramps[self.slot]
        for _ in range(SUBSTEPS):
            before = self.x
            u_now, loaded = self._ride(u, pc, held, ramps)
        self.x[..., 4] = actuation.wrap_angle(self.x[..., 4])
        broken = ~(torch.isfinite(self.x).all(-1) & torch.isfinite(self.land.axles).all(-1))
        self.x = torch.where(broken.unsqueeze(-1), torch.zeros_like(self.x), self.x)
        for name in ('axles', 'axle_speed', 'ground', 'load', 'rates', 'left_up', 'lean', 'grade_effort'):
            v = getattr(self.land, name)
            setattr(self.land, name, torch.where(broken if v.dim() == 2 else broken.unsqueeze(-1), torch.zeros_like(v), v))
        self._read_imu(u_now, loaded, before)
        self.tilt = self.land.read_tilt(self.land.nose_up(self.p.wheelbase.view(-1, 1)), CONTROL_DT)

        cx, cy, yaw, hx, hy = self._bodies()
        corners = contact.outline_points(cx, cy, yaw, hx, hy)
        room = self.pool.sample(self.slot.view(E, 1, 1), corners[..., 0], corners[..., 1]).amin(-1)
        wall = (room < 0.0) & self.active
        if C > 1:
            speed = self.x[..., 3]
            touch, _ = contact.car_contacts(cx, cy, yaw, speed * torch.cos(yaw), speed * torch.sin(yaw), hx, hy, self.active)
        else:
            touch = torch.zeros_like(wall)
        x, y, _ = self.rear_axle()
        s = self._project(self.s, x, y)
        L = self.length[self.slot].view(-1, 1)
        ds = (torch.remainder(s - self.s + L / 2, L) - L / 2) * self.alive
        self.s, self.total = s, self.total + ds
        gap = torch.remainder(s - s[:, :1] + L / 2, L) - L / 2
        was, self.ahead = self.ahead, torch.where(gap.abs() < 0.3, self.ahead, gap > 0)
        near = gap.abs() < 3.0
        passed = ((was & ~self.ahead & near).float() - (~was & self.ahead & near).float())[:, 1:].mul(self.active[:, 1:]).sum(-1)

        crashed = (wall | touch | broken) & self.alive
        self.t += 1
        done = self.total[:, 0] >= self.cfg.laps * L[:, 0]
        late = self.t >= int(self.cfg.seconds / CONTROL_DT)
        r = (cfg.progress * ds[:, 0] - cfg.near * (1 - room[:, 0] / cfg.near_m).clamp(0, 1)
             - cfg.flying * (self.land.load[:, 0].sum(-1) <= 0.0) - cfg.jerk * (turned[:, 0] / 0.1) ** 2 - cfg.idle * (self.x[:, 0, 3] < 0.15) + cfg.passed * passed
             - crashed[:, 0] * (cfg.crash + cfg.crash_speed * self.x[:, 0, 3]))
        end = crashed[:, 0] | done | late
        # Another car that crashes stops where it is and stays in the way, as a real one does.
        self.alive = self.alive & ~crashed
        self.x[..., 3] = torch.where(crashed, 0.0, self.x[..., 3])
        self._wander()
        self._sense()
        self.ticks += 1
        self.pictures = torch.roll(self.pictures, 1, 0)
        self.pictures[0] = self.pictures[1]
        self.picture_age = self.picture_age + CONTROL_DT
        if self.ticks % EYE_EVERY == 0:
            self._look()
        if self.ticks % EYE_EVERY == EYE_LATE % EYE_EVERY:                                  # one arrives, EYE_LATE ticks old
            self.picture, self.picture_age = self.pictures[EYE_LATE], torch.full_like(self.picture_age, EYE_LATE * CONTROL_DT)
        return {'reward': r, 'terminal': crashed[:, 0], 'cut': (done | late) & ~crashed[:, 0], 'end': end, 'progress': ds[:, 0],
                'wall': wall[:, 0] & crashed[:, 0], 'car': touch[:, 0] & crashed[:, 0], 'passed': passed, 'done': done,
                'room': room[:, 0], 'speed': self.x[:, 0, 3]}

    def _actuate(self, steer_cmd, speed_cmd, p):
        """The motor and the servo, with a grip that differs left and right and falls once the car slides, and gravity on a
        slope (gpu_sim.sim's _actuate_on_terrain). Returns the two controls and which cars are told to stand still."""
        v, steer_now, land = self.x[..., 3], self.x[..., 2], self.land
        command = torch.clamp(speed_cmd, p.speed_min, p.speed_max) * p.speed_command_scale
        diff = command - v
        up = torch.minimum(p.speed_loop_accel_gain * diff, p.speed_loop_accel_max)
        down = -torch.minimum(p.speed_loop_brake_gain * (-diff - p.speed_loop_brake_deadband).clamp_min(0), p.speed_loop_brake_max)
        pull = G * torch.sin(land.nose_up(p.wheelbase))
        land.grade_effort = land.grade_effort + (pull - land.grade_effort) * min(1.0, CONTROL_DT / land.p.grade_settle_s)
        accel = torch.where(diff >= 0, up, down) + land.grade_effort
        accel = torch.minimum(torch.maximum(accel, -p.speed_loop_brake_max), p.speed_loop_accel_max)
        most_grip = p.a_max * land.load.mean(-1).clamp(0.02, 1.5)                           # light over a crest
        accel = accl_constraints(v, accel, p.v_switch, most_grip, p.gym_v_min, p.gym_v_max)
        command_angle = actuation.linkage(steer_cmd * p.steer_gain + p.steer_trim_error, p)
        wheel = actuation.wheel_angle(command_angle, p)
        side = 1.0 + self.grip['left'].view(-1, 1) * torch.sign(wheel)
        budget = torch.sqrt(((most_grip * side) ** 2 - (accel * p.longitudinal_grip_coupling) ** 2).clamp(min=0.0))
        asked = v * v * torch.tan(wheel).abs() / p.wheelbase
        over = (asked / budget.clamp(min=1e-3) - 1.0).clamp(0.0, 0.5) / 0.5
        budget = budget * (1.0 - self.grip['fall'].view(-1, 1) * over)
        most = torch.atan(p.wheelbase * budget / (v * v).clamp(min=1e-6))
        wheel = torch.where((v < actuation.KINEMATIC_SPEED) | (wheel.abs() <= most), wheel, torch.copysign(most, wheel))
        return torch.stack([actuation.servo_velocity(wheel, steer_now, p), accel], -1), command <= 0.0

    def _ride(self, u, p, held, ramps):
        """One substep on the ground there is: gpu_sim.sim's _ride_terrain, for every car. Returns what the tyres were given."""
        land, before = self.land, self.x
        lf, lr = land.load[..., 0], land.load[..., 1]
        limit = torch.maximum(p.a_max, p.speed_loop_accel_max) * 0.5 * (lf + lr)
        u = torch.stack([u[..., 0], torch.minimum(torch.maximum(u[..., 1], -limit), limit)], -1)
        loaded = BatchParams({**{k: t for k, t in vars(p).items() if isinstance(t, torch.Tensor)}, 'C_Sf': p.C_Sf * lf, 'C_Sr': p.C_Sr * lr},
                             self.device)
        after = rk4(before, u, loaded, INTEGRATOR_DT)
        nose = land.nose_up(p.wheelbase)
        along, across = land.gravity(nose)
        beta, v = after[..., 6], after[..., 3]
        touching = (lf > 0) | (lr > 0)
        v2 = torch.where(touching, v + (along * torch.cos(beta) + across * torch.sin(beta)) * INTEGRATOR_DT, v)
        beta2 = torch.where(touching & (v > 0.5), beta + (across * torch.cos(beta) - along * torch.sin(beta)) / v.clamp(min=0.5) * INTEGRATOR_DT,
                            beta)
        stop = held & (before[..., 3] >= 0) & ((v2 < 0) | ((before[..., 3] <= HOLD) & (v2 <= HOLD)))
        v2 = torch.where(stop, torch.zeros_like(v2), v2)
        shrink = torch.cos(nose)
        xy = before[..., :2] + (after[..., :2] - before[..., :2]) * shrink.unsqueeze(-1)
        x = self.x = torch.stack([xy[..., 0], xy[..., 1], after[..., 2], v2, after[..., 4], after[..., 5], beta2], -1)
        back = p.lr * shrink
        (u0, w0), (u1, w1) = ((q[..., 3] * torch.cos(q[..., 6]), q[..., 3] * torch.sin(q[..., 6])) for q in (before, x))
        cornering = (w1 - w0) / INTEGRATOR_DT + x[..., 5] * (u0 + u1) / 2
        land.ride(ramps, x[..., 0] - back * torch.cos(x[..., 4]), x[..., 1] - back * torch.sin(x[..., 4]), x[..., 4], p.wheelbase, cornering,
                  INTEGRATOR_DT)
        return u, loaded

    def _read_imu(self, u, p, before):
        d = (self.p.imu_offset_x - self.p.lr).view(-1, 1)
        f = st_derivative(self.x, u, p)
        w, ax, ay = specific_force(self.x, f, d)
        (tilted, _), left = self._attitude(self.C), self.land.left_up + self.land.lean      # it feels the slope, and turns with the car
        nose = tilted[..., 0]
        ax = ax + (self.x[..., 3] - before[..., 3]) / INTEGRATOR_DT - f[..., 3] + G * torch.sin(nose)
        ay = ay + G * torch.cos(nose) * torch.sin(left)
        w = w * torch.cos(nose) * torch.cos(left)
        n = torch.randn(self.E, self.C, 3, generator=self.gen, device=self.device)
        reading = torch.stack([w + self.yaw_bias + n[..., 0] * self.p.imu_gyro_noise.view(-1, 1),
                               ax + n[..., 1] * self.p.imu_accel_noise.view(-1, 1),
                               ay + n[..., 2] * self.p.imu_accel_noise.view(-1, 1)], -1)
        self.imu = self.imu_line.push(reading)

    def _wander(self):
        if (self.cfg.fixed or {}).get('perfect_map'):
            return
        n = torch.randn(self.E, self.C, 3, generator=self.gen, device=self.device)
        size = torch.tensor([0.03, 0.03, math.radians(0.7)], device=self.device)            # settles at about this spread
        self.map_walk = 0.97 * self.map_walk + math.sqrt(1 - 0.97 ** 2) * size * n

    def with_config(self, **changes):
        self.cfg = replace(self.cfg, **changes)
