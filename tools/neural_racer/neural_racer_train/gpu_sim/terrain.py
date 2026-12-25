"""Ramps for the batched simulator: the same model as tools/f1tenth_sim/sim_fidelity/terrain.py, on every car at once.

A track slot holds up to ``pool.max_ramps`` ramps as rows of (x, y, cos, sin, up, top, down, height, half width), the CPU
simulator's own layout (ramp_support.geometry.as_array). With no terrain given to BatchedRaceSim none of this runs.

tests/test_terrain.py holds it to the CPU simulator: beams to 1 cm away from edges, a drive over a ramp to 3 cm and 0.5 deg.
"""
import math
from dataclasses import dataclass

import torch

G = 9.81
RAMP_FIELDS = 9
NONE, WALL, GROUND, CAR = 0, 1, 2, 3


@dataclass(frozen=True)
class TerrainParams:
    """The slope model's numbers (CPU: TerrainConfig, where each is explained) and what training may vary."""
    wall_height: float = 0.30
    lidar_height: float = 0.11
    lidar_height_spread: float = 0.03       # m, +/- per race: car 1 sits at 0.14, car 2 is documented at 0.11
    track_width: float = 0.23
    suspension_hz: float = 5.0
    suspension_damping: float = 0.5
    grade_settle_s: float = 0.2
    lean: float = math.radians(1.0)         # rad of outward body lean per m/s^2 of cornering
    lean_max: float = math.radians(5.5)
    lean_s: float = 0.05
    body_bottom: float = 0.03
    body_top: float = 0.18
    # the tilt the car reports (ramp_support.tilt on recorded runs, 2026-11-11; docs/ramps.md)
    tilt_noise: tuple = (math.radians(1.5), math.radians(1.7))   # nose up, left up: one standard deviation
    tilt_noise_s: float = 0.45              # how long an error lasts
    tilt_offset: float = math.radians(0.5)  # what is left of the steady offset once it has been learned
    tilt_delay_ticks: int = 1


def ramp_heights(ramps, x, y):
    """Ground height at points (E, ...) for ramps (E, K, 9)."""
    r = ramps.view(ramps.shape[0], *([1] * (x.dim() - 1)), ramps.shape[1], RAMP_FIELDS)
    dx, dy = x.unsqueeze(-1) - r[..., 0], y.unsqueeze(-1) - r[..., 1]
    u = r[..., 2] * dx + r[..., 3] * dy
    v = -r[..., 3] * dx + r[..., 2] * dy
    up, top, down, h, hw = (r[..., i] for i in range(4, 9))
    z = torch.minimum(torch.minimum(u * h / up, (up + top + down - u) * h / down), h.expand_as(u))
    z = torch.where((v.abs() <= hw) & (h > 0), z.clamp(min=0.0), torch.zeros_like(z))
    return z.amax(-1) if r.shape[-2] else torch.zeros_like(x)


def rotation(yaw, nose_up, left_up):
    """(..., 3, 3) body to map: Rz(yaw) Ry(-nose_up) Rx(left_up)."""
    cy, sy, cp, sp = torch.cos(yaw), torch.sin(yaw), torch.cos(nose_up), torch.sin(nose_up)
    cr, sr = torch.cos(left_up), torch.sin(left_up)
    rows = [cy * cp, -cy * sp * sr - sy * cr, -cy * sp * cr + sy * sr,
            sy * cp, -sy * sp * sr + cy * cr, -sy * sp * cr - cy * sr,
            sp, cp * sr, cp * cr]
    return torch.stack(rows, dim=-1).reshape(*yaw.shape, 3, 3)


def ground_distance(ramps, x0, y0, z0, c, s, m):
    """Map distance along each ray to the ground, inf if it never meets it. All (E, ...); ramps (E, K, 9)."""
    inf = torch.full_like(c, math.inf)
    t = torch.where(m < -1e-9, -z0 / m.clamp(max=-1e-9), inf)
    near = torch.where(torch.isfinite(t), t, torch.zeros_like(t))
    best = torch.where(torch.isfinite(t) & (ramp_heights(ramps, x0 + near * c, y0 + near * s) <= 1e-4), t, inf)
    for k in range(ramps.shape[1]):
        r = ramps[:, k].view(ramps.shape[0], *([1] * (c.dim() - 1)), RAMP_FIELDS)
        rx, ry, rc, rs, up, top, down, h, hw = r.unbind(-1)
        dx, dy = x0 - rx, y0 - ry
        u0, v0 = rc * dx + rs * dy, -rs * dx + rc * dy
        du, dv = rc * c + rs * s, -rs * c + rc * s
        length = up + top + down
        zero = torch.zeros_like(up)
        safe_up, safe_down = up.clamp(min=1e-3), down.clamp(min=1e-3)
        for a, b, lo, hi in ((zero, h / safe_up, zero, up), (h, zero, up, up + top),
                             (length * h / safe_down, -h / safe_down, up + top, length)):
            rate = m - b * du
            closing = (rate < -1e-9) & (hi > lo) & (h > 0)
            tk = (a + b * u0 - z0) / torch.where(closing, rate, torch.full_like(rate, -1.0))
            u, v = u0 + tk * du, v0 + tk * dv
            ok = closing & (tk >= 0) & (u >= lo - 1e-6) & (u <= hi + 1e-6) & (v.abs() <= hw)
            best = torch.where(ok & (tk < best), tk, best)
    return best


def box_distance(origin, direction, centre, axes, half):
    """Distance along unit rays (..., 3) to oriented 3D boxes; inf on a miss."""
    rel = origin - centre
    o = (axes * rel.unsqueeze(-1)).sum(-2)              # columns of axes are the box's own axes
    d = (axes * direction.unsqueeze(-1)).sum(-2)
    d = torch.where(d.abs() < 1e-9, torch.full_like(d, 1e-9), d)
    a, b = (-half - o) / d, (half - o) / d
    near, far = torch.minimum(a, b).amax(-1), torch.maximum(a, b).amin(-1)
    return torch.where((near <= far) & (far > 0), near.clamp(min=0.0), torch.full_like(near, math.inf))


def cast(pool, slot, ramps, origin, R, directions, wall_height, cars=None, cast_limit: float = 12.0, iters: int = 64,
         eps: float = 0.005, refine: int = 5):
    """(ranges, what was hit) for rays (B, 3) in each car's axes from ``origin`` (E, C, 3) with body-to-map ``R``.

    cars: optional (centre (E, C, 3), axes (E, C, 3, 3), half (3,), active (E, C)).
    """
    E, C = origin.shape[:2]
    d = torch.einsum('ecij,bj->ecbi', R, directions)
    flat = torch.hypot(d[..., 0], d[..., 1]).clamp(min=1e-6)
    c, s, m = d[..., 0] / flat, d[..., 1] / flat, d[..., 2] / flat
    x0, y0, z0 = (origin[..., i].unsqueeze(-1).expand_as(c) for i in range(3))
    limit = cast_limit * flat
    ground = ground_distance(ramps, x0, y0, z0, c, s, m)
    kind = torch.where(ground < limit, GROUND, NONE)
    limit = torch.minimum(limit, ground)
    if cars is not None:
        centre, axes, half, active = cars
        for j in range(C):
            tj = box_distance(origin.unsqueeze(2), d, centre[:, j].view(E, 1, 1, 3), axes[:, j].view(E, 1, 1, 3, 3), half) * flat
            own = torch.zeros(C, dtype=torch.bool, device=origin.device)
            own[j] = True
            ok = active[:, j].view(E, 1, 1) & ~own.view(1, C, 1) & (tj < limit)
            limit = torch.where(ok, tj, limit)
            kind = torch.where(ok, CAR, kind)
    # Walls: sphere tracing as lidar.cast, but a ray above the wall's top carries on. Solid ground beyond the walls (the
    # generated tracks fill everything outside) is then open: over a 30 cm wall the car sees the room, not the wall.
    sl = slot.view(E, 1, 1).expand_as(c)
    t, last = torch.zeros_like(c), torch.zeros_like(c)
    hit = torch.zeros_like(c, dtype=torch.bool)
    over = torch.zeros_like(hit)
    top = wall_height if isinstance(wall_height, torch.Tensor) else torch.full((E,), float(wall_height), device=origin.device)
    top = top.view(E, 1, 1)
    for _ in range(iters):
        px, py = x0 + t * c, y0 + t * s
        dist = pool.sample(sl, px, py)
        at_wall = (dist < eps) & ~hit & ~over
        above = at_wall & (z0 + m * t > ramp_heights(ramps, px, py) + top)
        over = over | above
        hit = hit | (at_wall & ~above)
        step = torch.maximum(dist, 0.005 + 0.002 * t)
        moving = ~(hit | over | (t >= limit))
        last = torch.where(moving, step, last)
        t = torch.where(moving, t + step, t)
    lo, hi = (t - last).clamp(min=0.0), t
    for _ in range(refine):
        mid = 0.5 * (lo + hi)
        inside = pool.sample(sl, x0 + mid * c, y0 + mid * s) < 0.0
        hi = torch.where(hit & inside, mid, hi)
        lo = torch.where(hit & ~inside, mid, lo)
    t = torch.where(hit, hi, t)
    wall = hit & (t < limit)
    kind = torch.where(wall, WALL, kind)
    return (torch.where(wall, t, limit) / flat).clamp(max=cast_limit), kind


class TerrainState:
    """Every car's ride height, tilt and axle loads (E, C), and the tilt its IMU reports."""

    def __init__(self, E, C, params: TerrainParams, device, gen):
        self.p, self.E, self.C, self.device, self.gen = params, E, C, device, gen
        z = lambda *s: torch.zeros(E, C, *s, device=device)       # noqa: E731
        self.axles = z(2)                       # front, rear height of the body over the axles
        self.axle_speed = z(2)
        self.ground = z(2)
        self.left_up = z()
        self.lean = z()                         # the body on its springs, on top of the ground's left_up
        self.load = torch.ones(E, C, 2, device=device)
        self.grade_effort = z()
        self.rates = z(2)
        self.lidar_height = torch.full((E,), params.lidar_height, device=device)
        self.tilt_error = z(2)
        self.tilt_offset = z(2)
        self.tilt_line = torch.zeros(params.tilt_delay_ticks + 1, E, C, 2, device=device)
        omega = 2 * math.pi * params.suspension_hz
        self.k, self.c = omega * omega, 2 * params.suspension_damping * omega

    def nose_up(self, wheelbase):
        return self._nose(self.axles, wheelbase)

    @staticmethod
    def _nose(axles, wheelbase):
        return torch.asin(((axles[..., 0] - axles[..., 1]) / wheelbase).clamp(-1.0, 1.0))

    def under(self, ramps, x, y, yaw, wheelbase, nose):
        """Ground under each axle (E, C, 2) and the roll the wheels give, for rear axles at (x, y, yaw)."""
        c, s = torch.cos(yaw), torch.sin(yaw)
        ahead = torch.stack([wheelbase * torch.cos(nose), torch.zeros_like(nose)], -1).unsqueeze(-1)      # front, rear
        side = torch.tensor([0.5, -0.5], device=self.device) * self.p.track_width                          # left, right
        px = x[..., None, None] + ahead * c[..., None, None] - side * s[..., None, None]
        py = y[..., None, None] + ahead * s[..., None, None] + side * c[..., None, None]
        h = ramp_heights(ramps, px, py)
        roll = torch.atan2((h[..., 0].sum(-1) - h[..., 1].sum(-1)) / 2, torch.full_like(nose, self.p.track_width))
        return h.mean(-1), roll

    def reset(self, mask, ramps, x, y, yaw, wheelbase, randomize):
        nose = torch.zeros_like(x)
        for _ in range(4):
            ground, roll = self.under(ramps, x, y, yaw, wheelbase, nose)
            nose = self._nose(ground, wheelbase)
        m = mask.view(-1, 1)
        put = lambda old, new: torch.where(m.view(-1, *([1] * (old.dim() - 1))), new, old)     # noqa: E731
        self.axles, self.ground = put(self.axles, ground), put(self.ground, ground)
        self.axle_speed = put(self.axle_speed, torch.zeros_like(self.axle_speed))
        self.left_up = put(self.left_up, roll)
        self.lean = put(self.lean, torch.zeros_like(self.lean))
        self.load = put(self.load, torch.ones_like(self.load))
        self.grade_effort = put(self.grade_effort, torch.zeros_like(self.grade_effort))
        self.rates = put(self.rates, torch.zeros_like(self.rates))
        self.tilt_error = put(self.tilt_error, torch.zeros_like(self.tilt_error))
        n = torch.randn(self.E, self.C, 2, generator=self.gen, device=self.device)
        u = 2 * torch.rand(self.E, generator=self.gen, device=self.device) - 1
        self.tilt_offset = put(self.tilt_offset, n * self.p.tilt_offset * float(randomize))
        self.lidar_height = torch.where(mask, self.p.lidar_height + u * self.p.lidar_height_spread * float(randomize),
                                        self.lidar_height)
        now = torch.stack([nose, roll], -1)
        self.tilt_line = torch.where(mask.view(1, -1, 1, 1), now.unsqueeze(0), self.tilt_line)

    def ride(self, ramps, x, y, yaw, wheelbase, cornering, dt):
        """One substep: the axles follow the ground, and what that leaves of the load on them."""
        nose = self.nose_up(wheelbase)
        ground, roll = self.under(ramps, x, y, yaw, wheelbase, nose)
        push = (G + self.k * (ground - self.axles) + self.c * ((ground - self.ground) / dt - self.axle_speed)).clamp(min=0.0)
        self.axle_speed = self.axle_speed + (push - G) * dt
        self.axles = self.axles + self.axle_speed * dt
        self.ground, self.load = ground, push / G
        before = self.left_up
        self.left_up = before + (roll - before) * min(1.0, dt * math.sqrt(self.k))
        lean = self.lean
        target = (self.p.lean * cornering).clamp(-self.p.lean_max, self.p.lean_max)
        self.lean = lean + (target - lean) * min(1.0, dt / self.p.lean_s)
        self.rates = torch.stack([(self.nose_up(wheelbase) - nose) / dt, (self.left_up + self.lean - before - lean) / dt], -1)

    def gravity(self, nose):
        """Gravity's pull along the car's forward and left axes."""
        return -G * torch.sin(nose), -G * torch.cos(nose) * torch.sin(self.left_up)

    def read_tilt(self, nose, dt):
        """Advance the reported tilt by one control tick and return it: (E, C, 2) nose up, left up, in rad."""
        fade = math.exp(-dt / self.p.tilt_noise_s)
        n = torch.randn(self.E, self.C, 2, generator=self.gen, device=self.device)
        sigma = torch.tensor(self.p.tilt_noise, device=self.device)
        self.tilt_error = fade * self.tilt_error + math.sqrt(1 - fade * fade) * sigma * n
        now = torch.stack([nose, self.left_up + self.lean], -1) + self.tilt_error + self.tilt_offset
        self.tilt_line = torch.cat([now.unsqueeze(0), self.tilt_line[:-1]], 0)
        return self.tilt_line[-1]
