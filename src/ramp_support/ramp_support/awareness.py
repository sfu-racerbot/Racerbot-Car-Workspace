"""Ramps for every driver: one scan in, the same scan with the floor taken out, plus a speed limit. No ROS.

The LiDAR looks along one plane 11 to 14 cm up. On a flat floor everything it meets stands on the floor. With a ramp it
also meets the ramp itself, from the approach, and the floor beyond, on the way down, and both look like a wall right across
the track. And once the car is tilted, or higher than the ground ahead, it looks right over a car. ``RampAwareness.process``
decides, beam by beam:

    CAMERA   ground: the depth camera sees drivable ground at and beyond that point
    MAP      ground: a marked ramp puts it exactly there, seen from the car's map position
    TILT     ground: the car is on a slope, and the level floor below it is where the beam would come down
    SEEN     not ground: near a ramp, the camera sees something standing where the LiDAR looks over it

The rules, in order:

1. Nothing is ground unless one of those says so. No camera, no map, no tilt: the scan passes through unchanged.
2. The camera's "something stands there" beats everything. A stopped car on a ramp stays in the scan, and close ahead it is
   believed for two seconds after the camera last saw it.
3. On a car with a depth camera, only the camera clears ground. If its picture is old or unsure, the return stays an
   obstacle and the driver brakes as it always did. The brake wins.
4. A car without one leaves the scan alone unless ``unconfirmed_speed`` is set: then the map and the tilt clear ground and
   the car crawls over at that speed. It cannot see a car standing past the top: in the simulator it bumps into it at up to
   1.4 m/s. For driving alone only.
5. A cleared beam reads as no return (inf): the drivers then neither brake for it nor take it for a car. How far the ground
   ahead was really seen goes into ``speed_limit``: the car can always stop inside it.
6. With no fresh tilt the car keeps to ``blind_speed``, and with no picture either, a car with a camera stops.

It only ever takes away returns that some evidence explains. The driver keeps its own brakes, on the scan it is given.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ramp_support.depth_check import DepthCheckConfig, GroundView, ground_view, moved
from ramp_support.zones import G, RampZones

KEPT, CAMERA, MAP, TILT, OVER_WALL, SEEN = 0, 1, 2, 3, 4, 5


@dataclass(frozen=True)
class AwarenessConfig:
    lidar_x: float = 0.265            # m ahead of the rear axle
    lidar_height: float = 0.11        # m above the ground
    wheelbase: float = 0.325
    has_depth_camera: bool = True
    depth_max_age: float = 0.25       # s: an older picture says nothing
    camera_min_width: float = 0.30    # m of the ground the LiDAR met that the camera must clear, or none of it
    depth_past: float = 0.20          # m of ground the camera must see beyond the return
    blind_speed: float = 1.0          # m/s near a ramp, wheels level, while the camera has nothing to say
    unconfirmed_speed: float = 0.0    # m/s, cars without a camera only: 0 leaves the scan alone; above it, the map and the
                                      # tilt clear ground at this speed. Alone on the course only: see rule 4
    path_half_angle: float = math.radians(10.0)   # beams this close to straight ahead are the car's path
    stop_reserve: float = 0.40        # m from the LiDAR left when stopped: the bumper and some room
    stop_decel: float = 3.0           # m/s^2, measured braking (pure_pursuit's following_brake)
    stop_delay: float = 0.30          # s from seeing to braking
    stood_near: float = 0.60          # m: something seen this close ahead is still there until it has been gone from the
    stood_s: float = 2.0              # pictures for this long. Past a crest the camera sees only its roof, which looks like ground
    near_ramp: float = 3.0            # m driven since the last sign of a slope that still count as near one
    bend: float = 0.04                # m the camera must see the ground bend, in two pictures, to call it a ramp
    min_range: float = 0.35           # m: a return nearer than this is always an obstacle
    map_tolerance: float = 0.12       # share of the expected distance (and at least map_tolerance_m)
    map_tolerance_m: float = 0.12
    map_max_age: float = 0.30         # s
    tilt_min: float = math.radians(4.0)      # less than this is not a slope (flat-floor error: 95 % within 3.5 deg)
    tilt_sure: float = math.radians(7.0)     # a tilt that alone means a ramp, on a car whose camera can tell sooner
    tilt_error: float = math.radians(3.0)
    tilt_max_age: float = 0.15        # s
    line_tolerance: float = 0.10      # m: floor returns lie on one straight line across the track
    line_min_width: float = 0.60      # m that line must span
    wall_height: float = 0.30
    crest_blind: float = 2.0          # m/s over a crest nobody marked, while the LiDAR looks over the walls
    max_decel_loss: float = 2.5       # m/s^2
    top_speed: float = math.inf       # m/s everywhere on the course, for a car with a depth camera. The camera sees the foot of
                                      # a ramp 2.5 to 3 m ahead, and the LiDAR can pass under a car standing on a low one.
    depth: DepthCheckConfig = field(default_factory=DepthCheckConfig)


@dataclass(frozen=True)
class RampState:
    ranges: np.ndarray                # the scan to drive on
    kind: np.ndarray                  # per beam: KEPT, CAMERA, MAP, TILT, OVER_WALL, SEEN
    speed_limit: float                # m/s, inf when there is none
    decel_loss: float                 # m/s^2 of braking the slope takes away right now (0 on the flat and uphill)
    nose_up: float                    # rad, the tilt used
    on_ramp: bool
    camera_ok: bool


class RampAwareness:
    def __init__(self, config: AwarenessConfig = AwarenessConfig(), zones: RampZones | None = None):
        self.cfg, self.zones = config, zones
        self._view: GroundView | None = None
        self._bends = False
        self._stood = None            # (stamp, metres to it now) of the last thing seen standing close ahead
        self._view_travel = 0.0
        self._view_turn = 0.0
        self._height = 0.0            # m climbed since the car was last level, from tilt and wheels
        self._level_for = self._since_sign = math.inf
        self._last = None

    # --- inputs ---------------------------------------------------------------------------------------------------

    def on_depth(self, picture) -> None:
        """A new depth picture, with the time it was taken."""
        if self._view is not None and picture.stamp <= self._view.stamp:
            return
        before, self._view = self._view, ground_view(picture, self.cfg.lidar_x, self.cfg.depth)
        # One noisy picture is not a ramp: two in a row are.
        self._bends = bool(before is not None and min(before.bend, self._view.bend) >= self.cfg.bend)
        self._view_travel = self._view_turn = 0.0
        path = np.abs(self._view.angles) <= self.cfg.path_half_angle
        if path.any() and self._view.obstacle[path].min() <= self.cfg.stood_near:
            self._stood = (picture.stamp, float(self._view.obstacle[path].min()))
        # The picture is already old: the car has moved since it was taken.
        for t, travel, turn in self._moves:
            if t > picture.stamp:
                self._view_travel += travel
                self._view_turn += turn

    _moves: tuple = ()

    def _advance(self, now, speed, yaw_rate, nose_up):
        dt = 0.0 if self._last is None else min(max(now - self._last, 0.0), 0.2)
        self._last = now
        travel, turn = speed * dt, yaw_rate * dt
        self._moves = tuple(m for m in self._moves if now - m[0] < 0.5) + ((now, travel, turn),)
        self._view_travel += travel
        self._view_turn += turn
        self._since_sign += travel
        if self._stood is not None:
            self._stood = (self._stood[0], self._stood[1] - travel)
        if abs(nose_up) < self.cfg.tilt_min:
            self._level_for += travel
            if self._level_for > 2.0:         # level for longer than any ramp's top: this is the floor
                self._height = 0.0
        else:
            self._level_for = 0.0
        self._height = max(0.0, self._height + travel * math.sin(nose_up))

    # --- one scan -------------------------------------------------------------------------------------------------

    def process(self, now: float, ranges, angles, speed: float, yaw_rate: float = 0.0, tilt=None, pose=None) -> RampState:
        """tilt: (stamp, nose_up) or None. pose: (stamp, x, y, yaw) of the rear axle on the map, or None."""
        c = self.cfg
        raw = np.asarray(ranges, dtype=float)
        angles = np.asarray(angles, dtype=float)
        if raw.shape != angles.shape:
            raise ValueError(f"{raw.size} ranges for {angles.size} beams")
        speed = float(speed) if math.isfinite(speed) else 0.0
        yaw_rate = float(yaw_rate) if math.isfinite(yaw_rate) else 0.0
        nose = float(tilt[1]) if tilt is not None and now - tilt[0] <= c.tilt_max_age and math.isfinite(tilt[1]) else None
        here = pose if (pose is not None and self.zones is not None and now - pose[0] <= c.map_max_age
                        and all(math.isfinite(v) for v in pose[1:])) else None
        map_slope = None
        if here is not None and self.zones.near(*here[1:], ahead=4.0):
            map_slope = self.zones.slope_along(*here[1:])
        self._advance(now, speed, yaw_rate, nose or 0.0)

        out = raw.copy()
        raw = np.where(np.isfinite(raw), raw, 1e3)      # no return: far beyond anything tested below
        kind = np.zeros(raw.size, dtype=np.int8)
        limit = c.top_speed if c.has_depth_camera else math.inf
        ahead = np.cos(angles) > 0.3
        usable = (raw < 1e3) & (raw >= c.min_range) & ahead

        view = self._view
        camera_ok = bool(view is not None and 0.0 <= now - view.stamp <= c.depth_max_age)
        if camera_ok:
            view = moved(view, self._view_travel, self._view_turn)
        free = np.zeros(raw.size)
        stands = np.full(raw.size, math.inf)
        if camera_ok:
            free, stands = self._per_beam(view, angles)

        # 1. The camera sees ground at and beyond the return.
        seen = usable & (free >= raw + c.depth_past)
        if not self._is_line(raw, angles, seen, c.camera_min_width):
            seen[:] = False           # a beam or two at a wall's edge, not ground across the car's path
        kind[seen] = CAMERA
        out[seen] = stands[seen]            # inf where nothing stands beyond

        # 2. The map, then the tilt, for what is left.
        tilted = nose is not None and abs(nose) >= c.tilt_min
        on_marked = map_slope is not None and self.zones.near(*here[1:])
        may_clear = c.unconfirmed_speed > 0.0 and not c.has_depth_camera
        left = usable & (kind == KEPT)
        if may_clear and map_slope is not None and left.any():
            floor, _ = self._expected(here, angles)
            floor = np.where(np.isfinite(floor), floor, 1e6)
            near = left & (np.abs(raw - floor) <= np.maximum(c.map_tolerance_m, c.map_tolerance * floor)) & (floor < 1e6)
            if self._is_line(raw, angles, near):
                kind[near] = MAP
        if may_clear and tilted and nose < 0.0 and (kind == KEPT).any():
            near = usable & (kind == KEPT) & self._level_floor(raw, angles, nose)
            near = self._on_line(raw, angles, near)
            if near is not None:
                kind[near] = TILT
        guessed = (kind == MAP) | (kind == TILT)
        if guessed.any():
            out[guessed] = math.inf             # and the speed is held below: this is a ramp

        # 3. Near a ramp the LiDAR can look over a car: what the camera sees standing goes into the scan, and the speed fits
        # what it has seen of the ground ahead. Without a fresh picture a car that has a camera stops on the slope, and one that
        # has none crawls over.
        sure = nose is not None and abs(nose) >= (c.tilt_sure if c.has_depth_camera else c.tilt_min)
        if sure or seen.any() or guessed.any() or (camera_ok and self._bends):
            self._since_sign = 0.0
        near_ramp = self._since_sign < c.near_ramp or on_marked
        if near_ramp and camera_ok:
            over = ahead & np.isfinite(stands) & (stands < raw - 0.25)
            kind[over] = SEEN
            out[over] = np.maximum(stands[over], 0.05)
            path = np.abs(view.angles) <= c.path_half_angle
            if path.any():
                loss = max(-G * math.sin(nose), 0.0) if nose is not None else 0.0
                limit = min(limit, self._stopping_speed(float(np.minimum(view.free, view.obstacle)[path].min()), loss))
            if self._stood is not None and now - self._stood[0] <= c.stood_s and self._stood[1] <= c.stood_near:
                limit = 0.0
        elif near_ramp and c.has_depth_camera:
            limit = min(limit, 0.0 if tilted else c.blind_speed)
        elif near_ramp and c.unconfirmed_speed > 0.0:
            limit = min(limit, c.unconfirmed_speed)

        if nose is None:            # no tilt: it cannot tell a slope from a floor. With no picture either, it stops.
            limit = min(limit, 0.0 if c.has_depth_camera and not camera_ok else c.blind_speed)

        # 4. Beams that have climbed over the walls say nothing about what is beyond.
        climbing = nose is not None and nose >= c.tilt_min
        if here is not None and map_slope is not None:
            _, trust = self._expected(here, angles)
            high = np.isfinite(trust) & (kind == KEPT) & ahead & ~(raw <= trust)
            kind[high] = OVER_WALL
            limit = min(limit, self.zones.speed_limit(*here[1:]))
        elif climbing:
            limit = min(limit, c.crest_blind)

        slope = map_slope if (on_marked and map_slope is not None) else (math.tan(nose) if tilted else 0.0)
        loss = min(max(-G * math.sin(math.atan(slope)), 0.0), c.max_decel_loss)
        return RampState(ranges=out, kind=kind, speed_limit=limit, decel_loss=loss, nose_up=nose or 0.0,
                         on_ramp=bool(tilted or (on_marked and abs(map_slope or 0.0) > 1e-6)), camera_ok=camera_ok)

    # --- pieces ---------------------------------------------------------------------------------------------------

    def _stopping_speed(self, seen: float, loss: float) -> float:
        """The fastest the car may go and still stop inside ``seen`` metres of ground, on this slope."""
        c = self.cfg
        room, brake = max(seen - c.stop_reserve, 0.0), max(c.stop_decel - loss, 0.5)
        return -brake * c.stop_delay + math.sqrt((brake * c.stop_delay) ** 2 + 2.0 * brake * room)

    def _per_beam(self, view: GroundView, angles):
        """The camera's free distance and obstacle in each beam's direction: the more careful of the two sectors
        around it. Outside the picture: nothing."""
        i = np.searchsorted(view.angles, angles)
        inside = (i > 0) & (i < view.angles.size)
        lo, hi = np.clip(i - 1, 0, view.angles.size - 1), np.clip(i, 0, view.angles.size - 1)
        free = np.where(inside, np.minimum(view.free[lo], view.free[hi]), 0.0)
        stands = np.where(inside, np.minimum(view.obstacle[lo], view.obstacle[hi]), math.inf)
        return free, stands

    def _expected(self, here, angles):
        # every fourth beam is a degree: plenty for a plane
        some = np.arange(0, angles.size, 4)
        floor, trust = self.zones.expected_floor(*here[1:], self.cfg.wheelbase, self.cfg.lidar_x, self.cfg.lidar_height,
                                                 angles[some])
        pick = np.minimum(np.arange(angles.size) // 4, some.size - 1)
        return floor[pick], trust[pick]

    def _level_floor(self, raw, angles, nose):
        """Returns that could be the level floor below, for a nose-down car ``_height`` up: allowing for the tilt error and
        for a height that was never measured (then: anywhere the slope could still reach)."""
        c = self.cfg
        up = c.lidar_height + self._height
        down = np.cos(angles)
        steep, shallow = math.sin(-nose + c.tilt_error), math.sin(max(-nose - c.tilt_error, math.radians(1.0)))
        with np.errstate(divide="ignore"):
            nearest = np.where(down > 0.05, 0.8 * c.lidar_height / (steep * down), math.inf)
            farthest = np.where(down > 0.05, 1.2 * up / (shallow * down), 0.0)
        return (raw >= nearest) & (raw <= farthest)

    def _on_line(self, raw, angles, near):
        """Of the candidates, those on one straight line across the track; None if they do not make one."""
        c = self.cfg
        if near.sum() < 8:
            return None
        x, y = raw * np.cos(angles), raw * np.sin(angles)
        k = np.nonzero(near & (np.abs(y) < 1.5))[0]
        if k.size < 8:
            return None
        # A robust line x = a + b y: medians of the two halves, small b only (the car is roughly square to the ramp).
        order = k[np.argsort(y[k])]
        half = order.size // 2
        a, b = order[:half], order[half:]
        dy = np.median(y[b]) - np.median(y[a])
        slope = (np.median(x[b]) - np.median(x[a])) / dy if abs(dy) > 0.05 else 0.0
        slope = min(max(slope, -0.6), 0.6)
        base = np.median(x[k] - slope * y[k])
        on = near & (np.abs(x - base - slope * y) <= c.line_tolerance)
        if not self._is_line(raw, angles, on):
            return None
        # Anything standing in front of the line keeps the whole width honest: it is not on the line, so it stays.
        return on

    def _is_line(self, raw, angles, on, width=None) -> bool:
        if on.sum() < 8:
            return False
        y = (raw * np.sin(angles))[on]
        return float(y.max() - y.min()) >= (self.cfg.line_min_width if width is None else width)
