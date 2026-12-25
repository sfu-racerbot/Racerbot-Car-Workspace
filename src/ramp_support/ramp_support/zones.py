"""Ramps marked on the course map: where the car is on them, what the LiDAR should see, and how fast to take a crest.

Used only with a map position (the map racers). No ROS."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ramp_support.geometry import DEFAULT_WALL_HEIGHT, heights

G = 9.80665


@dataclass(frozen=True)
class ZoneConfig:
    max_flight: float = 0.30          # m a wheel may fly past a crest before it lands: about one wheelbase
    approach_decel: float = 1.5       # m/s^2 used to be down to the crest speed in time
    latency: float = 0.25             # s from command to braking (gap_follow.yaml braking_latency_sec)
    wall_height: float = DEFAULT_WALL_HEIGHT
    margin: float = 0.5               # m either side of a ramp that still counts as its zone


def crest_speed(change: float, max_flight: float) -> float:
    """The speed at which a wheel leaving a crest where the slope drops by ``change`` flies ``max_flight`` metres:
    it leaves at v * change relative to the falling ground, is caught after 2 v change / g, so v^2 = flight g / (2 change)."""
    if change <= 0.0:
        return math.inf
    return math.sqrt(max_flight * G / (2.0 * change))


class RampZones:
    def __init__(self, ramps, config: ZoneConfig = ZoneConfig()):
        self.ramps, self.cfg = tuple(ramps), config

    def slope_along(self, x, y, yaw) -> float:
        """Slope of the ground at (x, y) in the direction the car faces; + is uphill."""
        best, slope = 0.0, 0.0
        for r in self.ramps:
            u, v = r.local(x, y)
            if abs(v) <= r.width / 2 and r.profile(u) >= best:
                best, slope = float(r.profile(u)), float(r.slope_at(u)) * math.cos(yaw - r.yaw)
        return slope

    def near(self, x, y, yaw, ahead: float = 0.0) -> bool:
        """Is the car on a marked ramp, or within ``margin`` + ``ahead`` metres in front of one?"""
        for r in self.ramps:
            u, v = r.local(x, y)
            forward = math.cos(yaw - r.yaw)
            before, after = (ahead, 0.0) if forward >= 0 else (0.0, ahead)
            if abs(v) <= r.width / 2 and -self.cfg.margin - before <= u <= r.length + self.cfg.margin + after:
                return True
        return False

    def speed_limit(self, x, y, yaw) -> float:
        """The fastest the car may go here and still reach every crest ahead on this ramp at its crest speed."""
        limit, c = math.inf, self.cfg
        for r in self.ramps:
            u, v = (float(a) for a in r.local(x, y))
            along = math.cos(yaw - r.yaw)
            if abs(v) > r.width / 2 or abs(along) < 0.5:
                continue
            crests = ((r.up, r.up_slope), (r.up + r.top, r.down_slope))
            for at, change in crests:
                if r.top == 0.0:
                    change = r.up_slope + r.down_slope
                distance = (at - u) * (1.0 if along > 0 else -1.0)
                if distance < -0.2:          # already over it
                    continue
                v_crest = crest_speed(change, c.max_flight)
                a_t = c.approach_decel * c.latency
                # v t + (v^2 - v_crest^2) / 2a = distance. Nearer than the latency covers, a command no longer matters.
                stops = -a_t + math.sqrt(a_t ** 2 + v_crest ** 2 + 2 * c.approach_decel * max(distance, 0.0))
                limit = min(limit, max(stops, v_crest))
        return limit

    def expected_floor(self, x, y, yaw, wheelbase, lidar_x, lidar_height, angles, reach=6.0, step=0.05):
        """(floor, trust): for each beam, the distance at which it should meet the ground from this map position (inf if
        it does not within ``reach``), and the distance beyond which it is above the walls (inf if it never is)."""
        c, s = math.cos(yaw), math.sin(yaw)
        ground = heights(self.ramps, [x, x + wheelbase * c], [y, y + wheelbase * s])
        nose = math.atan2(ground[1] - ground[0], wheelbase)
        ox, oy = x + lidar_x * c, y + lidar_x * s
        oz = ground[0] + lidar_x * math.sin(nose) + lidar_height * math.cos(nose)
        d = np.arange(step, reach, step)
        a = np.asarray(angles, dtype=float)
        rise = math.sin(nose) * np.cos(a)
        h = heights(self.ramps, ox + np.outer(np.cos(yaw + a), d), oy + np.outer(np.sin(yaw + a), d))
        above = oz + np.outer(rise, d) - h
        floor, trust = np.full(a.size, math.inf), np.full(a.size, math.inf)
        hit = above <= 0.0
        any_hit = hit.any(axis=1)
        first = hit.argmax(axis=1)
        if any_hit.any():
            k = np.nonzero(any_hit)[0]
            j = first[k]
            prev = np.where(j > 0, above[k, np.maximum(j - 1, 0)], lidar_height)
            floor[k] = d[j] - step * (-above[k, j]) / np.maximum(prev - above[k, j], 1e-9)
        over = above > self.cfg.wall_height
        any_over = over.any(axis=1)
        trust[any_over] = d[over.argmax(axis=1)[any_over]]
        return floor, trust
