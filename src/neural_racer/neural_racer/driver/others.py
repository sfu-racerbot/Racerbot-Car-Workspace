"""Other cars, found as things on the course that the map does not have. For the network's `cars` input only. No ROS.

The network also sees the raw LiDAR and what the map expects, so this only has to add what those lack: a speed. Nothing
here runs in a time trial.
"""
import math

import numpy as np

from neural_racer.driver import inputs

NEARER = 0.30                                   # m nearer than the map before a beam belongs to something else
SPLIT = 0.30                                    # m between neighbouring beams that starts a new object
SIZE = (0.08, 0.90)                             # m across: smaller is a speck, larger a crowd or a wrong map
OFF_WALL = 0.12                                 # m its middle must stand clear of any mapped wall
MATCH = 0.60                                    # m a car may move between looks and still be the same one
FORGET = 0.4                                    # s without a sighting
CONFIRM = 3                                     # sightings before it is reported


class Finder:
    def __init__(self, view):
        self.view = view
        self.tracks = []                        # dicts: x, y, vx, vy (map frame), seen, last

    def reset(self):
        self.tracks = []

    def look(self, t: float, pose, binned, seen, expected, laser_x: float) -> list:
        """What is out there now, as inputs.CARS rows in the car's frame, nearest first."""
        x, y, yaw = pose
        odd = (seen > 0) & (expected - binned > NEARER + 0.03 * expected) & (binned < 8.0)
        found = []
        idx = np.flatnonzero(odd)
        if len(idx):
            a = yaw + self.view.angles[idx]
            px = x + laser_x * math.cos(yaw) + binned[idx] * np.cos(a)
            py = y + laser_x * math.sin(yaw) + binned[idx] * np.sin(a)
            cut = np.flatnonzero((np.diff(idx) > 2) | (np.hypot(np.diff(px), np.diff(py)) > SPLIT)) + 1
            for part in np.split(np.arange(len(idx)), cut):
                across = math.hypot(px[part[-1]] - px[part[0]], py[part[-1]] - py[part[0]])
                if len(part) < 2 or not SIZE[0] <= across <= SIZE[1]:
                    continue
                away = math.atan2(py[part].mean() - y, px[part].mean() - x)
                cx, cy = px[part].mean() + 0.15 * math.cos(away), py[part].mean() + 0.15 * math.sin(away)   # its middle
                if self.view._at(np.array([cx]), np.array([cy]))[0] > OFF_WALL:
                    found.append((cx, cy))
        self._match(t, found)
        c, s = math.cos(yaw), math.sin(yaw)
        rows = []
        for k in self.tracks:
            age = t - k['last']
            if k['seen'] < CONFIRM:
                continue
            dx, dy = k['x'] + k['vx'] * age - x, k['y'] + k['vy'] * age - y
            vx, vy = c * k['vx'] + s * k['vy'], -s * k['vx'] + c * k['vy']
            fast = math.hypot(vx, vy)
            heading = (vy / fast, vx / fast) if fast > 0.4 else (0.0, 1.0)
            rows.append({'present': 1.0, 'x': c * dx + s * dy, 'y': -s * dx + c * dy, 'vx': vx, 'vy': vy, 'heading_sin': heading[0],
                         'heading_cos': heading[1], 'confidence': min(1.0, k['seen'] / 10), 'age': age})
        return sorted(rows, key=lambda r: math.hypot(r['x'], r['y']))[:inputs.CAR_SLOTS]

    def _match(self, t, found):
        for k in self.tracks:
            dt = t - k['last']
            px, py = k['x'] + k['vx'] * dt, k['y'] + k['vy'] * dt
            near = min(found, key=lambda f: math.hypot(f[0] - px, f[1] - py), default=None)
            if near is None or math.hypot(near[0] - px, near[1] - py) > MATCH or dt <= 0.0:
                continue
            found.remove(near)
            ex, ey = near[0] - px, near[1] - py
            k['x'], k['y'] = px + 0.5 * ex, py + 0.5 * ey                                   # an alpha-beta filter
            k['vx'], k['vy'] = k['vx'] + 0.08 * ex / dt, k['vy'] + 0.08 * ey / dt
            fast = math.hypot(k['vx'], k['vy'])
            if fast > 8.0:
                k['vx'], k['vy'] = 8.0 * k['vx'] / fast, 8.0 * k['vy'] / fast
            k['seen'], k['last'] = k['seen'] + 1, t
        self.tracks = [k for k in self.tracks if t - k['last'] <= FORGET]
        self.tracks += [{'x': f[0], 'y': f[1], 'vx': 0.0, 'vy': 0.0, 'seen': 1, 'last': t} for f in found[:8]]
