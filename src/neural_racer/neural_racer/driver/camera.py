"""The RealSense's depth picture as the network reads it, and as the guard does near a ramp. No ROS.

The network gets a coarse picture: 12 rows by 8 columns, the nearest thing in each, and how old it is. The guard gets
ramp_support's answer to "how far is that drivable ground, and does something stand on it?", moved on by what the car has
driven since the picture was taken. Only the guard's half may stop the car; the network may use or ignore its own.
"""
import math

import numpy as np
from ramp_support.depth_check import DepthPicture, ground_view, moved

from neural_racer.driver import inputs

PATH = math.radians(10.0)                       # this close to straight ahead is the car's path
LOOK = math.radians(20.0)                       # to each side: what the guard asks the ground about
RESERVE = 0.40                                  # m from the LiDAR left when stopped, as ramp_support keeps
MAX_AGE = 0.25                                  # s: an older picture says nothing
NEAREST = 0.10                                  # the share of a cell's pixels that may be nearer than what it reports


def pool(depth) -> np.ndarray:
    """(DEPTH_DIM,) m from a (rows, columns) picture in metres, 0 or non-finite where it has none; R_MAX for an empty cell."""
    z = np.asarray(depth, dtype=np.float64)
    down, across = z.shape[0] // inputs.DEPTH_ROWS, z.shape[1] // inputs.DEPTH_COLS
    if z.ndim != 2 or down < 1 or across < 1:
        raise ValueError(f'a depth picture of {z.shape} is too small')
    top, left = (z.shape[0] - down * inputs.DEPTH_ROWS) // 2, (z.shape[1] - across * inputs.DEPTH_COLS) // 2
    z = z[top:top + down * inputs.DEPTH_ROWS, left:left + across * inputs.DEPTH_COLS]
    z = np.where(np.isfinite(z) & (z > 0.0), z, inputs.R_MAX)
    cells = z.reshape(inputs.DEPTH_ROWS, down, inputs.DEPTH_COLS, across).swapaxes(1, 2).reshape(inputs.DEPTH_DIM, -1)
    return np.minimum(np.sort(cells, axis=1)[:, int(NEAREST * cells.shape[1])], inputs.R_MAX)


class Camera:
    """Keeps the newest picture, and the car's motion since."""

    def __init__(self, laser_x: float):
        self.laser_x = laser_x
        self.picture = self.view = self.cells = None
        self.moves = ()                         # (time, m driven, rad turned)

    def put(self, picture) -> None:
        """picture: ramp_support.depth_check.DepthPicture."""
        if self.picture is None or picture.stamp > self.picture.stamp:
            self.picture, self.cells, self.view = picture, pool(picture.depth), None

    def drove(self, now: float, speed: float, yaw_rate: float, dt: float) -> None:
        self.moves = tuple(m for m in self.moves if now - m[0] < 0.5) + ((now, speed * dt, yaw_rate * dt),)

    def look(self, now: float):
        """(cells for the network, their age, a function that gives the ground ahead from where the car is now), or None with
        no fresh picture. The ground is only worked out when asked for: it costs as much as the rest of a tick."""
        if self.picture is None or not 0.0 <= now - self.picture.stamp <= MAX_AGE:
            return None
        return self.cells, now - self.picture.stamp, self.ground

    def ground(self):
        if self.view is None:
            self.view = ground_view(middle(self.picture), self.laser_x)
        since = [m for m in self.moves if m[0] > self.picture.stamp]
        return moved(self.view, sum(m[1] for m in since), sum(m[2] for m in since))


def middle(p: DepthPicture) -> DepthPicture:
    """The part of a picture within LOOK of straight ahead, where the car is going."""
    columns = p.depth.shape[1]
    focal = columns / 2 / math.tan(p.hfov / 2)
    keep = min(int(focal * math.tan(LOOK)), columns // 2)
    from_, to = columns // 2 - keep, columns // 2 + keep
    return DepthPicture(p.stamp, p.depth[:, from_:to], 2 * math.atan(keep / focal), p.vfov, p.mount)


def stands_at(view, angles) -> np.ndarray:
    """(beams,) m from the LiDAR to what the camera sees standing on the ground, inf where it sees nothing."""
    out = np.full(len(angles), np.inf)
    half = (view.angles[1] - view.angles[0]) / 2 if len(view.angles) > 1 else 0.05
    k = np.clip(np.searchsorted(view.angles, angles), 1, max(len(view.angles) - 1, 1))
    k = np.where(np.abs(view.angles[k - 1] - angles) < np.abs(view.angles[k] - angles), k - 1, k)
    inside = np.abs(view.angles[k] - angles) <= half + 1e-9
    out[inside] = view.obstacle[k[inside]]
    return out


def seen_ahead(view) -> float:
    """m of ground straight ahead that the camera has seen to be free."""
    path = np.abs(view.angles) <= PATH
    return float(np.minimum(view.free, view.obstacle)[path].min()) if path.any() else 0.0


def stopping_speed(seen: float, brake: float, delay: float) -> float:
    """The fastest speed from which the car stops RESERVE short of the end of what it has seen."""
    room = max(seen - RESERVE, 0.0)
    return -brake * delay + math.sqrt((brake * delay) ** 2 + 2 * brake * room)
