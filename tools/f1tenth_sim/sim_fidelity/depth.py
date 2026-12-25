"""A simulated RealSense D435i depth picture on a car that drives over ramps.

One ray per pixel of a shrunken picture, cast by the same tilted-car caster as the LiDAR (``FidelityPlant.cast_from``), then
the camera's own faults:

* noise that grows with the square of the distance (stereo): ``subpixel * z^2 / (focal length in pixels * baseline)``, mostly
  shared between neighbouring pixels, as stereo matching blocks make it;
* nothing nearer than ``min_z`` or beyond ``max_z``, holes at random, and holes where a surface is seen edge-on;
* ``rate_hz`` pictures a second, each arriving ``delay_s`` after it was taken;
* a small error in how the camera is bolted on (``pitch_error``), which the drivers don't know about.

The mount and the timing are ASSUMED: car 2's camera position has never been measured (docs/realsense-camera.md).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from ramp_support.depth_check import CameraMount, DepthPicture


@dataclass(frozen=True)
class DepthCameraConfig:
    mount: CameraMount = CameraMount()
    columns: int = 106             # the driver's 424 x 240: every fourth column, every second row
    rows: int = 120
    hfov: float = math.radians(87.0)       # D435i data sheet
    vfov: float = math.radians(58.0)
    driver_columns: int = 424      # what the stereo matching runs at: sets the noise
    baseline: float = 0.050        # m, D435i data sheet
    subpixel: float = 0.08         # px of matching error (Intel's tuning guide)
    correlated_share: float = 0.7  # ASSUMED: part of the variance shared across a patch of pixels
    patch: int = 5                 # px of the shrunken picture
    min_z: float = 0.20            # m
    max_z: float = 6.0
    holes: float = 0.03            # ASSUMED share of pixels lost at random
    grazing_deg: float = 2.0       # ASSUMED: a surface seen flatter than this returns nothing
    rate_hz: float = 15.0
    delay_s: float = 0.07          # ASSUMED: exposure, USB and driver
    pitch_error: float = 0.0       # rad, nose-up error of the real mount against ``mount``

    @property
    def focal(self) -> float:
        """Focal length in the shrunken picture's pixels, across."""
        return self.columns / 2 / math.tan(self.hfov / 2)

    @property
    def focal_v(self) -> float:
        return self.rows / 2 / math.tan(self.vfov / 2)

    def noise_at(self, z):
        """Standard deviation (m) of the depth at depth z."""
        focal = self.driver_columns / 2 / math.tan(self.hfov / 2)
        return self.subpixel * np.square(z) / (focal * self.baseline)


class DepthCamera:
    """Takes pictures on a :class:`FidelityPlant` with a terrain; ``step`` once per control tick."""

    def __init__(self, plant, config: DepthCameraConfig = DepthCameraConfig(), index: int = 0, seed: int = 0):
        if plant.terrain is None:
            raise ValueError("the depth camera needs a plant with a terrain (Terrain() is a flat floor with walls)")
        self.plant, self.cfg, self.index = plant, config, index
        self.rng = np.random.default_rng([seed, 47])
        c = config
        u = (np.arange(c.columns) + 0.5 - c.columns / 2) / c.focal
        v = (np.arange(c.rows) + 0.5 - c.rows / 2) / c.focal_v
        uu, vv = np.meshgrid(u, v)
        rays = np.stack([np.ones_like(uu), -uu, -vv], axis=-1)            # forward, left, up at depth 1
        tilt = c.mount.pitch_up + c.pitch_error
        turn = np.array([[math.cos(tilt), 0.0, -math.sin(tilt)], [0.0, 1.0, 0.0], [math.sin(tilt), 0.0, math.cos(tilt)]])
        length = np.linalg.norm(rays, axis=-1)
        self._directions = (rays / length[..., None]).reshape(-1, 3) @ turn.T
        self._per_metre = (1.0 / length).ravel()                          # depth along the axis per metre of ray
        self.reset()

    def reset(self):
        self._queue = deque()
        self._next = 0.0
        self.latest = None

    def _noise(self, shape):
        c = self.cfg
        rows, cols = -(-shape[0] // c.patch) + 1, -(-shape[1] // c.patch) + 1
        coarse = self.rng.normal(size=(rows, cols))
        # bilinear between patch centres, scaled back to unit variance
        y, x = np.arange(shape[0]) / c.patch, np.arange(shape[1]) / c.patch
        iy, ix = y.astype(int), x.astype(int)
        fy, fx = (y - iy)[:, None], (x - ix)[None, :]
        iy1, ix1 = np.minimum(iy + 1, rows - 1), np.minimum(ix + 1, cols - 1)
        w = [(1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx]
        parts = [coarse[np.ix_(iy, ix)], coarse[np.ix_(iy, ix1)], coarse[np.ix_(iy1, ix)], coarse[np.ix_(iy1, ix1)]]
        smooth = sum(a * b for a, b in zip(w, parts)) / np.sqrt(sum(a * a for a in w))
        share = c.correlated_share
        return math.sqrt(share) * smooth + math.sqrt(1 - share) * self.rng.normal(size=shape)

    def take(self) -> np.ndarray:
        """The picture right now: depth along the camera's axis in metres, 0 where it has none."""
        c, m = self.cfg, self.cfg.mount
        ranges, kinds = self.plant.cast_from(self.index, m.x, m.z, self._directions, c.max_z / self._per_metre.min())
        z = (ranges * self._per_metre).reshape(c.rows, c.columns)
        bad = (kinds == 0).reshape(z.shape) | (z < c.min_z) | (z > c.max_z)
        ground = (kinds == 2).reshape(z.shape)
        # Seen edge-on: one row down moves the hit by more than the grazing angle allows.
        jump = np.abs(np.diff(z, axis=0, append=z[-1:]))
        with np.errstate(divide="ignore", invalid="ignore"):
            angle = np.arctan2(z / c.focal_v, jump)
        bad |= ground & (angle < math.radians(c.grazing_deg))
        z = z + self._noise(z.shape) * c.noise_at(z)
        bad |= self.rng.random(z.shape) < c.holes
        return np.where(bad, 0.0, z).astype(np.float32)

    def step(self, now: float):
        """The newest picture that has arrived by ``now`` (seconds), or None before the first."""
        c = self.cfg
        if now + 1e-9 >= self._next:
            self._queue.append(DepthPicture(stamp=now, depth=self.take(), hfov=c.hfov, vfov=c.vfov, mount=c.mount))
            self._next += 1.0 / c.rate_hz
        while self._queue and self._queue[0].stamp + c.delay_s <= now + 1e-9:
            self.latest = self._queue.popleft()
        return self.latest
