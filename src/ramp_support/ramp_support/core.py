"""ramp_node without ROS: plain numbers and arrays in, a cleaned scan and a speed limit out. Every time is a message stamp."""
from __future__ import annotations

import math

import numpy as np

from ramp_support.awareness import AwarenessConfig, RampAwareness, RampState
from ramp_support.depth_check import CameraMount, DepthPicture
from ramp_support.tilt import TiltConfig, TiltEstimator
from ramp_support.zones import RampZones, ZoneConfig

STATE_NAMES = ("nose_up", "speed_limit", "decel_loss", "on_ramp", "camera_ok")
MAX_COLUMNS, MAX_ROWS = 106, 120      # what the ramp-or-wall check was tested on; more only costs time
DEPTH_UNITS = {"16UC1": 0.001, "mono16": 0.001, "32FC1": 1.0}     # metres per count


def picture_from(stamp, data, encoding, height, width, step, fx, fy, mount, big_endian=False) -> DepthPicture:
    """A depth image message's fields as a shrunken picture in metres. fx, fy: the camera's focal lengths in its own pixels."""
    if encoding not in DEPTH_UNITS:
        raise ValueError(f"depth encoding {encoding!r}; known: {', '.join(DEPTH_UNITS)}")
    if not (fx > 0.0 and fy > 0.0 and math.isfinite(fx) and math.isfinite(fy)):
        raise ValueError(f"focal lengths must be finite and > 0, got {fx}, {fy}")
    kind = np.dtype(np.float32 if encoding == "32FC1" else np.uint16).newbyteorder(">" if big_endian else "<")
    if height < 1 or width < 1 or step < width * kind.itemsize or len(data) < step * height:
        raise ValueError(f"depth image {width} x {height}, step {step}, holds {len(data)} bytes")
    raw = np.frombuffer(data, dtype=np.uint8, count=step * height).reshape(height, step)[:, :width * kind.itemsize]
    image = np.ascontiguousarray(raw).view(kind).reshape(height, width)
    across, down = -(-width // MAX_COLUMNS), -(-height // MAX_ROWS)
    small = image[down // 2::down, across // 2::across].astype(np.float32) * DEPTH_UNITS[encoding]
    return DepthPicture(stamp=stamp, depth=small, hfov=2 * math.atan(width / 2 / fx), vfov=2 * math.atan(height / 2 / fy),
                        mount=mount)


class RampCore:
    def __init__(self, config: AwarenessConfig = AwarenessConfig(), mount: CameraMount = CameraMount(),
                 tilt: TiltConfig = TiltConfig(), ramps=(), zones: ZoneConfig = ZoneConfig()):
        self.config, self.mount = config, mount
        self.awareness = RampAwareness(config, RampZones(ramps, zones) if ramps else None)
        self.tilt = TiltEstimator(tilt)
        self._tilt_at = None
        self._pose = None
        self._speed, self._yaw_rate = 0.0, 0.0
        self._focal = None

    def on_odom(self, speed: float, yaw_rate: float) -> None:
        self._speed, self._yaw_rate = float(speed), float(yaw_rate)

    def on_imu(self, stamp: float, acc, gyro) -> None:
        if self.tilt.update(stamp, acc, gyro, self._speed) and math.isfinite(stamp):
            self._tilt_at = stamp

    def on_camera_info(self, fx: float, fy: float) -> None:
        self._focal = float(fx), float(fy)

    def on_depth(self, stamp, data, encoding, height, width, step, big_endian=False) -> bool:
        """False while the camera's focal length is not known yet: a guess would bend the ground."""
        if self._focal is None:
            return False
        self.awareness.on_depth(picture_from(stamp, data, encoding, height, width, step, *self._focal, self.mount, big_endian))
        return True

    def on_laser_pose(self, stamp: float, x: float, y: float, yaw: float) -> None:
        """The particle filter's pose, which is the LiDAR's; the ramp rules want the rear axle's."""
        back = self.config.lidar_x
        self._pose = (stamp, x - back * math.cos(yaw), y - back * math.sin(yaw), float(yaw))

    def on_scan(self, stamp: float, ranges, angles) -> RampState:
        tilt = None if self._tilt_at is None else (self._tilt_at, self.tilt.nose_up)
        return self.awareness.process(stamp, ranges, angles, self._speed, self._yaw_rate, tilt=tilt, pose=self._pose)


def state_values(state: RampState) -> list:
    """The numbers published beside the scan, in STATE_NAMES' order."""
    return [float(state.nose_up), float(state.speed_limit), float(state.decel_loss), float(state.on_ramp), float(state.camera_ok)]


class RampLimit:
    """A driver's side: the newest speed limit, and a stop when it has gone quiet. The clock is the driver's own."""

    def __init__(self, timeout: float = 0.3):
        if not (timeout > 0.0 and math.isfinite(timeout)):
            raise ValueError("the ramp limit's timeout must be finite and > 0")
        self.timeout = timeout
        self._limit, self._at = 0.0, -math.inf

    def update(self, now: float, names, values) -> None:
        values = dict(zip(names, values))
        limit = float(values.get("speed_limit", math.nan))
        self._limit = 0.0 if math.isnan(limit) else max(limit, 0.0)
        self._at = now

    def cap(self, now: float, speed: float) -> float:
        """``speed``, held to the limit; 0 before the first message and once they stop. Reversing is left alone."""
        if not 0.0 <= now - self._at <= self.timeout:
            return min(speed, 0.0)
        return min(speed, self._limit)
