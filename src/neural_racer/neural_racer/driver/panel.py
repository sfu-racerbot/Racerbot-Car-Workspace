"""The newest value of everything the car publishes, and which of it is still fresh. No ROS.

A group is given to the network only while every one of its values is young enough. An old value is worse than none:
the network was trained on missing sensors, not on ones that stopped.
"""
import math

from neural_racer.driver import inputs

# s after which a group counts as missing. Two to four of its own periods.
MAX_AGE = {'wheel': 0.10, 'fused': 0.10, 'motor': 0.15, 'motor_heat': 5.0, 'battery': 5.0, 'steer_measured': 0.10, 'servo': 0.15,
           'vesc_imu': 0.10, 'bno_imu': 0.10, 'tilt': 0.10, 'pose': 0.20, 'race': 1.0, 'depth': 0.20, 'colour': 0.30}


class Panel:
    def __init__(self):
        self.values = {}                        # name -> (value, time)

    def put(self, t: float, **values):
        for name, v in values.items():
            if name not in inputs.NOW:
                raise KeyError(name)
            if v is not None and math.isfinite(v):
                self.values[name] = (float(v), t)
            else:
                self.values.pop(name, None)     # a broken reading is a missing one

    def fresh(self, t: float) -> dict:
        """{name: value} of every reading that is still young enough at time t."""
        out = {}
        for name, (v, when) in self.values.items():
            group = inputs.NOW[name][0]
            if -0.05 <= t - when <= MAX_AGE.get(group, math.inf):
                out[name] = v
        return out

    def age(self, name: str, t: float) -> float:
        return t - self.values[name][1] if name in self.values else math.inf


def tilt(ax: float, ay: float, az: float) -> tuple:
    """(pitch, roll) in rad from an accelerometer at rest or in steady motion. Nose up is a positive pitch."""
    return math.atan2(ax, math.hypot(ay, az)), math.atan2(ay, az)
