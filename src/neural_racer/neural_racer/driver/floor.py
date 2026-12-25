"""What the venue tuner measured on today's floor, as the network and the guard use it. No ROS.

The tuner's approved file (racerbot_car.venue) is the only source. Without one the car drives on the cautious numbers in
NONE, and the network is told that nothing was measured.
"""
import math
from dataclasses import dataclass

from racerbot_car import venue

from neural_racer.driver.guard import GuardConfig

GUARD_SHARE = 0.95                              # of the measured cornering limit, the most the guard allows
BRAKE_SHARE = 0.90                              # of the measured braking, what the guard counts on
BRAKE_MOST = 3.5                                # m/s^2, whatever was measured


@dataclass(frozen=True)
class Floor:
    left: float                                 # m/s^2 cornering limit, turning left
    right: float
    brake: float                                # m/s^2
    brake_delay: float                          # s
    steer_delay: float                          # s
    measured: bool = True

    def scalars(self) -> dict:
        """The network's grip inputs; empty when nothing was measured."""
        if not self.measured:
            return {}
        return {'grip_left': self.left, 'grip_right': self.right, 'grip_brake': self.brake, 'brake_delay': self.brake_delay,
                'steer_delay': self.steer_delay}

    def guard(self, **car) -> GuardConfig:
        return GuardConfig(brake=min(BRAKE_MOST, BRAKE_SHARE * self.brake), brake_delay=self.brake_delay,
                           max_lateral_accel=GUARD_SHARE * min(self.left, self.right), **car)


# gap_follow.yaml's own numbers: 2.5 m/s^2 in corners before the guard's share, 3.0 braking, 0.25 s.
LASER_Z = {'rb1': 0.14, 'rb2': 0.11}            # m above the floor: car 1 by tape, car 2 from its documentation (docs/ramps.md)
NONE = Floor(2.5 / GUARD_SHARE, 2.5 / GUARD_SHARE, 3.0 / BRAKE_SHARE, 0.25, 0.075, measured=False)


def from_record(record: dict) -> Floor:
    """The floor in a venue file's record. ValueError when a number is missing or cannot be true."""
    try:
        values = [float(record[f'measured.{k}'][0]) for k in ('cornering_left', 'cornering_right', 'braking', 'braking_delay', 'steering_delay')]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f'the venue file has no usable {exc}') from exc
    low, high = (0.8, 0.8, 0.8, 0.02, 0.0), (15.0, 15.0, 15.0, 1.0, 0.5)
    if not all(math.isfinite(v) and a <= v <= b for v, a, b in zip(values, low, high)):
        raise ValueError(f'the venue file has impossible measurements: {values}')
    return Floor(*values)


def for_car(car_id: str) -> Floor:
    """Today's approved floor for this car, or NONE when no venue file is on. venue.VenueError when the file on is too
    old or was changed: the launch then refuses, as every other driver's does."""
    path = venue.active_path(car_id)
    if path is None:
        return NONE
    wrong = venue.problems(path, car_id)
    if wrong:
        raise venue.VenueError(f'{path}: ' + '; '.join(wrong))
    return from_record(venue.read(path)[0])
