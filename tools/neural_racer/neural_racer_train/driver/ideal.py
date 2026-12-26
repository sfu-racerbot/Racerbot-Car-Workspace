"""The fastest lap the car model allows on a course, to say how much time a driver leaves behind.

The line is free to use the whole road, down to a 3 cm gap to each wall. Speed is held only by the tyres' limit on that
floor, the motor's acceleration and the brakes, with no reaction time and no mistakes. No driver reaches it; the
share of it that one reaches is what compares drivers across courses and floors.

    python -m neural_racer_train.driver.ideal --settings .sim/venue2 --floor usual_sliding
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from neural_racer_train.driver import race
from neural_racer.driver.map_view import Line, MapView
from pure_pursuit.min_time_line import CarPhysics, optimize_min_time
from pure_pursuit.raceline_optimizer import resample_closed_path

WALL_GAP = 0.03                                 # m


def physics(car: str, floor: str, scale: float = 1.0) -> CarPhysics:
    grip, sliding = race.venue_compare.FLOORS[floor]
    cal = race.tune_sim.floor(car, grip, sliding)
    left, right = (scale * race.tune_sim.true_limit(cal, car, side) for side in (1, -1))
    return CarPhysics(a_lat_left=left, a_lat_right=right, a_accel=min(cal.speed_loop_accel_max, scale * max(left, right)),
                      a_brake=min(cal.speed_loop_brake_max, scale * max(left, right)), v_max=8.0, v_min=0.5, wheelbase=0.36,
                      max_steering_angle=race.STEER_LIMIT[car], steering_rate=3.0, steering_delay=0.0, speed_delay=0.0)


def lap(settings: Path, track: str, floor: str, car: str = 'rb2', scale: float = 1.0) -> dict:
    view = MapView.from_yaml(settings / 'raw' / track / 'run' / 'map.yaml')
    line = Line.load(settings / 'lines' / floor / track / 'raceline_profiled.csv', view)
    xy = resample_closed_path(line.xy, 0.15)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*(np.roll(xy, -1, axis=0) - xy).T))])[:-1] / line.length * line.length
    left, right = (np.interp(s, line.s, line.table[:, k]) for k in (4, 5))

    def field(x, y):
        return view._at(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    best = optimize_min_time(xy, left, right, physics(car, floor, scale), field, wall_margin=WALL_GAP, cone_margin=0.0,
                             emergency_stop_distance=0.05, body_floor=0.0, max_iter=200, repairs=6)
    return {'track': track, 'floor': floor, 'scale': scale, 'lap_s': round(best.lap_s, 2), 'ok': best.ok, 'reason': best.reason}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--settings', type=Path, required=True)
    ap.add_argument('--floor', default='usual_sliding')
    ap.add_argument('--scale', type=float, default=1.0)
    ap.add_argument('--car', default='rb2')
    ap.add_argument('--tracks', help='default: all that the settings have')
    a = ap.parse_args(argv)
    for t in (a.tracks.split(',') if a.tracks else race.tracks_in(a.settings)):
        print(json.dumps(lap(a.settings, t, a.floor, a.car, scale=a.scale)), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
