"""replay_fast against slam_rollout's own Gym plant, on made-up driving that visits every branch."""

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import replay_fast  # noqa: E402
import slam_rollout as sr  # noqa: E402
from sim_fidelity.calibration import calibration_for_car, with_floor  # noqa: E402

KEYS = {'speed': 'speed_rms_mps', 'yaw': 'yaw_rms_rad_s', 'slip': 'slip_cg_rms_rad', 'position': 'position_error_m'}


def driving(lr, duration=9.0):
    """A straight-line measured motion (its accuracy does not matter here) under commands that swerve to full stick,
    launch, brake and stop."""
    t = np.arange(round(duration / .05) + 1) * .05
    n = len(t)
    motion = dict(t=t, x=2.5 * t, y=np.zeros(n), yaw=np.zeros(n), longitudinal=np.full(n, 2.5), lateral_cg=np.zeros(n),
                  ground_speed=np.full(n, 2.5), yaw_rate=.2 * np.sin(t), slip_cg=np.zeros(n), lateral_accel=np.zeros(n),
                  trusted=np.ones(n, dtype=bool), segment=np.zeros(n, dtype=int))
    at = np.arange(-1.0037, duration + 1, .023)          # never on a control tick, where rounding would pick the command
    steering = .42 * np.sin(1.7 * at) * np.sign(np.sin(.9 * at))
    speed = np.select([at % 4 < 1.5, at % 4 < 2.5, at % 4 < 3.2], [4.8, 1.5, 0.], 3.)
    return motion, np.column_stack([at, np.zeros(len(at)), steering, speed])


@pytest.mark.parametrize('car, floor', [('rb2', None), ('rb2', 'before_replay_2026_12_rb2'), ('rb2', 'sliding_2026_12_rb2'),
                                        ('rb1', None)])
def test_same_numbers_as_the_gym_plant(car, floor):
    cal = with_floor(floor, calibration_for_car(car))
    motion, drive = driving(cal.lr)
    track = replay_fast.Track('made-up', motion, drive, cal.lr, horizons=(2.,))
    fast = track.score(cal)[2.]
    windows = [w for w in sr.windows(motion, (2.,))]
    assert len(windows) == len(fast['yaw']) >= 6
    for k in (0, 3, 5):
        _h, index, ids = windows[k]
        slow = sr.replay_window(motion, drive, index, ids, 2., cal)
        for name, key in KEYS.items():
            assert fast[name][k] == pytest.approx(slow[key], abs=1e-4), (k, name)


def test_what_it_does_not_model_is_refused():
    base = calibration_for_car('rb2')
    with pytest.raises(ValueError, match='grip_curve'):
        replay_fast.pack(with_floor('sfu_course_2026_10_30', base))
    with pytest.raises(ValueError, match='history'):
        replay_fast.pack(replace(base, steering_delay_ticks=9))
