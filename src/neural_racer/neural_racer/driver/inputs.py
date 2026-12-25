"""Input spec 3: everything the network is told each tick, and where each number sits.

Every signal either car publishes has a place here, whether or not anything has been trained on it yet, so a
sensor can be added later without changing the format. Each signal belongs to a group, and each group has a
"present" flag. A missing group reads as zeros with its flag at 0, which is how the network was trained: groups
are dropped at random in training, so losing one is something it has seen before.

    scan     (7, 180)   LiDAR now and 50 ms ago, what the map says the LiDAR should read, and the difference
    history  (11, 60)   the last 3 s of speed, commands, motion and motor current, one sample every 50 ms
    now      (N_NOW,)   the newest value of every scalar signal, then the present flags
    line     (11, 24)   the map racer's own line for the next 14.4 m: place, planned speed, walls, slope, and what
                        practice laps found there: speed, when to brake or speed up, when to turn
    cars     (3, 9)     up to three other cars, from any tracker
    depth    (96,)      a coarse depth picture: 12 rows by 8 columns, nearest return in each
    colour   (64,)      an embedding from a colour-camera network that does not exist yet

The training code (tools/neural_racer/neural_racer_train/driver) reads the tables below; it has no copy of them.
No ROS import.
"""
import math
from dataclasses import dataclass, field

import numpy as np

SPEC_VERSION = 4
SPEED_SPAN = 8.0                                # m/s: the network's whole speed range. The top speed allowed only cuts it off, so that
                                                # the same answer means the same speed whatever is allowed
TICK = 0.025                                    # s, one LiDAR scan

# --- LiDAR, by angle, so it does not depend on a scanner's beam count ----------------------------------
FOV = math.radians(270.0)
N_BINS = 180                                    # 1.5 degrees each
R_MIN, R_MAX = 0.05, 12.0                       # m, the ends of the log scale
LOG_SPAN = math.log(R_MAX / R_MIN)
SCAN_PREV_TICKS = 2                             # the older scan is 50 ms old
NEARER_SCALE = 1.0                              # m of "nearer than the map says" that saturates the channel
SCAN = ('now', 'valid', 'previous', 'map', 'nearer_than_map', 'map_present', 'floor')

# --- history ---------------------------------------------------------------------------------------------
HIST_STRIDE = 2                                 # ticks between samples
HIST_LEN = 60                                   # samples: 3 s
HIST_TICKS = HIST_STRIDE * (HIST_LEN - 1) + 1
# name -> scale; a missing signal is 0 there too. 'recorded' is 1 where the car was already running.
HISTORY = {'speed': 5.0, 'speed_cmd': 5.0, 'steer_cmd': 0.42, 'gyro_z': 3.0, 'acc_x': 9.81, 'acc_y': 9.81,
           'motor_current': 50.0, 'steer_measured': 0.42, 'pitch': 0.3, 'pitch_rate': 3.0, 'recorded': 1.0}

# --- scalars: name -> (group, scale, offset); the network sees (value - offset) / scale, clipped to +/-3 -------
NOW = {
    # always there
    'prev_steer': (None, 0.42, 0.0), 'prev_speed': (None, 5.0, 0.0),
    'v_cap': (None, 5.0, 0.0), 'steer_limit': (None, 0.42, 0.0),
    'cars_possible': (None, 1.0, 0.0),          # 0 in a time trial: nothing may assume another car exists
    # wheels, motor controller, battery
    'speed': ('wheel', 5.0, 0.0), 'fused_speed': ('fused', 5.0, 0.0),
    'motor_current': ('motor', 50.0, 0.0), 'input_current': ('motor', 20.0, 0.0), 'duty': ('motor', 1.0, 0.0),
    'motor_temp': ('motor_heat', 100.0, 0.0), 'controller_temp': ('motor_heat', 100.0, 0.0),
    'battery_v': ('battery', 2.0, 11.1),
    'steer_measured': ('steer_measured', 0.42, 0.0), 'servo_angle': ('servo', 0.42, 0.0),
    # both IMUs
    'vesc_gyro_z': ('vesc_imu', 3.0, 0.0), 'vesc_acc_x': ('vesc_imu', 9.81, 0.0), 'vesc_acc_y': ('vesc_imu', 9.81, 0.0),
    'bno_gyro_z': ('bno_imu', 3.0, 0.0), 'bno_acc_x': ('bno_imu', 9.81, 0.0), 'bno_acc_y': ('bno_imu', 9.81, 0.0),
    'bno_acc_z': ('bno_imu', 9.81, 9.81),
    'pitch': ('tilt', 0.3, 0.0), 'roll': ('tilt', 0.3, 0.0),
    'pitch_rate': ('tilt', 3.0, 0.0), 'roll_rate': ('tilt', 3.0, 0.0),
    # the venue tuner's numbers for today's floor
    'grip_left': ('grip', 5.0, 0.0), 'grip_right': ('grip', 5.0, 0.0), 'grip_brake': ('grip', 5.0, 0.0),
    'brake_delay': ('grip', 0.3, 0.0), 'steer_delay': ('grip', 0.1, 0.0),
    # localization and the race
    'pose_age': ('pose', 0.2, 0.0), 'pose_sigma': ('pose', 0.3, 0.0),
    'lap_sin': ('pose', 1.0, 0.0), 'lap_cos': ('pose', 1.0, 0.0),
    'place': ('race', 4.0, 0.0), 'gap_ahead_s': ('race', 5.0, 0.0), 'gap_behind_s': ('race', 5.0, 0.0),
    'depth_age': ('depth', 0.2, 0.0), 'colour_age': ('colour', 0.2, 0.0),
}
NOW_CLIP = 3.0
# Groups with a present flag, in the order of the flags at the end of `now`.
GROUPS = ('scan_previous', 'map_scan', 'line', 'practice', 'corner_points', 'cars', 'wheel', 'fused', 'motor', 'motor_heat', 'battery', 'steer_measured',
          'servo', 'vesc_imu', 'bno_imu', 'tilt', 'grip', 'pose', 'race', 'depth', 'colour')
N_NOW = len(NOW) + len(GROUPS)
NOW_INDEX = {name: i for i, name in enumerate(NOW)}
FLAG_INDEX = {g: len(NOW) + i for i, g in enumerate(GROUPS)}

# --- racing line -------------------------------------------------------------------------------------------
# Close together near the car, where the steering is decided, and far enough out to see a corner in time: a stop
# from 8 m/s takes about 13 m with the car's measured braking and delay.
LINE_POINTS = 24
LINE_AT = 0.3 * np.arange(1, LINE_POINTS + 1) + 0.0125 * np.arange(1, LINE_POINTS + 1) ** 2      # m: 0.31 to 14.4
LINE = {'x': 10.0, 'y': 10.0, 'speed': 5.0, 'curvature': 1.0, 'left': 2.0, 'right': 2.0, 'slope': 0.3, 'bank': 0.3,
        # From practice laps on this course (practice.py). `practised_go` runs from -1, brake, to +1, speed up, and
        # `practised_turn` is a curvature; both sit where the command has to be sent, ahead of the car's delays.
        'practised_speed': 5.0, 'practised_go': 1.0, 'practised_turn': 1.0}
COURSE_ROWS = 8                                 # the rows of LINE that come from the map and its line alone

# --- other cars, from any tracker, nearest first ---------------------------------------------------------------
CAR_SLOTS = 3
CARS = {'present': 1.0, 'x': 10.0, 'y': 10.0, 'vx': 5.0, 'vy': 5.0, 'heading_sin': 1.0, 'heading_cos': 1.0,
        'confidence': 1.0, 'age': 0.2}

DEPTH_ROWS, DEPTH_COLS = 12, 8
DEPTH_DIM = DEPTH_ROWS * DEPTH_COLS
COLOUR_DIM = 64

SHAPES = {'scan': (len(SCAN), N_BINS), 'history': (len(HISTORY), HIST_LEN), 'now': (N_NOW,),
          'line': (len(LINE), LINE_POINTS), 'cars': (CAR_SLOTS, len(CARS)), 'depth': (DEPTH_DIM,),
          'colour': (COLOUR_DIM,)}


class InputError(ValueError):
    """This tick's inputs cannot be trusted. The car stops."""


def bin_angles() -> np.ndarray:
    """The middle of each LiDAR bin, rad, right to left."""
    return -FOV / 2 + (np.arange(N_BINS) + 0.5) * FOV / N_BINS


def encode_range(r):
    """Metres to 0..1 on a log scale: 5 cm is 0, 12 m or more is 1."""
    return np.log(np.clip(r, R_MIN, R_MAX) / R_MIN) / LOG_SPAN


def bin_scan(ranges, angles, range_min: float, range_max: float):
    """(nearest valid range per bin in metres, R_MAX where none; 1 where the bin has a valid return)."""
    r = np.asarray(ranges, dtype=np.float64)
    a = np.asarray(angles, dtype=np.float64)
    if r.ndim != 1 or r.shape != a.shape or r.size < N_BINS:
        raise InputError(f'scan of {r.size} beams with {a.size} angles')
    with np.errstate(invalid='ignore'):
        good = np.isfinite(r) & (r > range_min) & (r < range_max)
    k = np.floor((a + FOV / 2) / FOV * N_BINS + 1e-9).astype(int)
    good &= (k >= 0) & (k < N_BINS)
    out = np.full(N_BINS, np.inf)
    np.minimum.at(out, k[good], r[good])
    seen = np.isfinite(out)
    return np.where(seen, np.minimum(out, R_MAX), R_MAX), seen.astype(np.float32)


@dataclass
class Signals:
    """One tick of everything the car knows. None, or a name left out of `scalars`, means missing."""
    ranges: np.ndarray                          # (N_BINS,) m, from bin_scan
    valid: np.ndarray                           # (N_BINS,) 0/1
    scalars: dict = field(default_factory=dict)  # names of NOW, SI units
    floor: np.ndarray | None = None             # (N_BINS,) 1 where tilt says the beam hits the floor
    map_ranges: np.ndarray | None = None        # (N_BINS,) m, what the map says the LiDAR should read
    line: np.ndarray | None = None              # (COURSE_ROWS, LINE_POINTS) in SI units
    practised_speed: np.ndarray | None = None   # (LINE_POINTS,) m/s
    corner_points: np.ndarray | None = None     # (2, LINE_POINTS): practised_go, practised_turn
    cars: list | None = None                    # dicts with the names of CARS; [] = a tracker ran and saw none
    depth: np.ndarray | None = None             # (DEPTH_DIM,) m
    colour: np.ndarray | None = None            # (COLOUR_DIM,)


class Memory:
    """The scans and signals kept between ticks."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.scans = []                         # newest last
        self.rows = np.zeros((len(HISTORY), HIST_TICKS), dtype=np.float32)   # newest last

    def push(self, ranges, row):
        self.scans = (self.scans + [ranges])[-(SCAN_PREV_TICKS + 1):]
        self.rows = np.roll(self.rows, -1, axis=1)
        self.rows[:, -1] = row


def _complete(scalars: dict, group: str) -> bool:
    return all(name in scalars and scalars[name] is not None for name, (g, _, _) in NOW.items() if g == group)


def scalar_groups(scalars: dict) -> dict:
    """{group: whether every one of its scalars is there}. A half-filled group counts as missing."""
    return {g: _complete(scalars, g) for g in {g for g, _, _ in NOW.values() if g}}


def build(memory: Memory, s: Signals) -> dict:
    """One tick's network inputs, float32, after adding this tick to `memory`."""
    for name in NOW:
        if NOW[name][0] is None and s.scalars.get(name) is None:
            raise InputError(f'{name} must always be given')
    have = scalar_groups(s.scalars)
    value = {}
    for name, (group, _, _) in NOW.items():
        value[name] = float(s.scalars[name]) if group is None or have[group] else None
        if value[name] is not None and not math.isfinite(value[name]):
            raise InputError(f'{name} is not finite')

    def signal(name):                            # 0 while missing
        if name in ('gyro_z', 'acc_x', 'acc_y'):  # the BNO085 first, the motor controller's own IMU if it is out
            for prefix in ('bno', 'vesc'):
                if value[f'{prefix}_{name}'] is not None:
                    return value[f'{prefix}_{name}']
            return 0.0
        return value[name] or 0.0
    # Commands are the last ones sent; 'prev_*' is the name they have among the scalars.
    row = [1.0 if n == 'recorded' else
           (value['prev_speed'] if n == 'speed_cmd' else value['prev_steer'] if n == 'steer_cmd' else signal(n)) / scale
           for n, scale in HISTORY.items()]
    memory.push(np.asarray(s.ranges, dtype=np.float64), np.clip(row, -NOW_CLIP, NOW_CLIP))

    flags = dict(have)
    scan = np.zeros(SHAPES['scan'], dtype=np.float32)
    scan[0] = encode_range(s.ranges)
    scan[1] = s.valid
    flags['scan_previous'] = len(memory.scans) > SCAN_PREV_TICKS
    if flags['scan_previous']:
        scan[2] = encode_range(memory.scans[0])
    flags['map_scan'] = s.map_ranges is not None
    if flags['map_scan']:
        scan[3] = encode_range(s.map_ranges)
        scan[4] = np.clip((s.map_ranges - s.ranges) / NEARER_SCALE, -1.0, 1.0) * s.valid
        scan[5] = 1.0
    if s.floor is not None:
        scan[6] = s.floor

    line = np.zeros(SHAPES['line'], dtype=np.float32)
    flags['line'] = s.line is not None
    flags['practice'] = flags['line'] and s.practised_speed is not None
    flags['corner_points'] = flags['practice'] and s.corner_points is not None
    if flags['line']:
        line[:COURSE_ROWS] = s.line
    if flags['practice']:
        line[COURSE_ROWS] = s.practised_speed
    if flags['corner_points']:
        line[COURSE_ROWS + 1:] = s.corner_points
    line = np.clip(line / np.array(list(LINE.values()), dtype=np.float32)[:, None], -NOW_CLIP, NOW_CLIP)
    cars = np.zeros(SHAPES['cars'], dtype=np.float32)
    flags['cars'] = s.cars is not None and value['cars_possible'] > 0.5
    if flags['cars']:
        for k, car in enumerate(sorted(s.cars, key=lambda c: math.hypot(c['x'], c['y']))[:CAR_SLOTS]):
            cars[k] = np.clip([car[n] / scale for n, scale in CARS.items()], -NOW_CLIP, NOW_CLIP)
    depth = np.zeros(DEPTH_DIM, dtype=np.float32)
    flags['depth'] = have['depth'] and s.depth is not None
    if flags['depth']:
        depth[:] = encode_range(np.asarray(s.depth, dtype=np.float64).reshape(DEPTH_DIM))
    colour = np.zeros(COLOUR_DIM, dtype=np.float32)
    flags['colour'] = have['colour'] and s.colour is not None
    if flags['colour']:
        colour[:] = np.asarray(s.colour, dtype=np.float32).reshape(COLOUR_DIM)

    now = np.zeros(N_NOW, dtype=np.float32)
    for i, (name, (group, scale, offset)) in enumerate(NOW.items()):
        if group is None or flags[group]:
            now[i] = min(max((value[name] - offset) / scale, -NOW_CLIP), NOW_CLIP)
    for g, i in FLAG_INDEX.items():
        now[i] = float(flags[g])
    out = {'scan': scan, 'history': memory.rows[:, ::HIST_STRIDE].copy(), 'now': now, 'line': line, 'cars': cars,
           'depth': depth, 'colour': colour}
    for name, block in out.items():
        if not np.all(np.isfinite(block)):
            raise InputError(f'{name} is not finite')
    return out
