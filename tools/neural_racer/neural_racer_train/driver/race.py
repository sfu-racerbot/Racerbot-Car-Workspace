"""Race Neural Racer against gap follow and the map racer in the club's own simulator, from identical starts.

This is the simulator the club tests everything else in (FidelityPlant), not the fast one the network trained in, and the
network runs through the exact code the car runs (neural_racer.driver.core). Every number comes from the plant's truth.

    python -m neural_racer_train.driver.race --model models/ID --settings .sim/venue2 --out runs/races.jsonl
    python -m neural_racer_train.driver.race --out runs/races.jsonl --table

Settings: the folder venue_compare.py makes, with the venue tuner's approved file and a racing line for each floor.
"""
import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np  # noqa: E402

from neural_racer_train import common  # noqa: E402

for _rel in ('tools/f1tenth_sim', 'tools/f1tenth_sim/course_suite'):
    if str(common.REPO / _rel) not in sys.path:
        sys.path.insert(0, str(common.REPO / _rel))

import tune_sim  # noqa: E402  (sets the simulator up)

import eval_gap  # noqa: E402
import ramp_trials  # noqa: E402
import run_validation as rv  # noqa: E402
import venue_compare  # noqa: E402
from neural_racer.driver import camera, core, floor, inputs  # noqa: E402
from neural_racer.driver.map_view import Line, MapView  # noqa: E402
from neural_racer.driver.network import Network  # noqa: E402
from racerbot_car import venue  # noqa: E402
from ramp_support import geometry  # noqa: E402
from ramp_support.tilt import TiltConfig, TiltEstimator  # noqa: E402
from sim_fidelity.depth import DepthCamera  # noqa: E402
from sim_fidelity.sensing import TiltImu  # noqa: E402
from sim_fidelity.terrain import Terrain, TerrainConfig  # noqa: E402

DT = 0.025
TRACKS = venue_compare.TRACKS
OWN = 'car1_course_2026_10_26'                  # the only club course car 1 can steer round
TRACKS_FOR = {'rb1': (OWN,), 'rb2': TRACKS}     # prepare.py adds made-up courses to both
UNSEEN = (OWN, 'car2_course_2026_11_11')        # never in training: car 1's own course, and race day
TIGHTEST = {'rb1': 0.72, 'rb2': 1.00}           # 1/m a made-up course's line may turn at
STEER_LIMIT = {'rb1': 0.33, 'rb2': 0.42}


def tracks_in(settings) -> list:
    """The courses prepare.py found a line for with this car; an older settings folder has the four club ones."""
    path = Path(settings) / 'tracks.json'
    return json.loads(path.read_text())['race'] if path.exists() else list(TRACKS)


def unseen(track: str) -> bool:
    return track in UNSEEN or track.startswith(('made_', 'ramp_'))


def _course(root: Path, track: str) -> str:
    made = root / 'courses' / track
    return str(made) if made.with_name(f'{track}_map.yaml').exists() else eval_gap.track_path(track)


class Neural:
    """The network through the car's own code. Options switch inputs off, to see what each is worth."""

    def __init__(self, weights, plant, car, run, line_dir, today, max_speed, *, time_trial=True, table=None, drop=(),
                 grip_error=0.0, guarded=True):
        cal = plant.calibration
        self.lr, self.drop, self.plant = cal.lr, set(drop), plant
        k = 1.0 + grip_error
        f = replace(today, left=today.left * k, right=today.right * k, brake=today.brake * k)
        self.grip = f.scalars()
        g = f.guard(max_speed=max_speed, steer_limit=STEER_LIMIT[car])
        if not guarded:
            g = replace(g, brake=30.0, max_lateral_accel=100.0, reserve=0.0, look=30.0)
        g = replace(g, laser_x=cal.lidar_offset_x, laser_z=floor.LASER_Z[car])
        view = MapView.from_yaml(run / 'map.yaml')
        line = Line.load(line_dir / 'raceline_profiled.csv', view, today.brake)
        self.imu, self.tilt = TiltImu(plant), TiltEstimator(TiltConfig(imu_x=cal.imu_offset_x))
        for k in range(8):                                              # standing still before the start
            self.tilt.update((k - 9) * DT, (0.0, 0.0, 9.81), (0.0, 0.0, 0.0), 0.0)
        self.eye = DepthCamera(plant) if car == 'rb2' and 'depth' not in self.drop else None
        self.camera = camera.Camera(cal.lidar_offset_x)
        self.driver = core.Driver(Network(weights), core.DriverConfig(g, time_trial=time_trial), view, line, table)
        self.angles = None
        self.held = {}
        self.ticks = self.stops = 0

    def command(self, ego, truth, others):
        x, y, _, v, yaw, w, _ = (float(q) for q in ego['std_state'][:7])
        if self.angles is None:
            self.angles = np.linspace(-math.radians(135), math.radians(135), len(ego['scan']))
        now = self.ticks * DT
        ax = ay = 0.0
        for t, acc, gyro in self.imu.samples(now):
            self.tilt.update(t, acc, gyro, v)
            ax, ay = acc[0], acc[1]
        seen = None
        if self.eye is not None:
            picture = self.eye.step(now)
            if picture is not None:
                self.camera.put(picture)
            self.camera.drove(now, v, w, DT)
            seen = self.camera.look(now)
        s = {'speed': v, 'fused_speed': v, 'vesc_gyro_z': w, 'vesc_acc_x': ax, 'vesc_acc_y': ay, 'servo_angle': self.driver.prev[0],
             'bno_gyro_z': w, 'bno_acc_x': ax, 'bno_acc_y': ay, 'bno_acc_z': 9.81, 'pitch': self.tilt.nose_up, 'roll': self.tilt.left_up,
             'pitch_rate': float(self.tilt.rates[0]), 'roll_rate': float(self.tilt.rates[1]), 'steer_measured': math.atan(0.36 * w / v) if v > 0.3 else 0.0, 'pose_age': 0.03, 'pose_sigma': 0.05,
             'lap_sin': 0.0, 'lap_cos': 0.0, **self.grip}
        s = {k: q for k, q in s.items() if k in inputs.NOW and inputs.NOW[k][0] not in self.drop}
        pose = None if 'map' in self.drop else (x - self.lr * math.cos(yaw), y - self.lr * math.sin(yaw), yaw)
        cars = [] if 'cars' in self.drop else None               # None: the driver finds them itself, as on the car
        d = self.driver.tick(ego['scan'], self.angles, s, pose, cars, DT, seen)
        self.ticks += 1
        self.stops += d.stop is not None
        self.held[d.held_by] = self.held.get(d.held_by, 0) + 1
        self.last = d
        return d.steering, d.speed


class GapFollow:
    def __init__(self, car, time_trial):
        from gap_mirror import GapController, node_params
        from gap_follow.launch_speed import time_trial_overrides
        # gap_follow_launch.py time_trial:=true
        extra = time_trial_overrides(car, venue.active_keys('gap_follow.yaml', car)) if time_trial else {}
        self.params = {**node_params(car_id=car), **extra}

        class Lidar:
            angle_min = float(-eval_gap.components_half_fov(car))
            angle_increment = float(eval_gap.components_increment(car))
            range_min = float(eval_gap.components_range_min(car))
        self.controller = GapController(self.params, Lidar())
        self.step = 0

    def command(self, ego, truth, others):
        s = ego['std_state']
        out = self.controller.command(ego['scan'], float(s[3]), self.step, horizontal_accel=0.0, lb_pressed=True,
                                      fused_speed=float(truth[3]), yaw_rate=float(s[5]),
                                      measured_steering=eval_gap.steering_from_yaw_rate(float(s[5]), float(s[3]),
                                                                                        self.params['wheelbase'], 0.3))
        self.step += 1
        return out


class MapRacer:
    """The car's own map racer law (delay_lqr) with its map-mode safety, tick for tick as run_validation.run_pure_solo."""

    def __init__(self, car, line_dir):
        rows = np.loadtxt(line_dir / 'raceline_profiled.csv', delimiter=',', skiprows=1)
        plan = rv.PathPlan(rows[:, :2], np.hypot(*(np.roll(rows[:, :2], -1, axis=0) - rows[:, :2]).T), rows[:, 2])
        self.car = car
        self.follower = rv.PathFollower(plan, law_name='delay_lqr', law_params=None, car_id=car)
        self.shaper = rv.CommandShaper(car)

    def command(self, ego, truth, others):
        applied = self.shaper.previous_steering
        steer, speed, _, _, error = self.follower.command(ego['std_state'], previous_steering=applied)
        steer, speed, held = rv.apply_map_safety(ego['scan'], steer, speed, car_id=self.car, applied_steering=applied)
        cap = {'avoid': 1.0}.get(held, self.shaper.max_speed)
        if held in ('escape', 'creep'):
            cap = min(cap, float(rv.PURE_PURSUIT_PARAMS['emergency_escape_speed']))
        if error > 1.0:
            speed = 0.0
        arc = rv.map_arc_braking_cap(ego['scan'], steer, applied, self.car) if held == 'none' else math.inf
        if arc < speed:
            speed, cap = arc, min(cap, arc)
        return self.shaper.command(steer, speed, cap, measured_speed=ego['std_state'][3])


class Aided:
    """A rival on a course with ramps, with what its launch's ramps:=true gives it: a scan without the floor, and a limit."""

    def __init__(self, me, plant, car, ramps, seed, on_map):
        mode = ('full' if on_map else 'camera') if car == 'rb2' else ('map' if on_map else 'tilt')
        self.me, self.support = me, ramp_trials.Support(mode, plant, ramps, seed)
        self.step = 0

    def command(self, ego, truth, others):
        state = self.support(self.step, ego)
        self.step += 1
        steer, speed = self.me.command({**ego, 'scan': state.ranges}, truth, others)
        return steer, min(speed, state.speed_limit)


def drive(job: dict, weights=None, table=None, session=None) -> dict:
    """One run. job: settings, driver, track, floor, scale, seed, laps, and options for Neural. The car under test is car 0;
    `rival` puts a slow map racer in front of it: 2.5 m, or just past the first ramp's top with `behind_ramp`.
    session: a practice session that watches the laps and moves the table and the top speed, as the car's node does."""
    car, laps = job.get('car', 'rb2'), job['laps']
    grip, sliding = venue_compare.FLOORS[job['floor']]
    root = Path(job['settings'])
    line_dir = root / 'lines' / job['floor'] / job['track']
    rival = job.get('rival')
    n = 1 if rival is None else 2
    cal = tune_sim.floor(car, grip, sliding)
    with venue_compare.settings_of(root / 'floors' / job['floor']):
        today = floor.for_car(car)
        run = root / 'raw' / job['track'] / 'run'
        marked = geometry.ramps_file(run / 'map.yaml')
        ramps = tuple(geometry.load_ramps(marked)) if marked.exists() else ()
        ground = Terrain(ramps, TerrainConfig(lidar_height=floor.LASER_Z[car], wall_height=job.get('wall_height', 0.30)))
        plant = ramp_trials.make_plant(_course(root, job['track']), ground, job['seed'], car, n, laps + 1, cal)
        rows = np.loadtxt(line_dir / 'raceline_profiled.csv', delimiter=',', skiprows=1)[:, :2]
        seg = np.hypot(*(np.roll(rows, -1, axis=0) - rows).T)
        length = seg.sum()
        start = int(len(rows) * ((0.37 * job['seed']) % 1.0))
        gap = 2.5
        if job.get('behind_ramp'):                                      # 3 m before the foot; the other car 0.6 m past the top
            r = ramps[0]
            u, v = r.local(rows[:, 0], rows[:, 1])
            on = np.flatnonzero((u > 0) & (u < 0.3) & (np.abs(v) < r.width / 2))
            start = int(on[0]) - int(3.0 / seg.mean())
            gap = 3.0 + r.up + r.top + 0.6
        poses = np.array([_pose(rows, seg, start, 0.0 if k == 0 else gap, cal.lr) for k in range(n)])
        obs, _ = plant.reset(poses)
        if job['scale'] != 1.0:
            plant.set_grip_scale(job['scale'])
        if job['driver'] == 'neural':
            me = Neural(weights, plant, car, run, line_dir, today, job.get('max_speed', 5.0),
                        time_trial=rival is None, table=table, **job.get('options', {}))
        elif job['driver'] == 'gap follow':
            me = GapFollow(car, rival is None)
        else:
            me = MapRacer(car, line_dir)
        if ramps and job['driver'] != 'neural':
            me = Aided(me, plant, car, ramps, job['seed'], job['driver'] == 'map racer')
        other = MapRacer(car, line_dir) if n == 2 else None
        total, last, marks, splits = 0.0, None, [], None
        clear, slide, contact, passed, top, brake_used = math.inf, 0.0, False, False, 0.0, 0.0
        s_other, last_other = gap, None
        for step in range(int(job.get('timeout', 90.0) / DT)):
            truth = [np.asarray(plant.truth(k), dtype=float) for k in range(n)]
            commands = [me.command(obs['agent_0'], truth[0], truth[1:])]
            if session is not None:
                d = me.last
                session.tick(step * DT, d.s, d.held_by, d.stop is not None)
                if session.speed != me.driver.cfg.guard.max_speed:
                    me.driver.with_speed(session.speed)
                if session.finished:
                    break
            if n == 2:
                steer, speed = other.command(obs['agent_1'], truth[1], truth[:1])
                commands.append((steer, speed * rival))
            obs, *_ = plant.step(commands)
            t = (step + 1) * DT
            now = np.asarray(plant.truth(0), dtype=float)
            s = _along(rows, seg, now, cal.lr)
            total += 0.0 if last is None else (s - last + length / 2) % length - length / 2
            last = s
            if n == 2:
                q = _along(rows, seg, plant.truth(1), cal.lr)
                s_other += 0.0 if last_other is None else (q - last_other + length / 2) % length - length / 2
                last_other = q
                passed = passed or total > s_other + 0.6
            gap = plant.chassis_map_clearance(0)
            clear = min(clear, gap if math.isfinite(gap) else math.inf)
            top = max(top, now[3])
            if now[3] > 0.8:
                slide = max(slide, abs(math.degrees(now[6])))
            if total >= (len(marks) + 1) * length:
                marks.append(t)
            if obs['agent_0']['collision']:
                contact = True
                break
            if len(marks) >= laps:
                break
        plant.close()
    lap_s = np.diff([0.0, *marks]).round(3).tolist()
    out = dict(laps=lap_s, contact=contact, clearance=round(clear, 3), slide_deg=round(slide, 1), top=round(top, 2),
               metres=round(total, 1), passed=passed, length=round(length, 2))
    if job['driver'] == 'neural':
        out.update(held={k: round(v / me.ticks, 4) for k, v in me.held.items()}, stops=me.stops)
    return out


def _pose(rows, seg, start, ahead, lr):
    s = np.concatenate([[0.0], np.cumsum(seg)])
    at = (s[start] + ahead) % s[-1]
    x, y = (np.interp(at, s, np.append(rows[:, k], rows[0, k])) for k in (0, 1))
    x2, y2 = (np.interp((at + 0.1) % s[-1], s, np.append(rows[:, k], rows[0, k])) for k in (0, 1))
    yaw = math.atan2(y2 - y, x2 - x)
    return [x + lr * math.cos(yaw), y + lr * math.sin(yaw), yaw]


def _along(rows, seg, truth, lr):
    x, y = truth[0] - lr * math.cos(truth[4]), truth[1] - lr * math.sin(truth[4])
    k = int(np.argmin((rows[:, 0] - x) ** 2 + (rows[:, 1] - y) ** 2))
    d = np.roll(rows, -1, axis=0)[k] - rows[k]
    return float(seg[:k].sum() + ((x - rows[k, 0]) * d[0] + (y - rows[k, 1]) * d[1]) / max(seg[k], 1e-9))


_WEIGHTS = {}


def _run(job):
    model = job.get('model')
    if model and model not in _WEIGHTS:
        with np.load(Path(model) / 'driver.npz') as z:
            _WEIGHTS[model] = {k: z[k] for k in z.files if k != 'card'}
    try:
        return job, drive(job, _WEIGHTS.get(model))
    except (FileNotFoundError, KeyError) as e:
        return job, {'error': f'{type(e).__name__}: {e}'}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', type=Path)
    ap.add_argument('--settings', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--drivers', default='neural,gap follow,map racer')
    ap.add_argument('--tracks', help='default: all that the settings have')
    ap.add_argument('--car', default='rb2')
    ap.add_argument('--floors', default='low_sliding,usual_sliding,grippy_sliding')
    ap.add_argument('--scales', default='0.85,1.0,1.15')
    ap.add_argument('--seeds', type=int, default=2)
    ap.add_argument('--laps', type=int, default=3)
    ap.add_argument('--max-speed', type=float, default=5.0)
    ap.add_argument('--rival', type=float, help='a map racer this share of its own speed, 2.5 m ahead')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--table', action='store_true')
    a = ap.parse_args(argv)
    if a.table:
        print(table(a.out))
        return 0
    names = a.tracks.split(',') if a.tracks else tracks_in(a.settings)
    jobs = [dict(car=a.car, settings=str(a.settings.resolve()), driver=d, track=t, floor=f, scale=float(k), seed=s, laps=a.laps,
                 rival=a.rival, max_speed=a.max_speed, model=str(a.model.resolve()) if d == 'neural' else None)
            for s in range(1, a.seeds + 1) for f in a.floors.split(',') for t in names for k in a.scales.split(',')
            for d in a.drivers.split(',')]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool, open(a.out, 'a') as log:
        for row in pool.map(_run, jobs):
            log.write(json.dumps(row, default=float) + '\n')
            log.flush()
    print(table(a.out))
    return 0


def table(path) -> str:
    """Each driver over the same starts: runs finished without a touch, and lap time where all of them finished."""
    rows = [json.loads(x) for x in open(path)]
    broken = [r for r in rows if 'error' in r[1]]
    cells = {}
    for job, r in rows:
        if 'error' not in r:
            cells.setdefault((job['track'], job['floor'], job['scale'], job['seed'], job['rival']), {})[job['driver']] = (job, r)
    names = sorted({d for c in cells.values() for d in c})
    good = lambda j, r: not r['contact'] and len(r['laps']) == j['laps']                     # noqa: E731
    lines = ['| Driver | Course | Runs finished with no touch | Touched | Flying lap where every driver finished | Closest to a wall |',
             '|---|---|---|---|---|---|']
    for d in names:
        for t in [*sorted({k[0] for k in cells}), 'all']:
            mine = [c[d] for k, c in cells.items() if d in c and t in (k[0], 'all')]
            shared = [c[d][1]['laps'][1:] for k, c in cells.items() if t in (k[0], 'all') and set(c) == set(names)
                      and all(good(*c[n]) for n in names)]
            lap = f'{np.mean(shared):.2f} s ({len(shared)} runs)' if shared else 'none'
            lines.append(f'| {d} | {t}{" (never trained on)" if t in UNSEEN else ""} | {sum(good(*m) for m in mine)}/{len(mine)} | '
                         f'{sum(m[1]["contact"] for m in mine)} | {lap} | {min((m[1]["clearance"] for m in mine), default=math.nan):.2f} m |')
    if broken:
        lines.append(f'\n{len(broken)} runs did not start: {broken[0][1]["error"]}')
    return '\n'.join(lines)


if __name__ == '__main__':
    sys.exit(main())
