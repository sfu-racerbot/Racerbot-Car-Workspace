#!/usr/bin/env python3
"""Every driver over simulated ramps, with and without the ramp support, and with a stopped car on the ramp.

    python3 tools/f1tenth_sim/ramp_trials.py --courses all --drivers gap,map --support off,camera
    python3 tools/f1tenth_sim/ramp_trials.py --stopped-car --drivers gap,map --support camera

A course is one of eval_gap's flat layouts with ramps laid across its straights. ``--support`` is what the drivers get:

    off       today's cars: the raw scan
    camera    ramp_support with the depth camera and the IMU's tilt (car 2)
    tilt      ramp_support with the tilt only: no camera (car 1), no map
    map       the marked ramps and the tilt, no camera (car 1 with a course map)
    full      camera, tilt and marked ramps

gap_follow and the Neural Racer never know where they are on a map, so ``map`` and ``full`` apply to the map racer only.
Drivers: gap (gap_follow's mirror), race (pure_pursuit racing: line, emergency tiers, and what the map does not explain is a
car), map (the same without looking for cars, time trial), fallback (pure_pursuit before a map arrives), neural (an exported model, --model). Everything is simulated: nothing here has been on a car.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gap  # noqa: E402  (bootstraps gym and the import paths)
import gymnasium as gym  # noqa: E402
from ramp_support.awareness import AwarenessConfig, RampAwareness  # noqa: E402
from ramp_support.geometry import Ramp  # noqa: E402
from ramp_support.tilt import TiltConfig, TiltEstimator  # noqa: E402
from ramp_support.zones import RampZones  # noqa: E402
from sim_fidelity import calibration_for_car  # noqa: E402
from sim_fidelity.depth import DepthCamera, DepthCameraConfig  # noqa: E402
from sim_fidelity.plant import PROFILES, FidelityPlant, env_components  # noqa: E402
from sim_fidelity.sensing import TiltImu  # noqa: E402
from sim_fidelity.terrain import Terrain, TerrainConfig  # noqa: E402

DT = eval_gap.CONTROL_DT
SUPPORT = ("off", "camera", "tilt", "map", "full")
LIDAR_HEIGHT = {"rb1": 0.14, "rb2": 0.11}     # m: car 1 tape, 2026-12-21; car 2 docs/hardware-reference.md

# asb_10000: 1.5 m corridor, start at (0, -5.5) heading +x, straights 12.6 m long and 8.6 m wide ways apart.
BOTTOM, TOP = (-5.5, 0.0), (5.5, math.pi)


def _across(straight, middle, up, top, down, height):
    """A ramp whose top is centred ``middle`` metres along a straight's x axis, climbed in driving direction."""
    y, yaw = straight
    foot = middle - math.cos(yaw) * (up + top / 2)
    return Ramp(x=foot, y=y, yaw=yaw, up=up, top=top, down=down, height=height, width=2.0)


def _slope(percent, height=0.18, top=0.6, middle=2.9, straight=BOTTOM):
    run = height / (percent / 100.0)
    return _across(straight, middle, run, top, run, height)


COURSES = {
    "flat": ("asb_10000", ()),
    "slope_8": ("asb_10000", (_slope(8),)),
    "slope_10": ("asb_10000", (_slope(10),)),
    "slope_15": ("asb_10000", (_slope(15),)),              # the test ramp: 1.2 m long, 18 cm high
    "slope_20": ("asb_10000", (_slope(20),)),
    "slope_25": ("asb_10000", (_slope(25),)),
    "peak_15": ("asb_10000", (_slope(15, top=0.0),)),
    "low_15": ("asb_10000", (_slope(15, height=0.10),)),   # lower than the LiDAR
    "bridge_15": ("asb_10000", (_slope(15, height=0.30, top=1.5, middle=2.4),)),
    "steep_up": ("asb_10000", (_across(BOTTOM, 2.9, 0.9, 0.6, 2.4, 0.18),)),
    "steep_down": ("asb_10000", (_across(BOTTOM, 2.9, 2.4, 0.6, 0.9, 0.18),)),
    "before_corner": ("asb_10000", (_slope(15, middle=4.3),)),     # the foot 1 m before the corner
    "two_ramps": ("asb_10000", (_slope(15), _slope(10, straight=TOP, middle=-1.0))),
}
RAMP_COURSES = tuple(name for name in COURSES if name != "flat")


def make_plant(track, terrain, seed, car_id=None, cars=1, max_laps=99, calibration=None):
    calibration = calibration or calibration_for_car(car_id)
    profile = PROFILES[eval_gap.DEFAULT_PROFILE]
    parts = env_components(profile, calibration)
    config = eval_gap.EnvConfig(
        seed=seed, map_name=eval_gap.track_path(track), params=parts["params"], num_agents=cars,
        control_config=parts["control_config"],
        simulation_config=eval_gap.SimulationConfig(
            timestep=DT, integrator_timestep=eval_gap.INTEGRATOR_DT, integrator=eval_gap.IntegratorType.RK4,
            dynamics_model=eval_gap.DynamicModel.ST, max_laps=max_laps),
        observation_config=eval_gap.ObservationConfig(type=eval_gap.ObservationType.DIRECT),
        lidar_config=parts["lidar_config"], collision_check=parts["collision_check"], render_enabled=False)
    env = gym.make("f1tenth_gym:f1tenth-v0", config=config, render_mode=None)
    return FidelityPlant(env, profile, cars, seed, DT, calibration, terrain=terrain)


class Support:
    """What ramp_support's node does on the car, on a simulated one: sensors in, a scan and limits out."""

    def __init__(self, mode, plant, ramps, seed, camera=DepthCameraConfig(), blind=None, stale_camera=False):
        self.mode, self.plant = mode, plant
        self.sees, self.maps = mode in ("camera", "full"), mode in ("map", "full")
        cal = plant.calibration
        overrides = {} if self.sees or stale_camera else {"unconfirmed_speed": 1.0 if blind is None else blind}
        self.config = AwarenessConfig(lidar_x=cal.lidar_offset_x, lidar_height=plant.terrain.config.lidar_height,
                                      wheelbase=cal.physical_wheelbase, has_depth_camera=self.sees or stale_camera,
                                      wall_height=plant.terrain.config.wall_height, **overrides)
        self.awareness = RampAwareness(self.config, RampZones(ramps) if self.maps else None)
        self.camera = DepthCamera(plant, camera, seed=seed) if self.sees and not stale_camera else None
        self.imu = TiltImu(plant, seed=seed)
        self.tilt = TiltEstimator(TiltConfig(imu_x=cal.imu_offset_x))
        for k in range(8):      # the car stands still before a run
            self.tilt.update((k - 9) * DT, (0.0, 0.0, 9.81), (0.0, 0.0, 0.0), 0.0)
        lidar = plant.env.unwrapped.sim.scan_sims[0]
        self.angles = lidar.angle_min + np.arange(lidar.num_beams) * lidar.get_increment()
        self.state = None

    def __call__(self, step, agent):
        now = step * DT
        state = np.asarray(agent["std_state"], dtype=float)
        for t, acc, gyro in self.imu.samples(now):
            self.tilt.update(t, acc, gyro, float(state[3]))
        if self.camera is not None:
            picture = self.camera.step(now)
            if picture is not None:
                self.awareness.on_depth(picture)
        pose = None
        if self.maps:
            lr = float(self.plant.params.lr)
            pose = (now, state[0] - lr * math.cos(state[4]), state[1] - lr * math.sin(state[4]), state[4])
        self.state = self.awareness.process(now, agent["scan"], self.angles, float(state[3]), float(state[5]),
                                            tilt=(now, self.tilt.nose_up), pose=pose)
        return self.state


# --- the drivers, each: command(agent, truth, step, ramp state or None) -> (steering, speed) ---------------------


class Gap:
    def __init__(self, plant, car_id, **overrides):
        self.params = {**eval_gap.node_params(car_id=car_id), **overrides}

        class lidar:
            angle_min = float(-eval_gap.components_half_fov(car_id))
            angle_increment = float(eval_gap.components_increment(car_id))
            range_min = float(eval_gap.components_range_min(car_id))
        self.c = eval_gap.GapController(self.params, lidar)
        self.decel = self.params["max_braking_decel"]

    def command(self, agent, truth, step, ramp):
        scan, state = agent["scan"], np.asarray(agent["std_state"], dtype=float)
        if ramp is not None:
            scan = ramp.ranges
            self.c.p["max_braking_decel"] = max(self.decel - ramp.decel_loss, 0.5)
        steering, speed = self.c.command(
            scan, float(state[3]), step, horizontal_accel=0.0, lb_pressed=True, fused_speed=float(truth[3]),
            yaw_rate=float(state[5]), measured_steering=eval_gap.steering_from_yaw_rate(
                float(state[5]), float(state[3]), self.params["wheelbase"], 0.3))
        if ramp is not None and speed > ramp.speed_limit:
            speed = ramp.speed_limit
            self.c.last_commanded_speed = speed
        return steering, speed


class MapRacer:
    def __init__(self, plant, car_id, safety="map", reverse=False):
        import run_validation as rv
        self.rv, self.safety, self.car_id = rv, safety, car_id
        rv.select_profile(rv.PROFILE.name, car_id)
        # A plan each car keeps on the flat course: car 1 brakes late (its speed loop's dead band) and corners less.
        top, corner, brake = (3.5, 2.0, 3.0) if car_id == "rb2" else (2.0, 1.0, 1.0)
        line = plant.env.unwrapped.track.raceline
        xy = np.column_stack((line.xs, line.ys)).astype(float)
        if reverse:
            xy = xy[::-1]
        lengths = rv.racing_math.compute_segment_lengths(xy, closed=True)
        speed = rv.racing_math.compute_velocity_profile(
            lengths, rv.racing_math.estimate_path_curvature(xy, closed=True), v_max=top, v_min=0.5, a_lat_max=corner,
            a_accel_max=3.0, a_brake_max=brake, closed=True, smoothing_passes=8, friction_ellipse=True)
        self.plan = rv.PathPlan(xy=xy, seg_len=lengths, speed=speed)
        self.follower = rv.PathFollower(self.plan, car_id=car_id)
        self.shaper = rv.CommandShaper(car_id)
        self.decel = float(rv.PURE_PURSUIT_PARAMS["arc_braking_decel"])
        self.plant, self.opponent_seen = plant, -99

    def command(self, agent, truth, step, ramp):
        rv = self.rv
        scan = agent["scan"] if ramp is None else ramp.ranges
        if ramp is not None:
            rv.PURE_PURSUIT_PARAMS["arc_braking_decel"] = max(self.decel - ramp.decel_loss, 0.5)
        steering, speed, _n, _t, error = self.follower.command(agent["std_state"],
                                                               previous_steering=self.shaper.previous_steering)
        cap, limit = math.inf, self.shaper.max_speed
        if self.safety in ("map", "race"):
            applied = self.shaper.previous_steering
            steering, speed, result = rv.apply_map_safety(scan, steering, speed, car_id=self.car_id, applied_steering=applied)
            if result == "none":
                cap = rv.map_arc_braking_cap(scan, steering, applied, self.car_id)
            else:
                limit = min(limit, float(rv.PURE_PURSUIT_PARAMS["emergency_escape_speed"]))
            if self.safety == "race" and result == "none":
                steering, speed, extra = self._unexplained(scan, steering, speed, step)
                cap = min(cap, extra)
        else:
            steering, speed, result = rv.apply_fallback_safety(scan, steering, speed, car_id=self.car_id)
            if result == "avoid":
                limit = 1.0
        if error > 1.0:
            speed = 0.0
        if ramp is not None:
            cap = min(cap, ramp.speed_limit)
        if cap < speed:
            speed, limit = cap, min(limit, cap)
        return self.shaper.command(steering, speed, limit, measured_speed=agent["std_state"][3])


    def _unexplained(self, scan, steering, speed, step):
        """pure_pursuit_node with a map: returns the map does not explain are a car. Follow it at a distance it can stop in
        (enable_opponent_following), or, when they do not look like one, steer for the best gap at 1 m/s inside 1.5 m."""
        rv, p = self.rv, self.rv.PURE_PURSUIT_PARAMS
        lidar, k = rv._lidar(), 4
        some, expected = np.asarray(scan, dtype=float)[::k], self.plant.expected_scan(0)[::k]
        found = rv.racing_math.detect_dynamic_cluster(
            some, expected, lidar.angle_min, lidar.angle_increment * k, margin=0.4, min_width=0.15, max_width=0.70,
            max_engagement_range=5.0, range_min=lidar.range_min, cluster_gap_threshold=0.3)
        if found is not None and abs(found[3]) <= math.radians(30.0):
            self.opponent_seen = step
        dynamic = rv.racing_math.dynamic_beam_mask(some, expected, margin=0.4, range_min=lidar.range_min)
        angles = lidar.angle_min + np.arange(some.size) * lidar.angle_increment * k
        dynamic &= np.abs(angles) <= math.radians(30.0)
        closest = float(some[dynamic].min()) if dynamic.any() else math.inf
        if step - self.opponent_seen < 3.0 / DT and math.isfinite(closest) and p["enable_opponent_following"]:
            from pure_pursuit import following
            cal = self.plant.calibration
            front = (cal.body_length + cal.physical_wheelbase) / 2
            return steering, speed, following.speed_ceiling(
                closest + cal.lidar_offset_x - front, 0.0, 0.0, brake=p["following_brake"], delay=p["following_response_sec"],
                reserve=p["following_reserve"], speed_uncertainty=p["following_speed_uncertainty"],
                stop_speed=p["following_stop_speed"])
        if closest >= float(p["avoidance_trigger_distance"]):
            return steering, speed, math.inf
        steering, speed, _ = rv.apply_fallback_safety(scan, steering, speed, dynamic_ranges=some[dynamic],
                                                      dynamic_angles=angles[dynamic], car_id=self.car_id)
        return steering, speed, 1.0


class Neural:
    def __init__(self, plant, car_id, model, v_cap=2.5):
        sys.path[:0] = [str(eval_gap.ROOT / "src" / "neural_racer"), str(eval_gap.ROOT / "tools" / "neural_racer")]
        import yaml
        from neural_racer_train import referee
        weights = dict(np.load(Path(model) / "weights.npz"))
        self.d = referee.NeuralDriver(weights, yaml.safe_load((Path(model) / "model_card.yaml").read_text()), v_cap=v_cap)
        self.base = self.d.wrapper.cfg

    def command(self, agent, truth, step, ramp):
        if ramp is None:
            return self.d.command(agent, truth, step)
        w = self.d.wrapper
        w.cfg = replace(self.base, max_speed=min(self.base.max_speed, max(ramp.speed_limit, 0.0)),
                        max_braking_decel=max(self.base.max_braking_decel - ramp.decel_loss, 0.5))
        return self.d.command({**agent, "scan": ramp.ranges}, truth, step)


def driver(name, plant, car_id, model=None, reverse=False):
    if name == "gap":
        return Gap(plant, car_id)
    if name in ("race", "map", "fallback"):
        return MapRacer(plant, car_id, safety=name, reverse=reverse)
    if name == "neural":
        return Neural(plant, car_id, model)
    raise ValueError(f"unknown driver {name!r}")


# --- the trials ------------------------------------------------------------------------------------------------------


def terrain_for(ramps, car_id, **config):
    return Terrain(ramps, TerrainConfig(**{"lidar_height": LIDAR_HEIGHT[car_id], **config}))


def lap_trial(course, name, support, seed, car_id, laps=2, reverse=False, timeout=90.0, model=None, camera=None, config=None,
              trace=None):
    """``laps`` laps of a course. Reports laps driven, contact, and what happened from 3 m before a ramp to 1 m past it."""
    track, ramps = COURSES[course] if isinstance(course, str) else course
    os.environ["RACERBOT_CAR"] = car_id
    plant = make_plant(track, terrain_for(ramps, car_id, **(config or {})), seed, car_id)
    line = plant.env.unwrapped.track.raceline
    start = np.array([[line.xs[0], line.ys[0], line.yaws[0] + (math.pi if reverse else 0.0)]], dtype=float)
    obs, _ = plant.reset(start)
    aid = None if support == "off" else Support(support, plant, ramps, seed, camera or DepthCameraConfig())
    drive = driver(name, plant, car_id, model, reverse)
    marks, slow, near_s, stopped_s, peak, worst = [], math.inf, 0.0, 0.0, 0.0, math.inf
    s_max = plant.env.unwrapped.track.centerline.spline.s_frame_max
    rows = [] if trace is not None else None
    for step in range(int(timeout / DT)):
        agent, truth = obs["agent_0"], plant.truth(0)
        ramp = aid(step, agent) if aid else None
        steering, speed = drive.command(agent, truth, step, ramp)
        near = any(-3.0 <= float(r.local(truth[0], truth[1])[0]) <= r.length + 3.0
                   and abs(float(r.local(truth[0], truth[1])[1])) <= r.width / 2 for r in ramps)
        if near and step > 40:
            near_s += DT
            slow = min(slow, float(truth[3]))
            stopped_s += DT * (truth[3] < 0.1)
            peak = max(peak, float(truth[3]))
        if rows is not None:
            car = plant.terrain_cars[0]
            rows.append((step * DT, *truth[:5], speed, steering, car.nose_up, car.load[0], car.load[1],
                         ramp.speed_limit if ramp else math.inf, int((ramp.kind > 0).sum()) if ramp else 0,
                         ramp.nose_up if ramp else 0.0, float(np.nanmin(agent["scan"][500:581])),
                         float(np.nanmin(ramp.ranges[500:581])) if ramp else math.nan))
        obs, _r, _d, _t, info = plant.step([(steering, speed)])
        done = abs(float(plant.env.unwrapped.cumulative_s[0])) / s_max
        worst = min(worst, plant.chassis_map_clearance(0))
        while done >= len(marks) + 1:
            marks.append((step + 1) * DT)
        if obs["agent_0"]["collision"] or len(marks) >= laps:
            break
    report = plant.report()
    plant.close()
    if rows is not None:
        trace.extend(rows)
    hit = bool(obs["agent_0"]["collision"])
    return {"course": course if isinstance(course, str) else "custom", "driver": name, "support": support, "seed": seed,
            "car": car_id, "reverse": reverse, "laps": round(done, 2), "finished": len(marks) >= laps and not hit,
            "contact": hit, "lap_s": round(marks[-1] - marks[-2], 2) if len(marks) > 1 else None,
            "slowest_near_ramp": None if slow == math.inf else round(slow, 2), "near_ramp_s": round(near_s / max(done, 1e-3), 2),
            "stopped_s": round(stopped_s, 2), "airborne_s": report["airborne_s"], "clearance_m": round(worst, 3)}


def stopped_car_trial(course, name, support, seed, car_id, at, offset=0.0, reverse=False, timeout=12.0, model=None,
                      camera=None, blind=None, start_back=3.5, speed=2.0, level=False, trace=None):
    """Drive at a car standing still ``at`` metres along the ramp (0 = the foot it is climbed from), ``offset`` to the left.
    Passes if the two never touch. ``level``: the same places with the ramp taken away, what the driver does on the flat."""
    track, ramps = COURSES[course]
    os.environ["RACERBOT_CAR"] = car_id
    r = ramps[0]
    yaw = r.yaw + (math.pi if reverse else 0.0)
    along = lambda u: (r.length - u if reverse else u)      # noqa: E731
    place = lambda u, v: (r.x + along(u) * math.cos(r.yaw) - v * math.sin(r.yaw),      # noqa: E731
                          r.y + along(u) * math.sin(r.yaw) + v * math.cos(r.yaw), yaw)
    plant = make_plant(track, terrain_for(() if level else ramps, car_id), seed, car_id, cars=2)
    obs, _ = plant.reset(np.array([place(-start_back, 0.0), place(at, offset)], dtype=float), speeds=[speed, 0.0])
    aid = None if support == "off" else Support(support, plant, ramps, seed, camera or DepthCameraConfig(), blind=blind)
    drive = driver(name, plant, car_id, model, reverse)
    touch_speed, nearest = None, math.inf
    for step in range(int(timeout / DT)):
        agent, truth = obs["agent_0"], plant.truth(0)
        ramp = aid(step, agent) if aid else None
        steering, command = drive.command(agent, truth, step, ramp)
        if trace is not None:
            other = plant.truth(1)
            trace.append((step * DT, math.hypot(truth[0] - other[0], truth[1] - other[1]) - plant.calibration.body_length, truth[3],
                          command, steering, math.degrees(plant.terrain_cars[0].nose_up),
                          float(np.min(agent["scan"][510:571])), float(np.min(ramp.ranges[510:571])) if ramp else math.nan,
                          ramp.speed_limit if ramp else math.inf, int(np.bincount(ramp.kind[510:571], minlength=5).argmax()) if ramp else -1,
                          int((plant.scan_hits[0][510:571] == 3).sum())))
        before = float(truth[3])
        obs, *_ = plant.step([(steering, command), (0.0, 0.0)])
        a, b = plant.truth(0), plant.truth(1)
        nearest = min(nearest, math.hypot(a[0] - b[0], a[1] - b[1]) - plant.calibration.body_length)
        if plant._chassis_contact():
            touch_speed = before
            break
        if obs["agent_0"]["collision"]:
            break
    moved = math.hypot(*(plant.truth(0)[:2] - np.array(place(-start_back, 0.0))[:2]))
    plant.close()
    return {"course": course, "driver": name, "support": support, "seed": seed, "car": car_id, "reverse": reverse, "at": at,
            "offset": offset, "touched": touch_speed is not None, "touch_speed": touch_speed, "wall": bool(
                obs["agent_0"]["collision"]) and touch_speed is None, "gap_m": round(nearest, 2), "drove_m": round(moved, 2)}


def _call(job):
    kind, args, kwargs = job
    return (lap_trial if kind == "lap" else stopped_car_trial)(*args, **kwargs)


def run_jobs(jobs, workers):
    if workers <= 1:
        return [_call(j) for j in jobs]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(_call, jobs, chunksize=1))


def allowed(name, support):
    return support in ("off", "camera", "tilt") or name in ("race", "map", "fallback")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--courses", default="all", help="'all', or names: " + ", ".join(COURSES))
    ap.add_argument("--drivers", default="gap,map")
    ap.add_argument("--support", default="off,camera", help=", ".join(SUPPORT))
    ap.add_argument("--cars", default="rb2")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--laps", type=int, default=2)
    ap.add_argument("--reverse", action="store_true", help="drive the courses the other way round")
    ap.add_argument("--stopped-car", action="store_true", help="a car standing on the ramp instead of laps")
    ap.add_argument("--model", help="exported Neural Racer model folder")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--output")
    args = ap.parse_args(argv)
    courses = list(COURSES) if args.courses == "all" else args.courses.split(",")
    for track in {COURSES[c][0] for c in courses}:
        eval_gap.track_path(track)
    jobs = []
    for car in args.cars.split(","):
        for name in args.drivers.split(","):
            for mode in args.support.split(","):
                if not allowed(name, mode):
                    continue
                for course in courses:
                    for k in range(args.seeds):
                        if args.stopped_car:
                            if not COURSES[course][1]:
                                continue
                            length = COURSES[course][1][0].length
                            for share in (0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.05):
                                jobs.append(("stop", (course, name, mode, 100 + k, car, round(share * length, 2)),
                                             {"model": args.model, "offset": 0.0 if k % 2 == 0 else 0.15}))
                        else:
                            jobs.append(("lap", (course, name, mode, 100 + k, car),
                                         {"laps": args.laps, "reverse": args.reverse, "model": args.model}))
    results = run_jobs(jobs, args.workers)
    groups = {}
    for r in results:
        groups.setdefault((r["car"], r["driver"], r["support"], r["course"]), []).append(r)
    for key, rows in groups.items():
        if args.stopped_car:
            print(f"{' '.join(key):42s} touched {sum(r['touched'] for r in rows)}/{len(rows)} wall {sum(r['wall'] for r in rows)} "
                  f"speeds {[round(r['touch_speed'], 2) for r in rows if r['touched']]} at {[r['at'] for r in rows if r['touched']]}")
        else:
            laps = [r["lap_s"] for r in rows if r["lap_s"]]
            print(f"{' '.join(key):42s} finished {sum(r['finished'] for r in rows)}/{len(rows)} contact {sum(r['contact'] for r in rows)} "
                  f"lap {np.mean(laps) if laps else float('nan'):6.2f} slowest {min((r['slowest_near_ramp'] or 9) for r in rows):.2f} "
                  f"stopped {np.mean([r['stopped_s'] for r in rows]):.1f}s air {np.mean([r['airborne_s'] for r in rows]):.2f}s laps {[r['laps'] for r in rows]}")
    if args.output:
        Path(args.output).write_text(json.dumps(results, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
