"""The fidelity layer that sits between the controllers and the gym.

Everything the audit found wrong with the simulated vehicle is either a
parameter (fixed in :mod:`sim_fidelity.calibration`) or something that has to
happen on the way in or out of ``env.step()``. This module is that path.

Per control tick, for each agent:

1. the controller's steering and speed commands are held for the transport
   lag between publishing a command and the VESC acting on it (R7);
2. the steering angle is clamped to the friction circle at the current speed
   and braking effort (R4, F2/F4);
3. a proportional servo turns the clamped angle into a steering velocity,
   replacing upstream's bang-bang actuator (R3, F6);
4. the plant steps;
5. pose, speed and scan are degraded before the controllers see them (R5,
   F7/F8/F9), while ground truth is kept aside for the metrics -- otherwise
   sensor noise would corrupt the measurement of its own effect.

Profiles let a run pick how much of this to apply. ``legacy`` reproduces the
original harness exactly, so ``docs/f1tenth-sim-results.json`` stays
reproducible; ``car`` is the honest configuration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .actuation import SteeringServo, TransportDelay, speed_loop_accel
from .calibration import CarCalibration, calibration_for_car
from .grip import GripEnvelope, ProgressiveGrip, longitudinal_accel
from .sensing import OdomSensor, PoseSensor, ScanSensor


@dataclass(frozen=True)
class FidelityProfile:
    """Which fidelity fixes a run applies.

    Attributes:
        name: profile name, recorded in the results.
        calibrated_vehicle: use this car's parameters instead of gym stock.
        real_beam_count: 1081 beams, matching the Hokuyo UST-10LX.
        servo_model: proportional steering servo instead of bang-bang.
        transport_delay: model command lag to the actuator.
        grip_envelope: enforce a friction circle.
        sensor_error: degrade pose, speed and scan.
        body_collisions: detect agent contact by real-chassis overlap, all
            round the car, instead of only where the LiDAR can see -- and
            switch off gym's own collision *response*, which rotates a car
            it thinks has collided to heading 0 (see FidelityPlant).
        speed_loop_model: drive speed with this car's measured, asymmetric
            speed loop (CarCalibration.speed_loop_*) instead of gym's
            ``pid_accl``, which brakes four times harder than it accelerates.
        exact_lidar: cast beams to the walls exactly, at their exact angles,
            and test every beam against other cars (exact_lidar.py). Walls are
            the cell edges moved by the map's measured ``lidar_wall_offset_m``
            (maps/catalog.yaml)
            (0 on a map without one). Gym's own caster reads walls half a cell
            past the edge whatever the map, and can miss a car whose outline
            crosses the ends of the field of view.
        contact_stop: a move that would put a real chassis into a wall or
            another car is undone and the car stopped there, so it cannot
            drive through (``_stop_contacts``). Needs ``body_collisions``.
            Off in every profile here, where a run is judged on its first
            contact and some checks measure the dynamics on a hard turn that
            crosses a wall; racerbot_sim's bridge turns it on, since a whole
            stack keeps running after a contact.
    """

    name: str
    calibrated_vehicle: bool
    real_beam_count: bool
    servo_model: bool
    transport_delay: bool
    grip_envelope: bool
    sensor_error: bool
    body_collisions: bool
    speed_loop_model: bool = False
    exact_lidar: bool = False
    contact_stop: bool = False


PROFILES: dict[str, FidelityProfile] = {
    # Bit-for-bit the harness as it was before the fidelity work. Keep this
    # working: it is what the checked-in results were produced with.
    "legacy": FidelityProfile(
        name="legacy",
        calibrated_vehicle=False,
        real_beam_count=False,
        servo_model=False,
        transport_delay=False,
        grip_envelope=False,
        sensor_error=False,
        body_collisions=False,
    ),
    # Everything that is a property of the vehicle, with perfect sensing.
    # Useful for telling a physics regression apart from a sensing one.
    "plant": FidelityProfile(
        name="plant",
        calibrated_vehicle=True,
        real_beam_count=True,
        servo_model=True,
        transport_delay=True,
        grip_envelope=True,
        sensor_error=False,
        body_collisions=True,
        speed_loop_model=True,
        exact_lidar=True,
    ),
    # This car, as closely as the harness can represent it.
    "car": FidelityProfile(
        name="car",
        calibrated_vehicle=True,
        real_beam_count=True,
        servo_model=True,
        transport_delay=True,
        grip_envelope=True,
        sensor_error=True,
        body_collisions=True,
        speed_loop_model=True,
        exact_lidar=True,
    ),
}

DEFAULT_PROFILE = "car"


def lidar_mount_x(profile: FidelityProfile, calibration: CarCalibration, params) -> float:
    """The scanner's forward offset in gym's state frame.

    ``calibration.lidar_offset_x`` is measured from the rear axle (``base_link``), but gym's
    single-track state, which ``base_link_to_lidar_tf`` is applied to, is the centre of gravity, lr
    ahead of the rear axle (simulator._build_scan_cache: "Leave LiDAR in the state frame"). Applied
    as-is, the scan was cast from lr too far forward. Every caller here uses DynamicModel.ST. The
    legacy profile keeps its old geometry, bit for bit.
    """
    if not profile.calibrated_vehicle:
        return calibration.lidar_offset_x
    return calibration.lidar_offset_x - float(params.lr)


def state_poses_from_base_link(poses, lr: float) -> np.ndarray:
    """Recorded (x, y, yaw) poses of base_link, the rear axle, as gym's ST reset poses (the centre of
    gravity, lr ahead along the heading). SLAM and the particle filter report base_link; reset() and
    truth() are gym's CoG."""
    poses = np.array(poses, dtype=float, ndmin=2)
    out = poses.copy()
    out[:, 0] += lr * np.cos(poses[:, 2])
    out[:, 1] += lr * np.sin(poses[:, 2])
    return out


def env_components(
    profile: FidelityProfile,
    calibration: CarCalibration | None = None,
    *,
    legacy_beams: int = 819,
    legacy_wheelbase: float = 0.36,
    car_id: str | None = None,
):
    """Build the gym config pieces this profile needs.

    Returns a dict with ``params``, ``control_config``, ``lidar_config`` and
    ``collision_check``, ready to drop into an ``EnvConfig``.
    """
    calibration = calibration or calibration_for_car(car_id)
    from f1tenth_gym.envs.action import SteerActionType
    from f1tenth_gym.envs.collision_models import CollisionCheckMode
    from f1tenth_gym.envs.dynamic_models import F1TENTH_VEHICLE_PARAMETERS
    from f1tenth_gym.envs.env_config import ControlConfig
    from f1tenth_gym.envs.lidar import LiDARConfig

    if profile.calibrated_vehicle:
        params = calibration.vehicle_parameters(F1TENTH_VEHICLE_PARAMETERS)
    else:
        # The original harness forced the centre of gravity to the wheelbase
        # midpoint, discarding the stock 48/52 split along with the stock
        # wheelbase it belonged to.
        params = F1TENTH_VEHICLE_PARAMETERS.with_updates(
            lf=legacy_wheelbase / 2.0,
            lr=legacy_wheelbase / 2.0,
            width=calibration.width,
            length=calibration.length,
            collision_body_center_x=legacy_wheelbase / 2.0,
        )

    beams = calibration.lidar_beams if profile.real_beam_count else legacy_beams
    half_fov = calibration.lidar_fov / 2.0
    lidar_config = LiDARConfig(
        enabled=True,
        num_beams=beams,
        angle_min=-half_fov,
        angle_max=half_fov,
        range_min=0.05,
        range_max=calibration.lidar_range_max,
        noise_std=calibration.lidar_noise_std,
        base_link_to_lidar_tf=(lidar_mount_x(profile, calibration, params), 0.0, 0.0),
    )

    if profile.servo_model:
        # The actuator model lives in actuation.py, so the plant is handed a
        # steering velocity directly and upstream's pid_steer is bypassed.
        # Transport lag is applied to the command, ahead of the servo, rather
        # than to the servo's output as steer_delay_steps would.
        control_config = ControlConfig(
            steering_mode=SteerActionType.STEERING_SPEED,
            steer_delay_steps=0,
        )
    else:
        control_config = ControlConfig(steer_delay_steps=1)

    return {
        "params": params,
        "control_config": control_config,
        "lidar_config": lidar_config,
        # Deliberately always LIDAR_SCAN. Gym's BOUNDING_BOX mode does check
        # agent contact all round the car -- which is the F10 gap -- but it
        # does so with vehicle_params.width/length, the padded safety
        # envelope. Applied to both cars that double-counts the padding and
        # flags contact with 7 mm of real air still between the chassis,
        # measured during an overtake on this track. FidelityPlant runs the
        # same overlap test against the real chassis instead.
        "collision_check": CollisionCheckMode.LIDAR_SCAN,
    }


class FidelityPlant:
    """Wraps a gym env so the controllers meet this car instead of gym's.

    It also supplies the collision detection, because upstream's does not
    work in this harness's geometry. ``check_ttc_jit`` compares each beam
    against ``side_distances``, the distance from the LiDAR to the car's own
    outline -- but that array is computed by intersecting each ray with the
    collision rectangle *from the LiDAR's position inside it*. The LiDAR was
    believed to sit 0.33 m forward of base_link while the 0.58 m collision box
    is centred there, spanning only +/-0.29 m -- so the sensor was outside its
    own collision body, no intersection was found, and the helper returned 0.0
    for every beam. The test then degenerates to "is any beam below 0.005 m",
    which ``ScanSimulator2D.scan`` makes impossible by clipping every range
    to ``range_min`` = 0.05 m.

    Measured: a car driven straight into the Spielberg barrier travelled
    35.5 m through it, reaching 0.058 m from a wall, and was never flagged.
    Every ``"collision": false`` this harness had reported was therefore true
    by construction.

    The car was tape-measured on 2026-08-24 and the LiDAR turned out to be
    0.26 m forward, which is inside the +/-0.29 m box -- so that first fault
    no longer holds as written. Nobody has re-measured whether gym's flag
    fires now, and this class does not need the answer: ``_wall_contact`` and
    ``_chassis_contact`` compute the collision themselves, against the real
    chassis, and are what every verdict here comes from.

    It does fire now, and it was not harmless. Gym's response to its own
    flag is ``state[3:] = 0``: speed, steering, **yaw**, yaw rate and slip
    all zeroed, so the car is turned in place to heading 0. With two cars it
    fires when the padded envelopes close on each other (ray cast against the
    other car's padded box, from inside the ego's own): on 2026-10-20 two
    gap_follow cars on indoor_wide, 0.48 m apart with no real-chassis contact,
    were both snapped to heading 0 in one tick and drove the loop backwards
    from then on. With ``body_collisions`` on, this class makes the verdicts,
    so gym's response is switched off by setting its TTC threshold to -inf;
    ``legacy`` keeps it, to keep reproducing the baseline.
    """

    def __init__(
        self,
        env,
        profile: FidelityProfile,
        num_agents: int,
        seed: int,
        control_dt: float,
        calibration: CarCalibration | None = None,
        degrade_agents: frozenset[int] = frozenset({0}),
        *, car_id: str | None = None, terrain=None,
    ):
        calibration = calibration or calibration_for_car(car_id)
        self.env = env
        self._terrain_seed = seed
        self.profile = profile
        self.calibration = calibration
        self.num_agents = num_agents
        self.control_dt = control_dt
        self.params = env.unwrapped.sim.vehicle_params
        self._disable_gym_collision_response()
        # Saturating tyres replace gym's linear ones for every car (they share one params array); the
        # steering clamp is then off, since the tyres themselves limit the cornering.
        self._tyres = calibration.tyre_model if profile.grip_envelope else None
        if self._tyres is not None:
            from .tyres import make_dynamics
            env.unwrapped.sim.dynamics_fn = make_dynamics(self._tyres)
        # Only the car under test gets sensor error. The traffic scenario's
        # opponent is a scripted reference trajectory rather than a vehicle
        # being validated, and noising it would perturb the baseline the ego
        # is measured against without saying anything about the real car.
        self.degrade_agents = degrade_agents

        self.grip = [
            ProgressiveGrip(calibration.grip_curve, calibration.physical_wheelbase,
                            falling=calibration.grip_curve_falls,
                            longitudinal_coupling=calibration.longitudinal_grip_coupling)
            if calibration.grip_curve is not None
            else GripEnvelope(
                friction_accel_limit=calibration.friction_accel_limit,
                wheelbase=calibration.physical_wheelbase,
                longitudinal_coupling=calibration.longitudinal_grip_coupling,
            )
            for _ in range(num_agents)
        ]
        self._linkage = None
        if calibration.steering_linkage is not None:
            commands, angles = zip(*calibration.steering_linkage)
            if list(commands) != sorted(commands) or list(angles) != sorted(angles):
                raise ValueError("steering_linkage must ascend in both columns")
            self._linkage = (np.array(commands), np.array(angles))
        self.servos = [
            SteeringServo(
                gain=calibration.steering_servo_gain,
                rate_max=calibration.steering_rate_max,
                angle_min=calibration.physical_steering(calibration.steering_max_right),
                angle_max=calibration.physical_steering(calibration.steering_max_left),
            )
            for _ in range(num_agents)
        ]
        steer_ticks = (
            calibration.steering_delay_ticks if profile.transport_delay else 0
        )
        speed_ticks = (
            calibration.speed_delay_ticks if profile.transport_delay else 0
        )
        self.steer_delays = [TransportDelay(steer_ticks) for _ in range(num_agents)]
        self.speed_delays = [TransportDelay(speed_ticks) for _ in range(num_agents)]

        self.pose_sensors = []
        self.odom_sensors = []
        self.scan_sensors = []
        for index in range(num_agents):
            rng = np.random.default_rng(seed + 7919 * (index + 1))
            self.pose_sensors.append(
                PoseSensor(
                    calibration.pose_delay_ticks,
                    calibration.pose_noise_xy,
                    calibration.pose_noise_yaw,
                    rng,
                )
            )
            self.odom_sensors.append(
                OdomSensor(calibration.odom_speed_noise, rng, calibration.odom_speed_scale)
            )
            self.scan_sensors.append(
                ScanSensor(
                    calibration.lidar_delay_ticks,
                    calibration.lidar_dropout_rate,
                    rng,
                    calibration.lidar_noise_per_metre,
                    calibration.lidar_self_hits,
                )
            )

        self._truth: dict[int, np.ndarray] = {}
        self._estimated_poses: dict[int, np.ndarray] = {}
        self.chassis_contact_steps = 0
        # Latched: the scenario result reads the final observation, so a
        # contact that the cars slid back out of must not vanish from it.
        self._contacted: set[int] = set()

        # Imported here rather than at module scope: this package is on the
        # path before bootstrap() has put the gym checkout there.
        from f1tenth_gym.envs.collision_models import collision, get_vertices
        from f1tenth_gym.envs.lidar.laser_models import distance_transform

        self._collision = collision
        self._get_vertices = get_vertices
        self._distance_transform = distance_transform
        self._contact_dt = self._load_contact_walls()

        if profile.exact_lidar:
            from . import exact_lidar
            exact_lidar.install(env)

        # Ramps (terrain.Terrain): None is the flat floor, and then nothing below is used.
        self.terrain = terrain
        self.terrain_cars = None
        if terrain is not None:
            from .terrain import install
            self.terrain_cars = install(self, terrain)
            self._terrain_rngs = [np.random.default_rng([seed, 31, i]) for i in range(num_agents)]
            self.scan_hits = [None] * num_agents      # what each beam met (terrain.HIT_*), for metrics only

        # Contacts found, and undone, inside the last gym step (_stop_contacts): every car
        # for the observation, and the wall ones for wall_contacts().
        self._stopped: set[int] = set()
        self._stopped_at_wall: set[int] = set()
        self.contact_stops = 0
        if profile.contact_stop:
            if not profile.body_collisions:
                raise ValueError("contact_stop needs body_collisions")
            self._install_contact_stop()

    def _load_contact_walls(self):
        """A distance field of ``<map>_contact.png``, if the track has one; else None.

        Some maps keep beams and walls apart: real scans pass through gaps that a car
        cannot (scan_map.py), so contact is judged on walls that stay closed. The array
        is laid out as gym lays out the beam map, by comparing the two images.
        """
        map_name = getattr(self.env.unwrapped, "map", None)
        if not isinstance(map_name, str):
            return None
        contact = Path(map_name + "_contact.png")
        if not contact.exists():
            return None
        from PIL import Image
        from scipy.ndimage import distance_transform_edt
        scan_sim = self.env.unwrapped.sim.scan_sims[0]
        walls = np.array(Image.open(contact).convert("L")) > 128
        beams = np.array(Image.open(map_name + ".png").convert("L")) > 128
        if not np.array_equal(beams[::-1], np.asarray(scan_sim.map_img) > 0):
            if not np.array_equal(beams, np.asarray(scan_sim.map_img) > 0):
                raise ValueError(f"cannot tell how gym laid out {map_name}.png")
        else:
            walls = walls[::-1]
        return distance_transform_edt(walls) * scan_sim.map_resolution

    # -- lifecycle -------------------------------------------------------

    def _disable_gym_collision_response(self) -> None:
        """Gym zeroes a flagged car's state (yaw included); see the class
        docstring. -inf: no time-to-collision is ever below it."""
        if self.profile.body_collisions:
            self.env.unwrapped.sim.ttc_threshold = -math.inf

    def reset(self, poses: np.ndarray, speeds=None):
        """Place the cars at ``poses`` (x, y, yaw); ``speeds`` (true, m/s) puts them there already moving."""
        self._disable_gym_collision_response()
        options = {"poses": poses}
        if speeds is not None:
            poses = np.asarray(poses, dtype=float)
            states = np.zeros((len(poses), self.env.unwrapped.model.state_dim))
            states[:, 0:2] = poses[:, 0:2]           # gym's single-track state: x, y, steering, v, yaw, yaw rate, slip
            states[:, 3] = np.asarray(speeds, dtype=float)
            states[:, 4] = poses[:, 2]
            options = {"states": states}
        if self.terrain is not None:
            self._stand_on_terrain(poses)
        obs, info = self.env.reset(options=options)
        if self.terrain is not None:
            self._stand_on_terrain(self.env.unwrapped.sim.state.poses)
            self._terrain_rngs = [np.random.default_rng([self._terrain_seed, 31, i]) for i in range(self.num_agents)]
        self._contacted = set()
        self._stopped = set()
        self._stopped_at_wall = set()
        self.chassis_contact_steps = 0
        self.contact_stops = 0
        for index in range(self.num_agents):
            self.steer_delays[index].reset()
            self.speed_delays[index].reset()
            self.pose_sensors[index].reset()
            self.scan_sensors[index].reset()
        return self._observe(obs), info

    def _stand_on_terrain(self, poses) -> None:
        lr = float(self.params.lr)
        for car, (x, y, yaw) in zip(self.terrain_cars, np.asarray(poses, dtype=float)):
            car.reset(x - lr * math.cos(yaw), y - lr * math.sin(yaw), yaw)
        self.env.unwrapped.sim.integrator_fn.restart()
        self.terrain_commands[:] = [0.0] * self.num_agents

    def close(self) -> None:
        self.env.close()

    # -- stepping --------------------------------------------------------

    def step(self, commands):
        """Advance one control tick.

        Args:
            commands: ``[(steering_angle, speed), ...]``, one per agent, as
                the controllers produced them.
        """
        actions = np.zeros((self.num_agents, 2), dtype=np.float32)
        for index, (steering, speed) in enumerate(commands):
            steering = float(steering)
            speed = float(speed)
            state = self._truth[index]
            measured_speed = float(state[3])
            current_steering = float(state[2])

            steering = self.steer_delays[index].push(steering)
            speed = self.speed_delays[index].push(speed)

            if self.profile.calibrated_vehicle:
                # The VESC's eRPM ceiling, applied to the command rather than
                # through gym's v_max -- see calibration.vehicle_parameters()
                # for why routing it through v_max would be a trap.
                speed = min(
                    max(speed, self.calibration.speed_min),
                    self.calibration.speed_max,
                ) * self.calibration.speed_command_scale

            if self._linkage is not None:
                steering = float(np.interp(steering, *self._linkage))
            # From here on the angle is the real wheel angle on the real axles.
            steering = self.calibration.physical_steering(steering)

            if self.profile.speed_loop_model:
                speed = (self._measured_speed_loop(speed, measured_speed) if self.terrain is None
                         else self._slope_speed_loop(speed, measured_speed, index))

            if self.profile.grip_envelope and self._tyres is None:
                accel = longitudinal_accel(speed, measured_speed, self.params)
                floor = self.grip[index].scale
                if self.terrain is not None:      # a light car over a crest corners less, a loaded one more
                    self.grip[index].scale = floor * min(max(sum(self.terrain_cars[index].load) / 2, 0.02), 1.5)
                steering = self.grip[index].apply(steering, measured_speed, accel)
                self.grip[index].scale = floor

            if self.profile.servo_model:
                actions[index, 0] = self.servos[index].velocity(
                    steering, current_steering
                )
            else:
                actions[index, 0] = steering
            actions[index, 1] = speed

        obs, reward, done, truncated, info = self.env.step(actions)
        return self._observe(obs), reward, done, truncated, info

    def _measured_speed_loop(self, command: float, measured: float) -> float:
        """The gym speed command that makes gym's ``pid_accl`` produce this
        car's measured acceleration for ``command``.

        The real VESC speed loop is asymmetric the other way from gym's:
        measured on run 20261019-200703 (docs/run-analysis.md), the car
        accelerated at ~2.9 m/s^2 toward a command 0.5-1 m/s above its speed
        but braked at only ~1.7 m/s^2 toward one 1-4 m/s below it. A
        proportional loop with separate gains and limits per direction
        reproduces that; gym's gains are inverted here so the plant's own
        integrator and accel limit still apply unchanged.
        """
        diff = command - measured
        if measured <= 0.0 and command <= 0.0:
            return command
        accel = speed_loop_accel(self.calibration, command, measured)
        if diff >= 0.0:
            gym_gain = 10.0 * self.params.a_max / self.params.v_max
        else:
            gym_gain = 10.0 * self.params.a_max / -self.params.v_min
        return measured + accel / gym_gain

    def _slope_speed_loop(self, command: float, measured: float, index: int) -> float:
        """``_measured_speed_loop`` on a slope: the loop's integral carries the car's weight up it, inside the same limits."""
        self.terrain_commands[index] = command
        accel = self.terrain_cars[index].motor_accel(speed_loop_accel(self.calibration, command, measured), self.control_dt)
        # gym's gains: which one follows the side the command below is on, and they are a fifth at a standstill
        gain = (10.0 if measured > 0.0 else 2.0) * self.params.a_max / (
            self.params.v_max if accel >= 0.0 else -self.params.v_min)
        return measured + accel / gain

    # -- observation -----------------------------------------------------

    def _chassis_outline(self, index: int) -> np.ndarray:
        """The agent's real chassis corners in world coordinates."""
        simulator = self.env.unwrapped.sim
        pose = simulator._collision_pose_from_base(  # official internal
            simulator.state.poses[index]
        )
        return self._get_vertices(
            np.array([pose[0], pose[1], pose[2]], dtype=np.float64),
            self.calibration.body_length,
            self.calibration.body_width,
        )

    def wall_contacts(self) -> set[int]:
        """Agents whose real chassis touches a wall now, judged on the contact walls when the track has them.

        With contact_stop, a car stopped at a wall this step counts too: it was put back just
        clear of the wall it reached."""
        return self._wall_contact() | self._stopped_at_wall

    def _wall_contact(self) -> set[int]:
        """Agents whose chassis has reached occupied space on the map.

        Upstream's wall check is inoperative in this harness's geometry --
        see the note in FidelityPlant.__doc__ -- so contact is tested against
        the map directly. The distance transform gives metres to the nearest
        obstacle from any world point; sampling it around the chassis outline
        catches the car reaching a barrier from any direction, including the
        rear arc the LiDAR cannot see.
        """
        simulator = self.env.unwrapped.sim
        scan_sim = simulator.scan_sims[0]
        if scan_sim.dt is None:
            return set()
        touching: set[int] = set()
        field = scan_sim.dt if self._contact_dt is None else self._contact_dt
        for index in range(self.num_agents):
            corners = self._chassis_outline(index)
            # Corners plus edge midpoints: a barrier can intrude on an edge
            # without containing either corner that bounds it.
            samples = np.vstack((corners, (corners + np.roll(corners, -1, 0)) / 2.0))
            if self._contact_dt is not None:
                # Those walls may be one cell thin; sample closer than the gap between
                # midpoints, so a body cannot straddle one.
                ahead = np.roll(corners, -1, 0)
                samples = np.vstack([samples] + [corners + (ahead - corners) * f for f in (0.125, 0.25, 0.375, 0.625, 0.75, 0.875)])
            for x, y in samples:
                clearance = self._distance_transform(
                    float(x), float(y),
                    scan_sim.orig_x, scan_sim.orig_y,
                    scan_sim.orig_c, scan_sim.orig_s,
                    scan_sim.map_height, scan_sim.map_width,
                    scan_sim.map_resolution, field,
                )
                if clearance <= 0.0:
                    touching.add(index)
                    break
        return touching

    def chassis_map_clearance(self, index: int = 0) -> float:
        """Metres from the agent's real chassis outline (corners and edge midpoints) to the nearest occupied map cell: the
        distance transform ``_wall_contact`` thresholds at zero, as a number. nan before the first scan has built the map."""
        simulator = self.env.unwrapped.sim
        scan_sim = simulator.scan_sims[0]
        if scan_sim.dt is None:
            return math.nan
        field = scan_sim.dt if self._contact_dt is None else self._contact_dt
        corners = self._chassis_outline(index)
        samples = np.vstack((corners, (corners + np.roll(corners, -1, 0)) / 2.0))
        return min(float(self._distance_transform(
            float(x), float(y), scan_sim.orig_x, scan_sim.orig_y, scan_sim.orig_c, scan_sim.orig_s,
            scan_sim.map_height, scan_sim.map_width, scan_sim.map_resolution, field)) for x, y in samples)

    def _chassis_contact(self) -> set[int]:
        """Agents whose real chassis overlap, checked all round the car.

        Upstream detects agent contact from the LiDAR scan, so it inherits
        the sensor's +/-135 deg field of view and cannot see the 90 deg wedge
        behind the car (F10) -- an opponent rear-ended there never registers.
        This is the same separating-axis test gym uses, run over the whole
        circle and against the true chassis rather than the padded envelope.
        """
        if self.num_agents < 2:
            return set()
        vertices = [self._chassis_outline(i) for i in range(self.num_agents)]
        touching: set[int] = set()
        for a in range(self.num_agents):
            for b in range(a + 1, self.num_agents):
                if self._collision(vertices[a], vertices[b]):
                    touching.update((a, b))
        return touching

    def _install_contact_stop(self) -> None:
        """Wrap this environment's simulator step so a car cannot move into a wall or a car."""
        simulator = self.env.unwrapped.sim
        if simulator.state.state.shape[1] != 7:
            raise ValueError("contact_stop needs the single-track state (x, y, steer, v, yaw, yaw rate, slip)")
        gym_step = simulator.step

        def step(control_inputs):
            self._stopped_at_wall = set()
            before = simulator.state.state.copy()
            gym_step(control_inputs)
            self._stop_contacts(before)

        simulator.step = step

    def _stop_contacts(self, before: np.ndarray) -> None:
        """Undo this step's move for every car whose real chassis now touches a wall or a car.

        Each such car goes back to where it was at the start of the step, with its speed, yaw
        rate and slip angle zeroed and its steering angle kept, and the scans and gym's own
        collision flags are rebuilt from the corrected poses. So a car stops at the wall rather
        than driving into it, and can still reverse or steer away. Both cars of a touching
        pair are stopped.

        This is a stop, not a bounce: nothing here models how a real car deflects or slides
        along a wall, which has not been measured on either car. Upstream's contact solver
        (f1tenth_gym dev-features e60886d, ecab33f) does model it, on its own wall geometry.
        """
        walls = self._wall_contact()
        hit = walls | self._chassis_contact()
        if not hit:
            return
        simulator = self.env.unwrapped.sim
        state = simulator.state
        for index in hit:
            restored = before[index].copy()
            restored[3] = 0.0   # speed
            restored[5] = 0.0   # yaw rate
            restored[6] = 0.0   # slip angle
            state.state[index] = restored
            state.standard_state[index] = simulator.standard_state_fn(restored).astype(np.float32)
            state.poses[index] = np.array([restored[0], restored[1], restored[4]], dtype=np.float32)
            if simulator.config.simulation_config.compute_frenet_frame and simulator.track is not None:
                state.frenet[index] = np.array(simulator.track.cartesian_to_frenet(
                    float(restored[0]), float(restored[1]), float(restored[4])), dtype=np.float32)
        if simulator.scan_enabled:
            simulator._update_scans()
        simulator._update_agent_collisions()
        self._stopped |= hit
        self._stopped_at_wall = walls
        self.contact_stops += 1

    def _observe(self, obs: dict) -> dict:
        """Record ground truth, then hand back what the sensors would report."""
        degraded = dict(obs)
        contact: set[int] = set()
        if self.profile.body_collisions:
            contact = self._wall_contact() | self._chassis_contact() | self._stopped
        self._stopped = set()
        if contact:
            self.chassis_contact_steps += 1
            self._contacted |= contact
        contact = self._contacted

        if self.terrain is not None:
            obs = {key: (dict(value) if isinstance(value, dict) else value) for key, value in obs.items()}
            for index in range(self.num_agents):
                obs[f"agent_{index}"]["scan"] = self._terrain_scan(index)
            degraded = dict(obs)

        for index in range(self.num_agents):
            key = f"agent_{index}"
            agent = obs[key]
            truth = np.asarray(agent["std_state"], dtype=float)
            self._truth[index] = truth
            self._estimated_poses[index] = truth[[0, 1, 4]].copy()

            if index in contact and not agent["collision"]:
                agent = dict(agent)
                agent["collision"] = True
                degraded[key] = agent

            if not self.profile.sensor_error or index not in self.degrade_agents:
                continue

            estimate = self.pose_sensors[index].update(
                float(truth[0]), float(truth[1]), float(truth[4])
            )
            self._estimated_poses[index] = estimate
            speed = self.odom_sensors[index].update(float(truth[3]))

            state = truth.copy()
            state[0], state[1], state[4] = estimate
            state[3] = speed

            agent = dict(agent)
            agent["std_state"] = state
            agent["scan"] = self.scan_sensors[index].update(agent["scan"])
            degraded[key] = agent
        return degraded

    def cast_from(self, index: int, forward: float, up: float, directions, max_range: float):
        """(ranges, what was hit) for unit rays in the car's axes from a sensor ``forward`` of the rear axle and ``up``
        above the ground: walls, ground and the other cars. Exact, no noise."""
        from .terrain import body_box, cast, sensor_origin
        simulator = self.env.unwrapped.sim
        field, lr = simulator.scan_sims[index], float(self.params.lr)
        poses = np.asarray(simulator.state.poses, dtype=float)

        def rear(i):
            shrink = math.cos(self.terrain_cars[i].nose_up)
            x, y, yaw = poses[i]
            return x - lr * shrink * math.cos(yaw), y - lr * shrink * math.sin(yaw), yaw
        origin, R = sensor_origin(self.terrain_cars[index], *rear(index), forward, up)
        cal = self.calibration
        boxes = [body_box(self.terrain_cars[i], *rear(i), cal.physical_wheelbase / 2, cal.body_length, cal.body_width)
                 for i in range(self.num_agents) if i != index]
        info = (field.orig_x, field.orig_y, field.orig_c, field.orig_s, float(field.map_height), float(field.map_width),
                float(field.map_resolution))
        return cast(origin, np.asarray(directions, dtype=float) @ R.T, self.terrain.array, self.terrain.config.wall_height,
                    np.asarray(field.dt, dtype=float), info, float(field.eps), float(max_range),
                    np.array(boxes, dtype=float).reshape(-1, 15), *self._exact_walls(field))

    def _exact_walls(self, field) -> tuple:
        """(free cells, wall offset) for ``terrain.cast``, so a ramp course has its walls where the exact flat LiDAR has
        them; empty for a profile without ``exact_lidar``, whose beams are gym's."""
        if not self.profile.exact_lidar:
            return ()
        if getattr(self, "_free_source", None) is not field.map_img:
            self._free_cells = np.ascontiguousarray(np.asarray(field.map_img) > 0)
            self._free_source = field.map_img
        return self._free_cells, float(field.wall_offset)

    def _terrain_scan(self, index: int) -> np.ndarray:
        """The LiDAR's scan from the tilted car, with the scanner's own noise, in place of gym's flat one."""
        field = self.env.unwrapped.sim.scan_sims[index]
        angles = field.angle_min + np.arange(field.num_beams) * field.get_increment()
        directions = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(angles.size)))
        ranges, self.scan_hits[index] = self.cast_from(
            index, self.calibration.lidar_offset_x, self.terrain.config.lidar_height, directions, field.max_range)
        noisy = ranges + self._terrain_rngs[index].normal(0.0, field.std_dev, ranges.size)
        return np.clip(noisy, field.min_range, field.max_range).astype(np.float32)

    def set_grip_scale(self, scale: float, index: int | None = None) -> None:
        """Make the floor ``scale`` times as grippy as calibrated from the next step on, for one car or all (a
        grip schedule: a mid-run change, or a slicker or grippier floor from the start). Acts on the grip model
        that limits cornering: GripEnvelope, ProgressiveGrip, or the peaks of a tyre_model, whose cars all share one
        set of tyres and so one scale. Off without the grip envelope."""
        if not (math.isfinite(scale) and scale > 0.0):
            raise ValueError(f"grip scale must be finite and positive, got {scale!r}")
        if not self.profile.grip_envelope:
            raise ValueError("this plant has no grip model to scale (grip_envelope off)")
        if self._tyres is not None:
            if index is not None and self.num_agents > 1:
                raise ValueError("cars on a tyre_model share their tyres: scale the grip for all of them (index=None)")
            from .tyres import make_dynamics
            self.env.unwrapped.sim.dynamics_fn = make_dynamics(self._tyres.scaled(float(scale)))
            return
        for i in (range(self.num_agents) if index is None else [index]):
            self.grip[i].scale = float(scale)

    def truth(self, index: int = 0) -> np.ndarray:
        """Ground-truth standard state, for metrics and assertions only."""
        return self._truth[index]

    def freeze_pose(self, index: int = 0, frozen: bool = True) -> None:
        """Stop the pose estimate updating, as a stalled SLAM transform does."""
        self.pose_sensors[index].frozen = frozen

    def expected_scan(self, index: int = 0) -> np.ndarray:
        """Map prediction for opponent detection, from the *estimated* pose.

        The original harness ray-cast from ground truth against the same map
        object that produced the measurement, so map subtraction was exact by
        construction and ``map_subtraction_margin`` faced nothing to absorb
        (F8). Casting from the estimated pose gives it the dominant real error
        source -- localisation -- to cope with.
        """
        simulator = self.env.unwrapped.sim
        pose = np.asarray(self._estimated_poses[index], dtype=np.float32)
        lidar_pose = simulator._lidar_pose_from_base(pose)  # official internal
        return simulator.scan_sims[index].scan(lidar_pose, rng=None)

    # -- reporting -------------------------------------------------------

    def report(self) -> dict:
        """Fidelity metrics to fold into the scenario result."""
        report = {"fidelity_profile": self.profile.name}
        if self.profile.body_collisions:
            report["contact_steps"] = self.chassis_contact_steps
        if self.profile.contact_stop:
            report["contact_stops"] = self.contact_stops
        if self.terrain is not None:
            report["airborne_s"] = round(self.terrain_cars[0].airborne_s, 3)
            report["min_axle_load"] = round(self.terrain_cars[0].min_load, 3)
        if self.profile.grip_envelope:
            report.update(self.grip[0].report())
        if self.profile.sensor_error:
            report["max_pose_error_m"] = round(
                self.pose_sensors[0].max_error, 4
            )
            report["dropped_beams"] = self.scan_sensors[0].dropped_beams
        return report
