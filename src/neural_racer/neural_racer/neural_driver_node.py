"""neural_driver_node: Neural Racer driving the car by itself.

THIS NODE CAN MOVE THE CAR. CLAUDE.md's safety model applies:

  * it drives only while LB is held on the F710, checked here, whatever any other node does;
  * it publishes on drive_topic only with shadow:=false and a model approved to drive on this very car;
  * no LiDAR, no wheel speed or a broken number is a stop. Losing anything else is not: the network drives on without it;
  * practice starts at 1.0 m/s and works its way up. A race goes no faster than practice proved clean.

Everything it decides is in neural_racer.driver, which has no ROS in it and is what the simulator tests run.
Started by racerbot_launch's neural_race_launch.py. Guide: docs/neural-racer-driver.md
"""
import json
import math
from pathlib import Path

from ackermann_msgs.msg import AckermannDriveStamped
from drive_intent import schema
from drive_intent.throttle import FailureLatch, IntentThrottle
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from ramp_support.core import picture_from
from ramp_support.depth_check import CameraMount
from ramp_support.tilt import TiltConfig, TiltEstimator
from sensor_msgs.msg import CameraInfo, Image, Imu, Joy, JointState, LaserScan
from std_msgs.msg import String

from neural_racer.driver import camera, core, floor, inputs, panel, session, setup_check, store
from neural_racer.driver.map_view import Line, MapView
from neural_racer.driver.practice import Table

COMMAND_TOPICS = ('/drive', '/teleop', '/ackermann_cmd', '/auto_map/drive', '/auto_race/drive')


class NeuralDriverNode(Node):

    def __init__(self):
        super().__init__('neural_driver_node')
        p = self.declare_parameter
        p('car', '')
        p('model', '')
        p('drivers_dir', str(store.DEFAULT_DIR))
        p('run_dir', '')                        # map.yaml and the racing line; empty drives without a map
        p('line', 'raceline_profiled.csv')
        p('practice', False)
        p('corner_points', True)                # practise brake, turn-in and speed-up points, not only corner speeds
        p('time_trial', False)
        p('max_speed', 1.0)
        p('shadow', True)
        p('shadow_topic', '/neural_racer/shadow_drive')
        p('drive_topic', '/drive')
        p('deadman_button', 4)
        p('joy_timeout_sec', 0.5)
        p('scan_timeout_sec', 0.10)
        p('steer_limit', 0.33)
        p('scan_topic', '/scan')
        p('odom_topic', '/odom')
        p('fused_odom_topic', '/odom/fused')
        p('steering_topic', '/steering/measured')
        p('vesc_imu_topic', '/imu/vesc/data')
        p('bno_imu_topic', '/imu/bno/data')
        p('tilt_imu_topic', '/imu/data')
        p('pose_topic', '/pf/viz/inferred_pose')
        p('depth_topic', '')                    # empty: this car has no depth camera
        p('camera_info_topic', '/camera/camera/depth/camera_info')
        p('camera_x', 0.32)                     # the lens, as ramp_support's node takes it
        p('camera_height', 0.15)
        p('camera_pitch_up_deg', 0.0)
        p('imu_x', 0.32)
        p('vesc_topic', '/sensors/core')
        p('intent_topic', '/drive_intent')

        v = lambda name: self.get_parameter(name).value                                     # noqa: E731
        self.shadow, self.practice = bool(v('shadow')), bool(v('practice'))
        self.button, self.joy_timeout, self.scan_timeout = int(v('deadman_button')), float(v('joy_timeout_sec')), float(v('scan_timeout_sec'))
        self.run_dir = Path(v('run_dir')).expanduser() if v('run_dir') else None
        topic = v('shadow_topic') if self.shadow else v('drive_topic')
        self.refusal, self.driver, self.session = None, None, None
        if self.shadow and (topic in COMMAND_TOPICS or topic.startswith('/commands/')):
            self.refusal, topic = f'shadow_topic {topic} reaches the motor', None
        try:
            if self.refusal is None:
                self._set_up(v)
        except (store.StoreError, ValueError, OSError, RuntimeError) as exc:
            self.refusal = str(exc)
        self.pub = None if topic is None else self.create_publisher(AckermannDriveStamped, topic, 10)
        self.status_pub = self.create_publisher(String, '/neural_racer/status', 10)
        self.intent_pub = self.create_publisher(String, v('intent_topic'), 10)
        self.throttle, self.failures = IntentThrottle(10.0, 1.0), FailureLatch()
        if self.refusal:
            self.get_logger().error(f'REFUSING TO DRIVE: {self.refusal}')

        self.panel = panel.Panel()
        self.tilt, self.focal, self.camera = TiltEstimator(TiltConfig(imu_x=float(v('imu_x')))), None, None
        self.mount = CameraMount(float(v('camera_x')), float(v('camera_height')), math.radians(float(v('camera_pitch_up_deg'))))
        self.pose, self.joy, self.angles, self.last_tick, self.state = None, None, None, None, 'starting'
        self.announced = False
        sub = self.create_subscription
        sub(LaserScan, v('scan_topic'), self.on_scan, qos_profile_sensor_data)
        sub(Odometry, v('odom_topic'), self.on_odom, qos_profile_sensor_data)
        sub(Odometry, v('fused_odom_topic'), self.on_fused, qos_profile_sensor_data)
        sub(JointState, v('steering_topic'), self.on_steering, qos_profile_sensor_data)
        sub(Imu, v('vesc_imu_topic'), self.on_vesc_imu, qos_profile_sensor_data)
        sub(Imu, v('bno_imu_topic'), self.on_bno_imu, qos_profile_sensor_data)
        sub(Imu, v('tilt_imu_topic'), self.on_tilt_imu, qos_profile_sensor_data)
        sub(PoseStamped, v('pose_topic'), self.on_pose, 10)
        if v('depth_topic'):
            self.camera = camera.Camera(self.driver.cfg.guard.laser_x if self.driver else 0.26)
            sub(CameraInfo, v('camera_info_topic'), self.on_camera_info, qos_profile_sensor_data)
            sub(Image, v('depth_topic'), self.on_depth, qos_profile_sensor_data)
        sub(Joy, '/joy', self.on_joy, 10)
        try:
            from vesc_msgs.msg import VescStateStamped
            sub(VescStateStamped, v('vesc_topic'), self.on_vesc, qos_profile_sensor_data)
        except ImportError:
            self.get_logger().warning('vesc_msgs is not built: driving without motor current, temperatures and battery')

    def _set_up(self, v):
        car = v('car')
        today = floor.for_car(car)
        net, self.card = store.load(v('model'), car, driving=not self.shadow, drivers=Path(v('drivers_dir')))
        plan = setup_check.plan(car, self.run_dir, float(v('max_speed')), self.practice, self.card['id'], today)
        if car not in self.card.get('cars', []):
            raise ValueError(f'this model was trained for {self.card.get("cars")}, not {car}')
        view = line = table = None
        if self.run_dir is not None:
            view = MapView.from_yaml(self.run_dir / 'map.yaml')
            line = Line.load(self.run_dir / v('line'), view, today.brake)
            table = plan.table or Table.from_line(line, today.brake_delay, today.steer_delay, today.brake)
        speed = plan.max_speed
        if self.practice:
            self.session = session.Session(table, plan.max_speed, self.card['id'], car, plan.floor, bool(v('corner_points')))
            speed = self.session.speed
        cfg = core.DriverConfig(today.guard(max_speed=speed, steer_limit=float(v('steer_limit')), laser_z=floor.LASER_Z[car]), time_trial=bool(v('time_trial')))
        self.floor = today
        self.driver = core.Driver(net, cfg, view, line, table)
        self.summary = setup_check.summary(car, self.card, plan, today, self.run_dir, self.practice, cfg.time_trial, self.shadow)

    # --- what the car says ---------------------------------------------------------------------------------------------------

    def now(self) -> float:
        return self.get_clock().now().nanoseconds / 1e9

    def on_joy(self, m):
        self.joy = (self.now(), len(m.buttons) > self.button and bool(m.buttons[self.button]))

    def on_odom(self, m):
        self.panel.put(self.now(), speed=m.twist.twist.linear.x)

    def on_fused(self, m):
        self.panel.put(self.now(), fused_speed=m.twist.twist.linear.x)

    def on_steering(self, m):
        if m.position:
            self.panel.put(self.now(), steer_measured=m.position[0])

    def on_vesc_imu(self, m):
        self.panel.put(self.now(), vesc_gyro_z=m.angular_velocity.z, vesc_acc_x=m.linear_acceleration.x, vesc_acc_y=m.linear_acceleration.y)

    def on_bno_imu(self, m):
        a, w = m.linear_acceleration, m.angular_velocity
        self.panel.put(self.now(), bno_gyro_z=w.z, bno_acc_x=a.x, bno_acc_y=a.y, bno_acc_z=a.z)

    def on_tilt_imu(self, m):
        a, w = m.linear_acceleration, m.angular_velocity
        stamp = Time.from_msg(m.header.stamp).nanoseconds / 1e9
        if self.tilt.update(stamp, (a.x, a.y, a.z), (w.x, w.y, w.z), self.panel.fresh(self.now()).get('speed', 0.0)):
            self.panel.put(self.now(), pitch=self.tilt.nose_up, roll=self.tilt.left_up, pitch_rate=float(self.tilt.rates[0]),
                           roll_rate=float(self.tilt.rates[1]))

    def on_camera_info(self, m):
        self.focal = (m.k[0], m.k[4])

    def on_depth(self, m):
        if self.focal is None:                                          # a guessed focal length would bend the ground
            return
        try:
            self.camera.put(picture_from(Time.from_msg(m.header.stamp).nanoseconds / 1e9, m.data, m.encoding, m.height, m.width,
                                         m.step, *self.focal, self.mount, bool(m.is_bigendian)))
        except ValueError as exc:                                       # no picture is a missing one
            self.get_logger().error(f'depth picture not used: {exc}', throttle_duration_sec=5.0)

    def on_vesc(self, m):
        s = m.state
        self.panel.put(self.now(), motor_current=s.current_motor, input_current=s.current_input, duty=s.duty_cycle,
                       motor_temp=s.temp_motor, controller_temp=s.temp_fet, battery_v=s.voltage_input)

    def on_pose(self, m):
        q, xy = m.pose.orientation, m.pose.position
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.pose = (self.now(), Time.from_msg(m.header.stamp).nanoseconds / 1e9, (float(xy.x), float(xy.y), yaw))

    # --- one scan, one command ---------------------------------------------------------------------------------------------

    def deadman(self, t):
        """Why the car may not move, or None."""
        if self.joy is None:
            return 'waiting for the controller'
        if t - self.joy[0] >= self.joy_timeout:
            return 'controller lost'
        return None if self.joy[1] else 'LB is not held'

    def on_scan(self, m):
        t = self.now()
        why = self.deadman(t) or self.refusal
        if why is None and t - Time.from_msg(m.header.stamp).nanoseconds / 1e9 > self.scan_timeout:
            why = 'old LiDAR scan'
        if why:
            return self.stop(why)
        n = len(m.ranges)
        if self.angles is None or len(self.angles) != n:
            self.angles = m.angle_min + m.angle_increment * np.arange(n)
        values = self.panel.fresh(t)
        values.update(self.floor.scalars())
        values['servo_angle'] = self.driver.prev[0]
        pose = None
        if self.pose is not None and t - self.pose[0] <= panel.MAX_AGE['pose']:
            age, (x, y, yaw) = max(t - self.pose[1], 0.0), self.pose[2]
            v, w = values.get('speed', 0.0), values.get('bno_gyro_z', values.get('vesc_gyro_z', 0.0))
            late = min(age, 0.15)                                       # carry an old position on to now
            pose = (x + v * late * math.cos(yaw + w * late / 2), y + v * late * math.sin(yaw + w * late / 2), yaw + w * late)
            values.update(pose_age=age, pose_sigma=0.05, lap_sin=0.0, lap_cos=0.0)
        dt = inputs.TICK if self.last_tick is None else min(max(t - self.last_tick, 0.0), 0.1)
        seen = None
        if self.camera is not None:
            self.camera.drove(t, values.get('speed', 0.0), values.get('bno_gyro_z', values.get('vesc_gyro_z', 0.0)), dt)
            seen = self.camera.look(t)
        d = self.driver.tick(np.asarray(m.ranges, dtype=np.float64), self.angles, values, pose, None, dt, seen)
        self.last_tick = t
        if d.stop:
            return self.stop(d.stop)
        self.publish(d.steering, d.speed)                               # the command, before anything else
        self.state = 'driving' if d.map_ok else 'driving without the map'
        try:
            self.after(t, d)
        except Exception as exc:   # noqa: BLE001 -- nothing after the command may stop the car
            if self.failures.record_failure():
                self.get_logger().error(f'status and practice are off after repeated failures: {exc}')
                self.session = None

    def after(self, t, d):
        if not self.announced:
            self.announced = True
            self.get_logger().info(f'driving without: {", ".join(d.missing) or "nothing, every input is there"}')
        if self.session is not None:
            said = self.session.tick(t, d.s, d.held_by)
            if said:
                self.get_logger().info(said)
                if self.session.speed != self.driver.cfg.guard.max_speed:
                    self.driver.with_speed(self.session.speed)
                self.session.write(self.run_dir)
        if self.failures.disabled or not self.throttle.should_publish(t):
            return
        self.status_pub.publish(String(data=json.dumps({
            'state': self.state, 'held_by': d.held_by, 'missing': d.missing, 'asked': d.asked, 'sent': [d.steering, d.speed],
            'max_speed': self.driver.cfg.guard.max_speed, 'practice': None if self.session is None else self.session.phase})))
        self.intent_pub.publish(String(data=schema.encode(schema.build(
            'neural_driver_node', self.state, path=[], desired_steering=d.asked[0], commanded_steering=d.steering,
            desired_speed=d.asked[1], commanded_speed=d.speed, horizon_s=0.0,
            factors=[schema.factor(d.held_by, d.speed, binding=True)]))))
        self.failures.record_success()

    def stop(self, why):
        self.publish(0.0, 0.0)
        if self.driver is not None:
            self.driver.reset()
        if self.session is not None:
            said = self.session.interrupted(self.now())
            if said:
                self.get_logger().info(said)
                self.driver.with_speed(self.session.speed)
                self.session.write(self.run_dir)
        self.last_tick = None
        if why != self.state:
            self.get_logger().info(f'stopped: {why}')
            self.state = why

    def publish(self, steering, speed):
        if self.pub is None:
            return
        m = AckermannDriveStamped()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = 'base_link'
        m.drive.steering_angle, m.drive.speed = float(steering), float(speed)
        self.pub.publish(m)


def main(args=None):
    rclpy.init(args=args)
    node = NeuralDriverNode()
    if getattr(node, 'summary', None):
        for row in node.summary:
            node.get_logger().info(row)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.publish(0.0, 0.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
