"""venue_tuner_node: drives the venue tuner's tests on /drive and writes a draft of today's driver settings.

THIS NODE DRIVES THE CAR. Every decision is in limit_test.py (the driving) and venue_fit.py (the numbers), both without
rclpy. This file wires topics to them and applies the workspace's deadman rule itself, first and last on every tick: no
non-zero command unless LB is held on a fresh /joy. There is no parameter to turn that off. docs/venue-tuner.md.

Run it alone as the control layer, on top of bringup:

    ros2 launch car_explorer tune_launch.py venue:=atrium
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time

from ackermann_msgs.msg import AckermannDriveStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu, Joy, LaserScan
from std_msgs.msg import String
from vesc_msgs.msg import VescStateStamped

from car_explorer import venue_fit
from car_explorer.autotest import Body, ConfigError, Limits, Scan, check_drive_topic, check_status_topic_name
from car_explorer.limit_test import LimitInputs, LimitPlan, LimitTester
from racerbot_car.identity import current_car_id

LIMIT_KEYS = ('speed_cap', 'steer_left', 'steer_right', 'margin', 'guard_margin', 'brake_delay', 'understeer_allowance',
              'accel_cmd', 'input_timeout', 'stopped_speed', 'still_sec', 'spin_ratio', 'spin_sec', 'max_range')
BODY_KEYS = ('half_width', 'front_reach', 'rear_reach', 'lidar_x', 'wheelbase')
PLAN_KEYS = ('circle_radius', 'expected_grip')


class VenueTunerNode(Node):
    def __init__(self):
        super().__init__('venue_tuner')
        limits, body, plan = Limits(), Body(), LimitPlan()
        for keys, defaults in ((LIMIT_KEYS, limits), (BODY_KEYS, body), (PLAN_KEYS, plan)):
            for key in keys:
                self.declare_parameter(key, float(getattr(defaults, key)))
        self.declare_parameter('venue', '')
        self.declare_parameter('tests', list(plan.tests))
        self.declare_parameter('settings_margin', venue_fit.MARGIN)
        self.declare_parameter('min_voltage', 10.5)
        self.declare_parameter('drive_topic', '/drive')
        self.declare_parameter('status_topic', '/car_explorer/venue_tuner_status')
        self.declare_parameter('scan_topic', '/scan')
        self.declare_parameter('odom_topic', '/odom')
        self.declare_parameter('imu_topic', '/imu/data')
        self.declare_parameter('deadman_button', 4)
        self.declare_parameter('joy_timeout_sec', 0.5)
        self.declare_parameter('rate_hz', 40.0)
        self.declare_parameter('report_dir', '~/.ros/car_explorer')

        p = lambda k: self.get_parameter(k).value  # noqa: E731
        drive_topic, status_topic = p('drive_topic'), p('status_topic')
        check_drive_topic(drive_topic)
        check_status_topic_name(status_topic)
        self.venue = str(p('venue')).strip()
        if not self.venue:
            raise ConfigError('say where the car is: venue:=<name>, for example venue:=atrium')
        self.margin = float(p('settings_margin'))
        if not 0.70 <= self.margin <= venue_fit.MARGIN_MAX:
            raise ConfigError(f'settings_margin must be 0.70 to {venue_fit.MARGIN_MAX}, not {self.margin}')
        self.car_id = current_car_id()
        self.tester = LimitTester(
            Limits(**{k: float(p(k)) for k in LIMIT_KEYS}), Body(**{k: float(p(k)) for k in BODY_KEYS}),
            tests=LimitPlan(tests=tuple(p('tests')), **{k: float(p(k)) for k in PLAN_KEYS}),
            min_voltage=float(p('min_voltage')))
        self.deadman_button = int(p('deadman_button'))
        self.joy_timeout = float(p('joy_timeout_sec'))
        self.report_dir = os.path.expanduser(p('report_dir'))
        self.session = time.strftime('%Y%m%d-%H%M%S')

        self.scan = None          # (arrival, Scan, picture's time stamp), monotonic seconds
        self.speed = None         # (arrival, m/s)
        self.imu = None           # (arrival, rad/s, m/s^2 to the left)
        self.voltage = None
        self.joy = (None, False)
        self.create_subscription(LaserScan, p('scan_topic'), self._scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, p('odom_topic'), self._odom, 10)
        self.create_subscription(Imu, p('imu_topic'), self._imu, qos_profile_sensor_data)
        self.create_subscription(Joy, '/joy', self._joy, 10)
        self.create_subscription(VescStateStamped, '/sensors/core', self._core, 10)
        self.drive_pub = self.create_publisher(AckermannDriveStamped, drive_topic, 10)
        self.status_pub = self.create_publisher(
            String, status_topic, QoSProfile(depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL))
        self.published_events = 0
        self.finished = False
        self.create_timer(1.0 / float(p('rate_hz')), self._tick)
        self.get_logger().warning(
            f'venue tuner ready for car {self.car_id} at {self.venue}: THIS NODE DRIVES THE CAR on {drive_topic}, up to its '
            f'grip limit, at most {self.tester.limits.speed_cap} m/s. Hold LB to start, let go to stop. Never run it beside '
            'teleop_launch.py or another driving node.')

    # --- inputs -------------------------------------------------------------------------
    @staticmethod
    def _now():
        return time.monotonic()

    def _scan(self, msg):
        now = self._now()
        age = (self.get_clock().now() - Time.from_msg(msg.header.stamp)).nanoseconds * 1e-9
        self.scan = (now, Scan.of(msg.ranges, msg.angle_min, msg.angle_increment), now - age)

    def _odom(self, msg):
        self.speed = (self._now(), float(msg.twist.twist.linear.x))

    def _imu(self, msg):
        self.imu = (self._now(), float(msg.angular_velocity.z), float(msg.linear_acceleration.y))

    def _joy(self, msg):
        held = len(msg.buttons) > self.deadman_button and bool(msg.buttons[self.deadman_button])
        self.joy = (self._now(), held)

    def _core(self, msg):
        self.voltage = float(msg.state.voltage_input)

    def _deadman(self) -> bool:
        """The workspace rule, first of everything: LB held on a fresh /joy."""
        stamp, held = self.joy
        return stamp is not None and self._now() - stamp < self.joy_timeout and held

    def _inputs(self) -> LimitInputs:
        now = self._now()
        scan, speed, imu = self.scan, self.speed, self.imu
        return LimitInputs(
            now=now, lb_held=self._deadman(),
            scan=scan[1] if scan else None,
            # The older of when it arrived and when it was taken: a driver replaying old scans is stale too.
            scan_age=max(now - scan[0], now - scan[2]) if scan else math.inf,
            scan_stamp=scan[2] if scan else None,
            speed=speed[1] if speed else None, speed_age=now - speed[0] if speed else math.inf,
            yaw_rate=imu[1] if imu else None, yaw_rate_age=now - imu[0] if imu else math.inf,
            lateral_accel=imu[2] if imu else None, voltage=self.voltage)

    # --- the loop -----------------------------------------------------------------------
    def _tick(self):
        inputs = self._inputs()
        try:
            out = self.tester.update(inputs)
        except Exception as exc:  # never keep driving on an error in the decisions
            self._publish(0.0, 0.0)
            self.tester.ok, self.tester.why = False, f'an error in the tuner: {exc!r}'
            self._finish()
            raise
        # The deadman is applied again here, so nothing upstream can bypass it.
        speed = out.speed if inputs.lb_held else 0.0
        self._publish(out.steering, speed)
        self._status()
        if self.tester.done and not self.finished:
            self._finish()

    def _publish(self, steering, speed):
        msg = AckermannDriveStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.drive.steering_angle = float(steering)
        msg.drive.speed = float(speed)
        self.drive_pub.publish(msg)

    def _status(self):
        events = self.tester.events
        if len(events) == self.published_events:
            return
        for event in events[self.published_events:]:
            self.get_logger().info(json.dumps(event, default=float))
        self.published_events = len(events)
        self.status_pub.publish(String(data=json.dumps(
            {'state': self.tester.state, 'last': events[-1], 'results': len(self.tester.results)}, default=float)))

    def _finish(self):
        """Always a report; a draft for the drivers only from a clean, whole session. Standing still by now."""
        self.finished = True
        os.makedirs(self.report_dir, exist_ok=True)
        path = os.path.join(self.report_dir, f'venue-{self.session}.json')
        report = dict(self.tester.report(), car=self.car_id, venue=self.venue)
        draft, lines = venue_fit.finish(self.tester, self.car_id, self.venue, measured_at=datetime.now(timezone.utc),
                                        report=path, margin=self.margin)
        report.update(draft=str(draft or ''), summary=lines)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=1, default=float)
        for line in [*lines, f'Report: {path}']:
            (self.get_logger().info if draft else self.get_logger().warning)(line)

    def stop(self):
        for _ in range(3):
            self._publish(0.0, 0.0)
        if not self.finished:
            self.tester.ok, self.tester.why = False, self.tester.why or 'stopped by the operator'
            self._finish()


def main(args=None):
    rclpy.init(args=args)
    try:
        node = VenueTunerNode()
    except (ConfigError, RuntimeError) as exc:
        rclpy.logging.get_logger('venue_tuner').error(f'refusing to start: {exc}')
        rclpy.shutdown()
        raise SystemExit(1)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
