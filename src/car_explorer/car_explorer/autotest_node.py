"""autotest_node: drives the staged autotester's manoeuvres on /drive.

Unlike explorer_node, this node DRIVES THE CAR. Every decision is in
autotest.py (no rclpy): the room check before each manoeuvre, the live guard
every tick, the caps. This file only wires topics to it, and adds the
workspace's deadman rule first of all (docs/architecture.md, "the LB deadman
button is mandatory"): no non-zero command is published unless LB is held and
/joy is fresh. There is no parameter to turn that off. docs/autotester.md.

Run it alone as the control layer, on top of bringup, never beside
teleop_launch.py or another driving node:

    ros2 launch car_explorer autotest_launch.py            # stages 1-4
    ros2 launch car_explorer autotest_launch.py wheels_off:=true   # stage 0, car on a stand
"""

from __future__ import annotations

import json
import math
import os
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time

from ackermann_msgs.msg import AckermannDriveStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from sensor_msgs.msg import Imu, Joy, LaserScan
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener
from vesc_msgs.msg import VescStateStamped

from car_explorer.autotest import (Autotester, Body, ConfigError, Inputs, Limits, Scan, StagePlan,
                                   check_drive_topic, check_status_topic_name)

LIMIT_KEYS = ('speed_cap', 'steer_left', 'steer_right', 'margin', 'guard_margin', 'brake_decel',
              'brake_delay', 'understeer_allowance', 'accel_cmd', 'input_timeout', 'stopped_speed',
              'still_sec', 'spin_ratio', 'spin_sec', 'max_range', 'unseen_after_stop')
BODY_KEYS = ('half_width', 'front_reach', 'rear_reach', 'lidar_x', 'wheelbase')


class AutotestNode(Node):
    def __init__(self):
        super().__init__('car_autotest')
        limits, body = Limits(), Body()
        for key in LIMIT_KEYS:
            self.declare_parameter(key, float(getattr(limits, key)))
        self.declare_parameter('max_retries', limits.max_retries)
        for key in BODY_KEYS:
            self.declare_parameter(key, float(getattr(body, key)))
        self.declare_parameter('stages', [1, 2, 3, 4])
        self.declare_parameter('wheels_off', False)
        self.declare_parameter('wait_for_room', True)
        self.declare_parameter('min_voltage', 10.5)
        self.declare_parameter('drive_topic', '/drive')
        self.declare_parameter('status_topic', '/car_explorer/autotest_status')
        self.declare_parameter('scan_topic', '/scan')
        self.declare_parameter('odom_topic', '/odom')
        self.declare_parameter('imu_topic', '/imu/data')
        self.declare_parameter('use_map', False)
        self.declare_parameter('map_topic', '/map')
        self.declare_parameter('map_frame', 'map')
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('deadman_button', 4)
        self.declare_parameter('joy_timeout_sec', 0.5)
        self.declare_parameter('rate_hz', 40.0)
        self.declare_parameter('report_dir', '~/.ros/car_explorer')

        p = lambda k: self.get_parameter(k).value  # noqa: E731
        drive_topic, status_topic = p('drive_topic'), p('status_topic')
        check_drive_topic(drive_topic)
        check_status_topic_name(status_topic)
        self.limits = Limits(**{k: float(p(k)) for k in LIMIT_KEYS}, max_retries=int(p('max_retries')))
        self.body = Body(**{k: float(p(k)) for k in BODY_KEYS})
        stages = tuple(int(s) for s in p('stages'))
        wheels_off = bool(p('wheels_off'))
        if wheels_off:
            stages = (0,)
        self.tester = Autotester(self.limits, self.body, StagePlan(stages=stages), wheels_off=wheels_off,
                                 wait_for_room=bool(p('wait_for_room')), min_voltage=float(p('min_voltage')))
        self.deadman_button = int(p('deadman_button'))
        self.joy_timeout = float(p('joy_timeout_sec'))
        self.report_dir = os.path.expanduser(p('report_dir'))
        self.session = time.strftime('%Y%m%d-%H%M%S')
        self.map_frame, self.base_frame = p('map_frame'), p('base_frame')

        self.scan = None          # (monotonic stamp, Scan)
        self.speed = None         # (monotonic stamp, m/s)
        self.yaw_rate = None      # (monotonic stamp, rad/s)
        self.voltage = None
        self.joy = (None, False)  # (monotonic stamp, LB held)
        self.grid = None
        self.create_subscription(LaserScan, p('scan_topic'), self._scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, p('odom_topic'), self._odom, 10)
        self.create_subscription(Imu, p('imu_topic'), self._imu, qos_profile_sensor_data)
        self.create_subscription(Joy, '/joy', self._joy, 10)
        self.create_subscription(VescStateStamped, '/sensors/core', self._core, 10)
        latched = QoSProfile(depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
        if bool(p('use_map')):
            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)
            self.create_subscription(OccupancyGrid, p('map_topic'), self._map, latched)
        self.drive_pub = self.create_publisher(AckermannDriveStamped, drive_topic, 10)
        self.status_pub = self.create_publisher(String, status_topic, latched)
        self.published_events = 0
        self.wrote_report = False
        self.create_timer(1.0 / float(p('rate_hz')), self._tick)
        self.get_logger().warning(
            f'autotest ready: THIS NODE DRIVES THE CAR on {drive_topic}. Stages {list(stages)}, '
            f'speed cap {self.limits.speed_cap} m/s. Hold LB to start; let go to stop. '
            'Never run it beside teleop_launch.py or another driving node.')

    # --- inputs -------------------------------------------------------------------------
    @staticmethod
    def _now():
        return time.monotonic()

    def _scan(self, msg):
        self.scan = (self._now(), Scan.of(msg.ranges, msg.angle_min, msg.angle_increment))

    def _odom(self, msg):
        v = float(msg.twist.twist.linear.x)
        self.speed = (self._now(), v)
        if self.yaw_rate is None or self._now() - self.yaw_rate[0] > 0.2:
            self.yaw_rate = (self._now(), float(msg.twist.twist.angular.z), 'odom')

    def _imu(self, msg):
        self.yaw_rate = (self._now(), float(msg.angular_velocity.z), 'imu')

    def _joy(self, msg):
        held = len(msg.buttons) > self.deadman_button and bool(msg.buttons[self.deadman_button])
        self.joy = (self._now(), held)

    def _core(self, msg):
        self.voltage = float(msg.state.voltage_input)

    def _map(self, msg):
        info = msg.info
        self.grid = (np.asarray(msg.data, dtype=np.int16).reshape(info.height, info.width),
                     float(info.resolution), float(info.origin.position.x), float(info.origin.position.y))

    def _deadman(self) -> bool:
        """The workspace rule, first of everything: LB held on a fresh /joy."""
        stamp, held = self.joy
        return stamp is not None and self._now() - stamp < self.joy_timeout and held

    def _map_free(self):
        """A callable for check_room: True where the SLAM map says free floor."""
        if self.grid is None:
            return None
        try:
            tf = self.tf_buffer.lookup_transform(self.map_frame, self.base_frame, Time())
        except TransformException:
            return None
        grid, res, ox, oy = self.grid
        tx, ty = tf.transform.translation.x, tf.transform.translation.y
        q = tf.transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        c, s = math.cos(yaw), math.sin(yaw)

        def free(points):
            pts = np.asarray(points, float)
            mx = tx + c * pts[:, 0] - s * pts[:, 1]
            my = ty + s * pts[:, 0] + c * pts[:, 1]
            col = np.floor((mx - ox) / res).astype(int)
            row = np.floor((my - oy) / res).astype(int)
            ok = (row >= 0) & (row < grid.shape[0]) & (col >= 0) & (col < grid.shape[1])
            out = np.zeros(len(pts), bool)
            out[ok] = grid[row[ok], col[ok]] == 0   # 0 free; -1 unknown and >0 occupied are not
            return out
        return free

    # --- the loop -----------------------------------------------------------------------
    def _tick(self):
        now = self._now()
        scan = self.scan[1] if self.scan else None
        inputs = Inputs(
            now=now, lb_held=self._deadman(),
            scan=scan, scan_age=(now - self.scan[0]) if self.scan else math.inf,
            speed=self.speed[1] if self.speed else None,
            speed_age=(now - self.speed[0]) if self.speed else math.inf,
            yaw_rate=self.yaw_rate[1] if self.yaw_rate and now - self.yaw_rate[0] < 0.2 else None,
            voltage=self.voltage,
            map_free=self._map_free() if self.grid is not None else None)
        try:
            out = self.tester.update(inputs)
        except Exception as exc:  # never keep driving on an error in the decisions
            self._publish(0.0, 0.0)
            self.get_logger().error(f'autotest stopped on an error: {exc!r}')
            self._write_report(f'error: {exc!r}')
            raise
        # The deadman is applied again here, so nothing upstream can bypass it.
        speed = out.speed if inputs.lb_held else 0.0
        self._publish(out.steering, speed)
        self._status()
        if self.tester.done and not self.wrote_report:
            self._write_report(self.tester.report()['end_reason'])

    def _publish(self, steering, speed):
        msg = AckermannDriveStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.base_frame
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
            {'state': self.tester.state, 'last': events[-1], 'results': len(self.tester.results)},
            default=float)))

    def _write_report(self, reason):
        self.wrote_report = True
        os.makedirs(self.report_dir, exist_ok=True)
        path = os.path.join(self.report_dir, f'autotest-{self.session}.json')
        report = self.tester.report()
        report['ended'] = reason
        with open(path, 'w') as f:
            json.dump(report, f, indent=1, default=float)
        self.get_logger().info(f'report written to {path}')

    def stop(self):
        for _ in range(3):
            self._publish(0.0, 0.0)
        if not self.wrote_report:
            self._write_report('stopped by the operator')


def main(args=None):
    rclpy.init(args=args)
    try:
        node = AutotestNode()
    except ConfigError as exc:
        rclpy.logging.get_logger('car_autotest').error(f'refusing to start: {exc}')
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
