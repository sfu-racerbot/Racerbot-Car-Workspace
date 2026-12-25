"""Ramps for the drivers: takes the floor out of the LiDAR scan and says how fast the ground ahead allows.

Support code: publishes only sensor_msgs/LaserScan and sensor_msgs/JointState. Never /drive, /ackermann_cmd or /commands/*, so
it cannot move the car and needs no LB deadman. It refuses to start if an output is pointed at one of those.

In:  the scan, /imu/data (car axes), /odom, the RealSense's depth image and camera_info, and with a course map the particle
     filter's pose (the LiDAR's).
Out: ``out_scan_topic`` (/scan/ramps), the same scan with ground on a ramp as no return (inf), stamp and frame unchanged;
     ``state_topic`` (/ramp/state), one JointState per scan: nose_up, speed_limit, decel_loss, on_ramp, camera_ok.

A driver uses it with settings.DRIVER_PARAMETERS (its launch's ramps:=true). If this node dies, the driver's own stale-scan stop
and RampLimit both stop the car. The rules are in awareness.py, the math's tests in test/.
"""
from __future__ import annotations

import math

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, Imu, JointState, LaserScan

from ramp_support.awareness import AwarenessConfig
from ramp_support.core import STATE_NAMES, RampCore, state_values
from ramp_support.depth_check import CameraMount
from ramp_support.geometry import load_ramps, ramps_file
from ramp_support.settings import check_outputs
from ramp_support.tilt import TiltConfig

LOG_PERIOD_S = 5.0


def _seconds(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


class RampNode(Node):
    def __init__(self):
        super().__init__('ramp_node')
        for name, default in (('scan_topic', '/scan'), ('out_scan_topic', '/scan/ramps'), ('state_topic', '/ramp/state'),
                              ('imu_topic', '/imu/data'), ('odom_topic', '/odom'),
                              ('depth_topic', '/camera/camera/depth/image_rect_raw'),
                              ('camera_info_topic', '/camera/camera/depth/camera_info'),
                              ('pose_topic', '/pf/viz/inferred_pose'), ('map_yaml', ''),
                              ('has_depth_camera', True), ('unconfirmed_speed', 0.0),
                              ('lidar_x', 0.265), ('lidar_height', 0.11), ('wheelbase', 0.325), ('imu_x', 0.32),
                              ('camera_x', 0.32), ('camera_height', 0.15), ('camera_pitch_up_deg', 0.0),
                              ('wall_height', 0.30), ('top_speed', 3.0)):
            self.declare_parameter(name, default)
        p = lambda name: self.get_parameter(name).value       # noqa: E731
        check_outputs(p('scan_topic'), p('out_scan_topic'), p('state_topic'))
        marked = ramps_file(p('map_yaml')) if p('map_yaml') else None
        ramps = load_ramps(marked) if marked is not None and marked.is_file() else []
        if marked is not None and not marked.is_file():
            self.get_logger().warn(f'no ramps are marked on this map ({marked} is not there): camera and tilt only')
        self.camera = bool(p('has_depth_camera'))
        self.core = RampCore(
            AwarenessConfig(lidar_x=float(p('lidar_x')), lidar_height=float(p('lidar_height')), wheelbase=float(p('wheelbase')),
                            has_depth_camera=self.camera, unconfirmed_speed=float(p('unconfirmed_speed')),
                            wall_height=float(p('wall_height')), top_speed=float(p('top_speed'))),
            CameraMount(x=float(p('camera_x')), z=float(p('camera_height')),
                        pitch_up=math.radians(float(p('camera_pitch_up_deg')))),
            TiltConfig(imu_x=float(p('imu_x'))), ramps)
        self.angles = None
        self.seen = dict.fromkeys(('scan', 'imu', 'odom', 'depth', 'pose'), 0)
        self.latest = None
        self.depth_age = math.nan
        self.scan_pub = self.create_publisher(LaserScan, p('out_scan_topic'), 10)
        self.state_pub = self.create_publisher(JointState, p('state_topic'), 10)
        self.create_subscription(Imu, p('imu_topic'), self._on_imu, qos_profile_sensor_data)
        self.create_subscription(Odometry, p('odom_topic'), self._on_odom, qos_profile_sensor_data)
        if self.camera:
            self.create_subscription(CameraInfo, p('camera_info_topic'), self._on_info, qos_profile_sensor_data)
            self.create_subscription(Image, p('depth_topic'), self._on_depth, qos_profile_sensor_data)
        if ramps:
            self.create_subscription(PoseStamped, p('pose_topic'), self._on_pose, 10)
        self.create_subscription(LaserScan, p('scan_topic'), self._on_scan, qos_profile_sensor_data)
        self.create_timer(LOG_PERIOD_S, self._log)
        self.get_logger().info(
            f"ramps: {p('scan_topic')} -> {p('out_scan_topic')}, {p('state_topic')}; "
            + ('depth camera' if self.camera else f"no depth camera, unconfirmed_speed {p('unconfirmed_speed')}")
            + f'; {len(ramps)} marked on the map')

    def _on_imu(self, msg):
        self.seen['imu'] += 1
        a, g = msg.linear_acceleration, msg.angular_velocity
        self.core.on_imu(_seconds(msg.header.stamp), (a.x, a.y, a.z), (g.x, g.y, g.z))

    def _on_odom(self, msg):
        self.seen['odom'] += 1
        self.core.on_odom(msg.twist.twist.linear.x, msg.twist.twist.angular.z)

    def _on_info(self, msg):
        self.core.on_camera_info(msg.k[0], msg.k[4])

    def _on_depth(self, msg):
        try:
            if self.core.on_depth(_seconds(msg.header.stamp), msg.data, msg.encoding, msg.height, msg.width, msg.step,
                                  bool(msg.is_bigendian)):
                self.seen['depth'] += 1
                self.depth_age = _seconds(self.get_clock().now().to_msg()) - _seconds(msg.header.stamp)
        except ValueError as error:            # no picture: the brake wins
            self.get_logger().error(f'depth image not used: {error}', throttle_duration_sec=5.0)

    def _on_pose(self, msg):
        self.seen['pose'] += 1
        q, at = msg.pose.orientation, msg.pose.position
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.core.on_laser_pose(_seconds(msg.header.stamp), at.x, at.y, yaw)

    def _on_scan(self, msg):
        self.seen['scan'] += 1
        if self.angles is None or self.angles.size != len(msg.ranges):
            self.angles = msg.angle_min + np.arange(len(msg.ranges)) * msg.angle_increment
        state = self.core.on_scan(_seconds(msg.header.stamp), msg.ranges, self.angles)
        self.latest = state
        limits = JointState()
        limits.header = msg.header
        limits.name, limits.position = list(STATE_NAMES), state_values(state)
        self.state_pub.publish(limits)         # first: the driver has the limit before the scan it goes with
        msg.ranges = state.ranges.astype(np.float32).tolist()
        self.scan_pub.publish(msg)

    def _log(self):
        rates = ', '.join(f'{name} {n / LOG_PERIOD_S:.0f}/s' for name, n in self.seen.items() if n or name != 'pose')
        self.seen = dict.fromkeys(self.seen, 0)
        state = self.latest
        if state is None:
            self.get_logger().warn(f'no scan yet ({rates})')
            return
        self.get_logger().info(
            f'nose {math.degrees(state.nose_up):+.1f} deg, limit {state.speed_limit:.1f} m/s, camera '
            f"{'ok' if state.camera_ok else 'NOT USED'} (last picture {self.depth_age * 1000:.0f} ms old on arrival); {rates}")


def main(args=None):
    rclpy.init(args=args)
    node = RampNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
