"""ROS 2 side of the Nav2 baseline: the simulator publishes /clock, /scan, /odom and TF like a robot driver would,
and reads /cmd_vel. Nav2 and slam_toolbox run in their own pixi environment (scripts/nav2) as separate processes.

Needs system ROS 2 Jazzy on PYTHONPATH / LD_LIBRARY_PATH (scripts/nav2/run_nav2_eval.sh sets both).
"""
import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist, TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Empty
from tf2_msgs.msg import TFMessage

N_BEAMS = 360


def _stamp(t: float):
    sec = int(t)
    return sec, int((t - sec) * 1e9)


def scan_from_points(pts: np.ndarray, ok: np.ndarray, sensor_xy: np.ndarray, yaw: float, z_min: float = 0.10,
                     z_max: float = 1.8, r_max: float = 10.0) -> np.ndarray:
    """2D scan (360 beams, 1 deg, base frame) from the head lidar's world returns: the nearest return per beam
    among points between z_min and z_max above the floor (the floor itself is not an obstacle)."""
    p = pts[ok]
    p = p[(p[:, 2] > z_min) & (p[:, 2] < z_max)]
    ranges = np.full(N_BEAMS, np.inf, dtype=np.float32)
    if len(p):
        d = p[:, :2] - sensor_xy[None]
        r = np.hypot(d[:, 0], d[:, 1])
        a = np.arctan2(d[:, 1], d[:, 0]) - yaw
        a = (a + math.pi) % (2 * math.pi) - math.pi
        k = np.clip(((a + math.pi) / (2 * math.pi) * N_BEAMS).astype(int), 0, N_BEAMS - 1)
        good = r < r_max
        np.minimum.at(ranges, k[good], r[good].astype(np.float32))
    return ranges


class Nav2Bridge:
    def __init__(self, dt: float, domain_id: int | None = None):
        if not rclpy.ok():
            rclpy.init()
        self.node = Node("sim_bridge", parameter_overrides=[])
        self.dt = dt
        self.map_tf = False
        n = self.node
        self.clock_pub = n.create_publisher(Clock, "/clock", 10)
        self.scan_pub = n.create_publisher(LaserScan, "/scan", 10)
        self.odom_pub = n.create_publisher(Odometry, "/odom", 10)
        self.tf_pub = n.create_publisher(TFMessage, "/tf", 10)
        self.goal_pub = n.create_publisher(PoseStamped, "/goal_pose", 10)
        self.init_pub = n.create_publisher(PoseWithCovarianceStamped, "/initialpose", 10)
        self.reset_pub = n.create_publisher(Empty, "/sim/reset", 10)
        self.cmd = np.zeros(3, dtype=np.float32)
        self.cmd_t = -1e9
        self.n_cmd = 0
        self.t = 0.0
        n.create_subscription(Twist, "/cmd_vel", self._on_cmd, 10)

    def _on_cmd(self, m: Twist):
        self.cmd = np.array([m.linear.x, m.linear.y, m.angular.z], dtype=np.float32)
        self.cmd_t = self.t
        self.n_cmd += 1

    def spin(self, wall_s: float = 0.0):
        end = time.monotonic() + wall_s
        rclpy.spin_once(self.node, timeout_sec=0.0)
        while time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.005)

    def publish(self, t: float, ranges: np.ndarray, odom_xy, odom_yaw: float, vel):
        """One sim step of sensor data at time t: clock, odom -> base_link transform and odometry first, then the scan
        (so the transform is already there when slam_toolbox / AMCL receive the scan)."""
        self.t = t
        sec, nsec = _stamp(t)
        c = Clock()
        c.clock.sec, c.clock.nanosec = sec, nsec
        self.clock_pub.publish(c)
        qz, qw = math.sin(odom_yaw / 2), math.cos(odom_yaw / 2)
        tf = TransformStamped()
        tf.header.frame_id = "odom"
        tf.header.stamp.sec, tf.header.stamp.nanosec = sec, nsec
        tf.child_frame_id = "base_link"
        tf.transform.translation.x, tf.transform.translation.y = float(odom_xy[0]), float(odom_xy[1])
        tf.transform.rotation.z, tf.transform.rotation.w = qz, qw
        tfs = [tf]
        if self.map_tf:
            m = TransformStamped()
            m.header.frame_id = "map"
            m.header.stamp = tf.header.stamp
            m.child_frame_id = "odom"
            m.transform.rotation.w = 1.0
            tfs.append(m)
        self.tf_pub.publish(TFMessage(transforms=tfs))
        o = Odometry()
        o.header = tf.header
        o.child_frame_id = "base_link"
        o.pose.pose.position.x, o.pose.pose.position.y = float(odom_xy[0]), float(odom_xy[1])
        o.pose.pose.orientation.z, o.pose.pose.orientation.w = qz, qw
        o.twist.twist.linear.x, o.twist.twist.linear.y, o.twist.twist.angular.z = (float(v) for v in vel)
        self.odom_pub.publish(o)
        s = LaserScan()
        s.header.frame_id = "base_link"
        s.header.stamp.sec, s.header.stamp.nanosec = sec, nsec
        s.angle_min, s.angle_max = -math.pi, math.pi - 2 * math.pi / N_BEAMS
        s.angle_increment = 2 * math.pi / N_BEAMS
        s.range_min, s.range_max = 0.15, 10.0
        s.scan_time = self.dt
        s.time_increment = 0.0
        s.ranges = [float(r) for r in ranges]
        self.scan_pub.publish(s)
        self.spin(0.0)

    def read_cmd(self, wall_s: float = 0.05, max_age: float = 1.0) -> np.ndarray:
        """Let Nav2 answer (a few ms of wall time), then return its latest velocity command; zero when it is stale."""
        self.spin(wall_s)
        if self.t - self.cmd_t > max_age:
            return np.zeros(3, dtype=np.float32)
        return self.cmd.copy()

    def pose_msg(self, xy, yaw, t, with_cov=False):
        sec, nsec = _stamp(t)
        m = PoseWithCovarianceStamped() if with_cov else PoseStamped()
        m.header.frame_id = "map"
        m.header.stamp.sec, m.header.stamp.nanosec = sec, nsec
        p = m.pose.pose if with_cov else m.pose
        p.position.x, p.position.y = float(xy[0]), float(xy[1])
        p.orientation.z, p.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        if with_cov:
            m.pose.covariance[0] = m.pose.covariance[7] = 0.05
            m.pose.covariance[35] = 0.03
        return m

    def set_initial_pose(self, xy, yaw, t):
        self.init_pub.publish(self.pose_msg(xy, yaw, t, with_cov=True))

    def send_goal(self, xy, yaw, t):
        self.goal_pub.publish(self.pose_msg(xy, yaw, t))

    def episode_reset(self):
        self.cmd[:] = 0.0
        self.cmd_t = -1e9
        self.reset_pub.publish(Empty())

    def close(self):
        self.node.destroy_node()
        rclpy.shutdown()
