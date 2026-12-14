"""ROS 2 node: score the driving against the ground-truth lane centre.

The driving stack never sees ground truth; this node only measures it.

Subscribes  ground_truth/odom (world frame, from gazebo_ros_p3d)
            lane/state, cmd_vel
Publishes   eval/cross_track_error  std_msgs/Float32  [m], +left of lane centre
            eval/heading_error      std_msgs/Float32  [rad]
            eval/summary            std_msgs/String   JSON with lap statistics
            track/lane_center       nav_msgs/Path     (latched, frame `odom`)
Writes      a CSV log per run under log_dir.
"""
import csv
import json
import math
import os
import time

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Float32, String

from lane_keeping_interfaces.msg import LaneState


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Evaluator(Node):
    def __init__(self):
        super().__init__('lane_evaluator')
        share = get_package_share_directory('lane_keeping_sim')
        self.declare_parameters('', [
            ('centerline_csv', os.path.join(share, 'config', 'track_centerline.csv')),
            ('departure_threshold', 0.75),
            ('log_dir', os.path.expanduser('~/.ros/lane_keeping_logs')),
        ])
        path = self.get_parameter('centerline_csv').value
        data = np.loadtxt(path, delimiter=',', skiprows=1)
        self.s, self.xy, self.heading = data[:, 0], data[:, 1:3], data[:, 3]
        self.length = float(self.s[-1] + np.linalg.norm(self.xy[0] - self.xy[-1]))
        self.dep_thr = self.get_parameter('departure_threshold').value

        self.idx = None
        self.lap = 0
        self.lap_start = None
        self.last_s = None
        self.dist_in_lap = 0.0
        self.lap_cte = []
        self.departures = 0
        self.outside = False
        self.laps = []
        self.lane_offset = float('nan')
        self.steer = 0.0
        self.t = 0.0
        self.probe_x = 10.0
        self.lane_y10 = float('nan')

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_cte = self.create_publisher(Float32, 'eval/cross_track_error', 10)
        self.pub_head = self.create_publisher(Float32, 'eval/heading_error', 10)
        self.pub_summary = self.create_publisher(String, 'eval/summary', latched)
        self.pub_track = self.create_publisher(Path, 'track/lane_center', latched)
        self.create_subscription(Odometry, 'ground_truth/odom', self.on_odom, 20)
        self.create_subscription(LaneState, 'lane/state', self.on_lane, 10)
        self.create_subscription(Twist, 'cmd_vel', self.on_cmd, 10)
        self.publish_track()

        log_dir = self.get_parameter('log_dir').value
        os.makedirs(log_dir, exist_ok=True)
        self.log_path = os.path.join(log_dir, time.strftime('run_%Y%m%d_%H%M%S.csv'))
        self.log_file = open(self.log_path, 'w', newline='')
        self.log = csv.writer(self.log_file)
        self.log.writerow(['t', 'x', 'y', 'yaw', 'speed', 'steer_cmd', 'cte_true', 'heading_err_true',
                           'offset_estimated', 'lane_y10_true', 'lane_y10_est', 'lap'])
        self.publish_summary()
        self.create_timer(0.5, self.publish_summary)
        self.get_logger().info(f'track {self.length:.1f} m loaded, logging to {self.log_path}')

    def publish_track(self):
        msg = Path()
        msg.header.frame_id = 'odom'
        for (x, y), h in zip(self.xy[::5], self.heading[::5]):
            ps = PoseStamped()
            ps.header.frame_id = 'odom'
            ps.pose.position.x, ps.pose.position.y = float(x), float(y)
            ps.pose.orientation.z, ps.pose.orientation.w = math.sin(h / 2), math.cos(h / 2)
            msg.poses.append(ps)
        self.pub_track.publish(msg)

    def on_lane(self, msg: LaneState):
        ok = msg.confidence > 0
        self.lane_offset = msg.lateral_offset if ok else float('nan')
        self.lane_y10 = float(np.polyval(msg.center_coeffs, self.probe_x)) if ok else float('nan')

    def true_lane_y(self, p, yaw, i, x_probe):
        """Lateral position of the true lane centre x_probe metres ahead, in base_link."""
        n = len(self.xy)
        ahead = self.xy[(i + np.arange(0, 120)) % n] - p
        c, s = math.cos(yaw), math.sin(yaw)
        xb = c * ahead[:, 0] + s * ahead[:, 1]
        yb = -s * ahead[:, 0] + c * ahead[:, 1]
        return float(np.interp(x_probe, xb, yb))

    def on_cmd(self, msg: Twist):
        self.steer = msg.angular.z

    def nearest(self, p):
        n = len(self.xy)
        if self.idx is None:
            cand = np.arange(n)
        else:
            cand = (self.idx + np.arange(-60, 120)) % n
        d = np.linalg.norm(self.xy[cand] - p, axis=1)
        k = int(np.argmin(d))
        self.idx = int(cand[k])
        if d[k] > 8.0:          # lost the local window (e.g. after a reset)
            self.idx = int(np.argmin(np.linalg.norm(self.xy - p, axis=1)))
        return self.idx

    def on_odom(self, msg: Odometry):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.t = t
        pos = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        p = np.array([pos.x, pos.y])
        i = self.nearest(p)
        h = self.heading[i]
        d = p - self.xy[i]
        cte = float(-math.sin(h) * d[0] + math.cos(h) * d[1])
        herr = float(wrap(yaw - h))
        vx, vy = msg.twist.twist.linear.x, msg.twist.twist.linear.y
        speed = math.hypot(vx, vy)

        s = float(self.s[i] + math.cos(h) * d[0] + math.sin(h) * d[1])
        if self.last_s is None:
            self.last_s, self.lap_start = s, t
        ds = s - self.last_s
        if ds < -self.length / 2:
            ds += self.length
        elif ds > self.length / 2:
            ds -= self.length
        self.last_s = s
        if speed > 0.3:
            self.dist_in_lap += ds
            self.lap_cte.append(cte)
            outside = abs(cte) > self.dep_thr
            if outside and not self.outside:
                self.departures += 1
                self.get_logger().warn(f'lane departure #{self.departures}: cte {cte:+.2f} m')
            self.outside = outside
        if self.dist_in_lap >= self.length:
            self.finish_lap(t)

        self.pub_cte.publish(Float32(data=cte))
        self.pub_head.publish(Float32(data=herr))
        self.log.writerow([f'{t:.3f}', f'{pos.x:.3f}', f'{pos.y:.3f}', f'{yaw:.4f}', f'{speed:.3f}',
                           f'{self.steer:.4f}', f'{cte:.4f}', f'{herr:.4f}', f'{self.lane_offset:.4f}',
                           f'{self.true_lane_y(p, yaw, i, self.probe_x):.4f}', f'{self.lane_y10:.4f}', self.lap])

    def finish_lap(self, t):
        cte = np.array(self.lap_cte)
        lap = {
            'lap': self.lap + 1,
            'time_s': round(t - self.lap_start, 2),
            'avg_speed_kmh': round(self.length / max(t - self.lap_start, 1e-3) * 3.6, 1),
            'rms_cte_m': round(float(np.sqrt(np.mean(cte ** 2))), 3),
            'max_cte_m': round(float(np.max(np.abs(cte))), 3),
            'departures': self.departures,
        }
        self.laps.append(lap)
        self.get_logger().info('LAP %(lap)d  %(time_s).1f s  avg %(avg_speed_kmh).1f km/h  '
                               'RMS CTE %(rms_cte_m).3f m  max %(max_cte_m).2f m  departures %(departures)d' % lap)
        self.lap += 1
        self.lap_start = t
        self.dist_in_lap -= self.length
        self.lap_cte = []
        self.departures = 0
        self.log_file.flush()
        self.publish_summary()

    def publish_summary(self):
        cte = np.array(self.lap_cte) if self.lap_cte else np.zeros(1)
        current = {
            'lap': self.lap + 1,
            'lap_time_s': round(self.t - self.lap_start, 1) if self.lap_start is not None else 0.0,
            'progress': round(max(0.0, self.dist_in_lap) / self.length, 3),
            'rms_cte_m': round(float(np.sqrt(np.mean(cte ** 2))), 3),
            'departures': self.departures,
        }
        self.pub_summary.publish(String(data=json.dumps(
            {'current': current, 'laps': self.laps, 'log': self.log_path})))

    def destroy_node(self):
        self.log_file.close()
        super().destroy_node()


def main():
    rclpy.init()
    node = Evaluator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
