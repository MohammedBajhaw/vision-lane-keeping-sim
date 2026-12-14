"""ROS 2 node: LaneState -> steering and speed commands.

Lateral control is pure pursuit: steer the rear axle along the circular arc
that passes through a look-ahead point on the detected lane centre. The
look-ahead distance grows with speed.

Longitudinal control limits lateral acceleration on curves, scales speed with
detection confidence, and brings the car to a stop if the lane is lost.

Output: cmd_vel (geometry_msgs/Twist) where linear.x is the target speed in
m/s and angular.z is the road-wheel steering angle in rad (ackermann plugin
convention).
"""
import math

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node

from lane_keeping_interfaces.msg import LaneState


class LaneController(Node):
    def __init__(self):
        super().__init__('lane_controller')
        self.declare_parameters('', [
            ('wheelbase', 3.365),
            ('max_speed', 9.0), ('min_speed', 2.5),
            ('max_lateral_accel', 2.2),
            ('max_accel', 1.5), ('max_decel', 4.0),
            ('lookahead_time', 1.1), ('lookahead_min', 8.0), ('lookahead_max', 18.0),
            ('max_steer', 0.6), ('max_steer_rate', 0.9), ('steer_filter', 0.35),
            ('lane_timeout', 1.0), ('min_confidence', 0.15),
            ('rate', 30.0),
        ])
        self.p = {n: self.get_parameter(n).value for n in (
            'wheelbase', 'max_speed', 'min_speed', 'max_lateral_accel', 'max_accel', 'max_decel',
            'lookahead_time', 'lookahead_min', 'lookahead_max', 'max_steer', 'max_steer_rate',
            'steer_filter', 'lane_timeout', 'min_confidence', 'rate')}
        self.add_on_set_parameters_callback(self.on_params)

        self.lane = None
        self.lane_time = None
        self.speed = 0.0
        self.cmd_speed = 0.0
        self.steer = 0.0
        self.curv_filt = 0.0
        self.state = 'WAITING'

        self.pub_cmd = self.create_publisher(Twist, 'cmd_vel', 10)
        self.pub_target = self.create_publisher(PointStamped, 'controller/target', 10)
        self.create_subscription(LaneState, 'lane/state', self.on_lane, 10)
        self.create_subscription(Odometry, 'odom', self.on_odom, 10)
        self.dt = 1.0 / self.p['rate']
        self.create_timer(self.dt, self.step)
        self.get_logger().info(f"pure pursuit controller, max speed {self.p['max_speed']:.1f} m/s")

    def on_params(self, params):
        from rcl_interfaces.msg import SetParametersResult
        for prm in params:
            if prm.name in self.p:
                self.p[prm.name] = prm.value
        return SetParametersResult(successful=True)

    def on_lane(self, msg: LaneState):
        self.lane = msg
        self.lane_time = self.get_clock().now()

    def on_odom(self, msg: Odometry):
        self.speed = msg.twist.twist.linear.x

    # ----------------------------------------------------------- lateral
    def pure_pursuit(self, lane, v):
        p = self.p
        ld = float(np.clip(p['lookahead_time'] * v, p['lookahead_min'], p['lookahead_max']))
        x = float(np.clip(ld, lane.x_min, max(lane.x_min, lane.x_max)))
        y = float(np.polyval(lane.center_coeffs, x))
        dist2 = x * x + y * y
        steer = math.atan2(2.0 * p['wheelbase'] * y, dist2)
        return steer, (x, y)

    # -------------------------------------------------------------- loop
    def step(self):
        p = self.p
        now = self.get_clock().now()
        age = (now - self.lane_time).nanoseconds * 1e-9 if self.lane_time else float('inf')
        lane = self.lane
        usable = lane is not None and age < p['lane_timeout'] and lane.confidence >= p['min_confidence']

        if usable:
            self.state = 'TRACKING'
            v = max(self.speed, 0.5)
            steer_target, target = self.pure_pursuit(lane, v)
            self.curv_filt = 0.8 * self.curv_filt + 0.2 * abs(lane.curvature)
            # Path curvature implied by the steering command is a good second
            # estimate of how sharp the road is right now.
            k_cmd = abs(math.tan(steer_target)) / p['wheelbase']
            k = max(self.curv_filt, k_cmd, 1e-3)
            v_curve = math.sqrt(p['max_lateral_accel'] / k)
            v_target = min(p['max_speed'], v_curve)
            v_target *= 0.55 + 0.45 * min(1.0, lane.confidence / 0.6)
            v_target = max(v_target, p['min_speed'])
            pt = PointStamped()
            pt.header.stamp = now.to_msg()
            pt.header.frame_id = 'base_link'
            pt.point.x, pt.point.y = float(target[0]), float(target[1])
            self.pub_target.publish(pt)
        else:
            self.state = 'WAITING' if lane is None else 'LANE_LOST'
            steer_target = self.steer
            v_target = 0.0

        steer_target = float(np.clip(steer_target, -p['max_steer'], p['max_steer']))
        filt = self.steer + p['steer_filter'] * (steer_target - self.steer)
        max_d = p['max_steer_rate'] * self.dt
        self.steer += float(np.clip(filt - self.steer, -max_d, max_d))

        dv = v_target - self.cmd_speed
        self.cmd_speed += float(np.clip(dv, -p['max_decel'] * self.dt, p['max_accel'] * self.dt))

        cmd = Twist()
        cmd.linear.x = self.cmd_speed
        cmd.angular.z = self.steer
        self.pub_cmd.publish(cmd)


def main():
    rclpy.init()
    node = LaneController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.pub_cmd.publish(Twist())
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
