"""ROS 2 node: camera image -> LaneState + debug images.

Subscribes
  front_camera/image_raw    sensor_msgs/Image
  front_camera/camera_info  sensor_msgs/CameraInfo (intrinsics, read once)
  odom                      nav_msgs/Odometry (wheel odometry, for the lane memory)
Publishes
  lane/state                lane_keeping_interfaces/LaneState
  lane/center_path          nav_msgs/Path (base_link) for RViz
  lane/overlay              sensor_msgs/Image, camera view with the lane drawn
  lane/birdseye             sensor_msgs/Image, IPM view with sliding windows
"""
import math

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from lane_keeping_interfaces.msg import LaneState

from .camera_model import BirdsEyeGrid, GroundCamera
from .image_utils import from_bgr, to_bgr
from .lane_memory import LaneMemory
from .lane_pipeline import LanePipeline, PipelineParams


class LaneDetector(Node):
    def __init__(self):
        super().__init__('lane_detector')
        self.declare_parameters('', [
            ('camera.x', 4.15), ('camera.height', 1.35), ('camera.pitch', 0.20),
            ('camera.hfov', 1.3962634), ('camera.width', 640), ('camera.height_px', 480),
            ('bev.x_min', 6.5), ('bev.x_max', 30.0), ('bev.y_half', 6.0), ('bev.resolution', 0.05),
            ('lane_width', 4.0),
            ('white_tophat', 22), ('white_min_light', 95), ('yellow_min_sat', 80),
            ('smoothing', 0.45), ('hold_frames', 15),
            ('publish_debug', True),
        ])
        gp = self.get_parameter
        self.cam = GroundCamera.from_fov(
            gp('camera.width').value, gp('camera.height_px').value, gp('camera.hfov').value,
            cam_x=gp('camera.x').value, cam_height=gp('camera.height').value, pitch=gp('camera.pitch').value)
        self.grid = BirdsEyeGrid(gp('bev.x_min').value, gp('bev.x_max').value,
                                 gp('bev.y_half').value, gp('bev.resolution').value)
        self.params = PipelineParams(
            nominal_lane_width=gp('lane_width').value, white_tophat=gp('white_tophat').value,
            white_min_light=gp('white_min_light').value, yellow_min_sat=gp('yellow_min_sat').value,
            smoothing=gp('smoothing').value, hold_frames=gp('hold_frames').value)
        self.pipeline = LanePipeline(self.cam, self.grid, self.params)
        self.publish_debug = gp('publish_debug').value
        self.have_info = False
        self.memory = LaneMemory()
        self.pose = None

        self.pub_state = self.create_publisher(LaneState, 'lane/state', 10)
        self.pub_path = self.create_publisher(Path, 'lane/center_path', 10)
        self.pub_overlay = self.create_publisher(Image, 'lane/overlay', 2)
        self.pub_bev = self.create_publisher(Image, 'lane/birdseye', 2)
        self.create_subscription(CameraInfo, 'front_camera/camera_info', self.on_info, qos_profile_sensor_data)
        self.create_subscription(Image, 'front_camera/image_raw', self.on_image, qos_profile_sensor_data)
        self.create_subscription(Odometry, 'odom', self.on_odom, 20)
        self.frames = 0
        self.get_logger().info('lane detector ready: IPM %dx%d px, %.1f-%.1f m ahead' % (
            self.grid.width, self.grid.height, self.grid.x_min, self.grid.x_max))

    def on_info(self, msg: CameraInfo):
        if self.have_info:
            return
        k = msg.k
        if k[0] > 0 and (abs(k[0] - self.cam.fx) > 0.5 or msg.width != self.cam.width):
            self.cam.fx, self.cam.fy, self.cam.cx, self.cam.cy = k[0], k[4], k[2], k[5]
            self.cam.width, self.cam.height = msg.width, msg.height
            self.pipeline = LanePipeline(self.cam, self.grid, self.params)
            self.get_logger().info(f'intrinsics updated from camera_info: fx={k[0]:.1f}')
        self.have_info = True

    def on_odom(self, msg: Odometry):
        q = msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.pose = (msg.pose.pose.position.x, msg.pose.pose.position.y, yaw)

    def update_memory(self, res):
        """Remember fresh near-field centre points; read the offset under the car."""
        if self.pose is None:
            return None
        fresh = (res.left is not None or res.right is not None) and res.confidence > 0.3
        if fresh:
            xs = np.linspace(res.x_range[0], res.x_range[0] + 1.0, 3)
            self.memory.add(self.pose, xs, np.polyval(res.center, xs))
        elif res.center is None:
            self.memory.clear()
        return self.memory.offset(self.pose)

    def on_image(self, msg: Image):
        frame = to_bgr(msg)
        res = self.pipeline.process(frame)

        st = LaneState()
        st.header.stamp = msg.header.stamp
        st.header.frame_id = 'base_link'
        st.left_detected = res.left is not None
        st.right_detected = res.right is not None
        st.confidence = res.confidence
        st.lane_width = float(res.lane_width)
        st.processing_ms = float(res.processing_ms)
        if res.center is not None:
            st.center_coeffs = [float(c) for c in res.center]
            st.x_min, st.x_max = float(res.x_range[0]), float(res.x_range[1])
            st.lateral_offset = res.lateral_offset
            st.heading_error = res.heading_error
            remembered = self.update_memory(res)
            if remembered is not None:
                st.lateral_offset, st.heading_error = remembered
            st.curvature = res.curvature
        else:
            st.confidence = 0.0
            self.memory.clear()
        self.pub_state.publish(st)

        if res.center is not None:
            path = Path()
            path.header = st.header
            for x in np.linspace(0.0, self.grid.x_max, 30):
                ps = PoseStamped()
                ps.header = st.header
                ps.pose.position.x = float(x)
                ps.pose.position.y = float(np.polyval(res.center, x))
                yaw = math.atan(2 * res.center[0] * x + res.center[1])
                ps.pose.orientation.z = math.sin(yaw / 2)
                ps.pose.orientation.w = math.cos(yaw / 2)
                path.poses.append(ps)
            self.pub_path.publish(path)

        if self.publish_debug and (self.pub_overlay.get_subscription_count() or self.pub_bev.get_subscription_count()):
            self.pub_overlay.publish(from_bgr(self.pipeline.draw_overlay(frame, res), msg.header))
            self.pub_bev.publish(from_bgr(self.pipeline.draw_bev(res), msg.header))

        self.frames += 1
        if self.frames % 300 == 0:
            self.get_logger().info(f'frame {self.frames}: conf {res.confidence:.2f}, '
                                   f'offset {res.lateral_offset:+.2f} m, {res.processing_ms:.1f} ms')


def main():
    rclpy.init()
    node = LaneDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
