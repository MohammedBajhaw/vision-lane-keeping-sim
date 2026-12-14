"""ROS 2 node: compose a single dashboard image from the whole stack.

Layout (1280 x 720):
  camera overlay | bird's-eye view | telemetry panel
  cross-track error strip chart (ground truth vs vision estimate)

Publishes hud/image (sensor_msgs/Image). View it with rqt_image_view.
"""
from collections import deque
import json
import math
import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import Image
from std_msgs.msg import Float32, String

from lane_keeping_interfaces.msg import LaneState

from .image_utils import from_bgr, to_bgr

# Palette (BGR). Series colours are a CVD-checked blue/orange pair.
BG = (29, 22, 16)
PANEL = (40, 31, 24)
RULE = (71, 55, 42)
INK = (243, 237, 230)
MUTED = (181, 163, 147)
ACCENT = (0, 179, 242)
TRUTH = (229, 135, 57)
ESTIMATE = (38, 89, 217)
GOOD = (94, 197, 34)
WARN = (11, 158, 245)
BAD = (68, 68, 239)

FONT = cv2.FONT_HERSHEY_SIMPLEX
W, H = 1280, 720
CAM_W, CAM_H = 640, 480
CHART_SECONDS = 30.0


def text(img, s, org, scale=0.5, color=INK, thick=1):
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


class Hud(Node):
    def __init__(self):
        super().__init__('lane_hud')
        self.declare_parameter('rate', 15.0)
        self.declare_parameter('departure_threshold', 0.75)
        self.dep_thr = self.get_parameter('departure_threshold').value
        self.overlay = None
        self.bev = None
        self.lane = None
        self.cmd = Twist()
        self.speed = 0.0
        self.cte = float('nan')
        self.summary = {}
        self.hist = deque()

        self.create_subscription(Image, 'lane/overlay', lambda m: setattr(self, 'overlay', m), 2)
        self.create_subscription(Image, 'lane/birdseye', lambda m: setattr(self, 'bev', m), 2)
        self.create_subscription(LaneState, 'lane/state', lambda m: setattr(self, 'lane', m), 10)
        self.create_subscription(Twist, 'cmd_vel', lambda m: setattr(self, 'cmd', m), 10)
        self.create_subscription(Odometry, 'odom', self.on_odom, 10)
        self.create_subscription(Float32, 'eval/cross_track_error', lambda m: setattr(self, 'cte', m.data), 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, 'eval/summary', self.on_summary, latched)
        self.pub = self.create_publisher(Image, 'hud/image', 2)
        self.create_timer(1.0 / self.get_parameter('rate').value, self.render)

    def on_odom(self, msg):
        self.speed = msg.twist.twist.linear.x

    def on_summary(self, msg):
        try:
            self.summary = json.loads(msg.data)
        except ValueError:
            pass

    # ------------------------------------------------------------ render
    def render(self):
        now = time.monotonic()
        est = self.lane.lateral_offset if self.lane is not None and self.lane.confidence > 0 else float('nan')
        self.hist.append((now, self.cte, est))
        while self.hist and now - self.hist[0][0] > CHART_SECONDS:
            self.hist.popleft()

        img = np.full((H, W, 3), BG, np.uint8)
        if self.overlay is not None:
            img[:CAM_H, :CAM_W] = cv2.resize(to_bgr(self.overlay), (CAM_W, CAM_H))
        else:
            text(img, 'waiting for camera...', (220, 240), 0.7, MUTED)
        text(img, 'FRONT CAMERA', (12, 22), 0.5, INK, 1)

        bev_w = 0
        if self.bev is not None:
            b = to_bgr(self.bev)
            bev_w = int(round(b.shape[1] * CAM_H / b.shape[0]))
            img[:CAM_H, CAM_W:CAM_W + bev_w] = cv2.resize(b, (bev_w, CAM_H), interpolation=cv2.INTER_NEAREST)
            text(img, "BIRD'S-EYE", (CAM_W + 8, 22), 0.45, INK)
        x0 = CAM_W + max(bev_w, 245)
        self.panel(img, x0)
        self.chart(img, 0, CAM_H, W, H - CAM_H)
        self.pub.publish(from_bgr(img))

    def panel(self, img, x0):
        cv2.rectangle(img, (x0, 0), (W, CAM_H), PANEL, -1)
        cv2.line(img, (x0, 0), (x0, CAM_H), RULE, 1)
        x = x0 + 18
        text(img, 'VISION LANE KEEPING', (x, 28), 0.5, ACCENT, 1)

        kmh = self.speed * 3.6
        text(img, f'{kmh:5.1f}', (x, 82), 1.5, INK, 2)
        text(img, 'km/h', (x + 150, 82), 0.55, MUTED)
        text(img, f'target {self.cmd.linear.x * 3.6:4.1f}', (x + 150, 60), 0.45, MUTED)

        # steering gauge
        cx, cy, r = W - 70, 70, 42
        cv2.ellipse(img, (cx, cy), (r, r), 0, 180, 360, RULE, 3, cv2.LINE_AA)
        a = float(np.clip(self.cmd.angular.z / 0.6, -1, 1)) * math.pi / 2
        tip = (int(cx - r * math.sin(a)), int(cy - r * math.cos(a)))
        cv2.line(img, (cx, cy), tip, ACCENT, 3, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), 4, ACCENT, -1, cv2.LINE_AA)
        text(img, f'{math.degrees(self.cmd.angular.z):+5.1f} deg', (cx - 44, cy + 24), 0.45, INK)
        text(img, 'STEER', (cx - 22, cy + 42), 0.38, MUTED)

        y = 128
        lane = self.lane
        rows = []
        if lane is not None:
            radius = 1.0 / abs(lane.curvature) if abs(lane.curvature) > 1e-4 else float('inf')
            rows = [
                ('Offset (vision)', f'{lane.lateral_offset:+.2f} m'),
                ('Offset (truth)', f'{self.cte:+.2f} m' if not math.isnan(self.cte) else '--'),
                ('Heading error', f'{math.degrees(lane.heading_error):+.1f} deg'),
                ('Curve radius', f'{radius:.0f} m' if radius < 2000 else 'straight'),
                ('Lane width', f'{lane.lane_width:.2f} m'),
                ('Detector', f'{lane.processing_ms:.1f} ms'),
            ]
        for label, val in rows:
            text(img, label, (x, y), 0.48, MUTED)
            text(img, val, (W - 150, y), 0.52, INK)
            y += 26

        # line chips + confidence bar
        y += 6
        conf = lane.confidence if lane is not None else 0.0
        for i, (name, ok, col) in enumerate((('YELLOW L', lane is not None and lane.left_detected, (0, 210, 255)),
                                             ('WHITE R', lane is not None and lane.right_detected, (240, 240, 240)))):
            bx = x + i * 120
            cv2.rectangle(img, (bx, y - 16), (bx + 108, y + 6), col if ok else RULE, 1 if not ok else -1)
            text(img, name if ok else name + ' --', (bx + 8, y), 0.42, (20, 20, 20) if ok else MUTED)
        y += 30
        text(img, 'Confidence', (x, y), 0.48, MUTED)
        bw = W - 150 - 18 - (x + 110)
        bx = x + 110
        cv2.rectangle(img, (bx, y - 11), (bx + bw, y + 1), RULE, -1)
        ccol = GOOD if conf > 0.55 else WARN if conf > 0.25 else BAD
        cv2.rectangle(img, (bx, y - 11), (bx + int(bw * conf), y + 1), ccol, -1)
        text(img, f'{conf:.2f}', (W - 150, y), 0.52, INK)

        # lap block
        y += 34
        cv2.line(img, (x, y - 18), (W - 18, y - 18), RULE, 1)
        cur = self.summary.get('current', {})
        laps = self.summary.get('laps', [])
        text(img, f"LAP {cur.get('lap', 1)}", (x, y + 4), 0.6, INK, 2)
        text(img, f"{cur.get('lap_time_s', 0.0):6.1f} s", (W - 150, y + 4), 0.55, INK)
        y += 18
        prog = float(cur.get('progress', 0.0))
        cv2.rectangle(img, (x, y), (W - 18, y + 6), RULE, -1)
        cv2.rectangle(img, (x, y), (x + int((W - 18 - x) * min(prog, 1.0)), y + 6), ACCENT, -1)
        y += 28
        text(img, 'RMS error this lap', (x, y), 0.45, MUTED)
        text(img, f"{cur.get('rms_cte_m', 0.0):.3f} m", (W - 150, y), 0.5, INK)
        y += 22
        dep = cur.get('departures', 0)
        text(img, 'Lane departures', (x, y), 0.45, MUTED)
        text(img, f'{dep}', (W - 150, y), 0.5, BAD if dep else GOOD)
        if laps:
            last = laps[-1]
            y += 22
            text(img, 'Last lap', (x, y), 0.45, MUTED)
            text(img, f"{last['time_s']:.1f} s / {last['rms_cte_m']:.3f} m", (W - 150, y), 0.45, INK)

    def chart(self, img, x0, y0, w, h):
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), BG, -1)
        cv2.line(img, (x0, y0), (x0 + w, y0), RULE, 1)
        left, right, top, bottom = x0 + 64, x0 + w - 90, y0 + 40, y0 + h - 26
        y_max = 1.0

        def ymap(v):
            return int(round((top + bottom) / 2 - (v / y_max) * (bottom - top) / 2))

        text(img, 'LATERAL ERROR (m)', (x0 + 12, y0 + 24), 0.48, INK)
        for v in (-1.0, -0.5, 0.0, 0.5, 1.0):
            yy = ymap(v)
            cv2.line(img, (left, yy), (right, yy), RULE if v else (95, 78, 62), 1)
            text(img, f'{v:+.1f}' if v else ' 0.0', (x0 + 14, yy + 4), 0.4, MUTED)
        for v in (-self.dep_thr, self.dep_thr):
            yy = ymap(v)
            for xx in range(left, right, 12):
                cv2.line(img, (xx, yy), (min(xx + 6, right), yy), (60, 60, 150), 1)
        text(img, 'lane line', (right + 6, ymap(self.dep_thr) + 4), 0.38, MUTED)
        for s in range(0, int(CHART_SECONDS) + 1, 5):
            xx = int(right - s / CHART_SECONDS * (right - left))
            text(img, f'-{s}s' if s else 'now', (xx - 12, bottom + 18), 0.38, MUTED)

        # legend
        lx = x0 + 230
        for label, col in (('ground truth', TRUTH), ('vision estimate', ESTIMATE)):
            cv2.line(img, (lx, y0 + 19), (lx + 22, y0 + 19), col, 2, cv2.LINE_AA)
            text(img, label, (lx + 30, y0 + 24), 0.45, INK)
            lx += 190

        if len(self.hist) < 2:
            return
        now = self.hist[-1][0]
        for k, col in ((1, TRUTH), (2, ESTIMATE)):
            seg = []
            for item in self.hist:
                v = item[k]
                if v is None or math.isnan(v):
                    if len(seg) > 1:
                        cv2.polylines(img, [np.array(seg, np.int32)], False, col, 2, cv2.LINE_AA)
                    seg = []
                    continue
                xx = int(right - (now - item[0]) / CHART_SECONDS * (right - left))
                seg.append((xx, ymap(float(np.clip(v, -y_max, y_max)))))
            if len(seg) > 1:
                cv2.polylines(img, [np.array(seg, np.int32)], False, col, 2, cv2.LINE_AA)
            last = self.hist[-1][k]
            if last is not None and not math.isnan(last):
                yy = ymap(float(np.clip(last, -y_max, y_max)))
                cv2.circle(img, (right, yy), 4, col, -1, cv2.LINE_AA)
                text(img, f'{last:+.2f}', (right + 8, yy + 4 + (10 if k == 2 else -4)), 0.42, INK)


def main():
    rclpy.init()
    node = Hud()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
