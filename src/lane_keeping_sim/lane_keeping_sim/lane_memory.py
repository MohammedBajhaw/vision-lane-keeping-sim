"""Short-term memory of the lane centre for estimating the car's own offset.

The camera cannot see the road under the car (the nearest visible ground is
~6.5 m ahead), and extrapolating a polynomial fit back to the rear axle is
biased on curve entries. Instead, near-field centre points are stored in the
odometry frame; a moment later the car drives over them, and the offset is
read directly from those remembered points. Only wheel odometry is used.
"""
from collections import deque
import math

import numpy as np


class LaneMemory:
    def __init__(self, max_points=400, near_window=(-2.5, 2.5), min_points=6):
        self.points = deque(maxlen=max_points)  # (x, y) in odom
        self.near_window = near_window
        self.min_points = min_points

    def add(self, pose, xs, ys):
        """Store base_link points (xs, ys) observed at odometry pose (x, y, yaw)."""
        px, py, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        for x, y in zip(xs, ys):
            self.points.append((px + c * x - s * y, py + s * x + c * y))

    def clear(self):
        self.points.clear()

    def offset(self, pose):
        """Return (lateral_offset, heading_error) of the car, or None."""
        if len(self.points) < self.min_points:
            return None
        px, py, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        pts = np.asarray(self.points)
        dx, dy = pts[:, 0] - px, pts[:, 1] - py
        xb = c * dx + s * dy
        yb = -s * dx + c * dy
        lo, hi = self.near_window
        sel = (xb > lo) & (xb < hi)
        if sel.sum() < self.min_points or np.ptp(xb[sel]) < 1.5:
            return None
        slope, intercept = np.polyfit(xb[sel], yb[sel], 1)
        return -float(intercept), float(math.atan(slope))
