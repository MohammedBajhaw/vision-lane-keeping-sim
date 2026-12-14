"""Pinhole camera looking at a flat ground plane.

All ground coordinates are in base_link: x forward, y left, z up, with the
ground at z = 0. The camera sits at (cam_x, 0, cam_height) and is pitched
down by `pitch` radians (positive = looking down).
"""
from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass
class GroundCamera:
    width: int = 640
    height: int = 480
    fx: float = 381.36
    fy: float = 381.36
    cx: float = 320.5
    cy: float = 240.5
    cam_x: float = 4.15
    cam_height: float = 1.35
    pitch: float = 0.20

    @classmethod
    def from_fov(cls, width, height, hfov, **extrinsics):
        f = (width / 2.0) / math.tan(hfov / 2.0)
        return cls(width=width, height=height, fx=f, fy=f,
                   cx=width / 2.0 + 0.5, cy=height / 2.0 + 0.5, **extrinsics)

    def project(self, x, y):
        """Ground points (base_link) -> pixel coordinates. Returns (u, v, in_front)."""
        x = np.asarray(x, dtype=np.float64) - self.cam_x
        y = np.asarray(y, dtype=np.float64)
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        h = self.cam_height
        zc = x * cp + h * sp          # depth along the optical axis
        yc = -x * sp + h * cp         # image "down"
        xc = -y                       # image "right"
        with np.errstate(divide='ignore', invalid='ignore'):
            u = self.cx + self.fx * xc / zc
            v = self.cy + self.fy * yc / zc
        return u, v, zc > 0.1

    def ground_homography(self, bev):
        """Homography mapping camera pixels onto the bird's-eye-view grid."""
        xs = (bev.x_min + 1.0, bev.x_max - 1.0)
        ys = (-2.5, 2.5)
        ground = [(x, y) for x in xs for y in ys]
        u, v, _ = self.project([g[0] for g in ground], [g[1] for g in ground])
        img_pts = np.float32(np.stack([u, v], axis=1))
        bev_pts = np.float32([bev.to_pixel(x, y) for x, y in ground])
        return cv2.getPerspectiveTransform(img_pts, bev_pts)


@dataclass
class BirdsEyeGrid:
    """Metric top-down grid. Row 0 is the far edge, column 0 is the left edge."""
    x_min: float = 6.5
    x_max: float = 30.0
    y_half: float = 6.0
    resolution: float = 0.05

    @property
    def width(self):
        return int(round(2 * self.y_half / self.resolution))

    @property
    def height(self):
        return int(round((self.x_max - self.x_min) / self.resolution))

    def to_pixel(self, x, y):
        col = (self.y_half - np.asarray(y)) / self.resolution
        row = (self.x_max - np.asarray(x)) / self.resolution
        return col, row

    def to_metric(self, col, row):
        x = self.x_max - np.asarray(row, dtype=np.float64) * self.resolution
        y = self.y_half - np.asarray(col, dtype=np.float64) * self.resolution
        return x, y
