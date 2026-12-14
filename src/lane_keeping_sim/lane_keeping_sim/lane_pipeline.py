"""Classical lane detection pipeline (no ROS dependencies, testable offline).

Stages
  1. Inverse perspective mapping: warp the camera frame onto a metric
     bird's-eye grid using the known camera pose (flat-ground assumption).
  2. Segmentation in HLS: yellow centre line by hue/saturation, white edge
     line by a horizontal top-hat on lightness (robust to tree shadows).
  3. Sliding-window search per line, seeded from the previous fit or from a
     column histogram when tracking is lost.
  4. Parallel-lane model fit: both lines share curvature and heading
     (y = a x^2 + b x + c_left / c_right), so a single yellow dash still
     pins the left offset while the solid white line carries the shape.
  5. Plausibility checks (lane width, parallelism), single-line fallback,
     temporal smoothing and confidence estimation.
"""
from dataclasses import dataclass, field
import math
import time

import cv2
import numpy as np

from .camera_model import BirdsEyeGrid, GroundCamera

YELLOW = (0, 210, 255)   # BGR drawing colours
WHITE = (255, 255, 255)
LANE_FILL = (90, 200, 60)


@dataclass
class LineFit:
    coeffs: np.ndarray            # y = c0 x^2 + c1 x + c2
    n_pixels: int
    x_span: tuple

    def y(self, x):
        return np.polyval(self.coeffs, x)


@dataclass
class LaneResult:
    left: LineFit = None
    right: LineFit = None
    center: np.ndarray = None     # coefficients, None when no lane
    lane_width: float = 4.0
    confidence: float = 0.0
    lateral_offset: float = 0.0
    heading_error: float = 0.0
    curvature: float = 0.0
    x_range: tuple = (0.0, 0.0)
    processing_ms: float = 0.0
    windows: list = field(default_factory=list)


@dataclass
class PipelineParams:
    nominal_lane_width: float = 4.0
    min_lane_width: float = 3.2
    max_lane_width: float = 4.8
    yellow_hue: tuple = (12, 40)
    yellow_min_sat: int = 80
    yellow_min_light: int = 60
    white_tophat: int = 22
    white_min_light: int = 95
    white_max_sat: int = 90
    tophat_width_m: float = 0.6
    n_windows: int = 12
    window_margin_m: float = 0.55
    min_window_pixels: int = 8
    min_fit_pixels: int = 25
    smoothing: float = 0.45       # weight of the new measurement
    hold_frames: int = 15         # frames to coast on the last fit
    max_jump_m: float = 0.8       # reject fits that jump further than this at 12 m


class LanePipeline:
    def __init__(self, camera: GroundCamera, grid: BirdsEyeGrid = None, params: PipelineParams = None):
        self.cam = camera
        self.grid = grid or BirdsEyeGrid()
        self.p = params or PipelineParams()
        self.H = camera.ground_homography(self.grid)
        self.size = (self.grid.width, self.grid.height)
        ones = np.full((camera.height, camera.width), 255, np.uint8)
        self.valid = cv2.warpPerspective(ones, self.H, self.size, flags=cv2.INTER_NEAREST) > 0
        k = max(3, int(round(self.p.tophat_width_m / self.grid.resolution)) | 1)
        self.tophat_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1))
        self.prev_left = None
        self.prev_right = None
        self.prev_center = None
        self.lane_width = self.p.nominal_lane_width
        self.missed = 0
        self.debug = {}

    # ------------------------------------------------------------------ stages
    def warp(self, bgr):
        return cv2.warpPerspective(bgr, self.H, self.size, flags=cv2.INTER_LINEAR)

    def segment(self, bev):
        hls = cv2.cvtColor(bev, cv2.COLOR_BGR2HLS)
        h, l, s = hls[..., 0], hls[..., 1], hls[..., 2]
        p = self.p
        yellow = ((h >= p.yellow_hue[0]) & (h <= p.yellow_hue[1]) &
                  (s >= p.yellow_min_sat) & (l >= p.yellow_min_light))
        tophat = cv2.morphologyEx(l, cv2.MORPH_TOPHAT, self.tophat_kernel)
        white = (tophat >= p.white_tophat) & (l >= p.white_min_light) & (s <= p.white_max_sat) & ~yellow
        yellow &= self.valid
        white &= self.valid
        close = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5))
        yellow = cv2.morphologyEx(yellow.astype(np.uint8) * 255, cv2.MORPH_CLOSE, close)
        white = cv2.morphologyEx(white.astype(np.uint8) * 255, cv2.MORPH_CLOSE, close)
        return yellow, white

    def _seed_column(self, mask, prev, y_lo, y_hi):
        g = self.grid
        if prev is not None:
            col, _ = g.to_pixel(g.x_min + 1.0, prev.y(g.x_min + 1.0))
            if 0 <= col < g.width:
                return int(col)
        c_lo, _ = g.to_pixel(0, y_hi)
        c_hi, _ = g.to_pixel(0, y_lo)
        c_lo, c_hi = int(max(0, c_lo)), int(min(g.width, c_hi))
        band = mask[int(g.height * 0.45):, c_lo:c_hi]
        hist = band.sum(axis=0).astype(np.float64)
        if hist.size == 0 or hist.max() <= 0:
            band = mask[:, c_lo:c_hi]
            hist = band.sum(axis=0).astype(np.float64)
            if hist.size == 0 or hist.max() <= 0:
                return None
        hist = np.convolve(hist, np.ones(5) / 5, mode='same')
        return c_lo + int(np.argmax(hist))

    def sliding_windows(self, mask, seed_col, windows_out, guide=None):
        """Walk windows from the near edge to the far edge of the grid.

        Without a guide the window follows the pixels it finds and keeps
        drifting through gaps (dashed lines). With a guide (the previous fit)
        each window is centred on the predicted line plus a learned offset,
        which survives long gaps far better.
        """
        g, p = self.grid, self.p
        rows, cols = mask.nonzero()
        win_h = g.height // p.n_windows
        margin = int(round(p.window_margin_m / g.resolution))
        current = float(seed_col)
        drift = 0.0
        correction = 0.0
        picked = []
        for w in range(p.n_windows):
            r_hi = g.height - w * win_h
            r_lo = r_hi - win_h
            if guide is not None:
                x_mid, _ = g.to_metric(0, 0.5 * (r_lo + r_hi))
                current = float(g.to_pixel(x_mid, guide.y(x_mid))[0]) + correction
            c_lo, c_hi = int(current - margin), int(current + margin)
            idx = np.where((rows >= r_lo) & (rows < r_hi) & (cols >= c_lo) & (cols < c_hi))[0]
            hit = len(idx) >= p.min_window_pixels
            windows_out.append((c_lo, r_lo, c_hi, r_hi, hit))
            if hit:
                picked.append(idx)
                new = float(np.mean(cols[idx]))
                if guide is not None:
                    correction += 0.5 * (new - current)
                else:
                    drift = 0.6 * drift + 0.4 * (new - current)
                current = new
            elif guide is None:
                current += drift
        if not picked:
            return np.empty(0), np.empty(0)
        idx = np.concatenate(picked)
        return rows[idx], cols[idx]

    def fit(self, rows, cols):
        p = self.p
        if len(rows) < p.min_fit_pixels:
            return None
        x, y = self.grid.to_metric(cols, rows)
        span = (float(x.min()), float(x.max()))
        if span[1] - span[0] < 1.5:
            return None
        # Near pixels are sharper than far ones: weight them higher.
        w = np.sqrt(1.0 / np.maximum(x, 1.0))
        if span[1] - span[0] > 6.0 and len(rows) > 2 * p.min_fit_pixels:
            coeffs = np.polyfit(x, y, 2, w=w)
            # A real road cannot bend tighter than ~15 m inside the window.
            if abs(2 * coeffs[0]) > 1 / 15.0:
                coeffs = np.r_[0.0, np.polyfit(x, y, 1, w=w)]
        else:
            coeffs = np.r_[0.0, np.polyfit(x, y, 1, w=w)]
        return LineFit(np.asarray(coeffs, dtype=np.float64), len(rows), span)

    def fit_lane(self, left_px, right_px):
        """Fit both lines with a shared shape when both have enough support."""
        p, g = self.p, self.grid
        n_l, n_r = len(left_px[0]), len(right_px[0])
        if n_l < p.min_fit_pixels or n_r < p.min_fit_pixels:
            return (self.fit(*left_px) if n_l else None), (self.fit(*right_px) if n_r else None)
        xl, yl = g.to_metric(left_px[1], left_px[0])
        xr, yr = g.to_metric(right_px[1], right_px[0])
        x = np.r_[xl, xr]
        y = np.r_[yl, yr]
        is_l = np.r_[np.ones(n_l), np.zeros(n_r)]
        # Balance the two lines so the dashed one is not drowned out.
        w = np.r_[np.full(n_l, 1.0 / n_l), np.full(n_r, 1.0 / n_r)] * np.sqrt(1.0 / np.maximum(x, 1.0))
        span = x.max() - x.min()
        cols = [x * x, x, is_l, 1 - is_l] if span > 6.0 else [x, is_l, 1 - is_l]
        A = np.stack(cols, axis=1) * w[:, None]
        sol, *_ = np.linalg.lstsq(A, y * w, rcond=None)
        if len(sol) == 3:
            sol = np.r_[0.0, sol]
        if abs(2 * sol[0]) > 1 / 15.0:
            sol[0] = 0.0
        a, b, c_l, c_r = sol
        left = LineFit(np.array([a, b, c_l]), n_l, (float(xl.min()), float(xl.max())))
        right = LineFit(np.array([a, b, c_r]), n_r, (float(xr.min()), float(xr.max())))
        return left, right

    # ---------------------------------------------------------------- frame
    def process(self, bgr):
        t0 = time.perf_counter()
        g, p = self.grid, self.p
        bev = self.warp(bgr)
        yellow, white = self.segment(bev)
        windows = []

        # The yellow centre line is unique in the scene, so search it across
        # the whole grid; the white edge line is then expected one lane width
        # to its right (the far-side white edge is another lane's).
        seed_l = self._seed_column(yellow, self.prev_left, -4.5, 4.5)
        left_px = right_px = (np.empty(0), np.empty(0))
        if seed_l is not None:
            left_px = self.sliding_windows(yellow, seed_l, windows, guide=self.prev_left)
        expected = None
        if len(left_px[0]) >= p.min_fit_pixels:
            x, y = g.to_metric(left_px[1], left_px[0])
            expected = float(np.median(y)) - self.lane_width
        if expected is not None and self.prev_right is None:
            seed_r = self._seed_column(white, None, expected - 1.0, expected + 1.0)
        else:
            seed_r = self._seed_column(white, self.prev_right, -3.6, -0.6)
        if seed_r is not None:
            right_px = self.sliding_windows(white, seed_r, windows, guide=self.prev_right)
        left, right = self.fit_lane(left_px, right_px)

        left, right = self._validate(left, right)
        center = None
        if left is not None and right is not None:
            center = (left.coeffs + right.coeffs) / 2.0
            xm = 0.5 * (g.x_min + g.x_max)
            width = float(left.y(xm) - right.y(xm))
            self.lane_width = 0.9 * self.lane_width + 0.1 * width
        elif left is not None:
            center = left.coeffs - np.r_[0, 0, self.lane_width / 2]
        elif right is not None:
            center = right.coeffs + np.r_[0, 0, self.lane_width / 2]

        if center is not None and self.prev_center is not None and self.missed < p.hold_frames:
            # Measurement gate: a lane cannot move sideways by metres between
            # frames, so a big jump means a wrong line was picked up.
            jump = abs(np.polyval(center, 12.0) - np.polyval(self.prev_center, 12.0))
            if jump > p.max_jump_m:
                center, left, right = None, None, None
        if center is not None:
            if self.prev_center is not None:
                center = p.smoothing * center + (1 - p.smoothing) * self.prev_center
            self.prev_center = center
            self.missed = 0
        else:
            self.missed += 1
            if self.missed <= p.hold_frames:
                center = self.prev_center
            else:
                self.prev_center = None
        self.prev_left = left if left is not None else (self.prev_left if self.missed < 3 else None)
        self.prev_right = right if right is not None else (self.prev_right if self.missed < 3 else None)

        res = LaneResult(left=left, right=right, center=center, lane_width=self.lane_width, windows=windows)
        res.confidence = self._confidence(left, right)
        if center is not None:
            spans = [f.x_span for f in (left, right) if f is not None]
            x_lo = min([s[0] for s in spans], default=g.x_min)
            x_hi = max([s[1] for s in spans], default=g.x_max)
            res.x_range = (max(g.x_min, x_lo), min(g.x_max, x_hi))
            a, b, c = center
            x0 = res.x_range[0]
            slope0 = 2 * a * x0 + b
            # Linear extrapolation from the nearest observed point back to the
            # rear axle; a quadratic would amplify noise over that distance.
            res.lateral_offset = -float(np.polyval(center, x0) - slope0 * x0)
            res.heading_error = float(math.atan(slope0))
            xm = 0.5 * sum(res.x_range)
            res.curvature = float(2 * a / (1 + (2 * a * xm + b) ** 2) ** 1.5)
        res.processing_ms = (time.perf_counter() - t0) * 1000.0
        self.debug = {'bev': bev, 'yellow': yellow, 'white': white}
        return res

    def _validate(self, left, right):
        p, g = self.p, self.grid
        if left is None or right is None:
            return left, right
        lo = max(left.x_span[0], right.x_span[0], g.x_min)
        hi = min(max(left.x_span[1], right.x_span[1]), g.x_max)
        xs = np.linspace(lo, max(lo, hi), 3)
        widths = [left.y(x) - right.y(x) for x in xs]
        ok = all(p.min_lane_width <= w <= p.max_lane_width for w in widths)
        ok &= (max(widths) - min(widths)) < 0.9
        if ok:
            return left, right
        # Keep the line that agrees with the previous centre estimate.
        if self.prev_center is not None:
            xm = 0.5 * (g.x_min + g.x_max)
            c_prev = np.polyval(self.prev_center, xm)
            err_l = abs(left.y(xm) - self.lane_width / 2 - c_prev)
            err_r = abs(right.y(xm) + self.lane_width / 2 - c_prev)
            return (left, None) if err_l < err_r else (None, right)
        return (left, None) if left.n_pixels >= right.n_pixels else (None, right)

    def _confidence(self, left, right):
        score = 0.0
        for f in (left, right):
            if f is not None:
                coverage = (f.x_span[1] - f.x_span[0]) / (self.grid.x_max - self.grid.x_min)
                score += 0.5 * min(1.0, f.n_pixels / 250.0) * (0.4 + 0.6 * min(1.0, coverage * 1.4))
        if left is None and right is None and self.prev_center is not None:
            score = max(0.0, 0.5 * (1 - self.missed / max(1, self.p.hold_frames)))
        return float(min(1.0, score))

    # -------------------------------------------------------------- drawing
    def draw_overlay(self, bgr, res):
        out = bgr.copy()
        if res.center is None:
            cv2.putText(out, 'LANE LOST', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (40, 40, 230), 2, cv2.LINE_AA)
            return out
        xs = np.linspace(max(self.grid.x_min, 5.8), self.grid.x_max, 40)
        half = res.lane_width / 2
        yl = res.left.y(xs) if res.left is not None else np.polyval(res.center, xs) + half
        yr = res.right.y(xs) if res.right is not None else np.polyval(res.center, xs) - half
        ul, vl, _ = self.cam.project(xs, yl)
        ur, vr, _ = self.cam.project(xs, yr)
        poly = np.concatenate([np.stack([ul, vl], 1), np.stack([ur, vr], 1)[::-1]]).astype(np.int32)
        layer = out.copy()
        cv2.fillPoly(layer, [poly], LANE_FILL)
        cv2.addWeighted(layer, 0.32, out, 0.68, 0, out)
        for u, v, colour, found in ((ul, vl, YELLOW, res.left is not None), (ur, vr, WHITE, res.right is not None)):
            pts = np.stack([u, v], 1).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(out, [pts], False, colour if found else (150, 150, 150), 3 if found else 1, cv2.LINE_AA)
        uc, vc, _ = self.cam.project(xs, np.polyval(res.center, xs))
        pts = np.stack([uc, vc], 1).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [pts], False, (60, 255, 120), 1, cv2.LINE_AA)
        return out

    def draw_bev(self, res):
        g = self.grid
        bev = self.debug['bev']
        out = (bev * 0.45).astype(np.uint8)
        out[self.debug['yellow'] > 0] = YELLOW
        out[self.debug['white'] > 0] = WHITE
        for c_lo, r_lo, c_hi, r_hi, hit in res.windows:
            cv2.rectangle(out, (c_lo, r_lo), (c_hi, r_hi), (80, 220, 80) if hit else (70, 70, 160), 1)
        xs = np.linspace(g.x_min, g.x_max, 60)
        for f, colour in ((res.left, (40, 140, 255)), (res.right, (255, 170, 40))):
            if f is not None:
                c, r = g.to_pixel(xs, f.y(xs))
                cv2.polylines(out, [np.stack([c, r], 1).astype(np.int32).reshape(-1, 1, 2)], False, colour, 2, cv2.LINE_AA)
        if res.center is not None:
            c, r = g.to_pixel(xs, np.polyval(res.center, xs))
            cv2.polylines(out, [np.stack([c, r], 1).astype(np.int32).reshape(-1, 1, 2)], False, (60, 255, 120), 1, cv2.LINE_AA)
        # metre ticks every 5 m
        for x in range(int(math.ceil(g.x_min / 5) * 5), int(g.x_max) + 1, 5):
            _, r = g.to_pixel(x, 0)
            cv2.line(out, (0, int(r)), (6, int(r)), (180, 180, 180), 1)
            cv2.putText(out, f'{x}m', (8, int(r) + 4), cv2.FONT_HERSHEY_PLAIN, 0.8, (180, 180, 180), 1, cv2.LINE_AA)
        return out
