#!/usr/bin/env python3
"""Generate the race-track assets used by the lane keeping simulation.

Outputs (relative to the package root):
  models/race_track/meshes/track.{obj,mtl,jpg}  textured ground mesh
  config/track_centerline.csv                    ground-truth lane centre
  config/track.yaml                              track metadata + spawn pose
  worlds/lane_track.world                        Gazebo world

Conventions: x east, y north (ROS / Gazebo). The car drives counter-clockwise
in the right-hand lane. Lateral offsets are measured along the left normal,
so the right lane centre sits at d = -LANE_WIDTH / 2.
"""
import argparse
import math
import os

import cv2
import numpy as np
from scipy.interpolate import splev, splprep

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

EXTENT = 170.0          # metres covered by the textured mesh
TEX = 6144              # texture size in pixels (~2.8 cm / px)
LANE_WIDTH = 4.0        # one lane, line centre to line centre
LINE_W = 0.15           # painted line width
ASPHALT_HALF = LANE_WIDTH + 0.45
SHOULDER_HALF = ASPHALT_HALF + 0.9
DASH, GAP = 3.0, 6.0    # yellow centre line pattern

# Circuit shape: a smooth polar curve r(theta). The harmonics give three long
# sweepers joined by S-bends (min radius ~26 m), driven counter-clockwise.
R0 = 58.0
HARMONICS = [(2, 0.008, 1.083), (3, 0.214, 5.123), (4, 0.015, 4.796), (5, 0.002, 0.513)]


def control_points(n=1500):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r = R0 * (1 + sum(a * np.cos(k * th + p) for k, a, p in HARMONICS))
    return np.stack([r * np.cos(th), r * np.sin(th)], axis=1)


def resample_closed(pts, step):
    tck, _ = splprep([pts[:, 0], pts[:, 1]], s=0, per=1)
    dense = np.array(splev(np.linspace(0, 1, 20000, endpoint=False), tck)).T
    seg = np.linalg.norm(np.diff(np.vstack([dense, dense[:1]]), axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    total = s[-1]
    n = int(total / step)
    u = np.interp(np.linspace(0, total, n, endpoint=False), s, np.linspace(0, 1, len(s)))
    pts = np.array(splev(u, tck)).T
    d1 = np.array(splev(u, tck, der=1)).T
    d2 = np.array(splev(u, tck, der=2)).T
    curv = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.linalg.norm(d1, axis=1) ** 3
    tang = d1 / np.linalg.norm(d1, axis=1, keepdims=True)
    return pts, tang, curv, total


def offset(pts, tang, d):
    normal_left = np.stack([-tang[:, 1], tang[:, 0]], axis=1)
    return pts + normal_left * d


def to_px(xy):
    res = EXTENT / TEX
    px = (xy[:, 0] + EXTENT / 2) / res
    py = (EXTENT / 2 - xy[:, 1]) / res
    return np.stack([px, py], axis=1)


def poly(img, xy, color, width_m, closed=True):
    res = EXTENT / TEX
    pts = np.round(to_px(xy) * 16).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [pts], closed, color, max(1, int(round(width_m / res))),
                  cv2.LINE_AA, shift=4)


def smooth_noise(rng, shape, scale, amp):
    small = rng.normal(0, 1, (max(2, shape[0] // scale), max(2, shape[1] // scale)))
    big = cv2.resize(small.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)
    return big * amp


def build_texture(center, tang, s, rng):
    h = w = TEX
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (52, 104, 66)                    # grass (BGR)

    poly(img, center, (112, 124, 132), 2 * SHOULDER_HALF)   # gravel shoulder
    poly(img, center, (72, 70, 68), 2 * ASPHALT_HALF)       # asphalt

    # Worn tyre tracks make the asphalt look used and add realistic clutter.
    wear = np.zeros((h, w), np.uint8)
    for d in (-LANE_WIDTH / 2 - 0.95, -LANE_WIDTH / 2 + 0.95,
              LANE_WIDTH / 2 - 0.95, LANE_WIDTH / 2 + 0.95):
        poly(wear, offset(center, tang, d), 255, 0.55)
    wear = cv2.GaussianBlur(wear, (0, 0), 6).astype(np.float32) / 255.0
    img = (img.astype(np.float32) * (1 - 0.18 * wear[..., None]))

    # Low and high frequency noise for every surface.
    tone = smooth_noise(rng, (h, w), 96, 7.0) + smooth_noise(rng, (h, w), 12, 4.0)
    grain = rng.normal(0, 5.5, (h, w)).astype(np.float32)
    img += (tone + grain)[..., None]
    road = np.zeros((h, w), np.uint8)
    poly(road, center, 255, 2 * SHOULDER_HALF)
    grass = 1.0 - cv2.GaussianBlur(road, (0, 0), 3).astype(np.float32) / 255.0
    img[..., 1] += smooth_noise(rng, (h, w), 160, 10.0) * grass
    img = np.clip(img, 0, 255).astype(np.uint8)

    lines = np.zeros_like(img)
    mask = np.zeros((h, w), np.uint8)
    for d in (-LANE_WIDTH, LANE_WIDTH):                       # white edge lines
        poly(lines, offset(center, tang, d), (235, 238, 240), LINE_W)
        poly(mask, offset(center, tang, d), 255, LINE_W)
    phase = np.mod(s, DASH + GAP) < DASH                      # yellow dashed centre
    idx = np.where(phase)[0]
    breaks = np.where(np.diff(idx) > 1)[0]
    for seg in np.split(idx, breaks + 1):
        if len(seg) < 2:
            continue
        poly(lines, center[seg], (30, 190, 235), LINE_W, closed=False)
        poly(mask, center[seg], 255, LINE_W, closed=False)

    # Paint wear: lines are not perfectly uniform.
    wear_paint = np.clip(0.82 + smooth_noise(rng, (h, w), 24, 0.12), 0.55, 1.0)
    alpha = (mask.astype(np.float32) / 255.0) * wear_paint
    img = img.astype(np.float32) * (1 - alpha[..., None]) + lines.astype(np.float32) * alpha[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)


def write_mesh(out_dir):
    half = EXTENT / 2
    with open(os.path.join(out_dir, 'track.obj'), 'w') as f:
        f.write('# lane keeping race track ground mesh\nmtllib track.mtl\no track\n')
        for x, y in ((-half, -half), (half, -half), (half, half), (-half, half)):
            f.write(f'v {x:.3f} {y:.3f} 0.0\n')
        for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
            f.write(f'vt {u} {v}\n')
        f.write('vn 0 0 1\nusemtl track\ns off\nf 1/1/1 2/2/1 3/3/1\nf 1/1/1 3/3/1 4/4/1\n')
    with open(os.path.join(out_dir, 'track.mtl'), 'w') as f:
        f.write('newmtl track\nKa 1.0 1.0 1.0\nKd 1.0 1.0 1.0\nKs 0.05 0.05 0.05\n'
                'Ns 4\nd 1.0\nillum 2\nmap_Kd track.jpg\n')


def scenery(center, rng):
    """Trees and lamp posts placed off the road; some close enough to cast shadows."""
    items = []
    tries = 0
    while len(items) < 34 and tries < 5000:
        tries += 1
        p = rng.uniform(-EXTENT / 2 + 6, EXTENT / 2 - 6, 2)
        dist = np.min(np.linalg.norm(center - p, axis=1))
        if dist < SHOULDER_HALF + 3.0 or dist > 26:
            continue
        if any(np.hypot(p[0] - q[1], p[1] - q[2]) < 7 for q in items):
            continue
        kind = 'oak_tree' if rng.random() < 0.5 else 'pine_tree'
        items.append((kind, float(p[0]), float(p[1]), float(rng.uniform(0, 6.28))))
    return items


WORLD_TMPL = """<?xml version="1.0"?>
<!-- Generated by tools/generate_track.py - do not edit by hand. -->
<sdf version="1.6">
  <world name="lane_track">
    <physics type="ode">
      <max_step_size>0.002</max_step_size>
      <real_time_factor>1.0</real_time_factor>
      <real_time_update_rate>500</real_time_update_rate>
    </physics>
    <scene>
      <ambient>0.45 0.45 0.48 1</ambient>
      <background>0.62 0.74 0.88 1</background>
      <shadows>true</shadows>
      <sky><clouds><speed>4</speed></clouds></sky>
    </scene>
    <light name="sun" type="directional">
      <cast_shadows>true</cast_shadows>
      <pose>0 0 60 0 0 0</pose>
      <diffuse>0.95 0.92 0.85 1</diffuse>
      <specular>0.2 0.2 0.2 1</specular>
      <direction>-0.45 0.35 -0.82</direction>
    </light>

    <model name="ground">
      <static>true</static>
      <link name="link">
        <collision name="collision">
          <geometry><plane><normal>0 0 1</normal><size>600 600</size></plane></geometry>
          <surface><friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction></surface>
        </collision>
        <visual name="grass">
          <pose>0 0 -0.02 0 0 0</pose>
          <cast_shadows>false</cast_shadows>
          <geometry><plane><normal>0 0 1</normal><size>600 600</size></plane></geometry>
          <material><script>
            <uri>file://media/materials/scripts/gazebo.material</uri>
            <name>Gazebo/Grass</name>
          </script></material>
        </visual>
      </link>
    </model>

    <include>
      <uri>model://race_track</uri>
      <pose>0 0 0.005 0 0 0</pose>
    </include>

{scenery}
    <include>
      <uri>model://lane_car</uri>
      <name>lane_car</name>
      <pose>{sx:.3f} {sy:.3f} 0.05 0 0 {syaw:.4f}</pose>
    </include>

    <gui fullscreen="0">
      <camera name="user_camera">
        <pose>{cx:.2f} {cy:.2f} 9 0 0.45 {syaw:.4f}</pose>
        <track_visual>
          <name>lane_car</name>
          <static>false</static>
          <use_model_frame>true</use_model_frame>
          <xyz>-11 0 5.5</xyz>
          <inherit_yaw>true</inherit_yaw>
        </track_visual>
      </camera>
    </gui>
  </world>
</sdf>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--preview', help='optional path for a small PNG preview')
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    center, tang, curv, total = resample_closed(control_points(), 0.05)
    s = np.arange(len(center)) * (total / len(center))
    min_r = 1 / np.max(np.abs(curv))
    lane_c = offset(center, tang, -LANE_WIDTH / 2)

    # Sanity check: road sections must not overlap each other.
    sub = center[::40]
    dmat = np.linalg.norm(sub[:, None] - sub[None], axis=2)
    n = len(sub)
    idx = np.arange(n)
    ring = np.minimum(np.abs(idx[:, None] - idx[None]), n - np.abs(idx[:, None] - idx[None]))
    clearance = dmat[ring * 2.0 > 60].min()
    print(f'track length {total:.1f} m, min radius {min_r:.1f} m, min clearance {clearance:.1f} m')
    if min_r < 15 or clearance < 2 * SHOULDER_HALF + 4:
        raise SystemExit('track geometry rejected: tighten control points')

    tex = build_texture(center, tang, s, rng)
    mesh_dir = os.path.join(PKG, 'models', 'race_track', 'meshes')
    cv2.imwrite(os.path.join(mesh_dir, 'track.jpg'), tex, [cv2.IMWRITE_JPEG_QUALITY, 88])
    write_mesh(mesh_dir)
    if args.preview:
        cv2.imwrite(args.preview, cv2.resize(tex, (1024, 1024), interpolation=cv2.INTER_AREA))

    lane_tang = tang
    heading = np.arctan2(lane_tang[:, 1], lane_tang[:, 0])
    lane_seg = np.linalg.norm(np.diff(np.vstack([lane_c, lane_c[:1]]), axis=0), axis=1)
    lane_s = np.concatenate([[0], np.cumsum(lane_seg)[:-1]])
    step = 4  # 0.2 m resolution is plenty for evaluation
    with open(os.path.join(PKG, 'config', 'track_centerline.csv'), 'w') as f:
        f.write('s,x,y,heading,curvature\n')
        for i in range(0, len(lane_c), step):
            f.write(f'{lane_s[i]:.3f},{lane_c[i,0]:.4f},{lane_c[i,1]:.4f},{heading[i]:.5f},{curv[i]:.5f}\n')

    # Spawn on the first long straight-ish section.
    i0 = int(np.argmin(np.abs(curv[: len(curv) // 4])))
    sx, sy, syaw = lane_c[i0, 0], lane_c[i0, 1], heading[i0]
    # Rear axle is the model origin; move it back so the car starts centred.
    with open(os.path.join(PKG, 'config', 'track.yaml'), 'w') as f:
        f.write(f'# Generated by tools/generate_track.py\nlength_m: {lane_s[-1] + lane_seg[-1]:.2f}\n'
                f'lane_width_m: {LANE_WIDTH}\nmin_radius_m: {min_r:.2f}\n'
                f'spawn: {{x: {sx:.3f}, y: {sy:.3f}, yaw: {syaw:.4f}}}\n')

    items = scenery(center, rng)
    lines = []
    for k, (kind, x, y, yaw) in enumerate(items):
        lines.append(f'    <include><uri>model://{kind}</uri><name>{kind}_{k}</name>'
                     f'<pose>{x:.2f} {y:.2f} 0 0 0 {yaw:.2f}</pose></include>')
    world = WORLD_TMPL.format(scenery='\n'.join(lines), sx=sx, sy=sy, syaw=syaw,
                              cx=sx - 11 * math.cos(syaw), cy=sy - 11 * math.sin(syaw))
    with open(os.path.join(PKG, 'worlds', 'lane_track.world'), 'w') as f:
        f.write(world)
    print(f'spawn x={sx:.2f} y={sy:.2f} yaw={syaw:.3f}; {len(items)} scenery models')


if __name__ == '__main__':
    main()
