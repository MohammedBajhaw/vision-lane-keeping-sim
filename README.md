# Vision-Based Lane Keeping Simulation

A camera-guided car that follows lane markings on a closed track in **ROS 2 Humble** and **Gazebo Classic 11**. The simulation uses an Ackermann-steered SUV, OpenCV-based lane perception, a Pure Pursuit controller, and a separate evaluator that measures driving accuracy. The controller never receives ground-truth position.

![Animated preview of the car following a curve with lane detection and dashboard](demo/preview.gif)

**[Watch the full 52-second recorded run](demo/run.mp4)**

| Driving dashboard | Track layout |
| :---: | :---: |
| ![Front camera, bird's-eye lane view, live speed and error plot](demo/dashboard.jpg) | ![Top-down map of the closed track](demo/track.jpg) |

## What the project demonstrates

- **Camera-only lane following:** a 640 × 480 front camera at 30 Hz is the driving stack's road sensor.
- **Classical computer vision:** inverse perspective mapping (IPM), HLS color segmentation, a top-hat filter for white paint, and sliding-window line searches.
- **Stable lane estimation:** a shared-curvature model for both lane boundaries, plausibility checks, temporal smoothing, confidence scoring, and a single-line fallback.
- **Lane memory:** recent centerline points are stored in the odometry frame to estimate the road position under the car, beyond the camera's nearest visible point.
- **Pure Pursuit steering:** speed-dependent look-ahead, cornering speed limits, steering rate limits, and controlled braking when the lane estimate is lost.
- **Independent evaluation:** ground-truth odometry is isolated in the evaluator, which publishes metrics and writes a CSV log for each run.

The track is approximately 400 m long and includes S-bends. The project-specific track mesh, texture, world, centerline, vehicle definition, and configuration are included in this repository.

## Measured results

These values come from the original two-lap Ubuntu/Gazebo experiment at the default settings. They describe that recorded experiment, not a guarantee for a different machine, track, or future Windows simulator.

| Metric | Result |
| --- | ---: |
| RMS cross-track error | 0.06 m |
| Maximum cross-track error | 0.22 m |
| Lane departures | 0 |
| Average lap time | 49 s |
| Average speed | 30 km/h |
| RMS lane-vision error at 10 m ahead | 0.066 m |
| RMS estimated vehicle offset error | 0.09 m |
| Image-processing time | 3–5 ms per frame |

The `lane_evaluator` node uses `/ground_truth/odom` and the track centerline only for scoring. The detector and controller use the camera and simulated wheel odometry. The 52-second video above is a separate recorded run of the same Ubuntu project.

## System design

```text
Gazebo Classic 11
  ├── front camera ── /front_camera/image_raw ──> lane_detector
  │                                           ├── /lane/state ───────> lane_controller
  │                                           ├── /lane/center_path
  │                                           └── /lane/overlay, /lane/birdseye
  ├── wheel odometry ── /odom ────────────────> detector + controller
  └── ground truth ──── /ground_truth/odom ───> lane_evaluator only

lane_controller ── /cmd_vel (speed + steering angle) ──> Ackermann plugin
lane_evaluator ── /eval/* + per-run CSV log
lane_hud <──── lane images, state, command, odometry, and evaluation
```

`/cmd_vel` is a `geometry_msgs/Twist` message interpreted by the Gazebo Ackermann plugin: `linear.x` is target speed in m/s and `angular.z` is the road-wheel steering angle in radians.

### Perception pipeline

1. **Project to road coordinates.** A calibrated camera model and flat-ground assumption map the perspective image into a metric bird's-eye grid, 6.5–30 m ahead at 0.05 m per pixel.
2. **Find lane paint.** HLS hue and saturation identify yellow markings. A horizontal top-hat filter on lightness isolates the white line while reducing the effect of shadows.
3. **Track each boundary.** Sliding windows begin from the previous fit, or from a column histogram when tracking is lost. They gather pixels through solid and dashed markings.
4. **Fit one consistent lane.** Both boundaries share curvature and heading: `y = a*x² + b*x + c_left/right`. This helps a short yellow dash and a longer white line define the lane together.
5. **Reject unstable fits.** Width and jump checks, single-line fallback, smoothing, and a confidence estimate prevent abrupt changes in the centerline.
6. **Estimate offset at the car.** Because the nearest visible road is about 6.5 m ahead, near-field center points are remembered in the odometry frame and later used as the car reaches them.

The core image algorithm lives in [`lane_pipeline.py`](src/lane_keeping_sim/lane_keeping_sim/lane_pipeline.py) and can be exercised independently of ROS. The ROS wrapper is [`lane_detector.py`](src/lane_keeping_sim/lane_keeping_sim/lane_detector.py).

### Control and safety behavior

[`controller.py`](src/lane_keeping_sim/lane_keeping_sim/controller.py) chooses a look-ahead point on the estimated centerline. Look-ahead grows with vehicle speed and is clamped to 8–18 m. Pure Pursuit turns that point into a steering angle using the 3.365 m wheelbase. The requested speed is limited by lane curvature, a 2.2 m/s² lateral-acceleration limit, and detection confidence. Acceleration, deceleration, steering angle, and steering rate are also bounded. If the lane state becomes stale for more than one second, the controller commands a stop.

## Requirements

- Ubuntu 22.04 and ROS 2 Humble, with a working `colcon` and `rosdep` installation.
- Gazebo Classic 11 with `gazebo_ros` and `gazebo_plugins`.
- Python 3, OpenCV, NumPy, `rqt_image_view`, and optionally RViz 2.
- Gazebo Classic models named `suv`, `pine_tree`, and `oak_tree` in `~/.gazebo/models`. These standard external models are referenced by the car and scenery but are **not bundled** here. The project-specific `lane_car` and `race_track` models are bundled.

Install ROS 2 Humble and Gazebo integration for Ubuntu 22.04 before building the workspace. The two `package.xml` files declare the ROS and Python package dependencies; `rosdep` installs missing declared dependencies. Gazebo Classic 11 reached end of life in January 2025, so availability of its packages can vary by installation source.

## Build and run

```bash
git clone https://github.com/MohammedBajhaw/vision-lane-keeping-sim.git lane_ws
cd lane_ws
source /opt/ros/humble/setup.bash
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
source install/setup.bash
ros2 launch lane_keeping_sim sim.launch.py
```

The default launch opens Gazebo and the live dashboard. Additional launch options:

```bash
ros2 launch lane_keeping_sim sim.launch.py rviz:=true
ros2 launch lane_keeping_sim sim.launch.py gui:=false
ros2 launch lane_keeping_sim sim.launch.py hud:=false
ros2 launch lane_keeping_sim sim.launch.py max_speed:=12.0
```

Run `source install/setup.bash` in each new terminal before using the packages. The parameters in [`config/params.yaml`](src/lane_keeping_sim/config/params.yaml) control camera geometry, lane segmentation, smoothing, controller limits, and evaluation thresholds. Some controller settings can be adjusted while the simulation runs:

```bash
ros2 param set /lane_controller lookahead_time 1.3
ros2 param set /lane_controller max_lateral_accel 3.0
ros2 param set /lane_controller max_speed 12.0
```

The evaluator saves a CSV file under `~/.ros/lane_keeping_logs/` for each run. To plot the newest log:

```bash
python3 src/lane_keeping_sim/tools/plot_run.py
```

If Gazebo cannot resolve `model://suv`, `model://pine_tree`, or `model://oak_tree`, obtain those Gazebo Classic models and place them in `~/.gazebo/models`. If a new simulation cannot start because an old Gazebo server is still running, stop the previous server process before relaunching.

## ROS topics

| Topic | Type | Purpose |
| --- | --- | --- |
| `/front_camera/image_raw` | `sensor_msgs/Image` | Front camera input |
| `/front_camera/camera_info` | `sensor_msgs/CameraInfo` | Camera intrinsics |
| `/odom` | `nav_msgs/Odometry` | Vehicle odometry for lane memory and controller speed |
| `/lane/state` | `lane_keeping_interfaces/LaneState` | Lane fit, offset, curvature, confidence, and detection state |
| `/lane/center_path` | `nav_msgs/Path` | Detected centerline for RViz |
| `/lane/overlay` | `sensor_msgs/Image` | Camera image with detected lane |
| `/lane/birdseye` | `sensor_msgs/Image` | Top-down debug image and search windows |
| `/controller/target` | `geometry_msgs/PointStamped` | Pure Pursuit look-ahead point |
| `/cmd_vel` | `geometry_msgs/Twist` | Target speed and steering angle |
| `/ground_truth/odom` | `nav_msgs/Odometry` | Evaluation only; never an input to driving |
| `/eval/cross_track_error` | `std_msgs/Float32` | Ground-truth lateral error |
| `/eval/summary` | `std_msgs/String` | JSON lap statistics |
| `/hud/image` | `sensor_msgs/Image` | Composed live dashboard |

## Repository map

| Path | Contents |
| --- | --- |
| `src/lane_keeping_interfaces/msg/LaneState.msg` | Custom lane-state message |
| `src/lane_keeping_sim/lane_keeping_sim/` | Detector, vision pipeline, memory, controller, evaluator, and HUD |
| `src/lane_keeping_sim/config/` | Camera and control parameters, track data, and centerline CSV |
| `src/lane_keeping_sim/models/` | Ackermann vehicle and project track models |
| `src/lane_keeping_sim/worlds/` | Gazebo world |
| `src/lane_keeping_sim/launch/` | Launch configuration |
| `src/lane_keeping_sim/tools/` | Track generator and result plotter |
| `demo/` | GIF preview, dashboard still, track map, and recorded video |

## Development notes

- This repository preserves the **Ubuntu/Gazebo Classic** implementation. A native Windows simulator version will be a later port and will require simulator-specific vehicle, camera, and control adapters plus fresh calibration and performance measurements.
- The evaluated vehicle uses one forward camera for perception. Ground truth is isolated in the evaluator so accuracy can be measured without leaking it into the control loop.
- Changing the generated track, camera pose, lane colors, vehicle geometry, or simulator can affect results. Repeat the evaluation before comparing runs.

## License

The project source code is released under the [MIT License](LICENSE). The referenced Gazebo Classic scenery and SUV models are external assets and retain their own licenses.
