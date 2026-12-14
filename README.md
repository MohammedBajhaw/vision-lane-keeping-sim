# Vision-Based Lane Keeping Simulation

A camera-only lane-keeping car built with **ROS 2 Humble, Gazebo Classic 11, and OpenCV**. An Ackermann-steered SUV follows a roughly 400 m closed track with S-bends. The driving stack receives the front camera image, estimates the lane, and commands steering and speed with Pure Pursuit. Ground-truth odometry is used only by an independent evaluator, never by the driving controller.

![Camera view, detected lane, and live driving dashboard](demo/dashboard.jpg)

[Watch a recorded lap](demo/run.mp4) · [View the track](demo/track.jpg) · [اقرأ الشرح بالعربية](#الشرح-بالعربية)

## Results

Measured over two consecutive laps with the default settings: **0.06 m RMS lateral error**, **0.22 m maximum error**, **zero lane departures**, and **49 s per lap**. These figures are from the original Ubuntu/Gazebo run; they are not predictions for another simulator.

## How it works

1. The 640 × 480 front camera supplies images at 30 Hz.
2. Inverse perspective mapping produces a metric bird's-eye view.
3. HLS thresholds and a top-hat filter find the yellow and white lane markings.
4. Sliding windows and a shared-curvature fit estimate both lane boundaries.
5. Temporal filtering and lane memory provide a stable centerline.
6. Pure Pursuit commands steering and a curvature-limited speed. The car stops if the lane is lost for more than one second.

The main ROS packages are `lane_keeping_sim` and `lane_keeping_interfaces`. The simulation world and vehicle are in `src/lane_keeping_sim/worlds` and `src/lane_keeping_sim/models`.

## Run on Ubuntu

This version targets **Ubuntu 22.04, ROS 2 Humble, and Gazebo Classic 11**. Install ROS 2 Humble and the `gazebo_ros_pkgs` integration, plus `colcon`, OpenCV, NumPy, RViz 2 and `rqt_image_view`. The ROS package manifests list the runtime dependencies.

```bash
git clone https://github.com/MohammedBajhaw/vision-lane-keeping-sim.git lane_ws
cd lane_ws
source /opt/ros/humble/setup.bash
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
source install/setup.bash
ros2 launch lane_keeping_sim sim.launch.py
```

The car mesh and scenery reference the standard Gazebo Classic models named `suv`, `pine_tree`, and `oak_tree`. Put these models in `~/.gazebo/models` if they are not already available. They are external assets and are not included in this repository. The project-specific track mesh and textures **are** included.

Gazebo Classic 11 reached end of life in January 2025. This repository preserves the tested Ubuntu version; a native Windows simulator port is planned as separate work.

## Repository contents

| Path | Purpose |
| --- | --- |
| `src/lane_keeping_sim/lane_keeping_sim/` | Vision, lane memory, controller, evaluator, and dashboard nodes |
| `src/lane_keeping_sim/models/` | Ackermann car and generated track models |
| `src/lane_keeping_sim/worlds/` | Gazebo world |
| `src/lane_keeping_sim/config/` | Parameters and track centerline |
| `src/lane_keeping_interfaces/msg/` | `LaneState` ROS message |
| `demo/` | Recorded dashboard image, track map, and lap video |

The measured results and all ROS topics are documented below in Arabic.

## الشرح بالعربية

### محاكاة سيارة ذاتية القيادة تتبع المسار بالرؤية الحاسوبية

**ROS 2 Humble + Gazebo 11 + OpenCV**

سيارة SUV بنظام توجيه Ackermann تسير على مضمار بطول 400 م فيه منعطفات على شكل S.
الكاميرا الأمامية هي الحسّاس الوحيد الذي يقود السيارة. تُعالَج صورتها خطوة بخطوة لاكتشاف خطوط المسار،
ثم يحسب متحكم Pure Pursuit زاوية المقود والسرعة. هناك عقدة مستقلة تقيس دقة القيادة مقارنة بالموقع الحقيقي،
ولا يرى نظام القيادة هذا الموقع إطلاقاً.

## النتائج المقاسة

من تجربة لفتين متتاليتين بالإعدادات الافتراضية:

| المقياس | القيمة |
|---|---|
| متوسط الانحراف عن منتصف المسار (RMS) | 0.06 م |
| أقصى انحراف | 0.22 م |
| خطأ الرؤية على بعد 10 م (RMS) | 0.066 م |
| خطأ تقدير إزاحة السيارة (RMS) | 0.09 م |
| زمن اللفة | 49 ث (متوسط 30 كم/س) |
| مرات الخروج من المسار | 0 |
| زمن معالجة الصورة | 3–5 ms لكل إطار |

## التشغيل

```bash
cd lane_ws
source /opt/ros/humble/setup.bash
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
source install/setup.bash

ros2 launch lane_keeping_sim sim.launch.py                    # Gazebo + لوحة العرض
ros2 launch lane_keeping_sim sim.launch.py rviz:=true         # مع RViz
ros2 launch lane_keeping_sim sim.launch.py max_speed:=12.0    # سرعة قصوى أعلى (م/ث)
ros2 launch lane_keeping_sim sim.launch.py gui:=false         # بدون واجهة Gazebo
```

بعد أي تجربة يمكنك رسم نتائجها كصورة، وهي مفيدة للتقرير:

```bash
python3 src/lane_keeping_sim/tools/plot_run.py      # يرسم آخر سجل في ~/.ros/lane_keeping_logs
```

## مسار المعالجة

```
كاميرا 640x480 @30Hz
   │
   ▼
lane_detector ─────────────────────────────────────────────────────┐
 1. IPM: تحويل الصورة إلى منظر علوي بالأمتار (0.05 م/بكسل)          │
    باستخدام موضع الكاميرا المعروف وفرضية أن الأرض مستوية            │
 2. تقطيع ألوان HLS: الأصفر حسب Hue/Saturation،                    │
    والأبيض عبر Top-hat أفقي على الإضاءة (يقاوم ظلال الأشجار)        │
 3. نوافذ منزلقة لكل خط، تبدأ من الإطار السابق أو من histogram       │
 4. نموذج مسار متوازٍ: الخطان يشتركان في الانحناء والاتجاه           │
    y = a·x² + b·x + c_left / c_right                              │
 5. تحقق من عرض المسار وبوابة رفض للقفزات وتنعيم زمني                │
 6. ذاكرة المسار: نقاط المنتصف القريبة تُحفظ بإحداثيات odom،          │
    ومنها تُقرأ إزاحة السيارة عندما تمر فوقها                         │
   │ /lane/state (LaneState)                                       │
   ▼                                                               │
lane_controller                                                    │
  Pure Pursuit بمسافة نظر = 1.1 ث × السرعة (8 إلى 18 م)              │
  السرعة محدودة بتسارع جانبي 2.2 م/ث² وتنخفض مع انخفاض الثقة         │
  يتوقف تلقائياً إذا فُقد المسار لأكثر من ثانية                       │
   │ /cmd_vel                                                      │
   ▼                                                               │
Gazebo (ackermann plugin)                                          │
                                                                   │
lane_evaluator ← /ground_truth/odom   (للقياس فقط)                  │
lane_hud       ← كل ما سبق → /hud/image ◄──────────────────────────┘
```

## الحزم والملفات

| المسار | المحتوى |
|---|---|
| `lane_keeping_interfaces/msg/LaneState.msg` | رسالة حالة المسار |
| `lane_keeping_sim/lane_pipeline.py` | خوارزمية الاكتشاف كاملة، مستقلة عن ROS وقابلة للاختبار على صور |
| `lane_keeping_sim/camera_model.py` | نموذج الكاميرا و IPM |
| `lane_keeping_sim/lane_memory.py` | ذاكرة المسار لتقدير الإزاحة |
| `lane_keeping_sim/lane_detector.py` | عقدة الاكتشاف |
| `lane_keeping_sim/controller.py` | عقدة التحكم |
| `lane_keeping_sim/evaluator.py` | عقدة التقييم، تكتب CSV لكل تجربة |
| `lane_keeping_sim/hud.py` | لوحة العرض |
| `config/params.yaml` | كل المعاملات القابلة للضبط |
| `models/lane_car` | السيارة: Ackermann، كاميرا، odometry، ground truth |
| `tools/generate_track.py` | يولّد المضمار وصورته والعالم من جديد |

## المواضيع (Topics)

| Topic | النوع | الوصف |
|---|---|---|
| `/front_camera/image_raw` | Image | صورة الكاميرا |
| `/lane/state` | LaneState | الإزاحة والاتجاه والانحناء والثقة ومعادلة المنتصف |
| `/lane/overlay`, `/lane/birdseye` | Image | صور التصحيح |
| `/lane/center_path` | Path | منتصف المسار المكتشف (base_link) |
| `/controller/target` | PointStamped | نقطة النظر الأمامية |
| `/cmd_vel` | Twist | `linear.x` السرعة، `angular.z` زاوية العجلات |
| `/eval/cross_track_error` | Float32 | الانحراف الحقيقي |
| `/eval/summary` | String (JSON) | إحصاءات اللفات |
| `/hud/image` | Image | لوحة العرض |

## الضبط أثناء التشغيل

```bash
ros2 param set /lane_controller max_speed 12.0
ros2 param set /lane_controller max_lateral_accel 3.0
ros2 param set /lane_controller lookahead_time 1.3
```

## تجارب مقترحة لمشروع تخرج

- رفع السرعة إلى `max_speed:=14` و `max_lateral_accel:=3.5`، وملاحظة متى يبدأ التمايل.
- تغيير `lookahead_time` بين 0.6 و 1.6، ورسم RMS مقابل مسافة النظر.
- زيادة ضوضاء الكاميرا (`<stddev>` في `models/lane_car/model.sdf`) أو تغيير اتجاه الشمس في `tools/generate_track.py`.
- مضمار جديد: غيّر `HARMONICS` (شكل المضمار) أو `--seed` (توزيع الأشجار وملمس الأرض) في `generate_track.py`، ثم أعد البناء.
- استبدال الاكتشاف الكلاسيكي بشبكة عصبية (مثلاً LaneNet أو UFLD)، مع الإبقاء على رسالة `LaneState` نفسها، ثم مقارنة النتائج عبر `evaluator`.

## ملاحظات

- السيارة تستخدم مجسّم `suv` الموجود في `~/.gazebo/models`. على جهاز آخر يُنزَّل من مكتبة نماذج Gazebo.
- إذا ظهرت رسالة `gzserver ... exit code 255` فهذا يعني أن نسخة سابقة من Gazebo ما زالت تعمل. أغلقها بالأمر: `pkill -f gzserver`.
