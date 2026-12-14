# Lane estimate produced by lane_detector.
# Geometry is expressed in base_link: rear-axle centre, x forward, y left.

std_msgs/Header header

bool left_detected          # yellow centre line found this frame
bool right_detected         # white edge line found this frame
float32 confidence          # 0..1, drops while the lane is coasting on old fits

float32 lateral_offset      # car position relative to the lane centre [m], +left
float32 heading_error       # lane direction relative to the car heading [rad], +left
float32 curvature           # lane curvature [1/m], +left turn
float32 lane_width          # current lane width estimate [m]

float32[3] center_coeffs    # lane centre: y = c0*x^2 + c1*x + c2 [m]
float32 x_min               # range of x where the fit is supported by pixels [m]
float32 x_max

float32 processing_ms       # detector latency for this frame
