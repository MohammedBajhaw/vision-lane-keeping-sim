"""sensor_msgs/Image <-> numpy without cv_bridge (avoids NumPy ABI mismatches)."""
from array import array

import numpy as np
from sensor_msgs.msg import Image


def to_bgr(msg: Image) -> np.ndarray:
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    if msg.encoding in ('rgb8', 'bgr8'):
        img = buf.reshape(msg.height, msg.step)[:, : msg.width * 3].reshape(msg.height, msg.width, 3)
        return img[..., ::-1].copy() if msg.encoding == 'rgb8' else img.copy()
    if msg.encoding in ('mono8', '8UC1'):
        img = buf.reshape(msg.height, msg.step)[:, : msg.width]
        return np.repeat(img[..., None], 3, axis=2)
    raise ValueError(f'unsupported encoding {msg.encoding}')


def from_bgr(img: np.ndarray, header=None) -> Image:
    msg = Image()
    if header is not None:
        msg.header = header
    msg.height, msg.width = img.shape[:2]
    msg.encoding = 'bgr8'
    msg.step = msg.width * 3
    # The generated `data` setter range-checks every byte in Python (~25 ms
    # for a 720p frame). The buffer is uint8 by construction, so store it
    # directly in the backing field.
    msg._data = array('B', np.ascontiguousarray(img, dtype=np.uint8).tobytes())
    return msg
