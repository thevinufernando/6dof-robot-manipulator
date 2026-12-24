#!/usr/bin/env python3
"""Check the simulated wrist camera: do Box B's known corners land on the right pixels?

    ros2 run gp7_gazebo check_wrist_camera.py                    # arm standing still, Box B in view
    ros2 run gp7_gazebo check_wrist_camera.py --out check.png    # also save the annotated image

Projection of a corner p (world coordinates, from /box_b/pose):
    p_c = T_optical<-world p          TF, at the image's time stamp
    u = fx X/Z + cx,  v = fy Y/Z + cy     intrinsics from camera_info
The predicted outline (convex hull of the 8 corners) is compared with the outline of the red
box in the image. Agreement proves the lens pose, the optical-frame axes and the intrinsics
together; any wrong rotation or offset shows up as a shift.

It also reports the image rate and compares frame_id, size and stamps of image and camera_info.
"""
import argparse
import sys
import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformListener

SIZE = 0.05                    # Box B edge [m]
# RELIABLE on purpose: one image is 0.9 MB, sent in many fragments. With BEST_EFFORT (ROS's usual
# sensor-data profile) one lost fragment loses the image: about 10 Hz arrived instead of 30.
QOS = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE)
OPTICAL = 'wrist_camera_optical_frame'


def matrix(p, q):
    """4x4 transform from a position and a quaternion message."""
    x, y, z, w = q.x, q.y, q.z, q.w
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    T[:3, 3] = [p.x, p.y, p.z]
    return T


def outline_of_box(rgb):
    """(corner points (N, 2), area centroid) of the largest red region, in pixel indices."""
    r, g, b = [rgb[:, :, i].astype(int) for i in range(3)]
    mask = ((r > 60) & (r > 2 * g) & (r > 2 * b)).astype(np.uint8)
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not contours or max(map(cv2.contourArea, contours)) < 50:
        return None
    contour = max(contours, key=cv2.contourArea)
    v, u = np.nonzero(cv2.drawContours(np.zeros_like(mask), [contour], -1, 1, cv2.FILLED))
    return cv2.convexHull(contour)[:, 0, :].astype(float), np.array([u.mean(), v.mean()])


def distance_to_outline(points, outline):
    """Largest distance from any of `points` to the closed polygon `outline` [px]."""
    poly = outline.astype(np.float32).reshape(-1, 1, 2)
    return max(abs(cv2.pointPolygonTest(poly, (float(u), float(v)), True)) for u, v in points)


class Check(Node):
    def __init__(self):
        super().__init__('check_wrist_camera')
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.images, self.info, self.box = [], None, None
        self.create_subscription(Image, '/wrist_camera/image_raw', self.on_image, QOS)
        self.create_subscription(CameraInfo, '/wrist_camera/camera_info',
                                 lambda m: setattr(self, 'info', m), QOS)
        self.create_subscription(PoseStamped, '/box_b/pose', lambda m: setattr(self, 'box', m), 10)

    def on_image(self, msg):
        self.images.append((time.monotonic(), msg))

    def ready(self):
        return self.images and self.info and self.box and self.tf.can_transform(OPTICAL, 'world', Time())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', help='save the image with the predicted outline drawn on it')
    ap.add_argument('--tol', type=float, default=2.0, help='allowed outline error [px]')
    ap.add_argument('--seconds', type=float, default=3.0, help='how long to measure the image rate')
    a = ap.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])

    rclpy.init()
    node = Check()
    end = time.monotonic() + 15.0
    while not node.ready() and time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
    if not node.ready():
        sys.exit(f'FAIL no data: image {bool(node.images)}, camera_info {node.info is not None}, '
                 f'box pose {node.box is not None}, TF to {OPTICAL} '
                 f'{node.tf.can_transform(OPTICAL, "world", Time())}')
    node.images.clear()
    end = time.monotonic() + a.seconds
    while time.monotonic() < end or not node.images:
        rclpy.spin_once(node, timeout_sec=0.1)

    msg, info = node.images[-1][1], node.info
    stamps = np.array([Time.from_msg(m.header.stamp).nanoseconds * 1e-9 for _, m in node.images])
    walls = np.array([t for t, _ in node.images])
    K = np.array(info.k).reshape(3, 3)
    ok = msg.header.frame_id == OPTICAL == info.header.frame_id
    print(f'frame_id       image "{msg.header.frame_id}", camera_info "{info.header.frame_id}"')
    print(f'size           {msg.width}x{msg.height} {msg.encoding}, camera_info {info.width}x{info.height}')
    ok &= (msg.width, msg.height) == (info.width, info.height)
    if len(stamps) > 1:
        print(f'rate           {(len(stamps) - 1) / np.ptp(stamps):.1f} Hz in simulation time, '
              f'{(len(walls) - 1) / np.ptp(walls):.1f} Hz received')
    print(f'intrinsics     fx {K[0, 0]:.2f}  fy {K[1, 1]:.2f}  cx {K[0, 2]:.1f}  cy {K[1, 2]:.1f} px  -> view '
          f'{2 * np.degrees(np.arctan(info.width / 2 / K[0, 0])):.1f} x '
          f'{2 * np.degrees(np.arctan(info.height / 2 / K[1, 1])):.1f} deg')

    tr = node.tf.lookup_transform(OPTICAL, 'world', Time()).transform
    T = matrix(tr.translation, tr.rotation) @ matrix(node.box.pose.position, node.box.pose.orientation)
    h = SIZE / 2                                     # /box_b/pose = centre of the bottom face
    corners = np.array([[x, y, z, 1.0] for x in (-h, h) for y in (-h, h) for z in (0.0, SIZE)])
    pc = (corners @ T.T)[:, :3]
    if pc[:, 2].min() <= 0:
        sys.exit('FAIL Box B is behind the camera - move the arm first')
    uv = pc @ K.T
    uv = uv[:, :2] / uv[:, 2:]
    print(f'Box B centre   {np.round(pc.mean(0), 4)} m in the optical frame, {np.round(uv.mean(0), 1)} px')

    rgb = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :3 * msg.width]
    rgb = rgb.reshape(msg.height, msg.width, 3)
    # pixel i covers [i, i + 1) in Gazebo's projection, so its centre is at i + 0.5
    seen = outline_of_box(rgb)
    if a.out:
        view = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        hull = cv2.convexHull(uv.astype(np.float32))
        cv2.polylines(view, [np.round((hull - 0.5) * 16).astype(np.int32)], True, (0, 255, 0), 1, cv2.LINE_AA, 4)
        cv2.imwrite(a.out, view)
        print(f'image          {a.out}')
    if seen is None:
        sys.exit('FAIL no red box in the image')
    seen, centroid = seen[0] + 0.5, seen[1] + 0.5
    if (seen.min() < 1.5) or (seen[:, 0].max() > msg.width - 1.5) or (seen[:, 1].max() > msg.height - 1.5):
        sys.exit('FAIL Box B is cut off by the image border - move the arm first')
    hull = cv2.convexHull(uv.astype(np.float32))[:, 0, :]
    err = max(distance_to_outline(hull, seen), distance_to_outline(seen, hull))
    m = cv2.moments(hull.reshape(-1, 1, 2))
    shift = centroid - np.array([m['m10'], m['m01']]) / m['m00']
    ok &= err <= a.tol
    print(f'outline        largest gap {err:.2f} px (limit {a.tol:g}), centre shift '
          f'({shift[0]:+.2f}, {shift[1]:+.2f}) px')
    print('OK' if ok else 'FAIL')
    node.destroy_node()
    rclpy.try_shutdown()
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
