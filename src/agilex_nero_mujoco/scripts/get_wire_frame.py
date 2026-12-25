#!/usr/bin/env python3
"""
Single-shot D405 wire detection, 3D endpoint TF broadcasting, MoveIt 2 pick,
and gripper close.

Pipeline (runs once on the first complete RGB + Depth + CameraInfo + TF set):
  1. YOLO11-seg + skimage skeletonize on the D405 RGB frame
  2. Two-pass BFS on the largest skeleton component -> true wire endpoints
  3. Deproject endpoints & skeleton path using CameraInfo intrinsics + depth
  4. Transform into base_link via TF2 and broadcast static TFs for:
       - <wire>_<idx>_end_a / _end_b   (detected wire ends)
       - <wire>_<idx>_grasp_target     (slightly before end, jaw perp to wire)
       - <wire>_<idx>_ee_target        (compensated pose for planning tip link)
  5. Save debug overlay image to /tmp/wire_detection_debug.png
  6. MoveIt 2 (/move_action): pre-grasp pose -> grasp pose -> close gripper
"""

from collections import deque
import os
import threading
import cv2
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import TransformStamped, Pose
from shape_msgs.msg import SolidPrimitive
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import (
    Constraints,
    PositionConstraint,
    OrientationConstraint,
    BoundingVolume,
    MoveItErrorCodes,
)
from control_msgs.action import GripperCommand

from cv_bridge import CvBridge
from tf2_ros import StaticTransformBroadcaster, TransformListener
from tf2_ros.buffer import Buffer
from ultralytics import YOLO
from skimage.morphology import skeletonize

# ---------------------------------------------------------------------------
# CONFIG — Verify these against your topics, URDF/SRDF, and controller YAML
# ---------------------------------------------------------------------------
MODEL_PATH = os.path.expanduser("~/nero_ws/best_openvino_model")
RGB_TOPIC = "/mujoco_camera_plugin/d405/color"
DEPTH_TOPIC = "/mujoco_camera_plugin/d405/depth"
CAMERA_INFO_TOPIC = "/mujoco_camera_plugin/d405/camera_info"

BASE_FRAME = "base_link"
OPTICAL_FRAME_FALLBACK = "d405_optical_frame"

# MoveIt 2 config (check your SRDF <group name="..."> and tip link)
MOVE_GROUP_NAME = "arm"
PLANNING_TIP_LINK = "link7"     # Link in your MoveIt move group
GRASP_LINK = "grasp_frame"      # Fingertip/grasp frame published by RSP
MOVE_ACTION_NAME = "/move_action"

# Gripper action config (gripper_joint1 slide range in nero.xml is 0.0 - 0.05)
GRIPPER_ACTION_NAME = "/gripper_controller/gripper_cmd"
GRIPPER_OPEN_POS = 0.045
GRIPPER_CLOSE_POS = 0.005 
GRIPPER_MAX_EFFORT = 10.0

# Detection / grasp geometry
CONF_THRESH = 0.4
IMGSZ = 640
TARGET_CLASS_NAME = "red_wire"        # Set e.g. "red_wire" to pick a specific class, or None for first detected
WHICH_END = "closest"           # "closest" (nearest base_link), "end_a", or "end_b"
GRASP_OFFSET_FROM_END_M = 0.03  # Move 3 cm inward from wire end along skeleton
TANGENT_WINDOW_PX = 8           # Neighbor offset along skeleton for tangent yaw
DEPTH_PATCH_RADIUS_PX = 2       # 5x5 patch for median depth sampling
MIN_DEPTH_M = 0.02
MAX_DEPTH_M = 2.5

# Z safety / offset tuning (in BASE_FRAME coordinates)
GRASP_CLEARANCE_Z_M = 0.005     # Extra height above detected wire center
MIN_GRASP_Z_BASE_M = 0.005      # Hard floor clamp for grasp_frame Z in base_link
PRE_GRASP_OFFSET_Z_M = 0.08     # Vertical hover height above grasp pose
FALLBACK_GRIPPER_Z_OFFSET_M = 0.19  # Used only if TF link7 -> grasp_frame is unavailable

EXECUTE_MOTION = True           # Set False for TF + debug image dry run
DEBUG_IMAGE_PATH = "/tmp/wire_detection_debug.png"
# ---------------------------------------------------------------------------


def quat_to_rotmat(x: float, y: float, z: float, w: float) -> np.ndarray:
    """Convert (x, y, z, w) quaternion to a 3x3 rotation matrix."""
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w),       2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w),       2.0 * (y * z + x * w),       1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def rotmat_to_quat(R: np.ndarray) -> tuple:
    """Convert a 3x3 rotation matrix to (x, y, z, w) quaternion."""
    trace = float(np.trace(R))
    if trace > 0.0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    q /= np.linalg.norm(q)
    return float(q[0]), float(q[1]), float(q[2]), float(q[3])


def make_top_down_rotmat(grasp_yaw: float) -> np.ndarray:
    c, s = np.cos(grasp_yaw), np.sin(grasp_yaw)
    r_base = np.array([
        [ 0.0, -1.0,  0.0],
        [ 0.0,  0.0,  1.0],
        [-1.0,  0.0,  0.0],
    ], dtype=np.float64)
    
    r_yaw = np.array([
        [c, -s, 0.0],
        [s,  c, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    return r_yaw @ r_base  


def make_homogeneous(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def invert_homogeneous(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t
    return T_inv


def extract_longest_skeleton_path(skel_bool: np.ndarray) -> list[tuple[int, int]]:
    """
    Keep the largest 8-connected skeleton component and run two-pass BFS
    (tree diameter) to return an ordered [(u, v), ...] path between its two
    true ends while ignoring small branches/spurs.
    """
    skel_u8 = skel_bool.astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(skel_u8, connectivity=8)
    if num_labels <= 1:
        return []

    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    ys, xs = np.where(labels == largest_label)
    if len(xs) < 10:
        return []

    nodes = set(zip(xs.tolist(), ys.tolist()))

    def bfs(start):
        visited = {start}
        parent = {start: None}
        q = deque([(start, 0)])
        farthest = start
        max_dist = 0
        while q:
            curr, dist = q.popleft()
            if dist > max_dist:
                max_dist = dist
                farthest = curr
            cx, cy = curr
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nxt = (cx + dx, cy + dy)
                    if nxt in nodes and nxt not in visited:
                        visited.add(nxt)
                        parent[nxt] = curr
                        q.append((nxt, dist + 1))
        return farthest, parent

    end_a, _ = bfs((int(xs[0]), int(ys[0])))
    end_b, parent_map = bfs(end_a)

    path = []
    cur = end_b
    while cur is not None:
        path.append(cur)
        cur = parent_map[cur]
    path.reverse()
    return path


class WireDetector(Node):
    def __init__(self):
        super().__init__("wire_detector_node")

        self.cb_group = ReentrantCallbackGroup()
        self.bridge = CvBridge()

        # TF2 buffer + listener + static broadcaster (keeps endpoint TFs alive in RViz)
        self.buffer = Buffer()
        self.tf_listener = TransformListener(self.buffer, self)
        self.static_tf_broadcaster = StaticTransformBroadcaster(self)

        # Action clients for MoveIt 2 and gripper
        self.move_client = ActionClient(
            self, MoveGroup, MOVE_ACTION_NAME, callback_group=self.cb_group
        )
        self.gripper_client = ActionClient(
            self, GripperCommand, GRIPPER_ACTION_NAME, callback_group=self.cb_group
        )

        # Load YOLO11-seg model
        self.get_logger().info(f"Loading YOLO model from {MODEL_PATH}...")
        self.yolo = YOLO(MODEL_PATH, task="segment")

        # State for single-shot capture
        self.latest_depth_msg = None
        self.camera_info = None
        self.detection_done = False

        # Subscriptions (sensor_data QoS matches both BestEffort and Reliable publishers)
        self.info_sub = self.create_subscription(
            CameraInfo, CAMERA_INFO_TOPIC, self.info_callback,
            qos_profile_sensor_data, callback_group=self.cb_group
        )
        self.depth_sub = self.create_subscription(
            Image, DEPTH_TOPIC, self.depth_callback,
            qos_profile_sensor_data, callback_group=self.cb_group
        )
        self.rgb_sub = self.create_subscription(
            Image, RGB_TOPIC, self.rgb_callback,
            qos_profile_sensor_data, callback_group=self.cb_group
        )

        self.get_logger().info("Waiting for CameraInfo, Depth, and RGB frames...")

    def info_callback(self, msg: CameraInfo):
        if self.camera_info is None:
            self.camera_info = msg
            self.get_logger().info(
                f"Got CameraInfo (frame={msg.header.frame_id}, "
                f"fx={msg.k[0]:.1f}, fy={msg.k[4]:.1f}, cx={msg.k[2]:.1f}, cy={msg.k[5]:.1f})"
            )

    def depth_callback(self, msg: Image):
        if not self.detection_done:
            self.latest_depth_msg = msg

    def rgb_callback(self, msg: Image):
        if self.detection_done or self.latest_depth_msg is None or self.camera_info is None:
            return

        # Lock single-shot capture and offload processing/actions to a worker thread
        self.detection_done = True
        rgb_msg = msg
        depth_msg = self.latest_depth_msg
        cam_info = self.camera_info

        threading.Thread(
            target=self.run_pipeline,
            args=(rgb_msg, depth_msg, cam_info),
            daemon=True,
        ).start()

    # ------------------------------------------------------------------
    # Depth & geometry helpers
    # ------------------------------------------------------------------
    def _depth_to_meters(self, depth_msg: Image, target_hw: tuple[int, int]) -> np.ndarray:
        raw = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding="passthrough")
        if depth_msg.encoding == "16UC1":
            depth_m = raw.astype(np.float32) * 0.001
        else:
            depth_m = raw.astype(np.float32)

        h, w = target_hw
        if depth_m.shape[:2] != (h, w):
            depth_m = cv2.resize(depth_m, (w, h), interpolation=cv2.INTER_NEAREST)
        return depth_m

    def _sample_depth_m(
        self, depth_m: np.ndarray, mask: np.ndarray, u: int, v: int
    ) -> float | None:
        h, w = depth_m.shape
        r = DEPTH_PATCH_RADIUS_PX
        y0, y1 = max(0, v - r), min(h, v + r + 1)
        x0, x1 = max(0, u - r), min(w, u + r + 1)

        d_patch = depth_m[y0:y1, x0:x1]
        m_patch = mask[y0:y1, x0:x1] > 0

        # Prefer valid depth pixels strictly inside the wire mask
        vals = d_patch[m_patch & np.isfinite(d_patch) & (d_patch > MIN_DEPTH_M) & (d_patch < MAX_DEPTH_M)]
        if vals.size == 0:
            vals = d_patch[np.isfinite(d_patch) & (d_patch > MIN_DEPTH_M) & (d_patch < MAX_DEPTH_M)]
        if vals.size == 0:
            return None
        return float(np.median(vals))

    @staticmethod
    def _pixel_to_optical(u: int, v: int, z: float, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
        # Standard ROS optical frame convention: +X right, +Y down, +Z forward
        return np.array([(u - cx) * z / fx, (v - cy) * z / fy, z], dtype=np.float64)

    def _make_tf(self, child_frame: str, pos: np.ndarray, quat_xyzw: tuple, stamp) -> TransformStamped:
        t = TransformStamped()
        t.header.stamp = stamp
        t.header.frame_id = BASE_FRAME
        t.child_frame_id = child_frame
        t.transform.translation.x = float(pos[0])
        t.transform.translation.y = float(pos[1])
        t.transform.translation.z = float(pos[2])
        t.transform.rotation.x = float(quat_xyzw[0])
        t.transform.rotation.y = float(quat_xyzw[1])
        t.transform.rotation.z = float(quat_xyzw[2])
        t.transform.rotation.w = float(quat_xyzw[3])
        return t

    def _compute_ee_target(self, grasp_pos: np.ndarray, R_base_grasp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Convert desired GRASP_LINK pose in BASE_FRAME into PLANNING_TIP_LINK pose
        using T_base_ee = T_base_grasp @ inv(T_ee_grasp).
        """
        T_base_grasp = make_homogeneous(R_base_grasp, grasp_pos)
        try:
            tf_ee_grasp = self.buffer.lookup_transform(
                PLANNING_TIP_LINK, GRASP_LINK, rclpy.time.Time(), timeout=Duration(seconds=2.0)
            )
            tr = tf_ee_grasp.transform.translation
            rq = tf_ee_grasp.transform.rotation
            T_ee_grasp = make_homogeneous(
                quat_to_rotmat(rq.x, rq.y, rq.z, rq.w),
                np.array([tr.x, tr.y, tr.z], dtype=np.float64),
            )
            T_base_ee = T_base_grasp @ invert_homogeneous(T_ee_grasp)
            return T_base_ee[:3, 3], T_base_ee[:3, :3]
        except Exception as exc:
            self.get_logger().warn(
                f"TF {PLANNING_TIP_LINK} -> {GRASP_LINK} unavailable ({exc}); "
                f"using fallback Z offset +{FALLBACK_GRIPPER_Z_OFFSET_M:.3f} m."
            )
            return grasp_pos + np.array([0.0, 0.0, FALLBACK_GRIPPER_Z_OFFSET_M]), R_base_grasp

    # ------------------------------------------------------------------
    # Main single-shot pipeline
    # ------------------------------------------------------------------
    def run_pipeline(self, rgb_msg: Image, depth_msg: Image, cam_info: CameraInfo):
        bgr = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding="bgr8")
        h, w = bgr.shape[:2]
        depth_m = self._depth_to_meters(depth_msg, (h, w))
        overlay = bgr.copy()

        # Camera intrinsics from CameraInfo K matrix
        fx, fy = float(cam_info.k[0]), float(cam_info.k[4])
        cx, cy = float(cam_info.k[2]), float(cam_info.k[5])
        optical_frame = depth_msg.header.frame_id or cam_info.header.frame_id or OPTICAL_FRAME_FALLBACK

        if optical_frame != "d405_optical_frame":
            self.get_logger().warn(
                f"Depth frame_id is '{optical_frame}'. Verify it uses ROS optical convention "
                "(+X right, +Y down, +Z forward) before executing motion."
            )

        # Lookup optical_frame -> base_link once
        try:
            tf_base_cam = self.buffer.lookup_transform(
                BASE_FRAME, optical_frame, rclpy.time.Time(), timeout=Duration(seconds=3.0)
            )
        except Exception as exc:
            self.get_logger().error(f"Could not look up TF {BASE_FRAME} <- {optical_frame}: {exc}")
            return

        ct = tf_base_cam.transform.translation
        cq = tf_base_cam.transform.rotation
        R_bc = quat_to_rotmat(cq.x, cq.y, cq.z, cq.w)
        t_bc = np.array([ct.x, ct.y, ct.z], dtype=np.float64)

        # Run YOLO11-seg once
        results = self.yolo.predict(bgr, conf=CONF_THRESH, imgsz=IMGSZ, verbose=False)[0]
        if results.masks is None or len(results.masks.xy) == 0:
            self.get_logger().warn("No wires detected in frame.")
            cv2.imwrite(DEBUG_IMAGE_PATH, overlay)
            return

        classes = results.boxes.cls.int().cpu().tolist()
        confs = results.boxes.conf.cpu().tolist()

        stamp = self.get_clock().now().to_msg()
        all_tfs = []
        selected_target = None

        for idx, (poly, cls_id, conf) in enumerate(zip(results.masks.xy, classes, confs)):
            if len(poly) < 3:
                continue

            cls_name = str(self.yolo.names.get(cls_id, f"wire_{cls_id}")).replace(" ", "_")
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask, [poly.astype(np.int32)], 255)

            skel = skeletonize(mask > 0)
            path = extract_longest_skeleton_path(skel)
            if len(path) < 10:
                self.get_logger().warn(f"{cls_name}_{idx}: skeleton path too short, skipping.")
                continue

            # Compute 3D points along the ordered skeleton path
            pts_3d = []
            pts_uv = []
            for (u, v) in path:
                z = self._sample_depth_m(depth_m, mask, u, v)

                if z is not None:
                    p = R_bc @ self._pixel_to_optical(u, v, z, fx, fy, cx, cy) + t_bc

                    pts_3d.append(p)
                    pts_uv.append((u, v))

            if len(pts_3d) < 5:
                self.get_logger().warn(f"{cls_name}_{idx}: insufficient valid depth points along wire.")
                continue

            p_end_a = pts_3d[0]
            p_end_b = pts_3d[-1]
            uv_end_a = pts_uv[0]
            uv_end_b = pts_uv[-1]

            # Broadcast static TFs at both ends of this detected wire
            id_quat = (0.0, 0.0, 0.0, 1.0)
            all_tfs.append(self._make_tf(f"{cls_name}_{idx}_end_a", p_end_a, id_quat, stamp))
            all_tfs.append(self._make_tf(f"{cls_name}_{idx}_end_b", p_end_b, id_quat, stamp))

            # Choose which end to approach and walk inward by GRASP_OFFSET_FROM_END_M
            if WHICH_END == "end_b":
                ordered_3d, ordered_uv = list(reversed(pts_3d)), list(reversed(pts_uv))
            elif WHICH_END == "end_a":
                ordered_3d, ordered_uv = pts_3d, pts_uv
            else:  # "closest" to base_link origin in XY
                if np.linalg.norm(p_end_b[:2]) < np.linalg.norm(p_end_a[:2]):
                    ordered_3d, ordered_uv = list(reversed(pts_3d)), list(reversed(pts_uv))
                else:
                    ordered_3d, ordered_uv = pts_3d, pts_uv

            end_pos = ordered_3d[0]
            grasp_idx = 0
            for k, p in enumerate(ordered_3d):
                grasp_idx = k
                if np.linalg.norm(p - end_pos) >= GRASP_OFFSET_FROM_END_M:
                    break

            grasp_pos = ordered_3d[grasp_idx].copy()
            grasp_pos[2] = max(grasp_pos[2] + GRASP_CLEARANCE_Z_M, MIN_GRASP_Z_BASE_M)

            # Local wire tangent -> perpendicular jaw orientation (XY plane top-down)
            ia = max(0, grasp_idx - TANGENT_WINDOW_PX)
            ib = min(len(ordered_3d) - 1, grasp_idx + TANGENT_WINDOW_PX)
            tangent = ordered_3d[ib] - ordered_3d[ia]
            wire_yaw = float(np.arctan2(tangent[1], tangent[0]))
            grasp_yaw = wire_yaw + (np.pi / 2.0)

            R_base_grasp = make_top_down_rotmat(grasp_yaw)
            q_grasp = rotmat_to_quat(R_base_grasp)

            ee_pos, R_base_ee = self._compute_ee_target(grasp_pos, R_base_grasp)
            q_ee = rotmat_to_quat(R_base_ee)

            all_tfs.append(self._make_tf(f"{cls_name}_{idx}_grasp_target", grasp_pos, q_grasp, stamp))
            all_tfs.append(self._make_tf(f"{cls_name}_{idx}_ee_target", ee_pos, q_ee, stamp))

            ############### Debug Image ##################
            overlay[skel] = (255, 255, 255)
            cv2.circle(overlay, uv_end_a, 5, (0, 0, 255), -1)   # red = end_a
            cv2.circle(overlay, uv_end_b, 5, (255, 0, 0), -1)   # blue = end_b
            cv2.circle(overlay, ordered_uv[grasp_idx], 6, (0, 255, 0), -1)  # green = grasp point
            cv2.putText(
                overlay, f"{cls_name}_{idx} ({conf:.2f})",
                (uv_end_a[0], max(15, uv_end_a[1] - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA
            )

            self.get_logger().info(
                f"{cls_name}_{idx}: end_a={np.round(p_end_a, 3)}, end_b={np.round(p_end_b, 3)}, "
                f"grasp={np.round(grasp_pos, 3)}, ee_target({PLANNING_TIP_LINK})={np.round(ee_pos, 3)}, "
                f"grasp_yaw={np.rad2deg(grasp_yaw):.1f} deg"
            )

            if selected_target is None and (TARGET_CLASS_NAME is None or cls_name == TARGET_CLASS_NAME):
                selected_target = (cls_name, ee_pos, q_ee)

        # Publish all static TFs together so transient-local latches every frame
        if all_tfs:
            self.static_tf_broadcaster.sendTransform(all_tfs)
            self.get_logger().info(f"Broadcast {len(all_tfs)} static TF frames under '{BASE_FRAME}'.")

        cv2.imwrite(DEBUG_IMAGE_PATH, overlay)
        self.get_logger().info(f"Saved debug detection overlay to {DEBUG_IMAGE_PATH}")

        ################################################

        if selected_target is None:
            self.get_logger().warn("No matching wire target selected.")
            return

        if not EXECUTE_MOTION:
            self.get_logger().info("EXECUTE_MOTION=False — check TFs in RViz before enabling.")
            return

        wire_name, ee_pos, q_ee = selected_target
        pre_grasp_pos = ee_pos.copy()
        pre_grasp_pos[2] += PRE_GRASP_OFFSET_Z_M

        self.get_logger().info(f"Planning pick for '{wire_name}': pre-grasp -> grasp -> close gripper")
        if not self.move_to_pose(pre_grasp_pos, q_ee, label="pre-grasp"):
            return
        if not self.move_to_pose(ee_pos, q_ee, label="grasp"):
            return

        self.set_gripper(GRIPPER_OPEN_POS, label="open")
        if not self.move_to_pose(ee_pos, q_ee, label="grasp"):
            return
        self.set_gripper(GRIPPER_CLOSE_POS, label="close")

    # ------------------------------------------------------------------
    # Action client helpers (safe on worker thread)
    # ------------------------------------------------------------------
    @staticmethod
    def _wait_future(future, timeout_sec: float = 30.0):
        event = threading.Event()
        future.add_done_callback(lambda _: event.set())
        if not event.wait(timeout=timeout_sec):
            raise TimeoutError(f"Action timed out after {timeout_sec:.1f}s")
        return future.result()

    def move_to_pose(self, pos: np.ndarray, quat_xyzw: tuple, label: str = "target") -> bool:
        if not self.move_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error(f"MoveGroup action server '{MOVE_ACTION_NAME}' not available.")
            return False

        target_pose = Pose()
        target_pose.position.x = float(pos[0])
        target_pose.position.y = float(pos[1])
        target_pose.position.z = float(pos[2])
        target_pose.orientation.x = float(quat_xyzw[0])
        target_pose.orientation.y = float(quat_xyzw[1])
        target_pose.orientation.z = float(quat_xyzw[2])
        target_pose.orientation.w = float(quat_xyzw[3])

        # Position constraint box/sphere around target pose
        pos_constraint = PositionConstraint()
        pos_constraint.header.frame_id = BASE_FRAME
        pos_constraint.link_name = PLANNING_TIP_LINK
        pos_constraint.weight = 1.0
        bv = BoundingVolume()
        sphere = SolidPrimitive()
        sphere.type = SolidPrimitive.SPHERE
        sphere.dimensions = [0.005]  # 5 mm position tolerance
        bv.primitives.append(sphere)
        bv.primitive_poses.append(target_pose)
        pos_constraint.constraint_region = bv

        # Orientation constraint
        ori_constraint = OrientationConstraint()
        ori_constraint.header.frame_id = BASE_FRAME
        ori_constraint.link_name = PLANNING_TIP_LINK
        ori_constraint.orientation = target_pose.orientation
        ori_constraint.absolute_x_axis_tolerance = 0.1
        ori_constraint.absolute_y_axis_tolerance = 0.1
        ori_constraint.absolute_z_axis_tolerance = 0.1
        ori_constraint.weight = 1.0

        constraints = Constraints()
        constraints.position_constraints.append(pos_constraint)
        constraints.orientation_constraints.append(ori_constraint)

        goal = MoveGroup.Goal()
        goal.request.group_name = MOVE_GROUP_NAME
        goal.request.num_planning_attempts = 5
        goal.request.allowed_planning_time = 5.0
        goal.request.max_velocity_scaling_factor = 0.3
        goal.request.max_acceleration_scaling_factor = 0.3
        goal.request.goal_constraints.append(constraints)
        goal.planning_options.plan_only = False
        goal.planning_options.replan = True
        goal.planning_options.replan_attempts = 3

        self.get_logger().info(f"Sending MoveIt {label} goal for {PLANNING_TIP_LINK}: {np.round(pos, 3)}")
        try:
            goal_handle = self._wait_future(self.move_client.send_goal_async(goal), timeout_sec=10.0)
            if not goal_handle.accepted:
                self.get_logger().error(f"MoveIt rejected {label} goal.")
                return False
            result = self._wait_future(goal_handle.get_result_async(), timeout_sec=30.0).result
        except TimeoutError as exc:
            self.get_logger().error(f"MoveIt {label} error: {exc}")
            return False

        if result.error_code.val != MoveItErrorCodes.SUCCESS:
            self.get_logger().error(
                f"MoveIt {label} failed with error code {result.error_code.val}"
            )
            return False

        self.get_logger().info(f"Reached {label} pose successfully.")
        return True

    def set_gripper(self, position: float, label: str = "move") -> bool:
        if not self.gripper_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error(
                f"Gripper action server '{GRIPPER_ACTION_NAME}' not available. "
                "Check `ros2 action list | grep gripper`."
            )
            return False

        goal = GripperCommand.Goal()
        goal.command.position = float(position)
        goal.command.max_effort = float(GRIPPER_MAX_EFFORT)

        self.get_logger().info(f"Gripper {label} to position={position:.4f}...")
        try:
            goal_handle = self._wait_future(self.gripper_client.send_goal_async(goal), timeout_sec=10.0)
            if not goal_handle.accepted:
                self.get_logger().error(f"Gripper {label} goal rejected.")
                return False
            self._wait_future(goal_handle.get_result_async(), timeout_sec=10.0)
        except TimeoutError as exc:
            self.get_logger().error(f"Gripper {label} error: {exc}")
            return False

        self.get_logger().info(f"Gripper {label} command finished.")
        return True

    def close_gripper(self) -> bool:
        if not self.gripper_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error(
                f"Gripper action server '{GRIPPER_ACTION_NAME}' not available. "
                "Check `ros2 action list | grep gripper`."
            )
            return False

        goal = GripperCommand.Goal()
        goal.command.position = float(GRIPPER_CLOSE_POS)
        goal.command.max_effort = float(GRIPPER_MAX_EFFORT)

        self.get_logger().info(f"Closing gripper to position={GRIPPER_CLOSE_POS:.4f}...")
        try:
            goal_handle = self._wait_future(self.gripper_client.send_goal_async(goal), timeout_sec=10.0)
            if not goal_handle.accepted:
                self.get_logger().error("Gripper goal rejected.")
                return False
            self._wait_future(goal_handle.get_result_async(), timeout_sec=10.0)
        except TimeoutError as exc:
            self.get_logger().error(f"Gripper close error: {exc}")
            return False

        self.get_logger().info("Gripper close command finished.")
        return True


def main(args=None):
    rclpy.init(args=args)
    node = WireDetector()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()