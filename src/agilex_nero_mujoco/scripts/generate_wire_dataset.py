#!/usr/bin/env python3
"""
Generate synthetic RGB + YOLO-seg polygon dataset from MuJoCo.
Outputs:
  wire_dataset/
    images/train/*.png, images/val/*.png
    labels/train/*.txt, labels/val/*.txt
"""
import os
import random
from pathlib import Path
import cv2
import numpy as np
import mujoco

# ---------------------------------------------------------------------------
# CONFIG — Edit these to match your scene.xml
# ---------------------------------------------------------------------------
XML_PATH = os.path.expanduser(
    "~/nero_ws/src/agilex_nero_mujoco/models/nero/scene.xml"
)
CAMERA_NAME = "d405"
OUT_DIR = Path(os.path.expanduser("~/nero_ws/wire_dataset"))

IMG_W, IMG_H = 640, 480
TARGET_POSITIVE = 200  # frames WITH wire instances (set to 50 for a quick test)
TARGET_EMPTY = 20      # background frames with NO wire instances
MAX_ATTEMPTS = 2000    # safety cap so the loop never hangs forever
VAL_RATIO = 0.2

# Map geom-name prefixes -> YOLO class ID.
TARGET_CLASSES = {
    "w0_": 0,  # Red wire
    "c0_": 1,  # Blue cable
    "w1_": 2,  # Green wire
    "w2_": 3,  # Yellow/orange wire
}

READY_JOINTS = {
    "joint1": 0.0,
    "joint2": -0.5,
    "joint3": 0.0,
    "joint4": 1.9486,
    "joint5": 0.0,
    "joint6": 0.0,
    "joint7": 1.25,  # increase/decrease slightly to pitch the d405 camera more downward
}

# Names of tabletop/floor geoms for color randomization
TABLE_GEOM_NAMES = ["work_table_geom", "floor"]

# Arm joint names to jitter slightly for camera-angle diversity
ARM_JOINTS = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7"]

# Minimum contour area (pixels) to keep a polygon
MIN_AREA_PX = 25
# ---------------------------------------------------------------------------


def ensure_dirs():
    for split in ("train", "val"):
        (OUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)


def build_geom_to_class_map(model):
    """Map MuJoCo geom IDs -> class_id based on TARGET_CLASSES prefixes."""
    geom_to_class = {}
    for gid in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
        if not name:
            continue
        for prefix, cls_id in TARGET_CLASSES.items():
            if name.startswith(prefix):
                geom_to_class[gid] = cls_id
                break
    return geom_to_class


def mask_to_yolo_polygons(binary_mask, class_id, img_w, img_h):
    """Convert a binary uint8 mask (0/255) into normalized YOLO-seg polygon lines."""
    lines = []
    contours, _ = cv2.findContours(
        binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    for cnt in contours:
        if cv2.contourArea(cnt) < MIN_AREA_PX:
            continue
        epsilon = 0.002 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, epsilon, True)
        if len(approx) < 3:
            continue

        coords = []
        for pt in approx.reshape(-1, 2):
            x = np.clip(pt[0] / float(img_w), 0.0, 1.0)
            y = np.clip(pt[1] / float(img_h), 0.0, 1.0)
            coords.append(f"{x:.6f} {y:.6f}")

        lines.append(f"{class_id} " + " ".join(coords))
    return lines


def randomize_scene(model, data, base_qpos, base_rgba, base_light_diffuse, table_gids):
    """Apply lightweight domain randomization for each frame."""
    data.qpos[:] = base_qpos
    data.qvel[:] = 0.0

    # 1. Jitter arm joints slightly so the wrist d405 sees varied viewpoints
    for jname in ARM_JOINTS:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            qadr = model.jnt_qposadr[jid]
            data.qpos[qadr] += np.random.uniform(-0.1, 0.1)

    # 2. Randomize tabletop/background colors slightly
    for gid in table_gids:
        noise = np.random.uniform(-0.12, 0.12, size=3)
        rgb = np.clip(base_rgba[gid, :3] + noise, 0.05, 0.95)
        model.geom_rgba[gid, :3] = rgb

    # 3. Randomize lighting intensity if lights exist
    for lid in range(model.nlight):
        scale = np.random.uniform(0.6, 1.4)
        model.light_diffuse[lid, :] = np.clip(
            base_light_diffuse[lid, :] * scale, 0.0, 1.0
        )

    # 4. Perturb free-joint objects (wires/cables on the table)
    for jid in range(model.njnt):
        if model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
            qadr = model.jnt_qposadr[jid]
            data.qpos[qadr + 0] += np.random.uniform(-0.08, 0.08)
            data.qpos[qadr + 1] += np.random.uniform(-0.08, 0.08)
            yaw = np.random.uniform(-np.pi, np.pi)
            data.qpos[qadr + 3] = np.cos(yaw / 2.0)  # w
            data.qpos[qadr + 4] = 0.0                # x
            data.qpos[qadr + 5] = 0.0                # y
            data.qpos[qadr + 6] = np.sin(yaw / 2.0)  # z

    mujoco.mj_forward(model, data)


def main():
    ensure_dirs()
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)

    # Set the arm to the ready pose before saving base_qpos
    for jname, val in READY_JOINTS.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            qadr = model.jnt_qposadr[jid]
            data.qpos[qadr] = val
    mujoco.mj_forward(model, data)

    geom_to_class = build_geom_to_class_map(model)
    if not geom_to_class:
        raise RuntimeError(
            f"No geoms matched TARGET_CLASSES prefixes: {list(TARGET_CLASSES.keys())}. "
            "Update TARGET_CLASSES to match geom names in your scene.xml."
        )
    print(f"Matched {len(geom_to_class)} target geoms.")

    # Baselines for clean randomization
    base_qpos = data.qpos.copy()
    base_rgba = model.geom_rgba.copy()
    base_light_diffuse = model.light_diffuse.copy()

    table_gids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        for name in TABLE_GEOM_NAMES
    ]
    table_gids = [gid for gid in table_gids if gid >= 0]

    renderer = mujoco.Renderer(model, height=IMG_H, width=IMG_W)

    pos_count = 0
    empty_count = 0
    total_saved = 0
    attempts = 0

    while (
        (pos_count < TARGET_POSITIVE or empty_count < TARGET_EMPTY)
        and attempts < MAX_ATTEMPTS
    ):
        attempts += 1
        randomize_scene(
            model, data, base_qpos, base_rgba, base_light_diffuse, table_gids
        )

        # Once we have enough positives, rotate joint1 away to capture empty tabletop views
        if pos_count >= TARGET_POSITIVE and empty_count < TARGET_EMPTY:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "joint1")
            if jid >= 0:
                data.qpos[model.jnt_qposadr[jid]] += np.random.choice(
                    [-1.0, 1.0]
                ) * np.random.uniform(0.8, 1.5)
            mujoco.mj_forward(model, data)

        # Render RGB (H, W, 3) uint8 in RGB order
        renderer.disable_segmentation_rendering()
        renderer.update_scene(data, camera=CAMERA_NAME)
        rgb = renderer.render()

        # Render Segmentation (H, W, 2) int32: channel 0 = obj_id, channel 1 = obj_type
        renderer.enable_segmentation_rendering()
        renderer.update_scene(data, camera=CAMERA_NAME)
        seg = renderer.render()
        renderer.disable_segmentation_rendering()

        obj_ids = seg[:, :, 0]
        obj_types = seg[:, :, 1]
        is_geom = obj_types == int(mujoco.mjtObj.mjOBJ_GEOM)

        # Build YOLO label lines grouped by class_id
        yolo_lines = []
        unique_classes = set(geom_to_class.values())
        for cls_id in sorted(unique_classes):
            class_gids = [g for g, c in geom_to_class.items() if c == cls_id]
            mask = np.isin(obj_ids, class_gids) & is_geom
            if np.any(mask):
                binary = mask.astype(np.uint8) * 255
                yolo_lines.extend(
                    mask_to_yolo_polygons(binary, cls_id, IMG_W, IMG_H)
                )

        has_instances = len(yolo_lines) > 0

        # Skip frames we already have enough of
        if has_instances and pos_count >= TARGET_POSITIVE:
            continue
        if not has_instances and empty_count >= TARGET_EMPTY:
            continue

        if has_instances:
            pos_count += 1
        else:
            empty_count += 1

        split = "val" if random.random() < VAL_RATIO else "train"
        stem = f"{total_saved:05d}"
        total_saved += 1

        # Save RGB (convert RGB -> BGR for OpenCV)
        img_path = OUT_DIR / "images" / split / f"{stem}.png"
        cv2.imwrite(str(img_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

        # Save YOLO polygon labels (empty file for background images)
        lbl_path = OUT_DIR / "labels" / split / f"{stem}.txt"
        lbl_path.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""))

        if total_saved % 25 == 0 or (
            pos_count == TARGET_POSITIVE and empty_count == TARGET_EMPTY
        ):
            print(
                f"Saved {total_saved} | pos: {pos_count}/{TARGET_POSITIVE}, "
                f"empty: {empty_count}/{TARGET_EMPTY} | last: {len(yolo_lines)} instances ({split}/)"
            )

    renderer.close()
    print(
        f"Done. Saved {pos_count} positive + {empty_count} empty images "
        f"in {attempts} attempts -> {OUT_DIR}"
    )


if __name__ == "__main__":
    main()