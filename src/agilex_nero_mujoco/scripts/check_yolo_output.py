#!/usr/bin/env python3
"""
Real-time MuJoCo + YOLO11-seg + Skeletonization visualizer.
Opens:
  1. Interactive MuJoCo passive viewer (move arm joints / drag wires freely)
  2. OpenCV window showing d405 RGB + YOLO masks + 1px skeleton centerlines
Press 'q' in the OpenCV window to quit.
"""
import os
import time
import cv2
import numpy as np
import mujoco
import mujoco.viewer
from ultralytics import YOLO
from skimage.morphology import skeletonize

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
XML_PATH = os.path.expanduser(
    "~/nero_ws/src/agilex_nero_mujoco/models/nero/scene.xml"
)
MODEL_PATH = os.path.expanduser("~/nero_ws/best.pt")  # path to downloaded best.pt
CAMERA_NAME = "d405"

IMG_W, IMG_H = 640, 480
CONF_THRESH = 0.4
IMGSZ = 640

READY_JOINTS = {
    "joint1": 0.0,
    "joint2": -0.5,
    "joint3": 0.0,
    "joint4": 1.9486,
    "joint5": 0.0,
    "joint6": 0.0,
    "joint7": 1.25,
}

# BGR colors for mask overlays (one per class ID)
CLASS_COLORS = {
    0: (0, 0, 255),     # red_wire
    1: (255, 100, 0),   # blue_cable
    2: (0, 220, 0),     # green_wire
    3: (0, 180, 255),   # orange_wire
}
# ---------------------------------------------------------------------------


def main():
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)

    # Start the arm in the ready pose AND set actuator targets to hold it there
    for jname, val in READY_JOINTS.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            data.qpos[model.jnt_qposadr[jid]] = val

        # Find the actuator driving this joint and set its target ctrl
        for aid in range(model.nu):
            if model.actuator_trnid[aid, 0] == jid:
                data.ctrl[aid] = val
    mujoco.mj_forward(model, data)

    print(f"Loading YOLO model from {MODEL_PATH}...")
    yolo = YOLO(MODEL_PATH)

    renderer = mujoco.Renderer(model, height=IMG_H, width=IMG_W)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        print("Running! Drag joints/wires in MuJoCo viewer. Press 'q' in OpenCV window to exit.")
        while viewer.is_running():
            t0 = time.time()

            # Step physics and sync with the interactive viewer
            mujoco.mj_step(model, data)
            viewer.sync()

            # Render RGB from the wrist d405 camera
            renderer.update_scene(data, camera=CAMERA_NAME)
            rgb = renderer.render()
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            overlay = bgr.copy()

            # Run YOLO11-seg inference
            results = yolo.predict(bgr, conf=CONF_THRESH, imgsz=IMGSZ, verbose=False)[0]

            if results.masks is not None and len(results.masks.xy) > 0:
                classes = results.boxes.cls.int().cpu().tolist()
                confs = results.boxes.conf.cpu().tolist()

                for poly, cls_id, conf in zip(results.masks.xy, classes, confs):
                    if len(poly) < 3:
                        continue

                    color = CLASS_COLORS.get(cls_id, (200, 200, 200))
                    pts = poly.astype(np.int32)

                    # 1. Rasterize this single wire instance polygon into a binary mask
                    mask = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
                    cv2.fillPoly(mask, [pts], 255)

                    # 2. Blend translucent mask overlay onto the image
                    colored_mask = np.zeros_like(bgr)
                    colored_mask[mask > 0] = color
                    overlay = cv2.addWeighted(overlay, 1.0, colored_mask, 0.35, 0)

                    # 3. Classical skeletonization -> 1-pixel centerline
                    skel = skeletonize(mask > 0)
                    overlay[skel] = (255, 255, 255)

                    # 4. Draw label near the start of the polygon
                    label = f"{yolo.names.get(cls_id, cls_id)} {conf:.2f}"
                    lx, ly = int(pts[0][0]), max(15, int(pts[0][1]) - 5)
                    cv2.putText(
                        overlay, label, (lx, ly),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA
                    )

            fps = 1.0 / max(1e-6, time.time() - t0)
            cv2.putText(
                overlay, f"FPS: {fps:.1f}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA
            )

            cv2.imshow("d405 YOLO-Seg + Skeleton", overlay)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break

    renderer.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()