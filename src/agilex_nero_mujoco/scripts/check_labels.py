import cv2, numpy as np
from pathlib import Path

img_dir = Path.home() / "nero_ws/wire_dataset/images/train"
lbl_dir = Path.home() / "nero_ws/wire_dataset/labels/train"

img_path = sorted(img_dir.glob("*.png"))[0]
lbl_path = lbl_dir / f"{img_path.stem}.txt"

img = cv2.imread(str(img_path))
h, w = img.shape[:2]

for line in lbl_path.read_text().splitlines():
    parts = list(map(float, line.split()))
    cls_id = int(parts[0])
    pts = np.array(parts[1:], dtype=np.float32).reshape(-1, 2)
    pts[:, 0] *= w
    pts[:, 1] *= h
    cv2.polylines(img, [pts.astype(np.int32)], True, (0, 255, 255), 2)

cv2.imwrite("check_label.png", img)
print(f"Saved check_label.png from {img_path.name}")