import os
import random

import cv2
import numpy as np
from tqdm import tqdm

# =====================
# 参数区（你可以调的只有这里）
# =====================
MIN_AREA = 50        # 连通域最小像素数（去噪）
EXPAND_PIXELS = 15   # bbox 向外扩张，给上下文
CLASS_ID = 0         # 裂缝类别 id

# =====================
# 核心函数
# =====================
def mask_to_yolo(mask, img_w, img_h):
    labels = []

    # 确保是二值
    mask = (mask > 0).astype(np.uint8)

    num_labels, components = cv2.connectedComponents(mask)

    for i in range(1, num_labels):
        ys, xs = np.where(components == i)
        if len(xs) < MIN_AREA:
            continue

        x1, x2 = xs.min(), xs.max()
        y1, y2 = ys.min(), ys.max()

        # bbox 扩张
        x1 = max(0, x1 - EXPAND_PIXELS)
        y1 = max(0, y1 - EXPAND_PIXELS)
        x2 = min(img_w - 1, x2 + EXPAND_PIXELS)
        y2 = min(img_h - 1, y2 + EXPAND_PIXELS)

        # YOLO 归一化格式
        xc = ((x1 + x2) / 2) / img_w
        yc = ((y1 + y2) / 2) / img_h
        w  = (x2 - x1) / img_w
        h  = (y2 - y1) / img_h

        labels.append(f"{CLASS_ID} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

    return labels


# =====================
# 主处理流程
# =====================
def process_split(split):
    img_dir = f"crack500/{split}/images"
    mask_dir = f"crack500/{split}/labels"
    label_dir = f"crack500/{split}/yolo_labels"

    os.makedirs(label_dir, exist_ok=True)

    img_files = sorted(os.listdir(img_dir))

    for name in tqdm(img_files, desc=f"Processing {split}"):
        img_path = os.path.join(img_dir, name)
        mask_path = os.path.join(mask_dir, name.replace(".jpg", ".png"))
        label_path = os.path.join(label_dir, name.replace(".jpg", ".txt"))

        img = cv2.imread(img_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if img is None or mask is None:
            continue

        h, w = img.shape[:2]

        labels = mask_to_yolo(mask, w, h)

        # 即使没有裂缝，也要生成空 txt（YOLO 需要）
        with open(label_path, "w") as f:
            for line in labels:
                f.write(line + "\n")


def visualize_and_save(img, label_path, save_path):
    img = img.copy()
    h, w = img.shape[:2]

    if os.path.exists(label_path):
        with open(label_path) as f:
            for line in f:
                cls, xc, yc, bw, bh = map(float, line.split())

                x1 = int((xc - bw / 2) * w)
                y1 = int((yc - bh / 2) * h)
                x2 = int((xc + bw / 2) * w)
                y2 = int((yc + bh / 2) * h)

                # ⚠️ 正确的 rectangle 调用
                cv2.rectangle(
                    img,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cv2.imwrite(save_path, img)

if __name__ == "__main__":
    # for split in ["train", "val"]:
    #     process_split(split)
    img_dir = "crack500/train/images"
    label_dir = "crack500/train/yolo_labels"

    img_names = os.listdir(img_dir)
    sample_names = random.sample(img_names, 10)

    os.makedirs("random_check_mask_to_yolo_result", exist_ok=True)

    for name in sample_names:
        img = cv2.imread(os.path.join(img_dir, name))
        label = os.path.join(label_dir, name.replace(".jpg", ".txt"))
        save = os.path.join("check_vis", name)

        visualize_and_save(img, label, save)