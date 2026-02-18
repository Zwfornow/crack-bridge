import os
import cv2
import torch
import numpy as np
from combine.yolo.predict_yolo import YOLOInfer

# ------------------------
# 配置
# ------------------------
IMG_DIR = "../../datasets/crack500/train/images"  # 待预测图片目录
SAVE_DIR = "../../datasets/crack500/train/yolo_predict_labels"                   # 保存 YOLO txt 标签
YOLO_WEIGHT = "./best.pt"
DEVICE = "cuda"

os.makedirs(SAVE_DIR, exist_ok=True)

# ------------------------
# 初始化 YOLO
# ------------------------
yolo_infer = YOLOInfer(YOLO_WEIGHT, device=DEVICE)

# ------------------------
# 遍历图片
# ------------------------
for img_name in os.listdir(IMG_DIR):
    if not img_name.lower().endswith((".jpg", ".png", ".jpeg")):
        continue

    img_path = os.path.join(IMG_DIR, img_name)
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    H, W, _ = img.shape

    preds = yolo_infer.predict(img)  # [{'xyxy':[x1,y1,x2,y2], 'conf':..., 'class':...}, ...]

    lines = []
    for p in preds:
        x1, y1, x2, y2 = p['xyxy']
        class_id = int(p['class'])

        # 转为 YOLO 格式：x_center, y_center, width, height（归一化）
        x_center = ((x1 + x2) / 2) / W
        y_center = ((y1 + y2) / 2) / H
        width = (x2 - x1) / W
        height = (y2 - y1) / H

        lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")

    # 保存 txt 文件
    txt_name = os.path.splitext(img_name)[0] + ".txt"
    txt_path = os.path.join(SAVE_DIR, txt_name)
    with open(txt_path, "w") as f:
        f.write("\n".join(lines))

    print(f"Saved {txt_path} with {len(lines)} boxes")
