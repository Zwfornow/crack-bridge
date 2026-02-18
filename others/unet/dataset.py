import glob
import random
import os

import cv2
import numpy as np
import torch
from matplotlib import pyplot as plt
from torch.utils.data import Dataset, DataLoader

from others.unet.config import CFG


class CrackDataset(Dataset):
    def __init__(self, img_paths, mask_paths, yolo_label_dir, input_size=256,
                 crop_prob=0):
        """
        full_image_prob: 使用整张图的概率
        yolo_label_dir: 对应图片的 YOLO txt 文件目录
        """
        self.img_paths = img_paths
        self.mask_paths = mask_paths
        self.yolo_label_dir = yolo_label_dir
        self.input_size = input_size
        self.crop_prob = crop_prob

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        # ------------------------
        # 读取图像和 mask
        # ------------------------
        img = cv2.imread(self.img_paths[idx])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(self.mask_paths[idx], cv2.IMREAD_GRAYSCALE)

        H, W = mask.squeeze().shape

        # ------------------------
        # 是否直接使用全图
        # ------------------------
        crop = random.random() < self.crop_prob
        roi_img, roi_mask = img, mask

        if crop:
            # ------------------------
            # 读取 YOLO ROI 框
            # ------------------------
            img_name = os.path.basename(self.img_paths[idx])
            txt_name = os.path.splitext(img_name)[0] + ".txt"
            txt_path = os.path.join(self.yolo_label_dir, txt_name)

            if os.path.exists(txt_path):
                with open(txt_path, "r") as f:
                    lines = f.readlines()
                if len(lines) > 0:
                    # 随机选择一个 ROI 框
                    line = random.choice(lines).strip()
                    class_id, x_c, y_c, w_box, h_box = map(float, line.split())
                    # 转回像素坐标
                    x1 = int((x_c - w_box / 2) * W)
                    y1 = int((y_c - h_box / 2) * H)
                    x2 = int((x_c + w_box / 2) * W)
                    y2 = int((y_c + h_box / 2) * H)

                    # 保证在图片范围内
                    x1 = max(0, x1)
                    y1 = max(0, y1)
                    x2 = min(W, x2)
                    y2 = min(H, y2)

                    if x2 > x1 and y2 > y1:
                        roi_img = img[y1:y2, x1:x2]
                        roi_mask = mask[y1:y2, x1:x2]

        # ------------------------
        # 缩放到 UNet 输入尺寸
        # ------------------------
        roi_img = cv2.resize(roi_img, (self.input_size, self.input_size))
        roi_mask = cv2.resize(roi_mask, (self.input_size, self.input_size),
                              interpolation=cv2.INTER_NEAREST)

        # ------------------------
        # 转 Tensor
        # ------------------------
        roi_img = torch.from_numpy(roi_img).permute(2, 0, 1).float() / 255.0
        roi_mask = torch.from_numpy(roi_mask).unsqueeze(0).float() / 255.0

        return roi_img, roi_mask


if __name__ == "__main__":
    train_imgs = sorted(glob.glob(f"{CFG.train_img_dir}/*"))
    train_masks = sorted(glob.glob(f"{CFG.train_mask_dir}/*"))
    yolo_labels = CFG.train_yolo_labels_dir

    dataset = CrackDataset(
        train_imgs,
        train_masks,
        yolo_labels,
        input_size=256,
        crop_prob=1
    )
    train_loader = DataLoader(
        dataset,
        batch_size=CFG.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )

    for img, mask in train_loader:
        img_np = img[0].permute(1, 2, 0).numpy()
        mask_np = mask[0].squeeze(0).numpy()

        if img_np.max() <= 1:
            img_np = (img_np * 255).astype(np.uint8)

        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        axes[0].imshow(img_np)
        axes[0].set_title("Image / ROI")
        axes[0].axis("off")

        axes[1].imshow(mask_np, cmap="gray")
        axes[1].set_title("Mask / ROI")
        axes[1].axis("off")

        plt.show()
        break
