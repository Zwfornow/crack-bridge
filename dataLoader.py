import os

import cv2
import torch
from matplotlib import pyplot as plt
from torch.utils.data import Dataset
from PIL import Image
import numpy as np

class Crack500Dataset(Dataset):
    def __init__(
        self,
        root,
        transform=None,
        min_area=50
    ):
        self.root = root
        self.transform = transform
        self.min_area = min_area

        self.image_dir = os.path.join(root, "train")
        self.mask_dir = os.path.join(root, "label")

        self.images = sorted(os.listdir(self.image_dir))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]

        img_path = os.path.join(self.image_dir, img_name)
        mask_path = os.path.join(self.mask_dir, img_name.replace(".jpg", ".png"))

        # --- load ---
        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        image = np.array(image)
        mask = np.array(mask)

        mask = (mask > 0).astype(np.uint8)

        # --- mask → bbox ---
        bboxes = mask_to_bboxes(mask, self.min_area)

        # detection label（裂缝统一为 1）
        labels = np.ones(len(bboxes), dtype=np.int64)

        # 转 tensor
        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        mask = torch.from_numpy(mask).unsqueeze(0).float()

        target = {
            "boxes": torch.tensor(bboxes, dtype=torch.float32),
            "labels": torch.tensor(labels),
            "mask": mask
        }

        return image, target


def mask_to_bboxes(mask, min_area=50):
    """
    mask: (H, W) binary
    return: List of [x1, y1, x2, y2]
    """
    bboxes = []

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )

    for i in range(1, num_labels):  # 0 是背景
        x, y, w, h, area = stats[i]
        if area < min_area:
            continue
        bboxes.append([x, y, x + w, y + h])

    return bboxes

def detection_collate_fn(batch):
    images = []
    targets = []

    for img, target in batch:
        images.append(img)
        targets.append(target)

    return images, targets

def visualize_sample(image, target):
    """
    image: Tensor (3, H, W)
    target:
        - boxes: Tensor (N, 4)
        - mask:  Tensor (1, H, W)
    """

    img = image.permute(1, 2, 0).cpu().numpy()
    mask = target["mask"].squeeze(0).cpu().numpy()
    boxes = target["boxes"].cpu().numpy()

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # ======================
    # 左：原图 + mask + bbox
    # ======================
    axes[0].imshow(img)
    axes[0].imshow(mask, cmap="Greens", alpha=0.35)
    axes[0].set_title(f"Image + Mask + BBox (N={len(boxes)})")
    axes[0].axis("off")

    for box in boxes:
        x1, y1, x2, y2 = box
        w, h = x2 - x1, y2 - y1
        rect = plt.Rectangle(
            (x1, y1),
            w,
            h,
            fill=False,
            edgecolor="red",
            linewidth=2
        )
        axes[0].add_patch(rect)

    # ======================
    # 右：GT mask + bbox
    # ======================
    axes[1].imshow(mask, cmap="gray")
    axes[1].set_title("GT Mask + BBox")
    axes[1].axis("off")

    for box in boxes:
        x1, y1, x2, y2 = box
        w, h = x2 - x1, y2 - y1
        rect = plt.Rectangle(
            (x1, y1),
            w,
            h,
            fill=False,
            edgecolor="red",
            linewidth=2
        )
        axes[1].add_patch(rect)

    plt.tight_layout()
    plt.show()