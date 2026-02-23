import numpy as np
import wandb
import torch
import cv2
import torch.nn as nn

def mask_to_boundary(mask, dilation=1):
    """
    mask: [B,1,H,W] 0/1
    """
    kernel = torch.ones((1,1,3,3), device=mask.device)

    dilated = nn.functional.conv2d(mask, kernel, padding=1) > 0
    eroded  = nn.functional.conv2d(mask, kernel, padding=1) == 9

    boundary = (dilated ^ eroded).float()
    return boundary

def create_panel(img, gt, pred):
    """
    img:  [3,H,W] tensor 0~1
    gt:   [1,H,W] tensor 0/1
    pred: [1,H,W] tensor 0/1
    return: numpy H*2, W*2, 3
    """

    img = img.permute(1, 2, 0).numpy()
    img = (img * 255).astype(np.uint8)

    gt = gt.squeeze().numpy().astype(np.uint8) * 255
    pred = pred.squeeze().numpy().astype(np.uint8) * 255

    gt = cv2.cvtColor(gt, cv2.COLOR_GRAY2RGB)
    pred = cv2.cvtColor(pred, cv2.COLOR_GRAY2RGB)

    # overlay
    overlay = img.copy()
    overlay[pred[:, :, 0] > 127] = [255, 0, 0]
    overlay = cv2.addWeighted(img, 0.7, overlay, 0.3, 0)

    top = np.concatenate([img, gt], axis=1)
    bottom = np.concatenate([pred, overlay], axis=1)
    panel = np.concatenate([top, bottom], axis=0)

    return panel


def log_sprite_wandb(img, mask, pred, max_images=4, tag="media/sprite"):
    """
    img:   [B, C, H, W]
    mask:  [B, 1, H, W]
    pred:  [B, 1, H, W]
    """

    img = img[:max_images].detach().cpu()
    mask = mask[:max_images].detach().cpu()
    pred = pred[:max_images].detach().cpu()

    pred = torch.sigmoid(pred)
    pred = (pred > 0.5).float()

    panels = []

    for i in range(img.shape[0]):
        img_vis = img[i]

        if img_vis.shape[0] == 1:
            img_vis = img_vis.repeat(3, 1, 1)

        panel = create_panel(img_vis, mask[i], pred[i])
        panels.append(panel)

    if len(panels) == 0:
        return

    # ⭐ 横向拼接成精灵图
    sprite = np.concatenate(panels, axis=1)

    wandb.log({tag: wandb.Image(sprite)})