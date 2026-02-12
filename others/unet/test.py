import numpy as np
import wandb
import torch
import torchvision

def log_predictions_wandb(img, mask, pred, max_images=4, tag="media/predictions"):
    """
    img:   [B, C, H, W]
    mask:  [B, 1, H, W]
    pred:  [B, 1, H, W]
    """

    images = []

    img = img[:max_images].detach().cpu()
    mask = mask[:max_images].detach().cpu()
    pred = pred[:max_images].detach().cpu()

    pred = torch.sigmoid(pred)
    pred = (pred > 0.5).float()

    for i in range(img.shape[0]):
        img_vis = img[i]
        mask_vis = mask[i]
        pred_vis = pred[i]

        # 单通道 → 3 通道
        if img_vis.shape[0] == 1:
            img_vis = img_vis.repeat(3, 1, 1)

        images.append(
            wandb.Image(
                img_vis,
                masks={
                    "ground_truth": {
                        "mask_data": mask_vis.squeeze(0).numpy(),
                        "class_labels": {1: "crack"}
                    },
                    "prediction": {
                        "mask_data": pred_vis.squeeze(0).numpy(),
                        "class_labels": {1: "crack"}
                    }
                }
            )
        )

    # ⭐ 只有真的有图片才 log
    if len(images) > 0:
        wandb.log({tag: images})