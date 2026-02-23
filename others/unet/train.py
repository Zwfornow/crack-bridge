# train.py
import glob
import os
import sys
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
# 获取项目根目录（根据你的路径结构调整，这里假设 combine 文件夹在项目根目录）
project_root = os.path.abspath(os.path.join(current_dir, '../../'))
# 将项目根目录添加到 Python 搜索路径
sys.path.append(project_root)

from others.unet.model import DualUNet
from others.unet.util import mask_to_boundary
import torch
import wandb
from torch.utils.data import DataLoader
from tqdm import tqdm
from combine.fusion_infer import FusionInfer
from config import CFG
from dataset import CrackDataset
from losses import crack_loss
from metrics import precision, recall, dice, iou, boundary_iou

device = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    # ---------- WandB ----------
    wandb.init(
        project=CFG.project,
        name=CFG.run_name,
        config={
            "img_size": CFG.img_size,
            "epochs": CFG.epochs,
            "batch_size": CFG.batch_size,
            "lr": CFG.lr,
            "encoder": CFG.encoder,
            "in_channels": CFG.in_channels,
            "num_classes": CFG.num_classes,
        }
    )

    # ---------- Model ----------
    model = DualUNet().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=CFG.lr
    )

    WEIGHT_UNET = os.path.join(current_dir, '../../others/unet/best_unet.pth')  # 向上两级到 others，再找 unet
    WEIGHT_YOLO = os.path.join(current_dir, '../../combine/yolo/best.pt')  # 向上三级到 crack，再找 combine
    WEIGHT_UNET = os.path.normpath(WEIGHT_UNET)
    WEIGHT_YOLO = os.path.normpath(WEIGHT_YOLO)
    # ---------- Data ----------
    train_imgs = sorted(glob.glob(f"{CFG.train_img_dir}/*"))
    train_masks = sorted(glob.glob(f"{CFG.train_mask_dir}/*"))
    val_imgs = sorted(glob.glob(f"{CFG.val_img_dir}/*"))
    val_masks = sorted(glob.glob(f"{CFG.val_mask_dir}/*"))

    train_ds = CrackDataset(train_imgs, train_masks, CFG.train_yolo_labels_dir, input_size=256)
    val_ds = CrackDataset(val_imgs, val_masks, CFG.train_yolo_labels_dir)

    train_loader = DataLoader(
        train_ds,
        batch_size=CFG.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False
    )

    print("Train images:", len(train_imgs))
    print("Train masks:", len(train_masks))
    print("Train loader length:", len(train_loader))

    best_dice = 0.0

    # ===========================
    #           Training
    # ===========================
    for epoch in range(CFG.epochs):

        # -------- Train --------
        model.train()
        train_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{CFG.epochs}]")

        for img, mask, roi_img, roi_mask in pbar:
            optimizer.zero_grad()
            img = img.to(device)  # [B,3,H,W]
            mask = mask.to(device)  # [B,1,H,W]
            roi_img = roi_img.to(device)
            roi_mask = roi_mask.to(device)

            global_out, roi_out, boundary_out = model(img, roi_img)
            loss_global = crack_loss(global_out, mask)
            loss_roi = crack_loss(roi_out, roi_mask)

            boundary_gt = mask_to_boundary(mask)

            loss_boundary =  torch.nn.functional.binary_cross_entropy_with_logits(
                boundary_out,
                boundary_gt
            )

            alpha = 0.5  # ROI loss 权重，可调整
            loss = loss_global + alpha * loss_roi + 0.2 * loss_boundary

            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")
            wandb.log({
                "train/batch_loss": loss.item(),
            })

        train_loss /= len(train_loader)

        # -------- Validation --------
        model.eval()
        val_p = val_r = val_d = val_i = val_bi = 0.0

        with torch.no_grad():
            for step, (img, mask, roi_img, roi_mask) in enumerate(val_loader):
                img = img.to(device)
                mask = mask.to(device)
                roi_img = roi_img.to(device)

                # DualUNet 返回两个输出
                pred_global, pred_roi, _ = model(img, roi_img)

                # ⭐ 概率化
                pred_global_prob = torch.sigmoid(pred_global)


                # ⭐ 二值化
                pred_global_bin = (pred_global_prob > 0.5).float()

                # 你可以单独评估 global / roi，也可以做融合
                # 这里先用 global 计算指标
                val_p += precision(pred_global_bin, mask).item()
                val_r += recall(pred_global_bin, mask).item()
                val_d += dice(pred_global_bin, mask).item()
                val_i += iou(pred_global_bin, mask).item()
                val_bi += boundary_iou(pred_global_bin, mask).item()

        val_p /= len(val_loader)
        val_r /= len(val_loader)
        val_d /= len(val_loader)
        val_i /= len(val_loader)
        val_bi /= len(val_loader)

        # -------- Log --------
        wandb.log({
            "train/loss": train_loss,
            "val/precision": val_p,
            "val/recall": val_r,
            "val/dice": val_d,
            "val/iou": val_i,
            "val/boundary_iou": val_bi
        })



        torch.save(model.state_dict(), "best_unet.pth")
        wandb.save("best_unet.pth")
        # --------2step Fusion Validation --------
        if epoch % 5 == 0:
            print("start 2 step validation ...")
            val_p = val_r = val_d = val_i = val_bi = 0.0
            fusion = FusionInfer(
                unet_weight=WEIGHT_UNET,
                yolo_weight=WEIGHT_YOLO,
                device=device
            )
            with torch.no_grad():
                for step, (img, mask, roi_img, roi_mask) in enumerate(val_loader):
                    img = img.to(device)
                    mask = mask.to(device)

                    full_mask, yolo_preds, roi_masks = fusion.predict(img)

                    val_p += precision(full_mask, mask).item()
                    val_r += recall(full_mask, mask).item()
                    val_d += dice(full_mask, mask).item()
                    val_i += iou(full_mask, mask).item()
                    val_bi += boundary_iou(full_mask, mask).item()

            val_p /= len(val_loader)
            val_r /= len(val_loader)
            val_d /= len(val_loader)
            val_i /= len(val_loader)
            val_bi /= len(val_loader)

            # -------- Log --------
            wandb.log({
                "fusion/precision": val_p,
                "fusion/recall": val_r,
                "fusion/dice": val_d,
                "fusion/iou": val_i,
                "fusion/boundary_iou": val_bi
            })

    wandb.finish()


if __name__ == "__main__":
    main()