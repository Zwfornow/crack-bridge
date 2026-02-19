import glob

import optuna
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from combine.fusion_infer import FusionInfer
from combine.utils import visualize_fusion
from others.unet.config import CFG
from others.unet.dataset import CrackDataset
from others.unet.metrics import precision, recall, dice, boundary_iou, iou


device = "cuda" if torch.cuda.is_available() else "cpu"
# --------------------------- 配置 ---------------------------
WEIGHT_UNET = './unet/best_unet.pth'
WEIGHT_YOLO = './yolo/best.pt'
VAL_IMG_DIR = "../datasets/crack500/val/images"
VAL_MASK_DIR = "../datasets/crack500/val/mask"

# VAL_IMG_DIR = "test_data/images"
# VAL_MASK_DIR = "test_data/mask"

# --------------------------- 模型 ---------------------------
fusion = FusionInfer(
    unet_weight=WEIGHT_UNET,
    yolo_weight=WEIGHT_YOLO,
    device=device
)
# --------------------------- 数据 ---------------------------
val_imgs = sorted(glob.glob(f"{VAL_IMG_DIR}/*"))
val_masks = sorted(glob.glob(f"{VAL_MASK_DIR}/*"))

val_ds = CrackDataset(val_imgs, val_masks, CFG.train_yolo_labels_dir)
val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)

# 自定义验证函数
def eval_on_val_set(fusion: FusionInfer):
    fusion.device = "cuda"
    fusion.unet_model.eval()
    fusion.yolo_infer.model.eval()

    total_iou = 0
    total_count = 0

    with torch.no_grad():
        for img_tensor, gt_mask,_ ,_  in val_loader:  # img_tensor: [1,C,H,W], gt_mask: [1,H,W]
            img_tensor = img_tensor.to(fusion.device)
            gt_mask = gt_mask.to(fusion.device)

            pred_mask, _, _ = fusion.predict(img_tensor)  # [B,H,W]
            pred_mask = pred_mask.float()

            # 计算 IoU
            intersection = (pred_mask * gt_mask).sum()
            union = ((pred_mask + gt_mask) > 0).float().sum()
            if union > 0:
                total_iou += (intersection / union).item()
                total_count += 1

    return total_iou / max(total_count, 1)  # 平均 IoU

# Optuna 目标函数
def objective(trial):
    # 搜索参数
    global_weight = trial.suggest_uniform("global_weight", 0.4, 0.8)
    threshold = trial.suggest_uniform("threshold", 0.5, 0.8)
    min_area = trial.suggest_int("min_area", 5, 50)

    fusion = FusionInfer(
        unet_weight=WEIGHT_UNET,
        yolo_weight=WEIGHT_YOLO,
        global_weight=global_weight,
        threshold=threshold,
        min_area=min_area,
        device="cuda"
    )

    miou = eval_on_val_set(fusion)
    return miou

# 创建 Optuna Study
study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=30)  # 可以根据计算资源增加 n_trials

print("Best params found:")
print(study.best_params)
print("Best mIoU:", study.best_value)