import glob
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

# --------------------------- 两阶段融合推理 ---------------------------
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------- 验证循环 ---------------------------
val_p = 0.0
val_r = 0.0
val_dice = 0.0
val_i = 0.0
val_bi = 0.0

pbar = tqdm(val_loader, desc="Validation")
for step, (img, mask, roi_img, roi_mask) in enumerate(val_loader):
    img_tensor = img.to(device)
    mask_tensor = mask.to(device)

    full_masks,global_mask, all_yolo_preds, all_roi_masks = fusion.predict(img_tensor)

    # 增加batch+channel维度，方便指标计算
    if full_masks.dim() == 2:
        full_mask_b = full_masks.unsqueeze(0).unsqueeze(0)
    else:
        full_mask_b = full_masks
    if mask_tensor.dim() == 2:
        mask_b = mask_tensor.unsqueeze(0).unsqueeze(0)
    elif mask_tensor.dim() == 3:
        mask_b = mask_tensor.unsqueeze(0)
    else:
        mask_b = mask_tensor

    # --------------------------- 指标 ---------------------------
    val_p += precision(full_mask_b, mask_b).item()
    val_r += recall(full_mask_b, mask_b).item()
    val_dice += dice(full_mask_b, mask_b).item()
    val_i += iou(full_mask_b,mask_b).item()
    val_bi += boundary_iou(full_mask_b.float(), mask_b.float()).item()


    visualize_fusion(
        img_tensor[0],
        mask_tensor[0],
        all_yolo_preds[0],
        all_roi_masks[0],
        full_masks[0],
        global_mask[0]
    )

# --------------------------- 平均指标 ---------------------------
n = len(val_loader)
print("Precision:", val_p/n)
print("Recall:", val_r/n)
print("Dice:", val_dice/n)
print("IoU:", val_i/n)
print("Boundary IoU:", val_bi/n)
