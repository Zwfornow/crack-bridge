import segmentation_models_pytorch as smp
import torch.nn.functional as F

dice_loss_fn = smp.losses.DiceLoss(mode="binary")  # 改名字
bce_loss_fn = F.binary_cross_entropy_with_logits  # PyTorch 自带

def crack_loss(pred, target, alpha=5.0):
    weight = target * (alpha - 1.0) + 1.0

    bce_loss = bce_loss_fn(pred, target, weight=weight)
    dice_loss = dice_loss_fn(pred, target)

    return 0.5 * bce_loss + 0.5 * dice_loss