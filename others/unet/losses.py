# losses.py
import segmentation_models_pytorch as smp




def crack_loss(pred, target, alpha = 5):
    # 给裂缝像素更大权重
    weight = target * (alpha - 1.0) + 1.0  # 背景=1, 裂缝=alpha

    dice = smp.losses.DiceLoss(mode="binary")
    bce = smp.losses.SoftBCEWithLogitsLoss()

    return 0.5 * bce(pred, target, weight= weight) + 0.5 * dice(pred, target)