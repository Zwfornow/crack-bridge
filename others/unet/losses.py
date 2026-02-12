# losses.py
import segmentation_models_pytorch as smp

dice = smp.losses.DiceLoss(mode="binary")
bce = smp.losses.SoftBCEWithLogitsLoss()

def crack_loss(pred, target):
    return 0.5 * bce(pred, target) + 0.5 * dice(pred, target)