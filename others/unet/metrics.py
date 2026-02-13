# metrics.py
import torch
import torch.nn.functional as F

def _binarize(pred, threshold=0.5):
    pred = torch.sigmoid(pred)
    return (pred > threshold).float()

def precision(pred, target, eps=1e-7):
    pred = _binarize(pred)
    tp = (pred * target).sum()
    fp = (pred * (1 - target)).sum()
    return (tp + eps) / (tp + fp + eps)

def recall(pred, target, eps=1e-7):
    pred = _binarize(pred)
    tp = (pred * target).sum()
    fn = ((1 - pred) * target).sum()
    return (tp + eps) / (tp + fn + eps)

def dice(pred, target, eps=1e-7):
    pred = _binarize(pred)
    inter = (pred * target).sum()
    union = pred.sum() + target.sum()
    return (2 * inter + eps) / (union + eps)

def iou(pred, target, eps=1e-7):
    pred = _binarize(pred)
    inter = (pred * target).sum()
    union = pred.sum() + target.sum() - inter
    return (inter + eps) / (union + eps)


def boundary_iou(pred, target, kernel_size=3, eps=1e-7):
    """
    只计算 mask 边界 IoU
    """
    pred = _binarize(pred)
    target = _binarize(target)

    # 边界提取：卷积求差
    pad = kernel_size // 2
    kernel = torch.ones((1, 1, kernel_size, kernel_size), device=pred.device)

    pred_edge = ((F.conv2d(pred, kernel, padding=pad) < kernel.sum()) & (pred == 1)).float()
    target_edge = ((F.conv2d(target, kernel, padding=pad) < kernel.sum()) & (target == 1)).float()

    # 膨胀 1-2 像素，增加匹配概率
    pred_edge = F.max_pool2d(pred_edge, kernel_size=3, stride=1, padding=1)
    target_edge = F.max_pool2d(target_edge, kernel_size=3, stride=1, padding=1)

    inter = (pred_edge * target_edge).sum()
    union = pred_edge.sum() + target_edge.sum() - inter
    return (inter + eps) / (union + eps)