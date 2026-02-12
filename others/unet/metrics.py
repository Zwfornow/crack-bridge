# metrics.py
import torch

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