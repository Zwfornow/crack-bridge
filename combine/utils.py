import os
import cv2

import cv2
import numpy as np
import torch
from matplotlib import pyplot as plt
from ultralytics import YOLO

def visualize_yolo(img, preds, show=True, save_path=None):
    """
      img: np.array RGB (H,W,3)
      preds: list of dict, 每个 dict: {'xyxy': [x1,y1,x2,y2] 或 [xc,yc,w,h], 'conf': float, 'class': int}
      """
    if img.dtype != np.uint8:
        img_vis = (img * 255).astype(np.uint8)
    else:
        img_vis = img.copy()

    overlay = img_vis.copy()

    for box in preds:
        xy = np.array(box['xyxy'])
        conf = box['conf']
        cls = box['class']

        # 如果长度=2或4
        if len(xy) == 4:
            x1, y1, x2, y2 = xy.astype(int)
        elif len(xy) == 2:
            # 假设 xy = [xc, yc]，用 20x20 固定框
            xc, yc = xy.astype(int)
            x1, y1 = xc - 10, yc - 10
            x2, y2 = xc + 10, yc + 10
        else:
            raise ValueError(f"xyxy 长度异常: {len(xy)}")

        label = f"{cls}:{conf:.2f}"
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(overlay, label, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    if show:
        cv2.imshow("YOLO Prediction", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    if save_path is not None:
        cv2.imwrite(save_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    return overlay

def save_visualization(img_rgb, mask, save_dir, name):
    os.makedirs(save_dir, exist_ok=True)

    # mask 转 0/255 方便查看
    mask_vis = (mask * 255).astype("uint8")

    # overlay
    overlay = img_rgb.copy()
    overlay[mask == 1] = [255, 0, 0]  # 红色裂缝
    blended = cv2.addWeighted(img_rgb, 0.7, overlay, 0.3, 0)

    # 保存（注意 RGB → BGR）
    cv2.imwrite(os.path.join(save_dir, name + "_img.png"),
                cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))

    cv2.imwrite(os.path.join(save_dir, name + "_mask.png"), mask_vis)

    cv2.imwrite(os.path.join(save_dir, name + "_overlay.png"),
                cv2.cvtColor(blended, cv2.COLOR_RGB2BGR))

def parse_xyxy(box):
    """
    安全解析 YOLO 输出
    box: {'xyxy': numpy.array / tensor / list, 'conf': float}
    返回 x1, y1, x2, y2, conf
    """
    conf = float(box.get('conf', 0.0))
    xyxy = box.get('xyxy', [0, 0, 0, 0])

    # 转为 numpy 数组
    if isinstance(xyxy, torch.Tensor):
        xyxy = xyxy.detach().cpu().numpy()
    elif isinstance(xyxy, list):
        xyxy = np.array(xyxy)
    # 如果是 numpy 数组就不用处理

    x1, y1, x2, y2 = xyxy[:4].astype(int)
    return x1, y1, x2, y2, conf
def visualize_fusion(
    img_tensor,
    gt_mask_tensor,
    yolo_preds,
    roi_masks,
    full_mask,
    global_mask=None,
    threshold=0.5
):
    """
    可视化 FusionInfer.predict 输出
    参数:
        img_tensor: [C,H,W] 或 [1,C,H,W] 原图 Tensor
        gt_mask_tensor: [H,W] 或 [1,H,W] 或 [1,1,H,W] Ground truth mask
        yolo_preds: list of dict (单 batch)
        roi_masks: list of dict (单 batch)
        full_mask: [H,W] Tensor，最终融合 mask
        global_mask: 可选 [H,W] Tensor，全图 UNet mask
        threshold: 二值化阈值
    """

    # ----------------------
    # 处理图像
    # ----------------------
    if img_tensor.dim() == 4:
        img = img_tensor[0]
    else:
        img = img_tensor
    img = img.permute(1,2,0).cpu().numpy()  # H,W,C
    if img.max() <= 1:
        img = (img * 255).astype(np.uint8)
    H,W,C = img.shape

    # ----------------------
    # 处理 GT mask
    # ----------------------
    if gt_mask_tensor.dim() == 4:
        gt_mask = gt_mask_tensor[0,0]
    elif gt_mask_tensor.dim() == 3:
        gt_mask = gt_mask_tensor[0]
    else:
        gt_mask = gt_mask_tensor
    gt_mask = gt_mask.cpu().numpy()

    # ----------------------
    # 准备绘图
    # ----------------------
    n_cols = 6 if global_mask is not None else 5
    fig, axes = plt.subplots(1, n_cols, figsize=(4*n_cols,5))

    # ---- 原图 ----
    axes[0].imshow(img)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    # ---- GT mask ----
    axes[1].imshow(gt_mask, cmap="gray")
    axes[1].set_title("Ground Truth Mask")
    axes[1].axis("off")

    # ---- YOLO 框 ----
    img_boxes = img.copy()
    for box in yolo_preds:
        x1, y1, x2, y2, conf = parse_xyxy(box)

        # 保证在图像范围内
        x1 = max(0, min(W - 1, x1))
        y1 = max(0, min(H - 1, y1))
        x2 = max(0, min(W - 1, x2))
        y2 = max(0, min(H - 1, y2))

        if x2 <= x1 or y2 <= y1:
            continue

        cv2.rectangle(img_boxes, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img_boxes, f"{conf:.2f}", (x1, max(y1 - 5, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    axes[2].imshow(img_boxes)
    axes[2].set_title("YOLO Boxes")
    axes[2].axis("off")

    # ---- ROI mask ----
    roi_overlay = img.copy()
    for roi in roi_masks:
        mask_prob = roi['mask_prob'].cpu().numpy()
        x1, y1, x2, y2 = roi['box'].cpu().numpy().astype(int)
        # resize mask_prob 到 ROI 尺寸
        mask_resized = cv2.resize(mask_prob, (x2 - x1, y2 - y1))
        roi_overlay[y1:y2, x1:x2][mask_resized > threshold] = [0,255,0]
    axes[3].imshow(roi_overlay)
    axes[3].set_title("ROI Mask Overlay")
    axes[3].axis("off")

    # ---- 全图 UNet mask ----
    if global_mask is not None:
        global_overlay = img.copy()
        global_np = global_mask.cpu().numpy()
        global_overlay[global_np > threshold] = [0,0,255]
        axes[4].imshow(global_overlay)
        axes[4].set_title("Global UNet Overlay")
        axes[4].axis("off")
        fusion_idx = 5
    else:
        fusion_idx = 4

    # ---- 融合 mask ----
    final_overlay = img.copy()
    full_np = full_mask.cpu().numpy()
    final_overlay[full_np > threshold] = [255,0,0]
    axes[fusion_idx].imshow(final_overlay)
    axes[fusion_idx].set_title("Fusion Mask Overlay")
    axes[fusion_idx].axis("off")

    plt.tight_layout()
    plt.show()