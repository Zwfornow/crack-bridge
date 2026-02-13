import os
import cv2

import cv2
import numpy as np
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


def visualize_fusion(img_tensor, gt_mask_tensor, yolo_preds, roi_masks, full_mask):
    """
    可视化两阶段融合结果

    参数：
    - img_tensor: [C,H,W] 或 [1,C,H,W] 原图 Tensor (0~1 或 0~255)
    - gt_mask_tensor: [H,W] 或 [1,H,W] Ground truth mask (0/1)
    - yolo_preds: YOLO预测列表 [{'xyxy':[x1,y1,x2,y2],'conf':..,'class':..}, ...]
    - roi_masks: list of dict, 每个 dict 包含 roi_index, box, mask Tensor [H_roi,W_roi]
    - full_mask: [H,W] Tensor, 最终融合 mask

    功能：
    - 展示原图、GT mask、YOLO框、ROI mask、最终融合 mask
    """

    # 如果有 batch 维度，去掉
    if img_tensor.dim() == 4:
        img = img_tensor[0]
    else:
        img = img_tensor
    if gt_mask_tensor.dim() == 3:
        gt_mask = gt_mask_tensor[0]
    else:
        gt_mask = gt_mask_tensor
    img = img.permute(1, 2, 0).cpu().numpy()  # [H,W,C]
    if img.max() <= 1:
        img = (img * 255).astype(np.uint8)

    H, W, C = img.shape

    # 绘制原图 + GT mask
    fig, axes = plt.subplots(1, 5, figsize=(20, 5))
    axes[0].imshow(img)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(gt_mask.cpu(), cmap="gray")
    axes[1].set_title("Ground Truth Mask")
    axes[1].axis("off")

    # YOLO 框
    img_boxes = img.copy()
    for box in yolo_preds:
        x1, y1, x2, y2 = map(int, box['xyxy'])
        cv2.rectangle(img_boxes, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img_boxes, f"{box['conf']:.2f}", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    axes[2].imshow(img_boxes)
    axes[2].set_title("YOLO Boxes")
    axes[2].axis("off")

    # ROI mask
    roi_overlay = img.copy()
    for roi in roi_masks:
        mask_roi = roi['mask'].cpu().numpy()
        x1, y1, x2, y2 = map(int, roi['box'].cpu().numpy())
        # 将 roi mask 映射回原图
        roi_overlay[y1:y2, x1:x2][mask_roi > 0] = [0, 255, 0]
    axes[3].imshow(roi_overlay)
    axes[3].set_title("ROI UNet Mask")
    axes[3].axis("off")

    # 最终融合 mask
    final_overlay = img.copy()
    final_mask_np = full_mask.cpu().numpy()
    final_overlay[final_mask_np > 0] = [255, 0, 0]
    axes[4].imshow(final_overlay)
    axes[4].set_title("Full Mask Overlay")
    axes[4].axis("off")

    plt.tight_layout()
    plt.show()