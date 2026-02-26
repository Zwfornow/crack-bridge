import torch
import numpy as np
import cv2
import segmentation_models_pytorch as smp

from combine.unet.predict_unet import UNetInfer
from combine.yolo.predict_yolo import YOLOInfer
from others.unet.config import CFG
from others.unet.model import DualUNet


class FusionInfer:
    def __init__(
        self,
        unet_weight,
        yolo_weight,
        device="cuda",
        input_size=256,
        global_weight=0.8,   # 全图概率权重（抑制FP）
        threshold=0.65,      # 最终二值阈值
        min_area=10          # 小连通域过滤（像素）
    ):
        self.device = device
        self.global_weight = global_weight
        self.threshold = threshold
        self.min_area = min_area

        # ===== UNet =====
        self.unet_model = DualUNet().to(device)

        self.unet_model.load_state_dict(
            torch.load(unet_weight, map_location=device)
        )

        self.unet_infer = UNetInfer(
            self.unet_model,
            device=device,
            input_size=input_size
        )

        # ===== YOLO =====
        self.yolo_infer = YOLOInfer(yolo_weight, device=device)

    # =========================
    # 小连通域过滤
    # =========================
    def remove_small_components(self, mask_np):
        if self.min_area <= 0:
            return mask_np

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask_np.astype(np.uint8), connectivity=8
        )

        filtered = np.zeros_like(mask_np, dtype=np.uint8)

        for i in range(1, num_labels):  # 跳过背景
            area = stats[i, cv2.CC_STAT_AREA]
            if area >= self.min_area:
                filtered[labels == i] = 1

        return filtered

        # ------------------------
        # 主预测
        # ------------------------

    @torch.no_grad()
    def predict(self, img_tensor):
        """
        img_tensor: [B,C,H,W]  0~1 或 0~255
        返回:
            full_masks:   [B,H,W] uint8   融合最终结果
            global_masks: [B,H,W] uint8   全图UNet结果
            all_yolo_preds
            all_roi_masks
        """
        B, C, H, W = img_tensor.shape

        full_masks = torch.zeros((B, H, W), dtype=torch.uint8, device=self.device)
        global_masks = torch.zeros((B, H, W), dtype=torch.uint8, device=self.device)

        all_yolo_preds = []
        all_roi_masks = []

        for b in range(B):
            img = img_tensor[b]  # [C,H,W]

            # ===== 1️⃣ YOLO =====
            yolo_input = img.unsqueeze(0)
            yolo_preds = self.yolo_infer.predict(yolo_input)
            all_yolo_preds.append(yolo_preds)

            # ===== 2️⃣ ROI & 全图 UNet =====
            if len(yolo_preds) == 0:
                # 没有 ROI，全图预测
                mask_global, mask_roi, prob_global, prob_roi = self.unet_infer.predict(
                    img.unsqueeze(0), return_prob=True
                )

                mask_global = mask_global.squeeze(0).squeeze(0)
                prob_global = prob_global.squeeze(0).squeeze(0)

                global_masks[b] = mask_global  # ✅ 保存 global mask

                prob_roi_full = torch.zeros((H, W), device=self.device)
                final_prob = prob_global
                roi_masks = []

            else:
                # 有 ROI
                prob_roi_full = torch.zeros((H, W), device=self.device)
                roi_masks = []

                for i, box in enumerate(yolo_preds):
                    xyxy = torch.tensor(
                        box['xyxy'], device=self.device, dtype=torch.long
                    )
                    x1, y1 = max(0, xyxy[0].item()), max(0, xyxy[1].item())
                    x2, y2 = min(W, xyxy[2].item()), min(H, xyxy[3].item())
                    if x2 <= x1 or y2 <= y1:
                        continue

                    roi = img[:, y1:y2, x1:x2].unsqueeze(0)
                    if roi.numel() == 0:
                        continue

                    # ROI UNet
                    _, _, _, prob_roi = self.unet_infer.predict(
                        img.unsqueeze(0), roi, return_prob=True
                    )
                    prob_roi = prob_roi.squeeze(0).squeeze(0)

                    prob_roi_full[y1:y2, x1:x2] = torch.max(
                        prob_roi_full[y1:y2, x1:x2],
                        prob_roi
                    )

                    roi_masks.append({
                        "roi_index": i,
                        "box": xyxy,
                        "mask_prob": prob_roi
                    })

                # ===== 全图 UNet =====
                mask_global, _, prob_global, _ = self.unet_infer.predict(
                    img.unsqueeze(0), return_prob=True
                )

                mask_global = mask_global.squeeze(0).squeeze(0)
                prob_global = prob_global.squeeze(0).squeeze(0)

                global_masks[b] = mask_global  # ✅ 保存 global mask

                # 概率融合
                final_prob = torch.max(
                    prob_global * self.global_weight,
                    prob_roi_full
                )

            # ===== 3️⃣ 二值化 & 小连通域过滤 =====
            final_mask = (final_prob > self.threshold).float()
            final_mask_np = final_mask.cpu().numpy().astype(np.uint8)
            final_mask_np = self.remove_small_components(final_mask_np)
            final_mask = torch.from_numpy(final_mask_np).to(self.device)

            full_masks[b] = final_mask
            all_roi_masks.append(roi_masks)

        return full_masks, global_masks, all_yolo_preds, all_roi_masks