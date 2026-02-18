import torch
import numpy as np
import cv2
import segmentation_models_pytorch as smp

from combine.unet.predict_unet import UNetInfer
from combine.yolo.predict_yolo import YOLOInfer
from others.unet.config import CFG


class FusionInfer:
    def __init__(
        self,
        unet_weight,
        yolo_weight,
        device="cuda",
        input_size=256,
        global_weight=0.6,   # 全图概率权重（抑制FP）
        threshold=0.65,      # 最终二值阈值
        min_area=20          # 小连通域过滤（像素）
    ):
        self.device = device
        self.global_weight = global_weight
        self.threshold = threshold
        self.min_area = min_area

        # ===== UNet =====
        self.unet_model = smp.Unet(
            encoder_name=CFG.encoder,
            in_channels=CFG.in_channels,
            classes=CFG.num_classes,
            activation=None
        ).to(device)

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

    # =========================
    # 主预测
    # =========================
    @torch.no_grad()
    def predict(self, img_tensor):
        """
        img_tensor: [B,C,H,W]  0~1 或 0~255
        返回:
            full_masks: [B,H,W] uint8
            all_yolo_preds
            all_roi_masks
        """
        B, C, H, W = img_tensor.shape

        full_masks = torch.zeros((B, H, W), dtype=torch.uint8, device=self.device)
        all_yolo_preds = []
        all_roi_masks = []

        for b in range(B):
            img = img_tensor[b]  # [C,H,W]

            # ===== 1️⃣ 全图 UNet 概率 =====
            _, prob_global = self.unet_infer.predict(
                img.unsqueeze(0), return_prob=True
            )  # [1,1,H,W]
            prob_global = prob_global.squeeze(0).squeeze(0)  # [H,W]

            # ===== 2️⃣ YOLO =====
            yolo_input = img.unsqueeze(0)
            yolo_preds = self.yolo_infer.predict(yolo_input)
            all_yolo_preds.append(yolo_preds)

            # ROI 概率图（初始化为0）
            prob_roi_full = torch.zeros((H, W), device=self.device)

            roi_masks = []

            # ===== 3️⃣ YOLO 空检测 → 直接用全图 =====
            if len(yolo_preds) == 0:
                final_prob = prob_global
            else:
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

                    # ===== ROI UNet 概率 =====
                    _, prob_roi = self.unet_infer.predict(
                        roi, return_prob=True
                    )  # [1,1,h,w]

                    prob_roi = prob_roi.squeeze(0).squeeze(0)

                    # 放回 full 尺寸
                    prob_roi_full[y1:y2, x1:x2] = torch.max(
                        prob_roi_full[y1:y2, x1:x2],
                        prob_roi
                    )

                    roi_masks.append({
                        "roi_index": i,
                        "box": xyxy,
                        "mask_prob": prob_roi
                    })

                # ===== 4️⃣ 概率融合 =====
                final_prob = torch.max(
                    prob_global * self.global_weight,
                    prob_roi_full
                )

            # ===== 5️⃣ 二值化 =====
            final_mask = (final_prob > self.threshold).float()

            # ===== 6️⃣ 小连通域过滤（CPU上做） =====
            final_mask_np = final_mask.cpu().numpy().astype(np.uint8)
            final_mask_np = self.remove_small_components(final_mask_np)

            final_mask = torch.from_numpy(final_mask_np).to(self.device)

            full_masks[b] = final_mask
            all_roi_masks.append(roi_masks)

        return full_masks, all_yolo_preds, all_roi_masks
