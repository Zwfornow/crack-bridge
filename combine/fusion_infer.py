import segmentation_models_pytorch as smp
import torch

from combine.unet.predict_unet import UNetInfer
from combine.yolo.predict_yolo import YOLOInfer
from others.unet.config import CFG
device = "cuda" if torch.cuda.is_available() else "cpu"

class FusionInfer:
    def __init__(self, unet_weight, yolo_weight, device=device, input_size=256):
        self.device = device

        # UNet
        self.unet_model = smp.Unet(
            encoder_name=CFG.encoder,
            in_channels=CFG.in_channels,
            classes=CFG.num_classes,
            activation=None
        ).to(device)
        self.unet_model.load_state_dict(torch.load(unet_weight, map_location=device))
        self.unet_infer = UNetInfer(self.unet_model, device=device, input_size=input_size)

        # YOLO
        self.yolo_infer = YOLOInfer(yolo_weight, device=device)

    @torch.no_grad()
    def predict(self, img_tensor):
        """
        img_tensor: [B,C,H,W]  Tensor, 不去掉 batch
        返回:
            full_masks: [B,H,W]  Tensor
            all_yolo_preds: list of list of dict，每个 batch 的 YOLO 预测
            all_roi_masks: list of list of dict，每个 batch 的 ROI mask
        """
        B, C, H, W = img_tensor.shape

        full_masks = torch.zeros((B, H, W), dtype=torch.uint8, device=self.device)
        all_yolo_preds = []
        all_roi_masks = []

        for b in range(B):
            img = img_tensor[b]  # [C,H,W]

            # 先跑全图 UNet
            global_mask = self.unet_infer.predict(img.unsqueeze(0))  # [1,1,H,W]
            global_mask = global_mask.squeeze(0).squeeze(0).to(torch.uint8)

            # YOLO预测，需要 batch 维度
            yolo_input = img.unsqueeze(0)  # [1,C,H,W]
            yolo_preds = self.yolo_infer.predict(yolo_input)
            all_yolo_preds.append(yolo_preds)

            full_mask = torch.zeros((H, W), dtype=torch.uint8, device=self.device)
            roi_masks = []

            for i, box in enumerate(yolo_preds):
                xyxy = torch.tensor(box['xyxy'], device=self.device, dtype=torch.long)
                x1, y1 = max(0, xyxy[0].item()), max(0, xyxy[1].item())
                x2, y2 = min(W, xyxy[2].item()), min(H, xyxy[3].item())
                if x2 <= x1 or y2 <= y1:
                    continue

                roi = img[:, y1:y2, x1:x2].unsqueeze(0)  # [1,C,H_roi,W_roi]
                if roi.numel() == 0:
                    continue

                # UNet 分割 ROI
                mask_roi = self.unet_infer.predict(roi)  # [1,1,H_roi,W_roi]
                mask_roi = mask_roi.squeeze(0).squeeze(0).to(torch.uint8)  # [H_roi,W_roi]

                roi_masks.append({"roi_index": i, "box": xyxy, "mask": mask_roi})

                # 合并回 full_mask
                full_mask[y1:y2, x1:x2] = torch.max(full_mask[y1:y2, x1:x2], mask_roi)

            full_mask = torch.max(full_mask, global_mask)
            full_masks[b] = full_mask
            all_roi_masks.append(roi_masks)

        return full_masks, all_yolo_preds, all_roi_masks