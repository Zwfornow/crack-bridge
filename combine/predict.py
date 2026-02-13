import numpy as np
import torch
import segmentation_models_pytorch as smp


from combine.unet.predict_unet import UNetInfer
from combine.yolo.predict_yolo import YOLOInfer
from others.unet.config import CFG

device = "cuda" if torch.cuda.is_available() else "cpu"


import torch
import segmentation_models_pytorch as smp

from combine.unet.predict_unet import UNetInfer
from combine.yolo.predict_yolo import YOLOInfer
from others.unet.config import CFG

device = "cuda" if torch.cuda.is_available() else "cpu"


def fusion_predict(img, mask, WEIGHT_UNET, WEIGHT_YOLO):
    """
    img: [B,C,H,W] Tensor, mask: [B,1,H,W] Tensor
    返回：
        full_mask: [1,H,W] Tensor
        yolo_preds: list of dict
        roi_masks: list of dict，每个 dict 包含 roi_index, box, mask Tensor
    """
    model = smp.Unet(
        encoder_name=CFG.encoder,
        in_channels=CFG.in_channels,
        classes=CFG.num_classes,
        activation=None
    ).to(device)
    model.load_state_dict(torch.load(WEIGHT_UNET, map_location=device))

    unet_infer = UNetInfer(
        model=model,
        device=device,
        input_size=256,
        mean=None,
        std=None
    )
    yolo_infer = YOLOInfer(WEIGHT_YOLO, device=device)

    # batch_size=1，取第一张
    img = img[0]      # [C,H,W]
    mask = mask[0]    # [1,H,W] 或 [H,W]

    C, H, W = img.shape

    # YOLO预测返回 list of dict
    yolo_preds = yolo_infer.predict(img)

    full_mask = torch.zeros((H, W), dtype=torch.uint8, device=device)
    roi_masks = []

    for i, box in enumerate(yolo_preds):
        xyxy = torch.tensor(box['xyxy'], device=device, dtype=torch.long)
        x1, y1 = max(0, xyxy[0].item()), max(0, xyxy[1].item())
        x2, y2 = min(W, xyxy[2].item()), min(H, xyxy[3].item())

        if x2 <= x1 or y2 <= y1:
            continue

        roi = img[:, y1:y2, x1:x2].unsqueeze(0)  # [1,C,H_roi,W_roi]

        if roi.numel() == 0:
            continue

        # UNet预测 ROI
        mask_roi = unet_infer.predict(roi)  # [1,1,H_roi,W_roi] Tensor
        mask_roi = mask_roi.squeeze(0).squeeze(0)  # [H_roi,W_roi]
        mask_roi = (mask_roi > 0.5).to(torch.uint8)

        roi_masks.append({
            "roi_index": i,
            "box": xyxy,
            "mask": mask_roi
        })

        # 合并到全图
        full_mask[y1:y2, x1:x2] = torch.max(full_mask[y1:y2, x1:x2], mask_roi)

    return full_mask, yolo_preds, roi_masks
