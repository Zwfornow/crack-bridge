import cv2
import torch
import numpy as np
from torchvision import transforms

class UNetInfer:
    def __init__(self, model, device="cuda", input_size=256, mean=None, std=None):
        """
        model: 已加载权重的 UNet
        input_size: UNet 输入尺寸
        mean/std: 如果训练时做了归一化就填
        """
        self.model = model.to(device)
        self.model.eval()
        self.device = device
        self.input_size = input_size

        self.mean = mean
        self.std = std

        self.transform = transforms.ToTensor()

    def preprocess(self, img):
        """
        img: numpy RGB 图像
        """
        h, w = img.shape[:2]

        img_resized = cv2.resize(img, (self.input_size, self.input_size))
        tensor = self.transform(img_resized)

        if self.mean is not None and self.std is not None:
            mean = torch.tensor(self.mean).view(-1, 1, 1)
            std = torch.tensor(self.std).view(-1, 1, 1)
            tensor = (tensor - mean) / std

        tensor = tensor.unsqueeze(0).to(self.device)

        return tensor, (h, w)

    def postprocess(self, pred, original_size):
        """
        pred: [1,1,H,W]
        """
        pred = torch.sigmoid(pred)
        pred = (pred > 0.5).float()

        mask = pred.squeeze().cpu().numpy()
        mask = cv2.resize(mask, (original_size[1], original_size[0]))

        mask = (mask > 0.5).astype(np.uint8)

        return mask

    @torch.no_grad()
    def predict(self, img, roi_img=None, return_prob=False):
        """
        img: [B,C,H,W] 全图
        roi_img: [B,C,h,w] ROI 图，可选
        return_prob: 是否返回概率图
        返回:
            mask_global, mask_roi 或 mask_global, mask_roi, prob_global, prob_roi
        """
        self.model.eval()
        img = img.to(self.device).float()
        roi_img_tensor = None
        if roi_img is not None:
            roi_img_tensor = roi_img.to(self.device).float()

        # 归一化
        if img.max() > 1.0:
            img = img / 255.0
        if roi_img_tensor is not None and roi_img_tensor.max() > 1.0:
            roi_img_tensor = roi_img_tensor / 255.0

        # 标准化
        if self.mean is not None and self.std is not None:
            mean = torch.tensor(self.mean, device=self.device).view(1, -1, 1, 1)
            std = torch.tensor(self.std, device=self.device).view(1, -1, 1, 1)
            img = (img - mean) / std
            if roi_img_tensor is not None:
                roi_img_tensor = (roi_img_tensor - mean) / std

        # forward
        global_out, roi_out, _ = self.model(img, roi_img_tensor)

        # 概率
        prob_global = torch.sigmoid(global_out)
        mask_global = (prob_global > 0.5).float()

        prob_roi = None
        mask_roi = None
        if roi_out is not None:
            # ROI 预测可能需要 resize 回原 ROI 大小
            mask_roi = (torch.sigmoid(roi_out) > 0.5).float()
            prob_roi = torch.sigmoid(roi_out)


        if return_prob:
            return mask_global, mask_roi, prob_global, prob_roi
        else:
            return mask_global, mask_roi
