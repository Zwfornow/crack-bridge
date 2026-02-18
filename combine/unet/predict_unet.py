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
    def predict(self, img, return_prob=False):
        """
        img: [B,C,H,W] tensor
        return_prob: 是否返回概率图
        返回:
            mask: [B,1,H,W] float (0/1)
            prob: [B,1,H,W] float (0~1) 仅当 return_prob=True 时返回
        """
        self.model.eval()
        x = img.to(self.device).float()

        # 如果输入值是 0~255，则归一化到 [0,1]
        if x.max() > 1.0:
            x = x / 255.0

        # 标准化（注意 mean/std 要是 tensor 且在 device 上）
        if self.mean is not None and self.std is not None:
            mean = torch.tensor(self.mean, device=self.device).view(1, -1, 1, 1)
            std = torch.tensor(self.std, device=self.device).view(1, -1, 1, 1)
            x = (x - mean) / std

        logits = self.model(x)  # [B,1,H,W]
        prob = torch.sigmoid(logits)  # 概率图
        mask = (prob > 0.5).float()  # 二值图

        if return_prob:
            return mask, prob
        else:
            return mask
