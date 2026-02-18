import torch

from combine.unet.predict_unet import UNetInfer
import segmentation_models_pytorch as smp
from others.unet.config import CFG

device = 'cuda'

unet_model = smp.Unet(
    encoder_name=CFG.encoder,
    in_channels=CFG.in_channels,
    classes=CFG.num_classes,
    activation=None
).to(device)

unet_weight = './best_unet.pth'

unet_model.load_state_dict(
    torch.load(unet_weight, map_location=device)
)

unet_infer = UNetInfer(
    unet_model,
    device=device,
    input_size=256
)

import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt

# 假设你的 unet_infer 已经初始化好
# unet_infer = UNetInfer(...)

# -----------------------------
# 1️⃣ 读取图片
# -----------------------------
img_path = './test_img2.png'  # 替换成你的图片路径
img = cv2.imread(img_path)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # BGR -> RGB
img_input = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float()  # [1,C,H,W]

# 如果图片值是 0~255，UNetInfer 会自动归一化
# -----------------------------
# 2️⃣ 预测
# -----------------------------
# 返回二值 mask 和概率 mask
mask_bin, mask_prob = unet_infer.predict(img_input, return_prob=True)  # [1,1,H,W]

# 去掉 batch 和 channel
mask_bin = mask_bin.squeeze(0).squeeze(0).cpu().numpy().astype(np.uint8)
mask_prob = mask_prob.squeeze(0).squeeze(0).cpu().numpy()

# -----------------------------
# 3️⃣ 可视化
# -----------------------------
plt.figure(figsize=(12,4))

# 原图
plt.subplot(1,3,1)
plt.imshow(img)
plt.title("Original Image")
plt.axis("off")

# 概率 mask
plt.subplot(1,3,2)
plt.imshow(img)
plt.imshow(mask_prob, cmap='jet', alpha=0.5)  # 叠加半透明概率热图
plt.title("Probability Mask")
plt.axis("off")

# 二值 mask
plt.subplot(1,3,3)
plt.imshow(img)
plt.imshow(mask_bin, cmap='Reds', alpha=0.5)  # 叠加半透明二值 mask
plt.title("Binary Mask")
plt.axis("off")

plt.tight_layout()
plt.show()

