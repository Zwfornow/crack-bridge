import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from others.unet.config import CFG

# -------------------------------
# MSSE 模块（只在 ROI 分支使用）
# -------------------------------
class MSSE(nn.Module):
    def __init__(self, channels, alpha=0.5):
        super().__init__()
        self.alpha = alpha  # MSSE 输出增益
        self.conv3 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.conv1x7 = nn.Conv2d(channels, channels, (1,7), padding=(0,3), bias=False)
        self.conv7x1 = nn.Conv2d(channels, channels, (7,1), padding=(3,0), bias=False)
        self.fuse = nn.Conv2d(channels*3, channels, 1, bias=False)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        c1 = self.conv3(x)
        c2 = self.conv1x7(x)
        c3 = self.conv7x1(x)
        x = torch.cat([c1, c2, c3], dim=1)
        x = self.fuse(x)
        x = self.relu(x)
        return identity + self.alpha * x  # 残差 + 增益

# -------------------------------
# ROI Head
# -------------------------------
class ROIHead(nn.Module):
    def __init__(self, in_channels=CFG.num_classes, out_channels=CFG.num_classes, use_msse=True):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.relu2 = nn.ReLU(inplace=True)
        self.use_msse = use_msse
        if use_msse:
            self.msse = MSSE(out_channels, alpha=0.5)  # 可以调节 alpha

    def forward(self, x):
        residual = x
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.conv2(x)
        x = self.relu2(x)
        x = x + residual
        if self.use_msse:
            x = self.msse(x)
        return x

# -------------------------------
# DualUNet (global + ROI 分支)
# -------------------------------
class DualUNet(nn.Module):
    def __init__(self):
        super().__init__()

        # backbone shared
        self.backbone = smp.Unet(
            encoder_name=CFG.encoder,
            in_channels=CFG.in_channels,
            classes=CFG.num_classes,
            activation=None
        )

        # ROI head，MSSE 放在这里
        self.roi_head = ROIHead(in_channels=CFG.num_classes, out_channels=CFG.num_classes, use_msse=True)

    def forward(self, global_img, roi_img=None):
        # --------- global 分支 ---------
        global_out = self.backbone(global_img)  # [B,1,H,W]

        roi_out = None
        if roi_img is not None:
            roi_logits = self.backbone(roi_img)  # [B,1,h,w]
            roi_out = self.roi_head(roi_logits)  # ROI decoder 后增强

        return global_out, roi_out