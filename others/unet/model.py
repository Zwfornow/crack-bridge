
import torch.nn as nn
import segmentation_models_pytorch as smp

from others.unet.config import CFG


# -------------------------------
# 注意力模块 (简单通道注意力)
# -------------------------------
class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(),
            nn.Linear(in_channels // reduction, in_channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


# -------------------------------
# ROI Head 带残差 + 注意力
# -------------------------------
class ROIHead(nn.Module):
    def __init__(self, in_channels=CFG.num_classes, out_channels=CFG.num_classes):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.relu2 = nn.ReLU(inplace=True)
        self.ca = ChannelAttention(out_channels)

    def forward(self, x):
        residual = x
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.conv2(x)
        x = self.relu2(x)
        x = self.ca(x)
        x = x + residual  # 残差连接
        return x

class BoundaryHead(nn.Module):
    def __init__(self, in_channels=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 8, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 1, 1)
        )

    def forward(self, x):
        return self.conv(x)

class DualUNet(nn.Module):
    def __init__(self):
        super().__init__()
        # backbone shared
        self.backbone = smp.Unet(
            encoder_name=CFG.encoder,  # e.g. "timm-resnet34"
            in_channels=CFG.in_channels,  # 3
            classes=CFG.num_classes,  # 1
            activation=None  # 配合 BCE / Dice
        )
        # 全图分支输出
        self.global_head = nn.Identity()  # 使用 backbone 输出
        # ROI 分支输出
        self.roi_head = ROIHead(in_channels=CFG.num_classes, out_channels=CFG.num_classes)

        self.boundary_head = BoundaryHead(in_channels=CFG.num_classes)

    def forward(self, global_img, roi_img=None):
        """
        global_img: [B,3,H,W]
        roi_img: [B,3,h,w] 可选
        """
        # ========= 全图输出 =========
        global_out = self.backbone(global_img)  # [B,1,H,W]

        # ========= 边界输出 =========
        # detach 防止 boundary loss 干扰 backbone
        boundary_out = self.boundary_head(global_out.detach())  # [B,1,H,W]

        # ========= ROI 输出 =========
        roi_out = None
        if roi_img is not None:
            # ROI 预测也 detach，避免影响全图梯度
            roi_out = self.backbone(roi_img).detach()
            # 进一步可以加 ROI Head
            roi_out = self.roi_head(roi_out)

        return global_out, roi_out, boundary_out