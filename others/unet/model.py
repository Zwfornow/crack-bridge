import torch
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
        self.roi_head =  ROIHead(in_channels=CFG.num_classes, out_channels=CFG.num_classes)
        # ROI 输出引导全局注意力
        self.roi_to_att = nn.Conv2d(CFG.num_classes, CFG.num_classes, kernel_size=1)

    def forward(self, global_img, roi_img=None,epoch=None):
        global_out = self.backbone(global_img)  # logits

        roi_out = None

        if roi_img is not None:
            roi_logits = self.backbone(roi_img)
            roi_refined = self.roi_head(roi_logits)

            # ROI → attention（停止梯度）
            att = torch.sigmoid(self.roi_to_att(roi_refined.detach()))
            att = torch.nn.functional.interpolate(
                att, size=global_out.shape[2:], mode="bilinear", align_corners=False
            )

            # 用加法而不是乘法（更稳定）
            # 0均值
            att = att - att.mean(dim=(2, 3), keepdim=True)
            if epoch is not None and epoch >= CFG.roi_warmup:
                global_out = global_out + 0.2 * att

            roi_out = roi_refined

        return global_out, roi_out
