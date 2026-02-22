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

class MSSE(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv3 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.conv1x7 = nn.Conv2d(channels, channels, (1, 7), padding=(0, 3), bias=False)
        self.conv7x1 = nn.Conv2d(channels, channels, (7, 1), padding=(3, 0), bias=False)
        self.fuse = nn.Conv2d(channels * 3, channels, 1, bias=False)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x

        c1 = self.conv3(x)
        c2 = self.conv1x7(x)
        c3 = self.conv7x1(x)

        x = torch.cat([c1, c2, c3], dim=1)
        x = self.fuse(x)
        x = self.relu(x)

        return x + identity  # ⭐ 残差，防止特征破坏

class EncoderMSSE(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        channels = encoder.out_channels

        self.msse_blocks = nn.ModuleList([
            MSSE(c) for c in channels
        ])

    def forward(self, x):
        features = self.encoder(x)
        enhanced = []

        for f, msse in zip(features, self.msse_blocks):
            enhanced.append(msse(f))

        return enhanced

class DualUNet(nn.Module):
    def __init__(self):
        super().__init__()

        base_unet = smp.Unet(
            encoder_name=CFG.encoder,
            in_channels=CFG.in_channels,
            classes=CFG.num_classes,
            activation=None
        )

        # Encoder + MSSE
        self.encoder = EncoderMSSE(base_unet.encoder)

        # decoder 和 segmentation_head 保留原来的
        self.decoder = base_unet.decoder
        self.segmentation_head = base_unet.segmentation_head

        # ROI head
        self.roi_head = ROIHead(in_channels=CFG.num_classes, out_channels=CFG.num_classes)

    def forward(self, global_img, roi_img=None):
        # --------- global 分支 ---------
        global_features = self.encoder(global_img)  # list
        # decoder 接口修正
        global_decoder = self.decoder(global_features)
        global_out = self.segmentation_head(global_decoder)

        roi_out = None

        # --------- ROI 分支 ---------
        if roi_img is not None:
            roi_features = self.encoder(roi_img)
            roi_decoder = self.decoder(roi_features)
            roi_logits = self.segmentation_head(roi_decoder)
            roi_out = self.roi_head(roi_logits)

        return global_out, roi_out
