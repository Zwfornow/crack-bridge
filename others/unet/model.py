import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from others.unet.config import CFG


# -------------------------------
# Channel Attention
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
# ROI Head
# -------------------------------
class ROIHead(nn.Module):
    def __init__(self, in_channels=1, out_channels=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels, 3, padding=1)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(in_channels, in_channels, 3, padding=1)
        self.relu2 = nn.ReLU(inplace=True)
        self.ca = ChannelAttention(in_channels)
        self.out = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x):
        residual = x
        x = self.relu1(self.conv1(x))
        x = self.relu2(self.conv2(x))
        x = self.ca(x)
        x = x + residual
        x = self.out(x)
        return x


# -------------------------------
# Multi-scale Boundary Head
# -------------------------------
class BoundaryHead(nn.Module):
    def __init__(self, in_channels_list):
        super().__init__()

        self.convs = nn.ModuleList([
            nn.Conv2d(ch, 16, 3, padding=1) for ch in in_channels_list
        ])

        self.fuse = nn.Sequential(
            nn.Conv2d(16 * len(in_channels_list), 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 1)
        )

    def forward(self, features, target_size):
        upsampled = []

        for feat, conv in zip(features, self.convs):
            x = conv(feat)
            x = nn.functional.interpolate(
                x,
                size=target_size,
                mode="bilinear",
                align_corners=False
            )
            upsampled.append(x)

        x = torch.cat(upsampled, dim=1)
        return self.fuse(x)


# -------------------------------
# DualUNet
# -------------------------------
class DualUNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.backbone = smp.Unet(
            encoder_name=CFG.encoder,
            in_channels=CFG.in_channels,
            classes=CFG.num_classes,
            activation=None
        )

        # ⭐ 用 hook 拿 decoder 多尺度特征
        self.decoder_features = []

        def hook_fn(module, input, output):
            self.decoder_features.append(output)

        for block in self.backbone.decoder.blocks:
            block.register_forward_hook(hook_fn)

        # ROI head（吃 segmentation logits）
        self.roi_head = ROIHead(in_channels=1, out_channels=1)

        # Boundary head（吃 decoder 多尺度）
        decoder_channels = [256, 128, 64]  # 对应前 3 个 decoder block 输出通道
        self.boundary_head = BoundaryHead(decoder_channels)

    def forward(self, global_img, roi_img=None):

        self.decoder_features = []

        # ========= Global =========
        global_out = self.backbone(global_img)

        # decoder_features 顺序：
        # [256,128,64,32,16]
        boundary_feats = [f.detach() for f in self.decoder_features[:3]]
        boundary_out = self.boundary_head(
            boundary_feats,
            target_size=global_out.shape[2:]
        )

        # ========= ROI =========
        roi_out = None
        if roi_img is not None:
            roi_logits = self.backbone(roi_img).detach()
            roi_out = self.roi_head(roi_logits)

        return global_out, roi_out, boundary_out