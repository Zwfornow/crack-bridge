import segmentation_models_pytorch as smp

from others.unet.config import CFG
if __name__ == "__main__":
    backbone = smp.Unet(
        encoder_name=CFG.encoder,  # e.g. "timm-resnet34"
        in_channels=CFG.in_channels,  # 3
        classes=CFG.num_classes,  # 1
        activation=None  # 配合 BCE / Dice
    )

    print(backbone.decoder)