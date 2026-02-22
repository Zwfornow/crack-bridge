# config.py
class CFG:
    project = "crack-others"
    run_name = "unet-resnet34"

    img_size = 512
    epochs = 200
    batch_size = 4
    lr = 1e-5
    roi_warmup = 50
    encoder = "resnet34"

    in_channels = 3      # rgb
    num_classes = 1      # 二值分割

    train_img_dir = "../../datasets/crack500/train/images"
    train_mask_dir = "../../datasets/crack500/train/mask"
    train_yolo_labels_dir = "../../datasets/crack500/train/yolo_predict_labels"
    val_img_dir = "../../datasets/crack500/val/images"
    val_mask_dir = "../../datasets/crack500/val/mask"