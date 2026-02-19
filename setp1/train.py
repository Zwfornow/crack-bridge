from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("yolo11s.yaml")
    model.train(
        data="../datasets/crack500/crack500.yaml",
        epochs=100,
        imgsz=640,
        batch=16,
        device=0,
        project='crack',
        name='step1_yolo',
        # ========== 关键增强参数 ==========
        hsv_h=0.015,  # 色相增强（小幅度，避免改变裂缝特征）
        hsv_s=0.7,  # 饱和度增强（突出裂缝纹理）
        hsv_v=0.4,  # 明度增强
        degrees=10.0,  # 旋转角度（裂缝旋转不敏感，适度）
        translate=0.1,  # 平移
        scale=0.5,  # 缩放（覆盖不同尺度的裂缝）
        shear=5.0,  # 剪切（模拟不同拍摄角度）
        perspective=0.001,  # 透视变换
        flipud=0.0,  # 上下翻转（裂缝很少上下颠倒，关闭）
        fliplr=0.5,  # 左右翻转（常用）
        mosaic=1.0,  # 马赛克增强（提升小目标检测）
        mixup=0.0,  # 混合增强（裂缝不适合，关闭）
        copy_paste=0.3,  # 复制粘贴（增加裂缝目标数量）
        # ========== 其他关键参数 ==========
        rect=False,  # 关闭矩形训练（细长目标不适合）
        oversample=True,  # 过采样小目标（裂缝多是小/细长目标）
    )