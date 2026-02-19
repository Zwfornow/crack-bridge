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
        # ========== 保留有效的数据增强参数 ==========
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
        mosaic=1.0,  # 马赛克增强（核心：提升小目标检测）
        mixup=0.0,  # 混合增强（裂缝不适合，关闭）
        copy_paste=0.3,  # 复制粘贴（核心：增加裂缝目标数量）
        rect=False,  # 关闭矩形训练（细长目标不适合）
        # ========== 移除无效的oversample参数 ==========
        # ========== YOLO11支持的小目标增强替代方案 ==========
        single_cls=True,  # 单类检测（裂缝只有1类，开启后训练更高效）
        mask_ratio=4,  # 掩膜比率（辅助小目标增强）
        overlap_mask=True,  # 重叠掩膜（提升小目标标注精度）
        # ========== 训练超参数优化 ==========
        lr0=0.001,  # 初始学习率（yolo11n建议0.001，避免震荡）
        lrf=0.01,  # 最终学习率因子
        momentum=0.937,  # 动量
        weight_decay=0.0005,  # 权重衰减（防止过拟合）
        warmup_epochs=3,  # 热身轮次
        box=7.5,  # 框损失权重（提升定位精度）
        cls=0.5,  # 分类损失权重（单类可降低）
        dfl=1.5,  # 分布焦点损失权重
        patience=15,  # 早停耐心值
        save=True,  # 保存最佳模型
        val=True,  # 每轮验证
    )