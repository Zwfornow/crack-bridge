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

        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0001,
        warmup_epochs=5,
        box=9.0,  # 更高的框损失权重，强化小ROI定位
        cls=0.3,  # 分类损失降低，优先定位
        dfl=2.5,  # 更高的分布焦点损失，提升小目标召回
        small_obj=1.5,  # 小目标损失权重（YOLO11新增，核心！）
    )