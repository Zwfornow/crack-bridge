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

        box=10.0,
        cls=0.3,

        iou=0.2,

        mosaic=0.5,
        mixup=0.0,
        copy_paste=0.0,
    )