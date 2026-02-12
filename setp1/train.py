from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("yolo11n.yaml")
    model.train(
        data="../datasets/crack500/crack500.yaml",
        epochs=100,
        imgsz=640,
        batch=16,
        device=0,
        project='crack',
        name='step1_yolo',
    )