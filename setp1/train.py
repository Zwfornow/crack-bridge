import os
os.environ["ULTRALYTICS_SETTINGS"] = "cpu"

from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("yolo11.yaml")
    model.train(
        data="../datasets/crack500/crack500.yaml",
        epochs=100,
        imgsz=640,
        batch=16,
        device=0
    )