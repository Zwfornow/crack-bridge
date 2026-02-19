import torch
from ultralytics import YOLO  # 官方包

class YOLOInfer:
    def __init__(self, model_path, device="cuda", conf_thres=0.25, iou_thres=0.45):
        """
        model_path: 自己训练的 .pt 权重
        device: "cuda" / "cpu"
        conf_thres: 置信度阈值
        iou_thres: NMS IOU阈值
        """
        self.device = device
        # ⚡ 加载自定义权重（yaml config 已包含在训练权重里）
        self.model = YOLO(model_path)
        self.model.fuse()  # 加速推理

        # 置信度 / NMS IOU
        self.conf = conf_thres
        self.iou = iou_thres
        self.model.to(device)

    @torch.no_grad()
    def predict(self, img):
        results = self.model(img,verbose=False, conf = self.conf, iou = self.iou)  # 官方 YOLO
        preds = []
        for box in results[0].boxes:
            xyxy = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0].cpu().numpy())
            cls = int(box.cls[0].cpu().numpy())
            preds.append({'xyxy': xyxy, 'conf': conf, 'class': cls})
        return preds
