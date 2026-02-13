import cv2

from combine.utils import visualize_yolo
from combine.yolo.predict_yolo import YOLOInfer

yolo_infer = YOLOInfer("./yolo/best.pt", device="cuda")

# 读图
img = cv2.imread("../datasets/crack500/val/images/20160222_081908_1_1.jpg")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

preds = yolo_infer.predict(img)

for p in preds:
    print(p)


visualize_yolo(img,preds)