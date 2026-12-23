### After (RF-DETR)

```python
from rfdetr import RFDETRSmall

model = RFDETRSmall()
detections = model.predict("dog.jpg", threshold=0.5)
boxes = detections.xyxy
scores = detections.confidence
labels = detections.data["class_name"]
print(labels.tolist())
```
