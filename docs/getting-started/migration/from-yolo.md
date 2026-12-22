---
description: Replace Ultralytics YOLO11 with RF-DETR in Python. Read boxes and class names, reuse YOLO labels, run a webcam and test an ONNX export.
---

# Migrate from YOLO to RF-DETR

If you use [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/) for object detection, you can keep your images, YOLO labels and dataset splits. Replace the model and the code that reads its predictions. For custom classes, fine-tune RF-DETR on your dataset. A YOLO `best.pt` checkpoint cannot initialize RF-DETR.

## Run both models on one image

In your existing YOLO environment, [install RF-DETR](../install.md) and download a test photo. For a new environment, you can skip the YOLO example and run the RF-DETR code on its own.

```bash
pip install rfdetr
curl -fL https://media.roboflow.com/notebooks/examples/dog.jpeg -o dog.jpg
```

### Before — YOLO11

```python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
result = model.predict("dog.jpg", conf=0.5)[0]
boxes = result.boxes.xyxy.cpu().numpy()
scores = result.boxes.conf.cpu().numpy()
labels = [result.names[i] for i in result.boxes.cls.int().tolist()]
print(labels)
```

### After — RF-DETR

```python
from rfdetr import RFDETRSmall

model = RFDETRSmall()
detections = model.predict("dog.jpg", threshold=0.5)
boxes = detections.xyxy
scores = detections.confidence
labels = detections.data["class_name"]
print(labels.tolist())
```

For one image, RF-DETR returns one Supervision `Detections` object. Drop the `[0]` that selected the first Ultralytics result. If you already call `sv.Detections.from_ultralytics(result)`, pass `detections` directly to your annotator or tracker.

## Update class filters

Both examples return boxes in pixels as `[x_min, y_min, x_max, y_max]`. The class IDs differ. On this photo, look for `dog` in both sets of labels. YOLO11 uses ID 16 for dog and RF-DETR uses 18. For person, the IDs are 0 and 1. COCO category IDs have gaps, so a fixed offset will break some filters.

```python
dogs = detections[detections.data["class_name"] == "dog"]
print(dogs.xyxy)
```

If you read your own frames with OpenCV, convert each BGR frame to RGB before passing it to `model.predict()`. The video reader below handles the conversion for you.

## Reuse your dataset

If you called `model.train(data="traffic/data.yaml", epochs=20)`, pass the **directory** containing `data.yaml` to RF-DETR. Keep the zero-based class IDs in your label files. Check that the training and validation paths resolve inside that directory and that the matching label directories exist. See [YOLO format](../../learn/train/dataset-formats.md#yolo-format).

--8<-- "docs/snippets/migrate-detector.md"

For the licenses that cover the package and each set of weights, see [RF-DETR models](../../learn/pretrained.md) and [Ultralytics licensing](https://www.ultralytics.com/license).
