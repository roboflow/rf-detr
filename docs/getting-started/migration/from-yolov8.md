---
description: Compare Ultralytics YOLOv8 and RF-DETR licensing, COCO accuracy and latency. Switch detectors in Python, reuse YOLO labels and verify an ONNX export.
---

# Migrate from YOLOv8 to RF-DETR

**You can self-host RF-DETR Nano and Small in a closed-source product without a license fee.** [Apache 2.0](../../faq.md#can-i-use-rf-detr-in-a-commercial-product) covers the `rfdetr` package and the Nano, Small, Medium and Large detection weights. For YOLOv8, Ultralytics offers an [Enterprise license](https://www.ultralytics.com/license) if you need to keep your code private.

| Model         | License                | COCO AP<sub>50:95</sub> ↑ | Latency ↓ |
| ------------- | ---------------------- | ------------------------: | --------: |
| YOLOv8n       | AGPL-3.0 or Enterprise |                      35.2 |    2.1 ms |
| RF-DETR Nano  | Apache 2.0             |                      48.4 |    2.3 ms |
| RF-DETR Small | Apache 2.0             |                      53.0 |    3.5 ms |

[![COCO AP50:95 versus latency for RF-DETR and YOLOv8 on an NVIDIA T4. Circles mark Apache 2.0 weights, triangles mark Plus weights and squares mark the other detector.](../../assets/migration/yolov8.svg)](../../assets/migration/yolov8.svg)

If you use YOLOv8m, start with RF-DETR Nano. It scored higher on COCO with less than half the latency. [See YOLOv8 results](../../learn/benchmarks.md#yolov8-and-rt-detr-detection-baselines) and [RF-DETR results](../../learn/benchmarks.md#detection).

--8<-- "docs/snippets/migration-chart-license.md"

You can reuse your YOLO labels and images. For custom classes, fine-tune RF-DETR on your dataset. You can't load a YOLO `best.pt` checkpoint into RF-DETR.

## Run both models on one image

[Install RF-DETR](../install.md) in your YOLOv8 environment and download the test photo.

```bash
pip install rfdetr
curl -fL https://media.roboflow.com/notebooks/examples/dog.jpeg -o dog.jpg
```

### Before (YOLOv8)

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
result = model.predict("dog.jpg", conf=0.25)[0]
boxes = result.boxes.xyxy.cpu().numpy()
scores = result.boxes.conf.cpu().numpy()
labels = [result.names[i] for i in result.boxes.cls.int().tolist()]
print(labels)
```

With [YOLOv8](https://docs.ultralytics.com/models/yolov8/), you set the confidence cutoff with `conf`. Use `threshold` with RF-DETR. On this photo, YOLOv8n misses the dog at `conf=0.5`. Try `0.25` and check the labels. Tune each model on your validation images.

--8<-- "docs/snippets/migrate-yolo.md"

--8<-- "docs/snippets/migrate-detector.md"
