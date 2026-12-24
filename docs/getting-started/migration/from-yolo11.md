---
description: Compare Ultralytics YOLO11 and RF-DETR licensing, COCO accuracy and latency. Switch detectors in Python, reuse YOLO labels and verify an ONNX export.
---

# Migrate from YOLO11 to RF-DETR

**You can self-host RF-DETR Nano through Large in a closed-source product without a license fee.** [Apache 2.0](../../faq.md#can-i-use-rf-detr-in-a-commercial-product) covers the `rfdetr` package and all four RF-DETR models in the chart.

--8<-- "docs/snippets/license-yolo-note.md"

| Model          | License                | COCO AP<sub>50:95</sub> ↑ | Latency ↓ |
| -------------- | ---------------------- | ------------------------: | --------: |
| RF-DETR Nano   | Apache 2.0             |                      48.4 |    2.3 ms |
| YOLO11n        | AGPL-3.0 or Enterprise |                      37.4 |    2.5 ms |
| YOLO11s        | AGPL-3.0 or Enterprise |                      44.4 |    3.2 ms |
| RF-DETR Small  | Apache 2.0             |                      53.0 |    3.5 ms |
| RF-DETR Medium | Apache 2.0             |                      54.7 |    4.4 ms |
| YOLO11m        | AGPL-3.0 or Enterprise |                      48.6 |    5.1 ms |
| YOLO11l        | AGPL-3.0 or Enterprise |                      49.9 |    6.5 ms |
| RF-DETR Large  | Apache 2.0             |                      56.5 |    6.8 ms |
| YOLO11x        | AGPL-3.0 or Enterprise |                      50.9 |   10.5 ms |

> All rows come from [SAB](../../learn/benchmarks.md#detection). NVIDIA T4, TensorRT 10.4 FP16, CUDA 12.4, batch size 1. The `rfdetr` and `torch` versions and UTC run dates were not recorded. The YOLO11 AP values are measured on the TensorRT FP16 engine and can be lower than the values Ultralytics publishes.

[![COCO AP50:95 versus latency for RF-DETR and YOLO11 on an NVIDIA T4. Circles show RF-DETR Nano, Small, Medium and Large under Apache 2.0. Squares show the comparison models.](../../assets/migration/yolo11.svg)](../../assets/migration/yolo11.svg)

For a YOLO11n latency budget, try RF-DETR Nano. If you use YOLO11x for accuracy, RF-DETR Small scored higher on COCO and ran faster.

You can reuse your YOLO labels and images. For custom classes, fine-tune RF-DETR on your dataset. You can't load a YOLO `best.pt` checkpoint into RF-DETR.

## Run both models on one image

[Install RF-DETR](../install.md) in your YOLO11 environment and download the test photo.

```bash
pip install rfdetr
curl -fL https://media.roboflow.com/notebooks/examples/dog.jpeg -o dog.jpg
```

### Before (YOLO11)

```python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
result = model.predict("dog.jpg", conf=0.5, iou=0.5)[0]
boxes = result.boxes.xyxy.cpu().numpy()
scores = result.boxes.conf.cpu().numpy()
labels = [result.names[i] for i in result.boxes.cls.int().tolist()]
print(labels)
```

If you set `iou` to tune non-maximum suppression (NMS) in [YOLO11](https://docs.ultralytics.com/models/yolo11/), drop it when you switch. RF-DETR [needs no NMS](../../learn/how-it-works.md). Use `threshold` in place of `conf` to filter by score.

--8<-- "docs/snippets/migrate-yolo.md"

--8<-- "docs/snippets/migrate-detector.md"
