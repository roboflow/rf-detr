---
description: Compare Ultralytics YOLO26 and RF-DETR licensing, COCO accuracy and latency. Switch detectors in Python, reuse YOLO labels and verify an ONNX export.
---

# Migrate from YOLO26 to RF-DETR

**You can self-host RF-DETR Nano through Large in a closed-source product without a license fee.** [Apache 2.0](../../faq.md#can-i-use-rf-detr-in-a-commercial-product) covers the `rfdetr` package and all four RF-DETR models in the chart. For YOLO26, Ultralytics offers an [Enterprise license](https://www.ultralytics.com/license) if you need to keep your code private.

| Model          | License                | COCO AP<sub>50:95</sub> ↑ | Latency ↓ |
| -------------- | ---------------------- | ------------------------: | --------: |
| YOLO26n        | AGPL-3.0 or Enterprise |                      40.3 |    1.7 ms |
| RF-DETR Nano   | Apache 2.0             |                      48.4 |    2.3 ms |
| YOLO26s        | AGPL-3.0 or Enterprise |                      47.7 |    2.6 ms |
| RF-DETR Small  | Apache 2.0             |                      53.0 |    3.5 ms |
| RF-DETR Medium | Apache 2.0             |                      54.7 |    4.4 ms |
| YOLO26m        | AGPL-3.0 or Enterprise |                      52.5 |    4.4 ms |
| YOLO26l        | AGPL-3.0 or Enterprise |                      54.1 |    5.7 ms |
| RF-DETR Large  | Apache 2.0             |                      56.5 |    6.8 ms |
| YOLO26x        | AGPL-3.0 or Enterprise |                      56.9 |    9.6 ms |

> All rows come from [SAB](../../learn/benchmarks.md#detection). NVIDIA T4, TensorRT 10.4 FP16, CUDA 12.4, batch size 1. The `rfdetr` and `torch` versions and UTC run dates were not recorded.

[![COCO AP50:95 versus latency for RF-DETR and YOLO26 on an NVIDIA T4. Circles show RF-DETR Nano, Small, Medium and Large under Apache 2.0. Squares show the comparison models.](../../assets/migration/yolo26.svg)](../../assets/migration/yolo26.svg)

YOLO26n ran faster than RF-DETR Nano. At the same latency as YOLO26m, RF-DETR Medium scored higher on COCO.

You can reuse your YOLO labels and images. For custom classes, fine-tune RF-DETR on your dataset. You can't load a YOLO `best.pt` checkpoint into RF-DETR.

## Run both models on one image

[Install RF-DETR](../install.md) in your YOLO26 environment and download the test photo.

```bash
pip install rfdetr
curl -fL https://media.roboflow.com/notebooks/examples/dog.jpeg -o dog.jpg
```

### Before (YOLO26)

```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
result = model.predict("dog.jpg", conf=0.5, nms=False)[0]
boxes = result.boxes.xyxy.cpu().numpy()
scores = result.boxes.conf.cpu().numpy()
labels = [result.names[i] for i in result.boxes.cls.int().tolist()]
print(labels)
```

In [YOLO26](https://docs.ultralytics.com/models/yolo26/), you can select the end-to-end detection head with `nms=False`. With RF-DETR, you can skip [non-maximum suppression](../../learn/how-it-works.md). Drop `nms` and replace `conf` with `threshold`.

--8<-- "docs/snippets/migrate-yolo.md"

--8<-- "docs/snippets/migrate-detector.md"
