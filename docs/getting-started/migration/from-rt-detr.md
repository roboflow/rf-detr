---
description: Compare RT-DETR and RF-DETR licensing, COCO accuracy and latency. Switch from Transformers or Ultralytics, reuse COCO annotations and verify an ONNX export.
---

# Migrate from RT-DETR to RF-DETR

**You can self-host RF-DETR Nano through Large in a closed-source product without a license fee.** [RF-DETR](../../faq.md#can-i-use-rf-detr-in-a-commercial-product), the [original RT-DETR models](https://github.com/lyuwenyu/RT-DETR) and the [PekingU checkpoint](https://huggingface.co/PekingU/rtdetr_r50vd) in Transformers use Apache 2.0. The Ultralytics package is released under AGPL-3.0. In practice, using it in a commercial product or service, including one users reach over a network, means open-sourcing your application code under AGPL-3.0 or buying an [Enterprise license](https://www.ultralytics.com/license).

| Model          | License    | COCO AP<sub>50:95</sub> ↑ | Latency ↓ |
| -------------- | ---------- | ------------------------: | --------: |
| RF-DETR Nano   | Apache 2.0 |                      48.4 |    2.3 ms |
| RF-DETR Small  | Apache 2.0 |                      53.0 |    3.5 ms |
| RF-DETR Medium | Apache 2.0 |                      54.7 |    4.4 ms |
| RT-DETR R18    | Apache 2.0 |                      49.0 |    4.4 ms |
| RF-DETR Large  | Apache 2.0 |                      56.5 |    6.8 ms |
| RT-DETR R50    | Apache 2.0 |                      55.0 |    8.5 ms |
| RT-DETR R101   | Apache 2.0 |                      56.1 |   12.0 ms |

> RF-DETR results come from [SAB](../../learn/benchmarks.md#detection). RT-DETR results come from the [RF-DETR paper](../../learn/benchmarks.md#yolov8-and-rt-detr-detection-baselines). NVIDIA T4, TensorRT 10.4 FP16, CUDA 12.4, batch size 1. The `rfdetr` and `torch` versions and UTC run dates were not recorded. The paper does not name the RT-DETR weights it scored. The `PekingU/rtdetr_r50vd` checkpoint used below reports 53.1 AP.

[![COCO AP50:95 versus latency for RF-DETR and RT-DETR on an NVIDIA T4. Circles show RF-DETR Nano, Small, Medium and Large under Apache 2.0. Squares show the comparison models.](../../assets/migration/rt-detr.svg)](../../assets/migration/rt-detr.svg)

Try RF-DETR Small for lower latency. RF-DETR Large scored higher on COCO than RT-DETR R50 and R101 and ran faster than both.

You can reuse your images and annotations. For custom classes, fine-tune RF-DETR on your dataset. You can't load RT-DETR weights into RF-DETR.

## Run both models on one image

[Install RF-DETR](../install.md) in your RT-DETR environment and download the test photo. Pick the tab for the library you use.

```bash
pip install rfdetr
curl -fL https://media.roboflow.com/notebooks/examples/dog.jpeg -o dog.jpg
```

### Before (RT-DETR)

=== "Transformers"

    With [Transformers](https://huggingface.co/docs/transformers/model_doc/rt_detr), the image processor scales boxes back to the original image size. Pass the height first.

    ```python
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, RTDetrForObjectDetection

    checkpoint = "PekingU/rtdetr_r50vd"
    processor = AutoImageProcessor.from_pretrained(checkpoint)
    model = RTDetrForObjectDetection.from_pretrained(checkpoint).eval()
    image = Image.open("dog.jpg").convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    result = processor.post_process_object_detection(
        outputs,
        threshold=0.5,
        target_sizes=[(image.height, image.width)],  # One (height, width) pair per image.
    )[0]
    boxes = result["boxes"].cpu().numpy()
    scores = result["scores"].cpu().numpy()
    labels = [model.config.id2label[i] for i in result["labels"].tolist()]
    print(labels)
    ```

=== "Ultralytics"

    [Ultralytics RT-DETR](https://docs.ultralytics.com/models/rtdetr/) returns a list of results, one per image.

    ```python
    from ultralytics import RTDETR

    model = RTDETR("rtdetr-l.pt")
    result = model.predict("dog.jpg", conf=0.5)[0]
    boxes = result.boxes.xyxy.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()
    labels = [result.names[i] for i in result.boxes.cls.int().tolist()]
    print(labels)
    ```

--8<-- "docs/snippets/migrate-predict.md"

Pass the original image to RF-DETR. If you use Transformers, remove the image processor and `post_process_object_detection()`. You get one Supervision `Detections` object per image with boxes in pixels as `[x_min, y_min, x_max, y_max]`. Keep those coordinates at the original scale.

## Update class filters

The Ultralytics checkpoint uses ID 16 for `dog` and pretrained RF-DETR uses 18. You can filter by name when the spelling matches across checkpoints.

```python
dogs = detections[detections.data["class_name"] == "dog"]
print(dogs.xyxy)
```

If you use Transformers, check `model.config.id2label`. Six COCO names differ between `PekingU/rtdetr_r50vd` and pretrained RF-DETR. Update these filters to use the RF-DETR names. For example, filtering for `sofa` returns no matches even when RF-DETR detects a `couch`.

| PekingU/rtdetr_r50vd | RF-DETR        |
| -------------------- | -------------- |
| `motorbike`          | `motorcycle`   |
| `aeroplane`          | `airplane`     |
| `sofa`               | `couch`        |
| `pottedplant`        | `potted plant` |
| `diningtable`        | `dining table` |
| `tvmonitor`          | `tv`           |

## Reuse your dataset

For [COCO format](../../learn/train/dataset-formats.md#coco-format), put each split's images and annotations together. For example, copy the training images into `traffic/train/` and save the corresponding JSON as `traffic/train/_annotations.coco.json`. Repeat for `traffic/valid/`. Check that each `file_name` resolves relative to its split directory. Keep the original COCO boxes in `[x_min, y_min, width, height]` format.

If you trained RT-DETR with Ultralytics, you can also [reuse YOLO labels](../../learn/train/dataset-formats.md#yolo-format). Pass the directory containing `data.yaml` to RF-DETR and keep the zero-based class IDs in your label files. RF-DETR reads only the images directly inside each split's image folder, so move images and labels out of subfolders.

--8<-- "docs/snippets/migrate-detector.md"
