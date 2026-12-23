---
description: Compare RT-DETR and RF-DETR licensing, COCO accuracy and latency. Switch from Transformers or Ultralytics, reuse COCO annotations and verify an ONNX export.
---

# Migrate from RT-DETR to RF-DETR

**You can stay on Apache 2.0** when you switch from the [PekingU RT-DETR checkpoint](https://huggingface.co/PekingU/rtdetr_r50vd) in Transformers to [RF-DETR Small or Large](../../faq.md#can-i-use-rf-detr-in-a-commercial-product). You can self-host either in a closed-source product without a license fee. If you use the [Ultralytics package](https://www.ultralytics.com/license), its AGPL-3.0 or Enterprise terms apply.

| Model                                              | License    | COCO AP<sub>50:95</sub> ↑ | Latency ↓ |
| -------------------------------------------------- | ---------- | ------------------------: | --------: |
| [RT-DETR R50](https://github.com/lyuwenyu/RT-DETR) | Apache 2.0 |                      55.0 |    8.5 ms |
| RF-DETR Small                                      | Apache 2.0 |                      53.0 |    3.5 ms |
| RF-DETR Large                                      | Apache 2.0 |                      56.5 |    6.8 ms |

[![COCO AP50:95 versus latency for RF-DETR and RT-DETR on an NVIDIA T4. Circles mark Apache 2.0 weights, triangles mark Plus weights and squares mark the other detector.](../../assets/migration/rt-detr.svg)](../../assets/migration/rt-detr.svg)

Try RF-DETR Small for lower latency. RF-DETR Large scored higher on COCO than RT-DETR R50 and R101 and ran faster than both. [See RT-DETR results](../../learn/benchmarks.md#yolov8-and-rt-detr-detection-baselines) and [RF-DETR results](../../learn/benchmarks.md#detection).

--8<-- "docs/snippets/migration-chart-license.md"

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

With the Ultralytics checkpoint, you use ID 16 for `dog`. With pretrained RF-DETR, use 18. For Transformers, check `model.config.id2label`. Filter by name to keep the same code across checkpoints with different class orders.

```python
dogs = detections[detections.data["class_name"] == "dog"]
print(dogs.xyxy)
```

## Reuse your dataset

For [COCO format](../../learn/train/dataset-formats.md#coco-format), put each split's images and annotations together. For example, copy the training images into `traffic/train/` and save the corresponding JSON as `traffic/train/_annotations.coco.json`. Repeat for `traffic/valid/`. Check that each `file_name` resolves relative to its split directory. Keep the original COCO boxes in `[x_min, y_min, width, height]` format.

If you trained RT-DETR with Ultralytics, you can also [reuse YOLO labels](../../learn/train/dataset-formats.md#yolo-format). Pass the directory containing `data.yaml` to RF-DETR and keep the zero-based class IDs in your label files.

--8<-- "docs/snippets/migrate-detector.md"
