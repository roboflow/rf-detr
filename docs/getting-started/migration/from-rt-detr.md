---
description: Compare RT-DETR and RF-DETR licensing, COCO accuracy and latency. Switch from Transformers or Ultralytics, reuse COCO annotations and verify an ONNX export.
---

# Migrate from RT-DETR to RF-DETR

**The license depends on how you run RT-DETR.** The [PekingU checkpoint](https://huggingface.co/PekingU/rtdetr_r50vd) and [RF-DETR Small and Large](../../faq.md#can-i-use-rf-detr-in-a-commercial-product) use Apache 2.0. You can self-host them in a closed-source commercial product without a license fee. If you use the [Ultralytics package](https://www.ultralytics.com/license), its AGPL-3.0 or Enterprise terms also apply.

| Model                                              | License    | COCO AP<sub>50:95</sub> ↑ | Latency ↓ |
| -------------------------------------------------- | ---------- | ------------------------: | --------: |
| [RT-DETR R50](https://github.com/lyuwenyu/RT-DETR) | Apache 2.0 |                      55.0 |    8.5 ms |
| RF-DETR Small                                      | Apache 2.0 |                      53.0 |    3.5 ms |
| RF-DETR Large                                      | Apache 2.0 |                      56.5 |    6.8 ms |

The [R50 baseline from Table 12](https://arxiv.org/html/2511.09554v1#A5.T12) and [RF-DETR benchmarks](../../learn/benchmarks.md#detection) use an NVIDIA T4 with TensorRT FP16, one image at a time. Your checkpoint and Python runtime can give different results.

The example uses Small for lower latency. Choose Large for higher accuracy. You can reuse your images and annotations, but you'll need to fine-tune RF-DETR for custom classes because it cannot load RT-DETR weights.

## Run both models on one image

In your existing RT-DETR environment, [install RF-DETR](../install.md) and download a test photo. Choose the example that matches your current library. For a new environment, you can run the RF-DETR code on its own.

```bash
pip install rfdetr
curl -fL https://media.roboflow.com/notebooks/examples/dog.jpeg -o dog.jpg
```

### Before — RT-DETR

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

Pass the original image to RF-DETR. Remove the RT-DETR processor and its postprocessing call. For one image you get one Supervision `Detections` object, with boxes in pixels as `[x_min, y_min, x_max, y_max]`. Scaling them again would move the boxes off the objects.

## Update class filters

Check the class names before reusing any numeric filters. For example, the Ultralytics checkpoint above uses ID 16 for dog and pretrained RF-DETR uses 18. With Transformers, read the checkpoint's `id2label` mapping. Filter RF-DETR predictions by name to make the same code work with a custom class order.

```python
dogs = detections[detections.data["class_name"] == "dog"]
print(dogs.xyxy)
```

## Reuse your dataset

For [COCO format](../../learn/train/dataset-formats.md#coco-format), put each split's images and annotations together. For example, copy the training images into `traffic/train/` and save the corresponding JSON as `traffic/train/_annotations.coco.json`. Repeat for `traffic/valid/`. Check that each `file_name` resolves relative to its split directory. Keep the original COCO boxes in `[x_min, y_min, width, height]` format.

If you trained RT-DETR with Ultralytics, you can also [reuse YOLO labels](../../learn/train/dataset-formats.md#yolo-format). Pass the directory containing `data.yaml` to RF-DETR and keep the zero-based class IDs in your label files.

--8<-- "docs/snippets/migrate-detector.md"
