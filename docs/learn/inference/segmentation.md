---
description: Run RF-DETR instance segmentation on images, video, and streams. Mask predictions with 3.4-21.8 ms latency using DINOv2 backbone.
---

# Run an RF-DETR Instance Segmentation Model

RF-DETR is a real-time transformer architecture for instance segmentation, built on a DINOv2 vision transformer backbone. The base models are trained on the Microsoft COCO dataset and achieve strong accuracy and latency trade-offs.

## Pre-trained Checkpoints

RF-DETR-Seg offers model sizes from Nano to 2XLarge, allowing trade-offs between accuracy, latency, and parameter count. Every RF-DETR-Seg size, including XLarge and 2XLarge, is part of the core `rfdetr` package under Apache 2.0, so it's commercially usable out of the box: you can ship it in closed-source, commercial products, including self-hosted deployments, without paying a license fee or open-sourcing your code. No `rfdetr[plus]` install is needed.

<!-- COPIES: the three AP columns come from the results table of docs/cookbooks/coco-accuracy.ipynb (one run, provenance in the note below); params and resolution repeat the Segmentation table of docs/learn/benchmarks.md. -->

|     Size      | PyTorch FP32 mask AP<sub>50:95</sub> | TensorRT FP16 mask AP<sub>50:95</sub> | TensorRT INT8 mask AP<sub>50:95</sub> | Params (M) | Resolution |  License   |
| :-----------: | :----------------------------------: | :-----------------------------------: | :-----------------------------------: | :--------: | :--------: | :--------: |
|   Nano (N)    |                 40.1                 |                 40.1                  |                 39.6                  |    33.6    |  312x312   | Apache 2.0 |
|   Small (S)   |                 42.9                 |                 43.0                  |                 42.1                  |    33.7    |  384x384   | Apache 2.0 |
|  Medium (M)   |                 44.9                 |                 44.9                  |                 44.0                  |    35.7    |  432x432   | Apache 2.0 |
|   Large (L)   |                 46.4                 |                 46.4                  |                 46.0                  |    36.2    |  504x504   | Apache 2.0 |
|  XLarge (XL)  |                 48.5                 |                 48.4                  |                 48.0                  |    38.1    |  624x624   | Apache 2.0 |
| 2XLarge (2XL) |                 49.7                 |                 49.7                  |                 49.3                  |    38.6    |  768x768   | Apache 2.0 |

--8<-- "docs/snippets/reproduced-coco-ap.md"

## Speed on Your Hardware

<a id="fastest-configuration-on-nvidia-gpus"></a><a id="fastest-configuration-on-apple-silicon"></a><a id="fastest-configuration-on-an-x86-cpu"></a>

End-to-end latency of every size is on the Speed / Latency pages for [NVIDIA GPUs](../speed/nvidia-gpu.md#segmentation), [Apple Silicon](../speed/apple-silicon.md#segmentation) and an [x86 CPU](../speed/x86-cpu.md#segmentation). [How the numbers were measured](../speed/index.md). The [latency cookbook](../../../cookbooks/measure-latency/) finds the fastest configuration on your own hardware.

## Run on an Image

Perform inference on an image with the `rfdetr` package. To use a different model size, use the class for that size, such as `RFDETRSegMedium`.

```python
import supervision as sv
from rfdetr import RFDETRSegSmall

model = RFDETRSegSmall()

detections = model.predict("https://media.roboflow.com/dog.jpg", threshold=0.5)

labels = list(detections.data["class_name"])

annotated_image = sv.MaskAnnotator().annotate(detections.metadata["source_image"], detections)
annotated_image = sv.LabelAnnotator().annotate(annotated_image, detections, labels)
```

!!! note "Using COCO classes vs. fine-tuned model classes"

    `COCO_CLASSES` maps sparse COCO category IDs (1–90, with gaps) to names. COCO-pretrained models return those sparse IDs as `class_id`; for fine-tuned models, use `detections.data["class_name"]` to get names from the checkpoint.

### Read the masks

Segmentation models return one binary mask per instance in addition to the box, score and class. The masks are stored in `detections.mask`, a boolean array of shape `(N, H, W)` for `N` instances, which `supervision` annotators and utilities consume directly:

```python
import supervision as sv
from rfdetr import RFDETRSegMedium

model = RFDETRSegMedium()
detections = model.predict("https://media.roboflow.com/dog.jpg", threshold=0.5)

print(detections.mask.shape)  # (N, H, W)
print(sv.mask_to_polygons(detections.mask[0]))  # polygon outline of the first instance
print(detections.area)  # per-instance pixel area, computed from the masks
```

Instances scoring below `threshold` are dropped before their masks are upsampled to the image size, so a higher threshold also means less mask memory and post-processing time. With per-class thresholds (a `ClassThresholds`, see [Set a confidence threshold for each class](detection.md#set-a-confidence-threshold-for-each-class)), the lowest of them sets only the mask pre-filter cut-off before upsampling; each instance is then filtered by its own class's threshold.

Pick an annotator for what you want to draw:

- `sv.MaskAnnotator` draws filled masks.
- `sv.PolygonAnnotator` draws outlines only.
- `sv.BoxAnnotator` overlays the boxes as well.

### Preprocessing and inference backends

`predict()` resizes without antialiasing by default (`antialias=False`), which matches checkpoints trained with the default CPU augmentation backend when `rfdetr[augment]` is installed (Albumentations), unless training set `aug_config={}`. Antialiasing costs a little extra preprocessing time per image.

| Case                                                                                                                                                                                                                                          | Antialiasing                                                                                                           |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| Checkpoints trained with torchvision resizing: the Kornia/GPU augmentation backend, the CPU backend without `rfdetr[augment]`, `aug_config={}`, `augmentation_backend="torchvision"` without a custom `aug_config`, or older RF-DETR releases | Pass `antialias=True`.                                                                                                 |
| `RFDETRInference` with exported models                                                                                                                                                                                                        | Uses the artifact metadata's `resize_antialias` by default; pass `antialias=True` or `antialias=False` to override it. |
| The lower-level `rfdetr.export` runtime preprocessing helpers                                                                                                                                                                                 | Always resize without antialiasing.                                                                                    |

For repeated inference with the `rfdetr` package on CUDA, a fixed batch size, and a fixed resolution, the direct CUDA Graph backend records the TorchScript forward once and replays it.

Capture allocates a graph-private memory pool that persists for the graph's lifetime and scales with batch size, resolution and model. Segmentation models also carry the mask outputs in that pool, so expect higher memory cost than for detection. The [NVIDIA GPU tables](../speed/nvidia-gpu.md#segmentation) report end-to-end segmentation latency with this backend at batch size 1. They do not measure memory use. To trace without capturing, pass `compile_backend="torchscript"`. The example below selects CUDA Graphs, the default on CUDA:

```python
predictor = model.inference(compile_backend="cudagraph", batch_size=1, dtype="float16")
detections = predictor.predict("image.jpg")
```

An operator that CUDA Graphs cannot capture makes `inference()` raise a `RuntimeError`. A failed capture can leave CUDA random-number state unusable, so restart the process before choosing another backend.

PyTorch Inductor is another backend for long-running inference. It is the default on MPS when the installed PyTorch has its MPS code generator, and opt-in on other devices. Cold compilation can have a higher one-time setup cost, but later processes may reuse its disk cache. Inductor compiles with `torch.compile` on a device supported by the installed PyTorch version and its operators; it does not require CUDA. `dtype="float16"` also requires FP16 support on that device:

```python
predictor = model.inference(compile_backend="inductor", batch_size=1, dtype="float16")
detections = predictor.predict("image.jpg")
```

The native factory returns a predictor that owns one independent copy of the current model weights. The source model remains unchanged; deleting the predictor releases its runtime when no other references remain. `inference()` runs on the device of the model it is called on, so a model on CUDA or MPS stays there. Use the same pattern for CPU inference without compilation by creating the model on the CPU and keeping `float32`, since half precision on the CPU is slow and not supported by every operator:

```python
model = RFDETRSegMedium(device="cpu")
predictor = model.inference(compile=False)
detections = predictor.predict("image.jpg")
```

## Run on video, webcam, or RTSP stream

!!! tip "Built-in video and stream sources"

    `RFDETRInference(model).predict()` reads video files, video URLs, webcams, RTSP streams, and YouTube directly and can yield results lazily with `stream=True`. See [Videos and Streams](videos-and-streams.md). The example below keeps full control of decoding and display with OpenCV.

This example uses OpenCV for decoding and display. Replace `<SOURCE_VIDEO_PATH>` with your video. For other sources, change what you pass to `cv2.VideoCapture`:

- For a webcam, pass the camera index instead, usually `0` for the default camera.
- For an RTSP stream, pass its URL, for example `"rtsp://<HOST>/<PATH>"`.

The rest of the loop does not change. OpenCV is not part of the core install: the `stream` extra (`pip install "rfdetr[stream]"`) brings `opencv-python-headless`, which has no window support: `cv2.imshow` raises `cv2.error` there. To see the window, install a GUI build of OpenCV (`opencv-python`) in an environment without the headless build, or replace `cv2.imshow` and the entire `cv2.waitKey` block with `cv2.imwrite` or a `cv2.VideoWriter` that saves the frames. In that case keep `video_capture.release()` and remove `cv2.destroyAllWindows()`.

```python
import cv2
import supervision as sv
from rfdetr import RFDETRSegMedium

model = RFDETRSegMedium()

video_capture = cv2.VideoCapture("<SOURCE_VIDEO_PATH>")
if not video_capture.isOpened():
    raise RuntimeError("Failed to open video source: <SOURCE_VIDEO_PATH>")

while True:
    success, frame_bgr = video_capture.read()
    if not success:
        break

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    detections = model.predict(frame_rgb, threshold=0.5)

    labels = list(detections.data["class_name"])

    annotated_frame = sv.MaskAnnotator().annotate(frame_bgr, detections)
    annotated_frame = sv.LabelAnnotator().annotate(annotated_frame, detections, labels)

    cv2.imshow("RF-DETR-Seg Video", annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video_capture.release()
cv2.destroyAllWindows()
```

## Further Reading

[Pixels, Not Boxes: How a Detection Transformer Paints a Street](https://pub.towardsai.net/pixels-not-boxes-how-a-detection-transformer-paints-a-street-0e1cdb938925) is an illustrated, eight-step article on how the segmentation head turns each query into a mask, and where thin parts of small objects are hardest. For the same mechanics in these docs, see [How It Works](../how-it-works.md).
