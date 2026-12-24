---
description: Run RF-DETR object detection on images, video, and streams. Nano to 2XLarge models with 2.3-17.2 ms latency and up to 60.1 AP on COCO.
---

# Run an RF-DETR Object Detection Model

RF-DETR is a real-time transformer architecture for object detection, built on a DINOv2 vision transformer backbone (a PE-Core-T backbone for Atto, Femto and Pico). The base models are trained on the Microsoft COCO dataset and achieve state-of-the-art accuracy and latency trade-offs.

## Pre-trained Checkpoints

RF-DETR offers model sizes from Atto to 2XLarge, allowing trade-offs between accuracy, latency, and parameter count.

- **Nano to Large** are licensed under Apache 2.0, so they're commercially usable out of the box: you can ship them in closed-source, commercial products, including self-hosted deployments, without paying a license fee or open-sourcing your code.
- **Atto, Femto, Pico, XLarge and 2XLarge** (marked with △) are provided by the [`rfdetr_plus`](https://github.com/roboflow/rf-detr_plus) extension (`pip install "rfdetr[plus]" "rfdetr_plus>=1.2.0"`) under the [Roboflow Platform Model License (PML 1.0)](https://github.com/roboflow/rf-detr_plus/blob/main/LICENSE): commercial use is included when you deploy on Roboflow, and commercial self-hosting requires the Enterprise add-on.

<!-- COPIES: the three AP columns come from the results table of docs/cookbooks/coco-accuracy.ipynb (one run, provenance in the note below); params and resolution repeat the Detection table of docs/learn/benchmarks.md. -->

|      Size       | FP32 AP<sub>50:95</sub> | FP16 AP<sub>50:95</sub> | INT8 AP<sub>50:95</sub> | Params (M) | Resolution |  License   |
| :-------------: | :---------------------: | :---------------------: | :---------------------: | :--------: | :--------: | :--------: |
|   Atto (A) △    |          30.7           |          30.7           |         30.4 ‡          |    7.4     |  380x380   |  PML 1.0   |
|   Femto (F) △   |          37.6           |          37.6           |         37.4 ‡          |    7.9     |  384x384   |  PML 1.0   |
|   Pico (P) △    |          41.7           |          41.6           |         41.0 ‡          |    8.4     |  560x560   |  PML 1.0   |
|    Nano (N)     |          48.0           |          48.0           |          47.6           |    30.5    |  384x384   | Apache 2.0 |
|    Small (S)    |          52.8           |          52.8           |          52.3           |    32.1    |  512x512   | Apache 2.0 |
|   Medium (M)    |          54.7           |          54.6           |          54.0           |    33.7    |  576x576   | Apache 2.0 |
|    Large (L)    |          56.6           |          56.5           |          56.2           |    33.9    |  704x704   | Apache 2.0 |
|  XLarge (XL) △  |          58.7           |          58.7           |          58.3           |   126.4    |  700x700   |  PML 1.0   |
| 2XLarge (2XL) △ |          60.1           |          60.0           |          59.6           |   126.9    |  880x880   |  PML 1.0   |

> △ Requires the `rfdetr_plus` extension. Atto, Femto and Pico need version 1.2.0 or later. Install with `pip install "rfdetr[plus]" "rfdetr_plus>=1.2.0"`.
>
> ‡ Atto, Femto and Pico were scored in a second run of `coco-accuracy.ipynb` limited to these three models, on the same GPU as the rest of the column (NVIDIA RTX PRO 6000 Blackwell Server Edition) on 2026-11-21, with `rfdetr` at commit `e4cadc4f`, `rfdetr_plus` 1.3.0, torch 2.14.1+cu130 and TensorRT 11.4.0.106, because their TensorRT INT8 placement changed: the MLPs of the first six PE-Core-T backbone blocks now stay FP16.
>
> The first INT8 placement for these sizes quantized those MLPs and lost 7.0, 8.7 and 8.5 AP against PyTorch FP32 (a development build, never released). With the November 21 placement that kept the first six MLPs in FP16, INT8 was 0.3, 0.2 and 0.7 AP below PyTorch FP32 and 0.3, 0.2 and 0.6 AP below TensorRT FP16.
>
> Since then the fused `qkv` projection of every block whose attention runs in FP16 (all 12 blocks of Atto, 4 of Femto and Pico) also stays FP16; these rows were not scored again, and no row was scored with `rfdetr_plus` 1.3.1. At the placement scored here, INT8 is at most 9% faster than FP16 end to end ([latency below](../speed/nvidia-gpu.md#detection)), so prefer FP16 unless you need INT8 for another reason.

--8<-- "docs/snippets/reproduced-coco-ap.md"

## Speed on Your Hardware

<a id="fastest-configuration-on-nvidia-gpus"></a><a id="fastest-configuration-on-apple-silicon"></a><a id="fastest-configuration-on-an-x86-cpu"></a>

End-to-end latency of every size is on the Speed / Latency pages for [NVIDIA GPUs](../speed/nvidia-gpu.md#detection), [Apple Silicon](../speed/apple-silicon.md#detection) and an [x86 CPU](../speed/x86-cpu.md#detection). [How the numbers were measured](../speed/index.md). The [latency cookbook](../../../cookbooks/measure-latency/) finds the fastest configuration on your own hardware.

## Run on an Image

Perform inference on an image with the `rfdetr` package. To use a different model size, use the class for that size, such as `RFDETRMedium`.

```python
import supervision as sv
from rfdetr import RFDETRSmall

model = RFDETRSmall()

detections = model.predict("https://media.roboflow.com/dog.jpg", threshold=0.5)

labels = list(detections.data["class_name"])

annotated_image = sv.BoxAnnotator().annotate(detections.metadata["source_image"], detections)
annotated_image = sv.LabelAnnotator().annotate(annotated_image, detections, labels)
```

!!! note "Using COCO classes vs. fine-tuned model classes"

    COCO uses sparse category IDs (1–90, with gaps) for its 80 classes. `detections.data["class_name"]` resolves names for both COCO and fine-tuned models.

`predict()` resizes without antialiasing by default (`antialias=False`), which matches checkpoints trained with the default CPU augmentation backend when `rfdetr[augment]` is installed (Albumentations), unless training set `aug_config={}`. Antialiasing costs a little extra preprocessing time per image.

| Case                                                                                                                                                                                                                                          | Antialiasing                                                                                                           |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| Checkpoints trained with torchvision resizing: the Kornia/GPU augmentation backend, the CPU backend without `rfdetr[augment]`, `aug_config={}`, `augmentation_backend="torchvision"` without a custom `aug_config`, or older RF-DETR releases | Pass `antialias=True`.                                                                                                 |
| `RFDETRInference` with exported models                                                                                                                                                                                                        | Uses the artifact metadata's `resize_antialias` by default; pass `antialias=True` or `antialias=False` to override it. |
| The lower-level `rfdetr.export` runtime preprocessing helpers                                                                                                                                                                                 | Always resize without antialiasing.                                                                                    |

On MPS with PyTorch older than 2.7, `antialias=True` resizes on the CPU because MPS has no antialiased resize kernel there.

For repeated inference with the `rfdetr` package on CUDA, a fixed batch size, and a fixed resolution, the direct CUDA Graph backend records the TorchScript forward once and replays it. Capture allocates a graph-private memory pool holding the captured forward's intermediates plus the static input/output buffers; it persists for the graph's lifetime and scales with batch size, resolution and model, so this backend uses more device memory than the TorchScript backend.

The [NVIDIA GPU tables](../speed/nvidia-gpu.md#detection) report its end-to-end latency at batch size 1 for every size; they do not measure memory, and replay/clone memory cost grows with masks and batch size. Outputs are cloned before they leave the graph, so predictions returned by an earlier call are not overwritten by the next one. To trace without capturing, pass `compile_backend="torchscript"`. The example below selects CUDA Graphs, the default on CUDA:

```python
predictor = model.inference(compile_backend="cudagraph", batch_size=1, dtype="float16")
detections = predictor.predict("image.jpg")
```

An operator that CUDA Graphs cannot capture makes `inference()` raise a `RuntimeError`. A failed capture can leave CUDA random-number state unusable, so restart the process before choosing another backend.

PyTorch Inductor is another backend for long-running inference. It is the default on MPS when the installed PyTorch has its MPS code generator, and opt-in on other devices. Cold compilation can have a higher one-time setup cost, but Inductor can apply broader graph optimizations and later processes may reuse its disk cache. The CUDA Graph example requires a compatible CUDA device; Inductor does not require CUDA. Both need operators and an installed PyTorch version that support them; `dtype="float16"` also requires FP16 support:

```python
predictor = model.inference(compile_backend="inductor", batch_size=1, dtype="float16")
detections = predictor.predict("image.jpg")
```

The native factory returns a predictor that owns one independent copy of the current model weights. The source model remains unchanged; deleting the predictor releases its runtime when no other references remain. `inference()` runs on the device of the model it is called on, so a model on CUDA or MPS stays there. Use the same pattern for CPU inference without compilation by creating the model on the CPU and keeping `float32`, since half precision on the CPU is slow and not supported by every operator:

```python
model = RFDETRSmall(device="cpu")
predictor = model.inference(compile=False)
detections = predictor.predict("image.jpg")
```

## Set a confidence threshold for each class

One `threshold` holds every class to the same bar, but a trained model rarely finds all classes equally well: for some classes the scores of correct detections and of false positives overlap more than for others. Pass a `ClassThresholds` instead, and `predict()` keeps a detection when its score exceeds the threshold of its own class. Name the classes that need their own bar; every other class takes `default`:

```python
from rfdetr import ClassThresholds, RFDETRSmall

model = RFDETRSmall()

thresholds = ClassThresholds({"person": 0.35, "traffic light": 0.6}, default=0.5)

detections = model.predict("https://media.roboflow.com/dog.jpg", threshold=thresholds)
```

- A name that is not in `model.class_names` raises a `ValueError` that lists the valid names, before the model runs. A NaN raises a `ValueError` when the `ClassThresholds` is built; use `float("inf")` to drop a class.
- `ClassThresholds` also takes one threshold per entry of `model.class_names`, in the same order, as a list, tuple, [NumPy](https://pypi.org/project/numpy/) array or tensor: `ClassThresholds([0.4, 0.55, 0.45])`. It must hold exactly `len(model.class_names)` entries.
- `threshold` takes a single number or a `ClassThresholds`. A plain list or `dict` raises a `TypeError` that points to `ClassThresholds`, since a `dict` alone says nothing about the classes it leaves out.
- The comparison is strict, like the single-number form, so a `ClassThresholds` that gives every class `t` keeps exactly the detections of the listed classes that `t` keeps.
- A `ClassThresholds` drops detections that belong to no entry of `model.class_names`: the no-object slot of a fine-tuned model and the unused category IDs of a pretrained COCO model. A single number keeps them.
- Segmentation and keypoint models take the same argument. For keypoint models the thresholds apply to `key_points.detection_confidence`.

The [per-class confidence thresholds cookbook](../../../cookbooks/per-class-confidence-thresholds/) shows how to choose the values from held-out images, and measures when a list of thresholds beats a single one and when it does not.

## Steadier scores with test-time augmentation

The backbone reads the image in square patches (16 pixels for most models, 12 for the segmentation models). When an object moves by a fraction of a patch, its box barely changes, but its confidence score can swing enough to cross the threshold ([#1599](https://github.com/roboflow/rf-detr/issues/1599)). `TTAConfig(shift=N, zoom=())` predicts the image `N` times, moving it by about `1/N` of a patch between passes (offsets are rounded to whole pixels), and averages the matching detections:

```python
from rfdetr import RFDETRInference, TTAConfig

predictor = RFDETRInference(model)
detections = predictor.predict("image.jpg", threshold=0.5, tta=TTAConfig(shift=4))
```

The animation shows sequential execution on CPU and MPS.

![Two pages showing sequential shift views. Page 1: a plain predict() runs the network once on the whole input image, which holds a person and a small dog, and returns a bounding box with a score for each: person 0.91 and dog 0.70, both kept. Page 2: with tta=TTAConfig(shift=4) the same input is moved down and right by 0, a quarter, a half and three quarters of a patch on a canvas one block larger in each dimension (patch size times windows per side, or 32 pixels for Small), so nothing is cropped. Each snapshot goes through the same network once and returns its own boxes and scores. The network finds the person in every pass but misses the dog in one. The combine panel then plays the steps in order: the boxes of each pass slide back by subtracting their offset, taken highest score first, each box joins the group of its class whose running mean box it overlaps with IoU above 0.6, at most one box per pass, each group is averaged into one box, and its score is built from one quarter of every pass score, so a missed pass adds nothing and counts as 0. The person gets 0.91 and the dog 0.54, and both are kept. Scores are illustrative.](../../assets/shift-tta.svg){ loading=lazy }

- On CPU and MPS, each shift runs its own forward pass. CUDA can batch shifts on the same canvas and split them when the forward pixel budget limits how many views fit together. Two shifts require less work than four.

- Detections match across passes when they have the same class and overlap the running mean box of a group with IoU above 0.6; a group takes at most one detection per pass. The fused box is the mean box, and the fused score is the mean score over all passes, with a pass that missed the object counting as 0.

    No pass is held to `threshold` on its own: a pass that scores the object low still counts at its own score, and `threshold` applies to the averaged score; only a detection above it may start a group. Averaged scores can sit a little lower than single-pass ones; pick the threshold with `tta` on.

- Segmentation masks keep the pixels that at least half of the matched masks cover. Keypoint models, `inference()` snapshots and exported runtimes reject multiple views before reading any image. A single view such as `TTAConfig(zoom=())` runs plain prediction on all predictors.

- `RFDETRInference.predict(..., tta=TTAConfig())` opts into zoomed views: the native-scale view plus zooms of 1.5 and 2.0, three views. Set `shift` to request shifted views and supply `zoom` explicitly to combine them with zoomed views. [Test-Time Augmentation](../tta.md) measures what each recipe adds and costs on COCO val2017.

On RF-DETR-N fine-tuned on the `deeppcb` dataset of RF100-VL, moving each test image by 0 to 16 pixels changed the keep-or-drop decision for 21.0% of the defects with one pass, 7.4% with `TTAConfig(shift=2)` and 3.7% with `TTAConfig(shift=4)`, each at its own best-F1 threshold. Test mAP50-95 was 0.702, 0.699 and 0.708. These figures were measured with the [earlier fusion](../tta.md#what-was-measured), not the one described above.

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
from rfdetr import RFDETRMedium

model = RFDETRMedium()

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

    annotated_frame = sv.BoxAnnotator().annotate(frame_bgr, detections)
    annotated_frame = sv.LabelAnnotator().annotate(annotated_frame, detections, labels)

    cv2.imshow("RF-DETR Video", annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video_capture.release()
cv2.destroyAllWindows()
```
