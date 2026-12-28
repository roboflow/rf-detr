---
description: Export RF-DETR models to LiteRT (`.tflite`) straight from PyTorch using litert-torch.
---

# LiteRT Export

!!! warning "Experimental — Use with Caution"

    LiteRT export is **experimental**. `litert-torch` is pre-1.0 and its converter changes between releases; the `[litert]` extra accepts `litert-torch>=0.9.4,<1.0`, and CI runs the LiteRT tests with 0.12.0.

    **Known limitations:**

    - Float32 only: `quantization` other than `None` / `"fp32"` raises `NotImplementedError` on this route (use `format="tflite"` for its FP16/INT8 modes, or quantize the exported file with [ai-edge-quantizer](https://github.com/google-ai-edge/ai-edge-quantizer)).
    - `dynamic_batch=True` is not supported: the `.tflite` bakes a fixed input shape, so export one file per batch size.
    - Keypoint models need `litert-torch` 0.12.0 or newer. With an older release, `format="litert"` refuses them with `NotImplementedError` before converting; a `backbone_only=True` export still converts. The `litert-converter` 0.7 that `litert-torch` 0.12 needs has no Linux arm64 wheel, so use `format="tflite"` or `format="onnx"` for keypoint models there.
    - The single exported graph includes the two-stage query selection (`TOPK_V2` / `GATHER_ND`), which the LiteRT GPU delegate has no kernels for, so the file runs on the CPU (XNNPACK) delegate. Running the detector on a phone GPU needs further graph rewrites and a two-graph split that this route does not do yet.

LiteRT (formerly TensorFlow Lite) is Google's on-device runtime.

`format="litert"` hands the PyTorch model to [litert-torch](https://github.com/google-ai-edge/litert-torch), which captures it with `torch.export` and lowers it to a `.tflite` file directly — no ONNX and no TensorFlow step, unlike the [TFLite export](tflite.md) which converts ONNX → TensorFlow → TFLite with `onnx2tf`.

Both routes produce a `.tflite` that the same `ai_edge_litert` interpreter runs; this one keeps PyTorch's NCHW layout. The deformable attention samples its value maps from zero-padded pixel rows, with one `EMBEDDING_LOOKUP` per bilinear corner, instead of litert-torch's own `grid_sample` lowering, whose channel-expanded `GATHER_ND` indices run outside the XNNPACK delegate. The values are the same, and the detector runs about twice as fast on CPU.

On CPU the exported graphs track eager PyTorch closely. Measured with the pretrained Nano and Seg-Nano checkpoints on a real photo, the ten highest-confidence queries differ by at most about `1e-7` for boxes and `3e-5` for class logits and mask probabilities; across all 300 queries the maxima rise to about `6e-6` (boxes), `4e-4` (class logits) and `2e-3` (raw mask logits, about `3e-5` after sigmoid), because low-confidence proposals reorder slightly between backends.

The `e2e_litert` test suite asserts looser bounds on the confident queries (boxes `1e-3`, logits `0.1`, mask probabilities `0.05`) as a regression gate; those bounds are not the measured precision.

## Prerequisites

```bash
pip install "rfdetr[litert]"
```

The extra installs on Linux x86-64 and on Apple silicon macOS only. `litert-torch` needs `litert-converter`, which publishes no wheel for Windows, Linux arm64 or Intel Macs, so the install fails there.

## Basic LiteRT Export

=== "Object Detection"

    ```python
    from rfdetr import RFDETRSmall

    model = RFDETRSmall(pretrain_weights="<path/to/checkpoint.pth>")

    model.export(format="litert", output_dir="output")
    ```

=== "Image Segmentation"

    ```python
    from rfdetr import RFDETRSegSmall

    model = RFDETRSegSmall(pretrain_weights="<path/to/checkpoint.pth>")

    model.export(format="litert", output_dir="output")
    ```

This writes one float32 file named after the model's variant, `output/<model-variant>.tflite` (for example `output/rfdetr-small.tflite`).

- `backbone_only=True` appends `-backbone`.
- `output_name` overrides the stem.
- `shape=(H, W)` picks a custom resolution exactly as for the other formats.

## Measured Latency on a Laptop CPU

No latency table is published for this format yet. The earlier rows were measured before the cookbook pinned one thread count for every runtime, so they were not comparable across runtimes and have been removed pending a rerun of the [mobile cookbook](../../cookbooks/export-mobile/).

## Predict with RFDETRInference

```python
from rfdetr import RFDETRInference

model = RFDETRInference("output/rfdetr-small.tflite")
detections = model.predict("image.jpg", threshold=0.5)
```

LiteRT artifacts use their metadata to identify the NCHW input layout. The shared API returns the same Supervision result types as the native model. See [Predict with RFDETRInference](basics.md#predict-with-rfdetrinference) for checkpoint inputs, metadata, and batch behavior.

## Advanced: Use the LiteRT interpreter directly

The file has one input (NCHW float32, ImageNet-normalized like `predict()`) and positional outputs: boxes `[batch, num_queries, 4]` in normalized `cxcywh`, class logits `[batch, num_queries, num_classes + 1]`, and a third output for segmentation models (mask logits) and for keypoint models (keypoints).

`num_queries` defaults to 300 for `RFDETRSmall` and 100 for `RFDETRSegSmall`. Output tensor names are litert-torch's own (`serving_default_output_<i>_output`), so match outputs by position, as for the CoreML and OpenVINO exports.

```python
import numpy as np
import torchvision.transforms.functional as F
from ai_edge_litert.interpreter import Interpreter
from PIL import Image, ImageOps

interpreter = Interpreter(model_path="output/rfdetr-small.tflite")
interpreter.allocate_tensors()
(input_detail,) = interpreter.get_input_details()
_, _, height, width = input_detail["shape"]

# Same preprocessing as predict() on a file path: turn the photo upright for its EXIF orientation,
# antialias-free bilinear resize, then ImageNet normalization
image = ImageOps.exif_transpose(Image.open("image.jpg")).convert("RGB")
image_tensor = F.to_tensor(image)
image_tensor = F.resize(image_tensor, [height, width], antialias=False)
image_tensor = F.normalize(image_tensor, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

interpreter.set_tensor(input_detail["index"], image_tensor.unsqueeze(0).numpy())
interpreter.invoke()
boxes, logits = (interpreter.get_tensor(d["index"]) for d in interpreter.get_output_details()[:2])
scores = 1 / (1 + np.exp(-logits))  # sigmoid; boxes are normalized cxcywh
```
