---
description: Load RF-DETR models and run image prediction through one native and exported inference API.
---

# Run Inference

`RFDETR.inference()` creates an independent predictor for native model inference, while `RFDETRInference` gives live models, checkpoints, and supported full exports one shared image-prediction API. The native factory snapshots the current model weights and prediction settings; later training or source mutations do not affect that predictor. Both paths return decoded Supervision outputs. Plain prediction runs once per image batch. Multi-view test-time augmentation (`tta`) can take several forward passes per batch.

![Diagram showing inference source loading and ownership, followed by image preprocessing, one runtime execution per batch for plain prediction, shared decoding, and Supervision results.](../../assets/inference-data-flow.svg)

## Choose a source

Use `model.inference()` when you want a predictor that owns an independent snapshot of a native model. It copies the current base weights, labels, normalization, and postprocessing settings once; subsequent training or source changes do not affect predictions or class names. Do not train or mutate the source concurrently with snapshot creation. Delete the predictor when finished to release its owned runtime. The source model remains unchanged.

```python
from rfdetr import RFDETRSmall

model = RFDETRSmall()
predictor = model.inference()
results = predictor.predict("image.jpg")
```

A path passed to `RFDETRInference` is loaded and owned by the predictor:

- A `.pth`, `.pt`, or `.ckpt` path loads and owns a native model.
- An exported path loads and owns its runtime.

Checkpoint loading may require architecture information available from the checkpoint name or supplied to `RFDETR.from_checkpoint()`. For a CPU-safe native predictor, create the snapshot without compilation:

```python
from rfdetr import RFDETR

model = RFDETR.from_checkpoint("checkpoint.pth", device="cpu")
predictor = model.inference(compile=False)
results = predictor.predict("image.jpg")
```

The native factory defaults to batch size 1, float32, and a compile backend chosen by device:

| Device                                                                     | Default compilation                                  |
| -------------------------------------------------------------------------- | ---------------------------------------------------- |
| CUDA                                                                       | Captured CUDA graph (`compile_backend="cudagraph"`). |
| Apple Silicon (MPS), when the installed PyTorch has its MPS code generator | Inductor compilation.                                |
| Otherwise                                                                  | TorchScript compilation.                             |

Pass `compile=False` for a CPU-safe eager predictor. Compilation settings such as `batch_size`, `dtype`, and `compile_backend` belong to each returned predictor; the factory does not change the source model. The removed `inplace` keyword is rejected. `remove_optimized_model()` and `is_optimized_inplace` remain only for legacy model state and do not manage predictor lifetime.

### Choose a fast route

- `model.inference()` is the fast native route.
- `RFDETRInference(model)` and a `.pth`, `.pt`, or `.ckpt` path passed to `RFDETRInference` run the eager model, which is slower per image than a compiled predictor.

For a checkpoint, load it with `RFDETR.from_checkpoint()` and call `inference()` on the result. On MPS, a checkpoint path passed to `RFDETRInference` takes the same model rewrites as `inference()` (see below); a live model never does.

On Apple Silicon, `inference()` compiles with inductor by default when the installed PyTorch has its MPS code generator, which can be faster than TorchScript; pass `compile_backend="torchscript"` to compare with your model, batch size and resolution. Inductor compilation takes several seconds the first time, so TorchScript can suit short runs better. A compiled predictor accepts only the resolution and batch size it was compiled for, including for the last batch of a source.

On an M4 Max with `RFDETRSmall` at batch 1, a [Core ML export](../../exports/coreml.md#measured-latency-on-apple-silicon) in fp32 loaded with `RFDETRInference` had the lowest observed latency of the routes the export cookbook timed (11.0 and 11.7 ms). The second run's median load of 9.1 exceeded the preset limit of 8. The two runs do not order what came next:

- `inference()` with TorchScript in fp16: 13.7 and 13.5 ms.
- `inference()` with inductor: 12.9 to 14.4 ms.
- A [Core AI](../../exports/coreai.md) export in fp16: 12.8 and 15.7 ms.

All were well ahead of eager `predict()` (about 21 ms). Other sizes and compute units rank differently, as the [Inference pages](../speed/apple-silicon.md#detection) show, and whether fp16 or the Neural Engine helps a Core ML export depends on the model.

```python
from pathlib import Path

from rfdetr import RFDETRSmall

model = RFDETRSmall(device="mps")
predictor = model.inference(batch_size=8)  # inductor if PyTorch supports it on MPS, otherwise TorchScript
# Path.glob also lists the hidden "._*" files macOS leaves on some drives, so skip them.
images = sorted(path for path in Path("images").glob("*.jpg") if not path.name.startswith("."))
images = images[: len(images) // 8 * 8]  # Whole batches only; predict the rest with a compile=False predictor.
if not images:
    raise ValueError("Need at least eight images for one compiled batch of 8.")
results = predictor.predict(images, batch=8)
```

On MPS, the predictor also samples the decoder's deformable attention with PyTorch's fused `grid_sample` and, for TorchScript and eager predictors, folds the backbone's LayerScale weights into the Linear layers before them. Only the predictor's copy of the model changes; at float32 its predictions match the source model's to float rounding, and in half precision they can differ by more.

On CUDA, `inference()` captures the predictor's forward pass into a CUDA graph by default and replays it on every call, which removes most of the kernel-launch cost that bounds small batches. The capture runs before `inference()` returns. It synchronizes the device and empties the process-wide CUDA caches, so build predictors before any serving threads start. If a capture fails, restart the process before trying another backend; `compile_backend="torchscript"` skips the capture.

For more CUDA throughput, export a TensorRT engine and load it with `RFDETRInference`. An engine exported with `dynamic_batch=True` and a `max_batch_size` runs a directory or glob in batches of up to eight without a `batch` argument, and so does any other export with a dynamic batch axis. ONNX Runtime with the CUDA execution provider (`onnxruntime-gpu`) can also prepare its batches on the GPU and keep them there. That needs PyTorch to see the GPU, a named or fixed input batch axis, every output leading with that same axis, and fixed sizes on all other output axes. Otherwise the batch is prepared and passed through host memory.

With `include_source_image=False`, a three-channel model on a CUDA device can decode local baseline color JPEG files (4:4:4, 4:2:2 or 4:2:0 chroma) on the GPU, one nvjpeg call per batch, instead of on CPU threads. This applies to a directory, a glob, a list passed with `batch` or `stream=True`, or a single image passed with `stream=True`. A manifest, or a list that names a manifest, video or live source, decodes on the CPU, as does a single image or image list passed without `batch` or `stream=True`.

The first file of each chroma subsampling that nvjpeg decodes on each CUDA device in a process is also decoded on the CPU and compared. If the pixels differ, or nvjpeg fails on every file of a batch, that kind decodes on the CPU for the rest of the process. If they match, later files of that kind are not compared, so identical pixels are checked on one file, not guaranteed for every file. Not every GPU matches: a NVIDIA T4 differed for every kind and so keeps decoding on the CPU. If the batch's nvjpeg call fails, RF-DETR retries the files one at a time, and each file nvjpeg still refuses decodes on the CPU.

Other files go to the CPU decoder:

- Grayscale, CMYK, RGB-coded Adobe, progressive and PNG files, and JPEG files with any other chroma subsampling, always decode on the CPU.
- Pillow also decodes JPEGs with an EXIF orientation other than 1 on the CPU and turns them upright before prediction.

![Decoder choice for a directory, glob or batched list on a CUDA device with include_source_image=False: baseline color JPEG files go to nvjpeg on the GPU if the first file of their kind matches the CPU decoder, otherwise to the CPU. All other files are decoded on the CPU.](../../assets/gpu-jpeg-decode.svg){ loading=lazy }

For the borrowed live-model behavior, construct `RFDETRInference(model)` directly. That facade reads the model's current state on every prediction, so it observes later training or optimization changes; configure the model's device and omit `device`, `metadata`, and `runtime_options` for this source. This mode does not promise safety when training mutates the model concurrently with prediction.

### Load an export file

For export files, install the runtime extra for the target format and keep any `.rfdetr.json` sidecar beside its artifact. Where the inference metadata lives depends on the format:

- ONNX stores inference metadata in the model.
- Other exported formats use the sidecar.

For older exports, load the source checkpoint and call `model.write_export_metadata(path, format=...)` with the original export settings; without that checkpoint, supply missing inference semantics through `metadata=` as a JSON path or mapping. `write_export_metadata()` raises `ValueError` for a keyword that `export()` does not take. Sidecar metadata is checked against the artifact. `notes` do not replace task, classes, output, or preprocessing metadata. See [Export Basics](../../exports/basics.md#predict-with-rfdetrinference) and its format guides for runtime installation and options.

```python
from rfdetr import RFDETRSmall

model = RFDETRSmall(pretrain_weights="./checkpoint.pth")  # The source checkpoint of this export.
model.write_export_metadata("output/model.xml", format="openvino")
```

Backbone-only artifacts contain features rather than predictions and cannot be loaded by this image-prediction API. LiteRT keypoint exports need `litert-torch` 0.12.0 or newer. The constructor accepts a `trust_checkpoint` option for checkpoints containing custom Python objects; enable it only for a checkpoint you trust.

## Predict images

`predict()` accepts:

- a file path (`str` or `os.PathLike[str]`)
- an HTTP(S) URL string
- a PIL image
- a NumPy array
- a PyTorch tensor
- a list or tuple of these inputs

A list or tuple of images returns one result per image. By default it runs as one batch. `batch` or `stream=True` can split it into smaller batches. Plain prediction runs once per batch, while multi-view `tta` runs one view at a time on CPU and MPS. On CUDA, views with the same canvas size can share a forward pass if they fit within the pixel and memory limits. The API never pads a batch. Each item must meet the source's channel, shape, and batch constraints.

!!! warning "Untrusted URLs"

    An HTTP(S) URL read as an image is downloaded with `requests` using a 30-second connect and read timeout, which does not bound the total download time. Redirects are followed, and the whole response body is read into memory with no size limit or host restriction. A URL with a video suffix such as `.mp4`, a `.m3u8`, `.mjpg` or `.mjpeg` URL, and a YouTube page are [videos or streams](videos-and-streams.md): OpenCV opens them, so the `requests` timeout does not apply. Pass only URLs you trust; for untrusted image URLs, download and validate the image yourself and pass the decoded image instead.

### EXIF orientation

A file path or URL whose image has an EXIF orientation tag, as phone photos usually do, is turned upright first, as image viewers show it and as training reads it. As for `PIL.ImageOps.exif_transpose`, an orientation recorded as `tiff:Orientation` in the XMP metadata (when the EXIF block records none) or in a PNG's `Raw profile type exif` text chunk (when the file has no EXIF block) counts too, although OpenCV's `imread` shows such a file as stored.

In a PNG, metadata stored after the pixel data counts only as an `eXIf` chunk: an XMP packet or `Raw profile type exif` chunk placed there is ignored, and an orientation found before the pixel data wins over a different one in a later `eXIf` chunk, unlike `PIL.ImageOps.exif_transpose`. A PIL image is used in the pixel order you pass, so call `PIL.ImageOps.exif_transpose` yourself if you want it upright.

### Channels and pixel values

PIL images and files are converted to the model's expected channels:

| Model channels   | PIL images and files                                                                                                                |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| One              | Converted to grayscale (`L`).                                                                                                       |
| Three            | Converted to RGB.                                                                                                                   |
| Four             | PIL images, files and URLs are converted to RGBA; an image without a fourth channel raises a `ValueError` instead of inventing one. |
| Other than these | Require a NumPy array or tensor.                                                                                                    |

NumPy arrays retain their supplied layout:

- `(H, W)` or `(H, W, 1)` for one channel
- `(H, W, 3)` for RGB
- `(H, W, 4)` in RGBA order for four channels

Tensor inputs use channel-first `(C, H, W)` and must already have the model's channel count. Video, camera and screen sources supply RGB frames only, so a four-channel model needs those frames as four-channel arrays or tensors that you capture yourself.

Pixel values:

- Floating-point arrays and all tensor inputs must have pixel values in `[0, 1]`, and a NaN is rejected with the same range error before the forward pass.
- PIL images and `uint8` NumPy arrays use `[0, 255]`.

Tensors are image pixels before mean/std normalization, not already-preprocessed runtime batches.

### Source images in results

With `include_source_image=True` (the default), predictions retain a writable `uint8` source image. Its shape is:

- `(H, W)` for single-channel PIL/file inputs converted to `L`
- `(H, W)` or `(H, W, 1)`, as supplied, for NumPy arrays
- `(H, W, 1)` for single-channel tensor inputs, after conversion from channel-first layout
- `(H, W, 3)` for RGB source images
- `(H, W, 4)` in RGBA order for a four-channel model's source images

`source_image` is stored in `Detections.metadata`; `KeyPoints` stores it per object in `data`, so a keypoint result with no detections holds no source image. Convert grayscale to RGB explicitly before passing it to annotation code that expects three-channel color:

```python
import numpy as np
import supervision as sv

from rfdetr import RFDETRInference

gray_predictor = RFDETRInference("output/grayscale.onnx")  # A one-channel detector.
detections = gray_predictor.predict("gray.png")
gray = detections.metadata["source_image"]  # (H, W)
rgb = np.repeat(gray[..., None], 3, axis=2)
annotated = sv.BoxAnnotator().annotate(scene=rgb, detections=detections)
```

The output is `supervision.Detections` for detection and segmentation, or `supervision.KeyPoints` for keypoints. `class_names` returns the class names for the source. Prediction does not promise a particular accuracy or latency; those depend on the model, runtime, hardware, and settings.

## Inspect runtime constraints

`runtime_info` is a fresh dictionary describing the selected backend, device policy, task, and shape/batch constraints. The constructor's `device` defaults to `"auto"`:

- For checkpoint paths, `"auto"` leaves device selection to native checkpoint loading, while an explicit device is forwarded.
- Export paths accept the device values supported by their runtime.

An unsupported device is refused. The device field reports a policy or selected runtime device; vendor runtimes may choose a physical device internally. See the [Inference API Reference](../../reference/inference.md) for format-specific device values.

| Field               | Meaning                                                    |
| ------------------- | ---------------------------------------------------------- |
| `backend`, `device` | Runtime and its device policy or selected device.          |
| `task`              | `detect`, `segment`, or `keypoints`.                       |
| `input_shape`       | Canonical NCHW shape; `None` marks a dynamic axis.         |
| `default_shape`     | Default image height and width as `(H, W)`.                |
| `batch_size`        | Exact required batch size, or `None` when not fixed.       |
| `max_batch_size`    | Batch upper bound, or `None` when unbounded by the source. |

- Eager native models accept dynamic spatial dimensions and batch sizes.
- A native predictor returned by `model.inference()` fixes its spatial dimensions and reports an exact `batch_size` after compilation.
- Exported artifacts report their own fixed or dynamic axes and batch limits.

A fixed batch requires exactly that many images; a maximum permits smaller batches down to one. Invalid shapes or batches fail before runtime execution.

By default, preprocessing resizes to `default_shape`. Pass `shape=(height, width)` to override it where the source allows. Each dimension must be positive and divisible by `patch_size * num_windows`; fixed-shape artifacts require their exported dimensions. `patch_size` is an advanced validation override, not a way to change the backbone: it must be a positive integer matching the model's configured patch size. Omit it to use the configured value.

```python
from pathlib import Path

from rfdetr import RFDETRInference

predictor = RFDETRInference("output/model.onnx")
print(predictor.class_names)
print(predictor.runtime_info)
results = predictor.predict(Path("image.jpg"), threshold=0.4)
```

- `antialias=None` (the default) uses the artifact metadata's `resize_antialias` for exported sources and `False` for native sources.
- `antialias=True` or `antialias=False` overrides it, so you can match the checkpoint's training resize.

New exports record `resize_antialias=False` because training-time resize settings are not stored; for older artifacts without metadata, `metadata=` can supply `resize_antialias=True`.

The public prediction keywords are:

- `threshold`
- `shape`
- `patch_size`
- `include_source_image`
- `antialias`
- `stream`
- `batch`
- `vid_stride`
- `stream_buffer`
- `tta` (see [test-time augmentation](../tta.md))

Unknown keywords raise `TypeError` before model execution. Constructor-only settings are:

- `device`
- `metadata`
- `trust_checkpoint`
- `runtime_options`

Runtime options are export-format-specific and reject unknown keys. See the [runtime options table](../../exports/basics.md#predict-with-rfdetrinference) and the [format guides](../../exports/index.md).
