---
description: Run RF-DETR on folders, video files, video URLs, webcams, RTSP streams, and YouTube with RFDETRInference, as an eager list or a lazy stream of Supervision results.
---

# Run on Videos and Streams

`RFDETRInference.predict()` accepts more than images. Pass it a folder, a glob, a video file or URL, a webcam index, an RTSP or other live stream URL, a YouTube page, or a manifest that lists any of these. It returns the same `sv.Detections` or `sv.KeyPoints` results as image prediction, one per image or video frame.

The model's own `predict()` handles images only. Wrap a loaded model with `RFDETRInference(model)` to use the sources on this page. The wrapper borrows the model without copying its weights. It also loads checkpoints and exported models, so the same calls work for an ONNX, TensorRT, or other exported artifact.

Video, camera, network stream, YouTube, and screen capture need the optional stream dependencies:

```bash
uv pip install "rfdetr[stream]"
```

The clips below come from RF-DETR Small at a 0.5 confidence threshold. Each one is annotated from the results of the call shown above it. `threshold` also takes a `ClassThresholds` with a value per class on every source on this page, as described in [Set a confidence threshold for each class](detection.md#set-a-confidence-threshold-for-each-class).

## Predict on a video file

Pass a video path to get one result per frame. Set `stream=True` to get a lazy generator that decodes and predicts frames as you iterate, instead of collecting every result first.

```python
import supervision as sv
from rfdetr import RFDETRInference, RFDETRSmall

predictor = RFDETRInference(RFDETRSmall())
box_annotator = sv.BoxAnnotator()
label_annotator = sv.LabelAnnotator()

results = predictor.predict("people-walking.mp4", threshold=0.5, stream=True, batch=4)
frames = sv.get_video_frames_generator("people-walking.mp4")
video_info = sv.VideoInfo.from_video_path("people-walking.mp4")

with sv.VideoSink("people-walking-annotated.mp4", video_info) as sink:
    try:
        for frame, detections in zip(frames, results):
            annotated = box_annotator.annotate(frame.copy(), detections)
            annotated = label_annotator.annotate(annotated, detections, list(detections.data["class_name"]))
            sink.write_frame(annotated)
    finally:
        results.close()
```

<video controls muted loop playsinline preload="metadata" width="100%" src="https://github.com/user-attachments/assets/589e6c18-17e4-4f7b-b63b-9d7c410134a3"></video>

_A 13.6-second 1080p clip at 25 fps (341 frames). `batch=4` runs four frames per forward pass and predicts the final single frame on its own._

## Predict on a video URL

An HTTP or HTTPS URL that ends in a video suffix, such as `.mp4`, is read as a video. RF-DETR streams it through OpenCV without downloading the whole file first.

```python
from rfdetr import RFDETRInference, RFDETRSmall

predictor = RFDETRInference(RFDETRSmall())
source = "https://media.roboflow.com/supervision/video-examples/vehicles-2.mp4"

results = predictor.predict(source, threshold=0.5, stream=True, include_source_image=False)
try:
    for frame_index, detections in enumerate(results):
        print(frame_index, len(detections))
finally:
    results.close()
```

<video controls muted loop playsinline preload="metadata" width="100%" src="https://github.com/user-attachments/assets/a2fdd960-a6f0-4a0a-b50d-dcfb79e1a613"></video>

_The 42.5-second `vehicles-2.mp4` clip, 1080p at 29.97 fps (1,275 frames)._

## Predict on a webcam

Pass an integer camera index, or the index as a numeric string such as `"0"`. The example below reads from an OBS Virtual Camera on device `1` and runs on the CPU.

```python
import torch
from rfdetr import RFDETRInference, RFDETRSmall

torch.set_num_threads(4)
predictor = RFDETRInference(RFDETRSmall(device="cpu"))

results = predictor.predict(1, threshold=0.5, stream=True)
try:
    for detections in results:
        print(len(detections))
finally:
    results.close()
```

<video controls muted loop playsinline preload="metadata" width="100%" src="https://github.com/user-attachments/assets/75d511b7-167c-43f4-95a9-ce0be02b55fc"></video>

_OBS Virtual Camera playing a highway video into RF-DETR Small on the CPU._

## Predict on an RTSP stream

RF-DETR reads RTSP, RTSPS, RTMP, TCP, UDP, and SRT URLs as live streams. If OpenCV cannot open the stream or read its first frame, RF-DETR raises `ValueError` without retrying. After the first frame, a failed read on a stream of unknown length triggers up to three reconnect attempts, each after a 0.1 s delay. If the read after the third attempt fails, RF-DETR raises `RuntimeError`. A successful read resets the count. A source that reports a positive frame count is finite and stops at its first subsequent failed read.

```python
from rfdetr import RFDETRInference, RFDETRSmall

predictor = RFDETRInference(RFDETRSmall())

results = predictor.predict("rtsp://127.0.0.1:8554/vehicles", threshold=0.5, stream=True)
try:
    for detections in results:
        print(len(detections))
finally:
    results.close()
```

<video controls muted loop playsinline preload="metadata" width="100%" src="https://github.com/user-attachments/assets/1212b7cb-73b8-4dbf-a957-cfd5a51e4631"></video>

_A local MediaMTX server looping `vehicles-2.mp4` over RTSP. The same generator kept predicting after the publisher was restarted._

## Predict on a YouTube video

Pass a YouTube page URL. RF-DETR resolves it to a video stream with `yt-dlp`, which `rfdetr[stream]` installs, and never downloads the full file. Recorded videos end at their last frame. Live YouTube URLs continue as live sources.

```python
from rfdetr import RFDETRInference, RFDETRSmall

predictor = RFDETRInference(RFDETRSmall())

results = predictor.predict(
    "https://www.youtube.com/watch?v=3FXUw98rrUY", threshold=0.5, stream=True, include_source_image=False
)
try:
    for detections in results:
        print(len(detections))
finally:
    results.close()
```

<video controls muted loop playsinline preload="metadata" width="100%" src="https://github.com/user-attachments/assets/9c1909c6-c732-45c5-ab17-528851a529e5"></video>

_A 45.6-second 1080p YouTube video at 23.976 fps (1,093 frames)._

## Predict on files and folders

Pass a directory or glob pattern to predict on supported image and video files. RF-DETR sorts matches. Directory searches are not recursive and skip files whose names start with `.`. A glob can use `**` for recursive matching.

```python
from pathlib import Path
from rfdetr import RFDETRInference, RFDETRSmall

predictor = RFDETRInference(RFDETRSmall())
results = predictor.predict(Path("images"), threshold=0.5)
results = predictor.predict("images/*.jpg", threshold=0.5)
```

Manifests can contain images, videos, and live sources. Relative paths are resolved from the manifest directory.

| Manifest   | Contents                                                                                                                 |
| ---------- | ------------------------------------------------------------------------------------------------------------------------ |
| Text       | One source per line.                                                                                                     |
| CSV        | One source per cell; when the first row has a `source` or `path` cell, that row is a header and only its column is read. |
| `.streams` | Cameras, network streams, and local video files for concurrent reading.                                                  |

In a `.streams` file, each result batch follows the source order in that file. The stream stops when a source with a known frame count ends. Screen capture is not supported inside a `.streams` file.

## Eager lists and lazy streams

Directories, globs, manifests, and video files can return their results in two ways:

- `stream=False` (the default) returns a flat list.
- `stream=True` gives the results one at a time from a generator instead of a list.

Each item of the generator is a `sv.Detections` or `sv.KeyPoints` result for one image or video frame.

The flat list keeps every result in memory. With the default `include_source_image=True`, each result also holds its source image at full size, in the [model's channel layout](index.md#source-images-in-results), so one minute of 1080p RGB video at 30 fps keeps about 11 GB. A keypoint result with no detections holds no source image. RF-DETR warns before a video, directory, or glob whose estimated source images reach 1 GiB, counting three bytes per pixel whatever the channel layout. It estimates a video from its reported frame count, `vid_stride` and frame size (no warning if the count or size is unknown), and a directory or glob from its image count and the size of its first image, leaving HEIC and HEIF files out.

- `stream=True` does not collect results, so result memory does not grow with the length of the source.
- `include_source_image=False` only drops the source image from each result; the list still holds every result, including each instance mask of a segmentation model, so it shrinks the list but does not bound it.

A scalar still image returns one result. With `stream=False`, a list or tuple of images forms one batch unless you pass `batch`.

With `stream=True`, you can process and discard each result as it arrives. RF-DETR still sorts directory entries and glob matches and reads each manifest into memory before processing its entries. Memory for these source lists grows with the number of entries.

An iterable other than a list or tuple, such as a generator, is also read into a list before the first prediction, even with `stream=True`. Its items stay in memory, and an infinite generator never yields a result. To predict on an unbounded producer, call `predict()` once per item or batch.

Live sources also run with `stream=False`. This call stores every result in memory and warns after source resolution identifies a live input. This includes live sources inside text and CSV manifests. Recorded YouTube videos are finite and do not trigger this warning. Use `stream=True` to avoid accumulating results from a live source.

An empty collection of sources is quiet; an empty location is loud.

| Source                                                                   | `stream=False`             | `stream=True`              |
| ------------------------------------------------------------------------ | -------------------------- | -------------------------- |
| A text or CSV manifest with no entries, or a tensor batch with no frames | Returns `[]`               | Yields nothing             |
| An empty list or tuple                                                   | Raises `ValueError`        | Yields nothing             |
| A directory or glob without supported files                              | Raises `FileNotFoundError` | Raises `FileNotFoundError` |
| A `.streams` file without sources                                        | Raises `ValueError`        | Raises `ValueError`        |

## Batching and frame stride

Use `batch` to set the number of finite images or recorded video frames per forward pass. Pass an integer to split a BCHW tensor or a list of images into smaller batches and bound the memory of each pass.

The default is `batch=None`. What it does depends on the input:

- A BCHW tensor is kept in one batch, and so is a list of images with `stream=False`.
- An image list with `stream=True` uses a batch size of one, unless the predictor or export requires a fixed batch size; then it uses that size.
- On a model without a fixed batch size, an eager directory or glob uses batches of eight (or a smaller export `max_batch_size`), and other finite expanded or streamed inputs use one image or frame at a time.

A predictor from `model.inference(batch_size=N)` or an export with a fixed batch size accepts only batches of `N`. For finite expanded sources, such as directories, globs and recorded videos, `batch=None` uses `N` with either `stream=True` or `stream=False`. RF-DETR predicts a final partial batch when the source length is not divisible by `batch`, except when the runtime requires a fixed batch size: it rejects a final batch with fewer than `N` images and does not pad it.

In a manifest, a live source or `.streams` entry also sends any pending finite images through prediction first. A fixed-batch runtime rejects this smaller batch, so use separate calls for finite images and live sources.

Live captures and `.streams` manifests preserve simultaneous batches with one frame per source, regardless of `batch`. They do not accumulate consecutive frames to fill a batch. A fixed-batch runtime therefore requires the number of concurrent sources to equal `N`: a single camera, RTSP stream or screen capture needs a batch-one or dynamic-batch runtime, and a `.streams` manifest needs exactly `N` sources.

Set `vid_stride` to capture every Nth frame for prediction. It defaults to `1`. For live sources, the latest-frame policy can still skip frames when prediction is slower than capture.

## Live capture behavior

Pass an integer webcam index, a numeric camera index as text, or an explicit live stream URL as the source. RF-DETR reads the URL according to its scheme or suffix:

| URL                                         | How it is read                                                                |
| ------------------------------------------- | ----------------------------------------------------------------------------- |
| RTSP, RTSPS, RTMP, TCP, UDP, and SRT        | Live stream.                                                                  |
| HTTP URL with `.m3u8`, `.mjpg`, or `.mjpeg` | Live stream.                                                                  |
| HTTP URL with a video suffix such as `.mp4` | Video: frames are read in order and it never reconnects.                      |
| Extensionless HTTP URL                      | An image by default. Put an extensionless live HTTP URL in a `.streams` file. |

If OpenCV cannot open the source, for example because it lacks support for the protocol, or cannot read its first frame, RF-DETR raises `ValueError` without retrying.

Capture keeps the first frame. `stream_buffer` sets what happens to the frames that wait after it:

- `stream_buffer=False` (the default) replaces pending frames with the latest frame. This policy can skip frames when prediction is slower than capture.

- `stream_buffer=True` queues up to 30 pending frames per source.

- If a read of a live capture of unknown length fails, RF-DETR reopens it after a short delay and raises an error after the third consecutive failed reconnect; a good frame resets the count.

- A live capture that reports a positive frame count, including a network URL, is treated as finite: it queues frames as with `stream_buffer=True`, even if you pass `False`, and stops at its first failed read.

- Video files and HTTP video URLs passed directly, or listed in a text or CSV manifest, are not live captures. They stop at their first failed read and never reconnect, whatever frame count they report, and `stream_buffer` has no effect on them.

- Finite videos in `.streams` always use the bounded buffer, even with `stream_buffer=False`, so prediction speed does not discard frames.

![When prediction is slower than capture, the default keeps only the latest pending frame and skips the ones before it, while stream_buffer=True queues up to 30 pending frames per source.](../../assets/live-buffer.svg){ loading=lazy }

Use `screen` to capture the desktop. Add an optional monitor index, or a monitor index and crop rectangle. For example, use `screen 1 100 100 640 480`.

The generator closes its capture at the end, on error, or when you call `close()`. If an OpenCV backend blocks while it reads a live capture, cleanup waits up to 5 seconds. If the read has still not returned, cleanup returns and the background thread releases the capture when the read does. Network read timeouts depend on backend support. When a finite network stream stops, RF-DETR logs a warning because OpenCV cannot distinguish EOF from a read failure.

OpenCV converts captured video frames from BGR to RGB before prediction.

RF-DETR supports many sources and controls that Ultralytics supports. `RFDETRInference.predict()` is not a drop-in Ultralytics API. It returns Supervision objects. Video decoding depends on the installed OpenCV backends and codecs.
