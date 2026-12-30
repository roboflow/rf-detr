---
description: Run exported RF-DETR models with ONNX Runtime in Python or ONNX Runtime Web with WebGPU in the browser.
---

# ONNX Inference

For the common prediction API, load the ONNX file with `RFDETRInference`. The exported graph itself returns raw tensors; the advanced ONNX Runtime example below shows how to run and decode those tensors directly.

## Predict with RFDETRInference

The examples below load `output/rfdetr-small.onnx`, the file written by `model.export()` for `RFDETRSmall` with the default settings.

```python
from rfdetr import RFDETRInference

model = RFDETRInference("output/rfdetr-small.onnx")
detections = model.predict("image.jpg", threshold=0.5)
```

This returns `supervision.Detections` for detection and segmentation models, or `supervision.KeyPoints` for keypoint models. See [Predict with RFDETRInference](basics.md#predict-with-rfdetrinference) for checkpoint inputs, metadata, batch behavior, and runtime settings.

On the CPU provider, `RFDETRInference` sizes the ONNX Runtime thread pool to the logical cores available to the process when Python can read its CPU affinity (as on Linux). Otherwise it uses the machine's logical core count. Pass `runtime_options={"num_threads": N}` to choose another pool size.

## Advanced: Run ONNX Runtime directly

The exported graph returns **raw** tensors — `dets` (`pred_boxes`, normalized `cxcywh`) and `labels` (`pred_logits`, un-activated). The code below shows direct ONNX Runtime execution and NumPy decoding for low-level inspection. The private `_run_inference` helper remains a dependency-light numerical reference and shares raw execution with the `RFDETRInference` adapter; use `RFDETRInference` for normal image prediction.

!!! warning "Match outputs by name, not by shape"

    RF-DETR allocates `num_classes + 1` logit slots. If `num_classes == 3`, that dimension is `4` — identical to the box tensor's last dimension (`4`, `cxcywh`). Disambiguating outputs by shape instead of by name (`"dets"` / `"labels"`) will silently swap boxes and logits at exactly `num_classes == 3`, producing garbage detections while every other `num_classes` value looks fine. Always match by name first.

!!! warning "Choose the background slot from the checkpoint layout"

    The tensor width does not identify the background slot, and the layout depends on how categories were mapped during training, not simply on whether the checkpoint is fine-tuned.

    - Use `background_class_id=-1` when the final slot is reserved. This is the usual layout for remapped custom datasets and active-first keypoint checkpoints.
    - Use `background_class_id=None` when the final slot is a foreground class. Native raw-ID datasets can use that slot even when their category IDs are contiguous and start at zero. In the official COCO checkpoint, the final slot is category 90.
    - Use `background_class_id=0` for legacy background-first keypoint checkpoints only when the resolved class ID map has no entry for slot 0. Keep slot 0 with `None` if it has an entry, including an explicitly empty name.

    The ONNX and TFLite `_run_inference` reference helpers expose this choice explicitly and default to `-1` for backward compatibility.

```python
import onnxruntime as ort
import numpy as np
import torchvision.transforms.functional as F
from PIL import Image, ImageOps

# Load the ONNX model
session = ort.InferenceSession("output/rfdetr-small.onnx")

# Prepare input image
input_height, input_width = session.get_inputs()[0].shape[2:4]
# Match predict() on file paths by turning EXIF-tagged photos upright.
image = ImageOps.exif_transpose(Image.open("image.jpg")).convert("RGB")
image_tensor = F.to_tensor(image)
image_tensor = F.resize(image_tensor, [input_height, input_width], antialias=False)

# Normalize
mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]
image_tensor = F.normalize(image_tensor, mean, std)

# Convert to NCHW format
image_array = image_tensor.unsqueeze(0).numpy()

# Run inference
outputs = session.run(None, {"input": image_array})

# Match outputs by name — do NOT assume positional order or infer role from shape.
output_names = [out.name for out in session.get_outputs()]
boxes_idx = next((i for i, name in enumerate(output_names) if "dets" in name), None)
logits_idx = next((i for i, name in enumerate(output_names) if "labels" in name), None)
if boxes_idx is None or logits_idx is None:
    raise ValueError(f"Could not find expected outputs 'dets'/'labels'. Available outputs: {output_names}")

boxes_cwh = outputs[boxes_idx][0]  # (num_queries, 4) normalized cxcywh
raw_logits = outputs[logits_idx][0]

# Keep all slots with None when the final slot is a class, as in official COCO.
# Use -1 for a reserved final slot, or 0 for legacy background-first keypoint
# checkpoints only when the resolved class ID map has no entry for slot 0.
background_class_id = None
class_slots = np.arange(raw_logits.shape[-1])
if background_class_id is None:
    logits = raw_logits
else:
    num_slots = raw_logits.shape[-1]
    if not -num_slots <= background_class_id < num_slots:
        raise ValueError(f"background_class_id must index one of {num_slots} exported class slots")
    background_class_id %= num_slots
    foreground_mask = class_slots != background_class_id
    logits = raw_logits[:, foreground_mask]
    class_slots = class_slots[foreground_mask]

# RF-DETR uses per-class sigmoid (multi-label), not softmax. This compact example keeps
# one top class per query; the reference decoders instead rank query/class pairs globally,
# so they can retain multiple above-threshold classes for one query.
scores_all = 1.0 / (1.0 + np.exp(-logits.clip(-88, 88)))
scores = scores_all.max(axis=-1)
class_ids = class_slots[scores_all.argmax(axis=-1)]

threshold = 0.5
keep = scores > threshold

# cxcywh (normalized) -> xyxy (pixel space)
# In FP16, the two corners of a narrow box can round to the same pixel.
cx, cy, bw, bh = boxes_cwh[keep].astype(np.float32).T
xyxy = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
xyxy *= np.array([image.width, image.height, image.width, image.height], dtype=np.float32)

boxes, labels, confidences = xyxy, class_ids[keep], scores[keep]
```

For a fuller reference implementation (name-based matching with a documented shape-based fallback), see `_run_inference` in [`src/rfdetr/export/_onnx/inference.py`](https://github.com/roboflow/rf-detr/blob/develop/src/rfdetr/export/_onnx/inference.py).

## Run in a browser with WebGPU

Export RF-DETR Small once in Python, then run detection on a photo in the browser with [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/ep-webgpu.html). The standard FP32 graph works without modification. The example loads the model and JPEG from the same server as the page, then runs inference locally in the browser.

Install `rfdetr[onnx]` and export the pretrained COCO weights. Use `verbose=False` to keep local source paths out of the graph's node descriptions.

```python
from rfdetr import RFDETRSmall

RFDETRSmall().export(format="onnx", verbose=False)
```

Save the [cookbook photo](https://media.roboflow.com/notebooks/examples/dog.jpeg) or your own JPEG as `output/image.jpg`, beside `rfdetr-small.onnx`. Save this page as `output/index.html`.

```html
<!DOCTYPE html>
<meta charset="utf-8"/>
<link href="data:," rel="icon"/>
<title>
 RF-DETR on WebGPU
</title>
<pre>Loading RF-DETR...</pre>
<script type="module">
 // For each output pixel, find its two neighbors and the weight of the second.
  function samples(source, target) {
    return Array.from({ length: target }, (_, index) => {
      const position = Math.max(0, (index + 0.5) * source / target - 0.5);
      const low = Math.floor(position);
      return [low, Math.min(low + 1, source - 1), position - low];
    });
  }

  function preprocess(image, shape) {
    const [, , height, width] = shape;
    const canvas = new OffscreenCanvas(image.width, image.height);
    const context = canvas.getContext("2d");
    context.drawImage(image, 0, 0);
    const rgba = context.getImageData(0, 0, image.width, image.height).data;
    const columns = samples(image.width, width);
    const rows = samples(image.height, height);
    const mean = [0.485, 0.456, 0.406];
    const std = [0.229, 0.224, 0.225];
    const pixels = new Float32Array(3 * height * width);
    let offset = 0;
    for (let channel = 0; channel < 3; channel++) {
      const pixel = (x, y) => rgba[4 * (y * image.width + x) + channel];
      for (const [top, bottom, dy] of rows) {
        for (const [left, right, dx] of columns) {
          const upper = pixel(left, top) * (1 - dx) + pixel(right, top) * dx;
          const lower = pixel(left, bottom) * (1 - dx) + pixel(right, bottom) * dx;
          const value = (upper * (1 - dy) + lower * dy) / 255;
          pixels[offset++] = (value - mean[channel]) / std[channel];
        }
      }
    }
    return pixels;
  }

  function decode({ dets, labels }, { width, height }) {
    const [, queries, classes] = labels.dims;
    const clip = value => Math.max(0, Math.min(1, value));
    const logits = labels.data;
    const hits = [];
    for (let index = 0; index < logits.length; index++) {
      const score = 1 / (1 + Math.exp(-logits[index]));
      if (score <= 0.5) continue;
      const start = 4 * Math.floor(index / classes);
      const [cx, cy, bw, bh] = dets.data.subarray(start, start + 4);
      const box = [
        clip(cx - bw / 2) * width, clip(cy - bh / 2) * height,
        clip(cx + bw / 2) * width, clip(cy + bh / 2) * height,
      ];
      hits.push({ classId: index % classes, score, box });
    }
    return hits.sort((a, b) => b.score - a.score).slice(0, queries);
  }

  const output = document.querySelector("pre");
  try {
    if (!(await navigator.gpu?.requestAdapter())) {
      throw new Error("WebGPU unavailable. Check your browser and use HTTPS or localhost.");
    }
    const ort = await import("./node_modules/onnxruntime-web/dist/ort.webgpu.min.mjs").catch(() => {
      throw new Error("Could not load ONNX Runtime Web. Run the npm install command from the guide, then reload.");
    });
    const image = new Image();
    image.src = "./image.jpg";
    await image.decode();
    const session = await ort.InferenceSession.create("./rfdetr-small.onnx", {
      executionProviders: ["webgpu"],
    });
    try {
      const shape = session.inputMetadata[0].shape;
      const input = new ort.Tensor("float32", preprocess(image, shape), shape);
      const detections = decode(await session.run({ input }), image);
      output.textContent = JSON.stringify(detections, null, 2);
    } finally {
      await session.release();
    }
  } catch (error) {
    output.textContent = error.message;
  }
</script>
```

From the directory containing `output/`, use npm to install the runtime next to the page, then serve that directory.

```bash
npm install --prefix output onnxruntime-web@1.31.1
python -m http.server 8000 --bind 127.0.0.1 --directory output
```

Open [http://localhost:8000/](http://localhost:8000/) in a WebGPU-enabled browser. On the sample photo, look for a dog (COCO category 18). Each detection gives the category ID, confidence and `[left, top, right, bottom]` box in original image pixels. An empty list means no score exceeded 0.5.

- The default Small **input** is a `[1, 3, 512, 512]` RGB float tensor. The example stretches the whole image with bilinear interpolation and no antialiasing, then applies the same channel normalization as the Python example. Resizing with `drawImage` alone can change the filter.
- The `labels` **output** holds one logit per query and class. The decoder applies sigmoid and ranks all pairs together, keeping up to 300 above the threshold. A query can contribute multiple classes. This decoder is for the pretrained COCO weights, which use sparse category IDs and keep all 91 slots, including category 90. If you adapt it to a checkpoint with a [background slot](#advanced-run-onnx-runtime-directly), exclude that slot before ranking and keep the original class IDs.
- For **deployment**, use HTTPS outside localhost. With a bundler, import `onnxruntime-web/webgpu` and serve the [matching runtime assets](https://onnxruntime.ai/docs/tutorials/web/deploy.html). For video, reuse one session across frames and release it when the stream ends.

### WebGPU measurements in Chrome

Each cell shows **FP32 / FP16** end-to-end latency in milliseconds. Compare the two precisions within a device. FP16 reduced latency on both Macs. FP32 had the lower median on the RTX 4070 Laptop.

| Model     |   M3 Air |      M2 Max | RTX 4070 Laptop |
| --------- | -------: | ----------: | --------------: |
| Nano      |  52 / 39 | 22.1 / 20.7 |     25.6 / 30.5 |
| Small     |  93 / 67 | 36.7 / 28.7 |     36.1 / 37.4 |
| Medium    | 120 / 85 | 45.9 / 34.0 |     41.7 / 45.4 |
| Seg Nano  |        — | 31.5 / 27.9 |     33.4 / 36.8 |
| Seg Small |        — | 39.8 / 31.4 |     38.3 / 41.3 |

Both tests used `onnxruntime-web` 1.31.1, WebGPU, batch 1 and the same decoded 720 × 1280 photo. Each of three fresh sessions ran 20 warm-ups and 100 timed calls. The table reports the median of the three session medians. Timing includes preprocessing, inference and output decoding (including person masks for Seg). It excludes the download, session startup and rendering. PyTorch versions were not recorded.

- [BarsamErshadi's M3 results](https://github.com/roboflow/rf-detr/issues/1024#issuecomment-6675503566) used a MacBook Air (8-core GPU) on battery, headless Chrome 157 and `rfdetr` at [3ef400cd](https://github.com/roboflow/rf-detr/commit/3ef400cd). Reported 2026-11-06 UTC. Run date not recorded.
- [c0d3ster's results](https://github.com/roboflow/rf-detr/issues/1024#issuecomment-7924345420) used a MacBook Pro (M2 Max, 38-core GPU) and a Windows 11 laptop (RTX 4070), both on AC power, Chrome 159 and `rfdetr` 1.13.2. Both [browser-vision-bench photo runs](https://github.com/c0d3ster/browser-vision-bench/tree/7e03ec54f9b3a48284232643a398c8e265408bfd/results) were on 2026-12-21 UTC.

On the cookbooks' 500-image COCO val2017 subset (seed 0), Small scored **56.51 box mAP@50:95** with both Python ONNX Runtime on CPU and WebGPU FP32 on the M3. Across Nano, Small and Medium, the other two machines matched the M3 within 0.3 points at each precision. Neither test measured mask mAP.

The **FP16** timings come from graphs converted with RF-DETR's private `_cast_onnx_to_fp16` helper, which uses `onnxconverter-common`. Those graphs require the WebGPU `shader-f16` feature. The FP32 example above does not require it.

In a [follow-up test on the RTX 4070 Laptop](https://github.com/c0d3ster/browser-vision-bench/pull/7), switching to ONNX Runtime's `onnxruntime.transformers.float16` converter changed box mAP by at most 0.07 points across all five models. WebGPU inference speed stayed within normal run-to-run variation.

!!! warning "Test sustained use on the target device"

    In the M3 test, Safari 26.3.1 ran Nano but WebKit terminated the page after 60–90 seconds for exceeding its memory limit.

    Test with your page's graphics running, too. In the [M2 Max video test](https://github.com/c0d3ster/browser-vision-bench/blob/7e03ec54f9b3a48284232643a398c8e265408bfd/results/2026-12-21-macbook-pro-16-m2-max-chrome159-video-test-fp16.json#L30-L34), a heavy WebGL scene used about 14 ms of GPU time per frame. With the scene running, estimated Seg Nano FP16 throughput fell from 31 to 6 results per second.

## Benchmark on COCO

`rfdetr.export.benchmark` scores an ONNX or TensorRT artifact on COCO val2017. Point `--coco_path` at a folder that holds `annotations/instances_val2017.json` and `val2017/`:

```bash
python -m rfdetr.export.benchmark output/rfdetr-small.onnx --coco_path /path/to/coco
```

- An ONNX run needs the ONNX Runtime CUDA execution provider. If it is unavailable or fails to activate, the benchmark raises `RuntimeError` before inference.
- Box scoring reads `num_select` from the metadata embedded in the ONNX file, or from the TensorRT companion file. Without either, it falls back to the output shape.
- The annotation file may be saved as UTF-8 with a byte order mark.

## INT8 Quantization

`quantization="int8"` writes a static INT8 model — 8-bit weights *and* activations — beside the FP32 graph it was derived from:

```python
from rfdetr import RFDETRSmall

model = RFDETRSmall()
model.export(format="onnx", quantization="int8", calibration_data="calibration_images/")
# output/rfdetr-small.onnx        (FP32, the source)
# output/rfdetr-small_int8.onnx   (INT8, ~3x smaller)
```

`calibration_data` is **required** and must be representative of your deployment domain. Static quantization reads activation ranges from that data; out-of-domain or synthetic images produce a model that loads, runs, and is quietly wrong.

Accepted forms are:

- a directory of images (preprocessed exactly as `predict()` does, capped by `max_images`)
- a `.npy` file of shape `(N, C, H, W)` already normalized
- an equivalent array

For four-channel models, pass a normalized `(N, 4, H, W)` array or `.npy` file. A directory also works for one, three and four channels, where a four-channel model needs images that store alpha; any other channel count needs an array. A few dozen to a few hundred images from your validation split is the normal choice.

Pass `int8_keep_mlp_float=True` to also keep GELU-fed weighted projections in float. This includes the second layer of backbone MLPs and can include projections in segmentation heads. GELU outputs can have outlier channels that determine the 8-bit step for the entire tensor. The option defaults to `False` and requires `quantization="int8"` for ONNX.

In the [CPU cookbook](../../cookbooks/export-cpu/) x86 run on `RFDETRSmall`, keeping these projections in float recovered half the accuracy loss and increased inference time by 19% over default INT8. This comparison covered only Small. Compare both settings on your own model and data.

```python
model.export(
    format="onnx",
    output_dir="output_mlp_float",
    quantization="int8",
    calibration_data="calibration_images/",
    int8_keep_mlp_float=True,
)
```

!!! warning "What gets quantized, and why it is not everything"

    Only `MatMul` and `Gemm` run in 8-bit. Attention-score and attention-value multiplies, the detection heads, normalization, softmax and the surrounding elementwise math stay in float, and those ops' *outputs* are not quantized either.

    This is not conservatism. Measured on a 500-image COCO val2017 subset, ONNX Runtime's default op coverage — which quantizes `LayerNormalization`, `Mul`, `Div`, `Reshape` and every shape op as well — costs **9.65 mAP on Nano and 12.14 on Small**.

    Restricting to the matrix multiplies brings most of that back (the current cost on Small is in the note below). It is also *faster*: the Q/DQ conversions around non-matmul ops cost more than the 8-bit kernels save, so quantizing less wins on both axes.

!!! note "Expect a measurable accuracy cost"

    In the [x86 CPU run](#on-an-x86-cpu) of the CPU cookbook, the default INT8 export of `RFDETRSmall` cost 0.8 mAP against its FP32 baseline (55.7 against 56.5 on a 500-image val2017 subset) and `int8_keep_mlp_float=True` cost 0.4 (56.1), for files 3.3 and 2.1 times smaller and 1.37 and 1.15 times faster inference at batch 1. That is a real trade, not a rounding error — **measure on your own data and task before deploying**.

Quantization runs on CPU via ONNX Runtime, which the `rfdetr[onnx]` extra already installs.

The latency and accuracy of both INT8 placements against the fp32 model on an x86 CPU are in [On an x86 CPU](#on-an-x86-cpu) below.

## Measured Latency

Every latency is the end-to-end `predict()` call (preprocessing, forward, postprocessing) through `RFDETRInference`, `RFDETRSmall`. `FPS` is images per second.

`mAP@50:95` is a seeded 500-image COCO val2017 subset, scored at batch 1 on the same artifact that was timed.

The PyTorch baseline of each machine is on the [export overview](index.md#pytorch-baseline).

### On an NVIDIA L4

Colab NVIDIA L4, `rfdetr` 1.12.0.dev0, CUDA execution provider, 20 warmup + 100 timed runs per row, from the [CUDA cookbook](../../cookbooks/export-cuda/). On this provider `RFDETRInference` prepares each batch on the GPU and hands it to ONNX Runtime through IO binding, so the input never returns to the host.

| Runtime | Precision | Batch | end2end [ms] | FPS [img/s] | mAP@50:95 [%] | Size [MB] |
| ------- | --------- | ----- | ------------ | ----------- | ------------- | --------- |
| CUDA EP | fp32      | 1     | 8.4          | 119.2       | 56.5          | 127.5     |
| CUDA EP | fp32      | 4     | 30.1         | 132.9       | —             | 127.5     |
| CUDA EP | fp32      | 8     | 66.4         | 120.5       | —             | 127.5     |

ONNX Runtime on CUDA scales little with batch: batch 8 is slower per image than batch 4 (120.5 against 132.9 img/s). The batch 4 and 8 latencies are batch size divided by the measured img/s, rounded to one decimal. On this GPU a [TensorRT engine](tensorrt.md#latency-across-nvidia-gpus) is the faster route.

### On an x86 CPU

Colab x86-64 host, AMD EPYC 7B12 with 4 physical cores (8 logical), Linux 6.6, `RFDETRSmall`, `rfdetr` 1.13.0.dev0 from the `develop` archive (commit not recorded), PyTorch version not recorded, ONNX Runtime 1.22.1, run on 2026-11-24, 15 warmup + 50 timed runs per row, from the [CPU cookbook](../../cookbooks/export-cpu/). The cookbook sets `num_threads=4` to match the physical core count without pinning threads to cores. The INT8 models were calibrated on 100 val2017 images held out of the scored subset and are batch 1 only.

| Runtime | Precision | Quantization          | Batch | end2end [ms]   | FPS [img/s] | mAP@50:95 [%] | Size [MB] |
| ------- | --------- | --------------------- | ----- | -------------- | ----------- | ------------- | --------- |
| CPU EP  | fp32      | —                     | 1     | 335.9 ± 26.5   | 3.0         | 56.5          | 127.5     |
| CPU EP  | fp32      | —                     | 4     | 1059.7 ± 106.8 | 3.8         | —             | 127.5     |
| CPU EP  | INT8      | static QDQ            | 1     | 245.9 ± 21.5   | 4.1         | 55.7          | 39.1      |
| CPU EP  | INT8      | static QDQ, MLP float | 1     | 292.7 ± 21.6   | 3.4         | 56.1          | 60.3      |

- `static QDQ` is the default INT8 export.
- `static QDQ, MLP float` is `int8_keep_mlp_float=True`.

In this run:

- The default INT8 export takes 73% of the fp32 time and costs 0.8 mAP. The precise placement takes 87% of it and costs 0.4 mAP, so on `RFDETRSmall` it gives back half of the accuracy loss for a 19% slower call than the default.
- The default INT8 export runs at the speed of the [OpenVINO fp32 IR](openvino.md#measured-latency-on-an-x86-cpu) (246.8 ms) on the same host, which keeps the full accuracy.
- `RFDETRInference`'s ONNX path took 335.9 ms against 314.8 ± 62.4 ms for the same model through `inference-models` on the same ONNX Runtime, a 7% gap inside that package's noise. An earlier run had measured a 39% gap that was never explained.

The [latency cookbook](../../cookbooks/measure-latency/) times ONNX Runtime FP32 and INT8 on a Colab x86 CPU (AMD EPYC 7B12, 8 logical cores, ONNX Runtime 1.32.0, `rfdetr` 1.13.0.dev0, or 1.13.0 for Atto, Femto and Pico) for every pretrained size, except INT8 for Atto, Femto and Pico, as the median of 200 images at batch 1, with the thread count set to the 8 logical cores through the `num_threads` runtime option.

The tables are on the Speed / Latency pages for [detection](../learn/speed/x86-cpu.md#detection), [segmentation](../learn/speed/x86-cpu.md#segmentation) and [keypoints](../learn/speed/x86-cpu.md#keypoints), next to PyTorch TorchScript and OpenVINO. In them:

- ONNX INT8 takes 64% to 80% of the ONNX FP32 time at every size it was timed for.
- ONNX INT8 is among the fastest of the six configurations for 10 of the 16 models (the three PE sizes have no INT8 configuration, and Nano, Seg Nano and Seg Small are faster in another configuration). ONNX FP32 is never among them: it is slower than PyTorch TorchScript FP32 at every size.
- ONNX compact, timed for Atto, Femto and Pico only, takes 75% to 78% of the ONNX FP32 time. It is tied for fastest with PyTorch TorchScript FP32 on Atto; on Femto and Pico OpenVINO is faster.
- No accuracy was scored for the latency cookbook's rows; the INT8 accuracy cost on `RFDETRSmall` is in the table above.

On Intel CPUs, [OpenVINO](openvino.md#measured-latency-on-an-x86-cpu) is also a measured route.

!!! note "Re-export Atto, Femto and Pico after upgrading to `rfdetr_plus` 1.3.1"

    `rfdetr_plus` 1.3.1 changes the graph that `model.export()` writes for these three models, to one that `rfdetr_plus` reports as faster on several runtimes.

    A file keeps the graph it was exported with, so export your ONNX files again, and rebuild the TensorRT engines and OpenVINO models made from them. Checkpoints do not change, and neither does `export_cpu_onnx()`. The Atto, Femto and Pico x86 CPU timings quoted on this page were measured with `rfdetr_plus` 1.3.1.

### Compact PE models on CPU

`export_cpu_onnx()` requires RF-DETR Plus 1.3 or newer. Run `pip install "rfdetr_plus[onnx]>=1.3,<2"` to export Atto, Femto or Pico with ONNX Runtime's CPU operators. Export a released detector or reload a fine-tuned checkpoint to retain its trained weights, class head and resolution.

```python
from rfdetr import RFDETRInference, from_checkpoint
from rfdetr_plus import RFDETRFemto

pretrained = RFDETRFemto(device="cpu")
pretrained.export_cpu_onnx("output/pretrained")

trained = from_checkpoint("checkpoint_best_total.pth", device="cpu")
artifact = trained.export_cpu_onnx("output/finetuned")
predictions = RFDETRInference(artifact, device="cpu").predict("image.jpg")
```

The compact ONNX file takes one normalized NCHW float image and returns normalized center-format boxes (`dets`) and class logits (`labels`). The prediction API handles preprocessing and postprocessing. Compare AP on your held-out images and latency on the deployment CPU against the standard FP32 export before choosing a format.

To enforce an 8 MB storage budget, pass `size_limit_bytes=8_000_000` to `export_cpu_onnx`. The complete uncompressed artifact must be strictly smaller. The released COCO checkpoints produced 7.13 MB for Atto, 11.77 MB for Femto and 13.10 MB for Pico in the [CPU export qualification](https://github.com/roboflow/rf-detr_plus/pull/83). A fine-tuned model can have a different artifact size.
