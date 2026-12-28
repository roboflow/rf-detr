---
description: Export RF-DETR models to ExecuTorch (XNNPACK, CoreML, QNN, TensorRT) for on-device PyTorch inference.
---

# ExecuTorch Export

!!! warning "Experimental — Use with Caution"

    ExecuTorch export is **experimental**. The `executorch` package is under active development and its installation and API are subject to breaking changes between releases.

    **Known limitations:**

    - `dynamic_batch=True` is not supported: the runtime cannot resize RF-DETR's windowed-attention reshapes, so export one `.pte` per batch size instead.
    - The `"qnn"` backend requires a **source build** of ExecuTorch against the QAIRT SDK and cannot be installed via `pip`.
    - The `"tensorrt"` backend needs its own extra, `rfdetr[executorch-tensorrt]`, which needs a separate environment from `rfdetr[executorch]`: this project declares the two extras as conflicting.
    - CoreML export runs in fp16; confident top-level detections carry over but raw tensor values will differ from the PyTorch fp32 model, both as expected for fp16 computation and through the query-ranking effect described under [Native CoreML Export](coreml.md#neural-engine-compute-units-and-the-fallback-boundary).

ExecuTorch is PyTorch's on-device inference runtime. Unlike ONNX export, the model is exported directly via `torch.export` to a portable `.pte` binary — no intermediate ONNX conversion step is involved.

## Prerequisites

```bash
pip install "rfdetr[executorch]"
```

For `backend="tensorrt"`, install `rfdetr[executorch-tensorrt]` instead; see [TensorRT Backend](#tensorrt-backend-nvidia-gpu-fp32).

CI tests the `rfdetr[executorch]` extra on Linux with Python 3.11 and 3.13, and on macOS with Python 3.13. The macOS wheels for ExecuTorch 1.5.1 require Apple silicon (arm64) and macOS 14 or newer. ExecuTorch 1.5 also ships wheels for Windows, Linux aarch64 and Python 3.14, but RF-DETR export and prediction are not tested there, with 1.5 or with 1.6.

## XNNPACK Backend (Portable CPU, fp32)

The `"xnnpack"` backend targets CPUs on platforms supported by ExecuTorch and runs in fp32. It is the recommended, portable backend and requires only the standard `rfdetr[executorch]` wheel. `backend` has no default — it must always be passed explicitly for `format="executorch"`.

On this backend the export rewrites attention without a mask as two batched matrix multiplications and a softmax, and computes the query, key and value slices of the decoder's packed `in_proj_weight` at export time. XNNPACK then runs the encoder and decoder attention, which `F.scaled_dot_product_attention` and `nn.MultiheadAttention` otherwise split into portable kernels between many small XNNPACK partitions.

The outputs are the same to float32 rounding, and the median CPU latency is 33–54% lower (1.5–2.2x faster) in the measurements of the changelog entry for this change (ExecuTorch 1.5.1, 16 threads, Xeon and Apple M4 Max).

=== "Object Detection"

    ```python
    from rfdetr import RFDETRMedium

    model = RFDETRMedium(pretrain_weights="<path/to/checkpoint.pth>")

    model.export(format="executorch", backend="xnnpack")
    ```

=== "Image Segmentation"

    ```python
    from rfdetr import RFDETRSegMedium

    model = RFDETRSegMedium(pretrain_weights="<path/to/checkpoint.pth>")

    model.export(format="executorch", backend="xnnpack")
    ```

This produces `output/rfdetr-seg-medium_xnnpack.pte` — the file is named after the model variant plus the backend (`{variant}_{backend}.pte`, or `{variant}_qnn_{soc}.pte` for the SoC-locked `qnn` backend), not a generic `inference_model_{backend}.pte`. The backend is encoded because it determines which hardware/runtime can load the file. A custom `output_name` is the exception: it replaces the default name (directories and a known model extension are dropped, and `backbone_only=True` adds `-backbone`), with no backend or SoC suffix, so give each backend its own `output_name`, or the later export overwrites the earlier `.pte`.

## CoreML Backend (Apple Neural Engine, fp16)

!!! note "Not the same as native CoreML export"

    This is the ExecuTorch delegate — `format="executorch", backend="coreml"` — which produces a `.pte` file for the ExecuTorch runtime. It is distinct from `format="coreml"`, which produces a native `.mlpackage` directly (no ExecuTorch runtime involved); see [Native CoreML Export](coreml.md).

The `"coreml"` backend targets Apple devices (iPhone, iPad, Mac) and runs in fp16 on the Neural Engine. It requires `coremltools`. On macOS and Linux x86-64 below Python 3.14, `executorch` 1.5 and 1.6 (the versions `rfdetr[executorch]` allows) depend on `coremltools` 9.0, so the extra brings it; elsewhere, install it separately:

```bash
pip install coremltools
```

```python
from rfdetr import RFDETRMedium

model = RFDETRMedium(pretrain_weights="<path/to/checkpoint.pth>")

model.export(format="executorch", backend="coreml")
```

RF-DETR's graph lowers to a **single** CoreML delegate — no operator is left behind on ExecuTorch's portable CPU kernels — so the `.pte` carries one Core ML model, and the Neural Engine is reachable through it. The compute units are not baked in; the app that loads the `.pte` chooses them, exactly as for a native `.mlpackage`.

Measured on a pretrained `RFDETRNano` (Apple M3 Pro, macOS 27.0.1, COCO val2017, all 5000 images), this delegate scores 48.0 mAP, the same as eager PyTorch and as a native fp16 `.mlpackage`. Both are iOS 15 (specification 6) Core ML programs holding fp16 weights, so the resample ops stay off the Neural Engine in each.

The delegate does reach the Neural Engine, but its op split cannot be measured, because `MLComputePlan` needs an `.mlpackage` (see [Native CoreML Export](coreml.md#neural-engine-compute-units-and-the-fallback-boundary)).

!!! warning "Export older segmentation files again"

    A segmentation `.pte` exported with this backend by rfdetr 1.14.1 or earlier, at the default `mask_downsample_ratio`, places masks half a mask cell below and right of their objects on the Apple Neural Engine. Export it again with 1.14.2 or later.

!!! note

    CoreML export uses fp16 arithmetic. Top-level detections (bounding boxes and class labels) are correct, but raw tensor values will differ from the PyTorch fp32 baseline — at the fp16 precision level, and through the two-stage query ranking described under [Native CoreML Export](coreml.md#neural-engine-compute-units-and-the-fallback-boundary), which fp16 makes more likely to diverge rather than less. For how Core ML splits the model across the ANE, GPU and CPU, see [Neural Engine, compute units, and the fallback boundary](coreml.md#neural-engine-compute-units-and-the-fallback-boundary).

## QNN Backend (Qualcomm Snapdragon HTP, fp16)

The `"qnn"` backend targets the Qualcomm AI Engine (HTP) on Snapdragon SoCs and runs in fp16. It **requires a source build** of ExecuTorch against the QAIRT SDK and cannot be installed via `pip`.

```python
from rfdetr import RFDETRMedium

model = RFDETRMedium(pretrain_weights="<path/to/checkpoint.pth>")

model.export(format="executorch", backend="qnn", soc="SM8650")
```

The `soc` parameter is required for QNN and must be a `QcomChipset` name matching your target device. For example, `"SM8650"` targets the Snapdragon 8 Gen 3. This produces `output/rfdetr-medium_qnn_SM8650.pte` — the SoC is baked into the filename (not just the backend) since a QNN `.pte` is compiled ahead-of-time for one specific chip and will not run on another.

!!! warning

    QNN export is validated on-device but cannot be tested in CI (requires QAIRT SDK). Validate detections on your target Snapdragon device before deploying to production.

## TensorRT Backend (NVIDIA GPU, fp32)

The `"tensorrt"` backend targets NVIDIA GPUs. Torch-TensorRT builds a TensorRT engine from the `torch.export` graph and stores it in the `.pte`, so there is no ONNX step. For the models we checked (detection Nano to Large, segmentation Nano and the keypoint preview model), TensorRT converts every operator, so the program runs as one TensorRT engine. It takes and returns CPU tensors, like the other backends.

It needs its own extra, on Linux with Python 3.11 to 3.14.

- It is validated on Linux x86-64; aarch64 is untested.
- On aarch64 it needs glibc 2.39 or newer, because the Torch-TensorRT 2.15 wheels for that architecture are built for `manylinux_2_39`.
- It needs an NVIDIA Ampere or newer GPU (compute capability 8.0 or higher): TensorRT 11.4, which Torch-TensorRT 2.15 installs, builds attention with a layer that older GPUs such as the Tesla T4 reject, so `export()` refuses such a GPU before it runs the model.

The extra installs Torch-TensorRT and the ExecuTorch 1.6 release it was built with. `rfdetr[executorch]` also allows ExecuTorch 1.5, and this project declares the two extras as conflicting, so install them in separate environments. Use this environment for `backend="tensorrt"`; the other backends are tested with `rfdetr[executorch]`.

```bash
pip install "rfdetr[executorch-tensorrt]"
```

Export on a machine with an NVIDIA GPU:

```python
from rfdetr import RFDETRSmall

model = RFDETRSmall()

model.export(format="executorch", backend="tensorrt")
```

This produces `output/rfdetr-small_tensorrt.pte`. [`RFDETRInference`](#predict-with-rfdetrinference) loads it on the current CUDA device. Pass one of:

- `device="auto"` or `device="cuda"`.
- `device="cuda:N"`, only when `N` is the current CUDA device (any other index is refused, because the delegate takes no device argument).

To run on another GPU, restrict the visible GPUs with `CUDA_VISIBLE_DEVICES` before starting Python. To use the ExecuTorch runtime directly, import the TensorRT delegate first, because it ships outside the `executorch` wheel:

```python
import torch_tensorrt_executorch_runtime  # registers the TensorRT delegate
from executorch.runtime import Runtime

method = Runtime.get().load_program("output/rfdetr-small_tensorrt.pte").load_method("forward")
```

!!! note

    The engine inside the `.pte` is built for the GPU and the TensorRT release used at export. Unlike `format="tensorrt"`, this backend has no `trt_hardware_compatibility` or `trt_version_compatible` option, so export again for a different GPU or TensorRT release. The engine computes in fp32; TensorRT may use TF32 math on Ampere and newer GPUs.

## ExecuTorch Limitations

- **`dynamic_batch=True` is not supported.** The ExecuTorch runtime cannot resize RF-DETR's windowed-attention reshapes for a variable batch size. Export one `.pte` file per batch size instead (e.g. `batch_size=1` for single-image inference).
- **QNN requires a source build.** The QNN backend is not available via the pip wheel; see the ExecuTorch documentation for source-build instructions against the QAIRT SDK.
- **A TensorRT `.pte` is tied to its GPU.** Its engine runs only on GPUs and TensorRT releases compatible with the ones it was exported on.

## Measured Latency on a Laptop CPU

No latency table is published for this format yet. The earlier rows were measured before the cookbook pinned one thread count for every runtime, so they were not comparable across runtimes and have been removed pending a rerun of the [mobile cookbook](../../cookbooks/export-mobile/).

## Measured Latency on Apple Silicon

CoreML backend, `RFDETRSmall` on an Apple M4 Max, 5 warmup + 30 timed runs per row, from the [Apple cookbook](../../cookbooks/export-apple/). Every latency is the end-to-end `predict()` call through `RFDETRInference`; `FPS` is images per second at that batch size. `mAP@50:95` is a seeded 500-image COCO val2017 subset, scored on the same batch-1 artifact that was timed. The backend exports fp16 only.

| Backend | Precision | b1 latency [ms] | Size [MB] | mAP@50:95 [%] | FPS b1 | FPS b4 | FPS b8      |
| ------- | --------- | --------------- | --------- | ------------- | ------ | ------ | ----------- |
| CoreML  | fp16      | 23.4            | 58.2      | 56.5          | —      | 49.0   | 91.0 / 76.9 |

The batch 1 `FPS` is left out: the 42.5 img/s it showed cannot be the mean of two runs whose mean latency is 23.4 ms (`FPS` is 1000 divided by the mean latency, and a mean of two such rates cannot fall below the rate of their mean), and the rows were not rerun to find out which of the two was wrong. Each other value is the mean of two runs of the cookbook; `a / b` gives run 1 and run 2 where they differ by more than 5% of their mean. Run on an Apple M4 Max (16-core CPU, 40-core GPU) with macOS 27.2.1, `rfdetr` 1.13.1, PyTorch 2.15.0, coremltools 9.0, coreai-torch 0.4.3, ExecuTorch 1.5.1 and ONNX Runtime 1.22.1, on 2026-12-09 UTC.

The first run's median one-minute load was 6.5. The second run reached 9.1, above the preset limit of 8, so the two-run summary describes observations under mixed load.

At batch 1 it was within 3% of [native CoreML fp16](coreml.md#measured-latency-on-apple-silicon) (24.0 ms) in both runs, and about twice as slow as native CoreML fp32 (11.0 and 11.7 ms). At batch 8 it was faster than native CoreML fp16 (91.0 and 76.9 img/s against 56.9).

## Predict with RFDETRInference

```python
from rfdetr import RFDETRInference

model = RFDETRInference("output/rfdetr-medium_xnnpack.pte")
detections = model.predict("image.jpg", threshold=0.5)
```

This loads the `.pte` with ExecuTorch and returns the shared Supervision result types. See [Predict with RFDETRInference](basics.md#predict-with-rfdetrinference) for checkpoint inputs, metadata, and batch behavior.

## Advanced: Use the ExecuTorch runtime directly

!!! warning "torch/executorch ABI compatibility"

    Loading a `.pte` via `executorch.runtime` (below) requires a `torch` version whose ABI matches the `executorch` wheel you installed — `.pte` **export** itself does not need `executorch.runtime` and is unaffected. Each `executorch` release is compiled against one `torch` minor release:

    | `executorch` | `torch` it is compiled against |
    | ------------ | ------------------------------ |
    | 1.3          | 2.12                           |
    | 1.4          | 2.13                           |
    | 1.5          | 2.14                           |
    | 1.6          | 2.15                           |

    `pip install "rfdetr[executorch]"` allows `executorch` 1.5 or 1.6 with `torch` 2.14 or 2.15 (1.6 pins `torch==2.15.0`). RF-DETR validated 1.5.1 with both `torch` releases, so you do not need to downgrade from 2.15.

    Outside those two versions, a `torch` release newer than the wheel was built for can break `executorch.runtime` with an `undefined symbol` / `dlopen` error at import time, and `executorch` 1.5 next to `torch` 2.12 imports cleanly and then fails every `execute` call with `tensor does not have a device`. In both cases install the matching `torch`, for example `pip install "torch>=2.14,<2.16"` for `executorch` 1.5.

!!! warning "The input tensor must be contiguous"

    The ExecuTorch runtime reads the input buffer as contiguous NCHW and ignores tensor strides. Preprocessing steps that permute axes — `np.transpose`, `Tensor.permute`, torchvision's `ToImage` — return a strided view rather than a copy, and such a view is misread as a scrambled image. Nothing errors: the model runs without error and returns plausible-shaped output, but every detection's score collapses below threshold. Finish preprocessing with `np.ascontiguousarray(...)` (or `Tensor.contiguous()`) before calling `execute`.

```python
import torch
from executorch.runtime import Runtime
from PIL import Image, ImageOps
import torchvision.transforms.functional as F

# Load the exported .pte program
runtime = Runtime.get()
method = runtime.load_program("output/rfdetr-medium_xnnpack.pte").load_method("forward")

# Prepare input — the .pte expects the same NCHW, ImageNet-normalized input as the ONNX export
input_height, input_width = 576, 576
# Turn tagged photos upright as predict() does for file paths.
image = ImageOps.exif_transpose(Image.open("image.jpg")).convert("RGB")
image_tensor = F.to_tensor(image)
image_tensor = F.resize(image_tensor, [input_height, input_width], antialias=False)

mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]
image_tensor = F.normalize(image_tensor, mean, std)

image_array = image_tensor.unsqueeze(0).contiguous().numpy()  # add batch dimension: (1, 3, H, W)
input_tensor = torch.from_numpy(image_array).float()

# Run inference
outputs = method.execute([input_tensor])
boxes, labels = outputs[0], outputs[1]
```
