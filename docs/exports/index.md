---
description: Overview of exporting RF-DETR models to ONNX, TensorRT, TFLite, LiteRT, ExecuTorch, native CoreML, Apple Core AI and OpenVINO IR (FP32/FP16/INT8) for high-performance inference on GPUs, mobile, and edge devices.
---

# Exporting RF-DETR Models

!!! tip "Key Takeaways"

    - Export to ONNX for cross-platform inference with ONNX Runtime, OpenVINO, or TensorRT
    - Export to OpenVINO IR for optimized inference on CPU (x86, ARM), GPU (Intel integrated & discrete GPU) and AI accelerators (Intel NPU)
    - Export to TFLite (FP32, FP16, INT8) for mobile and edge deployment
    - Export to LiteRT (`.tflite`) straight from PyTorch with `litert-torch` — no ONNX or TensorFlow step
    - TensorRT conversion delivers the lowest latency on NVIDIA GPUs — 2.3 ms for Nano on a T4, TensorRT FP16, model only, batch 1 (the architecture headline on the [Benchmarks page](../learn/benchmarks.md); the end-to-end numbers below are a different measurement, see "Which latency number is this?")
    - INT8 quantization: dynamic-range for TFLite (no calibration data), static for ONNX, OpenVINO and TensorRT (calibration data required; see [TensorRT INT8](tensorrt.md#int8))
    - Custom input resolutions supported (must be divisible by `patch_size × num_windows`, which varies by model variant)
    - Export to ExecuTorch for on-device PyTorch inference (XNNPACK, CoreML, QNN, TensorRT)
    - Export directly to native CoreML (`.mlpackage`) for Xcode / Apple-platform deployment
    - Adding a format is an in-tree contribution — see [Exporter Blueprint](blueprint.md)
    - Per-format details are in the format guides below

RF-DETR supports exporting models to ONNX, TFLite, LiteRT, ExecuTorch, native CoreML, Apple Core AI and OpenVINO IR formats, enabling deployment across a wide range of inference frameworks, edge devices, and hardware accelerators.

The export docs are split into three pages:

- **Overview** (this page) — supported formats and measured performance per hardware.
- [Export Basics](basics.md) — installation, a first `model.export()` call, output files, and prediction with `RFDETRInference`.
- [Advanced Export](advanced.md) — the full parameter reference, custom resolution, backbone-only export, and how the export pipeline works.

For detailed installation, examples, and inference code per format, see the format guides:

- [ONNX Inference](onnx.md) — run an exported ONNX model with ONNX Runtime.
- [TensorRT](tensorrt.md) — build a `.trt` engine for NVIDIA GPUs, directly or from an existing ONNX file.
- [TFLite](tflite.md) — ONNX → TensorFlow → TFLite conversion for mobile and edge devices.
- [LiteRT](litert.md) — PyTorch → `.tflite` via `litert-torch`, no ONNX or TensorFlow step.
- [OpenVINO](openvino.md) — OpenVINO IR for Intel CPUs, GPUs, and NPUs.
- [ExecuTorch](executorch.md) — `.pte` binaries for XNNPACK, CoreML, QNN, and TensorRT backends.
- [Native CoreML](coreml.md) — `.mlpackage` export for Xcode / Apple platforms.
- [Core AI](coreai.md) — `.aimodel` export for iOS / iPadOS / macOS 27+.

## Measured Performance by Hardware

Which format is fastest depends on the hardware you deploy to. Four per-hardware cookbooks export every format for one class of device, run inference through `RFDETRInference`, and benchmark it against the PyTorch model on the same machine. This page keeps only numbers measured through `RFDETRInference` (and the `model.inference()` snapshot it builds); each format page holds its own per-configuration table.

All numbers are batch 1 unless stated, `RFDETRSmall`, end to end (preprocessing, forward, postprocessing), with `rfdetr` `develop` for the NVIDIA and x86 rows and `rfdetr` 1.13.1 for Apple. Compare *within* a row group, never across machines.

<!-- COPIES: the "NVIDIA L4" row repeats docs/exports/tensorrt.md, "Latency Across NVIDIA GPUs" (L4, Small, .trt INT8), and "Fastest route across NVIDIA GPUs" below uses the same source. Update them together. -->

| Hardware                             | Featured route         | Precision | end2end [ms] | FPS [img/s] | mAP@50:95 [%] | Full table                                                                           |
| ------------------------------------ | ---------------------- | --------- | ------------ | ----------- | ------------- | ------------------------------------------------------------------------------------ |
| NVIDIA L4                            | TensorRT `.trt` engine | int8      | 3.45         | 290         | —             | [TensorRT](tensorrt.md#latency-across-nvidia-gpus)                                   |
| Apple M4 Max (40-core GPU)           | CoreML `.mlpackage`    | fp32      | 11.0 / 11.7  | 90.6 / 85.4 | 56.5          | [CoreML](coreml.md#measured-latency-on-apple-silicon), [Baseline](#pytorch-baseline) |
| x86 CPU (Colab, 4 cores / 8 threads) | OpenVINO IR            | fp32      | 246.8 ± 17.3 | 4.1         | 56.5          | [OpenVINO](openvino.md#measured-latency-on-an-x86-cpu)                               |

- Warmup and timed runs differ per cookbook (GPU 20 + 100, CPU 15 + 50, Apple 5 + 30). The rows come from a Colab L4 host, a Colab x86 host and one Apple M4 Max (macOS 27.2.1). The Apple row shows the lowest observed batch-1 mean among the tested routes on 2026-12-09 UTC. The second run's median load of 9.1 exceeded the preset limit of 8. The 11.0 and 11.7 ms readings describe those two runs under different load conditions.
- On the x86 host (AMD EPYC 7B12) the standard deviation is 6 to 11% of the mean at batch 1. OpenVINO fp32 is the fastest full-accuracy route listed, ahead of eager PyTorch (329.0 ms) and TorchScript (318.5 ms) by more than three standard deviations. The default ONNX INT8 export is level with it (245.9 ms) at 0.8 mAP less.
- The Apple row is one size, `RFDETRSmall`. The Inference pages compare configurations for every pretrained size on the M4 Max over three runs of 500 images for [detection](../learn/inference/detection.md#fastest-configuration-on-apple-silicon), [segmentation](../learn/inference/segmentation.md#fastest-configuration-on-apple-silicon) and [keypoints](../learn/inference/keypoints.md#fastest-configuration-on-apple-silicon). For `RFDETRSmall` the fastest there is Core ML in fp16 with `device="cpu_and_gpu"` (9.63 ms). The export cookbook behind this row does not time that setting, only Core ML under the default compute units, and the two tables also differ in timing method.
- The NVIDIA L4 row is one size, `RFDETRSmall`, from the CUDA cookbook. Every pretrained size on the T4, L4, A100 and RTX PRO 6000 is timed as the median of 500 images, at batch 1 only and with a different TensorRT version, on the Inference pages for [detection](../learn/inference/detection.md#fastest-configuration-on-nvidia-gpus), [segmentation](../learn/inference/segmentation.md#fastest-configuration-on-nvidia-gpus) and [keypoints](../learn/inference/keypoints.md#fastest-configuration-on-nvidia-gpus); compare numbers only within one set.
- The x86 CPU row is one size, `RFDETRSmall`, from the CPU cookbook. Every pretrained size is timed as the median of 200 images, at batch 1 on a Colab AMD EPYC 7B12 with all 8 logical cores used by every runtime and a newer ONNX Runtime, on the Inference pages for [detection](../learn/inference/detection.md#fastest-configuration-on-an-x86-cpu), [segmentation](../learn/inference/segmentation.md#fastest-configuration-on-an-x86-cpu) and [keypoints](../learn/inference/keypoints.md#fastest-configuration-on-an-x86-cpu); compare numbers only within one set. For `RFDETRSmall` those tables have OpenVINO fp32 at 258.05 ms and ONNX INT8 at 259.15 ms, against 246.8 ms and 245.9 ms in the CPU cookbook.
- No mobile or edge CPU row is listed: the TFLite, LiteRT and ExecuTorch tables are pending a rerun with a pinned thread count.

### Fastest route across NVIDIA GPUs

<!-- COPIES: derived from the detection tables in docs/exports/tensorrt.md, "Latency Across NVIDIA GPUs". Update both together; the "NVIDIA L4" row of the table above is the same source (Small, .trt INT8). -->

Fastest measured route per GPU and size, with the winning route in brackets. Latency only, TensorRT 10.16.1.11. All routes are in [TensorRT](tensorrt.md#latency-across-nvidia-gpus).

Lowest latency, **batch 1**:

| GPU          | Nano        | Small       | Medium      | Large        |
| ------------ | ----------- | ----------- | ----------- | ------------ |
| T4           | 4.90 ms (I) | 5.89 ms (M) | 7.02 ms (I) | 10.22 ms (M) |
| L4           | 2.78 ms (C) | 3.45 ms (I) | 4.10 ms (I) | 4.72 ms (I)  |
| A100         | 3.16 ms (C) | 3.44 ms (F) | 3.80 ms (C) | 4.27 ms (C)  |
| RTX PRO 6000 | 1.37 ms (I) | 1.57 ms (I) | 1.73 ms (I) | 1.92 ms (I)  |

--8<-- "docs/snippets/latency-routes.md"

Highest throughput, **batch 8** (the winning route can differ, because a batch of 8 hides per-call overhead):

| GPU          | Nano           | Small          | Medium         | Large          |
| ------------ | -------------- | -------------- | -------------- | -------------- |
| T4           | 386 img/s (I)  | 223 img/s (I)  | 165 img/s (I)  | 99 img/s (M)   |
| L4           | 809 img/s (I)  | 516 img/s (I)  | 406 img/s (I)  | 272 img/s (I)  |
| A100         | 967 img/s (F)  | 783 img/s (F)  | 676 img/s (F)  | 563 img/s (I)  |
| RTX PRO 6000 | 2563 img/s (I) | 1916 img/s (I) | 1694 img/s (I) | 1362 img/s (I) |

--8<-- "docs/snippets/latency-routes.md"

### PyTorch Baseline

The PyTorch rows every cookbook measures, per machine. `predict()` is the eager model; `inference()` is the snapshot it returns (TorchScript, plus a CUDA graph on CUDA and inductor on the Mac GPU). `FPS` is images per second at each batch size, `—` where that batch was not run. `mAP@50:95` is a seeded 500-image `val2017` subset, scored at batch 1 on the artifact that was timed.

=== "NVIDIA L4"

    `RFDETRSmall`, TensorRT 10.16.1.11, one decoded RGB array per call, latency only (no accuracy scored).

    | Runtime                | Precision | b1 [ms] | b4 [ms] | b8 [ms] | FPS b1 | FPS b4 | FPS b8 |
    | ---------------------- | --------- | ------- | ------- | ------- | ------ | ------ | ------ |
    | inference() CUDA Graph | fp16      | 3.60    | 11.42   | 24.72   | 278    | 350    | 324    |
    | `.trt` engine          | fp16      | 3.57    | 9.36    | 18.53   | 280    | 427    | 432    |

    - `inference()` with fp16 and a CUDA graph is level with the `.trt` engine at batch 1, slower at batch 4 and 8, and keeps the native `predict()` API.

=== "Apple M4 Max"

    | Runtime                 | Precision | b1 [ms]     | mAP@50:95 [%] | FPS b1      | FPS b4 | FPS b8 |
    | ----------------------- | --------- | ----------- | ------------- | ----------- | ------ | ------ |
    | predict() eager         | fp32      | 20.9        | 56.5          | 47.8        | 82.0   | 97.2   |
    | inference() TorchScript | fp16      | 13.6        | 56.6          | 73.6        | 130.7  | 148.1  |
    | inference() inductor    | fp32      | 13.7        | 56.5          | 73.0        | 104.3  | 118.7  |
    | inference() inductor    | fp16      | 12.9 / 14.4 | 56.5          | 77.2 / 69.5 | 119.4  | 140.5  |

    - At batch 1 the two runs do not show which of the three `inference()` rows is fastest. At batch 4 and 8, TorchScript in fp16 was fastest in both.
    - Each value is the mean of two runs of the cookbook; `a / b` gives run 1 and run 2 where they differ by more than 5% of their mean. Run on an Apple M4 Max (16-core CPU, 40-core GPU) with macOS 27.2.1, `rfdetr` 1.13.1, PyTorch 2.15.0, coremltools 9.0, coreai-torch 0.4.3, ExecuTorch 1.5.1 and ONNX Runtime 1.22.1, on 2026-12-09 UTC. The first run's median one-minute load was 6.5. The second run reached 9.1, above the preset limit of 8, so the two-run summary describes observations under mixed load.

=== "x86 CPU (Colab)"

    | Runtime         | Precision | b1 [ms]      | mAP@50:95 [%] | FPS b1 | FPS b4 |
    | --------------- | --------- | ------------ | ------------- | ------ | ------ |
    | predict() eager | fp32      | 329.0 ± 18.3 | 56.5          | 3.0    | 3.3    |
    | inference() JIT | fp32      | 318.5 ± 19.8 | 56.5          | 3.1    | 3.4    |

`Memory [MB]` in the cookbooks is comparable only within one cookbook: the CUDA cookbook measures device memory, the others host resident memory (RSS). The subset is chosen for run time, so these are not the full-`val2017` numbers on the [Benchmarks page](../learn/benchmarks.md); set `FULL_VAL = True` in a cookbook to score all 5000 images. For static INT8 with `FULL_VAL = True`, edit the CPU or CUDA calibration cell to set `CALIBRATION_DIR` to your own held-out images in place of the assertion and the val2017 sampling code. The unmodified cell stops because all val2017 images are used for scoring.

!!! note "Which latency number is this?"

    RF-DETR latency appears on three pages, and they are three different measurements:

    - **Architecture headline** (T4, TensorRT FP16, model only, batch 1): compares architectures. See the [Benchmarks page](../learn/benchmarks.md).
    - **Deployed product** (L4, Roboflow Inference, scope not stated, batch 1): see [Roboflow's RF-DETR model page](https://docs.roboflow.com/models/supported-models/rf-detr).
    - **Export cookbooks** (this page and below): end-to-end timings, including host preprocessing and postprocessing, on one machine per cookbook. Their value is **ratios within one machine**. The INT8 figures on the [TensorRT page](tensorrt.md#results) are engine-only GPU time, a fourth scope.

    Never compare milliseconds across these without checking hardware, precision, batch size and scope. The two harnesses have not been run side by side, so treat them as unreconciled.

!!! warning "fp16 pays off only where the silicon implements it"

    - **GPU: large win.** TensorRT fp16 engines and PyTorch `inference(dtype=torch.float16)` on CUDA are the fast routes; see the [TensorRT latency tables](tensorrt.md#latency-across-nvidia-gpus).
    - **CPU: no measured win.** A CPU without native fp16 kernels computes in fp32, so fp16 saves disk and bandwidth, not arithmetic (OpenVINO fp16 268.1 ms against 246.8 ms fp32 on the Colab host, at half the size). INT8 changes CPU arithmetic but not consistently: in the CPU cookbook OpenVINO INT8 was no faster than its fp32 IR, and in the Inference page CPU tables for [detection](../learn/inference/detection.md#fastest-configuration-on-an-x86-cpu), [segmentation](../learn/inference/segmentation.md#fastest-configuration-on-an-x86-cpu) and [keypoints](../learn/inference/keypoints.md#fastest-configuration-on-an-x86-cpu) it takes 0.86 to 1.09 times the OpenVINO fp32 time depending on size, while ONNX INT8 takes 0.64 to 0.80 times the ONNX fp32 time where measured. See [OpenVINO](openvino.md#measured-latency-on-an-x86-cpu) and [ONNX](onnx.md#on-an-x86-cpu). The TFLite rows are pending a rerun (they ran at the interpreter's default thread count).
    - **Apple: runtime-dependent.** On the M4 Max with `RFDETRSmall`, CoreML fp16 was *slower* than its fp32 default (24.0 against 11.0 and 11.7 ms) at half the size, and ExecuTorch's CoreML backend (fp16 only) was level with CoreML fp16. Core AI fp16 took 12.8 and 15.7 ms in two runs against 14.4 ms in fp32, so neither precision came out ahead. Measure per runtime. See [CoreML](coreml.md#measured-latency-on-apple-silicon) and [ExecuTorch](executorch.md#measured-latency-on-apple-silicon).

## Per-Format Guides

The format guides listed above cover installation, export examples, output files, and inference code.

## Next Steps

After exporting your model, you may want to:

- [Deploy to Roboflow](../learn/deploy.md) for cloud-based inference and workflow integration
- Deploy TFLite and LiteRT `.tflite` models on mobile/edge devices with the LiteRT runtime
- Deploy ExecuTorch `.pte` models on mobile/edge devices with the ExecuTorch runtime
- Integrate with edge deployment frameworks like ONNX Runtime or OpenVINO
- Read the [Exporter Blueprint](blueprint.md) to add a new export format
- Browse the format guides above for per-format details
- Read the article [Train in PyTorch, Ship Where the Camera Is](https://aiadvances.org/train-in-pytorch-ship-where-the-camera-is-a-guide-to-rf-detr-export-formats-b41c9b9cb2c0) for how to choose a format from your deployment target and read a latency number
