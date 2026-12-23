---
description: Overview of exporting RF-DETR models to ONNX, TensorRT, TFLite, LiteRT, ExecuTorch, native CoreML, Apple Core AI and OpenVINO IR (FP32/FP16/INT8) for high-performance inference on GPUs, mobile, and edge devices.
---

# Exporting RF-DETR Models

!!! tip "Key Takeaways"

    - Export to ONNX for cross-platform inference with ONNX Runtime, OpenVINO, or TensorRT
    - Export to OpenVINO IR for optimized inference on CPU (x86, ARM), GPU (Intel integrated & discrete GPU) and AI accelerators (Intel NPU)
    - Export to TFLite (FP32, FP16, INT8) for mobile and edge deployment
    - Export to LiteRT (`.tflite`) straight from PyTorch with `litert-torch` — no ONNX or TensorFlow step
    - TensorRT reaches 2.3 ms for Nano on a T4, TensorRT FP16, model only, batch 1 (the architecture headline on the [Benchmarks page](../learn/benchmarks.md)). End to end through `RFDETRInference` the gap to PyTorch is small: on an L4, Nano took 3.20 ms with PyTorch CUDA graph FP16 and 3.54 ms with a TensorRT FP16 engine replayed as a CUDA graph, see [Which Number Is Which](../learn/speed/index.md#which-number-is-which) and the [NVIDIA GPU tables](../learn/speed/nvidia-gpu.md#detection)
    - INT8 quantization: dynamic-range for TFLite (no calibration data), static for ONNX, OpenVINO and TensorRT (calibration data required; see [TensorRT INT8](tensorrt.md#int8))
    - Custom input resolutions supported (must be divisible by `patch_size × num_windows`, which varies by model variant)
    - Export to ExecuTorch for on-device PyTorch inference (XNNPACK, CoreML, QNN, TensorRT)
    - Export directly to native CoreML (`.mlpackage`) for Xcode / Apple-platform deployment
    - Adding a format is an in-tree contribution — see [Exporter Blueprint](blueprint.md)
    - Per-format details are in the format guides below

RF-DETR supports exporting models to ONNX, TFLite, LiteRT, ExecuTorch, native CoreML, Apple Core AI and OpenVINO IR formats, enabling deployment across a wide range of inference frameworks, edge devices, and hardware accelerators.

The export docs are split into three pages:

- **Overview** (this page) — supported formats and where the measured performance per hardware is.
- [Export Basics](basics.md) — installation, a first `model.export()` call, output files, and prediction with `RFDETRInference`.
- [Advanced Export](advanced.md) — the full parameter reference, custom resolution, backbone-only export, and how the export pipeline works.

For detailed installation, examples, and inference code per format, see the format guides:

- [ONNX Inference](onnx.md) — run an exported ONNX model in Python or [in the browser with WebGPU](onnx.md#run-in-a-browser-with-webgpu).
- [TensorRT](tensorrt.md) — build a `.trt` engine for NVIDIA GPUs, directly or from an existing ONNX file.
- [TFLite](tflite.md) — ONNX → TensorFlow → TFLite conversion for mobile and edge devices.
- [LiteRT](litert.md) — PyTorch → `.tflite` via `litert-torch`, no ONNX or TensorFlow step.
- [OpenVINO](openvino.md) — OpenVINO IR for Intel CPUs, GPUs, and NPUs.
- [ExecuTorch](executorch.md) — `.pte` binaries for XNNPACK, CoreML, QNN, and TensorRT backends.
- [Native CoreML](coreml.md) — `.mlpackage` export for Xcode / Apple platforms.
- [Core AI](coreai.md) — `.aimodel` export for iOS / iPadOS / macOS 27+.

## Measured Performance by Hardware

Which format is fastest depends on the hardware you deploy to. Two sets of measurements answer that, and they are not comparable with each other, so compare numbers only within one set:

- **Every pretrained size and configuration:** the [Speed / Latency](../learn/speed/index.md) pages for [NVIDIA GPUs](../learn/speed/nvidia-gpu.md), [Apple Silicon](../learn/speed/apple-silicon.md) and an [x86 CPU](../learn/speed/x86-cpu.md), from the latency cookbook. They list the fastest configuration of each size, including the TensorRT, ONNX Runtime, OpenVINO and CoreML routes.
- **Export options of one model:** the benchmark section of each format guide, from the export cookbooks, with its own warm-up, run counts and package versions: [TensorRT](tensorrt.md#latency-across-nvidia-gpus), [ONNX](onnx.md#on-an-x86-cpu), [OpenVINO](openvino.md#measured-latency-on-an-x86-cpu) and [CoreML](coreml.md#measured-latency-on-apple-silicon). The TFLite, LiteRT and ExecuTorch tables are pending a rerun with a pinned thread count, so no mobile or edge CPU numbers are listed.

Export cookbook latency numbers are end to end through `RFDETRInference` (preprocessing, forward, postprocessing), except where a table says otherwise, such as the engine-only TensorRT INT8 timings. The [PyTorch baseline](#pytorch-baseline) below lists the PyTorch rows every export cookbook measures on its machine.

### PyTorch Baseline

The PyTorch rows every cookbook measures, per machine:

- `predict()` is the eager model.
- `inference()` is the snapshot it returns (TorchScript, plus a CUDA graph on CUDA and inductor on the Mac GPU).

`FPS` is images per second at each batch size, `—` where that batch was not run. `mAP@50:95` is a seeded 500-image `val2017` subset, scored at batch 1 on the artifact that was timed.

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

`Memory [MB]` in the cookbooks is comparable only within one cookbook: the CUDA cookbook measures device memory, the others host resident memory (RSS).

The subset is chosen for run time, so these are not the full-`val2017` numbers on the [Benchmarks page](../learn/benchmarks.md); set `FULL_VAL = True` in a cookbook to score all 5000 images. For static INT8 with `FULL_VAL = True`, edit the CPU or CUDA calibration cell to set `CALIBRATION_DIR` to your own held-out images in place of the assertion and the val2017 sampling code. The unmodified cell stops because all val2017 images are used for scoring.

!!! note "Which latency number is this?"

    RF-DETR latency appears in several places, and they are different measurements: the Benchmarks page, the Speed / Latency pages, the export cookbooks on this page and the format guides, the engine-only TensorRT figures, and the deployed product. [Which Number Is Which](../learn/speed/index.md#which-number-is-which) says which is which. Never compare milliseconds across them without checking hardware, precision, batch size and scope.

!!! warning "fp16 pays off only where the silicon implements it"

    - **GPU: large win.** TensorRT fp16 engines and PyTorch `inference(dtype=torch.float16)` on CUDA are the fast routes; see the [TensorRT latency tables](tensorrt.md#latency-across-nvidia-gpus).

    - **CPU: no measured win.** A CPU without native fp16 kernels computes in fp32, so fp16 saves disk and bandwidth, not arithmetic (OpenVINO fp16 268.1 ms against 246.8 ms fp32 on the Colab host, at half the size). INT8 changes CPU arithmetic but not consistently: in the CPU cookbook OpenVINO INT8 was no faster than its fp32 IR, and in the Speed / Latency page CPU tables for [detection](../learn/speed/x86-cpu.md#detection), [segmentation](../learn/speed/x86-cpu.md#segmentation) and [keypoints](../learn/speed/x86-cpu.md#keypoints) it takes 0.86 to 1.09 times the OpenVINO fp32 time depending on size, while ONNX INT8 takes 0.64 to 0.80 times the ONNX fp32 time where measured. See [OpenVINO](openvino.md#measured-latency-on-an-x86-cpu) and [ONNX](onnx.md#on-an-x86-cpu). The TFLite rows are pending a rerun (they ran at the interpreter's default thread count).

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
