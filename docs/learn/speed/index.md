---
description: How the RF-DETR latency tables were measured. End-to-end batch-1 timing on Apple Silicon, NVIDIA GPUs and an x86 CPU, how ties are marked, the hardware, configurations and package versions of each run, and what the numbers do not say about accuracy.
---

# RF-DETR Speed / Latency

How fast RF-DETR runs on real hardware, for every pretrained detection, segmentation and keypoint size. The tables come from the [latency cookbook](../../cookbooks/measure-latency/):

- One run per NVIDIA GPU, with a second run of Atto, Femto and Pico.
- Two sessions on the CPU host (Atto, Femto and Pico timed apart from the other sizes).
- Three runs on Apple Silicon.

Pick your hardware for the tables; this page states what is timed, how the tables mark ties, which number answers which question and what the numbers do not say about accuracy.

## NVIDIA GPUs

A T4, an L4, an A100 and an RTX PRO 6000, with PyTorch CUDA graph and TensorRT FP16 and INT8 engines. [Open the NVIDIA GPU tables](nvidia-gpu.md).

## Apple Silicon

An Apple M4 Max, with PyTorch inductor and TorchScript and CoreML. [Open the Apple Silicon tables](apple-silicon.md).

## x86 CPU

A Colab AMD EPYC 7B12 host, with PyTorch TorchScript, ONNX Runtime and OpenVINO. [Open the x86 CPU tables](x86-cpu.md).

## Reading the Tables

- **Cells:** each cell is the median latency in milliseconds, with the 95th percentile of the same calls in brackets. Lower is better. On Apple Silicon each cell is the median of the three run medians, with the median of the three 95th percentiles.
- **Bold:** the fastest median of each row and every median within 5% of it. On Apple Silicon, a configuration must stay within 5% of the fastest in each of the three runs.
- **Ties:** several bold cells in a row are tied. A gap under 5% to the fastest configuration counts as noise, so these numbers cannot say which of the tied configurations is faster. Choose among them by accuracy and tooling. Each NVIDIA GPU and each CPU session was measured once, so their own run-to-run spread is not known. On the M4 Max it is often wider than 5%, see [Apple Silicon](apple-silicon.md#configurations-and-runs).

## What Is Timed

The cookbook times one end-to-end `RFDETRInference.predict` call per image, including preprocessing, the forward pass and postprocessing. It decodes the images before timing and passes `include_source_image=False` to skip the default source-image copy. Each call processes one image, even though the OpenVINO IR accepts variable batch sizes.

- The Apple Silicon and NVIDIA runs each used 500 distinct COCO val2017 images.
- The slower CPU run used 200.

The reported runs used 50 warm-up calls, the cookbook default.

## Which Number Is Which

RF-DETR latency appears in several places, and they are different measurements. Check hardware, precision, batch size and scope before you compare milliseconds across them.

- **These pages:** end-to-end `RFDETRInference.predict` calls at batch 1 for every pretrained size, as the median of 500 images (200 on the CPU), with preprocessing and postprocessing included. On Apple Silicon, the median of the three run medians.
- **[Benchmarks page](../benchmarks.md):** the architecture headline, measured by SAB on an NVIDIA T4 with TensorRT 10.4 and CUDA 12.4 in FP16 at batch 1, with a 200 ms buffer between forward passes. It compares architectures and is a different harness from these pages.
- **Export format pages:** per-format benchmarks from the export cookbooks, with their own warm-up, run counts and package versions, for example the [TensorRT](../../exports/tensorrt.md#latency-across-nvidia-gpus), [CoreML](../../exports/coreml.md#measured-latency-on-apple-silicon), [ONNX](../../exports/onnx.md#on-an-x86-cpu) and [OpenVINO](../../exports/openvino.md#measured-latency-on-an-x86-cpu) pages. Their value is the ratios within one machine.
- **TensorRT INT8 results:** the INT8 figures in the [Results section of the TensorRT page](../../exports/tensorrt.md#results) are engine-only GPU time, a different scope again.
- **Deployed product:** L4, Roboflow Inference, scope not stated, batch 1; see [Roboflow's RF-DETR model page](https://docs.roboflow.com/models/supported-models/rf-detr).

Compare numbers only within one set. The harnesses have not been run side by side, so treat them as unreconciled.

## FP16 and INT8 Can Lower Accuracy

Most of the fastest configurations run in FP16 or INT8. What is known about their accuracy:

- **TensorRT engines:** the FP16 and INT8 AP in the Pre-trained Checkpoints tables of the [detection](../inference/detection.md#pre-trained-checkpoints), [segmentation](../inference/segmentation.md#pre-trained-checkpoints) and [keypoints](../inference/keypoints.md#pre-trained-checkpoints) pages was scored on TensorRT engines, where FP16 stays within 0.1 AP of FP32 for every size and INT8 costs 0.2 to 0.9 AP for the sizes timed in INT8, so read the INT8 column before you choose an INT8 engine.
- **CoreML FP16 on an Apple M4 Max:** with the default compute units it lost 0.6 AP on Atto and 0.1 AP on Femto against PyTorch FP32, while Pico, and all three sizes with `device="cpu_and_gpu"`, stayed within 0.02 AP (see the [CoreML export page](../../exports/coreml.md)).
- **Not scored:** PyTorch CUDA graph FP16, PyTorch FP16 on Apple Silicon, and CoreML FP16 of the other sizes in these tables on the M4 Max, so check the accuracy on your own data before you rely on one of those configurations.

On the CPU, ONNX INT8 is among the fastest configurations for 10 of the 16 models, but the latency runs did not measure AP. The cookbook skips static ONNX and OpenVINO INT8 for Atto, Femto and Pico because those configurations have no accuracy scores. TensorRT INT8 was timed separately on NVIDIA GPUs. Nano, Seg Nano and Seg Small are faster in another configuration.

The ONNX compact export of Atto, Femto and Pico was scored with `rfdetr_plus` 1.3.0 on all 5000 val2017 images: 30.35, 37.45 and 41.45 AP, 0.32, 0.16 and 0.21 below PyTorch FP32 on the same CPU. The [ONNX page](../../exports/onnx.md#compact-pe-models-on-cpu) describes this export. These scores cover COCO only, so check its accuracy on your own data before you choose it.

## Reproducing a Number

The cookbook writes RF-DETR, RF-DETR Plus, PyTorch and selected runtime package versions into every result row. The cookbook installs the extras for its hardware, plus `pandas`:

- `plus,coreml`
- `plus,tensorrt`
- `plus,onnx,openvino`

The CPU run also installs `nncf`, `psutil` and `rfdetr_plus[onnx]>=1.3,<2`. The tables include the Plus models Atto, Femto, Pico, XLarge and 2XLarge, which the notebook times only after you set `ACCEPT_PLATFORM_MODEL_LICENSE = True`, accepting the [PML 1.0](https://github.com/roboflow/rf-detr_plus/blob/main/LICENSE) terms.

Where the Package Versions table of the hardware page names a commit, install `rfdetr` from that source commit, not from the release with the same version number. In particular, release 1.13.0 lacks the FP16 Core ML fix that the Apple Silicon runs used (released in 1.13.1), so with `rfdetr_plus` 1.3.1 its FP16 Core ML exports of Femto and Pico fail under the default compute units; `device="cpu_and_gpu"` still loads them. The first NVIDIA run recorded no commit, so its exact source cannot be installed again.

To reproduce a number, pin the packages in the Package Versions table of the hardware page in a fresh environment and skip the notebook's upgrade cell after installing them. Use a distinct results path for each repetition so a matching row from an earlier run cannot skip timing.
