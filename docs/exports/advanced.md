---
description: Advanced RF-DETR export — full model.export() parameter reference, custom resolution, backbone-only export, and how the export pipeline works internally.
---

# Advanced Export

This page is the reference for every `model.export()` parameter, plus less common export options. New to exporting? Start with [Export Basics](basics.md).

## Export Parameters

The `export()` method accepts several parameters to customize the export process:

| Parameter                    | Default    | Description                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| ---------------------------- | ---------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `output_dir`                 | `"output"` | Directory where the exported model will be saved.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `format`                     | `"onnx"`   | Export format: `"onnx"`, `"tflite"`, `"tensorrt"` (alias: `"trt"`), `"executorch"`, `"openvino"`, `"coreml"`, `"coreai"` or `"litert"`, in any case.                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `quantization`               | `None`     | Quantization mode, per format. `format="tflite"`: `None`/`"fp32"`, `"fp16"`, or `"int8"` (dynamic-range). `format="onnx"` and `format="openvino"`: `None`/`"fp32"` or `"int8"` (static; requires `calibration_data`). `format="tensorrt"`: `None` (FP16/FP32 as `fp16` says) or `"int8"` (static INT8 calibrated on `calibration_data`; detection, segmentation and keypoint models, static batch, TensorRT 10+; see [TensorRT INT8](tensorrt.md#int8)); any other value raises `ValueError`. `format="litert"` accepts only `None`/`"fp32"` and raises `NotImplementedError` otherwise. |
| `calibration_data`           | `None`     | Image directory, `.npy` file path, NumPy array, or `None`. **Required** for static INT8 (`format="onnx"`, `format="openvino"`, `format="tensorrt"` with `quantization="int8"`), where activation ranges are read from it (images are preprocessed as `predict()` does; arrays are `(N, C, H, W)`, already normalized). A directory works only for 1- and 3-channel models; for another channel count, pass an array. `format="tensorrt"` raises `ValueError` for it without `"int8"`. Ignored for `format="tflite"`: passing it warns, since `.tflite` INT8 is dynamic-range.            |
| `max_images`                 | `100`      | Must be a positive integer for static INT8, regardless of `calibration_data` input type. Limits the number of images read from a directory in filename order.                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `int8_keep_mlp_float`        | `False`    | Keep GELU-fed weighted projections in float. For ONNX, `True` requires `quantization="int8"`. Other formats ignore this setting.                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `infer_dir`                  | `None`     | Optional path to a single image file for RGB models (`num_channels=3`). The file is decoded as RGB. Omit it to use a random example input.                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `backbone_only`              | `False`    | Export only the backbone feature extractor instead of the full model.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `opset_version`              | `17`       | ONNX opset version to use for export. Higher versions support more operations.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `verbose`                    | `True`     | Whether to print verbose export information.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `shape`                      | `None`     | Input shape as tuple `(height, width)`. Each dimension must be divisible by the selected model's block size (`patch_size * num_windows`). If not provided, uses the model's default resolution.                                                                                                                                                                                                                                                                                                                                                                                          |
| `batch_size`                 | `1`        | Batch size for the exported model: a positive integer (numpy integers work, `bool` does not); anything else raises `ValueError`. With `dynamic_batch=True` and `format="tensorrt"`, also the batch the engine's optimization profile is tuned for.                                                                                                                                                                                                                                                                                                                                       |
| `dynamic_batch`              | `False`    | If `True`, export with a dynamic batch dimension so the model accepts variable batch sizes at runtime. Supported for `format="onnx"` and `format="tensorrt"` (which then needs `max_batch_size`). OpenVINO has a dynamic batch by default. Pass `openvino_static_shape=True` for a fixed input. TFLite, ExecuTorch, CoreML, Core AI and LiteRT use fixed batches.                                                                                                                                                                                                                        |
| `patch_size`                 | `None`     | Backbone patch size override. Defaults to the value from `model_config.patch_size`. Must match the instantiated model's patch size when provided.                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `backend`                    | `None`     | Backend for ExecuTorch: `"xnnpack"` (CPU, fp32), `"coreml"` (Apple, fp16), `"qnn"` (Qualcomm HTP, fp16), or `"tensorrt"` (NVIDIA GPU, fp32). Required when `format="executorch"`.                                                                                                                                                                                                                                                                                                                                                                                                        |
| `soc`                        | `None`     | Target SoC chip identifier for the `"qnn"` backend (e.g. `"SM8650"` for Snapdragon 8 Gen 3). Required when `backend="qnn"`.                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `fp16`                       | `True`     | Build the TensorRT engine with FP16 precision (only used when `format="tensorrt"`). TensorRT 11+ removed the FP16 builder flag, so there the engine is built from an FP16-cast graph instead; engine inputs and outputs stay FP32 either way. On strongly typed TensorRT (11+), this graph cast requires `onnx`/`onnxconverter-common` — install `rfdetr[tensorrt]` for the complete set, or export raises `ImportError`. A lean/partial TensorRT < 11 wheel lacking the FP16 builder flag falls back to an FP32 engine with a warning instead. Pass `False` for an FP32 engine.         |
| `max_batch_size`             | `None`     | Largest batch a dynamic TensorRT engine accepts. Required when `format="tensorrt"` and `dynamic_batch=True`: the engine gets one optimization profile spanning batch `1 .. max_batch_size`, tuned for `batch_size`. Ignored for every other format.                                                                                                                                                                                                                                                                                                                                      |
| `trt_metadata`               | `False`    | Also write `<engine>.json` beside a `format="tensorrt"` engine: its input size and normalization, output names, batch profile, the precision actually built, the TensorRT version and GPU it was built on, and the engine file's size and SHA-256, for a consumer that does not import the model. See [TensorRT Export](tensorrt.md#engine-description-file). Ignored for every other format; `True` there emits a `UserWarning`.                                                                                                                                                        |
| `trt_hardware_compatibility` | `None`     | Ask TensorRT for an engine that other GPUs may run: `"ampere_plus"` (NVIDIA Ampere, compute capability 8.x, and newer; build on one of them) or `"same_compute_capability"` (GPUs with the building GPU's compute capability). `None` builds for the building GPU only. Not supported on Jetson or DriveOS. A level your TensorRT lacks raises `ValueError`. See [TensorRT Export](tensorrt.md#portable-engines). Only used when `format="tensorrt"`; a non-`None` value for any other format emits a `UserWarning`.                                                                     |
| `trt_version_compatible`     | `False`    | Ask TensorRT for an engine that other releases of the same TensorRT major version may load (it worked between 11.2 and 11.3). Needs TensorRT's lean runtime package, such as [`tensorrt-lean-cu13-libs`](https://pypi.org/project/tensorrt-lean-cu13-libs/); without it the export raises `ImportError`. A TensorRT 11 engine then needs `runtime_options={"engine_host_code_allowed": True}` when constructing `RFDETRInference`. See [TensorRT Export](tensorrt.md#portable-engines). Only used when `format="tensorrt"`; `True` for any other format emits a `UserWarning`.           |
| `trt_timing_cache`           | `None`     | File that keeps the kernel timings TensorRT measures while building an engine. A build loads it when it exists and writes the merged timings back, so rebuilding the same model at the same precision and batch profile, on the same GPU and TensorRT version, skips most of the search. A directory raises `ValueError` and an unwritable location `OSError`, before the engine is built. See [TensorRT Export](tensorrt.md#reuse-the-timing-cache). Only used when `format="tensorrt"`; a non-`None` value for any other format emits a `UserWarning`.                                 |
| `notes`                      | `None`     | Optional user-defined metadata (string, dict, list, or any JSON-serialisable value) to embed in the exported artifact, for a format that carries it; see [Read Embedded Notes](#read-embedded-notes) for where each format stores it. For a format that embeds it, a value JSON cannot encode raises before the model runs: `ValueError` for `NaN`/`Infinity` or a circular reference, `TypeError` for an arbitrary object.                                                                                                                                                              |
| `coreml_precision`           | `None`     | Compute precision for `format="coreml"`: `None`/`"float32"` (tight CPU parity with eager PyTorch) or `"float16"` (half the size, and the only precision the Apple Neural Engine runs, see [Native CoreML](coreml.md#neural-engine-compute-units-and-the-fallback-boundary)). Ignored for every other format.                                                                                                                                                                                                                                                                             |
| `coreml_neural_engine`       | `False`    | For `format="coreml"` with `coreml_precision="float16"`: export a graph that runs almost in full on the Apple Neural Engine. Faster with `CPU_AND_NE` or `ALL` compute units, slower on the CPU and the GPU. See [Native CoreML](coreml.md#neural-engine-export). Ignored for every other format.                                                                                                                                                                                                                                                                                        |
| `coreai_precision`           | `None`     | Compute precision for `format="coreai"`: `None`/`"float32"` (matches eager PyTorch on the GPU) or `"float16"` (half the size, and the precision Core AI runs on the Apple Neural Engine — at a measured accuracy cost, see [Core AI](coreai.md#precision-compute-units-and-latency)); a float16 keypoint model warns, since that asset aborts on the Neural Engine. Ignored for every other format.                                                                                                                                                                                      |
| `openvino_precision`         | `None`     | IR *storage* weight precision for `format="openvino"`: `None`/`"float16"` (OpenVINO's default FP16 weight compression) or `"float32"` (disables compression). Execution precision still depends on the compiled device — not guaranteed to match eager PyTorch on non-CPU devices. Ignored for every other format. Does not change the output filename.                                                                                                                                                                                                                                  |
| `openvino_static_shape`      | `False`    | For `format="openvino"`, fix all IR input dimensions to the export batch size and spatial resolution. The default allows variable batches at the traced resolution.                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `output_name`                | `None`     | Full filename override (without extension). Takes precedence over the model's variant name and suppresses the detail suffix (precision, backend, TensorRT portability) — see [Output Files](basics.md#output-files).                                                                                                                                                                                                                                                                                                                                                                     |

## Format Capabilities

What each format supports, as declared by its exporter. Parameters a format does not use are ignored, some with a warning and others silently; see [Export Parameters](#export-parameters). Examples that emit a warning include `notes` on OpenVINO and `calibration_data` on TFLite. Two settings can raise `NotImplementedError` before export.

- `dynamic_batch=True` raises for formats marked `no` below. OpenVINO is dynamic by default, so omit the keyword.
- `format="litert"` accepts only `quantization=None` or `"fp32"`. It rejects `"fp16"` and `"int8"`. Use `format="tflite"` for those modes.

| Format       | Extra                | `dynamic_batch`            | Embeds `notes` | Experimental |
| ------------ | -------------------- | -------------------------- | -------------- | ------------ |
| `onnx`       | `rfdetr[onnx]`       | yes                        | yes            | no           |
| `tensorrt`   | `rfdetr[tensorrt]`   | yes                        | yes            | no           |
| `tflite`     | `rfdetr[tflite]`     | no                         | yes            | yes          |
| `openvino`   | `rfdetr[openvino]`   | no (default IR is dynamic) | no             | no           |
| `executorch` | See note on backends | no                         | no             | yes          |
| `litert`     | `rfdetr[litert]`     | no                         | no             | yes          |
| `coreml`     | `rfdetr[coreml]`     | no                         | yes            | yes          |
| `coreai`     | `rfdetr[coreai]`     | no                         | yes            | yes          |

For ExecuTorch, the extra depends on the backend:

- `backend="tensorrt"`: install `rfdetr[executorch-tensorrt]` on Linux with Python 3.11 to 3.14.
- `backend="xnnpack"` and `backend="coreml"`: install `rfdetr[executorch]`. CoreML also needs `coremltools`, which the extra brings only on [some platforms](executorch.md#coreml-backend-apple-neural-engine-fp16).
- `backend="qnn"`: the `executorch` pip wheel does not include the QNN backend. Build ExecuTorch from source against the Qualcomm QNN SDK.

The two extras need separate environments.

For a format with a fixed batch, export one artifact per batch size.

## Precision by Format

Each format exposes precision through its own parameter; [Export Parameters](#export-parameters) above has the details.

| Format       | Parameter              | Values                                                                                           |
| ------------ | ---------------------- | ------------------------------------------------------------------------------------------------ |
| `tflite`     | `quantization`         | `None`/`"fp32"`, `"fp16"`, `"int8"` (dynamic-range)                                              |
| `onnx`       | `quantization`         | `None`/`"fp32"` or `"int8"` (static; needs `calibration_data`)                                   |
| `openvino`   | `quantization`         | `None`/`"fp32"` or `"int8"` (static via NNCF; needs `calibration_data`)                          |
| `litert`     | `quantization`         | `None`/`"fp32"` only                                                                             |
| `tensorrt`   | `fp16`, `quantization` | `fp16=True` (default) or `False`; `quantization=None` or `"int8"` (calibrated, with `fp16=True`) |
| `openvino`   | `openvino_precision`   | `None`/`"float16"` or `"float32"` (IR weight storage)                                            |
| `coreml`     | `coreml_precision`     | `None`/`"float32"` or `"float16"`                                                                |
| `coreai`     | `coreai_precision`     | `None`/`"float32"` or `"float16"`                                                                |
| `executorch` | `backend`              | `"xnnpack"` (fp32), `"coreml"` (fp16), `"qnn"` (fp16), `"tensorrt"` (fp32)                       |

Lower precision is not a portable speedup — see [fp16 pays off only where the silicon implements it](index.md#measured-performance-by-hardware).

## Read Embedded Notes

Pass `notes=` to attach your own metadata, such as a dataset version or training run. A string is stored as is and any other JSON-serialisable value as JSON, so read a non-string value back with `json.loads`. Where each format keeps it:

- `onnx`: the `rfdetr_notes` entry of the model's `metadata_props`.
- `coreml`: the `rfdetr_notes` key of the `.mlpackage`'s `user_defined_metadata`.
- `coreai`: the `rfdetr_notes` custom metadata field of the asset.
- `tflite`: the intermediate `.onnx` the conversion goes through, under `rfdetr_notes`, as for `onnx`; the `.tflite` file has no slot for it.
- `tensorrt`: the `notes` key of the description file written with `trt_metadata=True` (a `.trt` file has no slot), see [TensorRT Export](tensorrt.md#engine-description-file).

Formats not listed (`openvino`, `executorch`, `litert`) warn and drop `notes`. Reading it back from an ONNX file:

```python
import json

import onnx

from rfdetr import RFDETRSmall

model = RFDETRSmall()
model.export(notes={"dataset": "v3", "run": "2026-10-01"})

onnx_model = onnx.load("output/rfdetr-small.onnx")
notes = {prop.key: prop.value for prop in onnx_model.metadata_props}["rfdetr_notes"]
print(json.loads(notes))
```

A CoreML `.mlpackage` keeps it in `user_defined_metadata`, next to `rfdetr_version`. The example above stored a dict, so it is decoded with `json.loads`; a string needs no decoding:

```python
import json

import coremltools as ct

from rfdetr import RFDETRSmall

model = RFDETRSmall()
model.export(format="coreml", notes={"dataset": "v3", "run": "2026-10-01"})

metadata = ct.models.MLModel("output/rfdetr-small_fp32.mlpackage", skip_model_load=True).user_defined_metadata
print(json.loads(metadata["rfdetr_notes"]), metadata.get("rfdetr_version", "unknown"))
```

The RF-DETR version is recorded as `rfdetr_version` by the CoreML and Core AI exports and in the TensorRT description file (see [TensorRT Export](tensorrt.md#engine-description-file)); the ONNX and TFLite exports do not record it.

## Advanced Export Examples

### Export with Custom Output Directory

```python
from rfdetr import RFDETRSmall

model = RFDETRSmall(pretrain_weights="<path/to/checkpoint.pth>")

model.export(output_dir="exports/my_model")
```

### Export with Custom Resolution

Export the model with a specific input resolution. For example, `RFDETRSmall` expects dimensions divisible by `32` (`patch_size=16`, `num_windows=2`):

```python
from rfdetr import RFDETRSmall

model = RFDETRSmall(pretrain_weights="<path/to/checkpoint.pth>")

model.export(shape=(608, 608))
```

### Export Backbone Only

Export only the backbone feature extractor for use in custom pipelines:

```python
from rfdetr import RFDETRSmall

model = RFDETRSmall(pretrain_weights="<path/to/checkpoint.pth>")

model.export(backbone_only=True)
```

The backbone export contains the encoder and its feature projector, without the detection decoder or prediction heads. ONNX outputs are feature maps in NCHW layout, ordered by `projector_scale`: `features` for the first level, followed by `features_1`, `features_2`, and so on when more levels are configured. Backbones with a second projector also return its levels as `cross_attn_features`, `cross_attn_features_1`, and so on, after the primary levels. These outputs are feature maps, not decoded boxes, masks, or keypoint coordinates.

## How Export Works

Every format is written by an `Exporter` class built from that format's own configuration, and `model.export()` is a facade over them: it resolves the format to an exporter, narrows this method's union-of-every-format signature down to the settings that format actually reads, prepares one format-independent `ExportGraph`, and hands the graph to the exporter. `RFDETR.export()`'s signature and return value are the supported surface; the classes behind it are internal.

![Schematic. A trained model goes through export() into one or more artifacts in a chosen format (ONNX, TensorRT, OpenVINO, TFLite, CoreML and more) with inference metadata when available. OpenVINO writes an .xml graph and .bin weights. TFLite writes FP32 and FP16 models. Below, prediction with the trained model sits beside prediction with an exported artifact. The native path loads and runs the model in PyTorch. The exported path uses its format runtime and adapter. Both use the same preprocessing and postprocessing. Detection and segmentation return Detections, and keypoint prediction returns KeyPoints.](../assets/export-pipeline.svg){ loading=lazy }

If you want to add a format, or you are reading the export code, see [Exporter Blueprint](blueprint.md) for the contract each format implements and the steps a new one takes.
