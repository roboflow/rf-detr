---
description: Frequently asked questions about RF-DETR — object count limits, model selection, class configuration, input resolution, batch size, export formats, and evaluation.
---

# Frequently Asked Questions

Answers to questions and common problems that come up often in [GitHub issues](https://github.com/roboflow/rf-detr/issues).

## How many objects can RF-DETR detect in one image?

By default up to `num_queries` distinct objects — 300 for Nano, Small, Medium, and Large. To go higher, raise both `num_queries` and `num_select` when you build the model:

```python
from rfdetr import RFDETRSmall

model = RFDETRSmall(num_queries=600, num_select=600)
```

- `num_queries` — decoder object slots; the hard cap on distinct objects.
- `num_select` — predictions kept by post-processing. It must track `num_queries`, otherwise the output is capped at the lower value. Raising `num_select` alone returns duplicate boxes (same object, different label), not new objects.

Raising `num_queries` above a variant's default keeps the pretrained queries and adds new ones, and RF-DETR warns that the new slots start untrained. **Fine-tune after raising `num_queries`.** If RF-DETR cannot infer the checkpoint's query layout, it rejects custom settings that change the total number of query rows (`num_queries * group_detr`). More queries also cost more compute (decoder attention scales with the square of the query count), so keep the default unless your scenes really are that crowded.

## Which model size should I use?

Pick by the accuracy/latency trade-off in the [pre-trained checkpoints table](learn/inference/detection.md#pre-trained-checkpoints): `RFDETRAtto` through `RFDETR2XLarge`. `RFDETRSmall` is a good default. The older `RFDETRBase` is legacy — use `RFDETRSmall` instead.

- Nano to Large are Apache 2.0 and commercially usable out of the box.
- Atto, Femto, Pico, XLarge and 2XLarge need `rfdetr[plus]` (Atto, Femto and Pico need `rfdetr_plus>=1.2.0`) and use PML 1.0 (commercial use included on Roboflow; commercial self-hosting requires the Enterprise add-on).

See [licensing](#can-i-use-rf-detr-in-a-commercial-product).

## Can I use RF-DETR in a commercial product?

Yes.

--8<-- "docs/snippets/license-rfdetr.md"

Coming from YOLO? The license terms differ:

--8<-- "docs/snippets/license-yolo-note.md"

## Do I need to set `num_classes` when fine-tuning or loading a checkpoint?

No. `RFDETR.from_checkpoint(...)` infers `num_classes` from the checkpoint's classification head shape, and `RFDETR.train()` infers it from your dataset's annotations (`rfdetr fit` does not read it from the dataset, so set `num_classes` there yourself). For detection and segmentation with `dataset_file="coco"`, and for detection with `"o365"`, the count is the [highest category ID, not the number of categories](learn/train/dataset-formats.md#class-count-with-dataset_filecoco-or-o365). Keypoint training counts label slots instead: one per category in the training annotation file, or per class name in a YOLO pose `data.yaml`, and in a new run never fewer than the length of the model's `num_keypoints_per_class`. A resumed `"coco"` or `"o365"` run with `num_classes` unset keeps the head of its checkpoint when that head covers every dataset class. Pass an explicit `num_classes=N` only when you need to pin it.

## Can I keep the COCO classes while training on my own classes?

No. Fine-tuning on a custom dataset retrains the classification head for that dataset's classes; the pretrained COCO classes are not retained. To detect both your classes and some COCO classes, include those COCO classes in your training data.

## How do I load my own weights or a checkpoint from a specific path?

Pass `pretrain_weights=` when you build any model — it accepts a fine-tuned checkpoint, a pretrained backbone, or one of the published names:

```python
from rfdetr import RFDETRSmall

# A checkpoint anywhere on disk (absolute or relative path)
model = RFDETRSmall(pretrain_weights="/data/runs/exp1/checkpoint_best_total.pth")

# A published checkpoint by name — downloaded into the cache dir if missing
model = RFDETRSmall(pretrain_weights="rf-detr-small.pth")
```

Resolution rules:

- **Bare filename** (no directory, e.g. `rf-detr-small.pth`) → resolved to the model cache directory (see below) and downloaded there if not already present.
- **Path with a directory** (e.g. `./my.pth`, `/abs/my.pth`, `~/models/my.pth`) → used as-is.
- **`None`** → skip the RF-DETR checkpoint. Most models start with random weights. Compatible DINOv2 configurations with a patch size of 14, such as the deprecated RF-DETR Base, load backbone weights from the Hugging Face Hub and require `pip install huggingface_hub safetensors`.

## Where does RF-DETR store downloaded weights, and how do I change it?

Published checkpoints follow the [XDG Base Directory Specification](https://specifications.freedesktop.org/basedir/latest/). RF-DETR picks the cache directory with the first rule that applies:

1. `RF_HOME`, when set and not empty, is used as the exact directory.
2. `ROBOFLOW_HOME` (an alias of `RF_HOME`), when set and not empty, is used as the exact directory.
3. Otherwise the cache is `$XDG_CACHE_HOME/roboflow/models` when `XDG_CACHE_HOME` is an absolute path as written, or `~/.cache/roboflow/models` when it is unset, empty or relative. Bash expands `XDG_CACHE_HOME=~/cache` to an absolute path. If you quote the value (`XDG_CACHE_HOME='~/cache'`), RF-DETR receives a literal `~` and ignores the relative path.
4. Exception to rule 3: when `~/.roboflow/models` already exists, RF-DETR keeps using it for as long as the directory from rule 3 does not exist, so existing checkpoints are not downloaded again. Once the new directory exists, even if it is empty, RF-DETR ignores `~/.roboflow/models`. Copy any checkpoints you need to the new directory and verify the copies before removing the old directory.

Override the exact model cache directory for all models by setting `RF_HOME` (canonical) or its alias `ROBOFLOW_HOME`:

```bash
export RF_HOME=/mnt/shared/models
# or, equivalently, use the alias instead:
export ROBOFLOW_HOME=/mnt/shared/models
```

If both are set, `RF_HOME` wins, and both take precedence over `XDG_CACHE_HOME` and the legacy directory. This only affects where **bare-filename** weights are cached; an explicit path in `pretrain_weights=` is always honored as given.

Published checkpoints download from `https://repo.roboflow.com/rfdetr`. On a network that only allows listed hosts, allow `repo.roboflow.com`, or copy the files into the cache directory ahead of time: a cached file whose MD5 matches is never downloaded again.

## What input resolutions are allowed?

`resolution` is a positive integer, or a `(height, width)` pair of positive integers, divisible by `patch_size × num_windows` for the selected variant (for example, Nano to Large detection checkpoints use a block size of 32). A non-divisible value raises `ValueError` indicating the required divisor.

- An integer gives a square input, and each variant ships a sensible default resolution.
- A `(height, width)` pair with unequal sides gives a non-square input, such as `resolution=(384, 672)`. Both sides must be divisible by the block size. A pair with equal sides is stored as an integer: `resolution=(384, 384)` becomes `384`.

The Plus models (Atto, Femto, Pico, XLarge, and 2XLarge) accept only an integer for now; see [Non-square resolution](learn/train/training-parameters.md#non-square-resolution).

## Does my effective batch size have to be 16?

No. 16 is a reasonable nominal target, not a requirement. The nominal effective batch is `batch_size × grad_accum_steps × num_gpus`.

Note that the defaults no longer produce 16: `grad_accum_steps` defaults to `1` (it was `4` in earlier versions), so `batch_size=4` alone gives a nominal effective batch of 4. If you were relying on the old defaults and want the previous behavior, set `grad_accum_steps=4` explicitly.

## Should I raise `batch_size` or `grad_accum_steps`?

Raise `batch_size` first, and only reach for `grad_accum_steps` when memory stops you.

Both increase the nominal effective batch, but they are not equivalent in cost or necessarily in optimization behavior. If hardware memory prevents the physical batch from reaching your target, increase `grad_accum_steps` to recover the nominal optimizer-step window. Gradient accumulation splits that window across smaller forward/backward passes, changes microbatch cadence, and a small physical batch tends to leave the GPU under-occupied.

On one L4 training `rfdetr-small`, `batch_size=16, grad_accum_steps=1` ran about 27% faster per epoch than `batch_size=4, grad_accum_steps=4` at the same nominal effective batch of 16, with mAP equal within run-to-run noise. That is a single GPU and a single dataset, so take the direction rather than the exact number.

So:

- Use `batch_size="auto"` on CUDA when the model, task, resolution, or available memory makes manual sizing uncertain.
- On CPU or MPS, use a concrete integer batch size.
- If you set it manually, increase the physical batch conservatively and use `grad_accum_steps` only when memory requires it.

Keeping `batch_size × grad_accum_steps` constant preserves only the nominal effective-batch target; it does not guarantee the same optimization trajectory, even though the nominal images-per-optimizer-update target is unchanged. See [Training Parameters](learn/train/training-parameters.md).

## Does FP8 training work on Apple MPS, and do I need the CUDA extra?

FP8 training uses NVIDIA Transformer Engine and requires supported NVIDIA CUDA hardware. It does not run on Apple MPS.

- The `cuda` extra adds the PyTorch extension on Linux x86-64.
- `rfdetr[train]` is the only extra that ordinary CUDA and MPS training need.

FP8 remains opt-in through `amp_dtype="fp8"`.

See [Advanced FP8 setup](learn/train/advanced.md#fp8-training-on-nvidia-cuda) for installation, CUDA-major compatibility, and fixes for empty-metapackage, skipped-layer, and EMA extra-state messages.

## What export formats are supported?

| Format                                                    | Extra to install                                                                         |
| --------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| ONNX                                                      | `rfdetr[onnx]`                                                                           |
| TFLite (FP32/FP16/INT8)                                   | `rfdetr[tflite]`                                                                         |
| LiteRT (`.tflite` straight from PyTorch via litert-torch) | `rfdetr[litert]`                                                                         |
| TensorRT (`.trt`)                                         | `rfdetr[tensorrt]`                                                                       |
| ExecuTorch (XNNPACK, CoreML, QNN, TensorRT)               | `rfdetr[executorch]` (`rfdetr[executorch-tensorrt]` for the ExecuTorch TensorRT backend) |
| Native CoreML (`.mlpackage`)                              | `rfdetr[coreml]`                                                                         |
| Core AI (`.aimodel`)                                      | `rfdetr[coreai]`                                                                         |
| OpenVINO IR                                               | `rfdetr[openvino]`                                                                       |

Install the matching extra, then call `model.export(format=...)`.

- ExecuTorch also requires a backend. For example, use `model.export(format="executorch", backend="tensorrt")` for ExecuTorch with TensorRT.
- `format="tensorrt"` (alias `"trt"`) exports ONNX and builds the engine in-process, so it is one call rather than a separate conversion step.
- Native CoreML (`format="coreml"`) is distinct from the ExecuTorch CoreML backend (`format="executorch", backend="coreml"`) — the former produces a `.mlpackage` directly, the latter a `.pte`.

See [Export Model](exports/index.md).

## Why is an inductor predictor slower after I built several models in one process?

On Apple Silicon, `model.inference()` defaults to Inductor on MPS when PyTorch includes the MPS code generator. Otherwise it uses TorchScript.

`model.inference(compile_backend="inductor")` uses `torch.compile`. PyTorch Dynamo stops compiling a function after `torch._dynamo.config.recompile_limit` compiled variants (also named `cache_size_limit`, default 8).

Every RF-DETR size runs the same `forward`, so each inductor predictor built in one process, per size, dtype and resolution, uses one variant. With the default limit of 8, Dynamo logs `torch._dynamo hit config.recompile_limit (8)` on the ninth variant. Later predictors can run several times slower without raising an exception.

`RFDETR.inference()` now holds the limit at 64 (or your higher value) while it compiles and restores it afterwards. If you need more than 64 variants, set a higher limit before building predictors or build each predictor in its own process.

`RFDETR.inference()` also compiles with `dynamic=False`. With the limit raised but dynamic shapes left on, Femto in fp16 failed to compile on Apple Silicon (`no 'buffer' resource location available`) after several other sizes had been built in the same process, and with `dynamic=False` the same sequence compiled.

If you call `torch.compile` directly or use an older RF-DETR version, you can raise the default limit from 8 to 64 before building predictors.

```python
import torch._dynamo

torch._dynamo.config.cache_size_limit = 64
```

On an Apple M4 Max, Atto with inductor in fp16 took 12.20 ms when built after Nano, Small, Medium and Large in fp32 and fp16 (eight variants), against 4.61 ms in the same process with the limit raised. With the limit set to 1, the second model took 10.6 to 12.8 ms instead of about 4.6 to 6.5 ms. Whether Dynamo runs the function eagerly once the limit is hit was not checked directly.

## How do I evaluate a trained model and get mAP?

Pass the dataset directory and choose the test or validation split (`split="val"`).

```python
metrics = model.evaluate(dataset_dir="<DATASET_PATH>", split="test")
```

The returned dictionary includes mAP. See the [Custom Training API](learn/train/customization.md).
