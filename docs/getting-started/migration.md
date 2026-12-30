---
description: Per-version migration guide for RF-DETR. Covers breaking changes and deprecated APIs for each release series.
---

# Upgrading RF-DETR { #migration-guide }

To switch detectors, follow the guide for [YOLOv8](migration/from-yolov8.md), [YOLO11](migration/from-yolo11.md), [YOLO26](migration/from-yolo26.md) or [RT-DETR](migration/from-rt-detr.md).

To upgrade an existing RF-DETR project, read each section between your current version and your target version. Each section covers the changes between two consecutive releases.

```
1.4.x  →  1.5 →  1.6  →  1.7  →  1.8  →  1.9  →  1.10  →  1.11  →  1.12  →  1.13  →  1.14
```

You can apply all changes in one go; working through sections one release at a time and verifying between each step is optional but makes failures easier to isolate. Deprecated APIs and configuration fields emit the warning type stated in their entry until the version marked for removal. See the [Changelog](../changelog.md) for the full list of changes in each release.

---

## Upgrade 1.13 → 1.14

### Minimum Python, PyTorch and TorchVision versions

Use Python 3.11 or newer. If your environment uses Python 3.10, create a new one with a supported interpreter before upgrading.

The core requirements are now `torch>=2.5.0` and `torchvision>=0.20.0`. Upgrade any older pins before installing this release. The higher PyTorch floor provides the scoped allowlist used to load checkpoints that contain an `args` namespace.

This release cannot resolve its PyTorch dependency from official PyPI wheels on Intel macOS or with an x86-64 Python interpreter on Apple silicon. PyTorch 2.2.2 was the last release with those wheels.

### TensorRT descriptions from 1.12 and 1.13 are not replaced

With `trt_metadata=True`, a TensorRT export replaces `<engine>.json` only when it carries `"producer": "rfdetr-tensorrt-export"`. A description written by 1.12 or 1.13 has no such key, so exporting over one raises `FileExistsError` before the build. Rename or remove the file, or choose another `output_name`. Loading an engine with one of those descriptions beside it is unchanged.

### Test-time augmentation fusion needs `supervision>=0.34.0`

`rfdetr` now requires `supervision>=0.34.0`, up from 0.29.0. That release needs `pyDeprecate>=0.14`. If another package pins either one lower, upgrade it together with `rfdetr` when it has a release that accepts these versions.

Roboflow `inference` 1.10.1 and its `inference-cpu`, `inference-gpu` and `inference-core` packages require `supervision<0.31.0`, so they cannot be installed in the same environment as this release. Keep the two in separate environments, or stay on `rfdetr` 1.13.x until an `inference` release accepts `supervision` 0.34.

### Three default views for test-time augmentation

`TTAConfig()` now runs the native view and zooms of 1.5 and 2.0. The larger canvas raises peak memory even with one fewer view. On an NVIDIA L4 with eight images per call, RF-DETR Small peaked at 1516 MiB with the new default and 989 MiB with the previous one. To keep the four views from 1.13, specify the zooms explicitly.

```python
from rfdetr import TTAConfig

# Before (1.13)
tta = TTAConfig()

# After (1.14)
tta = TTAConfig(zoom=(0.85, 1.25, 1.5))
```

Test-time augmentation, `RFDETRInference.predict(..., tta=TTAConfig(...))`, now fuses the views with `supervision`'s Weighted Box Fusion. Prediction without `tta` does not use it. Multi-view test-time augmentation fuses class ids as 16-bit integers, so a class id outside `[-32768, 32767]` raises `ValueError`. Predict a model with such class ids with `tta=None`.

- A detection joins the group of its class whose running mean box it overlaps most, instead of being matched against the group's highest-scoring detection only, so some fused boxes and scores differ from 1.13.0. If you tuned `threshold` with `tta` on, check it again.
- Only a detection above `threshold` may start a group, so the result at one threshold need no longer equal the filtered result of a lower one.

### Deprecated in v1.14 → Remove in v1.17

An integral `float` or a numeric string `resolution`, such as `384.0` or `"384"`, is deprecated since v1.14.0: it is still converted to `int`, now with a `FutureWarning`, and raises from v1.17.0. A `bool`, a non-integral `float` and a non-numeric string raise `ValidationError`. Pass an `int` for a square input, or a `(height, width)` pair of `int`s.

The conversion covers the model constructor, assignment on `model.model_config` and `RFDETR.from_checkpoint(..., resolution=...)`. The `resolution` override of `train()` and `evaluate()` does not convert: a `float` or a string, integral or not, raises `ValueError` there.

```python
from rfdetr import RFDETRSmall

# Before (1.13)
model = RFDETRSmall(resolution="512")

# After (1.14)
model = RFDETRSmall(resolution=512)
```

### Training needs `torch-hungarian>=0.2.0,<0.5.0`

`rfdetr[train]` now requires `torch-hungarian>=0.2.0,<0.5.0`, up from `>=0.1.0,<0.2.0`. The matcher takes index pairs straight from the solver and skips the solver's input checks, while retaining its own finite-cost checks and fallback sanitization. Custom code calling the solver directly with `validate="off"` must keep costs finite: on its CUDA kernel, NaN or infinite costs yield unspecified indices instead of raising an error.

On supported NVIDIA GPUs the first epoch compiles one solver kernel per padded target count. A 0.2.0 compile takes longer than a 0.1.0 one, so rounding the padded count up to a multiple of 8, but never above the number of queries per group (`num_queries`), lets nearby counts share a kernel. The solver handles very small batches with SciPy instead. See the [changelog](../changelog.md) for the measured compile times.

### WebDataset epochs can have more batches

WebDataset training with per-shard sample counts now gives each worker and rank a disjoint range of images and drops only the images that cannot fill the final optimizer step. The same configuration can therefore yield more batches per epoch than in 1.13.1. With 100 images, one rank, eight workers, batch size 4 and no gradient accumulation, an epoch has 25 batches instead of 24. Check any schedule counted in steps rather than epochs.

`ShardIndex.from_json` now raises `ValueError` when `samples_per_shard` is nonempty and does not hold one positive count per shard summing to `num_samples`. Re-pack the split if its index fails this check. Existing packs with valid counts work without repacking, provided their category fields are lists without null, their shard list names each file once and, from 1.14.2, their `annotated_category_ids` holds only integers or integer strings. Annotation sidecars are not converted on load: a non-crowd annotation whose `category_id` is a string, such as `"03"`, fails when the image is read, so re-pack that split.

### Checkpoints holding custom Python objects are refused

`strip_checkpoint()` now loads a file with restricted deserialization only. `train(resume=...)` reads a file named `checkpoint_best_regular.pth`, `checkpoint_best_ema.pth`, `checkpoint_best_total.pth` or `last_ema.pth` the same way before training starts. A file that holds other Python objects, such as a `pathlib.Path` stored in `args`, raises `RuntimeError`, and `strip_checkpoint()` leaves it unchanged. Version 1.13 fell back to full unpickling in both places.

Neither call has an option to trust the file. To load the weights of a file you trust, pass `trust_checkpoint=True` to the model constructor or to `RFDETR.from_checkpoint()`. To strip or resume it, first load it yourself with `torch.load(path, weights_only=False)`, replace those objects with plain values and save it again. Full unpickling can run arbitrary code, so do neither with a file from an untrusted source.

### A `resolution` override now resizes the positional grid

`RFDETR.from_checkpoint(path, resolution=...)` and reassigning `resolution` on a model config now also update a positional grid that was derived from the old resolution. Predictions at an overridden resolution can therefore differ from 1.13. To keep a particular grid, pass `positional_encoding_size` explicitly.

### Stricter dataset checks

- A COCO split in loose files that repeats an image, annotation or category ID is now rejected, where later records silently replaced earlier ones. Give every record of one kind a unique ID.
- A YOLO pose `data.yaml` whose `kpt_shape` or `flip_idx` holds a fractional, boolean or non-finite value raises `ValueError`. Use integers; integer-valued floats and integer strings are still accepted.
- A WebDataset pack whose index holds a null or non-list category field, or lists one shard file under two names such as `a.tar` and `./a.tar`, raises `ValueError` since 1.14.1. The packer refuses a null or non-list `categories` too, so fix the source annotation file before you re-pack.

### Patch changes in 1.14.1

Check these when you upgrade from 1.14.0.

- Native COCO detection and segmentation and native Objects365 detection index inferred `class_names` by category ID, with `""` for unused IDs. Standard COCO gives 91 entries instead of 80, so a positional `ClassThresholds` list needs 91 values.
- With those formats and `num_classes` unset, training sizes the model head from the highest category ID in the train and validation annotation files. Pass `num_classes=90` to keep the COCO head in a new run.
- The `"step"` and `"cosine"` learning-rate presets raise `ValueError` when neither the train dataloader length nor `max_steps` bounds the run. Set `max_steps`, or use a sized dataloader with a finite `max_epochs`.
- On the Kornia augmentation backend:
    - `Sharpen` is stronger for the same `alpha`. Divide `alpha` by 13 to keep the previous strength.
    - `ColorJitter` uses the Albumentations default range for each factor you leave out. Set a factor to `0` to keep it off.
    - `RandomBrightnessContrast` reads limit pairs as deltas around zero: pass `(-0.2, 0.2)`, not `(0.8, 1.2)`.
    - `GaussianBlur` now reads `sigma_limit`. Remove it to keep the previous blur.
- When the full-step CUDA graph runner is active, it raises `ValueError` for malformed labels or boxes, a target count that differs from the image count and oversized class tables, and `TypeError` for non-integer labels.
- A WebDataset loader streams its own copy of the dataset, so `loader.dataset` is no longer the object you passed in.
- COCO duplicate-ID and orphan-annotation checks no longer stop early at an unhashable ID, so loading can raise `ValueError` where it only warned.
- `write_export_metadata()` raises `ValueError` for a keyword that `export()` does not take. TensorRT export refuses more `trt_timing_cache` paths, and INT8 export refuses an attention block whose output projection it cannot identify.
- The `executorch` extra allows ExecuTorch 1.6, which pins `torch==2.15.0`, so a fresh install can select that torch release.
- Results can change with no code change: `max_steps`-capped learning-rate schedules, value clipping with fused AdamW, F1 on COCO crowd regions, YOLO polygon masks and Albumentations augmentation in data loader workers. See the [changelog](../changelog.md).

### Patch changes in 1.14.2

Check these when you upgrade from 1.14.1.

- A WebDataset index whose `annotated_category_ids` holds a float or boolean raises `ValueError`. The RF-DETR packer writes integers there, so this affects indexes written or edited by other code.
- The WebDataset packer refuses a float or boolean annotation `category_id` in every split. Integer strings are still accepted and stored as integers.
- For the `train` split, the packer also refuses a float or boolean category `id`, a non-crowd annotation whose category is not listed in `categories` and two categories with the same integer ID.
- `RFDETR.train()` on keypoints with `dataset_file="coco"` and `num_classes` unset takes the class count from `annotations/person_keypoints_train2017.json`. A new run from the default weights on two categories, or on one category with 17 keypoints such as COCO person, gets `num_classes=2`, where 1.14.1 kept 1. With `pretrain_weights=None`, the head stayed at 90 classes and now follows the dataset. A resumed 1.14.1 run keeps the head of its checkpoint.
- Keypoint validation with `dataset_file="coco"` raises `ValueError` when a validation annotation uses a category that the training annotation file does not declare.
- With `dataset_file="coco"` or `"o365"`, `RFDETRDataModule.class_names` omits raw category IDs above `num_classes`.
- A segmentation `.pte` exported with `format="executorch", backend="coreml"` by 1.14.1 or earlier, at the default `mask_downsample_ratio`, places masks off their objects on the Apple Neural Engine. Export it again with 1.14.2.

### Patch changes in 1.14.3

Check these when you upgrade from 1.14.2.

- With `category_ids="raw"`, the WebDataset packer raises `ValueError` for a negative category ID in an annotation or a category record. 1.14.2 packed them. Use nonnegative IDs, or the default `category_ids="remap"`, which still accepts them.
- On the Kornia augmentation backend:
    - `Affine` and `ShiftScaleRotate` rotate in the same direction as Albumentations; 1.14.2 turned the opposite way. A fixed angle such as `(30, 30)` or an asymmetric range such as `(10, 30)` now turns images the other way. Write `(-30, -30)` or `(-30, -10)` to keep the previous direction. `Rotate` is unchanged.
    - A single number for `rotate` in `Affine` is a fixed angle, as in Albumentations. 1.14.2 read `30` as a random angle between -30 and 30. Write `(-30, 30)` to keep that range.
    - `GaussNoise` samples its strength from `std_range` for each image; 1.14.2 used the upper bound for every image. Set both ends of `std_range` to that upper bound, such as `(0.05, 0.05)`, to keep the previous strength. `mean_range` and `per_channel` now take effect.
- Validation and test metrics on WebDataset shards ignore detections on COCO crowd regions, which counted as false positives before, so mAP and F1 can go up. Existing packs work without re-packing.

---

## Upgrade 1.12 → 1.13

### Breaking changes

#### `transformers` is no longer a core dependency

`pip install rfdetr` no longer installs `transformers`, `tokenizers`, `huggingface_hub` or `safetensors`. Importing `rfdetr`, building released models, predicting, training from RF-DETR weights and loading non-LoRA checkpoints do not need them. Loading a LoRA checkpoint requires `peft`, available through `rfdetr[lora]`. `rfdetr[train]` and `rfdetr[lora]` still install all four through `peft`.

Install the packages yourself if any of these applies:

- Your own code imports `transformers` and relied on `rfdetr` to install it: `pip install transformers`.
- You build a patch-14 DINOv2 backbone with 37 positional encodings and `pretrain_weights=None`, such as the deprecated RF-DETR Base configs, which download DINOv2 weights from the Hugging Face Hub: `pip install huggingface_hub safetensors`.
- You build a non-windowed DINOv2 backbone (`DinoV2(use_windowed_attn=False)`): `pip install transformers`.

Without the required packages, the two backbone cases raise an `ImportError` with the install command.

The DINOv2 backbone classes in `rfdetr.models.backbone.dinov2_with_windowed_attn` are now plain `torch.nn.Module` subclasses. `from_pretrained`, `save_pretrained`, `push_to_hub` and `isinstance` checks against `transformers` classes no longer apply to them. What they return depends on `return_dict`:

- By default, dataclasses whose fields you read by attribute.
- With `return_dict=False`, the setting RF-DETR uses, tuples.

#### DINOv2 backbones accept only `"gelu"` as an activation name

A `hidden_act` string other than `"gelu"`, such as `"relu"`, `"selu"` or `"gelu_new"`, now raises a `ValueError` when the backbone is built. RF-DETR's own models use `"gelu"`, so this affects only code that builds a `WindowedDinov2WithRegistersConfig` itself. Pass the function instead; for `"gelu_new"` that is `torch.nn.GELU(approximate="tanh")`.

```python
import torch

from rfdetr.models.backbone.dinov2_with_windowed_attn import WindowedDinov2WithRegistersConfig

# Before (raises ValueError in 1.13)
# config = WindowedDinov2WithRegistersConfig(hidden_act="relu")

# After
config = WindowedDinov2WithRegistersConfig(hidden_act=torch.nn.functional.relu)
```

#### Photos with an orientation tag are read upright

Training, validation, `predict()` on a path or URL, INT8 calibration, the export sample image and the export benchmark and COCO scoring helpers now turn a tagged photo upright, as image viewers and annotation tools show it. A PIL image passed to `predict()` keeps the caller's pixel order. Untagged 8-bit images decode as before.

Unsigned 16-bit grayscale images, including untagged PNGs, now scale to 8 bits by integer division by 257. Previously, values above 255 clipped to white. Predictions can change. If you used these images for INT8 calibration, recalibrate and re-export the model.

Nothing changes for labels drawn on the upright photo. Labels drawn on the stored pixels of a tagged photo, such as pseudo-labels saved from `predict()` on a file path in 1.12, no longer line up. Regenerate them on the upright photos, or strip the orientation metadata from those files.

WebDataset shards store copies of the image bytes and annotation sidecars. After regenerating labels or stripping orientation metadata, repack the affected splits. The COCO and WebDataset readers warn once per dataset object when the boxes of a quarter-turned photo fit only its stored frame.

A file with corrupt EXIF can now raise Pillow's `Possibly corrupt EXIF data` `UserWarning`.

#### `measure_latency()` results have a fourth field

`BenchmarkResult`, which `measure_latency()` in `rfdetr.export.benchmark` returns, has a fourth field, `timings_ms`, so unpacking it into three names raises `ValueError`. Read the fields by name:

```python
from rfdetr.export.benchmark import measure_latency

result = measure_latency(lambda: sum(range(1000)), label="example")

# Before (raises ValueError in 1.13)
# label, mean_ms, std_ms = result

# After
label, mean_ms, std_ms = result.label, result.mean_ms, result.std_ms
```

#### Learning-rate decay settings have bounds

`TrainConfig` now requires `lr_vit_layer_decay` to be above 0 and `lr_component_decay` to be 0 or more. 1.12 checked neither. A value outside these ranges raises a validation error when the config is built, so fix it in your scripts and saved configs.

A checkpoint you resume from can also record such a value, which matters only when you leave that setting out, because the resumed run then takes it from the checkpoint:

- RF-DETR 1.13.0 and 1.13.1 take the recorded value without checking it and train with it.
- Releases after 1.13.1 raise a `ValueError` that names the setting.

In both cases, pass the setting explicitly when you resume. Your value replaces the recorded one:

```python
from rfdetr import RFDETRSmall

model = RFDETRSmall()
model.train(
    dataset_dir="dataset",
    resume="output/last.ckpt",
    lr_vit_layer_decay=0.8,  # replaces a recorded value of 0 or below
    lr_component_decay=0.7,  # replaces a recorded negative value
)
```

### Behavior changes

#### The default weight cache moves to the XDG cache directory

Unless you set `RF_HOME` or `ROBOFLOW_HOME`, RF-DETR uses one of these directories:

- `$XDG_CACHE_HOME/roboflow/models` when `XDG_CACHE_HOME` is absolute.
- `~/.cache/roboflow/models` otherwise.

It keeps using an existing `~/.roboflow/models` only until the new directory exists. Even an empty new directory takes precedence. To avoid a download when working offline, copy the checkpoints you need into the new directory or set `RF_HOME` to the old one.

#### Half-precision boxes are returned in float32

`PostProcess` decodes float16 and bfloat16 boxes in float32 so narrow boxes keep their width. If downstream code requires half precision, cast the returned boxes explicitly.

#### Importing `rfdetr` no longer raises Pillow's pixel limit

Importing `rfdetr` used to set `PIL.Image.MAX_IMAGE_PIXELS` to 2,000,000,000 for the whole process. It now leaves the limit alone, so Pillow's default applies again: a `DecompressionBombWarning` above about 89 million pixels and a `DecompressionBombError` above about 179 million. Only the Objects365 dataset builder keeps the higher limit, and only for the images it decodes itself.

This affects training on COCO, YOLO and WebDataset datasets, and prediction or export from image files, when an image is larger than Pillow's default limit. If you trust your images and need the old behavior, set the limit in your own code:

```python
import PIL.Image

PIL.Image.MAX_IMAGE_PIXELS = 2_000_000_000
```

Put the assignment at module level, not inside an `if __name__ == "__main__":` block. DataLoader workers started with `spawn` (the default on macOS and Windows) or `forkserver` (the default on Linux from Python 3.14) import your script again without running that block, so a limit set there does not reach them.

#### Some corrupt images raise a different exception in training

With `skip_unreadable_images=False`, the default, 1.12 let some of Pillow's errors for a corrupt file through as `SyntaxError` or `ValueError`. What is raised now depends on the dataset format:

- A COCO dataset raises `OSError` for these, the type it already raised for a truncated or unrecognized file.
- A YOLO dataset raises `ValueError` when it cannot read a sample, now also for the files that gave a `SyntaxError` before; the `OSError` is its `__cause__`. A file whose header Pillow rejects while the dataset is built still raises Pillow's own error.

If you catch `SyntaxError` or `ValueError` around training for these files, catch `OSError` for a COCO dataset and `ValueError` for a YOLO dataset.

#### ONNX Runtime on the CPU uses every logical core

`RFDETRInference` on an ONNX file with ONNX Runtime's CPU provider used to leave the size of the intra-op thread pool to ONNX Runtime, which uses the physical cores. When `runtime_options` sets no `num_threads`, the pool is now sized to the logical cores:

- Where Python can read the process's CPU affinity (`os.sched_getaffinity`, as on Linux), that is the cores the process may run on, so cores removed by `taskset` or a container CPU set are left out.
- Elsewhere, such as on Windows and macOS, it is every logical core of the machine, even when the process is restricted to fewer.

The CUDA provider keeps ONNX Runtime's own default.

To cap the pool, for example to keep the previous size or to leave cores for other work in the process, pass the thread count:

```python
from rfdetr import RFDETRInference

predictor = RFDETRInference("model.onnx", device="cpu", runtime_options={"num_threads": 4})
```

#### Static ONNX INT8 keeps the attention-value multiply in float

Static INT8 export now leaves the `MatMul` that multiplies attention weights by values in float to reduce accuracy loss. Existing ONNX files keep their original precision choices. Re-export with `quantization="int8"` and your calibration data, then remeasure accuracy and latency. Export also avoids a shape inference error when a `ReduceMax` with tensor axes feeds `TopK` in opset 18 or later.

#### TensorRT INT8 export rejects unsafe precision mixes

An INT8 attention block needs all its feeding projections in INT8. If a placement rule leaves one in FP16, or an INT8 layer reaches FP16 attention through an unidentified path, export raises a `ValueError` naming the layer. To export in FP16, omit both `quantization` and `calibration_data`.

#### CoreML filenames reflect the precision selector

Passing a `coremltools.transform.FP16ComputePrecision` pass as `coreml_precision` changes the default filename suffix from `_fp32.mlpackage` to `_fp16.mlpackage` even if the selector keeps every operation in float32. A custom `output_name` is unchanged. Update scripts that use the old suffix and remove stale exports to avoid loading an older model.

#### A larger `num_queries` now loads pretrained weights

Building a model with a larger `num_queries` than its checkpoint was trained with used to fail with a size mismatch. RF-DETR now keeps the pretrained query rows, initializes the extra ones as in a new model and logs a warning. Fine-tune before you rely on the extra queries. A `group_detr` above the checkpoint's value is still an error. For a checkpoint that records no query layout, see the next section.

#### Checkpoints without a query layout refuse custom query settings

Some checkpoints record neither `num_queries` nor `group_detr`, such as a `last.ckpt` written by RF-DETR 1.11.0 and earlier.

- 1.12 loaded such a file as `pretrain_weights` with any query settings that needed no more query rows than it held, by keeping the first rows.
- RF-DETR 1.13.0 and 1.13.1 raise a `ValueError` when `num_queries` or `group_detr` differs from the model's default, or when the file holds fewer query rows than the model needs.
- Releases after 1.13.1 also load such a file when `num_queries` × `group_detr` equals the number of query rows it holds, and take the split you pass as given.

Published RF-DETR weight files that pass their checksum are not affected.

If your file is refused, use one of these:

- Load a checkpoint from the same run that stores `model_config`, such as `checkpoint_best_ema.pth`.
- Add a `model_config` entry to the checkpoint that holds the `num_queries` and `group_detr` it was trained with.
- Set `pretrain_weights=None` to train without these weights.

#### Changing the class support threshold resets checkpoint selection

When resuming detection or segmentation training with `best_model_metric="map"`, keep `min_class_support` at its saved value to restore the best score and early-stopping patience. Changing the threshold, including enabling or disabling it, resets that history.

#### A 3-channel checkpoint cannot be resumed with another `num_channels`

Some checkpoints from a run with `num_channels` other than 3 hold a 3-channel input stem, because they were written before the stem was widened for training. Resuming one now raises a `ValueError`. Start a fresh run that loads it as pretrained weights instead, which adapts the stem to your channel count. The optimizer state and the epoch count are not carried over.

```python
from rfdetr import RFDETRSmall

model = RFDETRSmall(num_channels=4, pretrain_weights="output/last.ckpt")
model.train(dataset_dir="dataset")  # no resume=
```

#### Albumentations transforms must keep the channel count

Each top-level entry of `aug_config` must now return an image with as many channels as it received, or training raises a `ValueError` that names the transform. A pair that drops to one channel and restores three in two separate entries, which 1.12 accepted, is refused at the first entry. Put both inside one `Sequential` entry, so that only its final output is checked:

```python
# Raises in 1.13
aug_config = [
    {"ToGray": {"num_output_channels": 1, "p": 1.0}},
    {"ToRGB": {"p": 1.0}},
]

# Works
aug_config = [
    {
        "Sequential": {
            "transforms": [
                {"ToGray": {"num_output_channels": 1, "p": 1.0}},
                {"ToRGB": {"p": 1.0}},
            ],
            "p": 1.0,
        }
    },
]
```

### Removed in v1.13

#### `eval_ema_only` is removed

`TrainConfig.eval_ema_only` and the `eval_ema_only` argument of `COCOEvalCallback`, deprecated in v1.10, are gone. Evaluating only the selected model (EMA when `use_ema=True` and EMA is active) is the default. Update the old argument as follows:

- `eval_ema_only=True`: drop it.
- `eval_ema_only=False`: replace it with `eval_base_model=True`, which also evaluates the base model.

```python
# Before (removed)
TrainConfig(dataset_dir="dataset", eval_ema_only=False)

# After
TrainConfig(dataset_dir="dataset", eval_base_model=True)
```

Sharded strategies and multi-device XLA disable EMA even with `use_ema=True`, so validation uses the base weights.

`COCOEvalCallback` arguments that followed `eval_ema_only` move up one position. A seventh positional argument now binds to `eval_base_model`, with the opposite meaning and no error, so pass it by keyword.

`TrainConfig` rejects unknown fields, so a `training_config.json` written by v1.10 to v1.12 no longer loads as-is: its `train_config` section carries `eval_ema_only` explicitly. Drop the key before reloading, into the config class that wrote the file (`SegmentationTrainConfig` for a segmentation run, `KeypointTrainConfig` for a keypoint run):

```python
import json

from rfdetr.config import TrainConfig  # or SegmentationTrainConfig, KeypointTrainConfig

with open("training_config.json") as f:
    saved = json.load(f)
saved["train_config"].pop("eval_ema_only", None)
train_config = TrainConfig(**saved["train_config"])
```

If you reuse a `config.yaml` saved by the 1.12 CLI, remove `eval_ema_only` from `model.train_config.init_args` before starting or resuming `fit`. Keep the saved value of `eval_base_model`.

#### Unused DINOv2 classes and methods are removed

`WindowedDinov2WithRegistersForImageClassification` and the head-pruning methods of the DINOv2 backbone classes are gone, with no replacement.

#### `numpy.complex_` is no longer restored

`import rfdetr` used to add the `numpy.complex_` alias back on NumPy 2. Use `numpy.complex128`:

```python
import numpy as np

# Before (worked on NumPy 2 only after `import rfdetr`)
# value = np.complex_(1)

# After
value = np.complex128(1)
```

### Deprecated in v1.13 → Remove in v1.16

!!! note "Deprecated: unused ViT decay helpers"

    `get_vit_lr_decay_rate` and `get_vit_weight_decay_rate` in `rfdetr.training.param_groups` are deprecated in v1.13.0 and will be removed in v1.16.0, following the three-minor-release deprecation window. Both still return the same values until then and emit a `FutureWarning` on the first call.

    RF-DETR itself never called them. Its optimizer groups use `get_dinov2_lr_decay_rate` and `get_dinov2_weight_decay_rate` from `rfdetr.models.backbone.backbone`, which match DINOv2 parameter names (`.layer.` and `embeddings`). The deprecated helpers match the `.blocks.`, `.pos_embed` and `.patch_embed` names of other ViT implementations, so they are not interchangeable: if your code needs that naming, copy the function into your project.

### Dependency changes

Update any pin in your environment that conflicts with these requirements:

| Install              | 1.12                                  | 1.13                                        |
| -------------------- | ------------------------------------- | ------------------------------------------- |
| `rfdetr`             | no direct Pillow requirement          | `pillow>=11.0`                              |
| `rfdetr` (≥ 1.13.1)  | `pyDeprecate>=0.9,<0.10`              | `pyDeprecate>=0.12,<0.17`                   |
| `rfdetr[executorch]` | `executorch>=1.3,<1.4`, Python \<3.14 | `executorch>=1.5,<1.6`, `torch>=2.14,<2.16` |
| `rfdetr[tensorrt]`   | `tensorrt>=8.6.1`                     | `tensorrt>=8.6.1,<11.5`                     |
| `rfdetr[train]`      | `torch-hungarian==0.1.0rc0`           | `torch-hungarian>=0.1.0,<0.2.0`             |

The core `torch>=2.2.0` requirement is unchanged; the narrower `torch` range applies only to the `executorch` extra.

`torch-hungarian` and `torch-linear-assignment` install the same `torch_linear_assignment` package, so uninstalling either one deletes files the other needs. No RF-DETR release depends on `torch-linear-assignment`, but installing from `develop` between 21 November and 2 December 2026 pulled it in. If `pip list` shows both, remove both and reinstall the one RF-DETR needs:

```bash
pip uninstall -y torch-linear-assignment torch-hungarian
pip install "torch-hungarian>=0.1.0,<0.2.0"
```

---

## Upgrade 1.11 → 1.12

For new image-prediction integrations, use the shared [`RFDETRInference`](../learn/inference/index.md) API with a live native model, checkpoint, or supported full export. It returns decoded Supervision results and handles preprocessing; keep format-specific session APIs for raw-runtime workflows.

### Breaking changes { #breaking-changes-1-12 }

!!! warning "Breaking: native inference returns a predictor"

    `RFDETR.inference()` now returns an independent `RFDETRInference` snapshot instead of changing the source model's inference state. Capture the returned predictor and call `predict()` on it. The predictor snapshots the current base weights, labels, normalization and postprocessing settings; later training or source mutations do not change its predictions or class names. The source model remains unchanged.

    ```python
    from rfdetr import RFDETRSmall

    model = RFDETRSmall()
    predictor = model.inference(compile=False)
    detections = predictor.predict("image.jpg")
    ```

    The defaults are batch size 1 and float32. The predictor is:

    - compiled with TorchScript,
    - captured as a CUDA graph on CUDA,
    - or compiled with inductor on Apple Silicon (MPS) when the installed PyTorch has its MPS code generator.

    Pass `compile_backend="torchscript"` on either to keep TorchScript alone. Pass `compile=False` to skip compilation and run eagerly. It does not change the device: the predictor runs where the source model does, so build the model with `device="cpu"` for CPU inference. The removed `inplace` keyword is rejected. Each predictor owns one copy of the current base weights; deleting it releases its runtime when no other references remain.

    The legacy `remove_optimized_model()` and `is_optimized_inplace` APIs remain for legacy model state and do not manage predictor lifetime. Direct `RFDETRInference(live_model)` construction still borrows the live model; checkpoint and export paths keep their existing owned loading behavior.

### Kornia is picked only with CUDA

With `augmentation_backend="cpu"` or `"auto"`, training now picks Kornia only when CUDA is available as well. A machine without Albumentations and without CUDA that has Kornia installed now trains with torchvision.

### Removed in v1.12

!!! warning "Removed: `rfdetr.datasets.aug_config`"

    The `rfdetr.datasets.aug_config` compatibility module, deprecated since v1.9.0, is gone. Importing it raises `ModuleNotFoundError`. The preset constants are unchanged; only the module path moves.

    ```python
    # Before (removed)
    from rfdetr.datasets.aug_config import AUG_AGGRESSIVE

    # After
    from rfdetr.datasets.aug_configs import AUG_AGGRESSIVE
    ```

### Deprecated in v1.12 → Remove in v1.15

!!! note "Deprecated: raw TensorRT and OpenVINO inference"

    `TRTInference` and `OpenVINOInference` are deprecated in v1.12.0 and will be removed in v1.15.0, following the three-minor-release deprecation window. Both legacy classes remain available until v1.15.0 and emit a `FutureWarning` when constructed.

    Use `RFDETRInference` for image inputs and decoded Supervision results. The old facades take and return raw data:

    - `TRTInference` accepts already-preprocessed, normalized NCHW CUDA tensors and returns raw engine output tensors.
    - `OpenVINOInference` accepts an already-preprocessed, normalized, contiguous `float32` NCHW array and returns raw output arrays.

    `RFDETRInference.predict()` accepts images and returns `supervision.Detections` for detection or segmentation models, or `supervision.KeyPoints` for keypoint models.

    The example assumes the engine has a `.rfdetr.json` sidecar. For an older engine without one, pass its inference metadata via `metadata=` or re-export from the checkpoint. Otherwise `RFDETRInference` raises `ValueError`.

    ```python
    from rfdetr import RFDETRInference

    model = RFDETRInference("output/model.trt")
    detections = model.predict("image.jpg")
    ```

    Move the legacy runtime settings into `runtime_options` when constructing `RFDETRInference`:

    | Legacy runtime                                   | New API                                                                             | `runtime_options` keys                              |
    | ------------------------------------------------ | ----------------------------------------------------------------------------------- | --------------------------------------------------- |
    | `TRTInference(engine_path, cuda_graph=True)`     | `RFDETRInference(engine_path, runtime_options={"cuda_graph": True}).predict(image)` | `cuda_graph`, `engine_host_code_allowed`, `verbose` |
    | `OpenVINOInference(model_path, cache_dir=cache)` | `RFDETRInference(model_path, runtime_options={"cache_dir": cache}).predict(image)`  | `cache_dir`, `inference_precision`, `config`        |

    Pass the runtime choice through `RFDETRInference`'s `device` keyword. TensorRT's former `sync_mode` flag has no `runtime_options` key because the shared TensorRT adapter uses `execute_v2` by default. For example, `OpenVINOInference(model_path, cache_dir=cache)` becomes `RFDETRInference(model_path, runtime_options={"cache_dir": cache})`. The shared API handles preprocessing and postprocessing; use the format-specific session interfaces only when a raw-runtime benchmark or numerical check requires raw tensors.

### Deprecated in v1.12 → Remove in v2.0

!!! note "Deprecated: unknown keyword arguments to `RFDETR.predict()`"

    `RFDETR.predict()` used to accept and silently ignore any extra keyword argument. Since v1.12.0 it still ignores them but emits a `FutureWarning` that names them; in v2.0.0 they will raise `TypeError`, as `RFDETRInference.predict()` already does. Remove the extra keywords from your calls.

## Upgrade 1.10 → 1.11

### Breaking changes

!!! warning "Breaking: the export internals are now exporter classes"

    Each export format is written by a `<Format>Exporter` class built from that format's configuration, and `RFDETR.export()` is a facade over them. Its own signature and return value are unchanged — only the internal modules moved. Public exports are unaffected; this matters only if you imported the converter functions directly.

    | Removed                                                                        | Replacement                                                                               |
    | ------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------- |
    | `rfdetr.export.main` (whole module, including `main()` and `make_infer_image`) | `rfdetr.export.prepare.make_infer_image`; the `main()` CLI had no entry point and is gone |
    | `rfdetr.export.protocols.ExporterProtocol`                                     | `rfdetr.export.base.Exporter`                                                             |
    | `rfdetr.export._onnx.exporter.export_onnx`                                     | `rfdetr.export._onnx.exporter.OnnxExporter`                                               |
    | `rfdetr.export._openvino.exporter.export_openvino`                             | `rfdetr.export._openvino.exporter.OpenVINOExporter`                                       |
    | `rfdetr.export._coreml.converter.export_coreml`                                | `rfdetr.export._coreml.exporter.CoreMLExporter`                                           |
    | `rfdetr.export._executorch.converter.export_executorch`                        | `rfdetr.export._executorch.exporter.ExecuTorchExporter`                                   |
    | `rfdetr.export._tflite.converter.export_tflite`                                | `rfdetr.export._tflite.exporter.TFLiteExporter`                                           |
    | `rfdetr.export._tensorrt.build_engine`                                         | `rfdetr.export._tensorrt.exporter.TensorRTExporter`                                       |
    | `rfdetr.export.benchmark.TRTInference`                                         | `rfdetr.export._tensorrt.inference.TRTInference`                                          |

    Every path with a leading underscore was already internal and carried no stability guarantee; they are listed so the move is discoverable rather than a silent break. Prefer `RFDETR.export(format=...)`. The contract each exporter implements is documented in the [Exporter Blueprint](../exports/blueprint.md).

!!! warning "Breaking: `format=\"tensorrt\"` with `backbone_only=True` and `output_name` now marks the engine"

    The engine is named `{output_name}-backbone.trt` instead of `{output_name}.trt`, matching what `RFDETR.export()`'s documentation already described and what every other format does. Without the marker a backbone engine silently overwrites a full-detector engine exported under the same name. Scripts that rebuilt the path from `output_name` need the suffix added.

!!! warning "Breaking: the WebDataset streaming extra is now `data`, not `webdataset`"

    `pip install rfdetr[webdataset]` never shipped — the extra bundling `webdataset` (for `dataset_file="webdataset"` streaming training input) is named `data`.

    ```bash
    # Before (never worked)
    pip install rfdetr[webdataset]

    # After
    pip install rfdetr[data]
    ```

!!! warning "Breaking: `TrainConfig.multi_scale` is now a three-state enum, `do_random_resize_via_padding` is gone"

    `multi_scale` accepts a `MultiScale` value or the equivalent string instead of a plain `bool`; the default is `PER_BATCH`. Booleans still work as input, so an existing `multi_scale=True`/`False` config keeps its behavior unchanged.

    | Value            | Equivalent string | Boolean input that normalizes to it |
    | ---------------- | ----------------- | ----------------------------------- |
    | `MultiScale.OFF` | `"off"`           | `False`                             |
    | `PER_BATCH`      | `"per-batch"`     | `True` (the old default's behavior) |
    | `PER_SAMPLE`     | `"per-sample"`    | —                                   |

    `do_random_resize_via_padding` is removed: its `True` setting, together with multi-scale training, is now `multi_scale="per-sample"`.

    ```python
    # Before
    TrainConfig(dataset_dir="dataset", multi_scale=True, do_random_resize_via_padding=True)

    # After
    TrainConfig(dataset_dir="dataset", multi_scale="per-sample")
    ```

    A `training_config.json` written by v1.10 or earlier carries `do_random_resize_via_padding` explicitly; `TrainConfig` rejects unknown fields, so remove it before reloading (the reload example below does it).

### Deprecated

!!! info "Deprecated: `ModelConfig.amp`, still accepted in 1.14"

    `TrainConfig.amp_dtype` is now the sole authority for enabling and choosing mixed precision; it accepts `None` to disable autocast entirely, which `ModelConfig.amp=False` used to do alone. An explicit (non-default) `amp_dtype` always wins over the deprecated `amp` flag; `amp` is only consulted when `amp_dtype` is left at its default `"auto"` and `amp=False`.

    ```python
    from rfdetr.config import RFDETRSmallConfig, TrainConfig

    # Before (1.10)
    RFDETRSmallConfig(amp=False)

    # After (1.11)
    TrainConfig(dataset_dir="dataset", amp_dtype=None)
    ```

!!! info "Deprecated: `TrainConfig.fp16_eval`, still accepted in 1.14"

    Evaluation precision follows `amp_dtype`. The `fp16_eval` flag has no effect, and setting it to `True` emits a `FutureWarning`. Drop it from configs.

### Removed

!!! warning "Removed: `rfdetr.datasets.synthetic`"

    The synthetic shape-dataset generator has been removed. It existed to build RF-DETR's own test fixtures, and that job now belongs to the [`fuse-augmentations`](https://github.com/Borda/fuse-augmentations) package, whose `fuse_augmentations.data` module generates the same datasets in COCO or YOLO layout for detection, segmentation, and OBB tasks.

    Removed names: `generate_coco_dataset`, `generate_synthetic_sample`, `draw_synthetic_shape`, `calculate_boundary_overlap`, `DatasetSplitRatios`, `DEFAULT_SPLIT_RATIOS`, `SYNTHETIC_SHAPES`, `SYNTHETIC_COLORS`.

    ```bash
    pip install fuse-augmentations
    ```

    ```python
    # Before
    from rfdetr.datasets.synthetic import DatasetSplitRatios, generate_coco_dataset

    generate_coco_dataset(
        output_dir="dataset",
        num_images=100,
        img_size=224,
        class_mode="shape",
        min_objects=3,
        max_objects=7,
        split_ratios=DatasetSplitRatios(train=0.8, val=0.2, test=0.0),
        with_segmentation=True,
    )

    # After
    from fuse_augmentations.data import SplitRatios, generate_dataset

    generate_dataset(
        output_dir="dataset",
        num_images=100,
        fmt="coco",
        task="segmentation",  # "detection" for boxes only
        class_mode="shape",
        split_ratios=SplitRatios(train=0.8, val=0.2, test=0.0),
        seed=42,
        img_size=224,
        min_objects=3,
        max_objects=7,
    )
    ```

    Two differences to plan for: the replacement writes **dense** COCO category ids (`1, 2, 3, …`) where the removed generator wrote sparse ones (`1, 3, 5, …`), and its shape set adds `rectangle`, so a fixed class count of 3 becomes 4. Derive the class count from the annotation file rather than hard-coding it. Generation also draws from fresh entropy unless you pass `seed`.

!!! warning "Removed: `RFDETR.optimize_for_inference()`"

    The alias deprecated in v1.9.0 is gone. `RFDETR.inference()` kept the same signature when that alias was removed; it now returns an independent predictor. Capture the result and call `predict()` on it. See [native inference snapshots](#breaking-changes-1-12) for the current behavior.

    ```python
    # Before (removed)
    model.optimize_for_inference(dtype=torch.float16)

    # v1.9 through v1.11
    model.inference(dtype=torch.float16)
    detections = model.predict("image.jpg")

    # v1.12 and later
    predictor = model.inference(dtype=torch.float16)
    detections = predictor.predict("image.jpg")
    ```

!!! warning "Removed: `TrainConfig.lr_drop` and `TrainConfig.lr_min_factor`"

    Both fields, deprecated in v1.9.0, are gone together with the shim that folded them into `lr_scheduler_kwargs`. Pass the values through `lr_scheduler_kwargs`; the managed `"step"` / `"cosine"` presets fall back to `lr_drop=100` and `min_factor=0.0` when a key is absent, the same defaults the removed fields carried.

    ```python
    # Before (removed)
    TrainConfig(dataset_dir="dataset", lr_scheduler="step", lr_drop=80, lr_min_factor=0.1)

    # After
    TrainConfig(dataset_dir="dataset", lr_scheduler="step", lr_scheduler_kwargs={"lr_drop": 80, "min_factor": 0.1})
    ```

    `TrainConfig` rejects unknown fields, so a `training_config.json` written by v1.9 or v1.10 no longer loads as-is — its `train_config` section carries these two keys, `do_random_resize_via_padding` (also removed in this release) and `eval_ema_only` (removed in v1.13). Translate or drop all four before reloading, and use the config class that wrote the file: `TrainConfig` for detection, `SegmentationTrainConfig` or `KeypointTrainConfig` from `rfdetr.config` for the other two:

    ```python
    import json

    with open("training_config.json") as f:
        saved = json.load(f)
    fields = saved["train_config"]
    fields.pop("lr_drop", None)
    fields.pop("lr_min_factor", None)
    if fields.pop("do_random_resize_via_padding", False) and fields.get("multi_scale"):
        fields["multi_scale"] = "per-sample"
    if fields.pop("eval_ema_only", None) is False:
        fields.setdefault("eval_base_model", True)
    train_config = TrainConfig(**fields)
    ```

    `training_config.json`'s top level is `{"train_config": ..., "model_config": ..., "model_config_type": ..., "class_names": ..., "num_classes": ...}` (`RFDETR.train()` writes the file into `output_dir`); `TrainConfig`'s own fields live under the `train_config` key, not at the top level. A config saved by v1.9+ already carries the migrated values in `lr_scheduler_kwargs`, so nothing is lost by dropping the two learning-rate keys.

---

## Upgrade 1.9 → 1.10

### Breaking changes

!!! warning "Breaking: `log_per_class_metrics` now defaults to `False`"

    `TrainConfig.log_per_class_metrics` defaults to `False` (was `True`). Per-class AP keys (`test/AP/<class>`, `val/AP/<class>`) are no longer emitted by default — validation/test now skip that per-class computation. Set it explicitly to restore the old behavior:

    ```python
    train_config = TrainConfig(dataset_dir="dataset", log_per_class_metrics=True)
    ```

!!! warning "Breaking: `compute_val_loss` now defaults to `\"auto\"`"

    `TrainConfig.compute_val_loss` defaults to `"auto"` (was `True`). In `"auto"` mode, validation loss is computed only when something actually consumes it — a `ReduceLROnPlateau` scheduler monitoring `val/loss`, or a callback (e.g. `ModelCheckpoint(monitor="val/loss")`, early stopping) that requires it — and is skipped otherwise. For a default run with no such consumer, `val/loss` no longer appears in `metrics.csv`, TensorBoard, or W&B. Set it explicitly to restore the old unconditional behavior:

    ```python
    train_config = TrainConfig(dataset_dir="dataset", compute_val_loss=True)
    ```

!!! warning "Breaking: validation evaluates one model, and `val/mAP_*` follows it"

    Validation now runs **one** forward pass per batch instead of two:

    - through the EMA weights when `use_ema=True` (the default),
    - through the base weights otherwise.

    `val/mAP_50_95`, `val/mAP_50`, `val/mAP_75`, `val/mAR`, and per-class `val/AP/<class>` (logged only with `log_per_class_metrics=True`) therefore report the EMA model on a default run — they used to report the base model — while the matching `val/ema_*` namespace remains available.

    Previously, the regular checkpoint won when its score matched or exceeded the EMA score. On a default run only EMA is now scored, so `checkpoint_best_total.pth` comes from the EMA checkpoint and no `checkpoint_best_regular.pth` is written.

    `val/F1` and `val/loss` (when computed) follow the same single forward, so they now describe the EMA model too — consistent with the mAP under the primary key, but a change of meaning if you monitor `val/loss` with a `ReduceLROnPlateau` scheduler, `ModelCheckpoint`, or early stopping.

    Restore the previous two-forward behavior, both metric namespaces and both checkpoint tracks:

    ```python
    train_config = TrainConfig(dataset_dir="dataset", eval_base_model=True)
    ```

!!! warning "Breaking: `grad_accum_steps` now defaults to `1`"

    `TrainConfig.grad_accum_steps` defaults to `1` (was `4`), which changes the default effective batch size from 16 to 4 at the default `batch_size=4`. This is a training-semantics change, not just a throughput change — the optimization trajectory (and possibly convergence/final mAP) can differ from a run using the old default. `batch_size="auto"` runs are unaffected, since the auto-batch probe overwrites `grad_accum_steps` with its own recommendation. Restore the previous default:

    ```python
    train_config = TrainConfig(dataset_dir="dataset", grad_accum_steps=4)
    ```

!!! warning "Breaking: optimizer parameter groups are now merged by hyperparameter"

    `get_param_dict` now builds one parameter group per distinct learning-rate/weight-decay combination instead of one group per parameter (`rfdetr-nano` goes from 465 groups to 28). Layer-wise LR decay and per-parameter weight decay are preserved, and the resulting AdamW steps are bit-identical; checkpoints saved with the old per-parameter layout resume automatically.

    If you pass an explicit `lr_scheduler` whose `lr_scheduler_kwargs` include a list sized to a specific parameter-group count (e.g. `LambdaLR`'s per-group `lr_lambda`), resize that list to match the new (smaller) group count.

!!! warning "Breaking: dataset builders require a complete pipeline-option namespace"

    `build_roboflow_from_coco`, `build_roboflow_from_yolo`, and `build_o365_raw` now raise instead of silently substituting a default when the config namespace passed to them is missing `square_resize_div_64`, `segmentation_head`, `multi_scale`, `expanded_scales`, `do_random_resize_via_padding`, `patch_size`, or `num_windows` (`build_o365_raw` doesn't take `segmentation_head` — detection-only).

    Calling these with a complete `TrainConfig`/`ModelConfig` (the normal `.train()`/`RFDETRDataModule` path) is unaffected — this only affects callers who assemble a partial config namespace by hand and pass it to these builders directly. Supply every field on that namespace to fix it:

    ```python
    # Before — missing fields silently fell back to (sometimes wrong) defaults
    build_roboflow_from_coco("train", partial_namespace, model_config.resolution)

    # After — supply every pipeline option the builder needs, matching your
    # model variant's ModelConfig (patch_size varies by variant — 12, 14, or
    # 16 — read it from your ModelConfig rather than hardcoding it)
    partial_namespace.square_resize_div_64 = True
    partial_namespace.segmentation_head = False
    partial_namespace.multi_scale = True
    partial_namespace.expanded_scales = True
    partial_namespace.do_random_resize_via_padding = False
    partial_namespace.patch_size = model_config.patch_size
    partial_namespace.num_windows = model_config.num_windows
    build_roboflow_from_coco("train", partial_namespace, model_config.resolution)
    ```

### Deprecated in v1.10 → Removed in v1.13

!!! note "`eval_ema_only` is deprecated"

    Evaluating only the selected model is the default. The explicit legacy values behave as follows:

    - `TrainConfig(eval_ema_only=True)` preserves EMA-only evaluation and emits a `FutureWarning`.
    - `eval_ema_only=False` is migrated to the old base-plus-EMA behavior and also warns.

    Drop the field from new configurations. Use `eval_base_model=True` if you want the base model evaluated as well; `eval_ema_only=True` still requires `use_ema=True` and conflicts with that opt-in.

    One improvement for existing `eval_ema_only` users: `val/mAP_50_95` is now populated (with the EMA score) instead of staying absent, so monitors pointed at it start receiving values again.

---

## Upgrade 1.8 → 1.9

### Breaking changes

!!! warning "Breaking: `albumentations` and `kornia` extras merged into `augment`"

    **PyPI extras renamed.** Default training/validation/prediction/export augmentations now use torchvision-native transforms, so `[train]` no longer installs Albumentations. Custom CPU (Albumentations) and GPU (Kornia) augmentation both live behind a single new `augment` extra.

    | Old extra                                | New extra               |
    | ---------------------------------------- | ----------------------- |
    | `rfdetr[train]` (implied albumentations) | `rfdetr[train,augment]` |
    | `rfdetr[kornia]`                         | `rfdetr[augment]`       |

    ```bash
    # Before
    pip install 'rfdetr[train]'    # bundled albumentations
    pip install 'rfdetr[kornia]'

    # After
    pip install 'rfdetr[train,augment]'   # custom aug_config or GPU backend
    pip install 'rfdetr[augment]'
    ```

!!! note "`augmentation_backend` values renamed"

    These `augmentation_backend` values are renamed:

    | Old value                   | New value          |
    | --------------------------- | ------------------ |
    | `augmentation_backend="tv"` | `"torchvision"`    |
    | `"albu"`                    | `"albumentations"` |

    The old strings (and `"gpu"`) still work as aliases, so no code changes are required — see [Augmentation Backend Values](../learn/train/augmentations.md#augmentation-backend-values) for the full accepted set.

!!! warning "Breaking: default resize interpolation changed — pixel values and mAP may shift"

    The default resize backend changed from Albumentations (cv2 `INTER_LINEAR`, no antialias) to torchvision (`BILINEAR` + `antialias=True`). Resized pixel values differ slightly from previous versions, and mAP may drift on existing benchmarks. COCO validation and test also switched from Albumentations to torchvision in v1.9.0, so evaluation inputs can change even if you restore the previous training transforms.

    To restore the previous pixel-exact behaviour for training:

    ```bash
    pip install 'rfdetr[augment]'
    ```

    ```python
    from rfdetr.datasets.aug_configs import AUG_CONFIG

    train_config = TrainConfig(dataset_dir="dataset", aug_config=AUG_CONFIG)
    ```

    Installing `rfdetr[augment]` alone is **not** sufficient to pin this behaviour, because the backend is picked from what the machine has. `augmentation_backend="cpu"` (the default) picks Albumentations when it is installed, else Kornia when CUDA and Kornia are both available (releases before 1.12 did not check for CUDA here, see Upgrade 1.11 → 1.12), else torchvision. `"auto"` picks Kornia first when CUDA and Kornia are available, then follows the same order. Identical code can therefore run a different training pipeline on another machine. To pin the default torchvision training pipeline regardless of what is installed, leave `aug_config` unset and use the following setting. `aug_config={}` also stays on torchvision, but turns off the default horizontal flip. A non-empty CPU `aug_config` still uses Albumentations and requires `rfdetr[augment]`.

    ```python
    train_config = TrainConfig(dataset_dir="dataset", augmentation_backend="torchvision")
    ```

    No setting restores Albumentations for validation/test/predict/export — that path is torchvision-only by design, not a configurable default.

### Removed

The following APIs were deprecated in earlier releases and are removed as of v1.9. Update your code before upgrading.

!!! warning "Removed: `rfdetr.util.*` and `rfdetr.deploy.*` import paths"

    Deprecated since v1.6, removed in v1.9. Use the canonical replacements listed in the [Upgrade 1.5 → 1.6](#upgrade-15-16) section.

    ```python
    # These imports now raise ImportError; update to the canonical paths
    from rfdetr.util.coco_classes import COCO_CLASSES  # → rfdetr.assets.coco_classes
    from rfdetr.util.misc import get_rank  # → rfdetr.utilities
    from rfdetr.deploy import export_onnx  # → RFDETR.export(format="onnx")
    ```

!!! warning "Removed: `build_namespace(model_config, train_config)`"

    Deprecated since v1.7, removed in v1.9. Use `build_model_from_config` and `build_criterion_from_config` instead.

!!! warning "Removed: `load_pretrain_weights(nn_model, model_config, train_config)` with `train_config`"

    Deprecated since v1.7, removed in v1.9. Drop the `train_config` positional argument.

!!! warning "Removed: `start_epoch` kwarg in `train()`"

    Deprecated since v1.7, removed in v1.9. PyTorch Lightning resumes automatically via `resume=`.

!!! warning "Removed: `do_benchmark` kwarg in `train()`"

    Deprecated since v1.7, removed in v1.9. Use the `rfdetr.export.benchmark` module instead.

!!! warning "Removed: `callbacks` dict kwarg in `train()`"

    Deprecated since v1.7, removed in v1.9. Pass PTL `Callback` objects directly via the Lightning API instead.

!!! warning "Removed: misplaced config fields"

    The following `TrainConfig` and `ModelConfig` fields moved to their correct config class in v1.7; the deprecated compatibility shims are removed in v1.9. Passing one of these fields on its old config class now raises a pydantic validation error:

    | Field               | Removed from  | Use in        |
    | ------------------- | ------------- | ------------- |
    | `group_detr`        | `TrainConfig` | `ModelConfig` |
    | `ia_bce_loss`       | `TrainConfig` | `ModelConfig` |
    | `segmentation_head` | `TrainConfig` | `ModelConfig` |
    | `num_select`        | `TrainConfig` | `ModelConfig` |
    | `cls_loss_coef`     | `ModelConfig` | `TrainConfig` |

!!! warning "Removed: `RFDETRLarge` silent fallback to deprecated Large config"

    `RFDETRLarge()` no longer catches checkpoint/config incompatibility errors and silently retries with `RFDETRLargeDeprecatedConfig`. Loading legacy deprecated-Large weights through `RFDETRLarge` now raises the original `ValueError`/`RuntimeError` instead of falling back. `RFDETRLargeDeprecated` itself is unaffected — use it directly to load those checkpoints.

    ```python
    # Before (silently retried with the deprecated config and logged a warning)
    model = RFDETRLarge(pretrain_weights="./old_large_checkpoint.pth")

    # After
    from rfdetr import RFDETRLargeDeprecated

    model = RFDETRLargeDeprecated(pretrain_weights="./old_large_checkpoint.pth")
    ```

### Deprecated in v1.9 → Removed in v1.11

!!! note "Deprecated: `RFDETR.optimize_for_inference()` renamed to `RFDETR.inference()`"

    **`optimize_for_inference(compile=..., batch_size=..., dtype=..., inplace=..., compile_backend=...)`** — renamed to `inference()` with the same signature at the time of deprecation. The current factory returns an independent predictor; see [native inference snapshots](#breaking-changes-1-12).

    ```python
    # Before (deprecated)
    model.optimize_for_inference(dtype=torch.float16)

    # v1.9 through v1.11
    model.inference(dtype=torch.float16)
    detections = model.predict("image.jpg")

    # v1.12 and later
    predictor = model.inference(dtype=torch.float16)
    detections = predictor.predict("image.jpg")
    ```

!!! note "Deprecated: `TrainConfig.lr_drop` and `TrainConfig.lr_min_factor`"

    **`lr_drop` / `lr_min_factor`** — pass them through `lr_scheduler_kwargs` instead. What the old fields do depends on the scheduler:

    - `"step"` / `"cosine"` (managed presets): the fields are still folded into `lr_scheduler_kwargs` (with a `FutureWarning`).
    - An explicit scheduler: the fields are inert and warn.

    ```python
    # Before (deprecated)
    TrainConfig(dataset_dir="dataset", lr_scheduler="step", lr_drop=80, lr_min_factor=0.1)

    # After
    TrainConfig(dataset_dir="dataset", lr_scheduler="step", lr_scheduler_kwargs={"lr_drop": 80, "min_factor": 0.1})
    ```

---

## Upgrade 1.7 → 1.8

### Breaking changes

!!! note "Breaking in v1.8.2: default keypoint schema changed to active-first `[17]`"

    New checkpoints created from v1.8.2 onwards use `class_id=0` for person. Legacy `[0, 17]` checkpoints are still supported — RF-DETR auto-detects the schema from the checkpoint at load time.

    If your post-processing code offsets class IDs by 1 (common for background-first models), update it:

    ```python
    # Before (background-first [0, 17]: person was at class_id=1)
    class_name = "person" if detection.class_id == 1 else "other"

    # After (active-first [17]: person is at class_id=0)
    class_name = "person" if detection.class_id == 0 else "other"
    ```

    Use `detection.data["class_name"]` for schema-agnostic name resolution.

!!! warning "Breaking: `rfdetr.datasets.aug_config` renamed to `rfdetr.datasets.aug_configs`"

    The augmentation config module was renamed (singular → plural). If you import from it directly:

    ```python
    # Before
    from rfdetr.datasets.aug_config import AUG_AGGRESSIVE

    # After
    from rfdetr.datasets.aug_configs import AUG_AGGRESSIVE
    ```

    All preset constants (`AUG_AGGRESSIVE`, `AUG_CONSERVATIVE`, etc.) are unchanged.

!!! warning "Breaking: `supervision>=0.29.0` now required"

    Required for `sv.KeyPoints` support. `pip install rfdetr==1.8.0` pulls this automatically. If another dependency pins `supervision<0.29.0`, resolve the conflict manually.

!!! warning "Breaking: `pyDeprecate` constraint narrowed to `>=0.9,<0.10`"

    Was `>=0.6,<0.8`. If another package pins an older version, resolve with:

    ```bash
    pip install "rfdetr==1.8.0" "pyDeprecate>=0.9,<0.10"
    ```

---

## Upgrade 1.6 → 1.7

### Breaking changes

!!! warning "Breaking: `peft` removed from the default install"

    LoRA fine-tuning now requires the `lora` extra. If you use LoRA adapters during training, update your install command.

    ```bash
    # Before
    pip install rfdetr

    # After
    pip install 'rfdetr[lora]'
    ```

!!! warning "Breaking: `predict()` stores source image in `detections.metadata`"

    **`predict()` stores the source image in `detections.metadata`, not `detections.data`.**

    ```python
    # Before (1.6.4 and earlier)
    source = detections.data["source_image"]

    # After
    source = detections.metadata["source_image"]
    ```

!!! warning "Breaking: `pyDeprecate` constraint changed to `>=0.6,<0.8`"

    Was `>=0.3,<0.6`. If another package pins an older version, resolve with:

    ```bash
    pip install "rfdetr==1.7.0" "pyDeprecate>=0.6,<0.8"
    ```

### Deprecated in v1.7 → Remove in v1.9

!!! note "Deprecated: `build_namespace()` split into two functions"

    **`build_namespace(model_config, train_config)`** — use `build_model_from_config` or `build_criterion_from_config` instead.

    ```python
    # Before (deprecated)
    from rfdetr.models import build_namespace

    ns = build_namespace(model_config, train_config)

    # After
    from rfdetr.models import build_model_from_config, build_criterion_from_config

    model = build_model_from_config(model_config)
    criterion = build_criterion_from_config(model_config, train_config)
    ```

!!! note "Deprecated: `load_pretrain_weights()` no longer takes `train_config`"

    **`load_pretrain_weights(nn_model, model_config, train_config)`** — drop the `train_config` positional argument.

    ```python
    # Before (deprecated)
    from rfdetr.models import load_pretrain_weights

    load_pretrain_weights(nn_model, model_config, train_config)

    # After
    from rfdetr.models import load_pretrain_weights

    load_pretrain_weights(nn_model, model_config)
    ```

!!! note "Deprecated: config fields moved between `ModelConfig` and `TrainConfig`"

    **Config fields placed in the wrong config object.** Move them as shown:

    | Field               | Was in        | Move to       |
    | ------------------- | ------------- | ------------- |
    | `group_detr`        | `TrainConfig` | `ModelConfig` |
    | `ia_bce_loss`       | `TrainConfig` | `ModelConfig` |
    | `segmentation_head` | `TrainConfig` | `ModelConfig` |
    | `num_select`        | `TrainConfig` | `ModelConfig` |
    | `cls_loss_coef`     | `ModelConfig` | `TrainConfig` |

    ```python
    # Before (deprecated)
    train_config = TrainConfig(dataset_dir="dataset", group_detr=13, cls_loss_coef=2.0)

    # After
    from rfdetr.config import RFDETRSmallConfig

    model_config = RFDETRSmallConfig(group_detr=13)
    train_config = TrainConfig(dataset_dir="dataset", cls_loss_coef=2.0)
    ```

### Deprecated in v1.7 → Remove in v2.0

!!! note "Deprecated: `RFDETRBase` replaced by size-specific classes"

    **`RFDETRBase`** defaulted to the small variant and is replaced by size-specific classes. Choose the variant that matches your previous model size. If you used `RFDETRBase()` without arguments, switch to `RFDETRSmall()`.

    ```python
    # Before (deprecated)
    from rfdetr import RFDETRBase

    model = RFDETRBase()

    # After — pick one
    from rfdetr import RFDETRNano, RFDETRSmall, RFDETRMedium, RFDETRLarge

    model = RFDETRSmall()
    ```

!!! note "Deprecated: `RFDETRSegPreview` replaced by size-specific segmentation classes"

    **`RFDETRSegPreview`** defaulted to the small variant and is replaced by size-specific segmentation classes. If you used `RFDETRSegPreview()` without arguments, switch to `RFDETRSegSmall()`.

    ```python
    # Before (deprecated)
    from rfdetr import RFDETRSegPreview

    model = RFDETRSegPreview()

    # After — pick one
    from rfdetr import RFDETRSegNano, RFDETRSegSmall, RFDETRSegMedium, RFDETRSegLarge

    model = RFDETRSegSmall()
    ```

---

## Upgrade 1.5 → 1.6

### Breaking changes

!!! warning "Breaking: `transformers` minimum version raised to `>=5.1.0`"

    **`transformers` minimum version raised to `>=5.1.0,<6.0.0`.**

    Projects pinned to `transformers<5.0.0` must upgrade. If upgrading is not possible, pin `rfdetr<1.6.0`.

    ```bash
    pip install 'transformers>=5.1.0,<6.0.0'
    ```

!!! warning "Breaking: PyPI extras renamed"

    **PyPI extras renamed.**

    Update your `pip install` commands and `requirements*.txt` files.

    | Old extra            | New extra         |
    | -------------------- | ----------------- |
    | `rfdetr[metrics]`    | `rfdetr[loggers]` |
    | `rfdetr[onnxexport]` | `rfdetr[onnx]`    |

    ```bash
    # Before
    pip install 'rfdetr[metrics]'
    pip install 'rfdetr[onnxexport]'

    # After
    pip install 'rfdetr[loggers]'
    pip install 'rfdetr[onnx]'
    ```

!!! warning "Breaking: `draw_synthetic_shape()` now returns a tuple"

    **`draw_synthetic_shape()` now returns `(image, polygon)` instead of `image`.**

    Update every call site that unpacks only the image.

    ```python
    # Before
    img = draw_synthetic_shape(...)

    # After
    img, polygon = draw_synthetic_shape(...)
    ```

### Deprecated in v1.6 → Removed in v1.8

!!! note "Deprecated: `simplify` and `force` arguments in `RFDETR.export()`"

    **`RFDETR.export(..., simplify=..., force=...)`** — both arguments are no-ops. Remove them from your calls.

    ```python
    # Before (deprecated)
    model.export("model.onnx", simplify=True, force=True)

    # After
    model.export("model.onnx")
    ```

### Deprecated in v1.6 → Remove in v1.9

!!! note "Deprecated: `rfdetr.util.*` and `rfdetr.deploy.*` import paths"

    Backward-compatibility shims are still active but emit `DeprecationWarning` on import. Replace with the canonical paths listed in the table below.

    | Deprecated module                 | Canonical replacement              |
    | --------------------------------- | ---------------------------------- |
    | `rfdetr.util.coco_classes`        | `rfdetr.assets.coco_classes`       |
    | `rfdetr.util.misc`                | `rfdetr.utilities`                 |
    | `rfdetr.util.logger`              | `rfdetr.utilities.logger`          |
    | `rfdetr.util.box_ops`             | `rfdetr.utilities.box_ops`         |
    | `rfdetr.util.files`               | `rfdetr.utilities.files`           |
    | `rfdetr.util.package`             | `rfdetr.utilities.package`         |
    | `rfdetr.util.get_param_dicts`     | `rfdetr.training.param_groups`     |
    | `rfdetr.util.drop_scheduler`      | `rfdetr.training.drop_schedule`    |
    | `rfdetr.util.visualize`           | `rfdetr.visualize.data`            |
    | `rfdetr.deploy`                   | `rfdetr.export`                    |
    | `rfdetr.models.segmentation_head` | `rfdetr.models.heads.segmentation` |

    **Examples:**

    ```python
    # Before (deprecated)
    from rfdetr.util.coco_classes import COCO_CLASSES
    from rfdetr.util.misc import get_rank, get_world_size, is_main_process, save_on_master
    from rfdetr.util.logger import get_logger
    from rfdetr.util.box_ops import box_cxcywh_to_xyxy, generalized_box_iou
    from rfdetr.util.get_param_dicts import get_param_dict
    from rfdetr.util.drop_scheduler import drop_scheduler
    from rfdetr.util.visualize import save_gt_predictions_visualization
    from rfdetr.deploy import export_onnx
    from rfdetr.models.segmentation_head import SegmentationHead

    # After
    from rfdetr.assets.coco_classes import COCO_CLASSES
    from rfdetr.utilities.distributed import get_rank, get_world_size, is_main_process, save_on_master
    from rfdetr.utilities.logger import get_logger
    from rfdetr.utilities.box_ops import box_cxcywh_to_xyxy, generalized_box_iou
    from rfdetr.training.param_groups import get_param_dict
    from rfdetr.training.drop_schedule import drop_scheduler
    from rfdetr.visualize.data import save_gt_predictions_visualization
    from rfdetr.export._onnx.exporter import OnnxExporter  # see Upgrade 1.10 → 1.11
    from rfdetr.models.heads.segmentation import SegmentationHead
    ```

---

## Upgrade 1.4 → 1.5

### Breaking changes

!!! warning "Breaking: `ModelConfig` rejects unknown keyword arguments"

    **`ModelConfig` now raises `ValidationError` on unknown keyword arguments.**

    Previously, unrecognised fields were silently ignored. Remove or rename any unrecognised keys you pass to `ModelConfig(...)`.

    ```python
    # Before — silently accepted
    config = ModelConfig(unknown_field=True)

    # Now raises ValidationError — remove the unknown key
    config = ModelConfig()
    ```

### Deprecated in v1.5 → Removed in v1.7

!!! note "Deprecated: `OPEN_SOURCE_MODELS` replaced by `ModelWeights` enum"

    **`OPEN_SOURCE_MODELS` constant** — use the `ModelWeights` enum instead. A `DeprecationWarning` is emitted on access. See the [API reference](../reference/rfdetr.md) for available enum values.

    ```python
    # Before (deprecated)
    from rfdetr import OPEN_SOURCE_MODELS

    # After
    from rfdetr.assets.model_weights import ModelWeights
    ```
