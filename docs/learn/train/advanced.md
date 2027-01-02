---
description: Advanced RF-DETR training with resume, early stopping, multi-GPU DDP, gradient checkpointing, and memory optimization for large models.
---

# Advanced Training

This page covers advanced training topics including resuming training, early stopping, multi-GPU training, and memory optimization techniques.

!!! tip "PTL API for deeper customisation"

    All examples on this page use the `RFDETR.train()` high-level API. For custom callbacks, non-default loggers, and fine-grained distributed training control, see the [Custom Training API](customization.md) guide.

## FP8 Training on NVIDIA CUDA

FP8 is an opt-in training mode for supported NVIDIA GPUs. RF-DETR uses Lightning's built-in Transformer Engine precision plugin; no custom accelerator is needed. Eligible layers use FP8 computation with BF16 weights. Installing the `cuda` extra alone does not change training precision: `amp_dtype` still defaults to `"auto"`. The optional Transformer Engine-aware CUDA-graph path is separate from Lightning's precision plugin and is described in [CUDA Graph Training](#cuda-graph-training).

### Install the CUDA extra

The `cuda` extra installs `transformer-engine[pytorch]>=2.19,<3` on Linux x86-64. The upstream framework extra is named `pytorch`, not `torch`. Transformer Engine does not support Apple MPS; the dependency is skipped on macOS and other platforms outside this extra's platform marker. Ordinary CUDA and MPS training do not need this extra.

1. Install CUDA-enabled PyTorch for your driver and CUDA environment using the [PyTorch installation instructions](https://pytorch.org/get-started/locally/).

2. Install the [Transformer Engine prerequisites](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/installation.html), including CUDA toolkit headers, cuDNN, and the compiler needed to build its PyTorch extension. A GPU driver alone is insufficient. NVIDIA documents CUDA 12.8 or later for Blackwell.

3. Install RF-DETR's training and CUDA extras into that same environment:

    ```bash
    python -m pip install --progress-bar on --no-build-isolation 'rfdetr[train,cuda]'
    python -m pip install --progress-bar on 'jedi>=0.18'
    python -m pip check
    ```

    With `uv`, use `uv pip install --no-build-isolation 'rfdetr[train,cuda]'`. From a local RF-DETR checkout, replace `rfdetr[train,cuda]` with `.[train,cuda]`. Restart the notebook kernel after installing or replacing compiled dependencies.

!!! warning "Match the CUDA core library to your environment"

    Successful package resolution does not validate CUDA toolkit, driver, or PyTorch ABI compatibility. Our historical dependency-resolution check selected `transformer-engine-cu13` for Transformer Engine 2.18.0; do not treat that old lock outcome as a promise for every environment, and do not assume a CUDA 12 PyTorch build selects CUDA 12 in that older resolver path.

    The tested Transformer Engine 2.19 PyTorch installer derives its core CUDA major from `torch.version.cuda`, but you must still verify the resolved package, toolkit, driver, cuDNN, and ABI together. Adding a second core library alone does not establish compatibility with the PyTorch extension.

The Transformer Engine-aware FP8 graph path was tested with Transformer Engine 2.19.0 and uses the current named-argument API of [`make_graphed_callables`](https://docs.nvidia.com/deeplearning/transformer-engine/api/pytorch.html#transformer_engine.pytorch.make_graphed_callables). Install it through RF-DETR's existing `cuda` extra; the tested 2.19 PyTorch installer derives its core CUDA major from `torch.version.cuda`, so this guide adds no separate core wheel or CUDA-version override.

The PyTorch extension is compiled against the active CUDA toolkit, cuDNN, driver, and C++ ABI; a wheel resolving successfully does not prove that those components match. Follow [NVIDIA's Transformer Engine prerequisites](https://docs.nvidia.com/deeplearning/transformer-engine/installation.html), use the same environment as RF-DETR, and restart the kernel after installing compiled dependencies.

### Verify and enable FP8

Check the environment before starting a long run. Importing the PyTorch extension verifies more than importing the top-level metapackage:

```python
from importlib.metadata import version

import torch
import transformer_engine.pytorch

print("Transformer Engine:", version("transformer-engine"))
print("PyTorch:", torch.__version__)
print("PyTorch CUDA build:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
```

These checks establish import and device availability, not FP8 kernel compatibility. Run a short training job that reaches validation and training shutdown before committing to a longer run:

```python
from rfdetr import RFDETRSmall

model = RFDETRSmall()
model.train(
    dataset_dir="path/to/small/coco-format-dataset",
    output_dir="output/fp8-smoke",
    epochs=1,
    batch_size=4,
    amp_dtype="fp8",
    use_ema=True,
    run_test=True,
)
```

FP8 requires an explicit integer `batch_size`; `batch_size="auto"` is rejected because its probe does not exercise Transformer Engine layers. Choose a smaller micro-batch and adjust `grad_accum_steps` manually when needed.

An explicit `amp_dtype="fp8"` takes precedence over the deprecated `ModelConfig.amp=False` setting. CPU, MPS, TPU/XLA, FSDP, and DeepSpeed combinations are rejected; use DDP for supported multi-GPU FP8 training.

### Troubleshooting FP8

| Symptom                                                              | Meaning and action                                                                                                                                                                                                                             |
| -------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Missing `transformer_engine` requirement or empty metapackage        | Install the `cuda` extra in the active Python environment. The PyTorch extension is required; the bare metapackage is insufficient.                                                                                                            |
| Missing CUDA headers, undefined symbols, or extension import failure | Verify toolkit, cuDNN, driver, and PyTorch/Transformer Engine build compatibility using NVIDIA's installation guide.                                                                                                                           |
| Missing JAX extension warning                                        | RF-DETR uses the PyTorch extension. JAX support is not required for this training path; verify `import transformer_engine.pytorch` succeeds.                                                                                                   |
| Linear-layer dimensions are not divisible by 8 and 16                | Lightning skips incompatible layers. This warning is nonfatal and means FP8 coverage is partial. Do not change class counts or output shapes just to suppress it.                                                                              |
| Model summary says Transformer Engine precision is unsupported       | The displayed parameter-memory estimate is a fallback estimate, not measured GPU memory.                                                                                                                                                       |
| EMA tensor dtype/device mismatch during updates                      | Update RF-DETR to a revision that initializes EMA after Lightning precision conversion. This was an integration bug, not an FP8 hardware limitation.                                                                                           |
| Pickled Transformer Engine extra-state refusal at training shutdown  | Update RF-DETR to a revision containing the EMA extra-state fix. EMA transfers exclude serialized `_extra_state` while retaining weights, buffers, and counters. Do not enable `NVTE_ALLOW_UNSAFE_PICKLE_EXTRA_STATE` as a routine workaround. |

EMA checkpoint transfers intentionally omit FP8 scaling history; they do not promise bitwise continuation of that history. Full trainer checkpoints and regular non-EMA checkpoints have separate loading paths. Validate the specific resume, inference, and export workflow you need before relying on it for a long experiment.

### Measure the benefit

Compare `amp_dtype="fp8"` with `amp_dtype="bf16"` on the same GPU, model, dataset, resolution, physical batch size, gradient accumulation, and EMA settings. Use separate output directories, exclude warm-up from step timing, and include validation/checkpoint overhead when comparing whole epochs. Record peak GPU memory and validation accuracy as well as throughput. Smaller models or input-bound workloads may see no speedup or a slowdown; faster FP8 matrix operations do not guarantee a faster epoch.

## Resume Training

You can resume training from a previously saved full checkpoint by passing the path to `last.ckpt` using the `resume` argument. This is useful when training is interrupted or you want to continue fine-tuning an already partially trained model.

The training loop will automatically load:

- Model weights
- Optimizer state
- Learning rate scheduler state
- Training epoch number

!!! warning "Resuming older checkpoints with a 3-channel input stem"

    With `num_channels != 3`, resuming a checkpoint that still has a 3-channel stem raises `ValueError`, even if the original run specified another channel count. Start a fresh run with `pretrain_weights` set to the checkpoint path to adapt the stem. The optimizer, scheduler and epoch count start over. See the 1.12 → 1.13 upgrade guide.

The optimizer's moments and the schedule's progress carry over, except that the optimizer state of positional embeddings resized to a different grid is reset. Its learning rates and weight decay follow the order defaults, then the checkpoint, then what you pass: an `lr`, `lr_encoder`, `lr_vit_layer_decay`, `lr_component_decay` or `weight_decay` you set to a new value replaces the checkpoint's, and one you leave out keeps the value the checkpoint records.

Only the parameter groups a setting you pass feeds change; the others keep the learning rate and weight decay their saved optimizer holds, even where the recorded settings say otherwise. A group a setting you pass feeds is rebuilt from all the settings that feed it, so one you leave out (the decoder's rate is `lr * lr_component_decay`, for one) comes from the checkpoint's recorded settings there.

A new `lr` becomes the base the schedule scales: a schedule without an absolute floor that had decayed to 40% of the old `lr` continues at 40% of the new one, and the floor of a `CosineAnnealingLR`, alone or after the warmup ramp (`eta_min`), or of a `ReduceLROnPlateau` (`min_lr`) stays where the checkpoint's scheduler has it, while the base moves. For a supported scheduler composition, a group saved at a base of zero, or at its cosine's `eta_min`, restarts at its configured base, wherever the schedule stands.

Scheduler and optimizer keyword arguments you change on resume are overridden by the restored state, except for the managed `step` and `cosine` presets, which are rebuilt from the current settings. A scheduler that sets its own learning rates from `lr_scheduler_kwargs`, such as `OneCycleLR` or `CyclicLR`, ignores `lr` as it does in a fresh run, and a `ReduceLROnPlateau` checkpoint written by an earlier release restarts at a changed learning rate instead of keeping its reductions.

A change that merges or splits parameter groups, such as `weight_decay` to or from `0`, does not fit the saved optimizer state, and loading the checkpoint fails. Resuming logs which values came from the checkpoint and which you set.

An explicitly supplied optimizer setting wins even when it equals the default. Every key supplied in a complete Python or JSON mapping is explicit; remove optimizer keys you want to inherit from the checkpoint. The CLI tracks the keys supplied in arguments or configuration files before adding defaults.

A cosine wrapped in a single-member `ChainedScheduler` keeps its absolute floor too. Changing learning rates for a multi-member chain with an active nonzero cosine floor is unsupported and raises before changing optimizer or scheduler state; resuming that chain with unchanged learning rates or only a weight-decay override remains supported.

Resuming rewrites `training_config.json` in `output_dir` with the resumed run's own configuration — once when the run starts and again when it finishes — so a previous run's copy in that directory is replaced as soon as the resumed run begins.

Both this file and the checkpoints the resumed run writes record the settings above, but a setting you leave out is recorded as the checkpoint states it, which differs from what the optimizer trains with when the checkpoint recorded stale settings; with a `resume` that names no checkpoint file, such as `"last"`, or one that cannot be read ahead of training, only the checkpoints do.

A `last.ckpt` written before rfdetr 1.11.1 does not record the settings it was trained with: resumed without any of them passed, it keeps its saved values while the files record the defaults; with one passed, that one applies and the ones you leave out take their defaults in the parameter groups it feeds, with a warning naming them.

!!! warning "Lightweight checkpoints resume without optimizer/scheduler state"

    The above applies to the trainer's own full checkpoints (`last.ckpt`, `checkpoint_<epoch>.ckpt`). The best-model tracker can also write lighter `.pth` files — `checkpoint_best_regular.pth`, `checkpoint_best_ema.pth`, `checkpoint_best_total.pth`, `last_ema.pth` — that intentionally omit optimizer/scheduler state to stay small.

    By default, only EMA weights are validated, so `checkpoint_best_total.pth` uses the best EMA checkpoint. The regular checkpoint is written only when `eval_base_model=True` or EMA is disabled. The two scores are compared only when both models are validated.

    New files with matching configured callbacks can restore callback state (EMA and early stopping). Best-score tracking additionally requires `output_dir` to be the exact directory where the checkpoint was written. Files created before callback-state persistence (or with an empty callback section) restart callback state.

    The optimizer and LR scheduler always start cold. A lightweight checkpoint is recognized by these four file names only: under one of them it must pass the restricted metadata read before training starts or writes a configuration.

    A renamed copy is resumed like a full trainer checkpoint: no warning about the cold optimizer is logged, `training_config.json` is rewritten first, and the PyTorch Lightning checkpoint load inside training decides whether the file can be read. Use a lightweight file with supported metadata under its original name, or pass the corresponding full trainer checkpoint when you need optimizer and scheduler continuity.

=== "Object Detection"

    ```python
    from rfdetr import RFDETRMedium

    model = RFDETRMedium()

    model.train(
        dataset_dir="path/to/dataset",
        epochs=100,
        batch_size=4,
        grad_accum_steps=4,
        lr=1e-4,
        output_dir="output",
        resume="output/last.ckpt",
    )
    ```

=== "Image Segmentation"

    ```python
    from rfdetr import RFDETRSegMedium

    model = RFDETRSegMedium()

    model.train(
        dataset_dir="path/to/dataset",
        epochs=100,
        batch_size=4,
        grad_accum_steps=4,
        lr=1e-4,
        output_dir="output",
        resume="output/last.ckpt",
    )
    ```

!!! tip "Resume vs Pretrain Weights"

    - Use `resume="last.ckpt"` to continue training with optimizer state
    - Use `pretrain_weights="output/checkpoint_best_total.pth"` when initializing a model to start fresh training from those weights

---

## Early Stopping

Early stopping monitors the validation task metric selected by `best_model_metric` and halts training if improvements remain below a threshold for a set number of validation checks. Patience counts checks, not epochs: with `eval_interval=N` only validated epochs count, and the first `skip_best_epochs` epochs are ignored (default `0`, `10` for keypoint models).

The monitored metric depends on the model:

| Setting                             | Detection | Segmentation | Keypoint         |
| ----------------------------------- | --------- | ------------ | ---------------- |
| `best_model_metric="map"` (default) | box mAP   | mask mAP     | COCO keypoint AP |
| `best_model_metric="mar"`           | box mAR   | box mAR      | keypoint mAR     |

mAR for detection and segmentation is evaluated using the configured `eval_max_dets` limit, while keypoint mAR uses fixed COCO `maxDets=20`.

### Basic Usage

=== "Object Detection"

    ```python
    from rfdetr import RFDETRMedium

    model = RFDETRMedium()

    model.train(
        dataset_dir="path/to/dataset",
        epochs=100,
        batch_size=4,
        grad_accum_steps=4,
        lr=1e-4,
        output_dir="output",
        early_stopping=True,
    )
    ```

=== "Image Segmentation"

    ```python
    from rfdetr import RFDETRSegMedium

    model = RFDETRSegMedium()

    model.train(
        dataset_dir="path/to/dataset",
        epochs=100,
        batch_size=4,
        grad_accum_steps=4,
        lr=1e-4,
        output_dir="output",
        early_stopping=True,
    )
    ```

### Configuration Options

| Parameter                  | Default | Description                                                        |
| -------------------------- | ------- | ------------------------------------------------------------------ |
| `early_stopping_patience`  | 10      | Validation checks without improvement before stopping              |
| `early_stopping_min_delta` | 0.001   | Minimum metric change to count as improvement                      |
| `early_stopping_use_ema`   | False   | Use EMA model metrics for comparisons                              |
| `best_model_metric`        | "map"   | Metric family for best checkpoint / early stopping: "map" or "mar" |

### Advanced Example

```python
model.train(
    dataset_dir="path/to/dataset",
    epochs=200,
    early_stopping=True,
    early_stopping_patience=15,  # Wait 15 epochs before stopping
    early_stopping_min_delta=0.005,  # Require 0.5% validation metric improvement
    early_stopping_use_ema=True,  # Track EMA model performance
)
```

### How It Works

1. On each validated epoch after the first `skip_best_epochs`, the validation task metric is read
2. If the selected metric improves by more than `early_stopping_min_delta`, the patience counter resets
3. Otherwise, the counter increments, even if a smaller improvement saves a new best checkpoint
4. When patience counter reaches `patience`, training stops
5. When a best checkpoint is produced, `checkpoint_best_total.pth` is written from it when training ends and loaded into the model, so `predict()` and `export()` after `train()` use the selected epoch. A fast development run or a run without a best checkpoint retains the weights training ended with.

![Illustration with patience 5. Training loss keeps falling while validation loss reaches a low at epoch 6 and then rises. Checkpoint tags mark new lows. The counter resets only when the improvement exceeds min_delta. After five checks without such an improvement, training stops and the best weights are kept as checkpoint_best_total.pth. RF-DETR monitors the selected validation metric (mAP by default, or mAR), shown here as loss for illustration.](../../assets/early-stopping.svg){ loading=lazy }

```
Epoch 10: <selected-metric> = 0.450 (best: 0.450) - counter: 0
Epoch 11: <selected-metric> = 0.455 (best: 0.455) - counter: 0 (improved)
Epoch 12: <selected-metric> = 0.454 (best: 0.455) - counter: 1 (no improvement)
Epoch 13: <selected-metric> = 0.453 (best: 0.455) - counter: 2
...
Epoch 21: <selected-metric> = 0.452 (best: 0.455) - counter: 10 → STOP
```

---

## Multi-GPU Training

RF-DETR's training stack is built on PyTorch Lightning, so multi-GPU and multi-node training use the Lightning `Trainer` strategies directly. You can start multi-GPU runs through the high-level API or by using the Lightning primitives explicitly.

### Using RFDETR.train() with multiple GPUs

Create a training script and launch it with `torchrun`:

```python
# train.py
from rfdetr import RFDETRMedium

model = RFDETRMedium()

model.train(
    dataset_dir="path/to/dataset",
    epochs=100,
    batch_size=4,  # per-GPU batch size
    grad_accum_steps=1,
    lr=1e-4,
    output_dir="output",
    devices="auto",  # required — see note below
)
```

```bash
torchrun --nproc_per_node=4 train.py
```

!!! warning "Pass `devices=` explicitly"

    With the defaults `devices=1`, `num_nodes=1` and `strategy="auto"`, `torchrun` can start independent single-device runs. For DDP under `torchrun`, Lightning raises `ValueError` if the number of devices per node times `num_nodes` differs from the launched world size.

    Pass `devices="auto"` to use all GPUs visible to the process, or pass an explicit integer (e.g. `devices=4`). These values are forwarded to `build_trainer` via `**trainer_kwargs`:

    ```python
    model.train(
        dataset_dir="path/to/dataset",
        epochs=100,
        batch_size=4,
        grad_accum_steps=1,
        lr=1e-4,
        output_dir="output",
        devices="auto",  # or devices=4
    )
    ```

### Batch Size with Multiple GPUs

When using multiple GPUs, your effective batch size is multiplied by the number of GPUs:

```
effective_batch_size = batch_size × grad_accum_steps × num_gpus
```

**Example configurations for effective batch size of 16:**

| GPUs | `batch_size` | `grad_accum_steps` | Effective |
| ---- | ------------ | ------------------ | --------- |
| 1    | 4            | 4                  | 16        |
| 2    | 4            | 2                  | 16        |
| 4    | 4            | 1                  | 16        |
| 8    | 2            | 1                  | 16        |

!!! warning "Adjust for GPU count"

    When switching between single and multi-GPU training, remember to adjust `batch_size` and `grad_accum_steps` to maintain the same effective batch size.

### Multi-Node Training

For two nodes with eight GPUs each, set `devices=8` and `num_nodes=2` in the `model.train()` call in `train.py`. Launch 16 processes across the two nodes with these `torchrun` flags:

```bash
torchrun \
    --nproc_per_node=8 \
    --nnodes=2 \
    --node_rank=0 \
    --master_addr="192.168.1.1" \
    --master_port=1234 \
    train.py
```

Run this command on each node, changing `--node_rank` accordingly.

### Keypoint / Pose models

Keypoint models (`RFDETRKeypointPreview`) train under `DistributedDataParallel` on multiple GPUs and multiple nodes exactly like detection models — build a script and launch it with `torchrun`, setting `devices=` (e.g. `"auto"` or an integer like `8`):

```python
# train_pose.py
from rfdetr import RFDETRKeypointPreview

model = RFDETRKeypointPreview()

model.train(
    dataset_dir="path/to/keypoint-dataset",
    epochs=100,
    batch_size=2,  # per-GPU batch size
    grad_accum_steps=1,  # see note below for multi-GPU accumulation behavior
    lr=1e-4,
    output_dir="output",
    devices="auto",  # or devices=8
)
```

```bash
torchrun --nproc_per_node=8 train_pose.py
```

!!! note "Gradient accumulation on multi-GPU keypoint training"

    Keypoint models use **manual optimization** so the per-step box-count loss normalization is computed over the full accumulated batch. Intermediate microbatches accumulate gradients locally on each rank. The backward pass that closes the accumulation window synchronizes the full accumulated gradient before the optimizer step, avoiding redundant DDP reductions while preserving full-effective-batch normalization.

    Sharded strategies (FSDP / DeepSpeed) are **not** supported for keypoint models — use `ddp` (or `strategy="auto"` with `devices > 1`).

### Advanced multi-GPU options (PTL API)

For fine-grained control over strategy, sync batch norm, precision, and other distributed settings, use the Lightning API directly.

→ **[Multi-GPU with the PTL API](customization.md#multi-gpu-training)**

---

## Custom Augmentations

The `augmentation_backend` setting selects the pipeline:

- `augmentation_backend="cpu"` (default): prefers Albumentations. If Albumentations is missing, RF-DETR uses Kornia when installed with CUDA available and torchvision otherwise. When Albumentations is selected and `aug_config` is omitted, RF-DETR uses `AUG_CONFIG`.
- `augmentation_backend="torchvision"`: pass it and omit `aug_config` to pin torchvision.

The two optional backends are:

- **CPU:** [Albumentations](https://albumentations.ai/) integration, with access to over 70 image transformations optimized for object detection.
- **GPU (`augmentation_backend="kornia"` or `"auto"` with CUDA and Kornia installed):** [Kornia](https://kornia.readthedocs.io/) integration, applying augmentations on-batch on the GPU instead of per-sample on CPU workers. Rotations, shears and pixel translations are the exception: `Rotate`, `ShiftScaleRotate`, `Perspective` and an `Affine` that rotates, shears or sets `translate_px` run per image on the CPU before the resize, together with every entry listed before the last of them. With `AUG_AGGRESSIVE`, only `ColorJitter` runs on the GPU.

Both optional backends share the same `aug_config` dictionary format. See [Augmentation Backend Values](augmentations.md#augmentation-backend-values) for the full set of accepted `augmentation_backend` strings. Use `"torchvision"` to pin the default stack. A non-empty `aug_config` still uses Albumentations with this setting and requires `rfdetr[augment]`. Install the optional augmentation extra before using custom `aug_config` dictionaries or the built-in presets:

```bash
pip install "rfdetr[train,augment]"
```

→ **[Complete Augmentation Guide](augmentations.md)** - Configuration examples, best practices, troubleshooting, and advanced topics.

### Quick Start

Pass an `aug_config` dictionary to `model.train()`. Each key is an Albumentations transform name; the value is a dict of keyword arguments for that transform:

```python
from rfdetr import RFDETRMedium

model = RFDETRMedium()

model.train(
    dataset_dir="path/to/dataset",
    epochs=100,
    batch_size=4,
    grad_accum_steps=4,
    lr=1e-4,
    output_dir="output",
    aug_config={
        "HorizontalFlip": {"p": 0.5},
        "VerticalFlip": {"p": 0.5},
        "Rotate": {"limit": 45, "p": 0.5},
    },
)
```

Use a built-in preset by importing it from `rfdetr.datasets.aug_configs`:

```python
from rfdetr.datasets.aug_configs import AUG_CONSERVATIVE, AUG_AGGRESSIVE, AUG_AERIAL, AUG_INDUSTRIAL

model.train(dataset_dir="path/to/dataset", aug_config=AUG_AGGRESSIVE)
```

With `num_channels=4`, avoid `AUG_AGGRESSIVE` because its `ColorJitter` transform rejects four-channel images.

Passing `aug_config={}` skips the default augmentation preset and horizontal flip. The torchvision resize pipeline can still apply a random crop when `scale_jitter=True` (the default). To disable the preset, flip and crop together, set both options.

```python
model.train(dataset_dir="path/to/dataset", aug_config={}, scale_jitter=False)
```

To remove only the random crop and keep the default transforms, set `scale_jitter=False` on its own.

```python
model.train(dataset_dir="path/to/dataset", scale_jitter=False)
```

Geometric transforms in `aug_config` can still clip boxes near image borders.

---

## COCO Evaluation Backends

RF-DETR computes validation and test mAP through a pluggable COCO evaluator, selected by `eval_backend`. Five backends ship with `rfdetr[train]` and return identical metrics — they differ only in how fast `compute()` runs and when the matching happens, never in the numbers they report:

| `eval_backend`        | Notes                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| --------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `"vernier"` (default) | [vernier](https://pypi.org/project/vernier/) — fastest measured backend: 2.6× faster than `"ufcoco"` for boxes, 5.3× for boxes and masks. Requires a box on every annotation — an `iou_type` without `"bbox"` is rejected at construction, not at `compute()`.                                                                                                                                                                                                                                                                                            |
| `"hotcoco"`           | [hotcoco](https://pypi.org/project/hotcoco/) — Rust evaluator, several times faster than `"faster_coco_eval"`.                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `"hotcoco_streaming"` | The same evaluator as `"hotcoco"` in a different execution mode, best-effort with fallback: hotcoco's `StreamingEval` matches each validation batch as it arrives, so the end-of-epoch step only accumulates and summarizes. Costs more CPU time in total for box-only runs. It keeps the stored evaluation state for the fallback and adds the stream's matching state during the epoch, but skips the full COCO dataset build at the end; peak memory has not been measured. Single-process only; elsewhere it evaluates in one batch like `"hotcoco"`. |
| `"ufcoco"`            | [ultrafast-pycocotools](https://pypi.org/project/ultrafast-pycocotools/) — reproduces pycocotools' precision/recall/score arrays byte for byte, at Rust speed.                                                                                                                                                                                                                                                                                                                                                                                            |
| `"faster_coco_eval"`  | [faster-coco-eval](https://pypi.org/project/faster-coco-eval/) — the previous default evaluator. Slowest of them; kept as the parity baseline the others are tested against.                                                                                                                                                                                                                                                                                                                                                                              |

```python
model.train(dataset_dir="path/to/dataset", eval_backend="hotcoco")
```

Full benchmark numbers (core-count scaling, box-only vs. box+mask, hardware) are in [Training Parameters → `eval_backend`](training-parameters.md#training-parameters). Keypoint evaluation uses its own OKS path and is unaffected by this setting.

### Adding a new backend

Every backend is one entry in a name → class registry, checked directly against `TrainConfig.eval_backend`'s type; nothing else in the adapter branches on the backend name (`rfdetr.training.coco_map._BACKENDS`, consumed by `OnePassCocoMeanAveragePrecision`). To add one:

1. **Add the name** to the `CocoEvalBackend` literal in `src/rfdetr/config.py`.
2. **Implement a backend class** in `src/rfdetr/training/coco_map.py`, subclassing `_RfdetrCocoBackend`:
    - If the package follows pycocotools' object model (`COCO()`, `COCOeval()`, an RLE `mask` module), subclass `_PackageCocoBackend` instead and implement `_package()` — see `_HotCocoBackend`/`_UfcocoBackend`.
    - If the package takes ground truth and detections as arrays instead of pycocotools' object model (`vernier`'s shape), subclass `_RfdetrCocoBackend` directly, set `uses_coco_evaluator = False`, and add a new `isinstance(self._coco_backend, YourBackend)` branch to `OnePassCocoMeanAveragePrecision.compute()` alongside the existing `_VernierBackend` check, with a `_your_backend_results()` method modeled on `_vernier_results`. Dispatch here is by `isinstance`, not an overridable hook — there's only one array-native backend today, so no polymorphic seam has been justified yet.
    - Set the capability flags only where they differ from the shared defaults: `requires_bbox`, `unused_backend_methods`, `uses_coco_evaluator`.
    - Wrap the import in a small function built on `_import_optional_backend()` (see `_hotcoco()`/`_ufcoco()`/`_vernier()`) so a missing package raises an actionable `ImportError` naming the install extra, not a raw `ModuleNotFoundError`.
3. **Register it** in `_BACKENDS`, keyed by the literal added in step 1.
4. **Declare the dependency** in `pyproject.toml`'s `train` extra — all existing backends ship there.
5. **Extend the tests** in `tests/training/coco_map/helpers.py`: add the name to `_BACKEND_ONLY`, keyed to the skip mark for its package (and to `_ALTERNATIVE_BACKENDS` unless it's a second `"faster_coco_eval"`-equivalent baseline rather than an alternative to compare against one). `test_backend_registry_matches_the_typed_eval_backend_names` in `tests/training/coco_map/test_metric.py` then enforces that the registry and the literal stay in sync, and the existing `test_alternative_backend_matches_faster_coco_eval[_for_segmentation]` parity tests in `tests/training/coco_map/test_backends.py` pick up the new backend automatically, requiring exact equality against `"faster_coco_eval"` for both box-only and box+mask evaluation.
6. **Document it**: this table, the `eval_backend` rows in [Training Parameters](training-parameters.md), and `docs/reference/train_config.md`.

!!! warning "Parity is the contract, not an aspiration"

    `OnePassCocoMeanAveragePrecision` promises every backend returns the same aggregate, per-class and class-ID outputs. A backend that can't pass the exact-equality parity tests for box-only and box+mask evaluation isn't ready to register — don't relax those tests to make a new backend pass.

### Benchmarking a backend

There's no long-lived benchmark script in the repo — the numbers in [Training Parameters](training-parameters.md) came from one-off scripts measuring `compute()` wall time on synthetic COCO-val-shaped state. Build one the same way, calling the adapter directly rather than going through a full training run:

```python
import time

import torch

from rfdetr.training.coco_map import OnePassCocoMeanAveragePrecision

NUM_IMAGES = 5_000
DETS_PER_IMAGE = 300
GT_PER_IMAGE = 75
NUM_CLASSES = 80
IMAGE_SIZE = 640.0


def _random_boxes(n: int) -> torch.Tensor:
    top_left = torch.rand(n, 2) * (IMAGE_SIZE - 10)
    size = torch.rand(n, 2) * 10 + 1
    return torch.cat([top_left, top_left + size], dim=1)  # xyxy, x2>x1 and y2>y1 by construction


metric = OnePassCocoMeanAveragePrecision(
    iou_type="bbox",
    backend="hotcoco",  # backend under test
    num_classes=NUM_CLASSES,
    max_detection_thresholds=[1, 10, 500],
    sync_on_compute=False,
)

update_seconds = 0.0
torch.manual_seed(0)
for _ in range(NUM_IMAGES):
    preds = [
        {
            "boxes": _random_boxes(DETS_PER_IMAGE),
            "scores": torch.rand(DETS_PER_IMAGE),
            "labels": torch.randint(0, NUM_CLASSES, (DETS_PER_IMAGE,)),
        }
    ]
    target = [
        {
            "boxes": _random_boxes(GT_PER_IMAGE),
            "labels": torch.randint(0, NUM_CLASSES, (GT_PER_IMAGE,)),
            "iscrowd": torch.zeros(GT_PER_IMAGE, dtype=torch.long),
            "area": torch.rand(GT_PER_IMAGE) * 1000,
        }
    ]
    start = time.perf_counter()
    metric.update(preds, target)
    update_seconds += time.perf_counter() - start

start = time.perf_counter()
metric.compute()
compute_seconds = time.perf_counter() - start
print(f"compute(): {compute_seconds:.2f}s")
print(f"update() + compute(): {update_seconds + compute_seconds:.2f}s")
```

Match the published methodology so the result is comparable:

- Shape the synthetic state (image/detection/class counts) after what you actually validate on — the vernier-vs-hotcoco margin widens on fewer classes and shrinks on more.
- Use `compute()` alone for the published batch timings. `hotcoco_streaming` needs `num_classes` to enable streaming and matches detections during `update()`. When comparing it with batch backends, use the combined `update()` and `compute()` time for each backend.
- Fix the core count (`torch.set_num_threads(N)`) and report it; the published numbers scale with cores.
- Run box-only and box+mask separately — the ranking between backends is not the same in both.
- **Verify parity before trusting a speed number.** Run `pytest -rs tests/training/coco_map/test_backends.py -k "alternative_backend_matches and <backend_name>"` with the backend name substituted. Confirm that the box and segmentation comparisons against `"faster_coco_eval"` both ran and passed. Missing dependencies can cause skips.

---

## CUDA Graph Training

For a long-running detection job on one NVIDIA GPU, enable CUDA graph replay on the model constructor:

```python
from rfdetr import RFDETRNano

model = RFDETRNano(cuda_graphs=True)
model.train(dataset_dir="path/to/dataset")
```

An INFO line at train start confirms replay is enabled, and each captured input shape logs its own INFO line; without one of these the run is eager (and the reason was logged as a warning). The first batch at each input signature runs CUDA graph warm-up and capture. Later batches with the same batch size, resolution, dtype, device, and autocast mode replay the captured forward and backward. BF16 capture can cache one graph per signature, so multi-scale training retains one graph and memory pool per resolution.

Graph pools are private CUDA allocations; compare peak memory and the largest usable batch size as well as step time on your own workload.

There are two capture routes:

- **BF16/eager route:** `cuda_graphs=True` with `compile=False` supports single-GPU detection with BF16 (`amp_dtype="bf16"` or `"auto"` resolving to BF16; on pre-Ampere GPUs such as the T4, `"auto"` resolves to FP16, so those runs stay eager). Segmentation, keypoints, distributed training, gradient checkpointing, CPU, MPS, FP16, FP32, and unsupported trainer combinations remain eager and log a warning. BF16 graph replay supports gradient accumulation; the runner preserves gradients already accumulated by earlier microbatches.

- **FP8/Transformer Engine route:** with a tested-compatible Transformer Engine release (2.19.0 was tested), use `cuda_graphs=True`, `compile=False`, and `amp_dtype="fp8"`. This route calls Transformer Engine's native `make_graphed_callables` with the active Lightning FP8 recipe, disables quantized-parameter caching, and clones returned parameter gradients. It is intentionally limited to:

    - single-GPU detection;
    - `grad_accum_steps=1`;
    - no gradient checkpointing;
    - `multi_scale=False`;
    - `square_resize_div_64=True`, which resizes every batch to the configured `resolution`, a square or a `(height, width)` pair; aspect-preserving batches with `square_resize_div_64=False` stay eager.

    It captures one fixed batch/resolution signature; a later shape change raises. Unsupported shape/accumulation combinations stay eager with a warning; an incompatible Transformer Engine version or precision-plugin misconfiguration stops training with an error instead.

`cuda_graphs=True` may be combined with `compile=True` (see [Combining CUDA graphs with compilation](#combining-cuda-graphs-with-compilation)), but that is the Inductor route, and it crashes on PyTorch 2.14.1. Ordinary FP8 with `compile=False` still uses Lightning's normal Transformer Engine plugin.

FP8 with compilation behaves as follows:

- `cuda_graphs=True` with `compile=True` and `amp_dtype="fp8"` (all three flags selected): RF-DETR warns and keeps the run compile-only; it does not wrap the compiled module in the Transformer Engine graph helper.
- `cuda_graphs=False` with FP8 and `compile=True`: ordinary compiled FP8 training without this graph-routing warning.

!!! warning "A capture failure stops training"

    A capture failure stops training with the original exception attached: an invalidated capture can leave CUDA state unsafe for further operations. Restart the process before retrying with graphs disabled; catching the exception and continuing in the same process is not a supported fallback.

Use the Transformer Engine-aware route explicitly. `TrainConfig.multi_scale` defaults to `"per-batch"`, so it must be explicitly set to `False` (or `"off"`) here (along with `square_resize_div_64=True`) — otherwise the run silently falls back to eager mode, with only a log warning as the signal:

```python
from rfdetr import RFDETRNano

model = RFDETRNano(cuda_graphs=True, compile=False)
model.train(
    dataset_dir="path/to/dataset",
    amp_dtype="fp8",
    batch_size=4,
    grad_accum_steps=1,
    multi_scale=False,
    square_resize_div_64=True,
)
```

CUDA graphs and `compile=True` remove different costs, and they can be enabled together. The two measurements immediately below compare CUDA graphs with eager training; [Measured training routes](#measured-training-routes) compares the routes on two GPUs, and [Combining CUDA graphs with compilation](#combining-cuda-graphs-with-compilation) has an older matrix that includes the combination. Compare steady-state throughput, startup time, and peak memory with identical data, batch size, precision, and resolutions before choosing.

Compilation keeps positional-embedding interpolation eager to avoid PyTorch's symbolic antialiased-bicubic backward failure; its interpolation math and gradients are unchanged. This is a compatibility mitigation, not an upstream compiler fix.

As one BF16 reference point, RF-DETR Nano on an NVIDIA L4 with BF16, batch 4, deterministic synthetic detection batches, and a fixed 8-resolution multi-scale set (`expanded_scales=False`) reduced the median Lightning training batch from 149.8 ms to 101.7 ms across five runs — a 32.4% median reduction in the five paired per-run measurements.

Peak allocated memory increased from 2,395 MiB to 3,466 MiB, and peak reserved memory increased from 2,754 MiB to 14,550 MiB for those 8 captured graph pools. `TrainConfig`'s own default is `expanded_scales=True`, which resolves to 11 multi-scale resolutions for this model and was not benchmarked; expect proportionally more graph pools and higher peak reserved memory under that default. The speed and memory cost depend on the model, shapes, batch size, GPU, and PyTorch version; this option is not a good fit when memory already limits the batch size.

For the Transformer Engine route, a synthetic RF-DETR Nano run at 384 px and batch 4 on an RTX PRO 6000 Blackwell used 20 warm-up and 50 measured steps: eager averaged 78.075 ms per step versus 40.066 ms with Transformer Engine-aware graphs (about 1.95x throughput), with one graph capture serving 70 calls.

This is a single fixed-shape experiment, not COCO parity or accuracy evidence, and does not establish a large-batch gain. Repeat numerical-parity and performance checks on your target GPU before treating it as a production baseline.

!!! note "FP8 CUDA-graph capture/replay tests are CI-blind today"

    In `tests/training/optim/test_cuda_graph_te.py`, only `TestTransformerEngineCaptureGPU` requires real FP8 capture and replay. These tests require compute capability 8.9 or newer and Transformer Engine. The GPU CI runner uses a T4 (7.5), and the job omits the `cuda` extra. The mocked tests can still run in CPU CI.

A second reference point, on real data, shows the other end of the range. RF-DETR Nano on an NVIDIA RTX PRO 6000 (Blackwell, 96 GB) with BF16, batch 64, resolution 384, `multi_scale=False`, COCO train2017 through the Albumentations CPU pipeline on Colab: eager and `cuda_graphs=True` both ran at 3.54 it/s (about 8 min 40 s per epoch, one captured graph, no fallback), while `compile=True` finished the same epoch in 7 min 10 s, about 17% faster. Nothing was wrong with the capture; the two options remove different costs.

### Choosing between CUDA graphs and compilation

- **CUDA graphs** remove kernel-launch gaps and CPU dispatch between the model's kernels. They pay when each kernel is short, so the GPU idles between launches: small batch size, small model, low resolution, or a fast GPU driven by a slow CPU. They do nothing for the kernels themselves. When the batch is large enough that every kernel runs for a long time, replay measures the same as eager — that is expected, not a capture failure.
- **`compile=True`** (Inductor) fuses elementwise operations and reduces memory traffic, so the kernels themselves get cheaper. Compilation adds startup time; dynamic shapes reduce, but do not eliminate, recompilation. It also compiles the matcher's L1 box cost — see [Matcher compilation](#matcher-compilation) below.
- Rule of thumb from the two measurements above: at batch 4 with a mid-range GPU (L4) graphs gave 32%; at batch 64 on a high-end GPU they gave 0% and compilation gave 17%. Prefer graphs when the effective batch per step is in the single digits or the progress bar shows the GPU far from saturated; prefer compilation for large batches. In between, run 200 steps of each with identical settings and compare the steady-state it/s — startup and capture time distort the first epoch.
- Graphs do not always help at a small batch. In the [newer measurements](#measured-training-routes) they gave 1.49× at batch 4 on an RTX PRO 6000 and nothing on an L4, so measure on your own machine.
- Combining the two crashes on PyTorch 2.14.1. On PyTorch 2.11 it stacked for small batches and bought nothing over `compile=True` alone for large ones. See [Combining CUDA graphs with compilation](#combining-cuda-graphs-with-compilation).

**Fastest measured starting point:** for fixed-resolution, single-GPU RF-DETR Nano detection with BF16, [`full_step_cuda_graph=True`](#full-step-cuda-graph) with `multi_scale=False` was the fastest working route in every case below: 1.33× to 2.74× eager. `compile=True` came second or level with `cuda_graphs=True`, and is the simpler choice when a run does not meet the full-step requirements. Treat these as hardware- and workload-specific measurements, not a universal optimum.

### Measured training routes

RF-DETR Nano at 384 px with BF16, `multi_scale=False`, `use_ema=False`, no gradient accumulation and 8 loader workers, trained on a synthetic JPEG dataset. A timed step is end to end, including the wait for data. Each value is the median of three separate processes of 180 steps, the first 20 left out. The factor in brackets is the speed against eager on the same machine.

| GPU          | batch [img] | eager [img/s] | `cuda_graphs` [img/s] | `compile` [img/s] | `full_step_cuda_graph` [img/s] |
| ------------ | ----------- | ------------- | --------------------- | ----------------- | ------------------------------ |
| L4           | 4           | 52.9          | 50.1 (0.95×)          | 63.1 (1.19×)      | 70.5 (1.33×)                   |
| L4           | 32          | 54.9          | 54.4 (0.99×)          | 74.3 (1.35×)      | 76.6 (1.40×)                   |
| RTX PRO 6000 | 4           | 56.4          | 84.1 (1.49×)          | 83.8 (1.49×)      | 154.4 (2.74×)                  |
| RTX PRO 6000 | 64          | 282.0         | 279.9 (0.99×)         | 386.7 (1.37×)     | 425.7 (1.51×)                  |

Start-up before the first timed step and peak allocated memory. "First" is the first run of a route on a fresh machine, "later" the runs after it on the same machine:

| GPU          | batch [img] | `compile` start-up, first / later [s] | full-step start-up, first / later [s] | eager peak [MiB] | `cuda_graphs` peak [MiB] | `compile` peak [MiB] | full-step peak [MiB] |
| ------------ | ----------- | ------------------------------------- | ------------------------------------- | ---------------- | ------------------------ | -------------------- | -------------------- |
| L4           | 4           | 146 / 10                              | 248 / 25                              | 1,819            | 1,662                    | 1,714                | 1,633                |
| L4           | 32          | 176 / 21                              | 242 / 42                              | 10,893           | 10,793                   | 9,737                | 10,033               |
| RTX PRO 6000 | 4           | 169 / 13                              | 323 / 10                              | 1,921            | 1,807                    | 1,763                | 1,681                |
| RTX PRO 6000 | 64          | 129 / 14                              | 178 / 30                              | 21,325           | 21,242                   | 18,909               | 19,616               |

Hardware: NVIDIA L4 and NVIDIA RTX PRO 6000 Blackwell Server Edition, rented machines. Versions: rfdetr 1.14.3, torch 2.14.1+cu130, triton 3.8.0, torch-hungarian 0.4.0. UTC date: 2027-01-02.

- **Compare routes within a row only.** Each row ran on its own machine with a different CPU.
- **Spread:** every run was within about 3% of its median, except full-step on the RTX PRO 6000 at batch 4, which ran from 149.8 to 165.5 img/s. An earlier set of runs on the RTX PRO 6000 at batch 4 gave 1.33× for `compile=True` and 1.40× for `cuda_graphs=True`, instead of 1.49× for both.
- **Not covered:** EMA, validation, accuracy, other model sizes and real datasets. With the default `use_ema=True`, `compile=True` also uses the [combined AdamW and EMA update](#combined-adamw-and-ema-update), which these runs did not.
- **`uint8_transfer=True` changed eager throughput by less than 5%** on the L4 (batch 4 and 32) and the RTX PRO 6000 (batch 4). No machine with a slow CPU was measured.

!!! tip "Limit CPU threads in a container with a CPU quota"

    PyTorch can start one CPU thread per core of the host, even when the container may use only a few of them. On a 128-core host with a quota of about 15 cores, setting `OMP_NUM_THREADS=8` raised eager training at batch 64 on an RTX PRO 6000 from 84.9 to 241.9 img/s. The batch-64 row above used that setting; the other rows used PyTorch's default. At batch 4 on both GPUs and batch 32 on the L4, on other machines, it made no real difference to eager.

### Combined AdamW and EMA update

The default single-GPU compiled BF16 detection path combines global-norm gradient clipping, AdamW, and EMA into one multi-tensor Triton update. There is no new option to enable: it is selected when all of these hold:

- `compile=True`, `fused_optimizer=True`, `use_ema=True` and `ema_update_interval=1`.
- The built-in `optimizer="adamw"` is used.
- Training runs on one NVIDIA CUDA device with the default `devices=1`, `num_nodes=1`, and `strategy="auto"`.

Other values, including equivalent spellings such as `devices="1"` or `devices="auto"`, keep the existing PyTorch update. With `batch_size="auto"` and no indexed `device` argument (such as `"cuda:1"`), however, `train()` first converts an integer string to an integer, so `devices="1"` then selects the combined update.

These also keep the existing PyTorch update:

- Segmentation, keypoints and CUDA graphs.
- [`full_step_cuda_graph=True`](#full-step-cuda-graph) when it passes the capture checks at optimizer selection: RF-DETR then chooses native AdamW, and the captured step handles clipping, AdamW and EMA. If those checks fail, for example because multi-scale training is enabled, an otherwise eligible compiled run can still use the combined Triton update.
- Distributed strategies and custom optimizers.
- AdamW options the kernel does not implement (`amsgrad`, `maximize`, `capturable`, `differentiable`).
- Other precisions and non-Linux platforms.
- Triton releases without the required CUDA libdevice interface.

A step whose tensor layout the kernels do not support (for example a non-contiguous parameter or gradient) is applied by PyTorch's non-fused AdamW after the same gradient clipping, and the EMA callback averages it. The update rule is unchanged, but that step does not use the fused implementation, so its result can differ from the fused route by float32 rounding.

On an NVIDIA L4, a public `RFDETRNano.train()` run over COCO128 with BF16, the default batch 4, and 384 px inputs improved the median settled training epoch from 3.593 s to 3.135 s across five independent pairs (12.66%, range 11.55-16.86%).

The comparison baseline was deliberately stronger than the current standard path: it explicitly used `clip_grad_norm_(foreach=True)`, `AdamW(fused=True)`, a single `torch._foreach_lerp_` EMA operation in place of the callback's two foreach operations, and a host-side EMA counter that avoided the callback's per-step CUDA scalar read.

Per-process medians use epochs 2–4, excluding compilation, the first post-compile warm-up epoch, and final validation. Those epochs include image loading, augmentation, Lightning, forward, criterion, backward, clipping, the optimizer, and EMA.

Peak allocated CUDA memory changed from 1,852.89 MiB to 1,853.03 MiB. The paired reduction for the complete six-epoch call with populated per-arm compile caches had a 5.56% median (range 3.33-10.99%); one-time setup and final validation dilute the recurring-epoch saving. Convergence and final accuracy of a full training run were not compared with the standard update, and larger models and other GPUs were not measured.

### Matcher compilation

On CUDA, `compile=True` also compiles the matcher's L1 box cost separately from the model. The compiled helper uses dynamic shapes and bypasses the eager target-chunking loop so Inductor can fuse the coordinate reduction. Both compact and full-cartesian matching use it for equal-dtype inputs; mixed-dtype inputs retain the eager helper's autocast/error behavior.

Under BF16/FP16 AMP the fused compiled L1 cost serves the decoder (and auxiliary) layers; encoder-stage matching stays on the eager `torch.cdist` path because its predicted boxes are emitted in the reduced precision while targets stay float32. Target packing and Hungarian assignment stay eager, except under [`full_step_cuda_graph`](#full-step-cuda-graph), which runs a device-side Hungarian assignment inside the captured step.

The losses stay eager too, except for fixed-resolution detection training (`multi_scale=False` with the default `square_resize_div_64=True` and `cuda_graphs=False`), where `compile=True` compiles the model for the fixed training batch shape (a validation batch of another shape, such as a partial final batch or a different `eval_batch_size`, recompiles once) and batches the default IA-BCE classification, box, GIoU and cardinality losses across the final, auxiliary and encoder outputs into one lazily compiled function.

Matcher CUDA graphs stay disabled independently of the model's graph setting. A startup message confirms that L1 compilation is enabled; kernels compile on first use. `compile=False` retains the memory-bounded eager helper. Measure steady-state throughput and peak memory on your own workload.

The matcher's L1 compilation alone carries no end-to-end speedup claim; across six independent RF-DETR Nano training processes (BF16, batch 4, 384 px, a single NVIDIA L4, EMA and validation off), the fixed-resolution route shortened the median settled epoch by 14.4%, with every paired reduction between 11.3% and 20.7%. Segmentation and keypoint models keep the dynamic model compile and the eager per-layer losses. Other detection models, precisions, batch sizes, multi-GPU (DDP) and EMA-on runs were not measured.

Non-empty custom `aug_config` values keep model compilation dynamic because transforms can change image shape after resize. They also keep the batched loss graph disabled.

### Combining CUDA graphs with compilation

!!! warning "Crashes on PyTorch 2.14.1"

    With `compile=True` and `cuda_graphs=True`, RF-DETR Nano training crashed in all 12 of our benchmark runs on torch 2.14.1 with triton 3.8.0 (rfdetr 1.14.3, BF16, `multi_scale=False`, `use_ema=False`, L4 and RTX PRO 6000). The error starts with `These storage data ptrs are not allocated in pool`. The same RF-DETR code ran in all 3 runs on torch 2.11.0 with triton 3.6.0 (L4, batch 4). Versions in between were not tried, and the package that causes it is not known. On PyTorch 2.14.1, use [`full_step_cuda_graph=True`](#full-step-cuda-graph) or `compile=True` alone.

Set both flags and RF-DETR hands CUDA graph replay to Inductor's CUDA graph trees (the mechanism behind `torch.compile(mode="reduce-overhead")`, passed here as the `triton.cudagraphs` compile option so it coexists with RF-DETR's other Inductor settings). The compiled forward and backward kernels are recorded once per input shape and replayed afterwards; the eager graph runner used by `cuda_graphs=True` alone stays off, and an INFO line at construction says so.

```python
from rfdetr import RFDETRNano

model = RFDETRNano(compile=True, cuda_graphs=True)
model.train(dataset_dir="path/to/dataset")
```

Measured on one NVIDIA RTX PRO 6000 (Blackwell) with RF-DETR Nano, BF16, resolution 384, `multi_scale=False`, synthetic detection batches, torch 2.11, 100 timed steps after warm-up (GPU busy is the fraction of wall time with a kernel running, from a profiler trace):

| batch [img] | eager [img/s] | `cuda_graphs` [img/s] | `compile` [img/s] | both [img/s]  | both vs `compile` [×] | GPU busy eager → both [-] |
| ----------- | ------------- | --------------------- | ----------------- | ------------- | --------------------- | ------------------------- |
| 4           | 78.7          | 95.3 (1.21×)          | 96.8 (1.23×)      | 116.0 (1.47×) | **1.20×**             | 0.32 → 0.42               |
| 64          | 246.8         | 249.7 (1.01×)         | 322.8 (1.31×)     | 325.7 (1.32×) | 1.01×                 | 0.85 → 0.83               |

At batch 4 the two gains stack: compilation alone leaves the launch gaps in place (GPU busy stays at 0.32), and graph replay of the compiled kernels removes them. At batch 64 the compiled kernels already run back to back, so replay adds under 1%, inside run-to-run noise; the remaining 15–20% of each step is spent outside the model (matcher, loss, data loading) and neither option reaches it. The same run on an A100 gave 1.70× over `compile` at batch 4 and the same parity at batch 64, so the small-batch gain depends on how much launch overhead the host adds.

Scope and cost:

- Validated for single-GPU detection training without gradient accumulation. Segmentation, keypoints, gradient checkpointing, `grad_accum_steps > 1`, and multi-device or multi-node runs fall back to `compile=True` alone with a warning. Gradient accumulation is the hard limit: cudagraph trees allocate the backward's gradient outputs inside the graph pool, so a `.grad` adopted by the first microbatch is overwritten by the next replay.
- The fallback is decided from `TrainConfig` when the model is built. If the trainer later resolves gradient accumulation (for example through `trainer_kwargs`) or more than one process (`devices="auto"` on a multi-GPU host), training stops at train start with a `RuntimeError` naming the conflict, because the model is already compiled with graph replay by then.
- The combined path skips the eager runner's BF16-only gate; BF16 is the measured path. FP8 remains compile-only with a warning, by design; it does not use the Transformer Engine graph wrapper.
- The benchmark ran training steps only (`use_ema=False`, no validation). With the default `use_ema=True` validation runs the eager EMA copy; with `use_ema=False` or `eval_base_model=True` the compiled model also records an eval-mode graph. Neither validation nor EMA was exercised under the combined path.
- With `multi_scale="per-batch"` (or `"per-sample"`), `dynamic=True` compilation records one graph per resolution (each with its own memory pool) and PyTorch warns after `torch._inductor.config.triton.cudagraph_dynamic_shape_warn_limit` (8) distinct shapes. Benchmark `multi_scale=False` first, then confirm memory with the multi-scale set you train on.
- Compilation start-up dominates short runs: 5–7 minutes on the RTX PRO 6000 and 13–15 minutes on an A100 for Nano before the first timed step. `TORCH_LOGS=cudagraphs` prints the graph partitions Inductor records, including any operator it refused to capture.

---

### Full-step CUDA graph

For fixed-resolution detection on one CUDA GPU, `full_step_cuda_graph=True` compiles the detector and IA-BCE loss and replays one complete training update. It was the fastest route in the [measurements above](#measured-training-routes), at the cost of a longer first start-up. The graph includes a separate device-side Hungarian assignment for each supervised exit and group, box-count normalization, backward, global-norm clipping, AdamW, and the optional EMA. Lightning continues to own the LR schedule, metrics, evaluation and checkpoints.

```python
from rfdetr import RFDETRSmall

model = RFDETRSmall(full_step_cuda_graph=True)
model.train(dataset_dir="./coco", multi_scale=False, grad_accum_steps=1, devices=1)
```

Requirements:

- Use a Linux NVIDIA GPU with compute capability 7.0 or higher, CUDA-enabled PyTorch and Triton.
- Capture needs a square input: use an integer `resolution`, or a square pair such as `(512, 512)`, which RF-DETR converts to `512`, with the default `square_resize_div_64=True`; a non-square pair or `square_resize_div_64=False` keeps the run on the ordinary path.
- The input grid must match the native positional embedding table.
- Choose the built-in AdamW, a managed step or cosine LR schedule, and FP32 or native mixed precision.
- With EMA, choose the standard callback and update every optimizer step.
- Deterministic algorithms require PyTorch 2.9 or newer for capture.

Detection runs with any of these follow the ordinary training path:

- gradient accumulation;
- distributed strategies;
- scheduled dropout or drop path;
- training-set AP;
- forward or backward hooks on the detector, criterion or matcher;
- custom gradient callbacks;
- a Lightning strategy or precision plugin that overrides `optimizer_step` or `backward`, or a strategy that overrides `training_step`, including on the instance;
- a training module that overrides `training_step`;
- `pad_targets_to`.

Any of these after training starts switches the remainder of the fit to ordinary training, before the batch updates the weights:

- a crop or custom loader that supplies a different spatial grid, or targets that carry a `valid` padding mask;
- a gradient-accumulation schedule that raises accumulation;
- a hook registered on the detector, criterion, matcher, a trained parameter or the optimizer;
- an added gradient callback or active `DropPathCallback`;
- an optimizer parameter group added or removed, a group setting other than the learning rate changed (weight decay, betas or eps, for example), or a parameter in a group frozen or unfrozen;
- a replaced detector, criterion, matcher, optimizer or precision plugin, reloaded optimizer state, or a changed clipping norm or EMA.

The first batch for a new batch size or target capacity is an ordinary warm-up update. The next batch records and replays its graph.

The target buffer grows for unusually crowded images and retains every annotation. Capture storage is released when the fit ends. A CUDA error during graph recording requires restarting the process. Each replay reads the current learning rate. Loss weights and matching costs are read when a graph is recorded, so changing them later does not alter an existing graph. The same holds for dropout rates that a callback other than `DropPathCallback` sets. Non-finite matching costs are replaced as in ordinary training, but without the warning ordinary training logs.

Keep `multi_scale=False` as in the example: it defaults to `"per-batch"`, which never captures. These also keep a run on the ordinary path:

- `cuda_graphs=True`
- `gradient_checkpointing=True`
- `fused_optimizer=False`
- gradient clipping by value
- optimizer step hooks (on the optimizer or global)

When capture is declined at the start of training, a warning that begins with `Full-step CUDA capture disabled:` gives the reason.

## Memory Optimization

### Gradient Checkpointing

For large models or high resolutions, enable gradient checkpointing to trade compute for memory.

!!! warning "Constructor parameter — not a `train()` parameter"

    `gradient_checkpointing` is a `ModelConfig` field and must be passed to the **model constructor**, not to `train()`. Passing it to `train()` will raise a `ValidationError` because `TrainConfig` has `extra="forbid"`.

```python
from rfdetr import RFDETRMedium

model = RFDETRMedium(gradient_checkpointing=True)

model.train(
    dataset_dir="path/to/dataset",
    batch_size=2,  # May be able to increase with checkpointing
)
```

This re-computes activations during the backward pass instead of storing them, reducing memory usage by ~30-40% at the cost of ~20% slower training.

### Memory-Efficient Configurations

| Memory Level      | Configuration                                                                          |
| ----------------- | -------------------------------------------------------------------------------------- |
| Very Low (8GB)    | `batch_size=1`, `grad_accum_steps=16`, `gradient_checkpointing=True`, `resolution=576` |
| Low (12GB)        | `batch_size=2`, `grad_accum_steps=8`, `gradient_checkpointing=True`                    |
| Medium (16GB)     | `batch_size=4`, `grad_accum_steps=4`                                                   |
| High (24GB)       | `batch_size=8`, `grad_accum_steps=2`                                                   |
| Very High (40GB+) | `batch_size=16`, `grad_accum_steps=1`, `resolution=768`                                |

---

## Training Tips

### Learning Rate Tuning

- **Fine-tuning from COCO weights (default):** Use default learning rates (`lr=1e-4`, `lr_encoder=1.5e-4`)
- **Small dataset (\<1000 images):** Consider lower `lr` (e.g., `5e-5`) to prevent overfitting
- **Large dataset (>10000 images):** May benefit from higher `lr` (e.g., `2e-4`)

### Epoch Count

| Dataset Size      | Recommended Epochs |
| ----------------- | ------------------ |
| < 500 images      | 100-200            |
| 500-2000 images   | 50-100             |
| 2000-10000 images | 30-50              |
| > 10000 images    | 20-30              |

Use early stopping to automatically determine the optimal stopping point.

### Data Augmentation

RF-DETR applies built-in augmentations during training:

- Random resizing
- Random cropping
- Horizontal flipping

The [default backend policy](augmentations.md#augmentation-backend-values) selects an installed backend automatically. Color jitter and other advanced transforms are available through the optional Albumentations presets and custom `aug_config` dictionaries.

---

## Troubleshooting

### Out of Memory (OOM)

If you encounter CUDA out of memory errors:

1. Reduce `batch_size`
2. Enable `gradient_checkpointing=True` (pass to the model constructor, not `train()`)
3. Reduce `resolution`
4. Increase `grad_accum_steps` to maintain effective batch size

### Training Too Slow

1. Increase `batch_size` (if memory allows)
2. Use multiple GPUs with DDP
3. Ensure you're using GPU (check `device="cuda"`)
4. Consider using a smaller model (e.g., `RFDETRSmall` instead of `RFDETRLarge`)

### Loss Not Decreasing

1. Check that your dataset is correctly formatted
2. Verify annotations are correct (bounding boxes in correct format)
3. Try reducing the learning rate
4. Check for class imbalance in your dataset
