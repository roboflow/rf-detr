---
description: Complete RF-DETR training parameter reference. Learning rate, batch size, EMA, early stopping, resolution, and hardware configuration.
---

# Training Parameters

This page provides a complete reference of all parameters available when training RF-DETR models.

## Basic Example

```python
from rfdetr import RFDETRMedium

model = RFDETRMedium()

model.train(
    dataset_dir="path/to/dataset",
    epochs=100,
    batch_size="auto",
    lr=1e-4,
    output_dir="output",
)
```

`batch_size="auto"` requires a CUDA-capable GPU because it probes CUDA memory. For CPU or MPS training, provide a concrete integer batch size and use `grad_accum_steps` if memory limits the physical batch.

How the probe behaves with several GPUs depends on `strategy`:

- **`"auto"`, `"ddp"`, `ddp_find_unused_parameters_true` or `ddp_find_unused_parameters_false`:** each process probes its GPU after Lightning initializes the workers. All ranks use the smallest safe batch and the same accumulation count.
- **Other distributed strategies** do not coordinate the ranks and log a warning:
    - Spawned workers, as with `ddp_spawn` and `ddp_notebook`, all use the size the launching process measured on the first selected GPU.
    - Ranks started by a launcher each measure their own GPU and can pick different sizes.

Set an integer batch size if your GPUs differ in free memory.

## Core Parameters

These are the essential parameters for training:

| Parameter                          | Type            | Default    | Description                                                                                                                                                                                                                                                            |
| ---------------------------------- | --------------- | ---------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `dataset_dir`                      | `str`           | Required   | Path to your dataset directory. RF-DETR auto-detects if it's in COCO or YOLO format. See [Dataset Formats](dataset-formats.md).                                                                                                                                        |
| `output_dir`                       | `str`           | `"output"` | Directory where training artifacts (checkpoints, logs) are saved.                                                                                                                                                                                                      |
| `epochs`                           | `int`           | `100`      | Number of full passes over the training dataset. Must be at least 1.                                                                                                                                                                                                   |
| `batch_size`                       | `int or "auto"` | `4`        | Number of samples processed per iteration. Higher values require more GPU memory. Set to `"auto"` to probe the GPU for the largest safe batch size automatically.                                                                                                      |
| `grad_accum_steps`                 | `int`           | `1`        | Accumulates gradients over several mini-batches before each optimizer step. Opt-in: raise it only when memory caps `batch_size` below the nominal effective-batch target you want.                                                                                     |
| `eval_batch_size`                  | `int or None`   | `None`     | Batch size for the validation, test and predict dataloaders. `None` inherits `batch_size`. `no_grad` avoids autograd activation storage, but in-fit evaluation still shares device memory with the model and optimizer state and needs memory for its forward outputs. |
| `auto_batch_target_effective`      | `int`           | `16`       | Only used when `batch_size="auto"`. Global nominal effective-batch target; the probe derives a per-device target before scaling by `devices * num_nodes`.                                                                                                              |
| `auto_batch_max_targets_per_image` | `int`           | `100`      | Only used when `batch_size="auto"`. Synthetic target count per image the probe uses to simulate worst-case matcher/loss memory.                                                                                                                                        |
| `auto_batch_ema_headroom`          | `float`         | `0.7`      | Only used when `batch_size="auto"` and `use_ema=True`. Fraction of the probed batch size to keep, rounded down to at least one sample. The rest leaves room for EMA. Must be in `(0, 1]`.                                                                              |
| `resume`                           | `str`           | `None`     | Path to a saved checkpoint to continue training. Full `.ckpt` files restore model, optimizer, and scheduler state; lightweight best `.pth` files restart optimizer and scheduler state.                                                                                |

### Understanding Batch Size

The **nominal effective batch size** is calculated as:

```
effective_batch_size = batch_size × grad_accum_steps × num_gpus
```

**Set `batch_size` first, `grad_accum_steps` second.**

1. Raise `batch_size` only as far as the selected model, task, resolution, and GPU allow.
2. Leave `grad_accum_steps` at its default of `1` when possible.
3. If hardware memory prevents the physical batch from reaching your nominal target, increase `grad_accum_steps` to recover that target's optimizer-step window.

Step 3 is not an optimization-equivalent substitute: it splits the window across smaller forward/backward passes, changes microbatch cadence, and a small physical batch tends to leave the GPU under-occupied.

!!! example "Measured once: the larger physical batch was faster"

    On one L4 training `rfdetr-small`, `batch_size=16, grad_accum_steps=1` ran about 27% faster per epoch than `batch_size=4, grad_accum_steps=4` at the same nominal effective batch of 16, with mAP equal within run-to-run noise. That figure is one GPU and one dataset, so treat the direction as the lesson, not the number.

When you trade between the two, use the product `batch_size × grad_accum_steps` as a nominal effective-batch target. Keeping that product constant does not guarantee identical optimization behavior: changing `batch_size` changes the forward/backward microbatch cadence even when the nominal images-per-optimizer-update target is unchanged. Start with `batch_size="auto"` on CUDA when the available memory or workload is uncertain; on CPU or MPS, choose a conservative integer batch size instead.

Configurations reaching a nominal effective batch size of 16 on illustrative hardware:

| GPU      | VRAM    | `batch_size` | `grad_accum_steps` |
| -------- | ------- | ------------ | ------------------ |
| A100     | 40-80GB | 16           | 1                  |
| RTX 4090 | 24GB    | 8            | 2                  |
| RTX 3090 | 24GB    | 8            | 2                  |
| T4       | 16GB    | 4            | 4                  |
| RTX 3070 | 8GB     | 2            | 8                  |

These are illustrative starting configurations from the documented model/workload setup, not capacity guarantees. Actual safe values depend on the model, task, resolution, augmentations, optimizer state, and other workloads on the device. Use `batch_size="auto"` on CUDA or validate a conservative integer batch size before increasing it.

!!! note "The default nominal effective batch is 4, not 16"

    `grad_accum_steps` defaults to `1` (it was `4` in earlier versions), so the defaults give a nominal effective batch of `batch_size × 1 = 4`. If you were relying on the old defaults and want the previous nominal target of 16, set `grad_accum_steps=4` explicitly, then validate the resulting training behavior. Runs using `batch_size="auto"` are unaffected by this default change: the probe sets both values itself.

## Learning Rate Parameters

| Parameter          | Type              | Default   | Description                                                                                                                                                                                                                                                                                                                                                                                                         |
| ------------------ | ----------------- | --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `lr`               | `float`           | `1e-4`    | Learning rate for most parts of the model.                                                                                                                                                                                                                                                                                                                                                                          |
| `lr_encoder`       | `float`           | `1.5e-4`  | Learning rate specifically for the backbone encoder. Can be set lower than `lr` if you want to fine-tune the encoder more conservatively than the rest of the model.                                                                                                                                                                                                                                                |
| `optimizer`        | `str \| Callable` | `"adamw"` | Optimizer as a native `torch.optim` short name, dotted import path, or callable. Managed short names (native `torch.optim` only, e.g. `"adamw"`, `"sgd"`) have RF-DETR inject `lr`/`weight_decay`; a dotted import path (`"torch.optim.AdamW"`, `"pytorch_optimizer.Lion"`) or callable is built from `optimizer_kwargs` / its own bound arguments only. See [Custom optimizer](customization.md#custom-optimizer). |
| `optimizer_kwargs` | `dict`            | `{}`      | Keyword arguments for the optimizer constructor. Managed short names reserve `params`/`lr`/`weight_decay`/`fused`; explicit import paths take them here; ignored (with a warning) for callables.                                                                                                                                                                                                                    |

!!! tip "Learning rate tips"

    - Start with the default values for fine-tuning
    - If the model doesn't converge, try reducing `lr` by half
    - For training from scratch (not recommended), you may need higher learning rates

### Custom Optimizer Example

```python
model.train(
    dataset_dir="path/to/dataset",
    optimizer="pytorch_optimizer.Lion",  # third-party optimizer by import path (install it yourself)
    optimizer_kwargs={"weight_decouple": True},
)
```

Bare short names resolve to native `torch.optim` optimizers; any other optimizer is given by full dotted import path or a callable, always preserving RF-DETR's parameter groups and layer-wise learning rates.

## Resolution Parameters

| Parameter    | Type                       | Default         | Description                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| ------------ | -------------------------- | --------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `resolution` | `int` or `(height, width)` | Model-dependent | Input image resolution: a side length, or a `(height, width)` pair (see [Non-square resolution](#non-square-resolution)). Higher values can improve accuracy but require more memory. Each model has its own valid block size: current standard detection checkpoints use multiples of 32, current segmentation checkpoints use multiples of 24 (most variants) or 12 (`RFDETRSegNano`), and the definitive rule is that the resolution must be divisible by `patch_size * num_windows` for the selected model. |

Common resolution values for currently documented checkpoints:

- Detection: `384`, `512`, `576`, `704`
- Segmentation: `312`, `384`, `432`, `504`, `624`, `768`

For example, `RFDETRSegXLarge` uses `624x624`, which is valid because `624` is divisible by `24`.

### Non-square resolution

`resolution` also accepts a `(height, width)` pair, so that wide or tall imagery is not squashed into a square. Each side must be divisible by `patch_size * num_windows` for the selected model. The `rfdetr` models (Nano, Small, Medium, Large, all segmentation sizes, and keypoints) support the pair form, while the Plus models (Atto, Femto, Pico, XLarge, and 2XLarge) from `rfdetr_plus` accept only an integer `resolution` for now.

```python
from rfdetr import RFDETRSmall

model = RFDETRSmall(resolution=(384, 672))  # height 384, width 672

model.train(dataset_dir="path/to/dataset", epochs=20)
detections = model.predict("frame.jpg")
```

- The pair is `(height, width)`, the order of an image tensor's last two dimensions. `(384, 672)` and `(672, 384)` are different models.
- Pretrained weights load into a non-square model: the backbone's positional embeddings are interpolated from the checkpoint's grid to the model's `(height / patch_size, width / patch_size)` grid, as they are for a custom square resolution. This holds for square checkpoints, such as the published weights, and for checkpoints that record their grid in `model_config.positional_encoding_size`, as RF-DETR training checkpoints do. A non-square checkpoint that records no grid cannot be told from a square or transposed one with the same number of tokens: a square token count is read as a square grid, another count is loaded unchanged when it equals the model's token count, and otherwise its interpolation is skipped. A warning names each such case.
- `predict()`, `inference()`, `export()` and `evaluate()` default to the model's `(height, width)`. `train(resolution=(height, width))` and `evaluate(resolution=(height, width))` accept a pair as well.
- With the default `square_resize_div_64=True`, validation images, and training images with `multi_scale=False`, are resized to exactly `(height, width)` without keeping their aspect ratio, as they are resized to a square for an integer resolution. Under the default `multi_scale="per-batch"`, training images are resized to the largest multi-scale `(height, width)` and each batch then to one of the scales below. Pick a pair close to the aspect ratio of your images. The scale-jitter crop is taken at the pair's aspect ratio, so it adds no stretch of its own. With `square_resize_div_64=False` the pipeline keeps each image's aspect ratio and treats the pair as its shorter side: `(384, 672)` resizes and crops training and validation images exactly as `384` does, and the model still builds its positional embeddings for 384x672.
- Multi-scale training steps the shorter side by `patch_size * num_windows` and scales the longer side with it, rounded to a multiple of `patch_size * num_windows`. The default `multi_scale="per-batch"` resizes each collated batch to one of these `(height, width)` scales whatever `square_resize_div_64` is, as it resizes a batch to a square for an integer resolution; with `square_resize_div_64=False` only the per-image resize and crop before collation follow the shorter side.

## Regularization Parameters

| Parameter      | Type    | Default | Description                                                                           |
| -------------- | ------- | ------- | ------------------------------------------------------------------------------------- |
| `weight_decay` | `float` | `1e-4`  | L2 regularization coefficient. Helps prevent overfitting by penalizing large weights. |

## Hardware Parameters

| Parameter                | Type   | Default | Description                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| ------------------------ | ------ | ------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `device`                 | `str`  | `None`  | Device to run training on. `None` means auto-detected by PyTorch Lightning. Options: `"cuda"`, `"cpu"`, `"mps"` (Apple Silicon).                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `compile`                | `bool` | `False` | **Constructor-only parameter.** Compile the detector with `torch.compile`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `cuda_graphs`            | `bool` | `False` | **Constructor-only parameter.** Capture and replay the detection training forward on one CUDA GPU with BF16 precision, or with `amp_dtype="fp8"` through Transformer Engine. Each input shape pays a first-use capture cost and retains graph memory. Unsupported configurations use eager training with a warning. Combined with `compile=True`, replay is delegated to Inductor CUDA graph trees (single-GPU detection, no gradient accumulation); capture errors stop training and require a process restart before retrying eagerly. See [Advanced Training](advanced.md#cuda-graph-training). |
| `full_step_cuda_graph`   | `bool` | `False` | **Constructor-only parameter.** Compile and capture fixed-resolution, single-GPU detection through matching, backward, AdamW and EMA. See [Full-step CUDA graph](advanced.md#full-step-cuda-graph).                                                                                                                                                                                                                                                                                                                                                                                                |
| `gradient_checkpointing` | `bool` | `False` | **Constructor-only parameter** — pass to the model constructor (`RFDETRMedium(gradient_checkpointing=True)`), not to `train()`. Re-computes activations during backprop to reduce memory usage by ~30-40% at the cost of ~20% slower training.                                                                                                                                                                                                                                                                                                                                                     |

### Training precision

`amp_dtype` is the single setting controlling mixed precision. It accepts:

| `amp_dtype`        | Effect                                                                                                                                       |
| ------------------ | -------------------------------------------------------------------------------------------------------------------------------------------- |
| `"auto"` (default) | BF16 on NVIDIA GPUs with native BF16 (Ampere and newer); FP16 on older ones such as the T4 and V100, where BF16 is only emulated.            |
| `"bf16"`           | BF16. An explicit `"bf16"` is still honoured on GPUs that only emulate it, with a warning.                                                   |
| `"fp16"`           | FP16.                                                                                                                                        |
| `"fp8"`            | Lightning's Transformer Engine precision plugin, which replaces eligible linear and layer-normalization layers while retaining BF16 weights. |
| `None`             | Autocast disabled.                                                                                                                           |

On a T4, RF-DETR Nano trained about 2x slower in emulated BF16 than in FP16.

**Matrix multiplication precision.** `build_trainer()` still sets FP32 matrix multiplication precision to `"high"`, even with `amp_dtype=None`, which allows TF32 on supported NVIDIA GPUs. If you need full FP32 matrix multiplication, call `torch.set_float32_matmul_precision("highest")` after `build_trainer()` and before `trainer.fit()`.

**FP8 requirements:**

- A Transformer Engine-supported NVIDIA GPU; FP8 is rejected for CPU, MPS, TPU/XLA, FSDP, and DeepSpeed.
- DDP for multi-GPU FP8 training.
- An explicit integer `batch_size`: automatic batch sizing probes an unconverted model and is rejected with `amp_dtype="fp8"`; BF16/FP16 retain automatic sizing.

Hardware support and speedups vary, so benchmark the exact model and GPU before adopting it.

The constructor-only `amp` boolean is deprecated: it is consulted only when `amp_dtype` has its default value `"auto"`, and any non-default `amp_dtype` overrides it. Replace `amp=False` with `amp_dtype=None`.

See [Advanced Training — FP8 on NVIDIA CUDA](advanced.md#fp8-training-on-nvidia-cuda) for the `cuda` extra, CUDA-version compatibility, an environment check, and troubleshooting. The extra does not enable FP8 automatically and does not support Apple MPS.

## EMA (Exponential Moving Average)

| Parameter         | Type    | Default | Description                                                                                                                                                                                                                                                                                         |
| ----------------- | ------- | ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `use_ema`         | `bool`  | `True`  | Enables Exponential Moving Average of weights. Produces a smoothed checkpoint that often improves final performance. See `ema_decay` for the averaging coefficient.                                                                                                                                 |
| `ema_decay`       | `float` | `0.993` | Base EMA decay coefficient; the effective coefficient warms up according to `ema_tau`. Must be in `[0, 1]`. Only used when `use_ema=True`.                                                                                                                                                          |
| `ema_tau`         | `int`   | `100`   | Warm-up time constant in EMA updates. Set to 0 or less to use `ema_decay` directly. Only used when `use_ema=True`.                                                                                                                                                                                  |
| `eval_base_model` | `bool`  | `False` | Validation-only: also evaluate the base model. Validation forwards through one model by default — the EMA weights when EMA is active — instead of two, removing a full model forward pass from every validation batch. Set to `True` to restore the base+EMA comparison. See Evaluation Parameters. |

How the EMA weights are updated:

1. The first EMA update copies the model weights.
2. For subsequent updates, the effective decay is `ema_decay * (1 - exp(-updates / ema_tau))` when `ema_tau > 0`, where `updates` counts EMA updates including that first copy. When `ema_tau <= 0`, the effective decay is `ema_decay`.
3. The update is `effective_decay * ema + (1 - effective_decay) * weight`.

EMA updates occur every `ema_update_interval` optimizer steps, which defaults to 1.

!!! info "What is EMA?"

    EMA maintains a moving average of the model weights throughout training. This smoothed version often generalizes better than the raw weights and is commonly used for the final model.

## Checkpoint Parameters

| Parameter             | Type  | Default | Description                                                                                                                                                             |
| --------------------- | ----- | ------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `checkpoint_interval` | `int` | `10`    | Frequency (in epochs) at which model checkpoints are saved. More frequent saves provide better coverage but consume more storage.                                       |
| `skip_best_epochs`    | `int` | `0`     | Ignore the first N epochs when tracking best checkpoints and early-stopping patience. Useful when fine-tuning from a prior checkpoint. Keypoint models default to `10`. |

### Checkpoint Files

By default, validation scores only EMA weights and promotes `checkpoint_best_ema.pth` to `checkpoint_best_total.pth`. RF-DETR writes `checkpoint_best_regular.pth` only when it validates the base model (`eval_base_model=True` or EMA disabled). When it validates both models, the better score determines the final checkpoint.

| File                          | Description                                                                                                      |
| ----------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| `last.ckpt`                   | Most recent full checkpoint (for resuming)                                                                       |
| `checkpoint_<epoch>.ckpt`     | Periodic full checkpoint at an epoch                                                                             |
| `checkpoint_best_ema.pth`     | Best EMA weights; lightweight callback state when available                                                      |
| `checkpoint_best_regular.pth` | Best raw weights, written only with `eval_base_model=True` or EMA off; lightweight callback state when available |
| `checkpoint_best_total.pth`   | Final best model; lightweight callback state when available                                                      |
| `last_ema.pth`                | Final EMA weights; lightweight callback state when available                                                     |

Best validation performance uses the task metric for the model family. `best_model_metric` picks the metric:

| Model family | `"map"` (default) | `"mar"`      |
| ------------ | ----------------- | ------------ |
| Detection    | box mAP           | box mAR      |
| Segmentation | mask mAP          | box mAR      |
| Keypoint     | COCO keypoint AP  | keypoint mAR |

mAR for detection and segmentation is evaluated using the configured `eval_max_dets` limit; keypoint mAR uses fixed COCO `maxDets=20`.

## Early Stopping Parameters

| Parameter                  | Type                   | Default | Description                                                                                                               |
| -------------------------- | ---------------------- | ------- | ------------------------------------------------------------------------------------------------------------------------- |
| `early_stopping`           | `bool`                 | `False` | Enable early stopping based on the validation task metric.                                                                |
| `early_stopping_patience`  | `int`                  | `10`    | Number of epochs without improvement before stopping.                                                                     |
| `early_stopping_min_delta` | `float`                | `0.001` | Minimum metric change to qualify as an improvement.                                                                       |
| `early_stopping_use_ema`   | `bool`                 | `False` | Whether to track improvements using EMA model metrics.                                                                    |
| `best_model_metric`        | `Literal["map","mar"]` | `"map"` | Metric family for best-checkpoint selection and early stopping — mAP or mAR.                                              |
| `skip_best_epochs`         | `int`                  | `0`     | Ignore the first N epochs (0..N-1) for best-model selection and early-stopping patience. Keypoint models default to `10`. |

### Early Stopping Example

```python
model.train(
    dataset_dir="path/to/dataset",
    epochs=200,
    batch_size=4,
    early_stopping=True,
    early_stopping_patience=15,
    early_stopping_min_delta=0.005,
    skip_best_epochs=3,
)
```

This configuration will:

- Train for up to 200 epochs
- Ignore epochs 0-2 for best-checkpoint tracking and patience counting
- Stop early if the validation metric doesn't improve by at least 0.005 for 15 consecutive epochs

!!! note "Transfer learning with `pretrain_weights`"

    When fine-tuning from `pretrain_weights`, the pretrained model's epoch-0 validation metric can be artificially high relative to the training trajectory on the new dataset. This causes `checkpoint_best_total.pth` to always contain the untrained pretrained weights and may trigger early stopping prematurely. Use `skip_best_epochs` to defer best-checkpoint selection and patience counting until the model has had time to adapt.

## Logging Parameters

| Parameter     | Type   | Default | Description                                                                                                                                                                                                 |
| ------------- | ------ | ------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `tensorboard` | `bool` | `True`  | Enable TensorBoard logging. Requires `pip install "rfdetr[loggers]"`. If the `tensorboard` package is not installed, training continues with a `UserWarning` and TensorBoard output is silently suppressed. |
| `wandb`       | `bool` | `False` | Enable Weights & Biases logging. Requires `pip install "rfdetr[loggers]"`.                                                                                                                                  |
| `project`     | `str`  | `None`  | Project name for W&B logging.                                                                                                                                                                               |
| `run`         | `str`  | `None`  | Run name for W&B logging. If not specified, W&B assigns a random name.                                                                                                                                      |

### Logging Example

```python
model.train(
    dataset_dir="path/to/dataset",
    epochs=100,
    tensorboard=True,
    wandb=True,
    project="my-detection-project",
    run="experiment-001",
)
```

## Evaluation Parameters

| Parameter                    | Type                                                                           | Default     | Description                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| ---------------------------- | ------------------------------------------------------------------------------ | ----------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `eval_max_dets`              | `int`                                                                          | `500`       | Maximum detections per image for detection/segmentation COCO AP and AR evaluation. Keypoint AP/AR uses fixed COCO `maxDets=20`; lower values speed up detection/segmentation evaluation.                                                                                                                                                                                                                                                      |
| `eval_interval`              | `int`                                                                          | `1`         | Skip the whole COCO validation loop (forward pass, metric compute, EMA forward) on epochs that aren't a multiple of N, to reduce evaluation overhead during long training runs. The final epoch always validates regardless of this setting.                                                                                                                                                                                                  |
| `log_per_class_metrics`      | `bool`                                                                         | `False`     | Log per-class AP metrics to the console and loggers. A positive `min_class_support` also requires per-class AP computation even when logging is off. Aggregate mAP/mAR and F1 metrics remain available either way.                                                                                                                                                                                                                            |
| `min_class_support`          | `int`                                                                          | `0`         | Minimum ground-truth instances a class needs in the evaluated split to count toward `<split>/mAP_50_95_gated` and the macro-F1 threshold sweep. Above `0` with `best_model_metric="map"`, best-checkpoint selection and early stopping monitor the gated mAP; `best_model_metric="mar"` and keypoint models keep their ungated monitors. `0` disables gating. See [Long-tailed datasets](#long-tailed-datasets).                              |
| `class_agnostic_eval`        | `bool`                                                                         | `False`     | Also evaluate boxes with every label collapsed to one class, logged as `<split>/mAP_50_95_agnostic` and `<split>/mAP_50_agnostic`. Adds a second box-metric accumulation to every validation and test epoch: one more host copy of the box state (boxes, scores, ground truth) and one more `all_gather` per list state under DDP, never streamed, even with `eval_backend="hotcoco_streaming"`.                                              |
| `eval_backend`               | `Literal["hotcoco","hotcoco_streaming","faster_coco_eval","ufcoco","vernier"]` | `"vernier"` | COCO evaluation backend for detection and segmentation mAP. All of them ship with `rfdetr[train]` and return identical metrics; `"vernier"` additionally requires a box on every annotation, so it cannot evaluate a mask-only run. `"faster_coco_eval"` selects the previous, slower evaluator, `"ufcoco"` selects ultrafast-pycocotools and `"hotcoco"` selects hotcoco; `"hotcoco_streaming"` matches each validation batch as it arrives. |
| `eval_base_model`            | `bool`                                                                         | `False`     | Also evaluate the base model during validation, restoring the base+EMA two-forward comparison. Has no effect when EMA is disabled. See [EMA](#ema-exponential-moving-average).                                                                                                                                                                                                                                                                |
| `eval_masks_head_resolution` | `bool`                                                                         | `False`     | Segmentation only. Skip upsampling predicted masks to full image resolution during validation, comparing at the mask head's native (lower) resolution instead. `val/segm_mAP_50_95` is then not comparable to a full-resolution run. No effect on `RFDETR.predict` output.                                                                                                                                                                    |
| `progress_bar`               | str \| bool \| None                                                            | `None`      | Progress bar style: `"tqdm"`, `"rich"`, or `None`. Legacy booleans are still accepted. `"rich"` leaves each completed epoch's bar in the terminal history instead of overwriting it.                                                                                                                                                                                                                                                          |

### Validation performance

- `log_per_class_metrics=False` is the default. It retains aggregate mAP/mAR and F1/precision/recall while omitting per-class rows. It skips per-class AP computation unless `min_class_support > 0`, which requires per-class AP for the gated mean. Set it to `True` when per-class reporting is needed.
- `compute_val_loss="auto"` is the default. It computes `val/loss` only when a configured scheduler, checkpoint, or early-stopping callback monitors that key. Set it to `True` to always log validation loss or `False` to disable it. At fit start, RF-DETR rejects `False` if a configured consumer monitors `val/loss`. A standalone `trainer.validate()` skips this check. When computed, `val/loss` describes whichever model validation forwards through — the EMA model when EMA is active and `eval_base_model=False`, the base model otherwise.
- `eval_base_model=False` is the default: validation runs **one** forward pass per batch, through the EMA weights when EMA is active and through the base weights otherwise.
    - Sharded strategies and multi-device XLA disable EMA even with `use_ema=True`.
    - `val/mAP_*` and per-class `val/AP/<class>` report the model that was evaluated — the EMA model under the default — so schedulers, early stopping, checkpoint monitors and dashboards keep receiving a real number.
    - With EMA active, `val/ema_*` and `val/ema_AP/<class>` remain available for explicit EMA monitors.
    - When only EMA weights are scored, RF-DETR skips the regular checkpoint and promotes `checkpoint_best_ema.pth` to `checkpoint_best_total.pth`.
- With EMA active, `eval_base_model=True` restores the previous behaviour: the base model is evaluated under `val/mAP_*`, the EMA model under `val/ema_*`, and both checkpoint tracks run. It costs one extra forward pass per validation batch.
- `eval_interval` controls validation frequency, not the cost of a validation epoch: non-evaluation epochs skip the complete validation loop, while the final epoch always evaluates.
- Lowering `eval_max_dets` can reduce detection/segmentation evaluation work, but it also changes AP and AR semantics. Keypoint evaluation keeps COCO `maxDets=20`.
- Segmentation validation compares masks at full image resolution, so its cost grows with image size.
    - The metric run-length encodes masks on CUDA when they are there and copies only the encoded runs to host memory; masks on any other device are encoded on the CPU.
    - `eval_masks_head_resolution=True` also skips the upsample to full resolution and is still faster, but `val/segm_mAP_50_95` is then not comparable to a full-resolution run.
    - On 500 COCO val2017 images upscaled to about 1920x1440, `RFDETRSegMedium` on an RTX 4090 validates in 19.2 s with it and in 24.7 s without.
- `eval_backend` selects the COCO evaluator; see [Evaluation backends](#evaluation-backends) below.

### Evaluation backends

All backends ship with `rfdetr[train]`; pass `eval_backend=...` to `model.train(...)` or `model.evaluate(...)`.

| `eval_backend`        | Evaluator                                                                                                                                                        |
| --------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `"vernier"` (default) | [vernier](https://github.com/NoeFontana/vernier). Requires a box on every annotation.                                                                            |
| `"faster_coco_eval"`  | The previous, slower evaluator.                                                                                                                                  |
| `"hotcoco"`           | [hotcoco](https://github.com/derekallman/hotcoco), a Rust COCO evaluator.                                                                                        |
| `"hotcoco_streaming"` | hotcoco's `StreamingEval`, matching each validation batch as it arrives.                                                                                         |
| `"ufcoco"`            | [ultrafast-pycocotools](https://github.com/developer0hye/ultrafast-pycocotools), Rust; reproduces pycocotools' precision, recall and score arrays byte for byte. |

Common to all:

- Metrics are identical, not merely close: the parity tests compare every aggregate, per-class and class-ID output of every backend for box-only and box-plus-mask evaluation and require exact equality.
- The knob changes the cost of `compute()`, not the validation forward pass that usually dominates a validation epoch, so it matters most on large validation sets.
- Keypoint evaluation uses its own OKS path and is unaffected, as is the ONNX/TensorRT benchmark evaluator.
- To add a new `eval_backend` or benchmark an existing one, see [Advanced Training → COCO Evaluation Backends](advanced.md#coco-evaluation-backends).

#### vernier

`"vernier"` is the one backend that requires a box on every annotation, so it cannot evaluate a mask-only run: an `iou_type` without `"bbox"` is rejected when the metric is constructed rather than at `compute()`, so the run fails immediately instead of after a validation epoch.

On a synthetic COCO-val-shaped state (5,000 images, 300 detections per image, 80 classes, box-only) one Linux four-core `compute()` took 3.18 s on `hotcoco` against 1.86 s on `vernier`, a ~1.7x speedup; the macOS-CPU figures below were measured on a different machine and are not directly comparable to these. The margin is wider away from that shape: on the 20-class synthetic configuration `vernier` is 2.1-2.3x `hotcoco` on box-only and 5.9-8.6x on box-plus-mask evaluation, at every core count from one to eight. These are single-process timings; under multi-GPU DDP each rank merges the gathered state and runs the whole `compute()` itself, so the ranks evaluate concurrently and the wall-clock saving per validation epoch may differ.

#### hotcoco

On synthetic COCO-val-shaped state (5,000 images, 36.6k ground-truth boxes, 300 detections per image, 80 classes, `eval_max_dets=500`) one macOS-CPU `compute()` took 6.2 s on `faster_coco_eval` against 1.1 s on `hotcoco`.

#### ufcoco

The selection reaches the validation, train-split and EMA metrics alike, and the parity tests hold it to the same exact equality against `faster_coco_eval` as `hotcoco`, for box-only and box-plus-mask evaluation at `eval_max_dets` 100 and 500.

#### hotcoco_streaming

Each validation batch is matched in the validation step, and the end of the epoch only accumulates and summarizes. Metrics are bit-identical to `"hotcoco"`. Timings on synthetic data on an Apple M-series CPU:

- **Box only** (2,000 images with 300 box detections each): the end-of-epoch step took 0.025 s instead of 0.238 s, but the whole evaluation took 1.05 s instead of 0.29 s.
- **bbox+segm** (200 images, 100 detections each): the end-of-epoch step took 0.005 s instead of 0.178 s and the whole evaluation 0.66 s instead of 0.71 s.

The box-only whole evaluation is slower because building the per-batch records costs more than the batch path's array load.

- **Memory:** it keeps the stored evaluation state for the fallback and adds the stream's matching state during the epoch, but skips the full COCO dataset build at the end; peak memory has not been measured.
- **Fallback:** streaming needs the model's `num_classes` and a single process. Under DDP, with a label outside `[0, num_classes]`, or after the metric is pickled mid-epoch, it evaluates in one batch exactly as `"hotcoco"` does and logs why.

### Long-tailed datasets

Macro-averaged metrics give every class the same weight, so on a long-tailed dataset a class with two or three validation instances moves `val/mAP_50_95` as much as a class with thousands, and its AP jumps between 0 and 1 from one epoch to the next. Two opt-in settings make the reported numbers, and the checkpoint they select, less sensitive to that:

- `min_class_support=N` logs `<split>/mAP_50_95_gated` beside `<split>/mAP_50_95`: the mean of per-class AP over the classes with at least `N` non-crowd ground-truth instances in the evaluated split. Segmentation models also log `<split>/segm_mAP_50_95_gated`, and the EMA track logs the `ema_` variants. The confidence-threshold sweep maximises macro-F1 over the same classes. Classes below the floor are still evaluated. With `log_per_class_metrics=True` they keep their rows in the per-class table, which gains a `Support` column, and their `<split>/AP/<class>` keys; with the default `False` there are no per-class rows, Support column or AP keys at all. If no class reaches the floor, the gated mAP falls back to the all-class mAP, `val/F1`, `val/precision` and `val/recall` fall back to every class with ground truth, and one warning per split is logged on the main process.
- With `min_class_support` above `0` and `best_model_metric="map"`, `checkpoint_best_*.pth` selection and early stopping monitor the gated key (`val/mAP_50_95_gated`, or `val/segm_mAP_50_95_gated` for segmentation). `best_model_metric="mar"` and keypoint models keep their ungated monitors, because only box and mask mAP have a gated variant. `<split>/mAP_50_95` itself is never changed. The floor makes the metric compute per-class AP even when `log_per_class_metrics=False`.
- `class_agnostic_eval=True` scores the same boxes a second time with every predicted and ground-truth label collapsed to a single class, logged as `<split>/mAP_50_95_agnostic` and `<split>/mAP_50_agnostic` for validation and test. A query the model scores under several labels counts once, at its highest score. The rows come from the class-aware top-`num_select` selection of query x class pairs and are de-duplicated per query afterwards, so a query displaced from that selection by another query's extra labels is not recovered, and agnostic recall can read lower than a selection made directly over queries. A high agnostic mAP next to a low class-aware mAP often means objects are found but named wrongly, but not always: class-aware mAP averages the per-class APs with equal weight, while the agnostic score pools the objects of every class, so finding every common-class object and missing a rare class produces the same gap with every label correct. Check the per-class table before attributing the gap to misclassification. It is box-only, also for segmentation models, and follows the model validation forwards through (the EMA model by default).

## Keypoint Preview Parameters

These parameters apply when training `RFDETRKeypointPreview` on COCO keypoint annotations or Ultralytics YOLO pose labels.

| Parameter                     | Type                  | Default | Description                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| ----------------------------- | --------------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `num_keypoints_per_class`     | `list[int]`           | `[17]`  | **Constructor parameter** — pass to `RFDETRKeypointPreview(num_keypoints_per_class=...)`. Keypoint schema by model label slot. A zero entry marks a detection-only class slot; legacy checkpoints may use a background-first `[0, 17]` schema.                                                                                                                                                                                                                                                                                                                                              |
| `keypoint_flip_pairs`         | `list[int]`           | `[]`    | Flat left/right keypoint index pairs used to swap joints after horizontal-flip augmentation. YOLO `flip_idx` metadata is a permutation; RF-DETR converts it to this pair-list form during automatic schema inference when possible — it extracts only symmetric mutual pairs where `flip_idx[i] == j` and `flip_idx[j] == i`. Asymmetric entries and self-mapped keypoints (`flip_idx[i] == i`) are silently omitted; supply `keypoint_flip_pairs` explicitly when your `flip_idx` includes such entries. See the note below for what an empty list means for horizontal-flip augmentation. |
| `keypoint_l1_loss_coef`       | `float`               | `1.0`   | Weight for keypoint coordinate L1 loss in keypoint preview training.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `keypoint_findable_loss_coef` | `float`               | `1.0`   | Weight for keypoint findable/objectness loss.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `keypoint_visible_loss_coef`  | `float`               | `1.0`   | Weight for keypoint visibility loss.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `keypoint_nll_loss_coef`      | `float`               | `1.0`   | Weight for keypoint negative-log-likelihood loss.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `keypoint_oks_sigmas`         | `list[float] \| None` | `None`  | Per-keypoint OKS sigma values used for COCO AP evaluation. When `None`, 17-keypoint person datasets use the evaluator's standard COCO sigmas and custom keypoint counts use RF-DETR's uniform custom fallback. Pass explicit values, such as schema-inferred sigmas, when you need a specific custom OKS policy.                                                                                                                                                                                                                                                                            |

!!! warning "`keypoint_flip_pairs`: `None` vs `[]` vs a populated list"

    This value is tri-state, and the state — not just the value — controls whether horizontal-flip augmentations run at all, on both the default torchvision-native pipeline (`aug_config=None`) and a custom Albumentations `aug_config`:

    - `None` marks a detection-only pipeline. Horizontal-flip augmentations (torchvision's default flip, or `HorizontalFlip`/`Flip`/`D4` in your `aug_config`) are always kept, since there are no keypoint annotations that a flip could invalidate.
    - `[]` on a keypoint pipeline means no flip pairs are defined. RF-DETR then drops horizontal-flip augmentations rather than flip an image without knowing which keypoints to swap — this is intentional annotation-safety behavior, not a bug, but easy to trip over if you set `keypoint_flip_pairs=[]` yourself without expecting the augmentation to disappear.
    - A populated list on a keypoint pipeline supplies the actual left/right index pairs, so horizontal-flip augmentations run and swap the paired keypoints.

    The current pydantic default for `keypoint_flip_pairs` is `[]`, matching the field definition in `src/rfdetr/config.py`. See `_build_torchvision_pipeline` in `src/rfdetr/datasets/coco.py` for the default-backend gating check, and `AlbumentationsWrapper.from_config` in `src/rfdetr/datasets/transforms.py` for the Albumentations-backend equivalent — both use the same `keypoint_flip_pairs is not None and not keypoint_flip_pairs` check.

Keypoint training also accepts `augmentation_backend="kornia"` on CUDA when Kornia is installed. The default remains `"cpu"`; `"gpu"` is an alias for `"kornia"`, and an explicit `"auto"` can select Kornia on CUDA. The GPU pipeline:

- transforms keypoint coordinates with images and boxes;
- keeps visibility for joints inside the image;
- zeroes the x, y and visibility of joints outside the image or with visibility \<= 0;
- swaps paired joints after a horizontal flip;
- with an empty `keypoint_flip_pairs`, disables horizontal flips, as the CPU backends do.

Kornia follows the CPU paths' continuous keypoint coordinates (`x` flips to `W - x`). Boxes share that continuous frame on every model, detection and segmentation included: the Kornia path shifts boxes and keypoints half a pixel into Kornia's pixel-index frame (`x` flips to `W - 1 - x`) before its transforms and back after them.

The libraries can also sample transforms differently, so this option does not promise identical augmentation distributions or a training-speed gain.

!!! note "OKS sigma values: flat vs per-keypoint"

    `infer_coco_keypoint_schema` and `infer_yolo_keypoint_schema` return a flat sigma of 0.1 for all inferred keypoints, and the keypoint demos pass those values explicitly for custom datasets. If `keypoint_oks_sigmas=None`, COCO person-keypoint evaluation uses the standard 17-keypoint COCO sigmas, while non-17 custom keypoint counts use RF-DETR's uniform custom fallback. Flat custom sigmas are not directly comparable to official COCO benchmark numbers.

## Advanced Parameters

The parameters below are available for fine-grained control over training behaviour. Most users can leave these at their defaults.

### Scheduler and Regularization

| Parameter               | Type              | Default      | Description                                                                                                                                                                                                             |
| ----------------------- | ----------------- | ------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `lr_scheduler`          | `str \| Callable` | `"step"`     | Scheduler preset (`"step"`/`"cosine"`), dotted import path, or callable. See [Custom LR scheduler](customization.md#custom-lr-scheduler).                                                                               |
| `lr_scheduler_kwargs`   | `dict`            | `{}`         | Keyword arguments forwarded to an explicit scheduler; for the managed presets carries `lr_drop` (default 100, epoch of the 10x step drop) and `min_factor` (default 0.0, cosine floor as a fraction of the initial LR). |
| `lr_scheduler_interval` | `str`             | `"step"`     | Stepping cadence for explicit schedulers: `"step"` (per optimizer step) or `"epoch"`. Managed presets always step per step.                                                                                             |
| `lr_scheduler_monitor`  | `str`             | `"val/loss"` | Metric fed to `ReduceLROnPlateau` (stepped once per epoch).                                                                                                                                                             |
| `optimizer`             | `str \| Callable` | `"adamw"`    | Optimizer name, dotted import path, or callable. See [Custom optimizer](customization.md#custom-optimizer).                                                                                                             |
| `optimizer_kwargs`      | `dict`            | `{}`         | Keyword arguments forwarded to the optimizer constructor; ignored (with a warning) for callables.                                                                                                                       |
| `warmup_epochs`         | `float`           | `0.0`        | Epochs of linear LR warmup; must not be negative. For explicit schedulers this prepends a `SequentialLR` warmup ramp, skipped for `ReduceLROnPlateau` and, with `lr_scheduler_interval="epoch"`, for 1 epoch or less.   |
| `drop_path`             | `float`           | `0.0`        | Stochastic depth drop-path rate applied to the backbone. Higher values add more regularization. Must be in `[0, 1)`.                                                                                                    |

### Runtime and Accelerator

| Parameter              | Type             | Default  | Description                                                                                                                                                              |
| ---------------------- | ---------------- | -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `accelerator`          | `str`            | `"auto"` | PyTorch Lightning accelerator selection. `"auto"` picks GPU if available, then MPS, then CPU.                                                                            |
| `seed`                 | `int`            | `None`   | Global random seed for reproducibility. `None` means no fixed seed is set.                                                                                               |
| `fp16_eval`            | `bool`           | `False`  | **Deprecated, no effect.** Evaluation precision follows `amp_dtype`; set `amp_dtype="fp16"` instead. Removed in v1.14.                                                   |
| `compute_val_loss`     | `bool \| "auto"` | `"auto"` | Compute and log validation loss only when a configured consumer monitors `val/loss`. Set `True` to always compute it or `False` to disable it.                           |
| `compute_test_loss`    | `bool`           | `True`   | Compute and log the detection loss during the final test run.                                                                                                            |
| `num_sanity_val_steps` | `int`            | `0`      | PyTorch Lightning sanity-check validation batches run before training starts. `0` disables it (the default); increase to catch val-path errors before a full epoch runs. |

### DataLoader Tuning

| Parameter            | Type          | Default | Description                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| -------------------- | ------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `pin_memory`         | `bool`        | `None`  | Pin host memory in the DataLoader for faster GPU transfers. With `None`, RF-DETR enables pinning only when `DEVICE` is `"cuda"` and `accelerator` is `"auto"`, `"gpu"`, or `"cuda"`.                                                                                                                                                                                                                                                                                                                                                                                      |
| `uint8_transfer`     | `bool`        | `False` | Transfer byte-valued training images as uint8 and convert to float32 on the training device. The image payload is four times smaller. CPU augmentations that produce floats keep their precision, and a batch with any float image is collated and transferred as float32, so the saving applies only to batches whose images all stay uint8. Exception: with the Kornia backend, an `aug_config` entry that Kornia runs on the CPU before the resize, such as `Rotate` or `Perspective`, turns every image into float32 even at `p=0.0`, so the payload does not shrink. |
| `persistent_workers` | `bool`        | `None`  | Keep DataLoader worker processes alive between epochs. With `None`, RF-DETR enables persistent workers when `num_workers > 0`.                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `prefetch_factor`    | `int`         | `None`  | Number of batches to prefetch per DataLoader worker. `None` uses PyTorch's built-in default.                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `pack_targets`       | `bool`        | `True`  | Concatenate target dicts before crossing the DataLoader worker boundary. See the contract below; set `False` to opt out.                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `pad_targets_to`     | `int \| None` | `None`  | Pad every training image's targets to this many rows so the loss keeps one tensor shape across batches. `None` keeps the variable-length path CUDA wants; set it on XLA/TPU, where a new per-image box count recompiles the graph. Applies to the training loader only.                                                                                                                                                                                                                                                                                                   |

#### Target packing

With `pack_targets=True`, train, validation, test, and predict loaders yield batches whose target element is `PackedTargets` whenever packing is lossless.

The Lightning `transfer_batch_to_device` hook accepts those batches or an unpacked tuple of target dicts. It materializes each packed field directly into its own independently owned per-sample tensor on the target device, producing the same plain per-sample dict list that training, validation, test, and prediction hooks receive on the unpacked path. Batches that cannot be packed losslessly retain their original tuple of dicts.

#### Target padding

With `pad_targets_to` set:

- **Training loader only.** Validation, test and predict keep the real targets, since padded rows would otherwise be counted as ground truth by COCO matching.
- **Always packed.** Padding runs before packing in the collate seam, so a batch with both options set always packs, at the padded shape.
- **Semantically transparent.** The padded columns get a query-independent matcher cost so they cannot displace a real target, and the box losses and `class_error` are masked to the real rows.
- **Extra boxes are dropped.** An image whose real ground-truth count exceeds `pad_targets_to` has its extra boxes dropped from training, logged as a warning.

Leave `pad_targets_to` unset in these cases, which raise instead of silently including padded rows in the loss:

- segmentation models and keypoint models;
- the position-supervised, varifocal and plain focal classification branches (`ia_bce_loss=False`).

`setup("fit")` raises `ValueError` if `pad_targets_to` is set and the augmentation backend resolves to Kornia, because the GPU pipeline reconstructs its own real/filler mask from the padded box count and strips it back to a variable row count, undoing the fixed shape. These resolve to Kornia:

- `"kornia"` and `"gpu"`;
- `"auto"` on CUDA with Kornia installed;
- `"cpu"` on the same host if Albumentations is absent.

Set `augmentation_backend="torchvision"` or `"albumentations"` to avoid automatic selection.

#### Unreadable images

`skip_unreadable_images` (`bool`, default `False`) is an opt-in for long or multi-GPU runs on storage where a read can fail.

**By default** an image the training loader cannot read (a missing file, an I/O error, or a truncated or unidentifiable file) ends the run:

- COCO: the error is raised in the DataLoader worker.
- YOLO: an unreadable image header fails the dataset build, including when a file disappears after YOLO lists it. YOLO ignores labels with no matching image at listing time.
- Under DDP, a failure on rank 0 can leave the other ranks blocked until the process-group timeout.

The option keeps the run alive; it does not prevent a hang.

**With `skip_unreadable_images=True`** the loader goes through these steps:

1. The read is attempted three times, with a 0.5 s and then a 1 s pause, because a short read from network storage looks the same as a truncated file. Each failed attempt logs a warning naming the file.
2. If the image is still unreadable, the next readable sample of the dataset, image and annotations together, is returned in its place and one error naming the file is logged, so every DDP process keeps the same number of batches.
3. If the 10 following samples are unreadable too, the process pauses once more for 1 s and tries the requested image once more and then those samples again, because a storage stall longer than the retries fails every candidate alike. A file already known unreadable is not read again.
4. The worst case is 24 reads and 2.5 s of pauses, and only then is a `RuntimeError` raised, since the dataset or its filesystem is broken.

![Flow for one unreadable training image: three reads with pauses of 0.5 s and 1 s, then the next 10 samples, then a 1 s pause, the requested image once more and those samples again, and only then a RuntimeError. Any successful read ends the search.](../../assets/unreadable-images.svg){ loading=lazy }

**Special cases:**

| Case                                                                                           | Behaviour                                                                                 |
| ---------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| A file Pillow reports as corrupt on open or decode                                             | Counts as unreadable, like a truncated one.                                               |
| Process-resource error (too many open files, out of memory, `EAGAIN` when a worker is spawned) | Retries for the requested image; ends the run without substitution if those retries fail. |
| Process-resource error while reading a substitute                                              | Ends the run immediately, without retries.                                                |
| Crash of the decoder process                                                                   | Not covered; ends the run.                                                                |
| Validation and test loaders                                                                    | Always raise, because a substituted sample would be scored twice.                         |
| WebDataset                                                                                     | Not covered: a shard is read as one stream. The option applies to COCO and YOLO datasets. |

**YOLO headers at dataset build.** A header that stays unreadable while the training dataset is built (after the same retries) marks that sample unreadable for the whole run, so it keeps being substituted on that process even if the file is repaired later; an error naming the file is logged when this happens. The retry pauses of all header reads in one dataset build share a 30 s budget, so that unreadable files scattered through a large dataset cannot stall startup. Once it is spent, a warning is logged and each remaining header is read once, without a retry, so a passing read failure from then on also marks its sample unreadable for the run.

!!! warning "A substituted sample changes the run"

    It changes the batch it lands in, so the run no longer matches one with the file intact. Search the log for `is unreadable` to find and repair the files.

## Complete Parameter Reference

Below is a summary table of all training parameters:

| Parameter                    | Type                                                                           | Default        | Description                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| ---------------------------- | ------------------------------------------------------------------------------ | -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `dataset_dir`                | str                                                                            | Required       | Path to COCO or YOLO formatted dataset with train/valid/test splits.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `output_dir`                 | str                                                                            | "output"       | Directory for checkpoints, logs, and other training artifacts.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `epochs`                     | int                                                                            | 100            | Number of full passes over the dataset; at least 1.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `batch_size`                 | int or "auto"                                                                  | 4              | Samples per iteration. Set to `"auto"` to let RF-DETR probe the GPU for the largest safe batch size. Balance with `grad_accum_steps`.                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `grad_accum_steps`           | int                                                                            | 1              | Gradient accumulation steps for effective larger batch sizes.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `eval_batch_size`            | int or None                                                                    | None           | Batch size for validation, test and predict dataloaders. `None` inherits `batch_size`; `no_grad` avoids autograd activation storage, but in-fit evaluation still shares device memory with the model and optimizer state.                                                                                                                                                                                                                                                                                                                                                 |
| `lr`                         | float                                                                          | 1e-4           | Learning rate for the model (excluding encoder).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `lr_encoder`                 | float                                                                          | 1.5e-4         | Learning rate for the backbone encoder.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `resolution`                 | int or (height, width)                                                         | Model-specific | Input image size: a side length, or a `(height, width)` pair whose sides are each divisible by the selected model's `patch_size * num_windows`.                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `weight_decay`               | float                                                                          | 1e-4           | L2 regularization coefficient.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `device`                     | str                                                                            | None           | Training device: cuda, cpu, or mps; None auto-detects.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `use_ema`                    | bool                                                                           | True           | Enable Exponential Moving Average of weights.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `ema_decay`                  | `float`                                                                        | `0.993`        | Base EMA decay coefficient; the effective coefficient warms up according to `ema_tau`. Must be in `[0, 1]`. Only used when `use_ema=True`.                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `ema_tau`                    | int                                                                            | 100            | EMA warm-up time constant in EMA updates; 0 or less uses `ema_decay` directly.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `compile`                    | bool                                                                           | False          | Constructor-only `torch.compile` training optimization.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `cuda_graphs`                | bool                                                                           | False          | Constructor-only, single-GPU CUDA graph replay for detection training.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `full_step_cuda_graph`       | bool                                                                           | False          | Constructor-only, single-device detection training step capture.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `gradient_checkpointing`     | bool                                                                           | False          | Trade compute for memory during backprop.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `checkpoint_interval`        | int                                                                            | 10             | Save checkpoint every N epochs.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `resume`                     | str                                                                            | None           | Path to checkpoint for resuming training.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `tensorboard`                | bool                                                                           | True           | Enable TensorBoard logging.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `wandb`                      | bool                                                                           | False          | Enable Weights & Biases logging.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `project`                    | str                                                                            | None           | W&B project name.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `run`                        | str                                                                            | None           | W&B run name.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `early_stopping`             | bool                                                                           | False          | Enable early stopping.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `early_stopping_patience`    | int                                                                            | 10             | Epochs without improvement before stopping.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `early_stopping_min_delta`   | float                                                                          | 0.001          | Minimum validation metric change to qualify as improvement.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `early_stopping_use_ema`     | bool                                                                           | False          | Use EMA model for early stopping metrics.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `best_model_metric`          | `Literal["map","mar"]`                                                         | "map"          | Metric family for best-checkpoint selection and early stopping — mAP or mAR.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `eval_max_dets`              | int                                                                            | 500            | Maximum detections per image for detection/segmentation COCO AP and AR evaluation. Keypoint AP/AR uses fixed COCO `maxDets=20`.                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `eval_interval`              | int                                                                            | 1              | Skip the whole validation loop on epochs not a multiple of N; final epoch always validates.                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `log_per_class_metrics`      | bool                                                                           | False          | Log per-class AP metrics. A positive `min_class_support` also requires per-class AP computation even when logging is off.                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `min_class_support`          | int                                                                            | 0              | Minimum ground-truth instances for a class to count toward the gated mAP, the F1 sweep and `map` model selection (not keypoint models); 0 disables gating.                                                                                                                                                                                                                                                                                                                                                                                                                |
| `class_agnostic_eval`        | bool                                                                           | False          | Also log box mAP with every label collapsed to one class (`<split>/mAP_50_95_agnostic`).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `eval_backend`               | `Literal["hotcoco","hotcoco_streaming","faster_coco_eval","ufcoco","vernier"]` | "vernier"      | COCO evaluation backend; `"faster_coco_eval"` selects the previous, slower evaluator, `"ufcoco"` for ultrafast-pycocotools, `"hotcoco"` for hotcoco and `"hotcoco_streaming"` for hotcoco matching each batch as it arrives.                                                                                                                                                                                                                                                                                                                                              |
| `eval_base_model`            | bool                                                                           | False          | Also evaluate the base model during validation (two forward passes). Has no effect when EMA is disabled.                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `eval_masks_head_resolution` | bool                                                                           | False          | Segmentation only. Compare masks at native (lower) resolution instead of upsampling; not comparable across runs.                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `progress_bar`               | str \| bool \| None                                                            | None           | Progress bar style: `"tqdm"`, `"rich"`, or `None`. Legacy booleans are still accepted.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `accelerator`                | str                                                                            | "auto"         | PyTorch Lightning accelerator. "auto" selects GPU/MPS/CPU automatically.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `seed`                       | int                                                                            | None           | Random seed for reproducibility. None means no fixed seed.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `lr_scheduler`               | str \| Callable                                                                | "step"         | Scheduler preset ("step"/"cosine"), dotted import path, or callable.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `lr_scheduler_kwargs`        | dict                                                                           | {}             | Keyword arguments for an explicit scheduler; for the managed presets carries lr_drop (default 100, epoch of the 10x step drop) and min_factor (default 0.0, cosine floor).                                                                                                                                                                                                                                                                                                                                                                                                |
| `lr_scheduler_interval`      | str                                                                            | "step"         | Explicit-scheduler stepping cadence: "step" or "epoch".                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `lr_scheduler_monitor`       | str                                                                            | "val/loss"     | Metric fed to ReduceLROnPlateau.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `warmup_epochs`              | float                                                                          | 0.0            | Number of linear warmup epochs at the start of training; must not be negative.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `drop_path`                  | float                                                                          | 0.0            | Stochastic depth drop-path rate for the backbone; in `[0, 1)`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `compute_val_loss`           | bool \| "auto"                                                                 | "auto"         | Compute validation loss only for a configured `val/loss` consumer; `True` forces it and `False` disables it.                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `compute_test_loss`          | bool                                                                           | True           | Compute and log loss during the test run.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `num_sanity_val_steps`       | int                                                                            | 0              | PTL sanity-check validation batches run before training starts. 0 disables it; increase to catch val-path errors early.                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `fp16_eval`                  | bool                                                                           | False          | **Deprecated, no effect.** Evaluation precision follows `amp_dtype`; set `amp_dtype="fp16"` instead.                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `pin_memory`                 | bool                                                                           | None           | Pin DataLoader memory. With `None`, RF-DETR enables pinning only when `DEVICE` is `"cuda"` and `accelerator` is `"auto"`, `"gpu"`, or `"cuda"`.                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `uint8_transfer`             | `bool`                                                                         | `False`        | Transfer byte-valued training images as uint8 and convert to float32 on the training device. The image payload is four times smaller. CPU augmentations that produce floats keep their precision, and a batch with any float image is collated and transferred as float32, so the saving applies only to batches whose images all stay uint8. Exception: with the Kornia backend, an `aug_config` entry that Kornia runs on the CPU before the resize, such as `Rotate` or `Perspective`, turns every image into float32 even at `p=0.0`, so the payload does not shrink. |
| `persistent_workers`         | bool                                                                           | None           | Keep DataLoader workers alive between epochs. With `None`, RF-DETR enables persistent workers when `num_workers > 0`.                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `prefetch_factor`            | int                                                                            | None           | Number of batches prefetched per worker. None uses PyTorch default.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `pack_targets`               | bool                                                                           | True           | Concatenate target dicts before crossing the DataLoader worker boundary. See DataLoader Tuning; set False to opt out.                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `pad_targets_to`             | `int \| None`                                                                  | `None`         | Pad training targets to this many rows, for a shape-stable XLA/TPU graph. See DataLoader Tuning; training loader only.                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `skip_unreadable_images`     | bool                                                                           | False          | Opt-in: replace an unreadable training image with the next readable sample and log an error. See DataLoader Tuning.                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
