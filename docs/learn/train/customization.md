---
description: Customize RF-DETR training with PyTorch Lightning primitives. Direct access to RFDETRModelModule, RFDETRDataModule, and build_trainer.
---

# Custom Training API

The high-level `RFDETR.train()` method is the quickest path to fine-tuning, but the underlying training primitives are fully public and are the **recommended path for any customisation**: custom callbacks, alternative loggers, mixed-precision overrides, multi-GPU strategies, or integration with external training frameworks.

!!! tip "Quickstart vs. customisation"

    If you want to start training with minimal code, use `model.train()` — it sets up and runs the full PTL stack automatically. Come here when you need to take direct control over any part of that stack.

## How `RFDETR.train()` relates to PTL

When you call `model.train(...)`, three things happen internally:

```python
from rfdetr.training import RFDETRModelModule, RFDETRDataModule, build_trainer

module = RFDETRModelModule(model_config, train_config)
datamodule = RFDETRDataModule(model_config, train_config)
trainer = build_trainer(train_config, model_config)
trainer.fit(module, datamodule, ckpt_path=train_config.resume or None)
```

Each of these objects is a standard PTL class. You can construct them directly, modify them, swap out callbacks, or replace the trainer entirely.

The animated blueprint follows one batch through a training step. The left half is the data path, top to bottom: the dataset holds images with annotations, augmentation applies a random set of transforms such as rotate, scale and flip to both together, and the augmented samples are composed into a batch. The batch then forks: the images go to the network on the right, the annotations go on to the compare step. The network turns the images into predictions, the predictions are compared with the annotations to give the loss, and the loss goes back into the network as a gradient for every weight, after which the optimizer step changes the weights. Nothing goes back to the data. A symbol moves along the flow and changes with the data it stands for: an image, an augmented image, a batch tensor, predicted boxes, the loss, gradients and the weights. The half that is working is bright and the other half is dimmed. Each stage is tagged with what it changes.

![A blueprint of one training step with a symbol that follows the data. Left, the data path: 1 the dataset holds images with annotations and is unchanged; 2 augmentation applies a random set of transforms, for example rotate, scale and flip, to the image and moves the annotations with it; 3 the augmented samples are composed into a float batch tensor with a list of targets. The batch forks: images go to the network, annotations go to the compare step. Right, the model: 4 the network reads its weights and turns the images into predictions; 5 the predictions are boxes with class scores; 6 they are compared with the annotations; 7 the loss gives one number. The loss goes back into the network only, as a gradient for every weight clipped to a norm of 0.1, and the AdamW step changes the weights and the EMA copy. Nothing goes back to the data. After the last batch the epoch validates without augmentation, computes COCO mAP, saves the best checkpoints and checks early stopping if enabled.](../../assets/training-loop.svg){ loading=lazy }

---

## RFDETRModelModule

`RFDETRModelModule` is a `pytorch_lightning.LightningModule`. It owns the model weights, the criterion, the postprocessor, and the optimizer/scheduler configuration.

```python
from rfdetr.config import (
    RFDETRMediumConfig,
    TrainConfig,
)  # config classes live in rfdetr.config, not the top-level rfdetr namespace
from rfdetr.training import RFDETRModelModule

model_config = RFDETRMediumConfig(num_classes=10)
train_config = TrainConfig(
    dataset_dir="path/to/dataset",
    epochs=50,
    batch_size=4,
    grad_accum_steps=4,
    lr=1e-4,
    output_dir="output",
)

module = RFDETRModelModule(model_config, train_config)
```

### Lifecycle hooks

| Hook                       | Behaviour                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| -------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `on_fit_start`             | Seeds RNGs when `train_config.seed` is set.                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `on_train_batch_start`     | Applies the per-batch multi-scale resize when `train_config.multi_scale="per-batch"`.                                                                                                                                                                                                                                                                                                                                                                          |
| `transfer_batch_to_device` | Moves `NestedTensor` batches and targets to the target device. With the default `TrainConfig.pack_targets=True`, it materializes `PackedTargets` into a plain per-sample dict list. With `TrainConfig.uint8_transfer=True` it also converts uint8 images to float32, normalizes them and refills the padding with zeros (the Kornia path only scales them here and normalizes later), so an `RFDETRDataModule` subclass that overrides it must call `super()`. |
| `training_step`            | Computes loss and logs `train/loss` plus per-term losses. Keypoint models use manual optimization with box-normalized accumulation across microbatches; detection and segmentation use Lightning's automatic optimization path.                                                                                                                                                                                                                                |
| `validation_step`          | Runs forward pass and postprocessing; returns `{results, targets}` for `COCOEvalCallback`.                                                                                                                                                                                                                                                                                                                                                                     |
| `test_step`                | Same as `validation_step`, logs under `test/`.                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `predict_step`             | Runs inference-only forward pass and returns postprocessed detections.                                                                                                                                                                                                                                                                                                                                                                                         |
| `configure_optimizers`     | Builds the configured optimizer, preserves layer-wise LR decay, applies optional parameter-group kwargs, and attaches the configured LR scheduler (managed preset, import path, or callable).                                                                                                                                                                                                                                                                  |
| `on_load_checkpoint`       | Auto-converts legacy `.pth` checkpoints to PTL format.                                                                                                                                                                                                                                                                                                                                                                                                         |

### Accessing the underlying model

The raw `nn.Module` is `module.model`. After training completes, `RFDETR.train()` syncs it back onto `self.model.model` so `predict()` and `export()` continue to work. When a best checkpoint was produced, it holds the weights of `checkpoint_best_total.pth`, not the final epoch's; otherwise it retains the weights training ended with.

### Custom optimizer

`TrainConfig.optimizer` accepts either a **name / import path** (a string) or a **callable** (a class or `functools.partial`), and selects the optimizer built in `configure_optimizers`.

- **Managed short name** — a bare `torch.optim` optimizer name such as the default `"adamw"`, `"sgd"`, or `"adam"` (case-insensitive). **Only native `torch.optim` optimizers may be chosen by short name.** RF-DETR manages construction here: it injects `lr`, a signature-aware `weight_decay`, and your `optimizer_kwargs`.
- **Explicit import path** — a dotted string such as `"torch.optim.AdamW"` or `"pytorch_optimizer.Lion"`. This is how you select any non-`torch.optim` optimizer, e.g. one from [`pytorch-optimizer`](https://kozistr.tech/pytorch_optimizer/) (a third-party library you install yourself — RF-DETR does not depend on it). The class is constructed from the RF-DETR parameter groups (which already carry per-group learning rates) plus your `optimizer_kwargs` only; RF-DETR injects no `lr` or `weight_decay`, so pass any you need in `optimizer_kwargs`.
- **Callable** — a class or `functools.partial` is called as `optimizer(param_groups)` and nothing else, so bake all hyperparameters into the callable. `optimizer_kwargs` is ignored (with a warning) in this mode. A reconstructable callable (an importable top-level class / `functools.partial` with JSON-serializable keyword arguments) is desugared to its dotted import path plus keyword arguments so the config round-trips through `training_config.json`; a lambda, locally-defined class, or non-serializable argument still trains but cannot be restored from a saved config (RF-DETR warns with a specific hint).

```python
import functools

# managed native torch.optim short name — RF-DETR injects lr + weight_decay
train_config = TrainConfig(..., optimizer="adamw")

# explicit import path (incl. pytorch-optimizer) — supply hyperparameters via optimizer_kwargs
train_config = TrainConfig(..., optimizer="pytorch_optimizer.Lion", optimizer_kwargs={"weight_decouple": True})

# callable / functools.partial — bake arguments in; optimizer_kwargs is ignored
train_config = TrainConfig(..., optimizer=functools.partial(torch.optim.AdamW, weight_decay=1e-4))
```

See [Training parameters — optimizer](training-parameters.md) for the full parameter reference and examples.

`fused_optimizer` only affects the built-in `optimizer="adamw"` path; it is ignored for custom optimizers. On a BF16/CUDA or Transformer Engine run where fused AdamW would otherwise apply, RF-DETR logs a warning if `fused_optimizer=True` is combined with a non-default optimizer.

!!! warning "Wrapper optimizers (SAM, Lookahead, …) need extra care"

    Non-`torch.optim` optimizers are selected by import path (e.g. `"pytorch_optimizer.Lion"`) or a callable. Most `pytorch-optimizer` optimizers are drop-in replacements and work directly — including `Lion`, `AdaBelief`, `SophiaH`, `Adan`, `Ranger`, and `Ranger21`, which take `params` first like any standard optimizer. Two groups need extra care:

    - **Base-optimizer wrappers — `SAM` / `BSAM` / `GSAM` / `WSAM`.** They require a `base_optimizer` as a second positional argument, so `optimizer="pytorch_optimizer.SAM"` raises a `TypeError` at training start (RF-DETR calls the class with the parameter groups only). They also change `optimizer.step()` semantics (SAM needs two forward/backward passes per step) and are incompatible with PyTorch Lightning's default `automatic_optimization=True`. Supply the `base_optimizer` via a `functools.partial`, but such an optimizer will not round-trip through a saved config.
    - **`Lookahead` / `PCGrad` / `GradientCentralization`.** These wrap or post-process another optimizer and likewise cannot be built from parameter groups alone; construction with the parameter groups only raises a `TypeError`.

    If you need SAM or Lookahead, override `configure_optimizers` and set `self.automatic_optimization = False` in `RFDETRModelModule.__init__`. For standard use, pick a `torch.optim` optimizer by name or a drop-in `pytorch-optimizer` optimizer by import path (e.g. `"pytorch_optimizer.Lion"`).

`batch_size="auto"` models the built-in AdamW optimizer's state memory only; with a different optimizer (as configured above) the probe's batch-size estimate may be too conservative or too permissive — see the runtime warning for details.

### Custom LR scheduler

`TrainConfig.lr_scheduler` accepts either a **preset name / import path** (a string) or a **callable** (a class or `functools.partial`), mirroring `optimizer`, and selects the scheduler built in `configure_optimizers`.

- **Managed preset** — the built-in `"step"` (10x drop after `lr_drop` epochs) or `"cosine"` (annealing to `min_factor`). These own linear warmup and full-run step sizing; pass `lr_drop` / `min_factor` via `lr_scheduler_kwargs`.
- **Explicit import path** — a dotted string such as `"torch.optim.lr_scheduler.OneCycleLR"`. The class is constructed as `scheduler(optimizer, **lr_scheduler_kwargs)`; RF-DETR injects no `total_steps` / `T_max`, so pass any the scheduler needs in `lr_scheduler_kwargs`.
- **Callable** — a class or `functools.partial` is called as `lr_scheduler(optimizer)` and nothing else, so bake all hyperparameters into the callable. `lr_scheduler_kwargs` is ignored (with a warning) in this mode. Reconstructable callables desugar to a dotted path plus kwargs so the config round-trips through `training_config.json`; a lambda or locally-defined class still trains but cannot be restored from a saved config.

```python
import functools, torch

# managed preset — warmup + full-run sizing handled by RF-DETR
train_config = TrainConfig(..., lr_scheduler="cosine", lr_scheduler_kwargs={"min_factor": 0.1})

# explicit import path — supply scheduler arguments via lr_scheduler_kwargs
train_config = TrainConfig(
    ..., lr_scheduler="torch.optim.lr_scheduler.StepLR", lr_scheduler_kwargs={"step_size": 30, "gamma": 0.1}
)

# callable / functools.partial — bake arguments in; lr_scheduler_kwargs is ignored
train_config = TrainConfig(..., lr_scheduler=functools.partial(torch.optim.lr_scheduler.StepLR, step_size=30))
```

With `warmup_epochs > 0`, an explicit scheduler is automatically prepended with a linear warmup ramp via `SequentialLR` (managed presets bake warmup into their own schedule). The ramp steps at the scheduler's cadence: with `lr_scheduler_interval="epoch"` it lasts `warmup_epochs` rounded up to whole epochs and needs at least two, so a `warmup_epochs` of 1 or less is skipped with a warning. `ReduceLROnPlateau` is special: it cannot be warmup-wrapped, always steps once per epoch, and reads the metric named by `lr_scheduler_monitor` (default `"val/loss"`). The default `compute_val_loss="auto"` preserves `val/loss` when that monitor is used. Use `lr_scheduler_interval="epoch"` to step other explicit schedulers per epoch instead of per optimizer step.

See [Training parameters — scheduler](training-parameters.md#scheduler-and-regularization) for the full parameter reference.

---

## RFDETRDataModule

`RFDETRDataModule` is a `pytorch_lightning.LightningDataModule`. It builds train/val/test datasets and wraps them in `DataLoader` objects.

```python
from rfdetr.training import RFDETRDataModule

datamodule = RFDETRDataModule(model_config, train_config)
```

### Stages

| Stage        | Datasets built                             |
| ------------ | ------------------------------------------ |
| `"fit"`      | `train` + `val`                            |
| `"validate"` | `val` only                                 |
| `"test"`     | `test` or `val`, depending on the dataset. |

Plain COCO and Objects365 use `val` for testing. YOLO falls back to `val` if it cannot resolve the test split, and WebDataset does the same if the test shard index is missing. Roboflow COCO exports require `test/_annotations.coco.json`.

The `setup(stage)` method is lazy — each split is built at most once, even if called multiple times.

### class_names property

```python
datamodule.setup("fit")
print(datamodule.class_names)  # e.g. ["cat", "dog", "person"]
```

Returns names from the first split with category information (`train`, `val`, then `test`), or `None` if none is available. Remapped COCO datasets and WebDataset shards index names by label, with `""` for unused slots. COCO datasets without remapping list names in category ID order.

### Mixing datasets with a fixed per-batch ratio

Concatenating datasets samples each one in proportion to its size, so a large public dataset dominates every batch and a small hand-labelled set contributes almost nothing. `WeightedMultiSourceBatchSampler` fixes the composition of every batch instead: with `batch_size=16` and weights `[0.6, 0.3, 0.1]`, each batch holds 10 samples from the first source, 5 from the second, and 1 from the third — regardless of how the source sizes compare.

A runnable walkthrough that downloads three [RF100-VL](https://github.com/roboflow/rf100-vl) datasets 20x apart in size and trains with this sampler, computing weights automatically as the inverse of each source's measured size, is in the [RF100-VL cookbook](../../cookbooks/multi-source-rf100vl/).

```python
from torch.utils.data import ConcatDataset

from rfdetr.datasets import WeightedMultiSourceBatchSampler
from rfdetr.training import RFDETRDataModule


class MultiSourceDataModule(RFDETRDataModule):
    def setup(self, stage: str) -> None:
        super().setup(stage)
        if stage == "fit":
            self._dataset_train = ConcatDataset([labeled_dataset, synthetic_dataset, public_dataset])

    def build_train_sampler(self, dataset: ConcatDataset) -> WeightedMultiSourceBatchSampler:
        return WeightedMultiSourceBatchSampler.from_concat_dataset(
            dataset,
            weights=[0.6, 0.3, 0.1],
            batch_size=self._resolve_batch_size(),
            num_replicas=self.trainer.world_size if self.trainer else 1,
            rank=self.trainer.global_rank if self.trainer else 0,
            batch_multiple=self.train_config.grad_accum_steps,
        )
```

`_resolve_batch_size()` is used instead of `train_config.batch_size` directly because `batch_size` may still be the literal string `"auto"` on this path — `RFDETR.train()` resolves `"auto"` to a concrete integer before construction, but this custom-`DataModule` pattern bypasses that, and `_resolve_batch_size()` raises a clear `RuntimeError` instead of a cryptic one from the sampler.

Overriding `build_train_sampler` instead of `train_dataloader` keeps the base `DataLoader` construction — `num_workers`, `pin_memory`, `persistent_workers`, `prefetch_factor`, `collate_fn`, and per-worker augmentation-stream seeding all still apply; only the batching strategy changes.

A source that runs out of samples part-way through an epoch is reshuffled and reused, which is what keeps the ratio exact. By default, the largest source sets the epoch length. Pass `epoch_length="smallest"` to aim for one pass over the smallest source. The sampler drops the remainder by default (`drop_last=True`). Even with `drop_last=False`, rounding down to equal batch counts across DDP ranks and multiples of `batch_multiple` can leave samples unused. If the source cannot fill one batch per rank, the sampler warns and may repeat samples.

!!! warning "Set `use_distributed_sampler=False` under DDP"

    The sampler shards batches across ranks itself via `num_replicas` and `rank`. Without this flag, Lightning tries to rebuild the batch sampler around its own `DistributedSampler` and the run fails with a `RuntimeError` naming the fix (raised before training starts, not a silent double-split):

    ```python
    trainer = build_trainer(train_config, model_config, use_distributed_sampler=False)
    ```

    The flag applies to every loader, so Lightning no longer shards validation, test and predict either. `RFDETRDataModule` gives those loaders a non-shuffling distributed sampler itself in that case, so each rank still evaluates only its share of the split. Prediction repeats no image to even out the shards.

Lightning only auto-calls `set_epoch` on a sampler it owns (`dataloader.sampler` / `dataloader.batch_sampler.sampler`), and `WeightedMultiSourceBatchSampler` has no `.sampler` attribute — but `train_dataloader` stores whatever `build_train_sampler` returns on the public `self.train_batch_sampler` attribute, and `RFDETRModelModule.on_train_epoch_start` forwards `set_epoch` to it every epoch automatically. No `RFDETRModelModule` subclass or manual wiring needed; just use `RFDETRModelModule` as-is.

---

## build_trainer

`build_trainer` assembles a `pytorch_lightning.Trainer` with the full RF-DETR callback and logger stack. All `TrainConfig` fields are wired automatically.

```python
from rfdetr.training import build_trainer

trainer = build_trainer(train_config, model_config)
```

### What build_trainer configures

| Concern               | Source                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Max epochs            | `train_config.epochs`                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| Gradient accumulation | Detection/segmentation: `train_config.grad_accum_steps` forwarded to Trainer. Keypoint models: owned by `RFDETRModelModule` manual optimization (Trainer always sees `1`).                                                                                                                                                                                                                                                                                                                       |
| Gradient clipping     | Detection/segmentation: `train_config.clip_max_norm` forwarded to Trainer. Keypoint models: owned by `RFDETRModelModule` manual optimization (Trainer always sees `None`).                                                                                                                                                                                                                                                                                                                       |
| Mixed precision       | `train_config.amp_dtype` controls AMP (`None` disables it; `"auto"` and `"bf16"` select XLA `bf16-true` on TPU; explicit XLA uses FP32 until CPU/GPU PJRT BF16 execution is verified; elsewhere, `"auto"` selects `bf16-mixed` on Ampere+ CUDA and `16-mixed` on older CUDA GPUs such as the T4, whose bf16 is only emulated; `"fp16"` selects fp16 on supported CUDA/MPS backends; and `"fp8"` selects Lightning Transformer Engine on supported NVIDIA GPUs); `model_config.amp` is deprecated |
| Accelerator           | `train_config.accelerator` (default `"auto"`)                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| Strategy              | Set via `train_config.strategy` (default `"auto"`) or pass `strategy=` as a `**trainer_kwarg` to `build_trainer`. Common values: `"auto"`, `"ddp"`, `"ddp_spawn"`. `TrainConfig` also exposes `devices` and `num_nodes` for multi-GPU and multi-node training.                                                                                                                                                                                                                                   |
| Sync batch norm       | `train_config.sync_bn`                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| Progress bar          | `train_config.progress_bar`                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| Loggers               | CSVLogger always; TensorBoard, WandB, MLflow when their `train_config` flags are `True`                                                                                                                                                                                                                                                                                                                                                                                                          |
| Callbacks             | `RFDETREMACallback`, `DropPathCallback`, `COCOEvalCallback`, `BestModelCallback`, `RFDETREarlyStopping` (conditional)                                                                                                                                                                                                                                                                                                                                                                            |

### Overriding PTL Trainer kwargs

Pass keyword arguments accepted by `pytorch_lightning.Trainer` via `**trainer_kwargs`. Most keys override the built configuration.

**Detection and segmentation models** forward `accumulate_grad_batches` and `gradient_clip_val` to the Trainer normally — you can override them via `trainer_kwargs` or configure them on `TrainConfig` (`grad_accum_steps`, `clip_max_norm`).

**Keypoint models** use manual optimization, so `RFDETRModelModule` owns accumulation and clipping internally. `build_trainer()` forces `accumulate_grad_batches=1` and `gradient_clip_val=None` regardless of what is passed, and emits a `UserWarning` if those keys appear in `trainer_kwargs` so the override is visible:

```python
trainer = build_trainer(
    train_config,
    model_config,
    fast_dev_run=2,  # run 2 batches per epoch for a smoke test
    log_every_n_steps=10,
)
```

---

## Running the training loop

### Full training run

```python
from rfdetr.config import (
    RFDETRMediumConfig,
    TrainConfig,
)  # config classes live in rfdetr.config, not the top-level rfdetr namespace
from rfdetr.training import RFDETRModelModule, RFDETRDataModule, build_trainer

model_config = RFDETRMediumConfig(num_classes=10)
train_config = TrainConfig(
    dataset_dir="path/to/dataset",
    epochs=100,
    batch_size=4,
    grad_accum_steps=4,
    lr=1e-4,
    output_dir="output",
)

module = RFDETRModelModule(model_config, train_config)
datamodule = RFDETRDataModule(model_config, train_config)
trainer = build_trainer(train_config, model_config)

trainer.fit(module, datamodule)
```

### Resume from checkpoint

Pass the checkpoint path to `trainer.fit` via `ckpt_path`. The path can be a PTL `.ckpt` file or a legacy RF-DETR `.pth` file — `RFDETRModelModule.on_load_checkpoint` converts either format automatically. If the checkpoint has a 3-channel input stem and `num_channels != 3`, resuming raises `ValueError`. Start a fresh run with `pretrain_weights` set to the checkpoint path, as described in the migration guide under “Upgrade 1.12 → 1.13”.

```python
trainer.fit(module, datamodule, ckpt_path="output/last.ckpt")
# or a legacy checkpoint:
trainer.fit(module, datamodule, ckpt_path="output/checkpoint.pth")
```

When the checkpoint carries optimizer state, `on_load_checkpoint` orders the learning-rate and weight-decay settings (`lr`, `lr_encoder`, `lr_vit_layer_decay`, `lr_component_decay`, `weight_decay`) as `model.train(resume=...)` does: a value the module's `TrainConfig` sets explicitly wins, and one it leaves out takes the value recorded in the checkpoint. Explicit values win even when they equal defaults. A `TrainConfig` built from a complete Python or JSON mapping treats every supplied key as explicit; omit optimizer keys you want to inherit from the checkpoint. LightningCLI tracks the keys supplied in arguments or configuration files before adding defaults, and preserves those choices when merging checkpoint hyperparameters. The optimizer's moments and the schedule's progress carry over. A `configure_optimizers` of your own records nothing to compare with, so the resumed optimizer then keeps its saved learning rates and weight decay, and warns when one of these settings is set.

When selecting checkpoints by box or mask mAP, changing `min_class_support` on resume resets the best score and early-stopping history.

> **Note:** When `checkpoint_interval=1`, no `last.ckpt` is written. Use `checkpoint_{epoch}.ckpt` (e.g. `output/checkpoint_4.ckpt`) to resume instead.

If you need to persist a converted checkpoint on disk (for example to inspect it, share it, or use it outside of PTL), convert it explicitly before passing it to `trainer.fit`:

```python
from rfdetr.training import convert_legacy_checkpoint

convert_legacy_checkpoint("old_checkpoint.pth", "new_checkpoint.ckpt")
trainer.fit(module, datamodule, ckpt_path="new_checkpoint.ckpt")
```

Only convert checkpoints you trust. `convert_legacy_checkpoint` can fall back to full pickle loading, which can execute code from the file.

`convert_legacy_checkpoint` reads a pre-PTL `.pth` file produced by the legacy `engine.py` training loop and writes a PTL-compatible `.ckpt` file. Use it when migrating saved checkpoints to the PTL format rather than relying on on-the-fly conversion at load time.

### Validation only

```python
trainer.validate(module, datamodule)
```

Runs one full validation pass and logs `val/mAP_50_95`, `val/mAP_50`, and `val/F1` to all active loggers. Set `log_per_class_metrics=True` to include per-class AP metrics.

A bare `trainer.validate(module, datamodule)` call like this configures no optimizers, so with `TrainConfig.compute_val_loss` at its default `"auto"` no `ReduceLROnPlateau`/`val/loss`-monitoring callback is present to trigger it — `val/loss` is absent from the returned metrics dict. Passing a callback that monitors `val/loss` (e.g. `ModelCheckpoint(monitor="val/loss")`) still causes `val/loss` to be computed and logged, since `"auto"` reacts to the configured callbacks, not just the optimizer.

### Inference with the data pipeline

```python
predictions = trainer.predict(module, datamodule=datamodule)
```

Calls `module.predict_step` on every batch of `datamodule.predict_dataloader()`, which reads the validation split, and returns a list of postprocessed detection results. This is useful for offline evaluation or generating submission files. To predict on other data, pass a `DataLoader` as the `dataloaders` argument instead.

!!! note "Predicting on several GPUs"

    With `Trainer(use_distributed_sampler=False)`, pass the datamodule as above. A loader taken from `datamodule.val_dataloader()` or `datamodule.test_dataloader()` can then repeat images across ranks, so its predictions can contain duplicates.

---

## Multi-GPU training

For distributed keypoint training, use DDP. `build_trainer` raises `NotImplementedError` for sharded strategies such as FSDP and DeepSpeed with keypoint models.

### Data Parallel (DDP) — recommended

Set `train_config.accelerator = "auto"` and pass `strategy="ddp"` to `build_trainer`, then launch with `torchrun`:

!!! note "`devices` must be overridden for multi-GPU runs"

    `build_trainer` defaults to `devices=1`. To use all available GPUs, pass `devices="auto"` (or an explicit count) as a `**trainer_kwarg`:

    ```python
    trainer = build_trainer(train_config, model_config, strategy="ddp", devices="auto")
    ```

    With `torchrun`, Lightning raises `ValueError` if `devices * num_nodes` differs from the world size. For the single-node launch below, set `devices=4` or use `devices="auto"` with four visible GPUs.

```bash
torchrun --nproc_per_node=4 train.py
```

where `train.py` contains:

```python
from rfdetr.config import (
    RFDETRMediumConfig,
    TrainConfig,
)  # config classes live in rfdetr.config, not the top-level rfdetr namespace
from rfdetr.training import RFDETRModelModule, RFDETRDataModule, build_trainer

model_config = RFDETRMediumConfig(num_classes=10)
train_config = TrainConfig(
    dataset_dir="path/to/dataset",
    epochs=100,
    batch_size=4,  # per-GPU batch size
    grad_accum_steps=1,  # reduce when using more GPUs
    output_dir="output",
    sync_bn=True,  # sync batch norms across GPUs
)

module = RFDETRModelModule(model_config, train_config)
datamodule = RFDETRDataModule(model_config, train_config)
trainer = build_trainer(train_config, model_config, strategy="ddp", devices="auto")

trainer.fit(module, datamodule)
```

!!! warning "EMA is not compatible with FSDP or DeepSpeed"

    `build_trainer` automatically disables `RFDETREMACallback` when `strategy` contains `"fsdp"` or `"deepspeed"`, and emits a `UserWarning`. Use `strategy="ddp"` or `strategy="auto"` to keep EMA active.

### Effective batch size

```
effective_batch_size = batch_size × grad_accum_steps × num_gpus
```

Maintain an effective batch size of 16 regardless of GPU count:

| GPUs | `batch_size` | `grad_accum_steps` | Effective |
| ---- | ------------ | ------------------ | --------- |
| 1    | 4            | 4                  | 16        |
| 2    | 4            | 2                  | 16        |
| 4    | 4            | 1                  | 16        |
| 8    | 2            | 1                  | 16        |

---

## Custom callbacks

`build_trainer` builds the default callback stack. To add your own callbacks alongside the built-in ones, pass them as `extra_callbacks`:

```python
from pytorch_lightning.callbacks import LearningRateMonitor, ModelSummary
from rfdetr.training import build_trainer

trainer = build_trainer(
    train_config,
    model_config,
    extra_callbacks=[
        LearningRateMonitor(logging_interval="step"),
        ModelSummary(max_depth=3),
    ],
)
```

They reach the `Trainer` together with the built-in callbacks, so Lightning checks them all at once: a second progress bar raises, and `ModelSummary` takes the place of the default summary.

!!! warning "Replacing the callbacks"

    Passing `callbacks=` to `build_trainer` via `trainer_kwargs` **replaces** the entire default callback list built inside `build_trainer` (EMA, COCO eval, best-model checkpointing, etc.).

### Built-in callbacks

| Class                 | Purpose                                                                                                                                 | Enabled when                                            |
| --------------------- | --------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------- |
| `RFDETREMACallback`   | Maintains an EMA copy of model weights                                                                                                  | `train_config.use_ema=True` and strategy is not sharded |
| `DropPathCallback`    | Anneals drop-path rate over training                                                                                                    | `train_config.drop_path > 0`                            |
| `COCOEvalCallback`    | Computes task validation metrics after each validation epoch                                                                            | Always                                                  |
| `BestModelCallback`   | Saves `checkpoint_best_ema.pth`, `checkpoint_best_total.pth`; `checkpoint_best_regular.pth` only with `eval_base_model=True` or EMA off | Always                                                  |
| `RFDETREarlyStopping` | Stops training when the validation task metric stops improving                                                                          | `train_config.early_stopping=True`                      |

`BestModelCallback` writes `checkpoint_best_regular.pth` only when validating the base model (`eval_base_model=True` or EMA disabled). With EMA active, it writes `checkpoint_best_ema.pth`. By default, `checkpoint_best_total.pth` uses the EMA checkpoint. When both models are evaluated, the better score wins.

---

## Custom loggers

`build_trainer` adds loggers based on `TrainConfig` flags. To attach a logger not supported by `TrainConfig` (for example a custom Neptune or Comet logger), build it yourself and pass it alongside the defaults:

```python
from pytorch_lightning.loggers import NeptuneLogger  # hypothetical
from rfdetr.training import build_trainer

trainer = build_trainer(train_config, model_config)
trainer.loggers.append(NeptuneLogger(project="my-workspace/rf-detr"))
trainer.fit(module, datamodule)
```

All logged keys (`train/loss`, `val/mAP_50_95`, `val/keypoint_map_50_95`, `val/F1`, `val/ema_mAP_50_95`, etc.) are written to every active logger in the list.

---

## Logged metrics reference

| Key                      | When logged                                         | Description                                                                                                                                                                                                          |
| ------------------------ | --------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `train/loss`             | Epoch; also each step when `train_log_on_step=True` | Total weighted training loss                                                                                                                                                                                         |
| `train/<term>`           | Each epoch                                          | Base-loss metric (e.g. `train/loss_bbox`)                                                                                                                                                                            |
| `train/<term>_aux`       | Each epoch                                          | Sum of decoder and encoder auxiliary terms for that loss                                                                                                                                                             |
| `train/lr`               | Each optimizer step                                 | First optimizer parameter group's learning rate                                                                                                                                                                      |
| `train/lr_min`           | Each optimizer step                                 | Minimum learning rate across optimizer parameter groups                                                                                                                                                              |
| `train/lr_max`           | Each optimizer step                                 | Maximum learning rate across optimizer parameter groups                                                                                                                                                              |
| `val/loss`               | Each epoch when required                            | Validation loss (if `compute_val_loss=True` or an automatic consumer monitors it)                                                                                                                                    |
| `val/mAP_50_95`          | Each eval epoch                                     | COCO box mAP@[.50:.05:.95]                                                                                                                                                                                           |
| `val/mAP_50`             | Each eval epoch                                     | COCO box mAP@.50                                                                                                                                                                                                     |
| `val/mAP_75`             | Each eval epoch                                     | COCO box mAP@.75                                                                                                                                                                                                     |
| `val/mAR`                | Each eval epoch                                     | COCO mean average recall                                                                                                                                                                                             |
| `val/ema_mAP_50_95`      | Each eval epoch                                     | EMA-model mAP@[.50:.05:.95] (if EMA active)                                                                                                                                                                          |
| `val/F1`                 | Each eval epoch                                     | Macro F1 at best confidence threshold, over classes with at least `min_class_support` instances when it is above `0` (all classes with ground truth if none qualifies)                                               |
| `val/precision`          | Each eval epoch                                     | Precision at best F1 threshold, gated like `val/F1` by `min_class_support`                                                                                                                                           |
| `val/recall`             | Each eval epoch                                     | Recall at best F1 threshold, gated like `val/F1` by `min_class_support`                                                                                                                                              |
| `val/AP/<class>`         | Each eval epoch                                     | Per-class AP (if `log_per_class_metrics=True`; aggregate mAP/mAR/F1 remain available otherwise)                                                                                                                      |
| `val/mAP_50_95_gated`    | Each eval epoch                                     | Box mAP over classes meeting `min_class_support` when positive (`segm_` for masks). Falls back to all-class mAP if none has valid AP. Keypoint selection stays ungated.                                              |
| `val/mAP_50_95_agnostic` | Each eval epoch                                     | Box mAP with all labels collapsed to one class (if `class_agnostic_eval=True`; `val/mAP_50_agnostic` likewise)                                                                                                       |
| `val/segm_mAP_50_95`     | Each eval epoch                                     | Segmentation mAP (segmentation models only)                                                                                                                                                                          |
| `val/segm_mAP_50`        | Each eval epoch                                     | Segmentation mAP@.50 (segmentation models only)                                                                                                                                                                      |
| `val/keypoint_map_50_95` | Each eval epoch                                     | COCO keypoint AP@[.50:.05:.95] (keypoint preview only)                                                                                                                                                               |
| `val/keypoint_map_50`    | Each eval epoch                                     | COCO keypoint AP@.50 (keypoint preview only)                                                                                                                                                                         |
| `test/*`                 | After `trainer.test()`                              | Aggregate metrics as in `val/*` (mAP, mAR, F1, precision, recall and optional `_gated` and `_agnostic` scores). No separate `ema_` or component loss keys. `test/loss` appears by default (`compute_test_loss=True`) |

With gradient accumulation, learning-rate metrics are emitted only when an optimizer update occurs, including a partial final accumulation window. Layer-specific auxiliary loss keys (such as `train/loss_bbox_0` and `train/loss_bbox_enc`) are replaced by their compact `train/loss_bbox_aux` aggregate.

---

## See also

- [RFDETR.train() — high-level API](index.md#quick-start) — the one-liner training path
- [Training parameters](training-parameters.md) — all `TrainConfig` fields
- [Training loggers](loggers.md) — TensorBoard, WandB, MLflow setup
- [Advanced training](advanced.md) — checkpointing, early stopping, memory optimisation
- [PTL primitives API reference](../../reference/training.md) — full docstring reference
