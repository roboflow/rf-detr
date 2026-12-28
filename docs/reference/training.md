---
description: RF-DETR Lightning training API reference for RFDETRModelModule, RFDETRDataModule, build_trainer, callbacks, and training primitives.
---

# Lightning Training API Reference

This page documents the training primitives that power RF-DETR. For a narrative guide with runnable examples, see [Custom Training API](../learn/train/customization.md).

## RFDETRModelModule

::: rfdetr.training.module_model.RFDETRModelModule
    options:
      show_source: false
      show_bases: false
      inherited_members:
        - configure_optimizers
        - on_load_checkpoint
      members:
        - __init__
        - on_fit_start
        - on_train_batch_start
        - training_step
        - validation_step
        - test_step
        - predict_step
        - configure_optimizers
        - clip_gradients
        - on_load_checkpoint
        - reinitialize_detection_head

---

## RFDETRDataModule

::: rfdetr.training.module_data.RFDETRDataModule
    options:
      show_source: false
      members:
        - __init__
        - setup
        - build_train_sampler
        - transfer_batch_to_device
        - train_dataloader
        - val_dataloader
        - test_dataloader
        - class_names

---

## WeightedMultiSourceBatchSampler

::: rfdetr.datasets.multi_source.WeightedMultiSourceBatchSampler
    options:
      show_source: false
      members:
        - __init__
        - from_concat_dataset
        - set_epoch

::: rfdetr.datasets.multi_source.compute_source_batch_sizes
    options:
      show_source: false

---

## build_trainer

::: rfdetr.training.trainer.build_trainer
    options:
      show_source: false

---

## Callbacks

### RFDETREMACallback

::: rfdetr.training.callbacks.ema.RFDETREMACallback
    options:
      show_source: false
      members:
        - __init__

### BestModelCallback

::: rfdetr.training.callbacks.best_model.BestModelCallback
    options:
      show_source: false
      members:
        - __init__

### RFDETREarlyStopping

::: rfdetr.training.callbacks.best_model.RFDETREarlyStopping
    options:
      show_source: false
      members:
        - __init__

### DropPathCallback

::: rfdetr.training.callbacks.drop_schedule.DropPathCallback
    options:
      show_source: false
      members:
        - __init__

### COCOEvalCallback

::: rfdetr.training.callbacks.coco_eval.COCOEvalCallback
    options:
      show_source: false
      show_bases: false
      members:
        - __init__

### GPUMemoryTQDMProgressBar

::: rfdetr.training.callbacks.gpu_memory_progress_bar.GPUMemoryTQDMProgressBar
    options:
      show_source: false
      members:
        - get_metrics
      inherited_members:
        - get_metrics

### GPUMemoryRichProgressBar

::: rfdetr.training.callbacks.gpu_memory_progress_bar.GPUMemoryRichProgressBar
    options:
      show_source: false
      members:
        - get_metrics
      inherited_members:
        - get_metrics

---

## RFDETRCli

!!! info "CLI requires the `train` and `cli` extras"

    ```bash
    pip install "rfdetr[train,cli]"
    ```

    `rfdetr` itself installs the `rfdetr` console script. Its subcommands and `--config` / `--print_config` flags need `jsonargparse`, which the `cli` extra includes; without it, `rfdetr --help` still prints the usage line and the install command.

`RFDETRCli` is the command-line entry point for RF-DETR. It wraps `RFDETRModelModule` and `RFDETRDataModule` under a single `rfdetr` command and uses the PyTorch Lightning CLI to generate four subcommands.

The wheel omits the repository's `configs/` directory. Run these commands from the repository root or download `configs/rfdetr_small.yaml` first and adjust the `--config` path.

```bash
rfdetr fit      --config configs/rfdetr_small.yaml
rfdetr validate --config configs/rfdetr_small.yaml --ckpt_path output/rfdetr_small/last.ckpt
rfdetr test     --config configs/rfdetr_small.yaml --ckpt_path output/rfdetr_small/last.ckpt
rfdetr predict  --config configs/rfdetr_small.yaml --ckpt_path output/rfdetr_small/last.ckpt
```

Both `model_config` and `train_config` are specified once; `RFDETRCli`
automatically links them to the datamodule so you do not need to repeat the
same arguments under `--data.*`.

`rfdetr fit` builds its trainer with `build_trainer`, as `RFDETR.train()` does. `train_config` sets the epochs, precision, devices, gradient accumulation and clipping, the EMA, COCO metric, checkpoint and best-model callbacks, and the loggers, and everything is written to its `output_dir`.

A `--trainer.*` argument overrides the value built from `train_config`. So does a value in a config file's `trainer:` section or in a `--trainer` file, unless it equals Lightning's default. The `config.yaml` that `fit` saves lists every trainer argument and records which flags you passed explicitly. When you reuse it, those explicit flags still override `train_config` even if they equal Lightning's defaults.

Arguments apply in order, so put `--trainer.*` after `--config`, as the
configs' usage lines do. `--trainer.callbacks` adds callbacks to the RF-DETR
ones, and Lightning checks them together, so set the progress bar to `tqdm` or
`rich` with `--model.train_config.init_args.progress_bar` rather than as a
callback. Use `--model.train_config.init_args.epochs` for the default epoch limit. An explicit `--trainer.max_epochs` replaces that limit, and a finite `--trainer.max_steps` adds a step limit. Training ends when it reaches either limit. The `"cosine"` preset uses the trainer's step budget for its post-warmup phase. With a sized dataloader, the `"step"` preset and managed warmup keep their configured epochs. An explicit scheduler keeps its own arguments.

`validate`, `test` and `predict` build the evaluation-only trainer that
`RFDETR.evaluate()` uses. `validate` and `test` score the weights saved in
`--ckpt_path`. `last.ckpt`, which `fit` writes unless `checkpoint_interval` is
1, holds the trained weights without the EMA average that validation during
`fit` reports; `checkpoint_best_total.pth` holds the best weights, for
`rfdetr.from_checkpoint`. `predict` passes its results to the trainer's
callbacks only, so it prints and saves nothing unless you add a
`BasePredictionWriter` with `--trainer.callbacks`; in Python,
`rfdetr.from_checkpoint(path).predict(...)` returns detections.

A `fit` with `--ckpt_path`, or with `resume` in `train_config` as
`RFDETR.train()` takes it, resumes the run and appends to the `metrics.csv`
already in `output_dir`. Resuming from `last.ckpt` restores the optimizer and
learning-rate scheduler too; the best-model `.pth` files hold the weights and
epoch only, so those two restart cold.

::: rfdetr.training.cli.RFDETRCli
    options:
      show_source: false
      members:
        - __init__
        - instantiate_trainer
