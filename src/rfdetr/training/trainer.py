# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Trainer factory — assembles a PTL Trainer from RF-DETR configs."""

from __future__ import annotations

import csv
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import torch
from pytorch_lightning import Callback, LightningModule, Trainer
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.callbacks.progress.rich_progress import RichProgressBarTheme
from pytorch_lightning.loggers import CSVLogger, MLFlowLogger, TensorBoardLogger, WandbLogger
from pytorch_lightning.strategies import DDPStrategy as _DDPStrategy

# _MultiProcessingLauncher is a private PTL API (leading underscore) that may change
# in minor PTL releases within the >=2.6,<3 range.  No public equivalent exists in
# PTL 2.x.  Monitor PTL changelogs when bumping the lower bound.
try:
    from pytorch_lightning.strategies.launchers.multiprocessing import _MultiProcessingLauncher
except ImportError:  # pragma: no cover - exercised in unit tests via monkeypatch
    _MultiProcessingLauncher = None  # type: ignore[assignment,misc]

from rfdetr._config_resolve import (
    _cuda_bf16_supported_on_devices,
    _cuda_native_bf16_on_devices,
    _cuda_training_device_indices,
)
from rfdetr.config import KeypointTrainConfig, ModelConfig, TrainConfig, _resolve_amp_dtype
from rfdetr.training.callbacks import (
    BestModelCallback,
    DropPathCallback,
    GPUMemoryRichProgressBar,
    GPUMemoryTQDMProgressBar,
    RFDETREarlyStopping,
    RFDETREMACallback,
)
from rfdetr.training.callbacks.coco_eval import COCOEvalCallback
from rfdetr.utilities.logger import get_logger

_logger = get_logger()


def _try_import_tensorboard_summary_writer() -> None:
    """Probe the full tensorboard import chain to surface numpy/tensorflow incompatibilities early.

    When tensorboard is installed alongside a numpy-2.0-incompatible tensorflow, importing
    ``torch.utils.tensorboard`` raises ``AttributeError`` at module level (e.g. ``np.float_`` was
    removed in NumPy 2.0).  Calling this function inside the logger-construction try/except lets
    ``build_trainer`` degrade gracefully to CSV-only logging instead of crashing mid-training.

    Raises:
        ImportError: If the ``tensorboard`` package is absent.
        AttributeError: If ``torch.utils.tensorboard`` fails to import due to a NumPy 2.0 /
            tensorflow incompatibility.
    """
    from torch.utils.tensorboard import SummaryWriter  # noqa: F401


# ---------------------------------------------------------------------------
# Notebook-safe spawn-based DDP
# ---------------------------------------------------------------------------
# ``ddp_notebook`` maps to fork-based DDP which is fundamentally unsafe:
# PyTorch's OpenMP thread pool (created during model construction) cannot
# survive fork() — the worker threads become zombie handles, causing
# "Invalid thread pool!" SIGABRT when the autograd engine initialises in
# the forked child.
#
# PTL considers ``start_method="spawn"`` incompatible with interactive
# environments and raises ``MisconfigurationException`` if used in Jupyter.
# However, PTL's own ``_wrapping_function`` is the entry-point for spawned
# children — no ``if __name__ == "__main__"`` guard is required — so spawn
# is perfectly safe here.
#
# Classes MUST live at module level (not inside a function) so that Python's
# pickle can serialise them for the spawned child processes.


_InteractiveSpawnLauncher: type[Any] | None = None

if _MultiProcessingLauncher is not None:

    class _InteractiveSpawnLauncherImpl(_MultiProcessingLauncher):
        """Spawn launcher that reports itself as interactive-compatible."""

        @property
        def is_interactive_compatible(self) -> bool:
            return True

        def _wrapping_function(self, *args: Any, **kwargs: Any) -> None:
            """Stop native process group threads before exit once Lightning and its callbacks finish."""
            super()._wrapping_function(*args, **kwargs)
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.destroy_process_group()

    _InteractiveSpawnLauncher = _InteractiveSpawnLauncherImpl


class _NotebookSpawnDDPStrategy(_DDPStrategy):
    """Spawn-based DDP strategy that works inside Jupyter / Kaggle notebooks."""

    def _configure_launcher(self) -> None:
        if self.cluster_environment is None:
            raise RuntimeError(
                "_NotebookSpawnDDPStrategy requires a cluster environment; "
                "ensure the strategy is initialised through PTL's Trainer."
            )
        if _InteractiveSpawnLauncher is None:
            raise RuntimeError(
                "Notebook spawn strategy requires "
                "pytorch_lightning.strategies.launchers.multiprocessing._MultiProcessingLauncher. "
                "Your installed PyTorch Lightning version changed this private API; "
                "pin/upgrade PTL to a compatible version in the supported >=2.6,<3 range."
            )
        if self._start_method == "popen":
            raise RuntimeError(
                "_NotebookSpawnDDPStrategy does not support start_method='popen'; "
                "it is always constructed with start_method='spawn' in build_trainer()."
            )
        self._launcher = _InteractiveSpawnLauncher(self, start_method=self._start_method)


def _normalize_xla_precision(precision: str) -> Literal["32-true", "16-true", "bf16-true"]:
    """Normalize resolved precision strings to a valid XLAPrecision literal.

    Args:
        precision: Precision string produced by the local resolver, e.g. ``"16-mixed"``.

    Returns:
        One of ``"32-true"``, ``"16-true"``, or ``"bf16-true"`` suitable for XLA plugin creation.

    Raises:
        ValueError: If the resolved precision is not supported by ``XLAPrecision``.
    """
    if precision == "32-true":
        return "32-true"
    if precision == "16-true":
        return "16-true"
    if precision == "bf16-true":
        return "bf16-true"
    raise ValueError(
        f"Unexpected precision value for XLAPrecision: {precision!r}; expected '32-true', '16-true', or 'bf16-true'."
    )


def _is_distributed_strategy_requested(strategy: str) -> bool:
    """Return whether a TrainConfig strategy string requests distributed execution."""
    strategy_name = strategy.lower()
    return any(token in strategy_name for token in ("ddp", "fsdp", "deepspeed"))


def _is_sharded_strategy(strategy: object) -> bool:
    """Return whether *strategy* is a sharded distributed strategy.

    Detects FSDP, FSDP2 (``ModelParallelStrategy``) and DeepSpeed given either a config
    string (e.g. ``"fsdp"``, ``"deepspeed"``) or an instantiated ``Strategy`` object. Object
    detection uses ``isinstance`` because ``str(ModelParallelStrategy())`` contains neither the
    ``"fsdp"`` nor ``"deepspeed"`` token, so a substring test alone would misclassify FSDP2 as
    non-sharded and let it reach the unvalidated manual-optimization path.

    Args:
        strategy: A strategy string or an instantiated PyTorch Lightning ``Strategy`` object.

    Returns:
        ``True`` if *strategy* requests a sharded strategy, ``False`` otherwise.

    Examples:
        >>> _is_sharded_strategy("fsdp")
        True
        >>> _is_sharded_strategy("ddp")
        False
    """
    if isinstance(strategy, str):
        return any(token in strategy.lower() for token in ("fsdp", "deepspeed"))
    try:
        from pytorch_lightning.strategies import (
            DeepSpeedStrategy,
            FSDPStrategy,
            ModelParallelStrategy,
        )
    except ImportError:
        sharded_types: tuple[type, ...] = ()
    else:
        sharded_types = (FSDPStrategy, DeepSpeedStrategy, ModelParallelStrategy)
    if sharded_types and isinstance(strategy, sharded_types):
        return True
    return any(token in str(strategy).lower() for token in ("fsdp", "deepspeed", "modelparallel"))


def _accelerator_has_multiple_auto_devices(accelerator: str | None) -> bool:
    """Return whether PTL auto/all device resolution can select multiple devices."""
    accelerator_name = (accelerator or "auto").strip().lower()
    if accelerator_name in ("auto", "cuda", "gpu"):
        return torch.cuda.is_available() and torch.cuda.device_count() > 1
    return False


def _accelerator_resolves_to_xla(accelerator: str | None) -> bool:
    """Return whether *accelerator* names, or will resolve to, the XLA/TPU backend.

    ``build_trainer`` decides the strategy and precision plugin before ``Trainer`` performs its
    own accelerator resolution, so an explicit ``"xla"``/``"tpu"`` string is not the only case that
    matters: ``TrainConfig.accelerator`` defaults to ``"auto"``, and leaving it there is this
    repo's own documented default (see ``TrainConfig.accelerator``'s docstring). When left as
    ``"auto"``, this mirrors ``lightning_fabric.utilities.device_parser._select_auto_accelerator``'s
    resolution order, which checks XLA availability first -- otherwise a caller who never names an
    accelerator would still build a ``DDPStrategy`` here, then hit the exact
    ``XLAAccelerator``/``DDPStrategy`` mismatch this module works around, once Lightning's own
    ``Trainer(accelerator="auto")`` resolves to XLA a few lines later.
    """
    accelerator_name = str(accelerator).lower()
    if accelerator_name in ("xla", "tpu"):
        return True
    if accelerator_name != "auto":
        return False
    from pytorch_lightning.accelerators import XLAAccelerator

    return XLAAccelerator.is_available()


def _xla_resolves_to_single_device(devices: int | str | Sequence[int], num_nodes: int = 1) -> bool:
    """Return whether an XLA/TPU run provably executes on exactly one device.

    :func:`_requests_multiple_devices` answers the neighbouring question for CUDA and cannot be
    reused here: its ``"auto"``/``-1`` branch delegates to
    :func:`_accelerator_has_multiple_auto_devices`, which only ever counts CUDA devices and reports
    ``False`` for ``"xla"``/``"tpu"``. An ``"auto"`` request on a multi-chip TPU host would then read
    as single-device, which is the one case the EMA guard must keep disabled.

    ``num_nodes > 1`` is never one device: a single device per host across several hosts is still a
    multi-replica run, and that topology has no runtime validation here.

    Any ``int | str`` value (the forms ``TrainConfig.devices`` takes) that cannot be proven to be
    exactly one device answers ``False``, so an unrecognised value keeps the conservative
    multi-device behaviour instead of enabling EMA on a host this has not been validated on. A
    device-index sequence such as the ``devices=[N]`` that ``RFDETR.train(device="xla:N")`` forwards
    is outside the count forms validated on one chip and answers ``False`` too, rather than raising.
    """
    if num_nodes > 1 or not isinstance(devices, (int, str)):
        return False
    if isinstance(devices, int):
        if devices != -1:
            return devices == 1
    else:
        devices_name = devices.strip().lower()
        if devices_name.isdigit():
            return int(devices_name) == 1
        if devices_name not in ("auto", "-1"):
            return False

    from pytorch_lightning.accelerators import XLAAccelerator

    return XLAAccelerator.auto_device_count() == 1


def _requests_multiple_devices(devices: int | str | Sequence[int], accelerator: str | None = None) -> bool:
    """Return whether the configured devices value explicitly requests multiple devices.

    ``RFDETR.train(device="cuda:1")`` forwards ``devices=[1]``, so an explicit sequence of device indices reaches here
    next to Lightning's count (``2``, ``"2"``), comma-separated (``"0,2"``) and every-device (``"auto"``, ``-1``) forms.
    """
    if not isinstance(devices, (int, str)):
        return len(devices) > 1
    if isinstance(devices, int):
        if devices == -1:
            return _accelerator_has_multiple_auto_devices(accelerator)
        return devices > 1
    devices_name = devices.strip().lower()
    if devices_name in ("auto", "-1"):
        return _accelerator_has_multiple_auto_devices(accelerator)
    if devices_name.isdigit():
        return int(devices_name) > 1
    if "," in devices_name:
        return len([entry for entry in devices_name.split(",") if entry.strip()]) > 1
    return False


def _preserve_csv_history_across_resume(csv_logger: CSVLogger, output_dir: str | Path) -> None:
    """Stop CSVLogger from silently deleting metrics.csv history when a run resumes.

    ``build_trainer`` constructs a brand-new ``CSVLogger(version="")`` every time training starts or
    resumes, always pointed at the same ``output_dir``. The first access to ``CSVLogger.experiment``
    triggers PTL's ``_ExperimentWriter._check_log_dir_exists``, which deletes any pre-existing
    ``metrics.csv`` in that directory (see ``lightning.fabric.loggers.csv_logs``). On a fresh run there
    is nothing to delete, but on a resumed run this wipes every row logged before the resume. Snapshot
    the file before that deletion happens, restore it immediately after, and seed the writer's column
    cache to match so the next ``save()`` call appends rather than starting over.

    Only call this for a resumed run (a truthy tc.resume). This matches the
    public Trainer.fit(..., ckpt_path=config.resume or None) normalization.
    Reusing output_dir for a fresh run, including an empty resume value, must
    still let CSVLogger reset metrics.csv — appending fresh-run history onto
    unrelated prior-run history would silently corrupt the log.

    Args:
        csv_logger: The just-constructed ``CSVLogger`` for this run, not yet attached to a ``Trainer``.
        output_dir: The training run's output directory; must match ``csv_logger``'s log location
            (``name=""``, ``version=""``).

    Regression fix for :issue:`1321`.
    """
    metrics_path = Path(output_dir) / "metrics.csv"
    if not metrics_path.is_file():
        return
    # Lightning opens its CSV with the interpreter default; use it for both reads and writes.
    with metrics_path.open(newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    if not rows:
        return

    experiment = csv_logger.experiment  # Triggers PTL's delete-on-init; restored right after.
    with metrics_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    experiment.metrics_keys = sorted(fieldnames)


# TrainConfig.best_model_metric -> (keypoint_key, segmentation_key, detection_key), each
# relative to "val/" / "val/ema_". See _append_training_callbacks for how they are combined
# with the task branch (has_keypoints / model_config.segmentation_head).
_BEST_MODEL_MONITOR_KEYS: dict[str, tuple[str, str, str]] = {
    "map": ("keypoint_map_50_95", "segm_mAP_50_95", "mAP_50_95"),
    "mar": ("keypoint_mAR", "mAR", "mAR"),
}


def _append_training_callbacks(
    callbacks: list[Callback],
    loggers: list[Any],
    tc: TrainConfig,
    model_config: ModelConfig,
    *,
    enable_ema: bool,
    has_keypoints: bool,
) -> None:
    """Append the training-only callbacks and loggers to *callbacks* / *loggers* in place.

    Called by :func:`build_trainer` only when ``include_training_callbacks=True``: EMA, drop-path, checkpointing,
    best-model selection, early stopping, and the configured loggers (CSVLogger always; TensorBoard/WandB/MLflow
    optionally). Extracted from ``build_trainer`` to keep the training-vs-eval mode split to a single call site
    rather than a re-indented function body.

    Args:
        callbacks: The trainer's callback list, appended to in place.
        loggers: The trainer's logger list, appended to in place.
        tc: Training hyperparameter configuration.
        model_config: Architecture configuration (used to select the best-model monitor metric).
        enable_ema: Whether EMA is active (already resolved against sharded-strategy compatibility).
        has_keypoints: Whether the model uses the keypoint head (selects the monitor metric).
    """
    if enable_ema:
        callbacks.append(
            RFDETREMACallback(
                decay=tc.ema_decay,
                tau=tc.ema_tau,
                update_interval_steps=tc.ema_update_interval,
            )
        )

    # Drop-path / dropout scheduling (vit_encoder_num_layers defaults to 12).
    if tc.drop_path > 0.0:
        callbacks.append(DropPathCallback(drop_path=tc.drop_path))

    # Latest resume checkpoint — overwritten every epoch.
    # Skip when checkpoint_interval == 1 to avoid duplicate ModelCheckpoint state_key.
    # ``save_on_train_epoch_end=True`` on both callbacks: left at its ``None`` default, ModelCheckpoint saves from
    # ``on_validation_end`` whenever ``check_val_every_n_epoch != 1``, i.e. only on the epochs ``eval_interval``
    # validates, so ``last.ckpt`` went stale between validations and the interval archives skipped every epoch that
    # was not also an evaluation epoch. Validation runs inside the training epoch, before ``on_train_epoch_end``, so
    # the saved callback state still includes that epoch's validation results.
    if tc.checkpoint_interval != 1:
        callbacks.append(
            ModelCheckpoint(
                dirpath=tc.output_dir,
                filename="last",
                every_n_epochs=1,
                save_top_k=1,
                save_on_train_epoch_end=True,
                enable_version_counter=False,
                auto_insert_metric_name=False,
                verbose=False,
            )
        )

    # Interval archive checkpoints — kept for the full run.
    callbacks.append(
        ModelCheckpoint(
            dirpath=tc.output_dir,
            filename="checkpoint_{epoch}",
            every_n_epochs=tc.checkpoint_interval,
            save_top_k=-1,
            save_on_train_epoch_end=True,
            enable_version_counter=False,
            auto_insert_metric_name=False,
            verbose=False,
        )
    )

    # Metric key per task, selected by TrainConfig.best_model_metric. "mar" reuses the box-level
    # val/mAR for both detection and segmentation (torchmetrics does not expose a separate mask
    # mAR), and the OKS-based val/keypoint_mAR for the keypoint task.
    kp_key, segm_key, det_key = _BEST_MODEL_MONITOR_KEYS[tc.best_model_metric]
    if has_keypoints:
        monitor_regular = f"val/{kp_key}"
        early_stopping_monitor_ema = f"val/ema_{kp_key}"
    elif model_config.segmentation_head:
        monitor_regular = f"val/{segm_key}"
        early_stopping_monitor_ema = f"val/ema_{segm_key}"
    else:
        monitor_regular = f"val/{det_key}"
        early_stopping_monitor_ema = f"val/ema_{det_key}"
    # Under a support floor, selection follows the gated mAP COCOEvalCallback logs beside the all-class one.
    # Only box/mask mAP has a gated variant: mAR and the OKS keypoint metrics stay ungated.
    selection_support_floor = tc.min_class_support if tc.best_model_metric == "map" and not has_keypoints else 0
    if selection_support_floor > 0:
        monitor_regular += "_gated"
        early_stopping_monitor_ema += "_gated"
    monitor_ema = early_stopping_monitor_ema if enable_ema else None
    # Validation evaluates the base model only when explicitly asked for it, or when there is no EMA
    # model to prefer (see TrainConfig.eval_base_model). Otherwise monitor_regular carries the EMA
    # score COCOEvalCallback mirrors onto it, and the base-weights checkpoint track must stand down.
    evaluates_base_model = tc.eval_base_model or not enable_ema

    best_model_smooth_alpha = tc.smooth_alpha

    # Best-model checkpointing — monitor EMA metric only when EMA is active and emitted.
    # PTL _reorder_callbacks moves all Checkpoint subclasses (including BestModelCallback)
    # to the end of the callback list; RFDETREarlyStopping (not a Checkpoint subclass) always
    # fires BEFORE BestModelCallback on every on_validation_end, regardless of append order.
    # The try/finally restore in BestModelCallback.on_validation_end guarantees EarlyStopping
    # always reads the raw (un-smoothed) metric value.
    callbacks.append(
        BestModelCallback(
            output_dir=str(tc.output_dir),
            monitor_regular=monitor_regular,
            monitor_ema=monitor_ema,
            evaluates_base_model=evaluates_base_model,
            run_test=tc.run_test,
            skip_best_epochs=tc.skip_best_epochs,
            smooth_alpha=best_model_smooth_alpha,
            min_class_support=selection_support_floor,
        )
    )

    # Optional early stopping.
    if tc.early_stopping:
        callbacks.append(
            RFDETREarlyStopping(
                patience=tc.early_stopping_patience,
                min_delta=tc.early_stopping_min_delta,
                use_ema=tc.early_stopping_use_ema,
                monitor_regular=monitor_regular,
                monitor_ema=early_stopping_monitor_ema,
                skip_best_epochs=tc.skip_best_epochs,
                min_class_support=selection_support_floor,
            )
        )

    # --- Build loggers ---
    # Each logger is guarded by a try/except because tensorboard, wandb, and mlflow
    # are optional dependencies (installed via the [loggers] extra).  A missing dep
    # emits a UserWarning instead of crashing.
    # CSVLogger is always enabled — no extra package required.
    # Produces metrics.csv in output_dir so there is always a log file.
    csv_logger = CSVLogger(save_dir=tc.output_dir, name="", version="")
    if tc.resume:
        _preserve_csv_history_across_resume(csv_logger, tc.output_dir)
    loggers.append(csv_logger)

    if tc.tensorboard:
        try:
            _try_import_tensorboard_summary_writer()
            loggers.append(
                TensorBoardLogger(
                    save_dir=tc.output_dir,
                    name="",
                    version="",
                )
            )
        except (ImportError, AttributeError) as exc:
            _logger.warning(
                "TensorBoard logging disabled: %s. "
                "If using NumPy 2.x, ensure your TensorBoard installation is NumPy 2.0 compatible "
                "(the failure can originate from tensorboard.compat.tensorflow_stub). "
                "Install TensorBoard with: pip install tensorboard",
                exc,
            )

    if tc.wandb:
        try:
            loggers.append(
                WandbLogger(
                    name=tc.run,
                    project=tc.project,
                    save_dir=tc.output_dir,
                )
            )
        except ModuleNotFoundError as exc:
            _logger.warning("WandB logging disabled: %s. Install with: pip install wandb", exc)

    if tc.mlflow:
        try:
            loggers.append(
                MLFlowLogger(
                    experiment_name=tc.project or "rfdetr",
                    run_name=tc.run,
                    save_dir=str(tc.output_dir),
                )
            )
        except ModuleNotFoundError as exc:
            _logger.warning("MLflow logging disabled: %s. Install with: pip install mlflow", exc)

    if tc.clearml:
        raise NotImplementedError("ClearML logging is not yet supported. Remove clearml=True from TrainConfig.")


class _ForceLastEpochValidationCallback(Callback):
    """Force a validation run on the final training epoch when ``eval_interval`` would skip it.

    ``check_val_every_n_epoch=N`` makes Lightning skip the whole validation loop on non-eval epochs (the compute saving
    behind ``eval_interval``), but Lightning has no "always validate the last epoch" switch while RF-DETR guarantees
    last-epoch metrics (``COCOEvalCallback`` treats the final epoch as an eval epoch). The fit loop reads
    ``trainer.check_val_every_n_epoch`` live on every epoch, so resetting it to 1 at the start of the final epoch re-
    enables validation exactly there.
    """

    def on_train_epoch_start(self, trainer: Trainer, pl_module: "LightningModule") -> None:
        """Reset ``check_val_every_n_epoch`` to 1 once the final epoch starts.

        Args:
            trainer: The Lightning Trainer instance.
            pl_module: The module being trained (unused).
        """
        max_epochs = trainer.max_epochs
        if isinstance(max_epochs, int) and max_epochs > 0 and trainer.current_epoch >= max_epochs - 1:
            trainer.check_val_every_n_epoch = 1


def build_trainer(
    train_config: TrainConfig,
    model_config: ModelConfig,
    *,
    accelerator: str | None = None,
    include_training_callbacks: bool = True,
    extra_callbacks: Sequence[Callback] = (),
    **trainer_kwargs: Any,
) -> Trainer:
    """Assemble a PTL ``Trainer`` with the full RF-DETR callback and logger stack.

    Resolves training precision from ``train_config.amp_dtype`` and device capability, guards EMA against sharded
    strategies, wires conditional loggers, and applies promoted training knobs (sync_batchnorm, strategy).

    Args:
        train_config: Training hyperparameter configuration. ``amp_dtype`` is the authority for
            precision resolution.
        model_config: Architecture configuration. Read for the deprecated ``amp`` toggle (a fallback
            only when ``amp_dtype`` is left at its default) and to guard against unsupported
            distributed configurations for keypoint models.
        accelerator: PTL accelerator string (e.g. ``"auto"``, ``"cpu"``, ``"gpu"``).
            Defaults to ``None`` which reads from ``train_config.accelerator`` (itself defaulting to ``"auto"``). Pass
            ``"cpu"`` to override auto-detection (e.g. when the caller explicitly requests CPU training via
            ``device="cpu"``).
        include_training_callbacks: When ``True`` (default) the full training stack is wired (EMA, drop-path,
            checkpointing, best-model selection, early stopping) along with the configured loggers. When ``False`` an
            evaluation-only trainer is built that keeps just the metric callback (and the progress bar): no
            checkpoints or logs are written. Used by :meth:`rfdetr.detr.RFDETR.evaluate`.
        extra_callbacks: Callbacks to add to the RF-DETR ones. ``Trainer.__init__`` receives them with the rest,
            so Lightning validates them together: a second progress bar raises, and a model summary replaces the
            default one. A ``callbacks`` entry in ``trainer_kwargs`` still replaces the RF-DETR callbacks, and
            ``extra_callbacks`` are added to that list.
        **trainer_kwargs: Extra keyword arguments forwarded to ``pytorch_lightning.Trainer``. Use this to pass
            PTL-native flags that are not exposed through ``TrainConfig``, for example::

                build_trainer(tc, mc, fast_dev_run=2)

            Most keys present in both ``trainer_kwargs`` and the built config dict are overridden by the value in
            ``trainer_kwargs``. Detection and segmentation models forward ``accumulate_grad_batches`` from
            ``train_config.grad_accum_steps`` and ``gradient_clip_val`` from ``train_config.clip_max_norm`` to the
            Trainer normally. Keypoint models force ``accumulate_grad_batches=1`` and ``gradient_clip_val=None``
            because ``RFDETRModelModule`` owns both operations under manual optimization; passing those keys for a
            keypoint config raises a ``UserWarning`` to make the override explicit.

    Note:
        Two process-wide side effects: (1) unconditionally calls
        ``torch.set_float32_matmul_precision("high")``, which persists after this function
        returns and overrides any caller-set precision (e.g. ``"highest"``) with no opt-out —
        mirrors the import-time guard in ``rfdetr.detr`` so the Lightning CLI path
        (``rfdetr fit``) gets the same TF32 behavior as the python API path. (2) sets
        ``check_val_every_n_epoch=tc.eval_interval``, so ``eval_interval`` now gates the whole
        validation loop (forward pass, metric compute, EMA forward), not just result logging;
        a ``_ForceLastEpochValidationCallback`` still guarantees the final epoch always
        validates even when ``epochs`` is not a multiple of ``eval_interval``.

        When ``accelerator`` resolves to ``"xla"`` or ``"tpu"``, the resolved precision is
        set via an ``XLAPrecision`` plugin instead of a ``precision`` argument — PTL's
        ``XLAStrategy`` only accepts the plugin and raises ``TypeError`` for standard precision
        strings. The XLA plugin is appended to caller-supplied plugins.

    Returns:
        A configured ``pytorch_lightning.Trainer`` instance.
    """
    tc = train_config
    if accelerator is None:
        accelerator = tc.accelerator
    # XLAStrategy's precision_plugin setter only accepts the XLAPrecision plugin
    # (Literal["32-true", "16-true", "bf16-true"]); passing precision="bf16-mixed" raises
    # TypeError. Detected here so trainer_config assembly can translate the resolved precision
    # into the required XLA plugin after applying caller-provided Trainer arguments. Uses
    # _accelerator_resolves_to_xla (not a literal string check) so a caller who leaves
    # accelerator="auto" -- this repo's own default -- is covered too; see that helper's
    # docstring for why the strategy guard below needs this same resolution.
    xla_accelerator = _accelerator_resolves_to_xla(accelerator)
    accelerator_name = str(accelerator).lower()
    # Lightning reports XLA availability for its TPU accelerator, so auto retains the documented
    # TPU behavior. Explicit ``xla`` can target CPU/GPU PJRT without equivalent BF16 evidence.
    tpu_accelerator = accelerator_name == "tpu" or (accelerator_name == "auto" and xla_accelerator)

    # TF32 matmul for fp32 residual matmuls on Ampere+.  ``rfdetr.detr`` sets this at import
    # time for the python API path, but the Lightning CLI path (``rfdetr fit``) never imports
    # that module — build_trainer is on every training entry path, so set it here as well.
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:  # defensive parity with the rfdetr.detr import-time guard
        _logger.debug("torch.set_float32_matmul_precision('high') failed", exc_info=True)

    # --- Precision resolution ---
    # amp_dtype is the live authority; the deprecated model_config.amp only folds in when amp_dtype
    # was left at its default (see _resolve_amp_dtype). Resolved once here rather than inside
    # _resolve_precision, which is called more than once — the deprecation warning must fire once.
    amp_dtype = _resolve_amp_dtype(model_config, tc)
    if amp_dtype == "fp8" and (xla_accelerator or accelerator not in {"auto", "cuda", "gpu"}):
        # Reject before XLA plugin construction: CPU-only CI has no torch_xla, and the
        # plugin's dependency error would otherwise mask this unsupported FP8 request.
        raise ValueError("FP8 training requires an NVIDIA CUDA GPU supported by Transformer Engine.")

    def _resolve_precision(devices: int | str | Sequence[int]) -> str:
        """Resolve the Lightning ``precision`` string for this run's ``amp_dtype`` and hardware.

        Args:
            devices: The ``devices`` value this run trains on, resolved below from ``trainer_kwargs``/``tc``. Passed in
                rather than read from the enclosing scope so this stays independent of where that value gets bound.

        Returns:
            The ``precision`` string to hand to the Lightning ``Trainer``.
        """
        if amp_dtype is None:
            return "32-true"
        if tpu_accelerator and amp_dtype in {"bf16", "auto"}:
            # Real TPU hardware (the case this fix targets and is verified against, issue #1058)
            # supports bf16 natively, so "auto" resolves to it the same way an explicit "bf16"
            # request does, instead of falling through to the CUDA/MPS probes below and landing
            # on the CPU-only "32-true" default. Explicit ``xla`` stays on the conservative
            # path because CPU/GPU PJRT has no equivalent execution evidence.
            return "bf16-true"
        # CPU accelerator: bf16 autocast on macOS CPU (Apple Silicon) is ~13x slower
        # than fp32 due to missing native bfloat16 kernels — no benefit, high cost.
        if accelerator == "cpu":
            return "32-true"
        # ``train_config.amp_dtype`` (a train() kwarg) lets callers pin the autocast dtype (see issue #1132):
        #   None   — disable autocast entirely (handled above);
        #   "auto" — bf16 on CUDA GPUs with native bf16 (Ampere+), fp16 otherwise (historical default);
        #   "fp16" — force "16-mixed" (e.g. deployment targets without bf16 support);
        #   "bf16" — force "bf16-mixed" (with a warning when the GPU only emulates bf16), falling back to fp16 with a
        #            warning when bf16 is not available at all;
        #   "fp8" — use Lightning's Transformer Engine precision plugin.
        # Unrecognised values are coerced to "auto" (with a warning) by TrainConfig validation.
        # Ampere+ GPUs support bf16-mixed which is scaler-free —
        # no GradScaler.scale/unscale/update overhead per optimizer step.
        # BF16 is safe for fine-tuning (pretrained weights loaded by default).
        # Training from random init with very small LR may underflow; pass
        # ``amp_dtype="fp16"`` if needed.
        #
        # Note: torch.cuda.is_available() and the bf16 probes (_cuda_bf16_supported_on_devices(),
        # _cuda_native_bf16_on_devices()) create a CUDA driver context in the parent process.  This is intentional
        # and safe for the multi-process launch modes we rely on here because we
        # avoid fork-based launching in notebook contexts (see
        # _NotebookSpawnDDPStrategy above), and spawn/subprocess-based launchers
        # start child processes with a fresh CUDA state regardless of what the
        # parent has initialised. If a fork-based path is ever added, this
        # precision check must be moved into the child process.
        if torch.cuda.is_available():
            if amp_dtype == "fp8":
                # Transformer Engine's FP8 tensor-core path requires Ada (compute capability 8.9),
                # Hopper (9.0), or newer (e.g. Blackwell) — older CUDA GPUs such as A100/T4 are
                # CUDA-visible but not FP8-capable and would otherwise reach TE's plugin/kernel
                # initialization and fail there instead of at this clear rejection.
                # Scoped to the GPUs this run trains on, like the bf16 probe below: an fp8-capable
                # devices=[1] must not be rejected for an older GPU the run never touches.
                _min_fp8_capability = (8, 9)
                unsupported_devices = [
                    index
                    for index in _cuda_training_device_indices(devices)
                    if torch.cuda.get_device_capability(index) < _min_fp8_capability
                ]
                if unsupported_devices:
                    names = ", ".join(
                        f"cuda:{index} ({torch.cuda.get_device_name(index)})" for index in unsupported_devices
                    )
                    raise ValueError(
                        "amp_dtype='fp8' requires a Transformer Engine-supported NVIDIA GPU "
                        "(Ada, Hopper, or newer; compute capability >= 8.9). "
                        f"Unsupported device(s) selected for this run: {names}."
                    )
                return "transformer-engine"
            if amp_dtype == "fp16":
                return "16-mixed"
            # Native bf16 on every GPU this run trains on, not just the current device: train(device="cuda:1")
            # forwards devices=[1] without changing the current device, and a mixed-GPU host can differ per index.
            # The batch_size="auto" probe asks the same question with the same devices value.
            # Single-node only — devices names local indices, so on a multi-node run (num_nodes > 1) whose nodes carry
            # different GPU types each rank answers for its own node and ranks can still resolve different precision.
            native_bf16 = _cuda_native_bf16_on_devices(devices)
            if amp_dtype == "bf16":
                if _cuda_bf16_supported_on_devices(devices):
                    if not native_bf16:
                        emulated_message = (
                            "amp_dtype='bf16' runs bfloat16 through emulation on a GPU without native bfloat16 "
                            "support (pre-Ampere, e.g. T4 or V100), so training is much slower than in fp16. "
                            "Use amp_dtype='fp16' for speed, or amp_dtype=None to train in fp32."
                        )
                        _logger.warning(emulated_message)
                        warnings.warn(emulated_message, UserWarning, stacklevel=2)
                    return "bf16-mixed"
                _logger.warning(
                    "amp_dtype='bf16' was requested but the CUDA device(s) this run trains on do not support "
                    "bfloat16; falling back to fp16 ('16-mixed')."
                )
                warnings.warn(
                    "amp_dtype='bf16' was requested but the CUDA device(s) this run trains on do not support "
                    "bfloat16; falling back to fp16 ('16-mixed').",
                    UserWarning,
                    stacklevel=2,
                )
                return "16-mixed"
            # amp_dtype == "auto"
            return "bf16-mixed" if native_bf16 else "16-mixed"
        if torch.backends.mps.is_available():
            if amp_dtype == "fp8":
                raise ValueError("FP8 training requires an NVIDIA CUDA GPU supported by Transformer Engine.")
            if amp_dtype == "bf16":
                _logger.warning(
                    "amp_dtype='bf16' is not applied on MPS; RF-DETR uses fp16 ('16-mixed') for MPS autocast."
                )
                warnings.warn(
                    "amp_dtype='bf16' is not applied on MPS; RF-DETR uses fp16 ('16-mixed') for MPS autocast.",
                    UserWarning,
                    stacklevel=2,
                )
            return "16-mixed"
        if amp_dtype == "fp8":
            raise ValueError("FP8 training requires an NVIDIA CUDA GPU supported by Transformer Engine.")
        return "32-true"

    # --- Strategy + EMA sharding guard ---
    strategy = trainer_kwargs.get("strategy", tc.strategy)
    devices = trainer_kwargs.get("devices", tc.devices)
    num_nodes = trainer_kwargs.get("num_nodes", tc.num_nodes)
    has_keypoints = bool(model_config.use_grouppose_keypoints)
    if amp_dtype == "fp8" and _is_sharded_strategy(strategy):
        raise ValueError(
            "amp_dtype='fp8' is not compatible with FSDP or DeepSpeed strategies because Lightning's "
            "Transformer Engine precision plugin cannot replace their strategy-owned precision plugin. "
            "Use strategy='ddp' or 'auto', or select bf16/fp16 for sharded training."
        )
    if (
        xla_accelerator
        and not has_keypoints
        and isinstance(strategy, str)
        and strategy.strip().lower() == "auto"
        and _requests_multiple_devices(devices, accelerator)
    ):
        # RF-DETR's generic auto/distributed branch below creates DDPStrategy before Lightning can apply
        # its XLA-first auto selection. Promote only multiple local devices: one-device-per-host XLA
        # needs separate runtime validation. Keypoint models remain excluded because their manual-
        # optimization find_unused_parameters handling has no validated XLA equivalent.
        strategy = "xla"
    strategy_name = strategy.strip().lower() if isinstance(strategy, str) else None
    if isinstance(tc, KeypointTrainConfig) != has_keypoints:
        raise ValueError(
            f"Config/model mismatch: isinstance(tc, KeypointTrainConfig)={isinstance(tc, KeypointTrainConfig)} "
            f"but model_config.use_grouppose_keypoints={model_config.use_grouppose_keypoints}. "
            "Pass KeypointTrainConfig for keypoint models and TrainConfig for detection models."
        )
    distributed_requested = (
        _is_distributed_strategy_requested(str(strategy))
        or num_nodes > 1
        or _requests_multiple_devices(devices, accelerator)
    )
    if has_keypoints and distributed_requested:
        # Keypoint models train with manual optimization (see RFDETRModelModule) and a
        # graph-connected keypoint loss (see models/heads/keypoints.py), so every rank's
        # keypoint-head parameters always receive a gradient and DistributedDataParallel's
        # reducer stays in sync. Combined with find_unused_parameters=True (set below),
        # DDP / ddp_spawn / ddp_notebook and multi-node DDP are supported.
        #
        # Sharded strategies (FSDP / DeepSpeed) shard optimizer state and gradients in ways
        # the manual-optimization + dynamic per-step loss-normalization path has not been
        # validated against, so those remain unsupported for keypoint models.
        if _is_sharded_strategy(strategy):
            raise NotImplementedError(
                "Keypoint training does not support sharded distributed strategies "
                f"(strategy={strategy!r}). Use DistributedDataParallel instead, e.g. strategy='ddp' "
                "(or strategy='auto' with devices>1), which is supported for keypoint models."
            )
        if isinstance(strategy, _DDPStrategy):
            # A supplied DDPStrategy object bypasses the string-strategy
            # find_unused_parameters wrap below. Keypoint models can leave parameters
            # unused on some steps (two-stage encoder / group-DETR branches), which plain
            # DDP with find_unused_parameters=False rejects mid-training, so require it.
            ddp_kwargs = getattr(strategy, "_ddp_kwargs", {})
            if not ddp_kwargs.get("find_unused_parameters", False):
                raise ValueError(
                    "Keypoint training under a supplied DDPStrategy requires "
                    "find_unused_parameters=True; construct it as "
                    "DDPStrategy(find_unused_parameters=True). Keypoint models can leave "
                    "parameters unused on some steps, which plain DDP rejects."
                )
        _logger.info(
            "Keypoint model + distributed execution (strategy=%r, devices=%r, num_nodes=%r) → "
            "DDP with manual optimization. Accumulated gradients synchronize only when the optimizer steps.",
            strategy,
            devices,
            num_nodes,
        )

    # static_graph=True lets DDP learn the set of unused parameters once (first two iterations)
    # instead of re-searching the autograd graph every step -- measured -10.6% median full training
    # step on 2x L4/NCCL (5 runs, real detection model, find_unused_parameters=True kept alongside
    # it as PyTorch's docs specify). gradient_as_bucket_view=True is bundled in: same measurement,
    # avoids the allreduce-bucket copy. Both require the set of possibly-unused parameters to stay
    # fixed across the run (PyTorch's own precondition for static_graph); keypoint's manual
    # optimization and grad_accum_steps > 1 (both use DDP's no_sync() across multiple backward calls
    # per optimizer step) were not exercised by that measurement, so both are excluded here rather
    # than assumed safe. Checked with a CPU forward+backward probe against real SetCriterion/
    # SegmentationCriterion loss graphs (RFDETRNano with two_stage True and False, RFDETRSegNano
    # with and without mask targets -- the three branches the find_unused_parameters comment above
    # names): across all-empty, partial-empty and normal target batches the only parameter that is
    # ever unused is the always-unused backbone.0.encoder.encoder.embeddings.mask_token, so the
    # group_detr/aux-loss/sparse-segmentation-head branches above do not actually make the unused
    # set vary run to run for the configs probed. If that invariant does not hold for a config
    # outside this probe, DDP's reducer fails the step immediately with "Your training graph has
    # changed in this iteration" instead of silently dropping a gradient.
    # Read the effective value the same way "accumulate_grad_batches" is resolved later in this
    # function (a caller's trainer_kwargs override wins over tc.grad_accum_steps) -- tc.grad_accum_steps
    # alone missed a real gradient-accumulation call and crashed DDP (RuntimeError:
    # expect_autograd_hooks_ INTERNAL ASSERT FAILED in reducer.cpp) until this was fixed.
    _effective_grad_accum_steps = trainer_kwargs.get("accumulate_grad_batches", tc.grad_accum_steps)
    # Deferred auto sizing can enable accumulation during setup, after the strategy is chosen.
    _static_graph_eligible = tc.batch_size != "auto" and not has_keypoints and _effective_grad_accum_steps <= 1

    # Transparently replace fork-based DDP with spawn-based DDP — see the
    # module-level comment block above _InteractiveSpawnLauncher for rationale.
    if strategy_name in ("ddp_notebook", "ddp_spawn"):
        strategy = _NotebookSpawnDDPStrategy(
            start_method="spawn",
            find_unused_parameters=True,
            static_graph=_static_graph_eligible,
            gradient_as_bucket_view=_static_graph_eligible,
        )
        _logger.info(
            "%s → spawn-based DDP to avoid OpenMP thread pool corruption after fork (static_graph=%s).",
            strategy_name,
            _static_graph_eligible,
        )
    elif strategy_name == "ddp" or (strategy_name == "auto" and distributed_requested):
        # DETR-family architectures can leave parameters unused on certain forward
        # steps under DDP, causing "It looks like your LightningModule has parameters
        # that were not used in producing the loss".  Sources include:
        #   - segmentation_head.sparse_forward() returning dict intermediates;
        #   - two-stage encoder query groups (group_detr ModuleLists) where per-group
        #     matcher assignment can leave groups without targets on low-annotation
        #     batches (issue #1093);
        #   - conditional auxiliary-loss branches.
        # Enabling find_unused_parameters lets DDP traverse the autograd graph after
        # each backward pass to identify which parameters contributed to the loss.
        # To opt out (e.g. configs with two_stage=False that never hit unused params),
        # pass strategy=DDPStrategy(find_unused_parameters=False) via trainer_kwargs.
        strategy = _DDPStrategy(
            find_unused_parameters=True,
            static_graph=_static_graph_eligible,
            gradient_as_bucket_view=_static_graph_eligible,
        )
        if strategy_name == "auto":
            _logger.info(
                "strategy='auto' with distributed execution → "
                "DDPStrategy(find_unused_parameters=True, static_graph=%s).",
                _static_graph_eligible,
            )
        else:
            _logger.info(
                "strategy='ddp' → DDPStrategy(find_unused_parameters=True, static_graph=%s).",
                _static_graph_eligible,
            )
    sharded = _is_sharded_strategy(strategy)
    xla_multi_device = xla_accelerator and not _xla_resolves_to_single_device(devices, num_nodes)
    enable_ema = bool(tc.use_ema) and not sharded and not xla_multi_device
    if tc.use_ema and sharded:
        warnings.warn(
            f"EMA disabled: RFDETREMACallback is not compatible with sharded strategies "
            f"(strategy={strategy!r}). Set use_ema=False to suppress this warning.",
            UserWarning,
            stacklevel=2,
        )
    elif include_training_callbacks and tc.use_ema and xla_multi_device:
        warnings.warn(
            "EMA disabled on multi-device XLA because per-step weight reads can corrupt subsequent "
            "optimizer updates there. One-device XLA keeps EMA. Training will continue with the live "
            "model weights. Set use_ema=False to suppress this warning.",
            UserWarning,
            stacklevel=2,
        )

    # --- Build callbacks ---
    callbacks: list[Callback] = []

    if tc.progress_bar == "rich":
        callbacks.append(
            GPUMemoryRichProgressBar(
                refresh_rate=5,
                leave=True,
                theme=RichProgressBarTheme(metrics_format=".3e"),
            )
        )
    elif tc.progress_bar == "tqdm":
        callbacks.append(GPUMemoryTQDMProgressBar(refresh_rate=5))

    # Training-only callbacks and loggers.  Evaluation-only trainers
    # (``include_training_callbacks=False``, used by :meth:`rfdetr.detr.RFDETR.evaluate`) keep just the
    # progress bar and the ``COCOEvalCallback`` appended below, so they run no EMA / drop-path / best-model /
    # early-stopping and write no checkpoints or logs to ``output_dir``.  ``COCOEvalCallback`` writes its
    # metrics in the ``*_epoch_end`` hooks while ``BestModelCallback`` / ``RFDETREarlyStopping`` read them in
    # the later ``on_validation_end`` hook, so appending it after these callbacks does not change behaviour.
    loggers: list[Any] = []
    if include_training_callbacks:
        _append_training_callbacks(
            callbacks, loggers, tc, model_config, enable_ema=enable_ema, has_keypoints=has_keypoints
        )

    # COCO mAP + F1 — the metric engine shared by training-time validation and standalone evaluate().
    callbacks.append(
        COCOEvalCallback(
            max_dets=tc.eval_max_dets,
            segmentation=model_config.segmentation_head,
            eval_interval=tc.eval_interval,
            log_per_class_metrics=tc.log_per_class_metrics,
            eval_backend=tc.eval_backend,
            keypoint_oks_sigmas=tc.keypoint_oks_sigmas,
            eval_base_model=tc.eval_base_model,
            min_class_support=tc.min_class_support,
            class_agnostic=tc.class_agnostic_eval,
            per_class_f1_threshold=tc.per_class_f1_threshold,
        )
    )

    # eval_interval must skip the whole validation loop, not just metric logging: without
    # check_val_every_n_epoch Lightning runs (and COCOEvalCallback discards) a full validation
    # pass — including the EMA forward — on every non-eval epoch.  The final epoch is always
    # validated (COCOEvalCallback treats it as an eval epoch), which Lightning's modulus check
    # alone does not guarantee when epochs % eval_interval != 0.
    if tc.eval_interval > 1:
        callbacks.append(_ForceLastEpochValidationCallback())

    # --- Promoted config fields (T4-2 added these to TrainConfig) ---
    clip_max_norm: float = tc.clip_max_norm
    sync_bn: bool = tc.sync_bn

    # Manual optimization (currently scoped to keypoint models) owns gradient accumulation
    # and clipping inside ``RFDETRModelModule`` so the box-count denominator
    # spans the full effective batch.  Lightning's configuration validator requires
    # accumulate_grad_batches=1 and rejects positive gradient_clip_val under manual
    # optimization, so pass None for clipping.  Detection and segmentation models keep Lightning's
    # automatic optimization, which means ``accumulate_grad_batches`` and ``gradient_clip_val``
    # must flow through to the Trainer as usual for them.
    manual_optimization = has_keypoints
    if manual_optimization:
        accumulate_grad_batches: int = 1
        gradient_clip_val: float | None = None
    else:
        accumulate_grad_batches = tc.grad_accum_steps
        gradient_clip_val = clip_max_norm

    trainer_config: dict[str, Any] = {
        "max_epochs": tc.epochs,
        "accelerator": accelerator,
        "devices": tc.devices,
        "num_nodes": tc.num_nodes,
        "strategy": strategy,
        "accumulate_grad_batches": accumulate_grad_batches,
        "gradient_clip_val": gradient_clip_val,
        "sync_batchnorm": sync_bn,
        "callbacks": callbacks,
        "logger": loggers if loggers else False,
        # Disable PTL's implicit default ModelCheckpoint in eval mode so evaluation writes nothing to output_dir.
        "enable_checkpointing": include_training_callbacks,
        "enable_progress_bar": tc.progress_bar is not None,
        "default_root_dir": tc.output_dir,
        "log_every_n_steps": 50,
        "deterministic": False,
        "check_val_every_n_epoch": tc.eval_interval,
        "num_sanity_val_steps": tc.num_sanity_val_steps,
    }
    if not xla_accelerator:
        trainer_config["precision"] = _resolve_precision(devices)
    trainer_config.update(trainer_kwargs)
    if extra_callbacks:
        # The RF-DETR callbacks, or the caller's replacement for them from trainer_kwargs.
        base_callbacks = trainer_config["callbacks"]
        if base_callbacks is None:
            base_callbacks = []
        elif isinstance(base_callbacks, Callback):
            base_callbacks = [base_callbacks]
        trainer_config["callbacks"] = [*base_callbacks, *extra_callbacks]
    if xla_accelerator:
        from pytorch_lightning.plugins import XLAPrecision

        # XLAStrategy rejects precision= strings. Preserve caller plugins, then append the
        # one mandatory XLA precision plugin after kwargs have been applied.
        plugins = trainer_config.pop("plugins", [])
        if plugins is None:
            plugins = []
        elif not isinstance(plugins, (list, tuple)):
            plugins = [plugins]
        trainer_config.pop("precision", None)
        # CPU/GPU PJRT is an XLA strategy but lacks the TPU BF16 execution evidence required
        # to translate generic mixed precision into a true-precision XLA plugin.
        xla_precision = (
            "32-true"
            if not tpu_accelerator
            else _normalize_xla_precision(_resolve_precision(devices).replace("-mixed", "-true"))
        )
        trainer_config["plugins"] = [*plugins, XLAPrecision(xla_precision)]
    trainer_config["strategy"] = strategy
    if manual_optimization:
        # Re-apply manual-optimization invariants so a caller-supplied trainer_kwargs
        # value cannot violate Lightning's configuration validator while the module owns
        # accumulation and clipping.  Warn loudly so the override is visible — silent
        # coercion has historically masked subtle gradient-scaling bugs on this code path.
        for key in ("accumulate_grad_batches", "gradient_clip_val"):
            if key in trainer_kwargs:
                effective = "1" if key == "accumulate_grad_batches" else "None"
                alt = "grad_accum_steps" if key == "accumulate_grad_batches" else "clip_max_norm"
                warnings.warn(
                    f"build_trainer() ignored trainer_kwargs[{key!r}]={trainer_kwargs[key]!r} for a keypoint "
                    f"model. The model will train with {key}={effective} regardless of the value passed here "
                    f"because RFDETRModelModule owns gradient accumulation and clipping under manual "
                    f"optimization. To change the effective value, set TrainConfig.{alt} instead.",
                    UserWarning,
                    stacklevel=2,
                )
        trainer_config["accumulate_grad_batches"] = 1
        # gradient_clip_val=None here does NOT disable gradient clipping — clipping is
        # performed inside RFDETRModelModule.on_before_optimizer_step using train_config.clip_max_norm
        # (see src/rfdetr/training/module_model.py), after the precision plugin unscales fp16 gradients.
        # Passing None satisfies Lightning's configuration validator, which rejects positive
        # gradient_clip_val under manual optimization; its precision plugin skips automatic clipping.
        trainer_config["gradient_clip_val"] = None
    return Trainer(**trainer_config)
