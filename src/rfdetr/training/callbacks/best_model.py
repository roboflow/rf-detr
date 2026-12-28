# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Best-model checkpointing and early stopping callbacks for RF-DETR Lightning training."""

from __future__ import annotations

import io
import math
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from typing import Any

    from rfdetr.config import TrainConfig
    from rfdetr.training.module_model import RFDETRModelModule

import torch
from pytorch_lightning import LightningModule, Trainer
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.trainer.states import TrainerFn
from torch import Tensor

# _MultiProcessingLauncher is a private PTL API (leading underscore) that may change in minor PTL releases within the
# >=2.6,<3 range; ``rfdetr.training.trainer`` guards the same import the same way. Without it, spawn workers are not
# detected and ``run_test=True`` falls through to the collective path.
try:
    from pytorch_lightning.strategies.launchers.multiprocessing import _MultiProcessingLauncher
except ImportError:  # pragma: no cover - exercised in unit tests via monkeypatch
    _MultiProcessingLauncher = None  # type: ignore[assignment,misc]

from rfdetr.config import ModelConfig
from rfdetr.models.weights import _recorded_pe_grid, interpolate_position_embeddings
from rfdetr.training.callbacks.ema import RFDETREMACallback
from rfdetr.training.checkpoint import _weights_only_loadable
from rfdetr.utilities.io import _safe_torch_load
from rfdetr.utilities.logger import get_logger
from rfdetr.utilities.package import get_version
from rfdetr.utilities.state_dict import _make_fit_loop_state, _write_stripped_checkpoint

logger = get_logger()

ptl_version = get_version("pytorch-lightning") or "unknown"


def _is_spawned_worker(trainer: Trainer) -> bool:
    """Return whether *trainer* runs inside a process started by a spawn/fork launcher.

    ``strategy="ddp_spawn"`` / ``"ddp_notebook"`` run ``fit`` in workers created by
    ``_MultiProcessingLauncher``; a nested ``trainer.test()`` there launches again instead of joining the existing
    process group. The subprocess launcher behind ``strategy="ddp"`` and single-device strategies run the loop
    in-process.

    Args:
        trainer: The Lightning Trainer instance.

    Returns:
        ``True`` only for a multiprocessing (spawn/fork) launcher.
    """
    if _MultiProcessingLauncher is None:
        return False
    return isinstance(getattr(trainer.strategy, "launcher", None), _MultiProcessingLauncher)


def _legacy_support_floor(checkpoint: dict[str, Any]) -> int | None:
    """Read the support floor from RF-DETR checkpoints saved before it was part of the callback key."""
    args = checkpoint.get("args")
    floor = args.get("min_class_support") if isinstance(args, dict) else None
    return floor if type(floor) is int else None


class BestModelCallback(ModelCheckpoint):
    """Track the best validation metric and save best checkpoints during training.

    Extends :class:`pytorch_lightning.callbacks.ModelCheckpoint` to save stripped ``{model, args, epoch}`` ``.pth``
    files (instead of full ``.ckpt`` files) and to track a separate EMA checkpoint in parallel.

    At the end of training the overall winner (regular vs EMA, strict ``>`` for EMA) is copied to
    ``checkpoint_best_total.pth`` and optimizer/scheduler state is stripped, keeping the keys
    :func:`rfdetr.utilities.state_dict.strip_checkpoint` keeps. Unlike that function, which reads the file with
    restricted deserialization, the callback reads the copy with full unpickling (``trust=True``): the RF-DETR training
    workflow wrote it, and its callback state may hold objects a restricted read refuses. That is not always the
    active run: on resume, the regular best path comes from the resumed callback state, and a best checkpoint already
    in the output directory is kept until the run beats its score, so the promoted file can come from the earlier run.
    Resume only from checkpoints and output directories you trust.  The stripped payload records
    ``best_total_source`` (``"ema"`` or ``"regular"``) so the winning source is recoverable after reload.  Every rank
    then loads those weights into the module, so the model ``RFDETR.train()`` leaves for ``predict()`` and ``export()``
    is the selected one, not the final epoch's. When a run resumed at another resolution promotes a file of the
    earlier run, its positional embeddings are first resized to the module's grid.

    When EMA tracking is enabled (``monitor_ema`` set), EMA-named checkpoints are always left on disk for clarity:
    ``checkpoint_best_ema.pth`` (backfilled with the final EMA weights if the EMA metric never improved) and
    ``last_ema.pth`` (final EMA weights, mirroring ``last.pth`` for the live model). When no epoch past
    ``skip_best_epochs`` logged the EMA metric, an existing ``checkpoint_best_ema.pth`` is left as it is and, as on the
    regular track, nothing is promoted to ``checkpoint_best_total.pth``.

    Each track only updates when its own monitor key is actually logged that epoch, and the two tracks are
    checked independently.  On non-eval epochs (``eval_interval > 1`` skips COCO eval entirely) both keys are
    absent and the callback is a full no-op.  When validation evaluates only the EMA model (the default, see
    ``TrainConfig.eval_base_model``), ``monitor_regular`` *is* populated — ``COCOEvalCallback`` mirrors the EMA
    score onto it so external monitors keep working — but it reports the EMA weights, so ``evaluates_base_model``
    disables the regular track and the EMA track becomes the only one that updates.

    ``state_dict()`` and ``load_state_dict()`` are overridden to persist ``_best_ema`` in the Lightning callback state,
    ensuring that ``trainer.fit(ckpt_path=...)`` resumes EMA high-water-mark tracking from the correct value. Like
    ``best_model_score``, it restarts when ``output_dir`` is not the directory the checkpoint was written for.

    Args:
        output_dir: Directory where checkpoint files are written.
        monitor_regular: Metric key for the regular model (mAP or mAR, per ``TrainConfig.best_model_metric``).
        monitor_ema: Metric key for the EMA model (mAP or mAR).  ``None`` disables EMA tracking.
        run_test: If ``True``, run ``trainer.test()`` on the best model at the end of training.
        skip_best_epochs: Ignore the first N epochs (0..N-1) when tracking
            best regular and EMA checkpoints.  Useful when fine-tuning from ``pretrain_weights``: the pretrained model's
            epoch-0 mAP can artificially dominate best-checkpoint selection before training adapts to the new dataset.
        smooth_alpha: Exponential-moving-average smoothing factor in ``[0.0, 1.0)`` applied to the regular monitor
            metric before checkpoint comparison.  ``0.0`` (default) disables smoothing and keeps legacy behaviour:
            ``trainer.callback_metrics[monitor_regular]`` is consumed as-is by the parent
            :class:`~pytorch_lightning.callbacks.ModelCheckpoint`.  ``smooth_alpha > 0`` maintains an internal EMA
            state ``self._smoothed_regular = alpha * self._smoothed_regular + (1 - alpha) * raw`` and temporarily
            substitutes the smoothed value into ``trainer.callback_metrics`` for the duration of the parent's
            improvement check; the original raw value is always restored before returning so what gets logged to
            ``metrics.csv`` is unaffected.  Useful for noisy metrics (e.g. keypoint mAP under NLL-Cholesky losses) where
            raw per-epoch swings can lock the best checkpoint to an early local peak.  The EMA accumulator is updated
            on every validation epoch including epochs within the ``skip_best_epochs`` window so the smoothed value
            is pre-warmed by the first eligible comparison.
        evaluates_base_model: Whether validation actually evaluates the base model this run (see
            ``TrainConfig.eval_base_model``). ``False`` disables the regular checkpoint track because
            ``monitor_regular`` then carries the EMA score mirrored by ``COCOEvalCallback`` while this track saves
            base weights. The EMA track still runs, and ``on_fit_end`` promotes its checkpoint to
            ``checkpoint_best_total.pth``.
        min_class_support: Support floor used by the monitored metric, or zero for an ungated monitor.

    Examples:
        Skip the first 3 epochs so pretrained weights do not dominate:

        >>> import tempfile
        >>> from rfdetr.training.callbacks.best_model import BestModelCallback
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     cb = BestModelCallback(output_dir=tmp, skip_best_epochs=3)
        ...     cb._skip_best_epochs
        3
    """

    FILE_EXTENSION = ".pth"

    def __init__(
        self,
        output_dir: str,
        monitor_regular: str = "val/mAP_50_95",
        monitor_ema: str | None = None,
        run_test: bool = True,
        skip_best_epochs: int = 0,
        smooth_alpha: float = 0.0,
        evaluates_base_model: bool = True,
        min_class_support: int = 0,
    ) -> None:
        super().__init__(
            dirpath=output_dir,
            filename="checkpoint_best_regular",
            monitor=monitor_regular,
            mode="max",
            save_top_k=1,
            save_on_train_epoch_end=False,
            verbose=False,
            auto_insert_metric_name=False,
            enable_version_counter=False,
        )
        self._monitor_ema = monitor_ema
        self._min_class_support = min_class_support
        self._evaluates_base_model = bool(evaluates_base_model)
        self._run_test = run_test
        self._best_ema: float = 0.0
        # Whether any epoch past skip_best_epochs logged the EMA monitor. _best_ema stays 0.0 both for a valid zero
        # score and for no eligible epoch at all; only the second must leave an existing best EMA file alone.
        self._eligible_ema_seen: bool = False
        self._output_dir = Path(output_dir)
        if isinstance(skip_best_epochs, bool) or not isinstance(skip_best_epochs, int):
            raise TypeError("skip_best_epochs must be a non-negative integer")
        if skip_best_epochs < 0:
            raise ValueError("skip_best_epochs must be greater than or equal to 0")
        self._skip_best_epochs = skip_best_epochs
        if isinstance(smooth_alpha, bool) or not isinstance(smooth_alpha, (int, float)):
            raise TypeError("smooth_alpha must be a float in [0.0, 1.0)")
        if not math.isfinite(smooth_alpha) or smooth_alpha < 0.0 or smooth_alpha >= 1.0:
            raise ValueError("smooth_alpha must be in [0.0, 1.0)")
        self._smooth_alpha: float = float(smooth_alpha)
        # EMA accumulator for the regular monitor metric.  Only updated when
        # ``smooth_alpha > 0``; persisted via state_dict()/load_state_dict() so resumed
        # training continues smoothing from the correct value rather than restarting at 0.0.
        self._smoothed_regular: float = 0.0
        # Best raw (non-smoothed) regular metric value at the most recent epoch where the
        # parent saved a new best checkpoint.  Used in on_fit_end to compare raw EMA vs raw
        # regular — best_model_score tracks the smoothed value when smooth_alpha > 0.
        self._best_raw_regular: float = 0.0
        # Stash current pl_module so _save_checkpoint (no pl_module param) can access it.
        self._current_pl_module: LightningModule | None = None

    @property
    def state_key(self) -> str:
        """Identify checkpoint history by the monitor and its active support floor."""
        key = super().state_key
        if self._min_class_support > 0:
            key += f"[min_class_support={self._min_class_support}]"
        return key

    def on_load_checkpoint(self, trainer: Trainer, pl_module: LightningModule, checkpoint: dict[str, Any]) -> None:
        """Restore older gated history when the saved support floor matches the current floor."""
        callbacks = checkpoint.get("callbacks") or {}
        if self.state_key in callbacks:
            return
        legacy_state = callbacks.get(super().state_key)
        if (
            self._min_class_support > 0
            and legacy_state
            and _legacy_support_floor(checkpoint) == self._min_class_support
        ):
            callbacks[self.state_key] = legacy_state

    @staticmethod
    def _build_checkpoint_payload(
        model_state_dict: dict[str, Tensor],
        args_dict: object,
        trainer: Trainer,
        model_name: str | None = None,
        model_config_dict: object | None = None,
        share_ema_model_state: bool = False,
        epoch: int | None = None,
    ) -> dict[str, object]:
        """Build a PTL-compatible RF-DETR checkpoint payload.

        Args:
            model_state_dict: Model weights with raw (non-prefixed) keys.
            args_dict: Serialized training args/config payload.
            trainer: Active Lightning trainer providing epoch/step counters.
            model_name: Name of the model class (e.g. ``"RFDETRLarge"``).
            model_config_dict: Serialized architecture config needed to reconstruct schema-dependent models.
            share_ema_model_state: Whether EMA callback tensors should share storage with top-level EMA weights.
            epoch: Index of the last trained epoch, which a resume continues after. ``None`` uses
                ``trainer.current_epoch``, which is that epoch during validation but one more at the end of a fit.

        Returns:
            Checkpoint dictionary that supports ``Trainer.fit(ckpt_path=...)`` while intentionally omitting
            optimizer/scheduler states.
        """
        # Persist every callback's own state (BestModelCallback's best-tracking high-water
        # marks, RFDETREMACallback's average model state, RFDETREarlyStopping's wait_count,
        # etc.) so `trainer.fit(ckpt_path=...)` actually resumes them, matching what each
        # callback's own state_dict()/load_state_dict() promises. Mirrors PyTorch Lightning's
        # own `_call_callbacks_state_dict` (keyed by `Callback.state_key`, PTL reads it back
        # via `_call_callbacks_load_state_dict` — checkpoint.get("callbacks") is None-checked
        # there, so an *absent* "callbacks" key silently skips restoring every callback).
        # Only include callbacks with non-empty state so checkpoints stay diffable/minimal.
        callback_states: dict[str, object] = {}
        for callback in trainer.callbacks:  # type: ignore[attr-defined]
            state = callback.state_dict()
            if state:
                callback_states[callback.state_key] = state
        if share_ema_model_state:
            # EMA-named checkpoints expose the same average-model weights at the top level
            # and inside callback state. Reuse those tensors so torch.save stores one copy.
            for state in callback_states.values():
                if not isinstance(state, dict):
                    continue
                average_state = state.get("average_model_state_dict")
                if not isinstance(average_state, dict):
                    continue
                for key in average_state:
                    if key.startswith("module.model."):
                        model_key = key.removeprefix("module.model.").removeprefix("_orig_mod.")
                        if model_key in model_state_dict:
                            average_state[key] = model_state_dict[model_key]
        if epoch is None:
            epoch = trainer.current_epoch
        payload: dict[str, object] = {
            "model": model_state_dict,
            "epoch": epoch,
            # PTL-compatible keys so trainer.fit(ckpt_path=...) works directly.
            "state_dict": {f"model.{k}": v for k, v in model_state_dict.items()},
            "global_step": trainer.global_step,
            "pytorch-lightning_version": ptl_version,
            "loops": {
                "fit_loop": _make_fit_loop_state(epoch),
                # Minimal stubs so trainer.validate(ckpt_path=...) and trainer.test(ckpt_path=...)
                # don't crash on KeyError — PTL restore_loops() expects both keys (PTL>=2.x,
                # checkpoint_connector.py:restore_loops).
                "validate_loop": {"state_dict": {}},
                "test_loop": {"state_dict": {}},
            },
            "callbacks": callback_states,
            # Keep keys present with empty values so PTL resume paths that
            # expect them can proceed without loading optimizer state. This is
            # intentional (checkpoints stay lightweight, "weights-only" files) but
            # it means resuming from these files always starts the optimizer and LR
            # scheduler cold — see the warning logged from RFDETR.train() when
            # `resume=` is used.
            "optimizer_states": [],
            "lr_schedulers": [],
        }
        payload.update(BestModelCallback._model_description(args_dict, model_name, model_config_dict))
        return payload

    @staticmethod
    def _model_description(
        args_dict: object, model_name: str | None = None, model_config_dict: object | None = None
    ) -> dict[str, object]:
        """Return the checkpoint keys that let :meth:`rfdetr.detr.RFDETR.from_checkpoint` rebuild the model.

        Shared by the best ``.pth`` payloads and by
        :meth:`~rfdetr.training.module_model.RFDETRModelModule.on_save_checkpoint`, so the Lightning ``.ckpt`` files
        describe their model with the same keys (#1552).

        A dict payload is passed through :func:`~rfdetr.training.checkpoint._weights_only_loadable` first, so every
        writer records the same value for a config field a weights-only ``torch.load`` cannot read (a ``Path`` in
        ``TrainConfig.notes``, say). Doing it here rather than in one writer is what keeps ``last.ckpt`` and
        ``last_ema.pth`` of the same run describing their model identically.

        Args:
            args_dict: Serialized training args/config payload.
            model_name: Name of the model class (e.g. ``"RFDETRLarge"``).
            model_config_dict: Serialized architecture config needed to reconstruct schema-dependent models.

        Returns:
            ``args``, plus ``model_name``, ``model_config`` and ``rfdetr_version`` for each one that is resolved.

        Examples:
            >>> description = BestModelCallback._model_description({"num_classes": 3}, model_name="RFDETRNano")
            >>> description["args"], description["model_name"], "model_config" in description
            ({'num_classes': 3}, 'RFDETRNano', False)
        """
        if isinstance(args_dict, dict):
            args_dict = _weights_only_loadable(args_dict, "args")
        if isinstance(model_config_dict, dict):
            model_config_dict = _weights_only_loadable(model_config_dict, "model_config")
        description: dict[str, object] = {"args": args_dict}
        # Only write model_name when resolved — omit the key entirely when None
        # so old-format and unresolved checkpoints are indistinguishable.
        if model_name is not None:
            description["model_name"] = model_name
        if model_config_dict is not None:
            description["model_config"] = model_config_dict
        # Record the rfdetr package version for provenance / compatibility hints.
        # Omit the key when the version cannot be resolved (e.g. editable install
        # without package metadata) so old-format checkpoints are indistinguishable.
        version = get_version()
        if version is not None:
            description["rfdetr_version"] = version
        return description

    @staticmethod
    def _resolve_model_description(
        trainer: Trainer,
        pl_module: LightningModule,
        model_state_dict: dict[str, Tensor],
        allow_deprecated: bool = False,
    ) -> tuple[object, str | None, dict[str, object] | None]:
        """Resolve the training args, model name and model config that describe a checkpoint of ``pl_module``.

        The training config is enriched with the dataset class names so reloaded checkpoints return the correct labels
        rather than COCO defaults (#509).

        Args:
            trainer: Active Lightning trainer; its datamodule supplies the dataset class names.
            pl_module: The ``RFDETRModelModule`` being trained.
            model_state_dict: Weights the checkpoint stores, with raw (non-prefixed) keys. Schema-critical
                ``model_config`` fields are synced from them.
            allow_deprecated: Passed to :meth:`_resolve_model_name`; see there for which caller sets it.

        Returns:
            ``(args_dict, model_name, model_config_dict)``, the arguments of :meth:`_model_description`.
        """
        train_config = cast("RFDETRModelModule", pl_module).train_config
        dataset_class_names = getattr(trainer.datamodule, "class_names", None)  # type: ignore[attr-defined]
        if (
            dataset_class_names is not None
            and hasattr(train_config, "model_copy")
            and getattr(train_config, "class_names", None) is None
        ):
            train_config = train_config.model_copy(update={"class_names": dataset_class_names})
        # `RFDETRModelModule.__init__` types `train_config` as `TrainConfig`, so in production this always takes the
        # `model_dump` branch. The fallback is reached only by tests, which assign a plain dict; keeping it means
        # `args_dict` is still a dict either way, which is what `_model_description` needs to probe it for values a
        # weights-only `torch.load` cannot read. An object that is neither is stored as it is.
        args_dict = train_config.model_dump() if hasattr(train_config, "model_dump") else train_config
        return (
            args_dict,
            BestModelCallback._resolve_model_name(pl_module, allow_deprecated),
            BestModelCallback._serialize_model_config(pl_module, model_state_dict),
        )

    @staticmethod
    def _unwrap_model(pl_module: LightningModule) -> torch.nn.Module:
        """Return the live ``nn.Module``, unwrapped from ``torch.compile``'s ``OptimizedModule`` when needed."""
        model = cast("RFDETRModelModule", pl_module).model
        orig = getattr(model, "_orig_mod", None)
        return orig if isinstance(orig, torch.nn.Module) else model

    @staticmethod
    def _get_live_model_state_dict(pl_module: LightningModule) -> dict[str, Tensor]:
        """Resolve live model weights from the active Lightning module.

        Args:
            pl_module: The ``RFDETRModelModule`` being trained.

        Returns:
            State dict from the live, non-EMA model, unwrapped from ``torch.compile`` when needed.
        """
        raw = BestModelCallback._unwrap_model(pl_module)
        return raw.state_dict()

    @staticmethod
    def _get_ema_model_state_dict(trainer: Trainer, pl_module: LightningModule) -> dict[str, Tensor]:
        """Resolve EMA model weights from the active EMA callback.

        Args:
            trainer: The Lightning Trainer instance.
            pl_module: The ``RFDETRModelModule`` being trained.

        Returns:
            EMA model state dict when available, otherwise the live model state dict.
        """
        for callback in trainer.callbacks:  # type: ignore[attr-defined]
            getter = getattr(callback, "get_ema_model_state_dict", None)
            if callable(getter):
                state_dict = getter()
                if state_dict is not None:
                    return cast("dict[str, Tensor]", state_dict)
                break
        logger.warning("EMA callback weights were unavailable; saving current model weights as fallback.")
        raw = BestModelCallback._unwrap_model(pl_module)
        return raw.state_dict()

    def _write_ema_checkpoint(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        ema_state_dict: dict[str, Tensor],
        dest: Path,
        epoch: int | None = None,
    ) -> None:
        """Build and save an EMA checkpoint payload to ``dest``.

        Enriches the training config with dataset class names so reloaded checkpoints return the correct labels
        rather than COCO defaults (#509), then writes an unstripped PTL-compatible payload.

        Args:
            trainer: Active Lightning trainer providing epoch/step counters.
            pl_module: The ``RFDETRModelModule`` being trained.
            ema_state_dict: EMA model weights to persist.
            dest: Destination checkpoint path.
            epoch: Index of the last trained epoch; see :meth:`_build_checkpoint_payload`.

        Note:
            Internal helper called by ``on_validation_end`` (best EMA) and ``on_fit_end``
            (guaranteed ``checkpoint_best_ema.pth`` and ``last_ema.pth``).
        """
        ema_args_dict, model_name, model_config_dict = self._resolve_model_description(
            trainer, pl_module, ema_state_dict
        )
        torch.save(
            self._build_checkpoint_payload(
                ema_state_dict,
                ema_args_dict,
                trainer,
                model_name=model_name,
                model_config_dict=model_config_dict,
                share_ema_model_state=True,
                epoch=epoch,
            ),
            dest,
        )

    @staticmethod
    def _serialize_model_config(
        pl_module: LightningModule, state_dict: dict[str, Any] | None = None
    ) -> dict[str, object] | None:
        """Serialize the model architecture config when the module exposes one.

        Schema-critical fields (``num_keypoints_per_class``, ``num_classes``) are synced from live model weights so the
        saved config reflects what the model actually learned, not a stale constructor default (e.g. COCO ``[0, 17]``
        when the model was fine-tuned on ``[0, 33]``).

        Args:
            pl_module: The Lightning module whose model config will be serialized.
            state_dict: Pre-computed model state dict. If ``None``, computed from the live model.
                Pass the already-retrieved checkpoint state dict to avoid a redundant copy.
        """
        model_config = getattr(pl_module, "model_config", None)
        if model_config is None:
            return None
        if isinstance(model_config, dict):
            return model_config
        model_dump = getattr(model_config, "model_dump", None)
        if not callable(model_dump):
            return None
        dumped = model_dump()
        if not isinstance(dumped, dict):
            return None

        # Sync schema-critical fields from live model weights.
        if state_dict is None:
            raw = BestModelCallback._unwrap_model(pl_module)
            state_dict = raw.state_dict()

        _kp_mask = state_dict.get("_kp_active_mask")
        if isinstance(_kp_mask, Tensor) and _kp_mask.ndim == 2 and "num_keypoints_per_class" in dumped:
            dumped["num_keypoints_per_class"] = [int(n) for n in _kp_mask.sum(dim=1).tolist()]

        _ce_weight = state_dict.get("class_embed.weight")
        if isinstance(_ce_weight, Tensor) and _ce_weight.ndim == 2 and "num_classes" in dumped:
            dumped["num_classes"] = _ce_weight.shape[0] - 1  # shape[0] = num_classes + 1 (background)

        return dumped

    @staticmethod
    def _resolve_model_name(pl_module: LightningModule, allow_deprecated: bool = False) -> str | None:
        """Resolve checkpoint model_name from model_config or config type.

        The CLI/PTL path does not call ``RFDETR.train()``, so ``model_config.model_name`` may be unset. In that case,
        infer the model class from concrete config names like ``RFDETRSmallConfig``.

        Args:
            pl_module: The Lightning module whose ``model_config`` names the model.
            allow_deprecated: When ``True``, a ``*DeprecatedConfig`` resolves to its class name (e.g.
                ``"RFDETRLargeDeprecated"``, which :meth:`rfdetr.detr.RFDETR.from_checkpoint` maps back to a class)
                instead of raising. Only :meth:`~rfdetr.training.module_model.RFDETRModelModule.on_save_checkpoint`
                passes it: refusing to *name* a deprecated model there would stop a plain ``Trainer`` from writing
                any checkpoint at all, while this callback's own best-``.pth`` files keep refusing.

        Note:
            The ``DeprecatedConfig`` ``RuntimeError`` guard is only reachable from the CLI/PTL path. ``RFDETR.train()``
            pre-populates ``model_config.model_name`` before saving any checkpoint, so the config type-name branch (and
            therefore the ``DeprecatedConfig`` guard) is never reached when training is started via ``RFDETR.train()``.
        """
        model_config = getattr(pl_module, "model_config", None)
        configured_name = getattr(model_config, "model_name", None) if model_config is not None else None
        if isinstance(configured_name, str):
            normalized_name = configured_name.strip()
            if normalized_name:
                return normalized_name

        config_type_name = type(model_config).__name__ if model_config is not None else ""

        if config_type_name.endswith("DeprecatedConfig") and not allow_deprecated:
            raise RuntimeError(
                f"Deprecated model config '{config_type_name}' is no longer supported. "
                "Re-train your model using a current model variant."
            )
        if config_type_name.startswith("RFDETR") and config_type_name.endswith("Config"):
            return config_type_name.removesuffix("Config")
        return None

    def state_dict(self) -> dict[str, Any]:
        """Return callback state including ``_best_ema``, ``_smoothed_regular``, and ``_best_raw_regular``.

        Extends the parent :class:`~pytorch_lightning.callbacks.ModelCheckpoint` state dict with four extra keys so
        that ``trainer.fit(ckpt_path=...)`` resumes the EMA high-water mark, the smoothed-metric accumulator, the raw
        metric at the smoothed-best epoch, and whether an eligible EMA epoch was already seen, rather than resetting
        them.

        Returns:
            State dict with all parent fields plus ``"_best_ema"``, ``"_smoothed_regular"``, ``"_best_raw_regular"``
            and ``"_eligible_ema_seen"``.
        """
        state = super().state_dict()
        state["_best_ema"] = self._best_ema
        state["_smoothed_regular"] = self._smoothed_regular
        state["_best_raw_regular"] = self._best_raw_regular
        state["_eligible_ema_seen"] = self._eligible_ema_seen
        return state

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore callback state from a Lightning checkpoint.

        Pops ``"_best_ema"``, ``"_smoothed_regular"``, and ``"_best_raw_regular"`` from a shallow copy of *state_dict*
        before delegating to the parent so the parent does not receive unexpected keys.  Each key defaults to ``0.0``
        when absent (e.g. checkpoints saved before these fields were persisted) and is reset to ``0.0`` when the stored
        value is non-finite. ``"_eligible_ema_seen"`` is popped too; a checkpoint without it counts an eligible EMA
        epoch as seen when its restored ``_best_ema`` is positive.

        The parent restores ``best_model_score`` only when the checkpoint's ``dirpath`` is this callback's own. The best
        EMA score, the best raw regular score and the eligible-EMA flag follow it, so best-score tracking restarts as a
        whole in another output directory. ``_smoothed_regular`` is a running average of the metric, not a best score,
        and is restored either way. The parent restores ``best_model_path`` in any directory, so it is cleared too:
        fit end would otherwise copy the old directory's checkpoint into this one.

        Args:
            state_dict: Callback state dict as produced by :meth:`state_dict`.
        """
        # Copy to avoid mutating the caller's dict — PTL may reuse it.
        state = dict(state_dict)
        self._best_ema = float(state.pop("_best_ema", 0.0))
        if not math.isfinite(self._best_ema):
            self._best_ema = 0.0
        self._eligible_ema_seen = bool(state.pop("_eligible_ema_seen", self._best_ema > 0.0))
        self._smoothed_regular = float(state.pop("_smoothed_regular", 0.0))
        if not math.isfinite(self._smoothed_regular):
            self._smoothed_regular = 0.0
        self._best_raw_regular = float(state.pop("_best_raw_regular", 0.0))
        if not math.isfinite(self._best_raw_regular):
            self._best_raw_regular = 0.0
        if state.get("dirpath", self.dirpath) != self.dirpath:
            self._best_ema = 0.0
            self._eligible_ema_seen = False
            self._best_raw_regular = 0.0
        super().load_state_dict(state)
        if state.get("dirpath", self.dirpath) != self.dirpath:
            self.best_model_path = ""

    def _save_checkpoint(self, trainer: Trainer, filepath: str) -> None:
        """Save stripped ``.pth`` format instead of a full ``.ckpt``.

        Skips on non-main processes.  Intentionally does NOT call ``trainer.save_checkpoint()`` — we only want ``{model,
        args, epoch}``.

        Args:
            trainer: The Lightning Trainer instance.
            filepath: Destination path (ends in ``.pth`` via ``FILE_EXTENSION``).
        """
        if not trainer.is_global_zero:
            return
        pl_module = self._current_pl_module
        if pl_module is None:
            raise RuntimeError(
                f"BestModelCallback._save_checkpoint called with filepath={filepath!r} "
                f"at epoch={trainer.current_epoch} but pl_module was not set."
            )
        pth_path = Path(filepath)
        pth_path.parent.mkdir(parents=True, exist_ok=True)
        # Regular metrics are produced from the live validation step.  Keep the regular
        # checkpoint tied to live weights even when an EMA checkpoint is tracked in
        # parallel; checkpoint_best_ema.pth is the only file that should save EMA weights.
        model_state_dict = self._get_live_model_state_dict(pl_module)
        args_dict, model_name, model_config_dict = self._resolve_model_description(trainer, pl_module, model_state_dict)
        torch.save(
            self._build_checkpoint_payload(
                model_state_dict,
                args_dict,
                trainer,
                model_name=model_name,
                model_config_dict=model_config_dict,
            ),
            pth_path,
        )
        self._last_global_step_saved = trainer.global_step
        assert self.monitor is not None
        monitor_value = trainer.callback_metrics.get(self.monitor)
        if torch.is_tensor(monitor_value):
            monitor_display = f"{monitor_value.item():.6g}"
        elif monitor_value is not None:
            monitor_display = str(monitor_value)
        else:
            monitor_display = "unknown"
        logger.info(
            "Best regular checkpoint saved to %s (epoch %d, monitor=%s, value=%s)",
            pth_path,
            trainer.current_epoch,
            self.monitor,
            monitor_display,
        )

    def on_validation_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Save best regular/EMA checkpoints when the selected validation metric improves.

        Delegates regular-model checkpoint management to the :class:`~pytorch_lightning.callbacks.ModelCheckpoint`
        parent (handles improvement detection, fast_dev_run/sanity guards, ``best_model_path`` and ``best_model_score``
        bookkeeping). EMA tracking and metric smoothing also skip fast-dev runs, standalone evaluation and the
        pre-training sanity check, so those passes cannot overwrite checkpoints or seed training state.

        Args:
            trainer: The Lightning Trainer instance.
            pl_module: The ``RFDETRModelModule`` being trained.
        """
        # Custom EMA/smoothing paths must honor the same lifecycle exclusions as ModelCheckpoint.
        # Keep its duplicate-step guard local to the regular track: EMA tracking is independent,
        # and _last_global_step_saved is only updated by regular saves on the main process.
        if getattr(trainer, "fast_dev_run") or trainer.state.fn != TrainerFn.FITTING or trainer.sanity_checking:
            return
        # Stash before the skip guard — eligible epochs still need this reference
        # inside _save_checkpoint (which receives no pl_module param).
        self._current_pl_module = pl_module
        # Update the EMA accumulator before the skip guard so it warms up during skipped
        # epochs and avoids cold-start deflation at the first eligible epoch.
        raw: float | None = None
        if self._smooth_alpha > 0.0 and self._evaluates_base_model and self.monitor in trainer.callback_metrics:
            raw = trainer.callback_metrics[self.monitor].item()
            self._smoothed_regular = self._smooth_alpha * self._smoothed_regular + (1.0 - self._smooth_alpha) * raw
        if trainer.current_epoch < self._skip_best_epochs:
            return
        # Guard: only run the REGULAR checkpoint logic when the base model was actually evaluated
        # AND its metric was logged this epoch. Non-eval epochs with eval_interval > 1 skip COCO
        # eval so the key is absent; and when validation evaluates only the EMA model (the default,
        # see config.py's `eval_base_model` docstring) the key IS present but carries the EMA score
        # mirrored by COCOEvalCallback — saving base weights against it would checkpoint one model
        # on the other's score. This must NOT also skip the EMA block below: in both cases that
        # block is the only checkpoint tracking that ever runs (#1285).
        if self._evaluates_base_model and self.monitor in trainer.callback_metrics:
            # Optional EMA smoothing of the monitored metric before the parent's improvement
            # check.  The smoothed value is substituted into ``trainer.callback_metrics`` for
            # the duration of the super() call only; the original raw tensor is always
            # restored in the ``finally`` block so what gets logged to ``metrics.csv`` and
            # seen by other callbacks (including EMA tracking below) is unaffected.
            if self._smooth_alpha > 0.0:
                # raw was captured in the accumulator update above; smooth_alpha > 0 and
                # monitor in callback_metrics are both guaranteed here (passed the `if` above).
                current_raw: float = raw if raw is not None else trainer.callback_metrics[self.monitor].item()
                prev_best_score = self.best_model_score.item() if self.best_model_score is not None else -float("inf")
                original = trainer.callback_metrics[self.monitor]
                trainer.callback_metrics[self.monitor] = torch.tensor(
                    self._smoothed_regular, dtype=original.dtype, device=original.device
                )
                try:
                    super().on_validation_end(trainer, pl_module)
                finally:
                    trainer.callback_metrics[self.monitor] = original
                # Record the raw metric value when parent selected a new best so on_fit_end
                # compares raw EMA vs raw regular (not raw EMA vs smoothed regular).
                new_best_score = self.best_model_score.item() if self.best_model_score is not None else -float("inf")
                if new_best_score > prev_best_score:
                    self._best_raw_regular = current_raw
            else:
                super().on_validation_end(trainer, pl_module)

        # EMA model — custom tracking on top of parent. Independent of the regular-monitor
        # guard above: when the base model is not evaluated this is the only track that runs.
        if self._monitor_ema is not None and self._monitor_ema in trainer.callback_metrics:
            self._eligible_ema_seen = True
        if self._monitor_ema is None or not trainer.is_global_zero:
            return
        ema_val = trainer.callback_metrics.get(self._monitor_ema, torch.tensor(0.0)).item()
        if ema_val > self._best_ema:
            self._best_ema = ema_val
            self._output_dir.mkdir(parents=True, exist_ok=True)
            ema_state_dict = self._get_ema_model_state_dict(trainer, pl_module)
            self._write_ema_checkpoint(trainer, pl_module, ema_state_dict, self._output_dir / "checkpoint_best_ema.pth")
            logger.info(
                "Best EMA metric improved to %.4f (epoch %d)",
                ema_val,
                trainer.current_epoch,
            )

    def on_fit_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Select the overall best model, load it into the module and optionally run test evaluation.

        On the main process, copies the winner (regular vs EMA, strict ``>`` for EMA) to
        ``checkpoint_best_total.pth`` and strips optimizer/scheduler state. Every rank then loads those weights, so the
        module ``RFDETR.train()`` hands to ``predict()`` and ``export()`` holds the selected model rather than the final
        epoch's weights. Whether a checkpoint was promoted and its winning source are broadcast from the main process
        rather than decided per rank. With ``run_test=True`` every rank then enters ``trainer.test()`` on those weights;
        the call is collective under DDP. EMA reload tolerates only missing module extra state; all weight/key
        mismatches remain errors.

        Args:
            trainer: The Lightning Trainer instance.
            pl_module: The ``RFDETRModelModule`` being trained.
        """
        # A dry run must not backfill/promote checkpoints or reload/test an earlier run's files.
        # Return on every rank before any of the collective operations below.
        if getattr(trainer, "fast_dev_run"):
            return
        total_path = self._output_dir / "checkpoint_best_total.pth"
        promoted: bool | None = False
        chose_ema = False
        weights = None
        payload = None
        preparation_error = None
        # Finish all rank-zero work before announcing success. None signals failure in the same fixed-size
        # decision broadcast, so peers never wait for a payload that rank zero could not prepare.
        if trainer.is_global_zero:
            try:
                promoted, chose_ema = self._promote_best_total(trainer, pl_module, total_path)
                if promoted:
                    weights = self._read_best_total_weights(total_path, pl_module)
                if promoted and trainer.world_size > 1:
                    assert weights is not None
                    weights = {
                        key: value for key, value in weights.items() if not RFDETREMACallback._is_extra_state_key(key)
                    }
                    buffer = io.BytesIO()
                    torch.save(weights, buffer)
                    payload = torch.frombuffer(bytearray(buffer.getvalue()), dtype=torch.uint8)
            except Exception as error:
                if trainer.world_size == 1:
                    raise
                preparation_error = error
                promoted = None
        trainer.strategy.barrier()
        promoted, chose_ema = trainer.strategy.broadcast((promoted, chose_ema), src=0)
        if promoted is None:
            if preparation_error is not None:
                raise preparation_error
            raise RuntimeError("Failed to prepare the best checkpoint on rank zero.")
        if promoted:
            if trainer.world_size > 1:
                # XLA requires equal tensor shapes on every rank. Send the size before the serialized state so
                # ranks without the checkpoint can allocate the same payload for the second collective.
                size = 0 if payload is None else payload.numel()
                payload_size = trainer.strategy.broadcast(torch.tensor([size]), src=0)
                if payload is None:
                    payload = torch.empty(int(payload_size.item()), dtype=torch.uint8)
                payload = trainer.strategy.broadcast(payload, src=0)
                weights = torch.load(io.BytesIO(payload.numpy().tobytes()), map_location="cpu", weights_only=True)
            assert weights is not None
            self._load_best_total_weights(pl_module, weights, chose_ema)
            if trainer.is_global_zero:
                logger.info("Loaded best weights from %s into the model.", total_path)

        if not self._run_test:
            return
        # Only call trainer.test() when the module actually defines test_step().
        cls_test_step = getattr(type(pl_module), "test_step", None)
        has_test_step = cls_test_step is not None and cls_test_step is not LightningModule.test_step
        if not has_test_step:
            return
        if _is_spawned_worker(trainer):
            # A spawn launcher has no notion of "already inside a worker": trainer.test() here would spawn a second
            # set of processes and re-initialise the process group on the same port (EADDRINUSE). The subprocess
            # launcher behind ``strategy="ddp"`` just runs the loop in-process, so only spawn strategies are skipped.
            if trainer.is_global_zero:
                logger.warning(
                    "Skipping trainer.test() at fit end: run_test=True is not supported with spawn-based DDP "
                    "(strategy='ddp_spawn' / 'ddp_notebook'). To score the best checkpoint afterwards, load it "
                    f"first: RFDETR.from_checkpoint('{total_path}').evaluate(split='test', dataset_dir=...) "
                    "(evaluate() scores the weights held in memory, not a checkpoint file)."
                )
            return
        if not promoted:
            if trainer.is_global_zero:
                logger.warning(
                    "Skipping trainer.test() because no best checkpoint was produced. "
                    "Ensure the monitored metric is logged on evaluation epochs, that evaluation "
                    "runs often enough, and that skip_best_epochs is smaller than the number of "
                    "training epochs."
                )
            return
        # The EMA callback swaps final-EMA weights in for test epochs, which would silently overwrite the
        # just-loaded best weights — suppress its swap for this run only, restoring the default afterwards
        # so standalone trainer.test() calls keep evaluating EMA weights.
        ema_callbacks = [
            cb
            for cb in trainer.callbacks  # type: ignore[attr-defined]
            if isinstance(cb, RFDETREMACallback)
        ]
        prior_flags = [cb.suppress_test_swap for cb in ema_callbacks]
        for ema_callback in ema_callbacks:
            ema_callback.suppress_test_swap = True
        try:
            trainer.test(pl_module, datamodule=trainer.datamodule, verbose=False)  # type: ignore[attr-defined]
        finally:
            for ema_callback, prior in zip(ema_callbacks, prior_flags):
                ema_callback.suppress_test_swap = prior

    def _promote_best_total(self, trainer: Trainer, pl_module: LightningModule, total_path: Path) -> tuple[bool, bool]:
        """Copy the winning best checkpoint to ``total_path`` and refresh ``last_ema.pth``; main process only.

        Args:
            trainer: The Lightning Trainer instance.
            pl_module: The ``RFDETRModelModule`` being trained.
            total_path: Destination of the stripped ``checkpoint_best_total.pth``.

        Returns:
            Whether a checkpoint was promoted and whether it was the EMA checkpoint.
        """
        # Use _best_raw_regular when smoothing is active: best_model_score tracks the
        # smoothed value, so comparing it directly against raw _best_ema is biased.
        # _best_raw_regular is the raw (un-smoothed) metric value at the epoch where the
        # SMOOTHED metric last set a new high-water mark — i.e. the raw value for the
        # checkpoint that was actually saved.  This is intentionally not the all-time raw
        # peak: the saved checkpoint corresponds to the smoothed-best epoch, which may differ
        # from the epoch with the highest raw reading.  Do not change this to an all-time raw
        # max without adding a corresponding saved checkpoint for that epoch.
        if self._smooth_alpha > 0.0:
            best_regular = self._best_raw_regular
        else:
            best_regular = self.best_model_score.item() if self.best_model_score is not None else 0.0
        ema_path = self._output_dir / "checkpoint_best_ema.pth"
        # Lightning has already counted the last trained epoch as processed here, unlike during validation.
        last_epoch = trainer.current_epoch - 1

        # Backfill before choosing the winner: a valid zero EMA score does not pass the strict improvement check, but
        # EMA-only runs still need a source checkpoint to promote to checkpoint_best_total.pth.
        ema_state_dict: dict[str, Tensor] | None = None
        if self._monitor_ema is not None:
            self._output_dir.mkdir(parents=True, exist_ok=True)
            ema_state_dict = self._get_ema_model_state_dict(trainer, pl_module)
            # Only a positive restored or newly recorded score validates an existing best EMA file. Without any
            # eligible EMA epoch (all inside skip_best_epochs), an existing file is left alone: this run has no score
            # to replace it with, and it may hold an earlier best of the same run.
            no_eligible_epoch_keeps_file = not self._eligible_ema_seen and ema_path.exists()
            if (self._best_ema == 0.0 and not no_eligible_epoch_keeps_file) or not ema_path.exists():
                self._write_ema_checkpoint(trainer, pl_module, ema_state_dict, ema_path, last_epoch)
                logger.info("EMA metric never improved; saved final EMA weights as %s", ema_path.name)

        regular_path = Path(self.best_model_path) if self.best_model_path else None
        # EMA owns selection whenever the base model was not evaluated, including a valid zero score. When both tracks
        # ran, retain the legacy strict comparison so equal scores keep the regular checkpoint. Like the regular track,
        # the EMA track promotes nothing when no epoch was eligible.
        best_is_ema = (
            self._monitor_ema is not None
            and self._eligible_ema_seen
            and (not self._evaluates_base_model or self._best_ema > best_regular)
        )
        # ``chose_ema`` reflects the source actually copied: EMA can win the comparison yet be
        # unavailable on disk, in which case regular is used and recorded.
        chose_ema = best_is_ema and ema_path.exists()
        best_path = ema_path if chose_ema else regular_path

        promoted = False
        if best_path is not None and best_path.exists():
            shutil.copy2(best_path, total_path)
            # Record the winning source in the payload so anyone reloading
            # checkpoint_best_total.pth can tell EMA from regular weights.
            # Callback state may include trusted objects written by the training workflow.
            checkpoint = _safe_torch_load(total_path, trust=True)
            # A resumed run may keep a best EMA file of an earlier version, which left compiled weights under _orig_mod.
            for key in [key for key in checkpoint["model"] if key.startswith("_orig_mod.")]:
                checkpoint["model"][key.removeprefix("_orig_mod.")] = checkpoint["model"].pop(key)
            _write_stripped_checkpoint(total_path, checkpoint, {"best_total_source": "ema" if chose_ema else "regular"})
            promoted = True
            logger.info(
                "Best total checkpoint saved from %s (regular=%.4f, ema=%.4f)",
                "EMA" if chose_ema else "regular",
                best_regular,
                self._best_ema,
            )

        # When EMA tracking is enabled, always leave last_ema.pth on disk, mirroring last.pth for the live model.
        if self._monitor_ema is not None and ema_state_dict is not None:
            last_ema_path = self._output_dir / "last_ema.pth"
            self._write_ema_checkpoint(trainer, pl_module, ema_state_dict, last_ema_path, last_epoch)
        return promoted, chose_ema

    @staticmethod
    def _read_best_total_weights(total_path: Path, pl_module: LightningModule) -> dict[str, Any]:
        """Read the promoted weights, with the positional embeddings resized to the module's grid; main process only.

        A resumed run keeps the best checkpoints of the run it resumes until it beats their score. When it resumes at
        another resolution, those files lie on the earlier positional-embedding grid: a different token count fails
        to load, and a transposed grid with the same token count would load with the wrong layout. The grid the file
        records in ``model_config`` is resized to ``pl_module.model_config.positional_encoding_size``; an unchanged
        grid is left as it is.

        Args:
            total_path: The stripped ``checkpoint_best_total.pth``.
            pl_module: The module the weights are loaded into. Without a ``ModelConfig`` the weights are not resized.

        Returns:
            The checkpoint's model state.
        """
        checkpoint = _safe_torch_load(total_path, trust=True)
        weights: dict[str, Any] = checkpoint["model"]
        model_config = getattr(pl_module, "model_config", None)
        if isinstance(model_config, ModelConfig):
            interpolate_position_embeddings(
                weights,
                model_config.positional_encoding_size,
                source_pe_size=_recorded_pe_grid(checkpoint, weights),
            )
        return weights

    @staticmethod
    def _load_best_total_weights(pl_module: LightningModule, weights: dict[str, Any], chose_ema: bool) -> None:
        """Load ``checkpoint_best_total.pth`` into the unwrapped module at the end of fit.

        Checkpoints store plain keys, so loading into the unwrapped module works for compiled (``OptimizedModule``)
        and non-compiled models alike.

        Args:
            pl_module: The ``RFDETRModelModule`` to load into.
            weights: Model state read on rank zero and broadcast to all ranks.
            chose_ema: Whether the checkpoint holds EMA weights, which omit FP8 history.

        Raises:
            RuntimeError: If any weight key is missing or unexpected (module extra state excepted).
        """
        raw = BestModelCallback._unwrap_model(pl_module)
        if chose_ema:
            # EMA exports omit FP8 history; retain the live history without relaxing weight validation.
            incompatible = raw.load_state_dict(weights, strict=False)
            missing = [key for key in incompatible.missing_keys if key.rsplit(".", 1)[-1] != "_extra_state"]
            if missing or incompatible.unexpected_keys:
                raise RuntimeError(
                    f"Error loading best EMA weights: Missing keys: {missing}; "
                    f"Unexpected keys: {incompatible.unexpected_keys}"
                )
            return
        # The regular checkpoint is saved directly from the live model's state_dict
        # (``_get_live_model_state_dict``), so under FP8 it still carries Transformer
        # Engine's ``_extra_state`` entries. Transformer Engine rejects their pickle
        # round-trip via ``set_extra_state()``, so they must be excluded from the dict —
        # tolerating them afterward via ``strict=False`` alone is not enough, since the
        # setter still runs for any key present in both the checkpoint and the module.
        filtered_model = {
            key: value for key, value in weights.items() if not RFDETREMACallback._is_extra_state_key(key)
        }
        incompatible = raw.load_state_dict(filtered_model, strict=False)
        missing = [key for key in incompatible.missing_keys if key.rsplit(".", 1)[-1] != "_extra_state"]
        if missing or incompatible.unexpected_keys:
            raise RuntimeError(
                f"Error loading best regular weights: Missing keys: {missing}; "
                f"Unexpected keys: {incompatible.unexpected_keys}"
            )


class RFDETREarlyStopping(EarlyStopping):
    """Early stopping callback monitoring a validation metric for RF-DETR.

    Extends :class:`pytorch_lightning.callbacks.EarlyStopping` with dual-metric
    monitoring: by default it monitors ``max(regular, ema)`` (legacy
    behaviour); set ``use_ema=True`` to monitor the EMA metric exclusively. The
    metric itself (mAP or mAR) is chosen by the caller via ``monitor_regular``/
    ``monitor_ema``, see ``TrainConfig.best_model_metric``.

    The effective metric is injected into ``trainer.callback_metrics`` under a synthetic key before delegating to the
    parent's stopping logic, so all parent features are available for free: ``state_dict``/``load_state_dict`` for
    checkpoint resumption, NaN/inf guard via ``check_finite``, and ``stopping_threshold``/``divergence_threshold``.

    Early stopping evaluates only on validation epochs where the monitored metrics are logged; non-eval epochs
    (``eval_interval > 1``) are skipped automatically.

    Args:
        patience: Number of validation checks with no improvement before stopping.
        min_delta: Minimum improvement (in the monitored metric) to reset the patience counter.
        use_ema: When ``True`` and both regular and EMA metrics are available,
            monitor only the EMA metric.  When ``False``, monitor ``max(regular, ema)``.
        monitor_regular: Metric key for the regular model (mAP or mAR, per ``TrainConfig.best_model_metric``).
        monitor_ema: Metric key for the EMA model (mAP or mAR).
        verbose: If ``True``, log early stopping status each epoch.
        skip_best_epochs: Ignore the first N epochs (0..N-1) when evaluating
            patience and best-score baselines.  Set this when fine-tuning from ``pretrain_weights`` to avoid premature
            stopping before the model adapts to the new dataset.
        min_class_support: Support floor used by the monitored metric, or zero for an ungated monitor.

    Examples:
        Fine-tuning from pretrained weights — skip first 3 epochs:

        >>> from rfdetr.training.callbacks.best_model import RFDETREarlyStopping
        >>> cb = RFDETREarlyStopping(patience=10, skip_best_epochs=3)
        >>> cb._skip_best_epochs
        3
    """

    _SYNTHETIC_MONITOR: str = "__rfdetr_effective_map__"

    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.001,
        use_ema: bool = False,
        monitor_regular: str = "val/mAP_50_95",
        monitor_ema: str = "val/ema_mAP_50_95",
        verbose: bool = True,
        skip_best_epochs: int = 0,
        min_class_support: int = 0,
    ) -> None:
        super().__init__(
            monitor=self._SYNTHETIC_MONITOR,
            mode="max",
            patience=patience,
            min_delta=min_delta,
            check_on_train_epoch_end=False,
            verbose=verbose,
            check_finite=True,
            strict=False,  # We inject the key ourselves; don't crash if temporarily absent.
            log_rank_zero_only=True,
        )
        if isinstance(skip_best_epochs, bool) or not isinstance(skip_best_epochs, int):
            raise TypeError("skip_best_epochs must be a non-negative integer")
        if skip_best_epochs < 0:
            raise ValueError("skip_best_epochs must be greater than or equal to 0")

        self._monitor_regular = monitor_regular
        self._monitor_ema = monitor_ema
        self._use_ema = use_ema
        self._skip_best_epochs = skip_best_epochs
        self._min_class_support = min_class_support

    @property
    def state_key(self) -> str:
        """Identify gated early-stopping history by its real monitor and support floor."""
        if self._min_class_support > 0:
            return self._generate_state_key(
                monitor=self._monitor_regular, mode=self.mode, min_class_support=self._min_class_support
            )
        return super().state_key

    def on_load_checkpoint(self, trainer: Trainer, pl_module: LightningModule, checkpoint: dict[str, Any]) -> None:
        """Restore legacy gated history only when the saved monitor and support floor match."""
        callbacks = checkpoint.get("callbacks")
        legacy_key = super().state_key
        if not callbacks or legacy_key not in callbacks:
            return
        # Older gated runs shared the synthetic early-stopping state key with ungated runs.
        # The best-checkpoint callback recorded the actual metric those runs selected on.
        gated_monitors = {
            state.get("monitor")
            for key, state in callbacks.items()
            if isinstance(key, str)
            and key.startswith("BestModelCallback{")
            and str(state.get("monitor")).endswith("_gated")
        }
        if self._min_class_support == 0 and gated_monitors:
            callbacks.pop(legacy_key)
        elif self._monitor_regular in gated_monitors and _legacy_support_floor(checkpoint) == self._min_class_support:
            callbacks.setdefault(self.state_key, callbacks[legacy_key])

    def on_validation_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Compute the effective validation metric and delegate to parent stopping logic.

        Computes the EMA metric or ``max(regular metric, EMA metric)`` depending on ``use_ema``,
        injects the result under the synthetic monitor key, then calls
        :meth:`EarlyStopping.on_validation_end`, which handles patience,
        ``trainer.should_stop``, logging, and ``state_dict`` persistence.

        Args:
            trainer: The Lightning Trainer instance.
            pl_module: The ``RFDETRModelModule`` being trained.
        """
        if trainer.current_epoch < self._skip_best_epochs:
            return

        metrics = trainer.callback_metrics
        regular_tensor = metrics.get(self._monitor_regular)
        ema_tensor = metrics.get(self._monitor_ema)

        regular_val: float | None = regular_tensor.item() if regular_tensor is not None else None
        ema_val: float | None = ema_tensor.item() if ema_tensor is not None else None

        if regular_val is None and ema_val is None:
            return  # No metrics available — skip (matches legacy noop behaviour).

        if self._use_ema and ema_val is not None:
            effective = ema_val
        elif regular_val is not None and ema_val is not None:
            effective = max(regular_val, ema_val)
        elif ema_val is not None:
            effective = ema_val
        else:
            effective = regular_val  # type: ignore[assignment]

        trainer.callback_metrics[self._SYNTHETIC_MONITOR] = torch.tensor(effective)
        super().on_validation_end(trainer, pl_module)


def _save_final_checkpoint(
    module: RFDETRModelModule,
    trainer: Trainer,
    train_config: TrainConfig,
    model_config: Any,
    output_path: Path,
    model_name: str,
) -> Path:
    """Save a final RF-DETR ``.pth`` checkpoint that ``from_checkpoint`` can load.

    The fine-tuning cookbooks drive the Lightning trainer that ``build_trainer`` returns, whose
    :class:`BestModelCallback` writes the best checkpoints. This writes the final weights of the live model next to
    them, in the same self-contained payload, unwrapping a ``torch.compile`` wrapper first.

    Args:
        module: Trained module whose ``model`` holds the weights to save.
        trainer: Trainer that ran the fit, providing the epoch and step counters.
        train_config: Training configuration stored in the checkpoint.
        model_config: Architecture configuration stored in the checkpoint.
        output_path: File to write; missing parent directories are created.
        model_name: Name of the model class, e.g. ``"RFDETRSmall"``.

    Returns:
        *output_path*.
    """
    raw_model: Any = getattr(module.model, "_orig_mod", module.model)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        BestModelCallback._build_checkpoint_payload(
            raw_model.state_dict(),
            train_config.model_dump(),
            trainer,
            model_name=model_name,
            model_config_dict=model_config.model_dump(),
            # The fit is over, so Lightning's counter is one past the last trained epoch.
            epoch=trainer.current_epoch - 1,
        ),
        output_path,
    )
    return output_path
