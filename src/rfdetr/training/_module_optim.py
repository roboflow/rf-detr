# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Optimizer, scheduler and optimizer-checkpoint methods of the training module."""

from __future__ import annotations

import math
import warnings
from typing import TYPE_CHECKING, Any

import torch
from pytorch_lightning import LightningModule
from pytorch_lightning.core.optimizer import LightningOptimizer
from pytorch_lightning.utilities.types import LRSchedulerConfigType, OptimizerLRSchedulerConfig
from torch import Tensor
from torch.optim.lr_scheduler import LambdaLR, LRScheduler, ReduceLROnPlateau

from rfdetr._config_resolve import (
    _is_managed_optimizer_name,
    _is_managed_scheduler_name,
    _resolve_native_optimizer,
)
from rfdetr._namespace import _namespace_from_configs
from rfdetr.config import ModelConfig, TrainConfig
from rfdetr.models.weights import (
    _PE_KEY_SUFFIX,
    _STEM_KEY_SUFFIX,
    _recorded_pe_grid,
    interpolate_position_embeddings,
)
from rfdetr.training._optimizer_factory import (
    _FUSED_IGNORED_MSG,
    _build_managed_scheduler,
    _import_optimizer_class,
    _import_scheduler_class,
    _instantiate_explicit_optimizer,
    _instantiate_explicit_scheduler,
    _instantiate_optimizer,
    _is_builtin_fused_adamw,
    _OptimizerFactory,
    _wrap_with_warmup,
)
from rfdetr.training.callbacks.best_model import BestModelCallback
from rfdetr.training.fused_adamw_ema import FusedAdamWEMA
from rfdetr.training.param_groups import (
    _PARAM_GROUP_SETTINGS,
    _apply_configured_param_group_settings,
    _build_param_dicts,
    _configured_settings_fed_by,
    _explicit_param_group_settings,
    _resolve_resumed_param_group_settings,
    get_param_dict,
    regroup_unmerged_optimizer_state,
    regroup_unmerged_scheduler_kwargs,
)
from rfdetr.utilities.logger import get_logger

if TYPE_CHECKING:
    from rfdetr.models.lwdetr import LWDETR


logger = get_logger()


def _refuse_narrow_stem_checkpoint(state_dict: dict[str, Any], num_channels: int) -> None:
    """Refuse a checkpoint whose stem is 3 channels wide when the model's stem is not.

    A Lightning checkpoint written by a ``num_channels != 3`` run before the stem was widened for training holds a
    3-channel stem, which cannot load into the widened one.

    Args:
        state_dict: Checkpoint weights.
        num_channels: Number of input channels the model is configured with.

    Raises:
        ValueError: If the checkpoint's stem is 3 channels wide and ``num_channels`` is not 3.

    Examples:
        >>> _refuse_narrow_stem_checkpoint({}, 4)
        >>> _refuse_narrow_stem_checkpoint({}, 3)
    """
    if num_channels == 3:
        return
    stem = next((value for key, value in state_dict.items() if key.endswith(_STEM_KEY_SUFFIX)), None)
    if stem is not None and stem.shape[1] == 3:
        raise ValueError(
            f"Cannot resume this checkpoint: its input stem has 3 channels but this model is configured with "
            f"num_channels={num_channels}. Checkpoints written by a num_channels={num_channels} run before the "
            f"stem was widened for training are in this state. Start a fresh run with "
            f"pretrain_weights=<this checkpoint> instead, which adapts the 3-channel stem to "
            f"num_channels={num_channels} after loading."
        )


def _match_compiled_keys(state_dict: dict[str, Any], model_prefix: str, compiled: bool) -> None:
    """Give the model's keys the layout of the live model: under ``_orig_mod.`` when it is compiled, else without it.

    Args:
        state_dict: State dict whose model keys are renamed in-place. Keys outside ``model_prefix`` and keys that
            already have the live layout are left alone.
        model_prefix: Prefix the model's keys carry in ``state_dict``, such as ``"model."``.
        compiled: Whether the live model is wrapped by ``torch.compile``.

    Examples:
        >>> state = {"model._orig_mod.weight": 1, "n_averaged": 2}
        >>> _match_compiled_keys(state, "model.", compiled=False)
        >>> state
        {'n_averaged': 2, 'model.weight': 1}
        >>> _match_compiled_keys(state, "model.", compiled=True)
        >>> state
        {'n_averaged': 2, 'model._orig_mod.weight': 1}
    """
    live_prefix = f"{model_prefix}_orig_mod." if compiled else model_prefix
    for key in list(state_dict):
        if not key.startswith(model_prefix):
            continue
        live_key = live_prefix + key.removeprefix(model_prefix).removeprefix("_orig_mod.")
        if live_key != key:
            state_dict[live_key] = state_dict.pop(key)


class _OptimStateMixin(LightningModule):
    """Optimizer-state methods of :class:`~rfdetr.training.module_model.RFDETRModelModule`."""

    _managed_epoch_steps: int | None = None
    _restored_scheduler_state = False
    _provisional_warmup_loader = False
    _restore_train_loader_cursor = False

    if TYPE_CHECKING:
        model_config: ModelConfig
        train_config: TrainConfig
        model: LWDETR
        _accumulated_box_normalizer: Tensor | None
        _configured_param_group_settings: list[tuple[float, float | None]]
        _lr_scheduler_interval: str
        _lr_scheduler_monitor: str | None
        _manual_clip_hook_fired: bool
        _manual_clip_hook_warned: bool
        _reapplied_param_group_settings: list[str]
        _resized_pe_parameters: list[torch.nn.Parameter]
        _restarts_groups_without_base: bool
        _use_manual_optimization: bool

        @property
        def _use_fused_adamw_ema(self) -> bool: ...

    def _reapply_configured_param_group_settings(self) -> None:
        """Give the optimizer restored from a checkpoint the learning rates and weight decay this run configured.

        ``trainer.fit(ckpt_path=...)`` restores them from the checkpoint after :meth:`configure_optimizers` built them
        from ``train_config``, which used to drop a changed ``lr`` without a word (#1613). Only the groups that a
        setting passed explicitly feeds change: the rest keep what the checkpoint's optimizer holds, which the ``args``
        a resume hit by #1613 recorded may not match. Momentum and the schedule's progress carry over; see
        :func:`~rfdetr.training.param_groups._apply_configured_param_group_settings`.
        """
        optimizer = self.optimizers(use_pl_optimizer=False)
        if not isinstance(optimizer, torch.optim.Optimizer) or len(self._configured_param_group_settings) != len(
            optimizer.param_groups
        ):
            # A configure_optimizers of its own (a subclass, LightningCLI's --optimizer) recorded nothing to compare,
            # and may return several optimizers.
            if self.global_rank == 0:
                logger.warning(
                    "configure_optimizers was replaced (or the optimizer is not a torch.optim.Optimizer), so the "
                    "resumed optimizer keeps the learning rates and weight decay it saved instead of the ones set for "
                    "this run."
                )
            return
        configured = _configured_settings_fed_by(
            self._reapplied_param_group_settings,
            self._configured_param_group_settings,
            optimizer,
            _namespace_from_configs(self.model_config, self.train_config),
            lambda namespace: get_param_dict(namespace, getattr(self.model, "_orig_mod", self.model)),
        )
        if not any(setting is not None for pair in configured for setting in pair):
            # No trainable parameter takes these settings (a frozen encoder drops the encoder's), or the optimizer
            # holds parameters other than the model's own (FSDP and DeepSpeed flatten them), so no group could be
            # matched with what a setting feeds, and the resumed values would pass unchanged.
            if self.global_rank == 0:
                logger.warning(
                    "No parameter group of the resumed optimizer is fed by %s (no trainable parameter takes it, or the "
                    "strategy replaced the model's parameters, as FSDP and DeepSpeed do), so it keeps the learning "
                    "rates and weight decay it saved instead of the ones set for this run.",
                    ", ".join(self._reapplied_param_group_settings),
                )
            return
        changed = _apply_configured_param_group_settings(
            optimizer,
            self._current_lr_scheduler(),
            configured,
            restart_without_base=self._restarts_groups_without_base,
        )
        if changed and self.global_rank == 0:
            logger.info(
                "Gave the learning rate and weight decay set for this run to %d resumed parameter group(s).", changed
            )

    def _scale_loss_for_accumulation(
        self,
        raw_loss: Tensor,
        normalizer: Tensor,
    ) -> Tensor:
        """Scale the current numerator loss by the accumulated box denominator.

        Args:
            raw_loss: Current microbatch weighted loss numerator.
            normalizer: Current microbatch box denominator.

        Returns:
            Loss scalar to pass to ``manual_backward``.
        """
        normalizer = normalizer.detach()
        previous_normalizer = self._accumulated_box_normalizer
        accumulated_normalizer = normalizer if previous_normalizer is None else previous_normalizer + normalizer
        if previous_normalizer is not None:
            self._rescale_accumulated_gradients(previous_normalizer / accumulated_normalizer)
        self._accumulated_box_normalizer = accumulated_normalizer.detach()
        return raw_loss / accumulated_normalizer

    def _rescale_accumulated_gradients(self, scale: Tensor) -> None:
        """Rescale gradients already accumulated in the current optimizer window.

        Args:
            scale: Multiplicative factor that converts previous gradients from the old denominator to the new one.
        """
        for parameter in self.parameters():
            if parameter.grad is not None:
                parameter.grad.mul_(scale.to(device=parameter.grad.device, dtype=parameter.grad.dtype))

    def _should_step_optimizer(self, batch_idx: int) -> bool:
        """Return whether the current batch closes an optimizer accumulation window.

        The optimizer steps when either:

        - The current batch closes a complete ``grad_accum_steps`` window
          (``(batch_idx + 1) % grad_accum_steps == 0``), or
        - This is the final batch of the epoch and a partial accumulation window
          is still open, so the trailing microbatches are not silently dropped.

        Lightning's ``Trainer.num_training_batches`` may be reported as ``float('inf')``
        for iterable / streaming datasets where the epoch length is unknown. In that case
        only the modulo path can ever close the window — the final-batch fallback is
        skipped because ``batch_idx + 1`` can never reach infinity.

        Args:
            batch_idx: Batch index within the epoch.

        Returns:
            ``True`` when the optimizer should step after this batch.
        """
        accum_steps = max(1, int(self.train_config.grad_accum_steps))
        if (batch_idx + 1) % accum_steps == 0:
            return True
        num_training_batches = getattr(self.trainer, "num_training_batches", None)
        return (
            isinstance(num_training_batches, (int, float))
            and math.isfinite(num_training_batches)
            and batch_idx + 1 >= num_training_batches
        )

    def _optimizer_steps_per_epoch(self) -> int | None:
        """Count whole and partial accumulation windows once Lightning knows the epoch length."""
        batches_per_epoch = getattr(self.trainer, "num_training_batches", None)
        if not isinstance(batches_per_epoch, (int, float)) or not math.isfinite(batches_per_epoch):
            return None
        accum_steps = (
            self.train_config.grad_accum_steps
            if self._use_manual_optimization
            else self.trainer.accumulate_grad_batches
        )
        return math.ceil(batches_per_epoch / max(1, int(accum_steps)))

    def _schedule_step_counts(self, *, require_horizon: bool) -> tuple[int, int]:
        """Return the fit's optimizer step budget and the independent length of a full epoch."""
        if self.trainer.limit_train_batches == 0:
            return 0, 0
        estimate = self.trainer.estimated_stepping_batches
        bounded = math.isfinite(estimate) and estimate >= 0
        if require_horizon and not bounded:
            raise ValueError(
                f"The {self.train_config.lr_scheduler!r} learning-rate schedule needs a finite number of optimizer "
                "steps. Set max_steps, or use a sized training dataloader with finite max_epochs."
            )
        total_steps = int(estimate) if bounded else 0
        steps_per_epoch = self._optimizer_steps_per_epoch()
        if steps_per_epoch is None:
            return total_steps, max(1, total_steps // self.train_config.epochs)
        max_epochs = getattr(self.trainer, "max_epochs", None)
        if self._use_manual_optimization and bounded and isinstance(max_epochs, int) and max_epochs >= 0:
            # Lightning counts microbatches in manual mode. max_steps already counts optimizer updates.
            total_steps = steps_per_epoch * max_epochs
            if self.trainer.max_steps >= 0:
                total_steps = min(total_steps, self.trainer.max_steps)
        return total_steps, steps_per_epoch

    def _initialize_managed_epoch_length(self) -> None:
        """Finalize late epoch sizing without advancing a scheduler or overwriting restored rates."""
        self._provisional_warmup_loader = False
        self._restore_train_loader_cursor = False
        restored = self._restored_scheduler_state
        self._restored_scheduler_state = False
        if self._managed_epoch_steps is None:
            return
        steps_per_epoch = self._optimizer_steps_per_epoch()
        if steps_per_epoch is None or steps_per_epoch == self._managed_epoch_steps:
            return
        self._managed_epoch_steps = steps_per_epoch
        if restored:
            return
        scheduler = self._current_lr_scheduler()
        if not isinstance(scheduler, LambdaLR):
            return
        # LambdaLR computes its first rate during construction, before the loader is available in an unlimited fit.
        with torch.no_grad():
            for group, base_lr, multiplier in zip(
                scheduler.optimizer.param_groups, scheduler.base_lrs, scheduler.lr_lambdas, strict=True
            ):
                lr = base_lr * multiplier(scheduler.last_epoch)
                if isinstance(group["lr"], Tensor):
                    group["lr"].fill_(lr)
                else:
                    group["lr"] = lr
        scheduler._last_lr = [
            group["lr"].clone() if isinstance(group["lr"], Tensor) else group["lr"]
            for group in scheduler.optimizer.param_groups
        ]

    def _discard_provisional_warmup_loader(self) -> None:
        """Let Lightning rebuild its cached loader when a saved loader cursor must be applied."""
        if self._provisional_warmup_loader and self._restore_train_loader_cursor:
            fit_loop = self.trainer.fit_loop
            fit_loop.teardown()
            fit_loop._combined_loader = None
            self._provisional_warmup_loader = False

    def _explicit_step_warmup(self) -> int:
        """Count warmup steps before constructing the explicit scheduler's SequentialLR."""
        warmup_epochs = self.train_config.warmup_epochs
        if not warmup_epochs or self.trainer.limit_train_batches == 0:
            return 0
        if getattr(self.trainer, "max_epochs", None) == -1 and self.trainer.train_dataloader is None:
            # SequentialLR needs its milestone before checkpoint state can load. A loader built for sizing
            # must be discarded on a stateful resume so Lightning's normal setup applies the saved cursor.
            self.trainer.fit_loop.setup_data()
            self._provisional_warmup_loader = True
        _, steps_per_epoch = self._schedule_step_counts(require_horizon=False)
        self._discard_provisional_warmup_loader()
        return int(steps_per_epoch * warmup_epochs)

    def _log_learning_rates(self, optimizer: torch.optim.Optimizer | LightningOptimizer) -> None:
        """Log the learning-rate range used by an optimizer update.

        Args:
            optimizer: Optimizer about to update model parameters.
        """
        group_lrs = [param_group["lr"] for param_group in optimizer.param_groups if "lr" in param_group]
        if not group_lrs:
            return
        self.log("train/lr", group_lrs[0], prog_bar=True, on_step=True, on_epoch=False)
        self.log("train/lr_min", min(group_lrs), prog_bar=False, on_step=True, on_epoch=False)
        self.log("train/lr_max", max(group_lrs), prog_bar=False, on_step=True, on_epoch=False)

    def _step_optimizer(self, optimizer: torch.optim.Optimizer | LightningOptimizer) -> None:
        """Step optimizer and scheduler, then reset accumulation state.

        Gradient clipping is not done here: ``LightningOptimizer.step()`` reaches the precision plugin, which unscales
        GradScaler-scaled gradients and then calls :meth:`on_before_optimizer_step`, where clipping happens.

        That chain depends on ``optimizer.step()`` actually invoking the closure Lightning wraps around it: a
        third-party optimizer whose ``step(closure=...)`` accepts but never calls the closure would silently skip
        :meth:`on_before_optimizer_step` and therefore clipping, on the fp32/bf16-mixed path (fp16 with a
        ``GradScaler`` calls the closure itself, so it is immune). ``_manual_clip_hook_fired`` is cleared here, set by
        :meth:`_clip_manual_optimization_gradients` if the hook does run, and checked right after ``step()`` returns
        so a silent skip surfaces as a one-time warning instead of a silently-unclipped run.

        Args:
            optimizer: Optimizer returned by Lightning.
        """
        self._manual_clip_hook_fired = False
        optimizer.step()
        if (
            not self._manual_clip_hook_fired
            and not self._manual_clip_hook_warned
            and self.train_config.clip_max_norm > 0
        ):
            self._manual_clip_hook_warned = True
            logger.warning(
                "Gradient clipping hook (on_before_optimizer_step) did not run during this optimizer step; "
                "clip_max_norm=%s was not applied. The configured optimizer's step(closure=...) may not invoke "
                "the closure Lightning provides, which this manual-optimization (keypoint) path relies on to "
                "clip gradients. This warning fires once per run.",
                self.train_config.clip_max_norm,
            )
        optimizer.zero_grad()
        self._step_lr_scheduler()
        self._accumulated_box_normalizer = None

    def _clip_manual_optimization_gradients(self, optimizer: torch.optim.Optimizer) -> None:
        """Clip gradients for the manual-optimization (keypoint) path.

        ``TrainConfig.clip_max_norm`` is the value applied. Lightning's own configuration validator aborts at
        ``fit()`` for any positive trainer-level ``gradient_clip_val`` under manual optimization, so only ``0``
        (disable clipping) ever reaches this method through the trainer; a numeric override never does. Must only
        run once gradients are unscaled, i.e. from :meth:`on_before_optimizer_step`.

        Reaching this method at all — regardless of whether ``gradient_clip_val`` ends up positive — is the proof
        that :meth:`on_before_optimizer_step` fired for this optimizer step, so ``_manual_clip_hook_fired`` is set
        unconditionally; see :meth:`_step_optimizer`.

        Args:
            optimizer: Optimizer about to update model parameters.
        """
        self._manual_clip_hook_fired = True
        trainer_gradient_clip_val = getattr(self.trainer, "gradient_clip_val", None)
        if trainer_gradient_clip_val is None:
            gradient_clip_val = self.train_config.clip_max_norm
        elif isinstance(trainer_gradient_clip_val, (int, float)):
            gradient_clip_val = trainer_gradient_clip_val
        else:
            gradient_clip_val = None
        gradient_clip_algorithm = getattr(self.trainer, "gradient_clip_algorithm", None)
        if not isinstance(gradient_clip_algorithm, str):
            gradient_clip_algorithm = None
        if gradient_clip_val is not None and gradient_clip_val > 0:
            self.configure_gradient_clipping(
                optimizer,
                gradient_clip_val=gradient_clip_val,
                gradient_clip_algorithm=gradient_clip_algorithm,
            )

    def _current_lr_scheduler(self) -> LRScheduler | ReduceLROnPlateau | None:
        """Return the single configured LR scheduler, or ``None`` when none is available.

        Returns:
            The scheduler object (unwrapping Lightning's single-element list), or ``None`` when no
            scheduler is configured yet or Lightning is between fit stages.
        """
        try:
            scheduler = self.lr_schedulers()
        except (AttributeError, RuntimeError):
            return None
        if isinstance(scheduler, list):
            return scheduler[0] if scheduler else None
        return scheduler

    def _step_lr_scheduler(self) -> None:
        """Step step-interval schedulers once per optimizer step (manual-optimization path).

        Epoch-interval schedulers and metric-driven ``ReduceLROnPlateau`` are stepped at epoch boundaries by
        ``on_train_epoch_end`` / ``on_validation_epoch_end`` instead, so they are skipped here.
        """
        if self._lr_scheduler_interval != "step":
            return
        scheduler = self._current_lr_scheduler()
        if scheduler is None or isinstance(scheduler, ReduceLROnPlateau):
            return
        scheduler.step()

    def on_before_optimizer_step(self, optimizer: torch.optim.Optimizer) -> None:
        """Log rates and, under manual optimization, clip gradients before each optimizer step.

        Lightning invokes this hook for both automatic-optimization and
        manual-optimization (keypoint) training paths, so it is the sole
        emission site for learning-rate logging on either path. In the keypoint
        path, XLA included, Lightning callback hooks run before this module hook
        clips gradients, so callbacks observe the unclipped gradients as they do
        on the automatic-optimization path.

        Lightning's precision plugins call this hook after the backward closure. ``MixedPrecision`` with a GradScaler
        (fp16) calls it right after ``scaler.unscale_()``; XLA calls it after reducing gradients across devices and
        does not rely on GradScaler. The manual path therefore clips true gradients, including reduced XLA gradients.
        Clipping before ``optimizer.step()`` would clip scaled fp16 gradients and the optimizer would receive
        ``clip_max_norm / scale``. The automatic path is clipped by Lightning after this hook returns.

        Args:
            optimizer: Optimizer about to update model parameters.
        """
        self._log_learning_rates(optimizer)
        if not self.automatic_optimization:
            self._clip_manual_optimization_gradients(optimizer)

    @property
    def _fused_adamw_env_eligible(self) -> bool:
        """Return whether the runtime would enable fused AdamW, ignoring optimizer choice.

        Captures only the hardware/precision preconditions (BF16 on CUDA), so the
        custom-optimizer path can tell whether a dropped ``fused_optimizer=True``
        would actually have mattered.

        Invariant: this precision gate is what makes the unscale-free ``clip_grad_norm_`` call in
        :meth:`configure_gradient_clipping`'s fused branch correct — BF16 never runs through a ``GradScaler``, so
        the gradients ``_use_fused_optimizer`` gates behind this check are never scaled in the first place.

        Returns:
            ``True`` when fused AdamW is requested and the runtime supports it.
        """
        return (
            self.model_config.fused_optimizer
            and torch.cuda.is_available()
            and torch.cuda.is_bf16_supported()
            and str(self.trainer.precision) in {"bf16-mixed", "bf16", "bf16-true", "transformer-engine"}
        )

    @property
    def _use_fused_optimizer(self) -> bool:
        """Return whether fused AdamW should be used for the current training configuration.

        Fused AdamW is only safe when the trainer's actual precision is a BF16 variant.  Checking GPU capability alone
        (``is_bf16_supported()``) is
        insufficient: on Ampere+ hardware that flag is always ``True`` even when
        the trainer is configured for ``32-true``, which causes a ``params, grads, exp_avgs, and exp_avg_sqs must have
        same dtype, device, and layout`` crash in DDP because gradient bucket views have non-matching strides in FP32.
        It additionally requires the built-in ``optimizer="adamw"`` selection: fused state normalization and gradient
        clipping are AdamW-specific and must not fire for custom optimizers.

        Returns:
            ``True`` when fused AdamW is requested, safe, and the built-in AdamW optimizer is selected.

        Examples:
            >>> from unittest.mock import patch
            >>> from rfdetr.training.module_model import RFDETRModelModule
            >>> module = RFDETRModelModule.__new__(RFDETRModelModule)
            >>> module.model_config = type("Cfg", (), {"fused_optimizer": True})()
            >>> with patch("torch.cuda.is_available", return_value=False):
            ...     module._use_fused_optimizer
            False
        """
        if not self._fused_adamw_env_eligible:
            return False
        return _is_builtin_fused_adamw(self.train_config.optimizer)

    def configure_optimizers(self) -> OptimizerLRSchedulerConfig:
        """Build the configured optimizer with layer-wise LR decay and scheduler.

        Uses ``trainer.estimated_stepping_batches`` for total step count so cosine annealing covers the full training
        run regardless of dataset size or accumulation settings.
        ``optimizer="adamw"`` keeps RF-DETR's fused torch AdamW path;
        other names can be loaded from ``pytorch-optimizer``.

        Returns:
            PTL optimizer config dict with the optimizer and the learning-rate scheduler. The managed ``"step"`` and
            ``"cosine"`` schedulers step every optimizer step, another scheduler steps at ``lr_scheduler_interval``,
            and ``ReduceLROnPlateau`` steps every epoch on ``lr_scheduler_monitor``, which must be logged every
            epoch (keypoint models step it only after validated epochs).

        Raises:
            ValueError: If ``lr_scheduler`` is a managed preset and neither the length of the train dataloader nor
                ``Trainer.max_steps`` bounds the run.
        """
        tc = self.train_config
        ns = _namespace_from_configs(self.model_config, tc)

        # Unwrap torch.compile's OptimizedModule so get_param_dict sees the
        # original module's named_parameters() — compiled wrapper can cause
        # name-prefix mismatches that put the same tensor in multiple groups.
        model_for_params = getattr(self.model, "_orig_mod", self.model)
        param_dicts = get_param_dict(ns, model_for_params)

        optimizer_cfg = tc.optimizer
        optimizer: torch.optim.Optimizer
        if _is_builtin_fused_adamw(optimizer_cfg):
            # Built-in managed AdamW path.
            try:
                if self._use_fused_adamw_ema:
                    optimizer = FusedAdamWEMA(
                        param_dicts,
                        named_parameters=dict(model_for_params.named_parameters()),
                        model_buffers=dict(model_for_params.named_buffers()),
                        max_grad_norm=tc.clip_max_norm,
                        ema_decay=tc.ema_decay,
                        ema_tau=tc.ema_tau,
                        lr=tc.lr,
                        weight_decay=tc.weight_decay,
                        **tc.optimizer_kwargs,
                    )
                    logger.info(
                        "Combined Triton training update enabled (global-norm clipping + AdamW + EMA); "
                        "unsupported layouts fall back to clipped, non-fused AdamW for that step."
                    )
                else:
                    optimizer = torch.optim.AdamW(
                        param_dicts,
                        lr=tc.lr,
                        weight_decay=tc.weight_decay,
                        fused=self._use_fused_optimizer,
                        **tc.optimizer_kwargs,
                    )
            except TypeError as exc:
                raise TypeError(
                    f"Failed to initialize optimizer 'adamw': {exc}. "
                    "Check optimizer_kwargs for arguments supported by torch.optim.AdamW."
                ) from exc
        else:
            if self._fused_adamw_env_eligible:
                logger.warning(_FUSED_IGNORED_MSG, optimizer_cfg)
            if not isinstance(optimizer_cfg, str):
                # Explicit callable / functools.partial: called with param groups only.
                callable_name = getattr(optimizer_cfg, "__qualname__", None) or repr(optimizer_cfg)
                optimizer = _instantiate_explicit_optimizer(optimizer_cfg, callable_name, param_dicts, {})
            elif _is_managed_optimizer_name(optimizer_cfg):
                # Managed native torch.optim short name (lr + signature-aware weight_decay injected).
                native_class: _OptimizerFactory = _resolve_native_optimizer(optimizer_cfg)
                optimizer = _instantiate_optimizer(native_class, optimizer_cfg, param_dicts, tc)
            else:
                # Explicit dotted import path: constructed from optimizer_kwargs only.
                optimizer_class = _import_optimizer_class(optimizer_cfg)
                optimizer = _instantiate_explicit_optimizer(
                    optimizer_class, optimizer_cfg, param_dicts, tc.optimizer_kwargs
                )

        self._managed_epoch_steps = None
        scheduler_cfg = tc.lr_scheduler
        scheduler: LRScheduler | ReduceLROnPlateau
        interval = "step"
        monitor: str | None = None
        if _is_managed_scheduler_name(scheduler_cfg):
            total_steps, steps_per_epoch = self._schedule_step_counts(require_horizon=True)
            if getattr(self.trainer, "max_epochs", None) == -1 and total_steps:
                # Let Lightning restore the fit loop before it initializes a stateful training loader.
                self._managed_epoch_steps = steps_per_epoch
            scheduler = _build_managed_scheduler(
                optimizer, tc, total_steps, lambda: self._managed_epoch_steps or steps_per_epoch
            )
        else:
            if not isinstance(scheduler_cfg, str):
                # Explicit callable / functools.partial: built from the optimizer only (kwargs baked in).
                scheduler_name = getattr(scheduler_cfg, "__qualname__", None) or repr(scheduler_cfg)
                scheduler = _instantiate_explicit_scheduler(scheduler_cfg, scheduler_name, optimizer, {})
            else:
                # Explicit dotted import path: constructed from lr_scheduler_kwargs only.
                scheduler_class = _import_scheduler_class(scheduler_cfg)
                scheduler_kwargs = tc.lr_scheduler_kwargs
                # Only a per-parameter lr_lambda list needs the legacy unmerged groups;
                # regroup_unmerged_scheduler_kwargs returns its input untouched otherwise, so
                # skip rebuilding the (discarded) unmerged layout for every other scheduler.
                if isinstance(scheduler_kwargs.get("lr_lambda"), list):
                    scheduler_kwargs = regroup_unmerged_scheduler_kwargs(
                        scheduler_kwargs,
                        _build_param_dicts(ns, model_for_params),
                    )
                scheduler = _instantiate_explicit_scheduler(scheduler_class, scheduler_cfg, optimizer, scheduler_kwargs)
            interval = tc.lr_scheduler_interval
            if isinstance(scheduler, ReduceLROnPlateau):
                monitor = tc.lr_scheduler_monitor
                if monitor == "val/loss" and tc.compute_val_loss is False:
                    raise ValueError(
                        "compute_val_loss=False is incompatible with ReduceLROnPlateau monitoring 'val/loss'. "
                        "Set compute_val_loss=True or 'auto', or select a metric that is produced."
                    )
                # The monitored metric (e.g. val/loss) is only available per epoch, so plateau always steps
                # on the epoch boundary regardless of the configured interval.
                interval = "epoch"
                if tc.warmup_epochs > 0:
                    logger.warning(
                        "warmup_epochs=%s is ignored for ReduceLROnPlateau; a metric-driven scheduler cannot "
                        "be composed with a linear warmup ramp.",
                        tc.warmup_epochs,
                    )
            else:
                # Auto-wrap explicit schedulers with a linear warmup ramp. The wrap is stepped at the same cadence as
                # the scheduler, so size it in the scheduler's own units: optimizer steps for "step", epochs for "epoch"
                # (otherwise a step-sized ramp stepped once per epoch would stretch across the whole run).
                if interval == "step":
                    warmup_units = self._explicit_step_warmup()
                else:
                    # Epoch cadence: the ramp is stepped once per epoch. ceil keeps a fractional warmup_epochs from
                    # truncating to zero (a silently dropped warmup). A single-epoch ramp has start_factor == 1.0,
                    # i.e. a flat no-op that looks like warmup but isn't, so a gradual epoch-granular warmup needs
                    # >= 2 epochs; warn and skip rather than emit a degenerate ramp.
                    warmup_units = math.ceil(tc.warmup_epochs)
                    if tc.warmup_epochs > 0 and warmup_units < 2:
                        logger.warning(
                            "warmup_epochs=%s with lr_scheduler_interval='epoch' cannot form a gradual warmup ramp "
                            "(epoch-granular warmup needs >= 2 epochs); skipping warmup. Use "
                            "lr_scheduler_interval='step' for sub-epoch warmup, or set warmup_epochs >= 2.",
                            tc.warmup_epochs,
                        )
                        warmup_units = 0
                if warmup_units > 0:
                    scheduler = _wrap_with_warmup(scheduler, optimizer, warmup_units)

        self._lr_scheduler_interval = interval
        self._lr_scheduler_monitor = monitor
        # Every LRScheduler records each group's base as initial_lr; ReduceLROnPlateau does not, and a resumed run
        # needs it to carry the plateau's reductions over to a changed lr.
        for group in optimizer.param_groups:
            group.setdefault("initial_lr", group["lr"])
        self._configured_param_group_settings = [
            (group["initial_lr"], group.get("weight_decay")) for group in optimizer.param_groups
        ]

        lr_scheduler_config: LRSchedulerConfigType = {"scheduler": scheduler, "interval": interval}
        if monitor is not None:
            lr_scheduler_config["monitor"] = monitor
        return {
            "optimizer": optimizer,
            "lr_scheduler": lr_scheduler_config,
        }

    def configure_gradient_clipping(
        self,
        optimizer: torch.optim.Optimizer | LightningOptimizer,
        gradient_clip_val: float | None = None,
        gradient_clip_algorithm: str | None = None,
    ) -> None:
        """Override PTL's documented clipping hook to support fused AdamW.

        ``LightningModule.clip_gradients`` is explicitly documented as "do not override this method"; PTL calls
        this hook instead (from the automatic-optimization closure and, on the manual path, from
        :meth:`_clip_manual_optimization_gradients`). PTL's AMP precision plugin refuses to clip gradients when the
        optimizer declares it handles unscaling internally (fused=True). When fused is active we are on BF16 (no
        GradScaler) so clipping the gradients as they are, by norm or by value, is correct. For the non-fused path
        (FP16 + GradScaler or FP32) we delegate to :meth:`clip_gradients`, the un-overridden base implementation, which
        clips the gradients as they are and does not unscale them. Under FP16 it must therefore only run after
        ``GradScaler.unscale_()``: Lightning's own clipping on the automatic path, or :meth:`on_before_optimizer_step`
        on the manual path.

        Canonical clipped-parameter set: the non-fused path clips ``optimizer.param_groups`` (via the base
        ``clip_gradients``); the fused (non-EMA) branch below reads ``param_groups`` off the raw optimizer rather
        than ``self.parameters()``, so both paths agree on which parameters the norm covers. The fused+EMA branch
        delegates the norm to the fused kernel via ``set_max_grad_norm``, which tracks its own parameter set
        internally — that branch's canonical set is whatever the kernel was constructed with, not
        ``self.parameters()`` or ``optimizer.param_groups``. The kernel cannot clip by value, so value clipping turns
        its norm limit off and runs on ``optimizer.param_groups`` like the fused (non-EMA) branch.

        Args:
            optimizer: The current optimizer.
            gradient_clip_val: Maximum gradient norm, or maximum absolute gradient value when clipping by value.
            gradient_clip_algorithm: ``"value"`` to clip each gradient element, ``"norm"`` or ``None`` to clip the
                global norm.
        """
        clips_by_value = gradient_clip_algorithm == "value"
        raw_optimizer = getattr(optimizer, "optimizer", optimizer)
        if self._use_fused_adamw_ema:
            set_max_grad_norm = getattr(raw_optimizer, "set_max_grad_norm", None)
            # The answer can change after the optimizer was built (an accumulation scheduler or a late hook rules
            # capture out); an optimizer that cannot clip for itself is clipped below.
            if callable(set_max_grad_norm):
                set_max_grad_norm(None if clips_by_value else gradient_clip_val)
                if not clips_by_value:
                    return
        if self._use_fused_optimizer:
            if gradient_clip_val and gradient_clip_val > 0:
                fused_params = [param for group in raw_optimizer.param_groups for param in group["params"]]
                if clips_by_value:
                    if any(param.grad is not None for param in fused_params):
                        torch.nn.utils.clip_grad_value_(fused_params, gradient_clip_val)
                else:
                    torch.nn.utils.clip_grad_norm_(fused_params, gradient_clip_val)
        else:
            # PTL's own type stub only declares Optimizer here, but LightningOptimizer dynamically
            # multiply-inherits from the wrapped optimizer's class, so it satisfies this at runtime too.
            self.clip_gradients(
                optimizer,  # type: ignore[arg-type]
                gradient_clip_val=gradient_clip_val,
                gradient_clip_algorithm=gradient_clip_algorithm,
            )

    @staticmethod
    def _normalize_optimizer_state(optimizer: torch.optim.Optimizer) -> int:
        """Cast restored floating-point optimizer state tensors to match live parameters.

        Args:
            optimizer: AdamW optimizer whose state may have been rehydrated with a mismatched dtype or layout.

        Returns:
            Number of state tensors that were reallocated to match the current parameter layout.
        """
        normalized = 0
        for group in optimizer.param_groups:
            for param in group["params"]:
                state = optimizer.state.get(param)
                if not state:
                    continue
                for key, value in list(state.items()):
                    if not isinstance(value, torch.Tensor) or not value.is_floating_point():
                        continue
                    if value.shape != param.shape:
                        continue
                    if value.device == param.device and value.dtype == param.dtype and value.stride() == param.stride():
                        continue
                    restored = torch.empty_like(param)
                    restored.copy_(value.to(device=param.device, dtype=param.dtype))
                    state[key] = restored
                    normalized += 1
        return normalized

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Describe the model in every Lightning checkpoint the way the best ``.pth`` files do.

        Lightning calls this hook for each ``.ckpt`` a ``Trainer`` writes for this module, such as ``last.ckpt`` and
        ``checkpoint_<epoch>.ckpt`` during training. Without it they hold weights and optimizer state but no ``args``,
        ``model_name`` or ``model_config``, and :meth:`rfdetr.detr.RFDETR.from_checkpoint` cannot rebuild the model they
        hold (#1552). The keys and values are exactly the ones
        :class:`~rfdetr.training.callbacks.best_model.BestModelCallback` writes into its ``.pth`` files: both go
        through :meth:`~rfdetr.training.callbacks.best_model.BestModelCallback._model_description`, which also stores
        a config value a weights-only ``torch.load`` cannot read as its ``repr`` so that
        ``Trainer.fit(ckpt_path=...)`` can still resume from the file.

        A ``*DeprecatedConfig`` is named rather than refused here, unlike in the callback's own ``.pth`` files:
        ``RFDETRLargeDeprecated`` is supported until 2.0 and :meth:`rfdetr.detr.RFDETR.from_checkpoint` resolves that
        name, so refusing it would leave a plain ``Trainer`` unable to write any checkpoint for a still-supported
        model rather than one unable to describe it.

        Args:
            checkpoint: Checkpoint dict Lightning is about to save (mutated in-place).
        """
        # Sync the saved config from the weights this file stores. torch.compile nests them one level deeper.
        model_state_dict = {
            key.removeprefix("model.").removeprefix("_orig_mod."): value
            for key, value in checkpoint["state_dict"].items()
            if key.startswith("model.")
        }
        args_dict, model_name, model_config_dict = BestModelCallback._resolve_model_description(
            self.trainer, self, model_state_dict, allow_deprecated=True
        )
        checkpoint.update(BestModelCallback._model_description(args_dict, model_name, model_config_dict))

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Auto-detect legacy formats and reconcile PE shapes at checkpoint load time.

        PTL calls this hook before applying ``checkpoint["state_dict"]`` to the module.  Six normalisation steps are
        applied in order:

        1. **Raw legacy format** — a checkpoint dict with ``"model"`` and no ``"state_dict"``.  The state dict is
           rewritten in-place with the ``"model."`` prefix so PTL can apply it normally.  This does not make a
           pre-Lightning ``*.pth`` file resumable: with ``ckpt_path=``, Lightning raises ``KeyError`` before this hook
           on a file without ``"pytorch-lightning_version"``, and ``fit`` also needs ``"optimizer_states"`` and
           ``"lr_schedulers"``. Convert the file first or pass it as ``pretrain_weights``.

        2. **Compiled-model keys** — ``torch.compile`` nests every model key under ``_orig_mod.``. The live and EMA
           weights take the layout of this module's model, so a run may resume with ``compile`` changed. Without it
           no weight would match, and ``strict_loading`` being disabled would hide that.

        3. **Positional-embedding interpolation** — when the checkpoint was
           saved at a different image resolution than the current model, the DINOv2 ``position_embeddings`` tensor shape
           will mismatch. :func:`~rfdetr.models.weights.interpolate_position_embeddings` is called to bicubic-resize the
           PE to ``model_config.positional_encoding_size`` before PTL applies the state dict.  Regression fix for
           :issue:`998`. The EMA weights the checkpoint carries (the EMA callback's state and
           ``"legacy_ema_state_dict"``) are resized the same way. The saved optimizer state of embeddings that were
           resized is dropped, so they restart from fresh optimizer state; see
           :meth:`_reset_resized_pe_optimizer_state`.

        4. **FP8 extra-state removal** — under Transformer Engine (``amp_dtype="fp8"``), the live module's
           ``state_dict()`` carries ``_extra_state`` entries recording FP8 scaling history. Since ``strict_loading``
           is disabled on this module, ``load_state_dict()`` tolerates a missing or unexpected key afterward, but
           that does not stop it from calling ``set_extra_state()`` for any such key present in both the checkpoint
           and the module —
           and Transformer Engine intentionally rejects pickle-deserialised extra state. The entries are removed from
           ``checkpoint["state_dict"]`` here so the full-checkpoint resume path (``Trainer(ckpt_path=...)``) cannot
           abort on them, mirroring :meth:`~rfdetr.training.callbacks.ema.RFDETREMACallback._without_extra_state`.

        5. **Converted format** — older files from :func:`~rfdetr.training.checkpoint.convert_legacy_checkpoint`
           receive the empty optimizer and scheduler lists required by ``fit``. Any ``"legacy_ema_state_dict"`` is
           stashed on ``self._pending_legacy_ema_state`` for restoration by
           :class:`~rfdetr.training.callbacks.ema.RFDETREMACallback`.

        6. **Optimizer fused eligibility** — built-in AdamW parameter groups are reset to the live runtime's fused
           eligibility before PyTorch loads saved group options. A combined-route checkpoint records ``fused=True``;
           the destination's FP32 DDP route must keep ``fused=False``.

        A checkpoint carrying optimizer state also orders the run's learning-rate and weight-decay settings as defaults,
        then the checkpoint, then ``train_config``'s explicit values; see :meth:`_adopt_resumed_param_group_settings`.

        A checkpoint with a 3-channel stem is refused with a ``ValueError`` when ``num_channels`` is not 3, before
        PTL would fail on the size mismatch.

        Note:
            This hook only fires on ``Trainer(ckpt_path=...)`` resume paths. Fresh-train bootstrap from a
            ``pretrain_weights`` checkpoint runs through :func:`~rfdetr.models.weights.load_pretrain_weights` during
            ``__init__`` instead — that helper performs its own PTL ``.ckpt`` normalisation (``state_dict`` → ``model``
            key, ``_orig_mod`` strip) and PE interpolation, so the two code paths intentionally do not share state.

        Args:
            checkpoint: Checkpoint dict passed in by PTL (mutated in-place).

        Raises:
            ValueError: If the checkpoint's stem is 3 channels wide and ``num_channels`` is not 3, or if the saved
                optimizer state of resized positional embeddings cannot be identified.
        """
        # Raw legacy .pth: no "state_dict" key — build it from "model".
        if "model" in checkpoint and "state_dict" not in checkpoint:
            checkpoint["state_dict"] = {"model." + k: v for k, v in checkpoint["model"].items()}

        self._restored_scheduler_state = bool(checkpoint.get("optimizer_states") and checkpoint.get("lr_schedulers"))
        fit_loop = (checkpoint.get("loops") or {}).get("fit_loop") or {}
        self._restore_train_loader_cursor = bool((fit_loop.get("state_dict") or {}).get("combined_loader"))
        if self._restore_train_loader_cursor:
            self._discard_provisional_warmup_loader()

        # The live weights, the EMA callback's averaged module and the bare legacy EMA weights each nest the model
        # under a prefix of their own. Lightning restores the callbacks after this hook, so both EMA forms still count.
        ema_states = [
            callback_state.get("average_model_state_dict")
            for callback_state in (checkpoint.get("callbacks") or {}).values()
            if isinstance(callback_state, dict)
        ]
        compiled = hasattr(self.model, "_orig_mod")
        for state, model_prefix in (
            (checkpoint.get("state_dict"), "model."),
            *((ema_state, "module.model.") for ema_state in ema_states),
            (checkpoint.get("legacy_ema_state_dict"), ""),
        ):
            if isinstance(state, dict):
                _match_compiled_keys(state, model_prefix, compiled)

        # A 3-channel stem cannot load into a widened one; fail with the way out instead of a size mismatch.
        if "state_dict" in checkpoint:
            _refuse_narrow_stem_checkpoint(checkpoint["state_dict"], getattr(self.model_config, "num_channels", 3))

        # Interpolate DINOv2 positional embeddings when the checkpoint was saved
        # at a different resolution than the current model.  PTL applies
        # checkpoint["state_dict"] immediately after this hook, so the shapes
        # must already match at this point.  Regression: #998.
        resized_pe_shapes: dict[str, torch.Size] = {}
        if "state_dict" in checkpoint:
            saved_pe = {key: value for key, value in checkpoint["state_dict"].items() if key.endswith(_PE_KEY_SUFFIX)}
            # The EMA weights lie on the checkpoint's grid like the live ones. A grid with the same token count
            # (a transposed one) keeps their shape, so left alone they would load without an error.
            for state in (checkpoint["state_dict"], *ema_states, checkpoint.get("legacy_ema_state_dict")):
                if isinstance(state, dict):
                    interpolate_position_embeddings(
                        state,
                        self.model_config.positional_encoding_size,
                        source_pe_size=_recorded_pe_grid(checkpoint, state),
                    )
            # A resized tensor is a new object, also when a transposed grid keeps its shape.
            resized_pe_shapes = {
                key: value.shape for key, value in saved_pe.items() if checkpoint["state_dict"][key] is not value
            }

        # Drop Transformer Engine's `_extra_state` entries before PTL applies the state dict.
        # `strict_loading=False` (set in __init__) only tolerates a missing or unexpected key
        # afterward — it does not stop `load_state_dict()` from calling `set_extra_state()` for a
        # key present in both the checkpoint and the module, and Transformer Engine rejects that
        # pickle round-trip.
        if "state_dict" in checkpoint:
            extra_state_keys = [key for key in checkpoint["state_dict"] if key.rsplit(".", 1)[-1] == "_extra_state"]
            for key in extra_state_keys:
                del checkpoint["state_dict"][key]

        # Older conversions omitted both lists. Leave incomplete native checkpoints for Lightning to reject.
        if (
            checkpoint.get("legacy_checkpoint_format") is True
            and "optimizer_states" not in checkpoint
            and "lr_schedulers" not in checkpoint
        ):
            checkpoint["optimizer_states"] = []
            checkpoint["lr_schedulers"] = []

        # Optimizer/scheduler state saved before parameters were grouped by hyperparameters carries
        # one parameter group per parameter, a layout the optimizer no longer has. Regroup it so
        # resuming such a run keeps its momentum and LR schedule instead of failing to load.
        regroup_unmerged_optimizer_state(checkpoint)
        if checkpoint.get("optimizer_states"):
            self._adopt_resumed_param_group_settings(checkpoint)
            # After the settings are final: they decide the parameter-group layout the state is indexed by.
            if resized_pe_shapes:
                self._reset_resized_pe_optimizer_state(checkpoint, resized_pe_shapes)

        if _is_builtin_fused_adamw(self.train_config.optimizer):
            destination_fused = self._use_fused_optimizer
            for optimizer_state in checkpoint.get("optimizer_states", []):
                for group in optimizer_state.get("param_groups", []):
                    if "fused" in group:
                        group["fused"] = destination_fused

        # RFDETREMACallback restores the weights once it has built the averaged model.
        if "legacy_ema_state_dict" in checkpoint:
            self._pending_legacy_ema_state = checkpoint["legacy_ema_state_dict"]
            warnings.warn(
                "Checkpoint contains legacy EMA weights (`legacy_ema_state_dict`). "
                "Add RFDETREMACallback to your trainer callbacks to restore them; "
                "without it the stashed weights will be ignored.",
                UserWarning,
                stacklevel=2,
            )

    def _reset_resized_pe_optimizer_state(self, checkpoint: dict[str, Any], resized: dict[str, torch.Size]) -> None:
        """Drop the saved optimizer state of positional embeddings that were resized to another grid.

        The per-parameter state (AdamW's ``exp_avg`` and ``exp_avg_sq``) lies on the checkpoint's grid: on a transposed
        grid it would apply momentum from the old layout, and with another token count the next step fails on its
        shape. Without an entry the optimizer starts that parameter afresh; every other entry is kept.

        ``Optimizer.load_state_dict`` pairs saved and live parameters by position in the flattened parameter groups, so
        the entry is found at the position :meth:`configure_optimizers` gives the embeddings, and is only dropped when
        its buffers have the saved embeddings' shape.

        Args:
            checkpoint: Checkpoint dict carrying ``optimizer_states`` (mutated in-place).
            resized: Saved shape of each resized positional-embedding tensor, by its ``state_dict`` key.

        Raises:
            ValueError: If the state found at the embeddings' position does not have their saved shape.
        """
        model = getattr(self.model, "_orig_mod", self.model)
        named_parameters = dict(model.named_parameters())
        param_dicts = get_param_dict(_namespace_from_configs(self.model_config, self.train_config), model)
        positions = {
            id(param): index for index, param in enumerate(p for group in param_dicts for p in group["params"])
        }
        dropped = 0
        for key, saved_shape in resized.items():
            name = key.removeprefix("model.").removeprefix("_orig_mod.")
            position = positions.get(id(named_parameters.get(name)))
            if position is None:
                continue  # frozen or absent: the optimizer holds no state for it
            for optimizer_state in checkpoint["optimizer_states"]:
                saved_ids = [index for group in optimizer_state.get("param_groups", []) for index in group["params"]]
                if len(saved_ids) != len(positions):
                    continue  # another layout: Optimizer.load_state_dict refuses it
                entry = optimizer_state.get("state", {}).get(saved_ids[position])
                if entry is None:
                    continue
                buffers = [value for value in entry.values() if isinstance(value, Tensor) and value.numel() > 1]
                if any(buffer.shape != saved_shape for buffer in buffers):
                    raise ValueError(
                        f"Cannot resume on another positional-embedding grid: the checkpoint's optimizer state for "
                        f"{name} does not have the shape {tuple(saved_shape)} of its saved weights, so the state to "
                        "reset cannot be identified. Resume at the checkpoint's resolution, or start a new run from "
                        "its weights with pretrain_weights=<checkpoint> instead of resume."
                    )
                del optimizer_state["state"][saved_ids[position]]
                self._resized_pe_parameters.append(named_parameters[name])
                dropped += 1
        if dropped and self.global_rank == 0:
            logger.info(
                "Positional embeddings were resized to the model's grid on resume; their optimizer state "
                "(momentum and second-moment estimates) was reset, and all other optimizer state is kept."
            )

    def _adopt_resumed_param_group_settings(self, checkpoint: dict[str, Any]) -> None:
        """Take the learning-rate and weight-decay settings ``train_config`` leaves out from the resumed checkpoint.

        Defaults, then the checkpoint, then the caller (#1613): a setting in
        :data:`~rfdetr.training.param_groups._PARAM_GROUP_SETTINGS` that ``train_config`` sets explicitly wins, and one
        it leaves out takes the value recorded in the checkpoint's ``args``. Except under strategies that restore after
        setup (FSDP, DeepSpeed), Lightning calls this hook before :meth:`configure_optimizers`, which then builds the
        optimizer from the resolved config; every checkpoint this run writes records it.

        When ``train_config`` sets any of these explicitly, :meth:`on_train_start` compares each restored parameter
        group those settings feed with what this run configured and puts back the ones that differ; a group they do not
        feed keeps what the checkpoint's optimizer holds, even where ``args`` records another value. The comparison is
        per group rather than against ``args``, because a resume hit by #1613 recorded ``args`` its optimizer never
        trained with; a resume that sets none of them continues exactly as saved. A group saved without the learning
        rate it started from (a ``ReduceLROnPlateau`` checkpoint from an earlier release) can only restart at the
        configured one, which happens only when a learning-rate setting changed.

        A checkpoint written before rfdetr 1.11.1 records no ``args``. Resuming one without setting any of these keeps
        its saved values; setting one applies the config as given to the groups it feeds, and the settings left out
        take their defaults there, with a warning naming them.

        Args:
            checkpoint: Checkpoint dict carrying optimizer state, as passed to :meth:`on_load_checkpoint`.
        """
        explicit = _explicit_param_group_settings(self.train_config)
        self.train_config, restored, overridden = _resolve_resumed_param_group_settings(self.train_config, checkpoint)
        recorded = isinstance(checkpoint.get("args"), dict)
        self._reapplied_param_group_settings = explicit
        changed = overridden if recorded else explicit
        self._restarts_groups_without_base = any(name != "weight_decay" for name in changed)
        # global_rank, not trainer.is_global_zero: load_from_checkpoint calls this hook with no trainer attached.
        if self.global_rank != 0:
            return
        if not recorded:
            unset = [name for name in _PARAM_GROUP_SETTINGS if name not in explicit]
            if explicit and unset:
                logger.warning(
                    "The resumed checkpoint does not record the settings it was trained with (it predates rfdetr "
                    "1.11.1), so with %s set explicitly, %s use their defaults rather than the values it was trained "
                    "with in the parameter groups those settings feed.",
                    ", ".join(explicit),
                    ", ".join(unset),
                )
            return
        sources = []
        if restored:
            sources.append(", ".join(f"{name}={value}" for name, value in restored.items()) + " from the checkpoint")
        if overridden:
            sources.append(
                ", ".join(f"{name}={value} (was {old})" for name, (old, value) in overridden.items())
                + " set explicitly"
            )
        if sources:
            logger.info("Resuming the optimizer with %s.", "; ".join(sources))

    def _initialize_reset_optimizer_state(self) -> None:
        """Give each resized positional embedding the state a new optimizer of the same class would give it.

        :meth:`_reset_resized_pe_optimizer_state` drops the embedding's saved state. Every other ``torch.optim`` class
        creates a missing entry on its next step, but ``torch.optim.Adagrad`` before PyTorch 2.12 creates its state only
        when it is built and fails on a missing entry. Lightning restores optimizer state before ``on_train_start``, so
        this runs there and builds the entry as a new Adagrad with the same settings would.
        """
        resized = {id(parameter) for parameter in self._resized_pe_parameters}
        self._resized_pe_parameters = []
        if not resized:
            return
        for optimizer in self.trainer.optimizers:
            if not isinstance(optimizer, torch.optim.Adagrad):
                continue
            for group in optimizer.param_groups:
                for parameter in group["params"]:
                    if id(parameter) in resized and not optimizer.state.get(parameter):
                        fresh = torch.optim.Adagrad([dict(group, params=[parameter])], **optimizer.defaults)
                        optimizer.state[parameter] = fresh.state[parameter]
