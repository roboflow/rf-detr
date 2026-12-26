# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""LightningModule for RF-DETR training and validation."""

from __future__ import annotations

import dataclasses
import random
from contextlib import nullcontext
from types import MethodType
from typing import Any, Callable, cast

import torch
import torch.nn.functional as F  # noqa: N812 -- project-conventional alias (see AGENTS.md)
from pytorch_lightning import Callback, seed_everything
from pytorch_lightning.core.optimizer import LightningOptimizer
from pytorch_lightning.plugins.precision import MixedPrecision, Precision
from pytorch_lightning.strategies import SingleDeviceStrategy
from torch import Tensor
from torch.optim import optimizer as torch_optimizer_module
from torch.optim.lr_scheduler import ReduceLROnPlateau

from rfdetr._config_resolve import (
    _is_managed_scheduler_name,
)
from rfdetr.config import ModelConfig, MultiScale, TrainConfig
from rfdetr.datasets.coco import compute_multi_scale_scales
from rfdetr.models._defaults import MODEL_DEFAULTS
from rfdetr.models._transformer_ops import _GLOBAL_MODULE_HOOK_ATTRS
from rfdetr.models.criterion import SetCriterion
from rfdetr.models.lwdetr import build_criterion_from_config, build_model_from_config
from rfdetr.models.matcher import HungarianMatcher
from rfdetr.models.postprocess import _postprocess_eval_batch
from rfdetr.models.weights import (
    _patch_embeddings,
    adapt_input_channels,
    apply_lora,
    load_pretrain_weights,
)
from rfdetr.training._module_optim import _OptimStateMixin
from rfdetr.training._optimizer_factory import (
    _has_fused_adamw_ema_kernel,
    _is_builtin_fused_adamw,
)
from rfdetr.training.callbacks.coco_eval import _get_ema_inner_module
from rfdetr.training.callbacks.drop_schedule import DropPathCallback
from rfdetr.training.callbacks.ema import RFDETREMACallback
from rfdetr.training.cuda_graph_step import CudaGraphTrainingRunner
from rfdetr.training.full_step_graph import FullStepGraph
from rfdetr.training.fused_adamw_ema import UNSUPPORTED_ADAMW_OPTIONS
from rfdetr.utilities.logger import get_logger
from rfdetr.utilities.shapes import as_pair

logger = get_logger()


_TRAIN_PROGRESS_LOSS_ALIASES: dict[str, str] = {
    "loss_ce": "loss_cls",
    "loss_bbox": "loss_box",
    "loss_giou": "loss_giou",
    "loss_mask_ce": "mask_ce",
    "loss_mask_dice": "mask_dice",
    "loss_keypoints_l1": "kp_l1",
    "loss_keypoints_findable": "kp_find",
    "loss_keypoints_visible": "kp_vis",
    "loss_keypoints_nll": "kp_nll",
}


def _is_native_hook(instance: object, owner: type, name: str) -> bool:
    """Check that Lightning's live lookup resolves to the original bound hook."""
    hook = getattr(instance, name)
    # A wrapper can require a host call even when it preserves the native hook's metadata.
    return isinstance(hook, MethodType) and hook.__self__ is instance and hook.__func__ is getattr(owner, name)


class RFDETRModelModule(_OptimStateMixin):
    """LightningModule wrapping the RF-DETR model and training loop.

    Args:
        model_config: Architecture configuration.
        train_config: Training hyperparameter configuration.
        load_encoder_weights: Fetch the encoder's upstream pretrained weights when ``model_config`` has no
            ``pretrain_weights``. Pass ``False`` when every weight is replaced right after construction.
    """

    def __init__(
        self, model_config: ModelConfig, train_config: TrainConfig, *, load_encoder_weights: bool = True
    ) -> None:
        super().__init__()
        self.model_config = model_config
        self.train_config = train_config
        # Manual optimization is enabled only for keypoint models so that the box-count
        # normalizer can be accumulated across grad-accum microbatches. Detection and
        # segmentation use Lightning's automatic optimization (PTL handles accumulation,
        # AMP, and gradient clipping), which keeps their step semantics unchanged from
        # the pre-fix/scaling behaviour.
        self._use_manual_optimization: bool = bool(getattr(model_config, "use_grouppose_keypoints", False))
        self.automatic_optimization = not self._use_manual_optimization
        # LR-scheduler stepping cadence resolved in configure_optimizers(); read by the manual-optimization
        # step loop and the epoch-end hook. Defaults keep pre-configure behaviour (per-step stepping).
        self._lr_scheduler_interval: str = "step"
        self._lr_scheduler_monitor: str | None = None
        # (initial_lr, weight_decay) of each parameter group as configure_optimizers() built it, and the explicit
        # settings whose groups on_train_start() puts back over the ones a resumed checkpoint restores (#1613).
        self._configured_param_group_settings: list[tuple[float, float | None]] = []
        self._reapplied_param_group_settings: list[str] = []
        self._restarts_groups_without_base: bool = False
        self._accumulated_box_normalizer: Tensor | None = None
        # Set by _clip_manual_optimization_gradients (proof that on_before_optimizer_step actually ran
        # for the current optimizer step) and checked/cleared by _step_optimizer. An optimizer whose
        # step(closure=...) accepts but never calls the closure would otherwise silently skip clipping
        # on the manual-optimization (keypoint) path; see _step_optimizer.
        self._manual_clip_hook_fired: bool = False
        # One-shot guard so the missing-hook warning below fires once per training run, not once per step.
        self._manual_clip_hook_warned: bool = False
        # One-shot guard for the notice announcing that the "auto" validation-loss policy resolved to skipping the
        # loss; emitted from on_validation_epoch_start on the first real (non-sanity) validation epoch only.
        self._logged_val_loss_skip_notice: bool = False
        # Validation-loss policy resolved once per validation epoch by on_validation_epoch_start and read per batch by
        # _should_compute_val_loss. None until that hook runs, so direct validation_step calls resolve it themselves.
        self._resolved_compute_val_loss: bool | None = None
        # Memoized loss_name -> aggregate train/ key (or None for a standalone key), built lazily by
        # _aux_aggregate_map() and recomputed only when loss_dict's key set changes between calls.
        self._aux_aggregate_cache: dict[str, str | None] | None = None
        self._aux_aggregate_cache_keys: frozenset[str] | None = None
        self._cuda_graph_runner: CudaGraphTrainingRunner | None = None
        self._full_step_runner: FullStepGraph | None = None
        # Positional embeddings whose saved optimizer state a resume dropped; see _reset_resized_pe_optimizer_state.
        self._resized_pe_parameters: list[torch.nn.Parameter] = []
        # True when cuda_graphs and compile are both active: Inductor's CUDA graph trees replay the
        # compiled kernels, so _configure_cuda_graph_runner leaves the eager runner unset and
        # training_step marks each step for the graph-tree allocator instead.
        self._inductor_cudagraphs: bool = False
        # Compilation can remain enabled after the narrower Inductor graph-tree gate declines a request.
        # Keep this separate so the eager runner never captures an OptimizedModule in a compile-only fallback.
        self._compile_active: bool = False
        # Epoch running sums (float32, weighted by batch size) and sample counts of the progress-bar loss terms.
        self._progress_loss_sums: dict[str, Tensor] = {}
        self._progress_sample_counts: dict[str, int] = {}
        # Allow partial state-dict loading when resuming from a .pth checkpoint
        # (which contains only model weights, not criterion/postprocess state).
        self.strict_loading = False

        # Model, criterion, and postprocessor.
        # load_encoder_weights=False skips fetching upstream encoder weights (DINOv2, or a registered encoder's) for a
        # model whose weights are about to be replaced anyway, e.g. RFDETR.evaluate()'s transplant.
        defaults = (
            MODEL_DEFAULTS if load_encoder_weights else dataclasses.replace(MODEL_DEFAULTS, force_no_pretrain=True)
        )
        self.model = build_model_from_config(model_config, train_config, defaults=defaults)
        if model_config.pretrain_weights is not None:
            # Canonical loader handles PE interpolation, PTL .ckpt normalisation,
            # per-group query slicing, class-name extraction, partial-load warnings,
            # and writes any auto-aligned ``num_classes`` back onto ``model_config``.
            load_pretrain_weights(self.model, self.model_config)
            if model_config.use_grouppose_keypoints:
                # Older model shims may omit the keypoint reset hook; call it only when implemented.
                reset_keypoint_gaussian_parameters = getattr(self.model, "reset_keypoint_gaussian_parameters", None)
                if callable(reset_keypoint_gaussian_parameters):
                    reset_keypoint_gaussian_parameters()
                    logger.info(
                        "Reset keypoint Gaussian precision outputs to unit values after pretrained weight load."
                    )
        if model_config.backbone_lora:
            # No-op when load_pretrain_weights already wrapped the encoder to load a LoRA checkpoint.
            apply_lora(self.model)
        # Same stem adaptation as the prediction build, so training takes ``num_channels`` inputs too.
        adapt_input_channels(self.model, model_config.num_channels, model_config.encoder)
        self._warn_if_stem_frozen()

        # Build criterion/postprocessors after potential num_classes alignment so
        # they are constructed with a config that matches the current model head.
        self.criterion, self.postprocess = build_criterion_from_config(self.model_config, self.train_config)

        # torch.compile is opt-in: set model_config.compile=True to enable.
        # Only enabled on CUDA; MPS and CPU do not benefit from compilation.
        # Use the fork-safe DEVICE constant instead of torch.cuda.is_available(),
        # which creates a CUDA driver context that breaks fork-based DDP.
        from rfdetr.config import DEVICE

        accelerator = str(train_config.accelerator).lower()
        uses_cuda_accelerator = accelerator in {"auto", "gpu", "cuda"}
        # multi_scale is deliberately not part of this gate. The XLA concern it used to carry
        # (one graph trace per scale) cannot arise here: DEVICE == "cuda" and an accelerator of
        # auto/gpu/cuda are both required first, so an XLA or TPU run has already disabled
        # compilation before multi-scale is even considered. Excluding it only ever disabled the
        # CUDA path, where dynamic=True below is precisely what handles the varying (H, W).
        compile_enabled = model_config.compile and DEVICE == "cuda" and uses_cuda_accelerator
        if model_config.compile and not compile_enabled:
            logger.info(
                "Disabling torch.compile: RF-DETR enables it only on a CUDA device with a "
                "CUDA-family accelerator (got DEVICE=%r, accelerator=%r). CPU and MPS are not "
                "expected to benefit; on XLA/TPU the graph is compiled by the XLA runtime instead.",
                DEVICE,
                accelerator,
            )
        if compile_enabled:
            # Dynamic shapes let one graph handle all multi-scale input sizes instead of
            # recompiling per (H, W) pair. The backbone projector is the exception on CUDA:
            # Inductor's convolution-backward lowering (pytorch/pytorch#178945) pins the strides of
            # convolutions that need an input gradient, so that frame still recompiles per size up
            # to Dynamo's recompile limit. Past that limit the resolutions still unseen run the
            # projector eager, while the sizes compiled before it keep their graphs and the rest of
            # the model stays compiled at every scale. Fixed-resolution training uses a static graph
            # so Inductor can specialize dimensions that stay fixed across training batches
            # (a validation batch of another shape recompiles once). Positional
            # interpolation has its own eager boundary for unsupported symbolic bicubic backward.
            # Do not suppress other compiler errors: nested retries can flood logs and conceal
            # lost acceleration.
            # capture_scalar_outputs=True: include Tensor.item() calls. The per-level spatial
            # shapes reach gen_encoder_output_proposals and ms_deform_attn as Python ints
            # (spatial_shapes_hw), which are symbols under dynamic tracing and constants in a
            # static specialization.
            torch._dynamo.config.capture_scalar_outputs = True
            # Inductor's coalesce tiling analysis is unsupported on the dynamic-shape path
            # (torch/_inductor/config.py: "coalesce_tiling_analysis does not yet apply to
            # dynamic shapes"), yet it still runs and reaches an assert in
            # tiling_utils.get_pw_red_splits comparing size hints. That assert has no
            # symbolic-shape escape, unlike the CantSplit branch below it, so entire forward
            # frames fall back to eager. Turning the analysis off costs nothing under
            # dynamic=True. Passed as a compile option rather than assigned on the inductor
            # config module, so the default is preserved for any other compilation in this
            # process. The knob is absent on older torch versions, where passing it would raise
            # RuntimeError("Unexpected optimization option ..."), hence the hasattr guard.
            # Local import: pulls in inductor, which an uncompiled run never needs.
            import torch._inductor.config as inductor_config

            compile_options: dict[str, Any] = {}
            if hasattr(inductor_config.triton, "coalesce_tiling_analysis"):
                compile_options["triton.coalesce_tiling_analysis"] = False
            if model_config.cuda_graphs:
                # Replay the compiled kernels with Inductor's CUDA graph trees. This is what
                # mode="reduce-overhead" sets, but torch.compile rejects mode= together with
                # options=, so the option key is passed directly. The eager CudaGraphTrainingRunner
                # must not wrap the OptimizedModule on top of this: make_graphed_callables would
                # capture Inductor's launch path a second time (see _configure_cuda_graph_runner).
                unsupported_reason = self._inductor_cudagraphs_unsupported_reason(model_config, train_config)
                if unsupported_reason is None:
                    compile_options["triton.cudagraphs"] = True
                    self._inductor_cudagraphs = True
                    logger.info(
                        "CUDA graph replay of the compiled model enabled through Inductor cudagraph trees; "
                        "each new input shape records its own graph (TORCH_LOGS=cudagraphs shows partitions)."
                    )
                else:
                    logger.warning(
                        "Falling back to compile-only because %s; cuda_graphs together with compile is "
                        "validated for single-GPU detection training without gradient accumulation.",
                        unsupported_reason,
                    )
            # Duck-typed like the criterion capability probes below: test doubles and custom criteria
            # need not expose a matcher at all.
            matcher = getattr(self.criterion, "matcher", None)
            if isinstance(matcher, HungarianMatcher):
                # The matcher owns its compile recipe and builds the compiled cost lazily in the process that
                # runs it, so spawn-based strategies can still pickle the criterion into their workers. It
                # shares the model's Inductor options (the coalesce-tiling workaround applies to its dynamic
                # graph too) and forces CUDA graph replay off on top of them itself.
                matcher.enable_compiled_l1_cost(compile_options)
                logger.info("Matcher L1 compilation enabled (dynamic shapes, no CUDA graphs; kernels compile on use).")
            # OptimizedModule forwards attribute access to the wrapped LWDETR via
            # __getattr__ at runtime, so self.model keeps working everywhere it's used below.
            # Static specialization is measured only for the ordinary fixed-resolution detection compile path.
            # Aspect-preserving resize (square_resize_div_64=False) pads each batch to its own (H, W),
            # Inductor CUDA graphs keep their established recipe, and segmentation and keypoint models
            # were not measured, so all of them stay on the dynamic compile.
            dynamic_shapes = (
                train_config.multi_scale is not MultiScale.OFF
                or not train_config.square_resize_div_64
                or bool(train_config.aug_config)
                or model_config.cuda_graphs
                or model_config.segmentation_head
                or model_config.use_grouppose_keypoints
            )
            enable_compiled_losses = getattr(self.criterion, "enable_compiled_detection_losses", None)
            if enable_compiled_losses is not None and not dynamic_shapes:
                enable_compiled_losses()
            self.model = torch.compile(self.model, dynamic=dynamic_shapes, options=compile_options or None)  # type: ignore[assignment]
            self._compile_active = True

    @staticmethod
    def _inductor_cudagraphs_unsupported_reason(model_config: ModelConfig, train_config: TrainConfig) -> str | None:
        """Explain why Inductor CUDA graph replay must stay off for this run, or return ``None`` when it may run.

        Mirrors the single-GPU detection scope of :class:`CudaGraphTrainingRunner` from what is known at construction
        time, plus one limit specific to cudagraph trees: the compiled backward allocates its gradient outputs inside
        the graph pool, so a ``.grad`` adopted by the first microbatch is overwritten by the next replay and gradient
        accumulation raises on the second microbatch.

        Args:
            model_config: Model configuration being built.
            train_config: Training configuration for this fit run.

        Returns:
            A human-readable reason, or ``None`` when the combined path is within its validated scope.
        """
        if not hasattr(torch.compiler, "cudagraph_mark_step_begin"):
            return "this torch version has no torch.compiler.cudagraph_mark_step_begin"
        if train_config.amp_dtype == "fp8":
            return "FP8 graph replay requires Transformer Engine capture with compile=False"
        if model_config.segmentation_head:
            return "segmentation training is not supported"
        if model_config.use_grouppose_keypoints:
            return "keypoint training is not supported"
        if model_config.gradient_checkpointing:
            return "gradient checkpointing is not supported"
        if train_config.batch_size == "auto":
            return "distributed automatic batch sizing is unresolved during model construction"
        if int(train_config.grad_accum_steps) > 1:
            return f"gradient accumulation (grad_accum_steps={train_config.grad_accum_steps}) is not supported"
        devices = train_config.devices
        multi_device = int(train_config.num_nodes) > 1 or (isinstance(devices, int) and devices > 1)
        if isinstance(devices, str) and devices not in {"1", "auto"}:
            multi_device = True
        if multi_device:
            return f"distributed training (devices={devices!r}, num_nodes={train_config.num_nodes}) is not supported"
        return None

    # ------------------------------------------------------------------
    # PTL lifecycle hooks
    # ------------------------------------------------------------------

    def on_fit_start(self) -> None:
        """Validate loss consumers and seed RNGs at fit start.

        Rejects ``compute_val_loss=False`` when a configured callback or scheduler
        consumes ``val/loss``. Seeding here avoids hidden global side-effects in
        ``build_trainer`` while preserving deterministic training behaviour for fit runs.

        Raises:
            ValueError: If a callback or scheduler monitors ``val/loss`` while validation-loss computation is disabled.
        """
        if self.train_config.compute_val_loss is False and self._validation_loss_is_monitored:
            raise ValueError(
                "compute_val_loss=False is incompatible with a callback or scheduler monitoring 'val/loss'. "
                "Set compute_val_loss=True or 'auto', or monitor a metric that is produced."
            )
        if self.train_config.seed is not None:
            seed_everything(self.train_config.seed + self.global_rank, workers=True)

    def on_train_start(self) -> None:
        """Configure the CUDA graph runner, then reconcile and normalize restored optimizer state.

        Device and world-size placement are only final once Lightning reaches this hook, so
        :meth:`_configure_cuda_graph_runner` is called first to decide, for this fit run, whether ``training_step``
        replays a captured graph or stays eager.

        When the run resumed a checkpoint's optimizer state with a learning-rate or weight-decay setting passed
        explicitly, :meth:`_reapply_configured_param_group_settings` then gives the parameter groups that setting feeds
        the values this run configured.

        Lightning restores optimizer state after ``on_fit_start``.  Fused AdamW is strict about the dtype, device, and
        layout of its moment tensors, so resuming from a checkpoint can fail if Lightning rehydrates those tensors in a
        layout that no longer matches the live parameters.  Recasting same-shaped floating-point tensors here keeps the
        resumed optimizer compatible without discarding the saved momentum state.
        """
        self._initialize_managed_epoch_length()
        self._configure_cuda_graph_runner()
        if self._reapplied_param_group_settings:
            self._reapply_configured_param_group_settings()
            self._reapplied_param_group_settings = []

        self._initialize_reset_optimizer_state()
        self._configure_full_step_runner()
        if not self._use_fused_optimizer:
            return

        try:
            optimizers = self.optimizers(use_pl_optimizer=False)
        except RuntimeError:
            return
        if optimizers is None:
            return
        if isinstance(optimizers, list):
            optimizer_list = optimizers
        else:
            optimizer_list = [optimizers]

        normalized_tensors = 0
        for optimizer in optimizer_list:
            if not isinstance(optimizer, torch.optim.Optimizer):
                optimizer = getattr(optimizer, "optimizer", optimizer)
            if isinstance(optimizer, torch.optim.Optimizer):
                normalized_tensors += self._normalize_optimizer_state(optimizer)
        if normalized_tensors and getattr(self.trainer, "is_global_zero", True):
            logger.info(
                "Normalized %d restored fused AdamW state tensors after checkpoint resume.",
                normalized_tensors,
            )

    def _configure_cuda_graph_runner(self) -> None:
        """Enable CUDA graph replay only for its validated single-GPU detection scope.

        Raises:
            RuntimeError: If Inductor CUDA graph replay was compiled in but the trainer resolved gradient
                accumulation, more than one process, or Transformer Engine precision; or if the FP8 capture
                plugin has no recipe or a compatible Transformer Engine capture API is unavailable.
        """
        self._cuda_graph_runner = None
        if not getattr(self.model_config, "cuda_graphs", False):
            return
        if self._compile_active and not self._inductor_cudagraphs:
            logger.info(
                "CUDA graphs requested with compilation outside Inductor's validated scope; "
                "training remains compile-only."
            )
            return
        if self._inductor_cudagraphs:
            # The construction-time gate read TrainConfig; trainer_kwargs can override
            # accumulate_grad_batches and devices="auto" can resolve to several GPUs. The model is
            # already compiled with cudagraphs, so the only safe response now is to stop.
            if self.device.type != "cuda":
                self._inductor_cudagraphs = False
                logger.warning(
                    "Disabling Inductor CUDA graph replay because the model is on %r, not CUDA; "
                    "training will remain compile-only.",
                    self.device.type,
                )
                return
            accumulate_grad_batches = int(getattr(self.trainer, "accumulate_grad_batches", 1))
            world_size = int(getattr(self.trainer, "world_size", 1))
            if accumulate_grad_batches > 1 or world_size != 1:
                raise RuntimeError(
                    "cuda_graphs=True with compile=True is validated for single-GPU training without gradient "
                    f"accumulation, but the trainer resolved accumulate_grad_batches={accumulate_grad_batches} and "
                    f"world_size={world_size}. Set cuda_graphs=False or drop the accumulation / extra devices."
                )
            if str(getattr(self.trainer, "precision", "")).startswith("transformer-engine"):
                raise RuntimeError(
                    "FP8 CUDA graphs require compile=False and Transformer Engine capture; "
                    "the trainer precision cannot override an already compiled Inductor graph run."
                )
            logger.info(
                "CUDA graph replay is handled by Inductor cudagraph trees for the compiled model on %s; "
                "the eager graph runner stays off.",
                self.device,
            )
            return

        unsupported_reason: str | None = None
        if self.device.type != "cuda":
            unsupported_reason = f"the model is on {self.device.type!r}, not CUDA"
        elif int(getattr(self.trainer, "world_size", 1)) != 1:
            unsupported_reason = "distributed training is not supported"
        elif self.model_config.segmentation_head:
            unsupported_reason = "segmentation training is not supported"
        elif self.model_config.use_grouppose_keypoints:
            unsupported_reason = "keypoint training is not supported"
        elif self.model_config.gradient_checkpointing:
            unsupported_reason = "gradient checkpointing is not supported"
        elif str(self.trainer.precision) == "transformer-engine":
            if not self.train_config.square_resize_div_64:
                unsupported_reason = "FP8 capture requires square_resize_div_64=True"
            elif self.train_config.multi_scale is not MultiScale.OFF:
                unsupported_reason = "FP8 capture requires multi_scale=False"
            elif int(getattr(self.trainer, "accumulate_grad_batches", self.train_config.grad_accum_steps)) != 1:
                unsupported_reason = "FP8 capture does not support gradient accumulation"
        elif str(self.trainer.precision) not in {"bf16-mixed", "bf16-true"}:
            unsupported_reason = (
                f"the trainer precision is {self.trainer.precision!r}; capture requires BF16 or Transformer Engine FP8"
            )

        if unsupported_reason is not None:
            logger.warning("Disabling CUDA graphs because %s; training will run eagerly.", unsupported_reason)
            return
        if str(self.trainer.precision) == "transformer-engine":
            recipe = getattr(self.trainer.precision_plugin, "recipe", None)
            if recipe is None:
                raise RuntimeError("FP8 CUDA graph capture requires the active Lightning Transformer Engine recipe.")
            self._cuda_graph_runner = CudaGraphTrainingRunner(self.model, fp8_recipe=recipe)
        else:
            self._cuda_graph_runner = CudaGraphTrainingRunner(self.model)
        logger.info(
            "CUDA graph replay enabled for the training forward on %s (%s); the first batch of each input "
            "shape runs eager warm-up and capture.",
            self.device,
            self.trainer.precision,
        )

    @property
    def _use_fused_adamw_ema(self) -> bool:
        """Return whether the measured combined CUDA training update is applicable."""
        tc = self.train_config
        runtime_world_size = getattr(self.trainer, "world_size", None)
        if isinstance(runtime_world_size, int) and runtime_world_size != 1:
            return False
        strategy_name = type(getattr(self.trainer, "strategy", None)).__name__.lower()
        if any(distributed in strategy_name for distributed in ("ddp", "fsdp", "deepspeed", "xla")):
            return False
        return (
            self._use_fused_optimizer
            and self._compile_active
            and tc.use_ema
            and tc.ema_update_interval == 1
            and not any(tc.optimizer_kwargs.get(option) for option in UNSUPPORTED_ADAMW_OPTIONS)
            and tc.devices == 1
            and tc.num_nodes == 1
            and tc.strategy == "auto"
            and not self.model_config.segmentation_head
            and not self.model_config.use_grouppose_keypoints
            and not self.model_config.cuda_graphs
            # The combined optimizer enforces its own norm limit even if a subclass disables clipping.
            and _is_native_hook(self, RFDETRModelModule, "configure_gradient_clipping")
            and not (
                getattr(self.model_config, "full_step_cuda_graph", False)
                # If only a step hook declined capture, preserve its ordinary AdamW fallback.
                and self._full_step_unsupported_reason(check_step_hooks=False) is None
            )
            and str(self.trainer.precision) == "bf16-mixed"
            and _has_fused_adamw_ema_kernel()
        )

    def _full_step_unsupported_reason(self, *, check_step_hooks: bool = True) -> str | None:
        """Check eligibility before optimizer selection and after Lightning restores training state.

        Args:
            check_step_hooks: Include Lightning strategy, precision plugin, callback and module hooks in eligibility.

        Returns:
            The first reason the setup cannot use full-step capture, or None if eligible.
        """
        tc, trainer = self.train_config, self.trainer
        resolution = self.model_config.resolution
        callbacks: list[Callback] = getattr(trainer, "callbacks", [])
        ema_callbacks = [cb for cb in callbacks if isinstance(cb, RFDETREMACallback)]
        reason = self._inductor_cudagraphs_unsupported_reason(self.model_config, tc)
        if reason is not None:
            return reason
        if self.device.type != "cuda" or trainer.world_size != 1 or trainer.accumulate_grad_batches != 1:
            reason = "one CUDA device and one batch per optimizer step are required"
        elif not isinstance(trainer.strategy, SingleDeviceStrategy):
            reason = "only Lightning's single-device strategy supports full-step capture"
        elif torch.are_deterministic_algorithms_enabled() and torch.__version__ < "2.9":
            # The deterministic CUDA scatter backward copies strides from the CPU and synchronizes before 2.9.
            reason = "deterministic CUDA scatter requires PyTorch 2.9 or later for full-step capture"
        elif not FullStepGraph.backend_available(self.device):
            reason = "the compiled CUDA matcher requires Linux, NVIDIA SM 7.0+, Triton, and torch._assert_async"
        elif type(trainer.precision_plugin) not in (MixedPrecision, Precision) or trainer.precision not in {
            "16-mixed",
            "bf16-mixed",
            "32-true",
        }:
            reason = "only native FP16/BF16 mixed precision and FP32 are supported"
        elif (
            self.model_config.cuda_graphs
            or tc.multi_scale is not MultiScale.OFF
            or tc.drop_path
            or not tc.square_resize_div_64
            or tc.pad_targets_to is not None
        ):
            reason = "use fixed resolution without model-only graphs, scheduled drop path, or target padding"
        elif not isinstance(resolution, int):
            reason = "full-step CUDA capture requires a square resolution"
        elif as_pair(self.model_config.positional_encoding_size) != (resolution // self.model_config.patch_size,) * 2:
            reason = "full-step compilation requires a native-resolution positional embedding table"
        elif tc.compute_train_metrics:
            reason = "computing training-set AP requires live model outputs"
        elif not _is_builtin_fused_adamw(tc.optimizer) or not _is_managed_scheduler_name(tc.lr_scheduler):
            reason = "the built-in AdamW and an LR-only managed schedule are required"
        elif (
            not self.model_config.fused_optimizer
            or tc.optimizer_kwargs.get("differentiable")
            or trainer.gradient_clip_algorithm == "value"
        ):
            reason = "the captured optimizer uses ordinary AdamW and global norm clipping"
        elif (
            type(self.criterion) is not SetCriterion
            or type(self.criterion.matcher) is not HungarianMatcher
            or not self.criterion.ia_bce_loss
            or set(self.criterion.losses) != {"labels", "boxes", "cardinality"}
        ):
            reason = "the native IA-BCE detection criterion and Hungarian matcher are required"
        elif any(
            module._forward_hooks or module._forward_pre_hooks for module in (self.criterion, self.criterion.matcher)
        ):
            reason = "the criterion or matcher has a forward hook"
        elif any(isinstance(cb, DropPathCallback) and (cb._drop_path > 0 or cb._dropout > 0) for cb in callbacks):
            reason = "the callback updates dropout or drop path between batches"
        elif len(ema_callbacks) > 1 or any(
            type(cb) is not RFDETREMACallback or cb._update_interval_steps != 1 for cb in ema_callbacks
        ):
            reason = "the captured EMA requires the native callback with update interval one"
        elif check_step_hooks:
            reason = self._full_step_override_reason()
        return reason

    def _full_step_override_reason(self) -> str | None:
        """Name a Lightning hook override that a captured update would skip, or return ``None``.

        Checked with the rest of the setup and again before every captured batch, because a callback can be added, or a
        hook replaced, after training has started.

        Returns:
            Why the update needs the ordinary training path, or ``None``.
        """
        strategy = self.trainer.strategy
        precision = self.trainer.precision_plugin
        if not _is_native_hook(strategy, SingleDeviceStrategy, "training_step"):
            # Lightning takes the loss from this hook, and a replay never applies what an override adds to it.
            return "the strategy overrides training_step"
        for hook in ("optimizer_step", "backward"):
            if not _is_native_hook(strategy, SingleDeviceStrategy, hook):
                return f"the strategy overrides {hook}"
            # The exact plugin type was checked above. MixedPrecision has its own native optimizer_step.
            if not _is_native_hook(precision, type(precision), hook):
                return f"the precision plugin overrides {hook}"
        if any(
            not _is_native_hook(callback, Callback, hook)
            for callback in getattr(self.trainer, "callbacks", [])
            for hook in ("on_before_backward", "on_after_backward", "on_before_zero_grad", "on_before_optimizer_step")
        ):
            return "a callback needs an intermediate gradient or optimizer hook"
        if not _is_native_hook(self, RFDETRModelModule, "training_step"):
            # A replay has already updated the weights from the native losses, and the backward that follows is a no-op,
            # so whatever an override adds to the returned loss would never reach them.
            return "the module overrides training_step, whose returned loss a captured update does not differentiate"
        if any(
            # Only the native hooks defer backward, zeroing and the optimizer step to the graph.
            not _is_native_hook(self, RFDETRModelModule, hook)
            for hook in (
                "backward",
                "optimizer_step",
                "optimizer_zero_grad",
                "on_before_backward",
                "on_after_backward",
                "on_before_zero_grad",
                "on_before_optimizer_step",
                "configure_gradient_clipping",
            )
        ):
            return "the module overrides an intermediate gradient, clipping or optimizer hook"
        return None

    def _configure_full_step_runner(self) -> None:
        """Enable full-step replay only when Lightning's configured lifecycle can be preserved."""
        self._full_step_runner = None
        if not getattr(self.model_config, "full_step_cuda_graph", False):
            return
        trainer = self.trainer
        reason = self._full_step_unsupported_reason()
        if reason is None:
            if len(trainer.optimizers) != 1 or type(trainer.optimizers[0]) is not torch.optim.AdamW:
                reason = "a single native AdamW optimizer is required"
            else:
                reason = self._full_step_hook_reason(trainer.optimizers[0])
        if reason is not None:
            logger.warning("Full-step CUDA capture disabled: %s. Using the ordinary training path.", reason)
            return
        callbacks: list[Callback] = getattr(trainer, "callbacks", [])
        ema = next((callback for callback in callbacks if isinstance(callback, RFDETREMACallback)), None)
        opt = cast(torch.optim.AdamW, trainer.optimizers[0])
        self._normalize_optimizer_state(opt)
        self._full_step_runner = FullStepGraph(
            getattr(self.model, "_orig_mod", self.model),
            self.criterion,
            opt,
            float(trainer.gradient_clip_val or 0),
            getattr(trainer.precision_plugin, "scaler", None),
            ema._average_model if ema else None,
            self.parameters(),
            self.buffers(),
            ema._decay if ema else 0.0,
            ema._tau if ema else 0,
            autocast_dtype={"16-mixed": torch.float16, "bf16-mixed": torch.bfloat16, "32-true": None}[
                trainer.precision
            ],
        )
        self._full_step_runner.bindings = self._full_step_bindings()
        logger.info("Full-step CUDA capture enabled for fixed-resolution detection.")

    def _full_step_bindings(self) -> dict[str, Any]:
        """Collect the live objects and settings that a captured update is built from and does not look up again.

        Returns:
            Each of them by the name a fallback warning gives it.
        """
        trainer = self.trainer
        callbacks: list[Callback] = getattr(trainer, "callbacks", [])
        return {
            "detector": self.model,
            "criterion": self.criterion,
            "matcher": getattr(self.criterion, "matcher", None),
            "optimizer": list(trainer.optimizers),
            "clipping norm": trainer.gradient_clip_val,
            "precision": (trainer.precision_plugin, getattr(trainer.precision_plugin, "scaler", None)),
            "EMA": [(cb._average_model, cb._decay, cb._tau) for cb in callbacks if isinstance(cb, RFDETREMACallback)],
        }

    def _full_step_hook_reason(self, optimizer: torch.optim.Optimizer) -> str | None:
        """Name a registered hook that a captured update would skip, or return ``None``.

        Checked when the runner is built and again before every captured batch, because a callback can register a
        hook after training has started.

        Args:
            optimizer: The optimizer the captured update steps.

        Returns:
            Why the batch needs the ordinary training path, or ``None``.
        """
        if any(getattr(torch.nn.modules.module, name, None) for name in _GLOBAL_MODULE_HOOK_ATTRS) or any(
            module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
            for module in (*self.model.modules(), *self.criterion.modules())
        ):
            # A replay calls no module at all, neither the detector's nor the criterion's and its matcher's.
            return "the detector, criterion or matcher has a forward or backward hook"
        if optimizer._optimizer_step_pre_hooks or optimizer._optimizer_step_post_hooks:
            return "optimizer hooks need to run on the host for every update"
        if any(
            parameter._backward_hooks or parameter._post_accumulate_grad_hooks
            for group in optimizer.param_groups
            for parameter in group["params"]
        ):
            # A replay runs only the kernels recorded at capture: a hook added later never runs, an earlier one
            # loses its host side effects.
            return "parameter gradient hooks need to run on the host for every update"
        if getattr(torch_optimizer_module, "_global_optimizer_pre_hooks", {}) or getattr(
            torch_optimizer_module, "_global_optimizer_post_hooks", {}
        ):
            return "global optimizer step hooks need to run on the host for every update"
        return None

    def _full_step_batch_reason(self, batch: tuple[Any, Any]) -> str | None:
        """Name why this batch cannot replay the captured update, or return ``None``.

        Training can change after the runner is built: an augmentation or loader can change the grid, a callback can
        raise gradient accumulation, register a hook, freeze a parameter, unfreeze parameters into a new optimizer
        group, change a group's weight decay, reload the optimizer's state or replace the optimizer or matcher, another
        callback can be added, and a custom collator can pad targets with a ``valid`` mask.

        Args:
            batch: Tuple of (NestedTensor samples, list of target dicts) on the training device.

        Returns:
            Why the batch needs the ordinary training path, or ``None``.

        Raises:
            ValueError: If the batch does not have one target per image, or a target does not have one row of four box
                coordinates per label.
        """
        runner = self._full_step_runner
        if runner is None:
            return None
        resolution = self.model_config.resolution
        samples, targets = batch
        # Check before any fallback. Eager matching uses box counts while the loss normalizes by label counts.
        if len(targets) != len(samples.tensors):
            raise ValueError(
                f"Received {len(targets)} targets for {len(samples.tensors)} images. Expected one per image."
            )
        for index, target in enumerate(targets):
            label_shape, box_shape = tuple(target["labels"].shape), tuple(target["boxes"].shape)
            if len(label_shape) != 1 or box_shape != (*label_shape, 4):
                raise ValueError(
                    f"Target {index} has boxes of shape {box_shape} for labels of shape {label_shape}. "
                    "Expected one row of four coordinates per label."
                )
        if samples.tensors.shape[-2:] != (resolution, resolution):
            return f"a non-native batch shape {tuple(samples.tensors.shape)}"
        if self.trainer.accumulate_grad_batches != 1:
            return f"gradient accumulation changed to {self.trainer.accumulate_grad_batches} batches"
        if any("valid" in target for target in targets):
            return "the targets carry a 'valid' padding mask"
        for name, live in self._full_step_bindings().items():
            if live != runner.bindings[name]:
                return f"the {name} changed after capture was set up"
        # Repeat the checks made at the start: a callback can add a dropout schedule or change the setup mid-fit.
        reason = self._full_step_hook_reason(runner.optimizer) or self._full_step_unsupported_reason()
        if reason is None and runner.optimizer_changed():
            reason = (
                "the optimizer's parameter groups changed, a group setting other than the learning rate changed, "
                "a parameter in a group was frozen or unfrozen, or the optimizer's state was reloaded"
            )
        return reason

    def _leave_full_step_if_needed(self, batch: tuple[Any, Any]) -> None:
        """Hand this batch and the rest of the fit to the ordinary path when a replay would not reproduce its update.

        Args:
            batch: Tuple of (NestedTensor samples, list of target dicts) on the training device.
        """
        reason = self._full_step_batch_reason(batch)
        if reason is not None:
            logger.warning(
                "Full-step CUDA capture disabled: %s. Using the ordinary training path for the rest of the fit.",
                reason,
            )
            self._full_step_runner = None

    def optimizer_step(
        self,
        epoch: int,
        batch_idx: int,
        optimizer: torch.optim.Optimizer | LightningOptimizer,
        optimizer_closure: Callable[[], Any] | None = None,
    ) -> None:
        """Let Lightning run its ordinary closure once; graph replay already includes its AdamW update."""
        if self._full_step_runner is None:
            super().optimizer_step(epoch, batch_idx, optimizer, optimizer_closure)
        elif optimizer_closure is not None:
            loss = optimizer_closure()
            if self._full_step_runner is None:
                # training_step left capture, so the closure only computed ordinary gradients. Apply them.
                super().optimizer_step(epoch, batch_idx, optimizer, lambda: loss)

    def backward(self, loss: Tensor, *args: Any, **kwargs: Any) -> None:
        """Differentiate through Lightning unless the full-step graph already did so."""
        if self._full_step_runner is None:
            super().backward(loss, *args, **kwargs)

    def optimizer_zero_grad(self, epoch: int, batch_idx: int, optimizer: torch.optim.Optimizer) -> None:
        """Preserve the graph-owned gradient buffers while training with full-step capture."""
        if self._full_step_runner is None:
            super().optimizer_zero_grad(epoch, batch_idx, optimizer)

    def setup(self, stage: str) -> None:
        """Release a full-step runner that an earlier fit ending in an exception left behind.

        Lightning calls :meth:`on_fit_end` only when a fit finishes, and no module hook when it raises. This hook runs
        at the start of every stage, before the EMA callback copies the module in ``on_fit_start``, so that copy never
        holds a stale runner's CUDA graph, stream and optimizer.

        Args:
            stage: The stage Lightning is setting up.
        """
        super().setup(stage)
        self._full_step_runner = None

    def on_fit_end(self) -> None:
        """Release graph storage after the fit, before a subsequent fit can make a new EMA copy."""
        self._full_step_runner = None

    def on_train_batch_start(self, batch: tuple[Any, Any], batch_idx: int) -> None:
        """Apply optional multi-scale resize to the incoming batch.

        Modifications to ``batch`` (in-place on ``NestedTensor``) are visible in ``training_step`` because they share
        the same object.

        Args:
            batch: Tuple of (NestedTensor samples, list of target dicts).
            batch_idx: Index of the current batch within the epoch.
        """
        tc = self.train_config
        mc = self.model_config

        # Hand the whole batch to Lightning before it selects the optimizer closure, including this batch's update.
        self._leave_full_step_if_needed(batch)

        if tc.multi_scale is MultiScale.PER_BATCH:
            samples, _ = batch
            scales = compute_multi_scale_scales(mc.resolution, tc.expanded_scales, mc.patch_size, mc.num_windows)
            step = self.trainer.global_step
            # Use a step-local generator so the scale choice is deterministic and DDP-consistent
            # without reseeding the process-global RNG on every batch.
            scale = random.Random(step).choice(scales)
            with torch.no_grad():
                samples.tensors = F.interpolate(samples.tensors, size=scale, mode="bilinear", align_corners=False)
                samples.mask = (
                    F.interpolate(samples.mask.unsqueeze(1).float(), size=scale, mode="nearest").squeeze(1).bool()
                )

    def on_train_epoch_start(self) -> None:
        """Reset the per-epoch state and advance any custom batch sampler's epoch.

        The reset state is the accumulated box normalizer and the progress-bar running means.

        Lightning may reuse the module across epochs without calling ``_step_optimizer`` at the boundary (for example
        when an epoch ends mid-accumulation window with a non-divisible batch count). Clearing the accumulator here
        guarantees the manual-optimization path always starts each epoch from a known state, so the first microbatch's
        gradients are scaled by its own box count and not by a stale previous-epoch denominator.

        The box-normalizer reset is a no-op for non-keypoint models because they use Lightning's automatic optimization
        path and never populate ``self._accumulated_box_normalizer``.

        Note: on finite datasets the final-batch fallback in ``_should_step_optimizer`` always flushes a partial
        trailing window, so this reset is the only change needed.  On IterableDatasets (infinite
        ``num_training_batches``) a partial window may survive epoch end with un-stepped gradients; those are
        discarded here and the optimizer is zeroed so the first microbatch of the new epoch starts from a clean state.

        Also forwards the current epoch to ``self.trainer.datamodule.train_batch_sampler`` when
        :meth:`~rfdetr.training.module_data.RFDETRDataModule.build_train_sampler` returned a sampler and it
        exposes ``set_epoch`` (for example :class:`~rfdetr.datasets.multi_source.WeightedMultiSourceBatchSampler`).
        PTL forwards only ``setup``/``teardown``/``on_exception``/``state_dict``/``prepare_data`` to a
        ``LightningDataModule`` — never epoch hooks — so a custom batch sampler's seeded per-epoch reshuffle has
        no other way to advance and would otherwise silently reuse the same shuffle for the entire run.
        """
        self._progress_loss_sums = {}
        self._progress_sample_counts = {}
        if self._accumulated_box_normalizer is not None:
            # Discard any partial accumulation window that survived the epoch boundary
            # (only possible for IterableDatasets where num_training_batches is infinite).
            try:
                opts = self.optimizers()
                for opt in opts if isinstance(opts, list) else [opts]:
                    opt.zero_grad()
            except RuntimeError:
                pass  # Not attached to Trainer (unit-test context); nothing to zero.
        self._accumulated_box_normalizer = None

        try:
            trainer = self.trainer
        except RuntimeError:
            return  # Not attached to Trainer (unit-test context); nothing to forward.
        batch_sampler = getattr(getattr(trainer, "datamodule", None), "train_batch_sampler", None)
        set_epoch = getattr(batch_sampler, "set_epoch", None)
        if callable(set_epoch):
            set_epoch(self.current_epoch)

    def training_step(self, batch: tuple[Any, Any], batch_idx: int) -> Tensor | dict[str, Any]:
        """Compute loss for one training step and log metrics.

        PTL handles AMP (``precision``) without a manual ``GradScaler``. Keypoint models perform manual optimization so
        box-count loss normalization is based on the full accumulated effective batch rather than each microbatch
        independently; detection and segmentation models keep Lightning's automatic optimization path.

        Args:
            batch: Tuple of (NestedTensor samples, list of target dicts).
            batch_idx: Batch index within the epoch.

        Returns:
            Scalar loss tensor by default. When ``compute_train_metrics=True``,
            returns a Lightning-compatible dict containing ``loss`` plus
            detached postprocessed predictions for train mAP logging.
        """
        # A strategy, an overriding batch-start hook or raised accumulation can act after, or without, the first check.
        self._leave_full_step_if_needed(batch)
        samples, targets = batch
        batch_size = len(targets)
        if self._inductor_cudagraphs:
            # Lightning holds the logged loss tensors past this step. Marking the step lets cudagraph
            # trees reuse the previous step's output memory instead of raising "accessing tensor
            # output of CUDAGraphs that has been overwritten by a subsequent run" on the next replay.
            torch.compiler.cudagraph_mark_step_begin()  # type: ignore[no-untyped-call]
        if self._full_step_runner is not None:
            outputs: dict[str, Any] = {}
            loss_dict = self._full_step_runner(samples, targets)
            self._log_learning_rates(self._full_step_runner.optimizer)
            loss_for_backward = None
        else:
            outputs = (
                self._cuda_graph_runner(samples, targets)
                if self._cuda_graph_runner is not None
                else self.model(samples, targets)
            )
            if self._use_manual_optimization:
                loss_dict, raw_loss, normalizer = self._compute_train_losses(outputs, targets)
                loss_for_backward = self._scale_loss_for_accumulation(raw_loss, normalizer)
            else:
                loss_dict = self.criterion(outputs, targets)
                loss_for_backward = None
        weight_dict = self.criterion.weight_dict
        loss: Tensor = torch.stack([loss_dict[k] * weight_dict[k] for k in loss_dict if k in weight_dict]).sum()
        # Automatic optimization path: return the loss unscaled. Lightning divides the returned loss by
        # ``trainer.accumulate_grad_batches`` itself (``ClosureResult.from_training_step_output``) before
        # ``backward()``, so the accumulated gradient already equals the mean over the window; dividing here as
        # well scaled every accumulated gradient by ``1/N**2``. The manual path scales its own backward loss above.
        train_log_sync_dist = bool(self.train_config.train_log_sync_dist)
        train_log_on_step = bool(self.train_config.train_log_on_step)
        if self.train_config.compact_train_metrics:
            train_loss_metrics = self._compact_train_loss_metrics(loss_dict, weight_dict)
            component_on_step = False
        else:
            train_loss_metrics = {f"train/{loss_name}": value for loss_name, value in loss_dict.items()}
            component_on_step = train_log_on_step
        self.log_dict(
            train_loss_metrics,
            on_step=component_on_step,
            on_epoch=True,
            sync_dist=train_log_sync_dist,
            batch_size=batch_size,
        )
        self.log(
            "train/loss",
            loss,
            prog_bar=True,
            on_step=train_log_on_step,
            on_epoch=True,
            sync_dist=train_log_sync_dist,
            batch_size=batch_size,
        )
        self._log_train_progress_metrics(loss, loss_dict, batch_size=batch_size)
        if self._use_manual_optimization:
            # Only the manual path drives the optimizer itself; Lightning owns it on the
            # automatic path, so fetching it there would touch trainer.strategy for nothing.
            optimizer = self.optimizers()
            if isinstance(optimizer, list):
                optimizer = optimizer[0]
            # loss_for_backward is only None in the automatic-optimization branch above,
            # which is mutually exclusive with _use_manual_optimization.
            assert loss_for_backward is not None
            should_step = self._should_step_optimizer(batch_idx)
            # LightningOptimizer maps sync_grad=False to DDP's no_sync context. Intermediate
            # microbatches accumulate locally; the closing backward reduces the whole window.
            sync_context = (
                optimizer.toggle_model(sync_grad=should_step)
                if isinstance(optimizer, LightningOptimizer)
                else nullcontext()
            )
            with sync_context:
                self.manual_backward(loss_for_backward)
            if should_step:
                self._step_optimizer(optimizer)
        if self.train_config.compute_train_metrics:
            with torch.no_grad():
                orig_sizes = torch.stack([t["orig_size"] for t in targets])
                # Slice to group-0 queries only — mirrors the eval-mode path in
                # lwdetr.py that trims refpoint_embed to [:num_queries]. Without
                # this, training mode emits group_detr×num_queries queries (e.g.
                # 13×300=3900) and postprocess top-k selection draws from all
                # groups, producing OKS/mAP values ~50× below true accuracy.
                nq = self.model_config.num_queries
                # Only include tensor-valued keys — pred_masks is a dict in
                # train mode (sparse_forward) and postprocess cannot handle it.
                inference_outputs = {
                    k: v[:, :nq] if v.ndim >= 2 else v
                    for k, v in outputs.items()
                    if k in ("pred_logits", "pred_boxes", "pred_masks", "pred_keypoints") and isinstance(v, Tensor)
                }
                results = self.postprocess(inference_outputs, orig_sizes)
            return {
                "loss": loss.detach() if self._use_manual_optimization else loss,
                "results": self._detach_results(results),
                "targets": targets,
            }
        return loss.detach() if self._use_manual_optimization else loss

    def _aux_aggregate_map(self, loss_dict: dict[str, Tensor], weight_dict: dict[str, float]) -> dict[str, str | None]:
        """Return the memoized ``loss_name -> aggregate train/ key`` map for the current loss_dict keys.

        The classification only depends on ``loss_dict``'s key set and ``weight_dict`` membership, both
        fixed by model architecture, so it is safe to compute once and cache across microbatches; it is
        recomputed only if the observed key set changes.

        Args:
            loss_dict: Per-term loss values for the current microbatch.
            weight_dict: Criterion-defined mapping of weighted loss-term names to their weights.

        Returns:
            Mapping from each ``loss_dict`` key to its ``train/<base>_aux`` aggregate key, or ``None``
            when the key should be logged individually.
        """
        keys = frozenset(loss_dict)
        if self._aux_aggregate_cache is None or self._aux_aggregate_cache_keys != keys:
            aggregate_map: dict[str, str | None] = {}
            for loss_name in loss_dict:
                base_name, separator, suffix = loss_name.rpartition("_")
                is_layer_suffixed = separator and (suffix.isdigit() or suffix == "enc")
                # Only weight_dict members are genuine per-layer loss terms; diagnostics such as
                # cardinality_error are never weighted, so they always fall through to individual logging.
                aggregate_map[loss_name] = (
                    f"train/{base_name}_aux" if is_layer_suffixed and loss_name in weight_dict else None
                )
            self._aux_aggregate_cache = aggregate_map
            self._aux_aggregate_cache_keys = keys
        return self._aux_aggregate_cache

    def _compact_train_loss_metrics(
        self, loss_dict: dict[str, Tensor], weight_dict: dict[str, float]
    ) -> dict[str, Tensor]:
        """Aggregate per-layer auxiliary loss terms into one ``train/<term>_aux`` tensor per base loss.

        Args:
            loss_dict: Per-term loss values for the current microbatch.
            weight_dict: Criterion-defined mapping of weighted loss-term names to their weights.

        Returns:
            Mapping of ``train/`` metric names to tensors, ready for ``self.log_dict``.
        """
        aggregate_map = self._aux_aggregate_map(loss_dict, weight_dict)
        grouped: dict[str, list[Tensor]] = {}
        train_loss_metrics: dict[str, Tensor] = {}
        for loss_name, value in loss_dict.items():
            aggregate_name = aggregate_map[loss_name]
            if aggregate_name is None:
                train_loss_metrics[f"train/{loss_name}"] = value
            else:
                grouped.setdefault(aggregate_name, []).append(value)
        for aggregate_name, values in grouped.items():
            train_loss_metrics[aggregate_name] = torch.stack(values).sum()
        return train_loss_metrics

    def _compute_train_losses(
        self, outputs: dict[str, Tensor], targets: list[dict[str, Tensor]]
    ) -> tuple[dict[str, Tensor], Tensor, Tensor]:
        """Compute normalized losses for logging and raw weighted loss for backward.

        Args:
            outputs: Model output dictionary.
            targets: Target dictionaries for the current batch.

        Returns:
            A tuple of normalized loss dictionary, unnormalized weighted loss numerator, and box normalizer.
        """
        weight_dict = self.criterion.weight_dict
        if not getattr(self.criterion, "supports_loss_normalizer_override", False):
            raise ValueError(
                f"{type(self.criterion).__name__}.supports_loss_normalizer_override is False; "
                "manual optimization (keypoint models) requires a criterion that accepts a "
                "num_boxes keyword argument. Set supports_loss_normalizer_override = True on "
                "your criterion subclass and implement the num_boxes parameter in forward()."
            )
        normalizer = self.criterion.num_boxes_for_targets(outputs, targets)
        numerator_loss_dict = self.criterion(outputs, targets, num_boxes=torch.ones_like(normalizer))
        # Keys in weight_dict are loss terms whose criterion implementation divides by num_boxes
        # (so passing num_boxes=1.0 yields raw numerators that we divide by normalizer here).
        # Keys outside weight_dict (e.g. "class_error", "cardinality_error") are diagnostics
        # that do NOT divide by num_boxes internally — they are passed through unchanged.
        # If a future loss term divides by num_boxes AND is omitted from weight_dict, its
        # logged value will be on a different scale than the keypoint path; verify when adding
        # new criterion terms.
        loss_dict = {
            key: value / normalizer if key in weight_dict else value for key, value in numerator_loss_dict.items()
        }
        raw_loss = sum(numerator_loss_dict[k] * weight_dict[k] for k in numerator_loss_dict if k in weight_dict)
        return loss_dict, raw_loss, normalizer

    def on_train_epoch_end(self) -> None:
        """Step epoch-interval (non-plateau) schedulers on the manual-optimization path.

        The automatic-optimization path leaves scheduler stepping entirely to Lightning; only the manual keypoint loop
        steps schedulers itself.
        """
        if self.automatic_optimization or self._lr_scheduler_interval != "epoch":
            return
        scheduler = self._current_lr_scheduler()
        if scheduler is None or isinstance(scheduler, ReduceLROnPlateau):
            return
        scheduler.step()

    def on_validation_epoch_start(self) -> None:
        """Resolve the validation-loss policy for this epoch, announcing an ``"auto"`` skip the first time it happens.

        The resolution is cached here — unconditionally, before every early return below — because ``validation_step``
        reads it on every batch while it depends only on configuration that cannot change mid-epoch.

        The consumer scan behind ``compute_val_loss="auto"`` only sees programmatic consumers — a plateau scheduler or a
        monitoring callback. It cannot see a human reading a ``val/loss`` curve out of ``metrics.csv``, TensorBoard, or
        Weights & Biases, who would otherwise find the curve silently gone. Stating the resolution once, on the first
        real validation epoch of the global-zero rank, gives that reader the knob to turn.
        """
        self._resolved_compute_val_loss = self._resolve_should_compute_val_loss()
        if self._logged_val_loss_skip_notice or self.train_config.compute_val_loss != "auto":
            return
        # The sanity-check pass runs before training and leaves the flag unset, so the first real epoch still logs.
        if getattr(self.trainer, "sanity_checking", False) or not getattr(self.trainer, "is_global_zero", True):
            return
        if self._resolved_compute_val_loss:
            return
        self._logged_val_loss_skip_notice = True
        logger.info(
            "Skipping validation-loss computation: compute_val_loss='auto' found no scheduler or callback monitoring "
            "'val/loss', so no 'val/loss' metric is logged this run. Set compute_val_loss=True to log it every "
            "validation epoch (for example to read the curve from metrics.csv, TensorBoard, or Weights & Biases)."
        )

    def on_validation_epoch_end(self) -> None:
        """Step ``ReduceLROnPlateau`` from the monitored metric on the manual-optimization path.

        The automatic-optimization path lets Lightning feed the monitored metric; the manual keypoint loop must read it
        from ``trainer.callback_metrics`` and step the scheduler itself. The pre-training sanity-check validation is
        skipped so plateau patience/cooldown bookkeeping is not seeded from the untrained model.
        """
        # build_trainer() defaults num_sanity_val_steps=0, so trainer.sanity_checking is False for
        # RFDETR.train() users by default; this half of the guard stays live only for direct
        # build_trainer() callers who explicitly re-enable sanity validation.
        if self.automatic_optimization or self.trainer.sanity_checking:
            return
        scheduler = self._current_lr_scheduler()
        if not isinstance(scheduler, ReduceLROnPlateau):
            return
        monitor = self._lr_scheduler_monitor or "val/loss"
        metric = self.trainer.callback_metrics.get(monitor)
        if metric is None:
            # Warn-and-continue would let the LR never reduce while training silently proceeds. Fail loud instead,
            # mirroring Lightning's strict-monitor behavior on the automatic-optimization path.
            raise RuntimeError(
                f"ReduceLROnPlateau monitor {monitor!r} was not found in callback_metrics, so the learning rate "
                "would never be reduced. Ensure the monitored metric is logged every validation epoch (e.g. set "
                "compute_val_loss=True for the default 'val/loss' monitor), or set lr_scheduler_monitor to a metric "
                "that is produced."
            )
        scheduler.step(metric)

    @staticmethod
    def _detach_results(results: list[dict[str, Tensor]]) -> list[dict[str, Tensor]]:
        """Detach postprocessed result tensors before handing them to callbacks.

        Args:
            results: Per-image postprocessed prediction dictionaries.

        Returns:
            Per-image dictionaries with tensor values detached from the graph.
        """
        return [
            {key: value.detach() if torch.is_tensor(value) else value for key, value in result.items()}
            for result in results
        ]

    def _log_train_progress_metrics(self, loss: Tensor, loss_dict: dict[str, Tensor], *, batch_size: int) -> None:
        """Log the epoch running mean of the convergence metrics shown on the progress bar.

        Each term shows the mean of every step since the epoch started, weighted by batch size, so one noisy batch
        does not hide the trend. The sums stay on the device and are detached, so this adds no host sync. With
        ``train_log_on_step=True`` every term is logged per batch and no running sums are kept.

        Args:
            loss: Unscaled aggregate training loss.
            loss_dict: Raw criterion loss dictionary.
            batch_size: Current batch size, used as the weight of this step in the running mean.
        """
        # When ``train_log_on_step`` is True, the ``train/loss`` call in ``training_step``
        # logs with ``on_step=True, on_epoch=True``; Lightning forks that into
        # ``train/loss_step`` + ``train/loss_epoch``, and ``train/loss_step`` already
        # shows the per-batch aggregate on the bar. ``train_log_on_step=True`` asks for per-step values,
        # so every progress term is logged per batch in that mode.
        train_log_on_step = bool(self.train_config.train_log_on_step)
        progress_values: dict[str, Tensor] = {}
        if not train_log_on_step:
            progress_values["loss"] = loss
        for loss_name, progress_name in _TRAIN_PROGRESS_LOSS_ALIASES.items():
            value = loss_dict.get(loss_name)
            if value is not None:
                progress_values[progress_name] = value
        for progress_name, value in progress_values.items():
            if not train_log_on_step:
                # float32 accumulation: a low-precision running sum drifts over thousands of steps.
                weighted = value.detach().float() * batch_size
                running_sum = self._progress_loss_sums.get(progress_name)
                total = weighted if running_sum is None else running_sum + weighted
                self._progress_loss_sums[progress_name] = total
                sample_count = self._progress_sample_counts.get(progress_name, 0) + batch_size
                self._progress_sample_counts[progress_name] = sample_count
                value = total / sample_count
            self.log(
                progress_name,
                value,
                prog_bar=True,
                logger=False,
                on_step=True,
                on_epoch=False,
                batch_size=batch_size,
            )

    def _log_val_loss_metrics(self, loss: Tensor, loss_dict: dict[str, Tensor], *, batch_size: int) -> None:
        """Log aggregate and component validation losses.

        Args:
            loss: Aggregate weighted validation loss.
            loss_dict: Raw criterion loss dictionary.
            batch_size: Current batch size used by Lightning for metric reduction metadata.
        """
        self.log_dict(
            {f"val/{k}": v for k, v in loss_dict.items()},
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=batch_size,
        )
        self.log("val/loss", loss, prog_bar=True, on_epoch=True, sync_dist=True, batch_size=batch_size)

    def _resolve_eval_model(self) -> Any:
        """Return the model to forward through for validation.

        Validation evaluates one model by default: the EMA-averaged weights when EMA is available,
        because those are the weights best-checkpoint selection ships. Forwarding through them here
        replaces the second, duplicate base+EMA forward pass ``COCOEvalCallback`` would otherwise run
        every validation batch (see issue 416). ``TrainConfig.eval_base_model`` opts back in to that
        comparison: the base model is forwarded here and ``COCOEvalCallback`` runs the EMA pass.

        Falls back to the base model when EMA is enabled but not yet warmed up (e.g. the very first
        validation epoch, before ``RFDETREMACallback.setup`` has built its averaged model), or when
        this module isn't attached to a ``Trainer`` at all (``LightningModule.trainer`` raises
        ``RuntimeError`` rather than returning ``None`` when unattached — e.g. ``validation_step``
        called directly outside ``Trainer.fit``/``Trainer.validate``). The same fallback covers
        ``use_ema=False``, where no EMA callback exists and the base model is the selected model.

        Uses the same ``_get_ema_inner_module`` helper as ``COCOEvalCallback`` (see
        ``coco_eval.py``) so both consumers resolve the EMA-averaged detection net through one
        shared code path instead of independently duck-typing ``RFDETREMACallback``.

        Returns:
            The EMA-averaged inner module's underlying detection net when it is the selected model and
            available, else the base model.
        """
        if self.train_config.eval_base_model:
            return self.model
        try:
            callbacks = getattr(self.trainer, "callbacks", [])
        except RuntimeError:
            return self.model
        for callback in callbacks:
            ema_inner = _get_ema_inner_module(callback)
            if ema_inner is not None:
                return ema_inner.model
        return self.model

    def _eval_forward(self, model: Any, samples: Any, *, for_loss: bool) -> Any:
        """Forward an eval batch, asking a segmentation model for every layer's masks only when a loss follows.

        In eval mode ``LWDETR`` computes the segmentation masks of the last decoder layer alone, which is all the
        postprocessor reads. The criterion also reads the auxiliary-layer and encoder-proposal masks, so a loss on
        eval outputs passes ``all_layer_masks=True`` to a model with a segmentation head. Any other model, such as a
        detection ``LWDETR`` or a stand-in whose forward takes the images alone, is called exactly as before.

        Args:
            model: The model to forward through: the base model, its ``torch.compile`` wrapper or the EMA model.
            samples: The batched images.
            for_loss: Whether the criterion runs on the returned outputs.

        Returns:
            The model outputs.
        """
        if for_loss and getattr(model, "segmentation_head", None) is not None:
            return model(samples, all_layer_masks=True)
        return model(samples)

    def validation_step(self, batch: tuple[Any, Any], batch_idx: int) -> dict[str, Any]:
        """Run forward pass and postprocess for one validation step.

        Returns raw results and targets so ``COCOEvalCallback`` can accumulate them across the epoch via
        ``on_validation_batch_end``.

        Args:
            batch: Tuple of (NestedTensor samples, list of target dicts).
            batch_idx: Batch index within the validation epoch.

        Returns:
            Dict with postprocessed ``results``, ``targets`` and optional segmentation ``mask_geometry``.
        """
        samples, targets = batch
        if self._inductor_cudagraphs:
            # Same reason as in training_step: with eval_base_model=True or use_ema=False the
            # compiled model runs here and records its own eval-mode graph.
            torch.compiler.cudagraph_mark_step_begin()  # type: ignore[no-untyped-call]
        compute_loss = self._should_compute_val_loss
        outputs = self._eval_forward(self._resolve_eval_model(), samples, for_loss=compute_loss)
        if compute_loss:
            loss_dict = self.criterion(outputs, targets)
            weight_dict = self.criterion.weight_dict
            loss = sum(loss_dict[k] * weight_dict[k] for k in loss_dict if k in weight_dict)
            self._log_val_loss_metrics(loss, loss_dict, batch_size=len(targets))

        orig_sizes = torch.stack([t["orig_size"] for t in targets])
        results, mask_geometry = _postprocess_eval_batch(self.postprocess, outputs, orig_sizes, samples)
        batch_result = {"results": results, "targets": targets}
        if mask_geometry is not None:
            batch_result["mask_geometry"] = mask_geometry
        return batch_result

    @property
    def _validation_loss_is_monitored(self) -> bool:
        """Return whether a configured scheduler or callback consumes ``val/loss``.

        ``_lr_scheduler_monitor`` is set only after a concrete ``ReduceLROnPlateau`` scheduler is instantiated. Callback
        inspection keeps the ``"auto"`` policy compatible with PTL-native checkpoint or early stopping callbacks
        supplied through ``build_trainer(..., callbacks=...)``.

        RF-DETR's own callbacks are not covered by the PTL-native ``monitor`` attribute alone: ``BestModelCallback`` and
        ``RFDETREarlyStopping`` track two metrics at once and keep their real targets in ``_monitor_regular`` /
        ``_monitor_ema`` (``RFDETREarlyStopping.monitor`` is a synthetic key it injects itself), so all three attributes
        are inspected.
        """
        if self._lr_scheduler_monitor == "val/loss":
            return True
        try:
            callbacks = getattr(self.trainer, "callbacks", [])
        except RuntimeError:
            return False
        return any(
            "val/loss"
            in {
                getattr(callback, "monitor", None),
                getattr(callback, "_monitor_regular", None),
                getattr(callback, "_monitor_ema", None),
            }
            for callback in callbacks
        )

    def _resolve_should_compute_val_loss(self) -> bool:
        """Resolve whether validation should calculate loss for the current configuration.

        Returns:
            ``True`` when the loss is requested outright, or when the ``"auto"`` policy finds a ``val/loss`` consumer.
        """
        if self.train_config.compute_val_loss is True:
            return True
        return self.train_config.compute_val_loss == "auto" and self._validation_loss_is_monitored

    @property
    def _should_compute_val_loss(self) -> bool:
        """Return whether validation should calculate loss, reusing the resolution cached for this epoch.

        ``validation_step`` reads this once per batch while the ``"auto"`` policy resolution walks every configured
        callback, so ``on_validation_epoch_start`` resolves it once per validation epoch and caches the result here.
        The cache stays unset until that hook runs: a ``validation_step`` called directly, with no ``Trainer`` driving
        the loop, resolves the live configuration rather than reading a value frozen before the trainer was attached.
        """
        if self._resolved_compute_val_loss is not None:
            return self._resolved_compute_val_loss
        return self._resolve_should_compute_val_loss()

    def test_step(self, batch: tuple[Any, Any], batch_idx: int) -> dict[str, Any]:
        """Run forward pass and postprocess for one test step.

        Mirrors :meth:`validation_step` so ``COCOEvalCallback`` can accumulate results via ``on_test_batch_end`` when
        ``trainer.test()`` is called (e.g. from :class:`~rfdetr.training.callbacks.BestModelCallback` at end of
        training).

        Args:
            batch: Tuple of (NestedTensor samples, list of target dicts).
            batch_idx: Batch index within the test epoch.

        Returns:
            Dict with postprocessed ``results``, ``targets`` and optional segmentation ``mask_geometry``.
        """
        samples, targets = batch
        compute_loss = self.train_config.compute_test_loss
        outputs = self._eval_forward(self.model, samples, for_loss=compute_loss)
        if compute_loss:
            loss_dict = self.criterion(outputs, targets)
            weight_dict = self.criterion.weight_dict
            loss = sum(loss_dict[k] * weight_dict[k] for k in loss_dict if k in weight_dict)
            self.log("test/loss", loss, sync_dist=True, batch_size=len(targets))

        orig_sizes = torch.stack([t["orig_size"] for t in targets])
        results, mask_geometry = _postprocess_eval_batch(self.postprocess, outputs, orig_sizes, samples)
        batch_result = {"results": results, "targets": targets}
        if mask_geometry is not None:
            batch_result["mask_geometry"] = mask_geometry
        return batch_result

    def predict_step(self, batch: tuple[Any, Any], batch_idx: int, dataloader_idx: int = 0) -> Any:
        """Run inference on a preprocessed batch and return postprocessed results.

        Args:
            batch: Tuple of (NestedTensor samples, list of target dicts).
            batch_idx: Batch index.
            dataloader_idx: Index of the predict dataloader.

        Returns:
            Postprocessed detection results from ``PostProcess``. In a padded segmentation batch the built-in
            postprocessor takes each image's masks from its own part of the canvas, as validation and test do.
        """
        samples, targets = batch
        with torch.no_grad():
            outputs = self.model(samples)
        orig_sizes = torch.stack([t["orig_size"] for t in targets])
        results, _ = _postprocess_eval_batch(self.postprocess, outputs, orig_sizes, samples)
        return results

    def _warn_if_stem_frozen(self) -> None:
        """Warn when the patch embedding of a multi-channel model is frozen, so its stem filters are not trained.

        Runs after the stem has its final width, so it reports the state training starts from, whether the filters were
        adapted from a 3-channel stem or loaded from a checkpoint of an already widened model.  Does nothing for a
        3-channel model.
        """
        num_channels = self.model_config.num_channels
        if num_channels == 3:
            return
        if not _patch_embeddings(self.model).projection.weight.requires_grad:
            logger.warning(
                "The patch embedding is frozen (freeze_encoder or backbone_lora), so its filters for "
                "num_channels=%d are not trained.",
                num_channels,
            )

    def reinitialize_detection_head(self, num_classes: int) -> None:
        """Reinitialize the detection head for a new class count.

        Args:
            num_classes: New number of classes (excluding background).
        """
        self.model.reinitialize_detection_head(num_classes)
