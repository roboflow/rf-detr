# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Auto-batch probing: find a safe micro-batch size before training.

Probe assumptions (worst-case so training does not OOM):
- Resolution: Use the model resolution or the largest multi-scale size for fixed-shape resizing. For aspect-preserving
  resizing, use the largest padded batch unless a later per-batch resize can produce a larger area.
- Targets: Memory grows with number of targets per image. We use
  auto_batch_max_targets_per_image (config) to synthesize that many targets per image so the probe reflects worst-case
  matcher and loss memory. Keypoint models get fully visible keypoints on every target, in the criterion's schema.
- EMA: When use_ema is True, an EMA copy of the model is kept in memory. We
  apply auto_batch_ema_headroom (e.g. 0.7) to the probed batch size so the effective safe batch leaves room for the EMA
  model.
- Device: the probe measures the GPU the process trains on, the entry of the run's devices at the process's local rank
  (see _auto_batch_probe_device), with the model moved there for the probe and back afterwards.
- Optimizer state: AdamW allocates exp_avg/exp_avg_sq lazily, on its first
  step() rather than at construction, each the same size as the trainable parameters -- so the combined state is 2x
  that size, 3x with amsgrad. The probe runs a shadow AdamW step (see _build_shadow_optimizer) so that memory is part
  of the estimate instead of first appearing on training's own first optimizer step. Only AdamW-shaped optimizers are
  modeled this way (see _is_adamw_shaped); anything else gets the runtime warning in resolve_auto_batch_config.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.distributed as dist
from pytorch_lightning import Callback, LightningModule, Trainer

from rfdetr._config_resolve import (
    _cuda_bf16_supported_on_devices,
    _cuda_native_bf16_on_devices,
    _cuda_training_device_indices,
)
from rfdetr.config import ModelConfig, MultiScale, TrainConfig, _resolve_amp_dtype
from rfdetr.datasets._coco_transforms import _COCO_MAX_SIZE, compute_multi_scale_scales
from rfdetr.models import build_criterion_from_config
from rfdetr.training._optimizer_factory import _is_builtin_fused_adamw
from rfdetr.training.trainer import _accelerator_resolves_to_xla
from rfdetr.utilities.distributed import _launcher_local_rank
from rfdetr.utilities.logger import get_logger
from rfdetr.utilities.shapes import as_pair
from rfdetr.utilities.tensors import NestedTensor, _resize_nested_batch, _round_up_to_multiple

if TYPE_CHECKING:
    from rfdetr.training.module_model import RFDETRModelModule

logger = get_logger()


@dataclass(frozen=True)
class AutoBatchResult:
    """Result of auto-batch probing: safe micro-batch size and recommended grad accumulation.

    Attributes:
        safe_micro_batch: Per-device batch size that fits in memory for one train step.
        recommended_grad_accum_steps: Steps to accumulate to reach target effective batch.
        effective_batch_size: safe_micro_batch * recommended_grad_accum_steps.
        device_name: Human-readable GPU name used for probing.
    """

    safe_micro_batch: int
    recommended_grad_accum_steps: int
    effective_batch_size: int
    device_name: str


def _is_cuda_oom(exc: BaseException) -> bool:
    message = str(exc).lower()
    return "out of memory" in message or "cuda error: out of memory" in message


def _make_synthetic_batch(
    micro_batch_size: int,
    resolution: int | tuple[int, int],
    device: torch.device,
    num_classes: int,
    segmentation_head: bool = False,
    max_targets_per_image: int = 1,
    num_channels: int = 3,
    num_keypoints_per_class: Sequence[int] | None = None,
) -> tuple[NestedTensor, list[dict[str, torch.Tensor]]]:
    """Build a minimal (samples, targets) batch for probing.

    Uses max_targets_per_image targets per image so memory reflects worst-case matcher and loss.

    Args:
        micro_batch_size: Number of images in the batch.
        resolution: Image size in pixels: a side length (square) or a ``(height, width)`` pair.
        device: Device the batch is allocated on.
        num_classes: Number of classes; picks the synthetic label when there is no keypoint schema.
        segmentation_head: If True, each target includes "masks" of shape (max_targets_per_image, height, width).
        max_targets_per_image: Number of synthetic targets per image.
        num_channels: Number of image channels.
        num_keypoints_per_class: The criterion's keypoint schema, or ``None`` for a model without keypoints. When
            given, each target includes "keypoints" of shape (max_targets_per_image, max(num_keypoints_per_class), 3),
            padded to the largest class the way the datasets pad them, and every target is labelled with the first
            class that has that many keypoints, all of them visible: slot 0 of ``[17]``, slot 1 of the
            background-first ``[0, 17]``.

    Returns:
        The random images as a ``NestedTensor`` and one target dict per image.

    Examples:
        >>> _, targets = _make_synthetic_batch(1, 32, torch.device("cpu"), 1, num_keypoints_per_class=[0, 17])
        >>> targets[0]["labels"].tolist(), tuple(targets[0]["keypoints"].shape)
        ([1], (1, 17, 3))
    """
    height, width = as_pair(resolution)
    tensors = torch.randn(micro_batch_size, num_channels, height, width, device=device)
    mask = torch.zeros(micro_batch_size, height, width, dtype=torch.bool, device=device)
    samples = NestedTensor(tensors, mask)

    max_label = max(0, num_classes - 1)
    label = min(1, max_label)
    n = max(1, max_targets_per_image)
    keypoints: torch.Tensor | None = None
    if num_keypoints_per_class:
        # The keypoint loss only scores the keypoints of the target's own class, and a class with none (the
        # background slot of [0, 17]) would leave it with nothing to measure.
        max_keypoints = max(num_keypoints_per_class)
        label = list(num_keypoints_per_class).index(max_keypoints)
        # Normalized x, y inside the synthetic box below, visibility 2 (labelled and visible).
        coords = torch.linspace(0.45, 0.55, max_keypoints, device=device)
        keypoints = torch.stack([coords, coords, torch.full_like(coords, 2.0)], dim=-1).expand(n, max_keypoints, 3)
    targets: list[dict[str, torch.Tensor]] = []
    for idx in range(micro_batch_size):
        # Replicate one box/label n times so matcher and loss see n targets per image.
        boxes = torch.tensor([[0.5, 0.5, 0.2, 0.2]], dtype=torch.float32, device=device).expand(n, 4)
        labels = torch.tensor([label], dtype=torch.int64, device=device).expand(n)
        iscrowd = torch.zeros(n, dtype=torch.int64, device=device)
        area = torch.full((n,), 0.04, dtype=torch.float32, device=device)
        t: dict[str, torch.Tensor] = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor(idx, dtype=torch.int64, device=device),
            "orig_size": torch.tensor([height, width], dtype=torch.int64, device=device),
            "size": torch.tensor([height, width], dtype=torch.int64, device=device),
            "iscrowd": iscrowd,
            "area": area,
        }
        if segmentation_head:
            t["masks"] = torch.zeros(n, height, width, dtype=torch.bool, device=device)
        if keypoints is not None:
            t["keypoints"] = keypoints
        targets.append(t)
    return samples, targets


def _is_adamw_shaped(optimizer_cfg: object) -> bool:
    """Return whether a configured optimizer allocates the same per-parameter state as ``torch.optim.AdamW``.

    Deliberately broader than ``_optimizer_factory._is_builtin_fused_adamw``, which answers a different question (does
    this config select RF-DETR's managed fused-kernel path?) and must stay narrow. For a memory estimate the only
    thing that matters is whether the real optimizer keeps ``exp_avg``/``exp_avg_sq`` per parameter, which a dotted
    path importing ``torch.optim.AdamW`` does just as much as the built-in ``"adamw"`` short name.

    Args:
        optimizer_cfg: The ``TrainConfig.optimizer`` value; a callable's state layout is unknowable here, so it
            reports ``False``.

    Returns:
        ``True`` for the ``"adamw"`` short name (case-insensitive) and for a dotted path naming ``torch.optim.AdamW``.

    Examples:
        >>> _is_adamw_shaped("AdamW")
        True
        >>> _is_adamw_shaped("torch.optim.AdamW")
        True
        >>> _is_adamw_shaped("torch.optim.SGD")
        False
    """
    if not isinstance(optimizer_cfg, str):
        return False
    name = optimizer_cfg.strip()
    if "." in name:
        # A dotted value is an import path, so it has to match one exactly: capitalization is part of the attribute
        # name, and "torch.optim.adamw" alone names the module rather than the class.
        return name in {"torch.optim.AdamW", "torch.optim.adamw.AdamW"}
    return name.lower() == "adamw"


def _build_shadow_optimizer(
    trainable_params: list[torch.nn.Parameter],
    lr: float,
    weight_decay: float,
    optimizer_kwargs: dict[str, Any] | None = None,
    fused: bool | None = None,
) -> tuple[torch.optim.Optimizer, list[torch.Tensor]]:
    """Build an AdamW optimizer over throwaway tensors shaped like ``trainable_params``, for probing optimizer-state
    memory without ever writing to the real model's weights.

    ``optimizer.step()`` needs to run against *some* set of parameters to allocate
    AdamW's per-parameter state (``exp_avg``/``exp_avg_sq``), but running it against the real model's own
    parameters would apply a real (garbage, synthetic-data-derived) gradient update to weights that
    may already hold a loaded pretrained checkpoint -- corrupting them before training even starts.
    The shadow tensors this returns are separate GPU allocations of the same shape/dtype, so the
    optimizer state they accumulate costs the same memory as the real optimizer eventually would,
    without the update ever touching a real parameter.

    That separateness is also what this design costs: the shadow copies are allocated alongside the
    model's own already-resident parameters, so the probe holds one extra copy of the trainable
    parameters that real training never holds. On the non-fused path (amp off, fp16, or
    ``fused_optimizer=False``) there is a second, transient divergence: the shadow optimizer steps a
    single parameter group, so ``_foreach_sqrt`` builds one whole-model-sized temporary, where real
    training's per-layer-group parameter dicts (``get_param_dict``, ``_module_optim.py``) keep that
    temporary per-group. Both make the probe stricter than the run it sizes rather than more
    permissive, and the transient one does not arise at all whenever the probe runs fused -- the
    common bf16-on-CUDA default.

    Args:
        trainable_params: The real model parameters being probed for (only used for shape/dtype/device).
        lr: Learning rate for the shadow optimizer (does not affect state tensor size).
        weight_decay: Weight decay for the shadow optimizer (does not affect state tensor size).
        optimizer_kwargs: Extra AdamW kwargs from ``train_config.optimizer_kwargs`` (e.g. ``amsgrad=True``,
            which adds a third ``max_exp_avg_sq`` state buffer). Only meaningful when the real training run
            uses an AdamW-shaped optimizer (see ``_is_adamw_shaped``) -- pass ``None`` otherwise, since these
            kwargs are AdamW-specific and would raise for a different optimizer class. Keys given here override
            ``lr``/``weight_decay``/``fused`` below: on the dotted-path config (``"torch.optim.AdamW"``)
            ``configure_optimizers`` builds the real optimizer from this dict alone, injecting no lr or
            weight_decay of its own (``_module_optim.py``), so this dict is where that run's real values live.
        fused: Whether to build a fused AdamW, matching ``RFDETRModelModule._use_fused_optimizer`` for the real
            optimizer (``_module_optim.py``). The fused and foreach/single-tensor implementations differ in
            step-time temporary memory, so leaving this unset (``None``, torch's own default selection) can
            make the probe's memory profile diverge from the real optimizer's -- in either direction.

    Returns:
        The shadow optimizer and the list of shadow tensors it steps, in the same order as
        ``trainable_params`` so gradients can be paired up by index before each ``step()``.

    Raises:
        TypeError: If ``optimizer_kwargs`` carries an argument ``torch.optim.AdamW`` does not accept.
    """
    # No requires_grad: nothing here is ever backpropagated through. torch.optim only asks its params to be
    # leaves (zeros_like already returns one) and step() runs under no_grad, so the flag would buy nothing.
    shadow_params = [torch.zeros_like(p) for p in trainable_params]
    # Merge rather than splat both sets side by side: a dotted-path config keeps its lr/weight_decay/fused inside
    # optimizer_kwargs (see the Args note above), so passing them separately would raise "got multiple values for
    # keyword argument". The caller's dict wins, since that is what the real optimizer will be built with.
    adamw_kwargs: dict[str, Any] = {"lr": lr, "weight_decay": weight_decay, "fused": fused}
    adamw_kwargs.update(optimizer_kwargs or {})
    try:
        optimizer = torch.optim.AdamW(shadow_params, **adamw_kwargs)
    except TypeError as exc:
        raise TypeError(
            f"Failed to initialize the auto-batch probe's shadow 'adamw' optimizer: {exc}. "
            "Check optimizer_kwargs for arguments supported by torch.optim.AdamW."
        ) from exc
    return optimizer, shadow_params


def _probe_step(
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    micro_batch_size: int,
    resolution: int | tuple[int, int],
    device: torch.device,
    num_classes: int,
    amp: bool,
    *,
    trainable_params: list[torch.nn.Parameter],
    shadow_optimizer: torch.optim.Optimizer,
    shadow_params: list[torch.Tensor],
    segmentation_head: bool = False,
    max_targets_per_image: int = 1,
    num_channels: int = 3,
    autocast_dtype: torch.dtype | None = None,
    warn_missing_grads: bool = False,
    collated_resolution: tuple[int, int] | None = None,
) -> bool:
    """Run one forward + loss + backward + shadow optimizer step; return True if successful, False on OOM.

    The shadow step matters for the memory estimate, not just for realism: AdamW (and most stateful optimizers) allocate
    their per-parameter state (``exp_avg``/``exp_avg_sq``, each the same size as the parameter itself) lazily, on the
    first ``step()`` call -- forward+backward alone never touches that allocation.
    ``shadow_optimizer``/``shadow_params`` are built once by the caller and reused across every probe iteration, so this
    first call is the only one that pays the allocation; every later iteration (larger candidate batch sizes) competes
    for GPU memory against that already-resident state, the same way a real second-and-later training step would. The
    shadow tensors, not the real model parameters, receive the update, so this never mutates the model being probed.

    ``warn_missing_grads`` asks this step to report parameters the synthetic batch never reached: AdamW allocates state
    only for parameters that carry a gradient, so those are absent from the estimate. The caller sets it for the first
    step only (every later iteration would recount the same parameters), and the report is emitted only if that step
    goes on to succeed.

    Args:
        model: The model to probe; already in train mode, and left untouched apart from its gradients.
        criterion: The loss criterion (must match model output and target format). When it runs the "keypoints"
            loss, the synthetic targets carry keypoints in its ``num_keypoints_per_class`` schema.
        micro_batch_size: Per-device batch size to attempt in this single step.
        resolution: Input spatial size for the synthetic images: a side length (square) or ``(height, width)``.
        device: CUDA device the synthetic batch is allocated on.
        num_classes: Number of classes; picks the synthetic label when the criterion has no keypoint schema.
        amp: Whether to run the forward under autocast.
        trainable_params: The model's ``requires_grad`` parameters, in the order ``shadow_params`` was built from --
            index i of one must correspond to index i of the other, which the aliasing loop asserts.
        shadow_optimizer: The AdamW built over ``shadow_params``; stepped here so its state is allocated and stays
            resident for later iterations.
        shadow_params: Throwaway tensors mirroring ``trainable_params``, which take the update in their place.
        segmentation_head: If True, synthetic targets include "masks" so loss_masks is exercised.
        max_targets_per_image: Number of synthetic targets per image (worst-case matcher and loss memory).
        num_channels: Number of input image channels for the synthetic images.
        autocast_dtype: Explicit autocast dtype; ``None`` leaves torch's own default for the device.
        warn_missing_grads: Whether to report parameters that received no gradient (see above). Off by default so
            only the caller's chosen step reports.
        collated_resolution: Padded canvas before a per-batch resize, when it differs from the forward grid.

    Returns:
        True if the step ran to completion, False if it hit a CUDA OOM (the signal that this ``micro_batch_size``
        does not fit). Any other RuntimeError propagates.
    """
    try:
        model.zero_grad(set_to_none=True)
        criterion.zero_grad(set_to_none=True)
        # Taken from the criterion rather than passed in: it is what reads target["keypoints"], so every caller of
        # the probe builds keypoint targets in the schema the loss and matcher use.
        keypoint_schema = None
        if "keypoints" in getattr(criterion, "losses", ()):
            keypoint_schema = getattr(criterion, "num_keypoints_per_class", None)
        samples, targets = _make_synthetic_batch(
            micro_batch_size=micro_batch_size,
            resolution=collated_resolution or resolution,
            device=device,
            num_classes=num_classes,
            segmentation_head=segmentation_head,
            max_targets_per_image=max_targets_per_image,
            num_channels=num_channels,
            num_keypoints_per_class=keypoint_schema,
        )

        if collated_resolution is not None:
            # Training interpolates the padded GPU input before forward and leaves canvas-sized targets intact.
            _resize_nested_batch(samples, resolution)

        autocast_kwargs: dict[str, Any] = {"device_type": "cuda", "enabled": amp}
        if autocast_dtype is not None:
            autocast_kwargs["dtype"] = autocast_dtype
        with torch.autocast(**autocast_kwargs):
            outputs = model(samples, targets)
            if getattr(criterion, "supports_loss_normalizer_override", False):
                # Each rank searches independently; loss normalization must not synchronize probe steps.
                groups = getattr(criterion, "group_detr", 1) if criterion.training else 1
                if getattr(criterion, "sum_group_losses", False):
                    groups = 1
                local_boxes = max(1, sum(len(target["labels"]) for target in targets) * groups)
                loss_dict = cast("dict[str, torch.Tensor]", criterion(outputs, targets, num_boxes=local_boxes))
            else:
                loss_dict = cast("dict[str, torch.Tensor]", criterion(outputs, targets))
            weight_dict = cast("dict[str, float]", criterion.weight_dict)
            weighted_losses = [loss_dict[name] * weight_dict[name] for name in loss_dict if name in weight_dict]
            if not weighted_losses:
                raise RuntimeError(
                    "auto-batch probe could not build weighted losses: no overlap between criterion loss_dict and "
                    "weight_dict keys.",
                )
            loss = torch.stack(weighted_losses).sum()

        if not torch.isfinite(loss):
            raise RuntimeError("auto-batch probe produced a non-finite training loss.")

        torch.autograd.backward(loss)
        # Alias (not copy) each real parameter's freshly populated .grad onto its shadow counterpart:
        # AdamW.step() only reads .grad, so sharing the tensor is enough to drive a real state update
        # without allocating a second copy of every gradient.
        for shadow_p, real_p in zip(shadow_params, trainable_params, strict=True):
            shadow_p.grad = real_p.grad
        missing_grads = sum(1 for real_p in trainable_params if real_p.grad is None) if warn_missing_grads else 0
        try:
            shadow_optimizer.step()
        finally:
            # Drop the alias whether step() succeeded or raised (e.g. OOM inside AdamW's own state
            # allocation): shadow_p.grad is the only remaining reference to real_p's gradient tensor
            # once model.zero_grad() below clears real_p.grad, so leaving it set on an OOM would keep
            # that tensor resident -- unreachable by empty_cache() -- through every later probe
            # iteration for the rest of this search, not just the next one.
            for shadow_p in shadow_params:
                shadow_p.grad = None
        model.zero_grad(set_to_none=True)
        criterion.zero_grad(set_to_none=True)
        if missing_grads:
            logger.warning(
                "[auto-batch] %d/%d trainable params received no gradient from the synthetic probe batch; their "
                "optimizer state is not modeled, so the returned batch size may be too permissive.",
                missing_grads,
                len(trainable_params),
            )
        return True
    except RuntimeError as exc:
        if _is_cuda_oom(exc):
            torch.cuda.empty_cache()
            return False
        raise


def probe_max_micro_batch(
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    resolution: int | tuple[int, int],
    device: torch.device,
    num_classes: int,
    amp: bool,
    segmentation_head: bool = False,
    max_targets_per_image: int = 1,
    safety_margin: float = 0.9,
    max_micro_batch: int = 128,
    num_channels: int = 3,
    autocast_dtype: torch.dtype | None = None,
    optimizer_lr: float = 1e-4,
    optimizer_weight_decay: float = 1e-4,
    optimizer_kwargs: dict[str, Any] | None = None,
    optimizer_fused: bool | None = None,
    *,
    collated_resolution: tuple[int, int] | None = None,
) -> int:
    """Find the largest per-device batch size that fits in memory for one train step.

    Uses exponential search (1, 2, 4, ...) up to the first failure, then binary search between the last successful size
    and the first failure to get the exact maximum. The returned value is floor(max_ok * safety_margin), so
    safety_margin in (0, 1] scales down the result for headroom (e.g. 0.9 keeps 10% margin).

    Every probe iteration also runs a shadow AdamW step (see ``_build_shadow_optimizer``): forward and
    backward alone never trigger the ``exp_avg``/``exp_avg_sq`` state AdamW allocates lazily on its
    first real ``step()`` -- each buffer the same size as the trainable parameters themselves, so the
    combined state is 2x that size (3x with ``amsgrad``) -- so a probe that skipped this would report a
    batch size that fits forward+backward but can still OOM training on its first real optimizer step.

    Args:
        model: The model to probe (will be set to train mode).
        criterion: The loss criterion (must match model output and target format).
        resolution: Input spatial size: a side length (square) or ``(height, width)``.
        device: CUDA device to run on.
        num_classes: Number of classes; picks the synthetic label when the criterion has no keypoint schema.
        amp: Whether to use autocast for the forward.
        segmentation_head: If True, synthetic targets include "masks" for loss_masks.
        max_targets_per_image: Number of synthetic targets per image (worst-case memory).
        safety_margin: Fraction of max batch to return (0 < safety_margin <= 1).
        max_micro_batch: Cap on batch size to try.
        num_channels: Number of input image channels (for synthetic probe images).
        optimizer_lr: Learning rate for the shadow AdamW optimizer used to size its state (does not
            affect the state tensors' shape/size, only included so the shadow optimizer is
            constructible without a training config on hand). Not derived from ``train_config``:
            ``resolve_auto_batch_config`` leaves this and ``optimizer_weight_decay`` at their defaults,
            since neither changes the memory the probe measures.
        optimizer_weight_decay: Weight decay for the shadow AdamW optimizer (same caveat as ``optimizer_lr``).
        optimizer_kwargs: Extra AdamW kwargs from ``train_config.optimizer_kwargs`` (e.g. ``amsgrad=True``).
            Pass only when the real run uses the built-in ``"adamw"`` path -- see ``_build_shadow_optimizer``.
        optimizer_fused: Whether the real training run will use fused AdamW (mirrors
            ``RFDETRModelModule._use_fused_optimizer``). Forwarded to ``_build_shadow_optimizer`` so the shadow
            optimizer's step-time temporary memory matches the real one's, since fused and foreach/single-tensor
            AdamW allocate different amounts of scratch memory during ``step()``.
        collated_resolution: Padded canvas before a per-batch resize, if the probe should include that resize.

    Returns:
        Safe micro-batch size (>= 1).

    Raises:
        RuntimeError: If device is not CUDA or if micro_batch_size=1 already fails (OOM).
        ValueError: If max_micro_batch < 1 or safety_margin not in (0, 1].
    """
    if device.type != "cuda":
        raise RuntimeError("auto-batch probing currently supports CUDA only.")
    if max_micro_batch < 1:
        raise ValueError("max_micro_batch must be >= 1.")
    if not (0 < safety_margin <= 1.0):
        raise ValueError("safety_margin must be in (0, 1].")

    model_training = model.training
    criterion_training = criterion.training

    shadow_optimizer: torch.optim.Optimizer | None = None
    shadow_params: list[torch.Tensor] | None = None
    try:
        model.train()
        criterion.train()

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        if not trainable_params:
            raise RuntimeError(
                "auto-batch probing requires at least one trainable parameter; every model parameter has "
                "requires_grad=False."
            )
        try:
            shadow_optimizer, shadow_params = _build_shadow_optimizer(
                trainable_params, optimizer_lr, optimizer_weight_decay, optimizer_kwargs, optimizer_fused
            )
        except RuntimeError as exc:
            if not _is_cuda_oom(exc):
                raise
            # Without this the first thing a user sees is a bare CUDA OOM from inside torch.zeros_like,
            # with nothing tying it to auto-batch probing or naming a lever to pull.
            raise RuntimeError(
                "auto-batch probe ran out of memory allocating the shadow optimizer's parameter copies, before "
                "any micro_batch_size was tried; that allocation needs one extra copy of the trainable "
                "parameters. Try freeing GPU memory, lowering resolution, or enabling gradient_checkpointing."
            ) from exc

        # Armed until one step actually completes: only a successful step proves its gradients were the
        # real ones, and every step after it would recount the same parameters.
        warn_missing_grads = True

        def _probe(candidate_size: int) -> bool:
            nonlocal warn_missing_grads
            ok = _probe_step(
                model,
                criterion,
                candidate_size,
                resolution,
                device,
                num_classes,
                amp,
                trainable_params=trainable_params,
                shadow_optimizer=shadow_optimizer,
                shadow_params=shadow_params,
                segmentation_head=segmentation_head,
                max_targets_per_image=max_targets_per_image,
                num_channels=num_channels,
                autocast_dtype=autocast_dtype,
                warn_missing_grads=warn_missing_grads,
                collated_resolution=collated_resolution,
            )
            if ok:
                warn_missing_grads = False
            return ok

        # shadow_optimizer.step() allocates AdamW's exp_avg/exp_avg_sq state lazily, on its first-ever
        # call. That first call is necessarily made without the state resident yet -- unlike every real
        # training step from the second one onward, which always runs forward+backward with that state
        # already occupying memory. So a lone success at micro_batch_size=1 only proves the batch fits
        # *before* the state exists; it says nothing about whether it still fits once the state is
        # resident, which matters because the exponential search below can terminate immediately (if
        # candidate=2 already fails) without ever re-probing batch=1 under that steady-state condition.
        # Probe batch=1 twice up front so its own "safe" verdict is measured the same way every other
        # candidate's is: with the state already resident.
        if not _probe(1):
            raise RuntimeError(
                "auto-batch probe failed at micro_batch_size=1. "
                "Try lowering resolution or enabling gradient_checkpointing."
            )
        if not _probe(1):
            raise RuntimeError(
                "auto-batch probe failed at micro_batch_size=1 once optimizer state is resident. "
                "Try lowering resolution or enabling gradient_checkpointing."
            )

        lower_ok = 1
        candidate = 2
        upper_fail = None

        while candidate <= max_micro_batch:
            if _probe(candidate):
                lower_ok = candidate
                candidate *= 2
            else:
                upper_fail = candidate
                break

        if upper_fail is None:
            upper_fail = max_micro_batch + 1

        lo = lower_ok + 1
        hi = min(upper_fail - 1, max_micro_batch)
        while lo <= hi:
            mid = (lo + hi) // 2
            if _probe(mid):
                lower_ok = mid
                lo = mid + 1
            else:
                hi = mid - 1

        # safe_micro_batch <= lower_ok always, since safety_margin <= 1.0.
        safe_micro_batch = max(1, math.floor(lower_ok * safety_margin))
        return safe_micro_batch
    finally:
        model.train(model_training)
        criterion.train(criterion_training)
        model.zero_grad(set_to_none=True)
        criterion.zero_grad(set_to_none=True)
        # Drop the shadow state's last references before empty_cache(), while this frame is still alive
        # and would otherwise keep both names bound: only already-unreferenced memory can be returned to
        # the driver, so releasing them after the call would free nothing this call gets to see.
        # The guards are not about `del` legality -- deleting a None-bound name is fine -- but about the
        # closure: `_probe` captures both names, so an unconditional `del` reads as an undefined
        # reference to it (ruff F821), and rebinding to None instead costs mypy's narrowing at the same
        # spot. Conditional deletes are the one form both accept; keep them conditional.
        if shadow_optimizer is not None:
            del shadow_optimizer
        if shadow_params is not None:
            del shadow_params
        torch.cuda.empty_cache()


def recommend_grad_accum_steps(safe_micro_batch: int, target_effective_batch: int) -> int:
    """Recommend gradient accumulation steps to reach target effective batch size.

    Args:
        safe_micro_batch: Per-step batch size that fits in memory.
        target_effective_batch: Desired effective batch (micro_batch * accum_steps).

    Returns:
        ceil(target_effective_batch / safe_micro_batch), at least 1.

    Raises:
        ValueError: If either argument is < 1.
    """
    if safe_micro_batch < 1:
        raise ValueError("safe_micro_batch must be >= 1.")
    if target_effective_batch < 1:
        raise ValueError("target_effective_batch must be >= 1.")
    return max(1, math.ceil(target_effective_batch / safe_micro_batch))


def _require_cuda_auto_batch(accelerator: str | None) -> None:
    """Reject probing when Lightning will not use a CUDA device."""
    if (
        not torch.cuda.is_available()
        or (accelerator or "auto").lower() not in ("auto", "gpu", "cuda")
        or _accelerator_resolves_to_xla(accelerator or "auto")
    ):
        raise RuntimeError("batch_size='auto' requires a CUDA device for probing in v1.")


def _auto_batch_probe_device(accelerator: str | None, devices: int | str | Sequence[int]) -> torch.device:
    """Return the CUDA device this process trains on, which the ``batch_size="auto"`` probe has to measure.

    Lightning trains each process on the entry of ``devices`` at the process's local rank, and makes that GPU the
    current CUDA device only inside ``trainer.fit()``. The probe runs before that, while the current device is still
    ``cuda:0`` in every process, so it reads the same entry the trainer will: ``RFDETR.train(device="cuda:1")``, which
    forwards ``devices=[1]``, probes ``cuda:1``, and the process at local rank 1 of a ``devices=2`` run probes
    ``cuda:1``.

    Args:
        accelerator: The Lightning ``accelerator`` value the run trains with; ``None`` reads as ``"auto"``.
        devices: The Lightning ``devices`` value the run trains on.

    Returns:
        The CUDA device to probe. When ``devices`` names no visible GPU at this process's local rank, the current
        device, as before; the trainer then rejects ``devices`` itself.

    Raises:
        RuntimeError: If CUDA is unavailable or the run trains on another accelerator, such as ``device="cpu"``.

    Examples:
        >>> from unittest.mock import patch
        >>> with (
        ...     patch("torch.cuda.is_available", return_value=True),
        ...     patch("torch.cuda.device_count", return_value=2),
        ...     patch.dict("os.environ", {}, clear=True),
        ... ):
        ...     _auto_batch_probe_device("gpu", [1]), _auto_batch_probe_device("auto", 1)
        (device(type='cuda', index=1), device(type='cuda', index=0))
        >>> with (
        ...     patch("torch.cuda.is_available", return_value=True),
        ...     patch("torch.cuda.device_count", return_value=2),
        ...     patch.dict("os.environ", {"LOCAL_RANK": "1"}),
        ... ):
        ...     _auto_batch_probe_device("auto", 2)
        device(type='cuda', index=1)
    """
    _require_cuda_auto_batch(accelerator)
    indices = _cuda_training_device_indices(devices)
    local_rank = _launcher_local_rank()
    if local_rank < len(indices):
        return torch.device("cuda", indices[local_rank])
    return torch.device("cuda", torch.cuda.current_device())


def resolve_auto_batch_config(
    model_context: Any,
    model_config: ModelConfig,
    train_config: TrainConfig,
    safety_margin: float = 0.9,
    max_micro_batch: int = 128,
    devices: int | str | Sequence[int] | None = None,
    probe_device: torch.device | None = None,
) -> AutoBatchResult:
    """Resolve batch_size='auto' into concrete batch_size and grad_accum_steps using a probe.

    Expects model_context to have attributes: .device (torch.device) and .model (nn.Module). Runs probe_max_micro_batch
    on the current model/criterion, then recommend_grad_accum_steps using train_config.auto_batch_target_effective. Logs
    device, segmentation flag, resolution, and the chosen values; also logs that the probe is train-step-only and that
    eval/test may use more memory.

    The optimizer-state memory the probe accounts for (see probe_max_micro_batch) is always modeled as AdamW's, since
    that is the only optimizer the shadow step builds. When train_config.optimizer selects something that is not
    AdamW-shaped (e.g. "sgd", a pytorch-optimizer name, or a custom callable -- all supported by configure_optimizers;
    see _is_adamw_shaped for what still counts as AdamW), this logs a warning: the real optimizer's state memory may
    differ from AdamW's, so the resulting batch size can be too conservative or too permissive. Also re-derives whether
    the real run will use fused AdamW (see
    RFDETRModelModule._use_fused_optimizer) so the shadow optimizer's step-time temporary memory matches it --
    fused and foreach/single-tensor AdamW have different scratch-memory profiles during step().

    Args:
        model_context: Object with .device and .model (e.g. RFDETR.model from get_model()).
        model_config: Architecture config (resolution, num_classes, segmentation_head).
        train_config: Training config (auto_batch_target_effective, amp_dtype); batch_size should be "auto".
        safety_margin: Fraction of max batch to use (passed to probe_max_micro_batch).
        max_micro_batch: Upper bound on batch size to try (passed to probe_max_micro_batch).
        devices: The Lightning ``devices`` value the run trains on, as passed to ``build_trainer``; ``None`` uses
            ``train_config.devices``. Both bf16 answers come from those GPUs, as the trainer picks its precision:
            amp_dtype='auto' probes in bf16 only when every one of them has native bf16, and an explicit
            amp_dtype='bf16' only when every one of them supports bf16 at all.
        probe_device: The CUDA device to probe, which must hold ``model_context.model``; ``None`` uses
            ``model_context.device``. ``RFDETR.train`` passes the GPU the process trains on, from
            ``_auto_batch_probe_device``.

    Returns:
        AutoBatchResult with safe_micro_batch, recommended_grad_accum_steps, effective_batch_size, and device_name.

    Raises:
        RuntimeError: If CUDA is not available or the probed device is not CUDA.
    """
    device = model_context.device if probe_device is None else probe_device
    if not torch.cuda.is_available() or device.type != "cuda":
        raise RuntimeError("batch_size='auto' requires a CUDA device for probing in v1.")

    patch_size = getattr(model_config, "patch_size", 14)
    num_windows = getattr(model_config, "num_windows", 4)
    multi_scale = MultiScale.from_value(getattr(train_config, "multi_scale", False))
    if multi_scale is not MultiScale.OFF:
        expanded_scales = getattr(train_config, "expanded_scales", True)
        scales = compute_multi_scale_scales(
            model_config.resolution,
            expanded_scales,
            patch_size,
            num_windows,
        )
        # The worst case is the scale with the largest area, whether scales are side lengths or (height, width).
        probe_resolution = (
            max(scales, key=lambda scale: math.prod(as_pair(scale))) if scales else model_config.resolution
        )
    else:
        probe_resolution = model_config.resolution

    collated_resolution = None
    if not getattr(train_config, "square_resize_div_64", True):
        # Portrait and landscape images can reach the long-side cap on opposite axes before collation.
        padded_side = _round_up_to_multiple(_COCO_MAX_SIZE, patch_size * num_windows)
        padded_resolution = (padded_side, padded_side)
        if multi_scale is MultiScale.PER_BATCH:
            collated_resolution = padded_resolution
        else:
            probe_resolution = padded_resolution

    max_targets_per_image = getattr(train_config, "auto_batch_max_targets_per_image", 100)
    pad_targets_to = getattr(train_config, "pad_targets_to", None)
    if pad_targets_to is not None:
        # With fixed-size target padding the count is not a worst-case guess any more, it is exactly
        # what every image will carry -- so probe that instead of the generic ceiling, which is both
        # too pessimistic for a small pad size and too optimistic for one above the default.
        max_targets_per_image = pad_targets_to

    optimizer_cfg = getattr(train_config, "optimizer", "adamw")
    # Whether the real optimizer's *state* is AdamW-shaped -- a broader question than which optimizer
    # gets RF-DETR's fused kernel (derived separately below from _is_builtin_fused_adamw), so this uses
    # its own local predicate: "torch.optim.AdamW" allocates exactly the state the shadow models, while
    # never being eligible for the managed fused path.
    is_adamw_shaped = _is_adamw_shaped(optimizer_cfg)
    if is_adamw_shaped:
        # Same kwargs configure_optimizers passes to the real AdamW (_module_optim.py); forwarding
        # them here matters because some (e.g. amsgrad=True) add a third per-parameter state buffer
        # that the shadow optimizer would otherwise silently miss.
        shadow_optimizer_kwargs = getattr(train_config, "optimizer_kwargs", {})
    else:
        shadow_optimizer_kwargs = None
        logger.warning(
            "[auto-batch] optimizer=%r does not allocate AdamW-shaped state; the probe only models AdamW's "
            "exp_avg/exp_avg_sq optimizer-state memory (see _build_shadow_optimizer), so this "
            "batch-size estimate may be too conservative or too permissive for the optimizer "
            "actually configured for training.",
            optimizer_cfg,
        )

    criterion, _ = build_criterion_from_config(model_config, train_config)
    criterion = criterion.to(device)

    amp_dtype_str = _resolve_amp_dtype(model_config, train_config, warn_legacy=False)
    amp_enabled = amp_dtype_str is not None
    if amp_enabled:
        # Both bf16 branches below ask about the GPUs the run trains on, from the same devices value the trainer reads.
        training_devices = getattr(train_config, "devices", 1) if devices is None else devices
        if amp_dtype_str == "fp16":
            probe_autocast_dtype: torch.dtype | None = torch.float16
        elif amp_dtype_str == "bf16":
            # Explicit bf16 is honoured even when those GPUs only emulate it (see trainer.py's _resolve_precision)
            bf16_supported = _cuda_bf16_supported_on_devices(training_devices)
            probe_autocast_dtype = torch.bfloat16 if bf16_supported else torch.float16
        else:
            # "auto" uses bf16 only when every GPU the run trains on has native bf16 (Ampere+), fp16 otherwise;
            # the trainer decides the same way from the same devices value.
            native_bf16 = _cuda_native_bf16_on_devices(training_devices)
            probe_autocast_dtype = torch.bfloat16 if native_bf16 else torch.float16
    else:
        probe_autocast_dtype = None

    # Mirrors RFDETRModelModule._use_fused_optimizer (_module_optim.py), which build_trainer's
    # real AdamW reads at construction time -- but that Lightning module doesn't exist yet at
    # probe time, so re-derive its two conditions instead of calling it directly: (1) the
    # built-in "adamw" path, which is _is_builtin_fused_adamw's own narrow question and stays on
    # that predicate rather than the broader state-shape one above -- only the short name reaches
    # the managed fused kernel, so a dotted-path config must not be silently upgraded to fused --
    # and (2) the resolved precision is a bf16 variant, which for this function's CUDA-only
    # autocast resolution above is exactly the case where probe_autocast_dtype came out to
    # torch.bfloat16 (see trainer.py's _resolve_precision: bf16-mixed for amp_dtype "auto" on CUDA with native bf16,
    # or for amp_dtype "bf16" on CUDA with any bf16 support; the same inputs probe_autocast_dtype was derived from).
    use_fused_optimizer = (
        _is_builtin_fused_adamw(optimizer_cfg)
        and bool(getattr(model_config, "fused_optimizer", True))
        and probe_autocast_dtype is torch.bfloat16
    )

    safe_micro_batch = probe_max_micro_batch(
        model=model_context.model,
        criterion=criterion,
        resolution=probe_resolution,
        device=device,
        num_classes=model_config.num_classes,
        amp=amp_enabled,
        segmentation_head=model_config.segmentation_head,
        max_targets_per_image=max_targets_per_image,
        safety_margin=safety_margin,
        max_micro_batch=max_micro_batch,
        num_channels=getattr(model_config, "num_channels", 3),
        autocast_dtype=probe_autocast_dtype,
        optimizer_kwargs=shadow_optimizer_kwargs,
        optimizer_fused=use_fused_optimizer,
        collated_resolution=collated_resolution,
    )

    use_ema = getattr(train_config, "use_ema", False)
    if use_ema:
        headroom = getattr(train_config, "auto_batch_ema_headroom", 0.7)
        safe_micro_batch = max(1, math.floor(safe_micro_batch * headroom))
        logger.info("[auto-batch] Applied EMA headroom (%.2f): safe_micro_batch=%s", headroom, safe_micro_batch)

    # Infer world size from the PTL device syntax so a global target remains stable when the
    # trainer selects multiple CUDA devices from an automatic or comma-separated specification.
    devices = getattr(train_config, "devices", None)
    num_nodes = getattr(train_config, "num_nodes", 1)
    if isinstance(devices, int) and isinstance(num_nodes, int):
        device_count = torch.cuda.device_count() if devices == -1 and torch.cuda.is_available() else devices
        world_size = max(1, device_count * num_nodes)
    elif isinstance(devices, str) and isinstance(num_nodes, int):
        devices_name = devices.strip().lower()
        if devices_name in ("auto", "-1"):
            device_count = torch.cuda.device_count() if torch.cuda.is_available() else 1
        elif devices_name.isdigit():
            device_count = int(devices_name)
        elif "," in devices_name:
            device_count = len([entry for entry in devices_name.split(",") if entry.strip()])
        else:
            device_count = 1
        world_size = max(1, device_count * num_nodes)
    else:
        world_size = 1

    # Interpret auto_batch_target_effective as a global target and derive a per-device target
    target_effective_global = train_config.auto_batch_target_effective
    if world_size > 1:
        target_effective_per_device = max(1, math.ceil(target_effective_global / world_size))
    else:
        target_effective_per_device = target_effective_global

    grad_accum_steps = recommend_grad_accum_steps(safe_micro_batch, target_effective_per_device)
    effective_batch_size_per_device = safe_micro_batch * grad_accum_steps
    global_effective_batch_size = effective_batch_size_per_device * world_size
    device_name = torch.cuda.get_device_name(device)

    logger.info(
        "[auto-batch] device=%s (%s) world_size=%s segmentation=%s probe_resolution=%s max_targets_per_image=%s",
        device,
        device_name,
        world_size,
        model_config.segmentation_head,
        probe_resolution,
        max_targets_per_image,
    )
    logger.info(
        "[auto-batch] safe_micro_batch=%s grad_accum_steps=%s effective_batch_per_device=%s global_effective_batch=%s",
        safe_micro_batch,
        grad_accum_steps,
        effective_batch_size_per_device,
        global_effective_batch_size,
    )
    logger.info("[auto-batch] This probe estimates train-step-safe micro-batch only.")
    logger.info("[auto-batch] Validation/test (especially segmentation mask eval) may require more memory.")

    return AutoBatchResult(
        safe_micro_batch=safe_micro_batch,
        recommended_grad_accum_steps=grad_accum_steps,
        effective_batch_size=effective_batch_size_per_device,
        device_name=device_name,
    )


class _DistributedAutoBatch(Callback):
    """Resolve one training batch after Lightning initializes the DDP workers."""

    def __init__(self, devices: Sequence[int] | None, class_names: list[str] | None) -> None:
        self.devices = devices
        self.class_names = class_names

    def setup(self, trainer: Trainer, pl_module: LightningModule, stage: str) -> None:
        """Probe locally and apply the smallest safe batch before loaders and optimizers are built."""
        module = cast("RFDETRModelModule", pl_module)
        config = module.train_config
        if stage != "fit" or config.batch_size != "auto":
            return

        from rfdetr.detr._training import _save_dataset_grids, _save_training_config

        device = trainer.strategy.root_device
        if device.type != "cuda" or not dist.is_initialized() or trainer.world_size < 2:
            raise RuntimeError("Distributed auto-batch requires an initialized multi-rank CUDA process group.")
        # Reserve the collective buffer before the memory probe. Zero means a rank failed.
        collective_device = device if dist.get_backend() == "nccl" else torch.device("cpu")
        safe_batch = torch.zeros((), dtype=torch.int64, device=collective_device)
        try:
            with torch.cuda.device(device), torch.random.fork_rng(devices=[device.index]):
                # Probe a copy before DDP wraps the real model. This isolates probe gradients and mutable buffers.
                model = copy.deepcopy(getattr(module.model, "_orig_mod", module.model)).to(device)
                try:
                    result = resolve_auto_batch_config(
                        SimpleNamespace(model=model, device=device),
                        module.model_config,
                        config,
                        devices=self.devices,
                        probe_device=device,
                    )
                    safe_batch.fill_(result.safe_micro_batch)
                finally:
                    del model
        except Exception:
            logger.exception("[auto-batch] Probe failed on rank %s", trainer.global_rank)
            safe_batch.zero_()

        dist.all_reduce(safe_batch, op=dist.ReduceOp.MIN)
        batch = int(safe_batch.item())
        if batch < 1:
            raise RuntimeError("Auto-batch probing failed on at least one rank. See the rank logs or set batch_size.")
        target_per_rank = math.ceil(config.auto_batch_target_effective / trainer.world_size)
        config.batch_size = batch
        config.grad_accum_steps = recommend_grad_accum_steps(batch, target_per_rank)
        if module.automatic_optimization:
            trainer.accumulate_grad_batches = config.grad_accum_steps

        if trainer.is_global_zero:
            logger.info(
                "[auto-batch] Agreed batch_size=%s and grad_accum_steps=%s across %s ranks",
                batch,
                config.grad_accum_steps,
                trainer.world_size,
            )
            _save_training_config(config, module.model_config, self.class_names)
            datamodule = getattr(trainer, "datamodule", None)
            if config.save_dataset_grids and datamodule is not None:
                _save_dataset_grids(datamodule, config.output_dir)
