# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Single-device CUDA graph for a fixed-resolution supervised detection update."""

from __future__ import annotations

import importlib
import sys
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, cast

import torch
from torch import Tensor, nn
from torch.optim.swa_utils import AveragedModel

from rfdetr.models._captured_detection import PackedDetectionLoss, pack_targets
from rfdetr.utilities.logger import get_logger
from rfdetr.utilities.tensors import NestedTensor

if TYPE_CHECKING:
    from rfdetr.models.criterion import SetCriterion

logger = get_logger()


class FullStepGraph:
    """Replay the forward, assignment, loss, backward, clipping, AdamW, and optional EMA as one update.

    Warm-up is an ordinary training step. Recording the next step enqueues no kernels until its first replay, so
    compiling, recording, and rebuilding for a larger target buffer never add updates. Logging and schedules stay in
    Lightning; the current LR for every group is supplied as graph data. Only the current capture is retained.

    Each replay reads the current learning rate. The runner copies AdamW's other group settings (weight decay, betas,
    eps) at construction, and :meth:`optimizer_changed` reports a later change to them. Each recording uses the
    criterion's loss weights at recording time. Changing those weights leaves an existing graph unchanged but affects
    the next recording, including after target capacity grows.
    """

    @staticmethod
    def backend_available(device: torch.device) -> bool:
        """Check for the CUDA, compiler and Triton capabilities used by the full-step path."""
        if device.type != "cuda" or sys.platform != "linux" or torch.version.hip is not None:
            return False
        if torch.cuda.get_device_capability(device)[0] < 7:
            return False
        if not hasattr(torch, "_assert_async"):
            return False
        try:
            language = importlib.import_module("triton.language")
        except (ImportError, OSError):
            return False
        return hasattr(language, "range")

    def __init__(
        self,
        model: nn.Module,
        criterion: SetCriterion,
        optimizer: torch.optim.AdamW,
        clip_norm: float,
        scaler: Any | None,
        ema: AveragedModel | None,
        ema_parameters: Iterable[Tensor],
        ema_buffers: Iterable[Tensor],
        ema_decay: float,
        ema_tau: int,
        *,
        autocast_dtype: torch.dtype | None,
    ) -> None:
        """Create the runner after device placement and checkpoint restoration.

        Args:
            model: Live native detector on the training device.
            criterion: Criterion supplying the matcher configuration and per-exit weights.
            optimizer: Trainer-owned AdamW with its restored state and scheduled parameter groups.
            clip_norm: Maximum global gradient norm. Zero disables clipping.
            scaler: Lightning's FP16 scaler, or None for BF16 and FP32.
            ema: Callback's averaged model, or None when EMA is disabled.
            ema_parameters: Live module parameters in the averaged model's registration order.
            ema_buffers: Live buffers in the averaged model's registration order.
            ema_decay: Asymptotic EMA decay.
            ema_tau: Positive warm-up time constant in updates. Nonpositive values use constant decay.
            autocast_dtype: Lightning’s mixed-precision dtype, or None for FP32.
        """
        self.criterion = criterion
        self.optimizer = optimizer
        self.clip_norm = clip_norm
        self.scaler = scaler
        self.ema = ema
        self.ema_decay = ema_decay
        self.ema_tau = ema_tau
        self.device = next(model.parameters()).device
        self.params = [parameter for group in optimizer.param_groups for parameter in group["params"]]
        #: Live training setup this runner was built from, recorded by its owner to notice a later replacement.
        self.bindings: dict[str, Any] = {}
        self.rates = torch.empty(len(optimizer.param_groups), device=self.device)
        self._last_rates: tuple[float, ...] = ()
        self._optimizer_settings = self._settings(optimizer)
        self._groups = []
        for group, settings, rate in zip(
            optimizer.param_groups, self._optimizer_settings, self.rates.unbind(), strict=True
        ):
            # Capture owns the copied settings. The scheduler still controls the device learning rates.
            self._groups.append({**group, **settings, "lr": rate, "fused": True, "foreach": None, "capturable": True})
        for state in optimizer.state.values():
            if "step" in state:
                state["step"] = state["step"].to(self.device)
        self._optimizer_layout = self._layout(optimizer)
        if ema is not None:
            # AveragedModel defaults this counter to CPU, even when its parameters are already on CUDA.
            ema.n_averaged = ema.n_averaged.to(self.device)
        # Read once after checkpoint restoration, outside any graph. The first warm-up copies weights exactly.
        self._first_ema = ema is not None and ema.n_averaged.item() == 0
        self._averages: dict[torch.dtype, tuple[list[Tensor], list[Tensor]]] = {}
        self._copied_buffers: list[tuple[Tensor, Tensor]] = []
        if ema is not None:
            pairs: list[tuple[Tensor, Tensor]] = list(zip(ema.module.parameters(), ema_parameters, strict=True))
            buffers = list(zip(ema.module.buffers(), ema_buffers, strict=True))
            if ema.use_buffers:
                pairs.extend(buffers)
            else:
                self._copied_buffers = buffers
            for destination, source in pairs:
                destinations, sources = self._averages.setdefault(destination.dtype, ([], []))
                destinations.append(destination.detach())
                sources.append(source.detach())
        options: dict[str, Any] = {"triton.cudagraphs": False}

        # Capture the detector alone; compiling a method bound to this runner would keep its graph alive after fit.
        def detector_forward(images: Tensor, mask: Tensor) -> dict[str, Any]:
            """Run the native detector on a batch and its padding mask."""
            # The detector's input stays FP32 under both mixed precisions. Put the dtype in the compiled
            # graph so PyTorch 2.8's AOT cache cannot reuse an FP16 detector in a subsequent BF16 fit.
            with torch.autocast("cuda", dtype=autocast_dtype, enabled=autocast_dtype is not None):
                return cast(dict[str, Any], model(NestedTensor(images, mask), None))

        self._forward = torch.compile(detector_forward, fullgraph=True, dynamic=False, options=options)
        # Near a tie, fusing across eager BF16 rounding boundaries can change the winning query and every
        # supervised loss. Match the native cost arithmetic without changing detector compilation.
        loss_options = dict(options, emulate_precision_casts=True) if autocast_dtype is torch.bfloat16 else options
        self._packed_loss = PackedDetectionLoss(criterion)
        self._loss = torch.compile(self._packed_loss, fullgraph=True, dynamic=False, options=loss_options)
        self._stream = torch.cuda.Stream(device=self.device)  # type: ignore[no-untyped-call]
        self._graph: torch.cuda.CUDAGraph | None = None
        self._signature: tuple[Any, ...] = ()
        self._capacity = 0
        self._warm = False
        self._found_inf = torch.zeros((), device=self.device)
        self._metrics: dict[str, Tensor] = {}

    @staticmethod
    def _layout(optimizer: torch.optim.Optimizer) -> list[list[tuple[int, ...]]]:
        """List what a recorded update depends on for each parameter in each group.

        That is the parameter's identity, whether it is trained, and the memory of its values and its optimizer state. A
        replay writes to the recorded addresses, so it would miss tensors that replaced them.

        Examples:
            >>> parameter = nn.Parameter(torch.zeros(1))
            >>> layout = FullStepGraph._layout(torch.optim.AdamW([parameter]))
            >>> layout == [[(id(parameter), True, parameter.data_ptr())]]
            True
        """
        return [
            [
                (
                    id(parameter),
                    parameter.requires_grad,
                    parameter.data_ptr(),
                    *(
                        value.data_ptr()
                        for value in optimizer.state.get(parameter, {}).values()
                        if isinstance(value, Tensor)
                    ),
                )
                for parameter in group["params"]
            ]
            for group in optimizer.param_groups
        ]

    @staticmethod
    def _settings(optimizer: torch.optim.Optimizer) -> list[dict[str, Any]]:
        """Copy the settings the optimizer reads from each group, except the learning rate that every replay reads live.

        Tensors are read as numbers, so that one edited in place later differs from the copy. Keys that the optimizer
        does not define, such as a scheduler's ``initial_lr``, are left out.

        Examples:
            >>> group = {"params": [nn.Parameter(torch.zeros(1))], "weight_decay": torch.tensor(0.5), "initial_lr": 1.0}
            >>> settings = FullStepGraph._settings(torch.optim.AdamW([group]))[0]
            >>> settings["betas"], settings["weight_decay"], "lr" in settings, "initial_lr" in settings
            ([0.9, 0.999], 0.5, False, False)
        """

        def as_numbers(value: Any) -> Any:
            """Replace tensors by their values, inside a pair such as the betas too."""
            if isinstance(value, (list, tuple)):
                return [as_numbers(item) for item in value]
            return value.tolist() if isinstance(value, Tensor) else value

        return [
            {name: as_numbers(group[name]) for name in optimizer.defaults if name != "lr"}
            for group in optimizer.param_groups
        ]

    def optimizer_changed(self) -> bool:
        """Report whether a replay would miss a change to the optimizer.

        That is a change to its groups, trained parameters or storage since the last computed update, or to a group
        setting other than the learning rate since this runner was built.
        """
        return (
            self._layout(self.optimizer) != self._optimizer_layout
            or self._settings(self.optimizer) != self._optimizer_settings
        )

    @torch.no_grad()
    def _update_ema(self) -> None:
        """Copy on the first update and thereafter apply the callback's step-indexed decay to its averages.

        Buffers follow the averaged model's use_buffers setting. The callback's counter advances exactly once, including
        on steps where FP16 overflow skipped the optimizer update.
        """
        if self.ema is None:
            return
        count = self.ema.n_averaged
        decay = count.new_full((), self.ema_decay, dtype=torch.float64)
        if self.ema_tau > 0:
            decay = decay * (1 - (-(count.double() + 1) / self.ema_tau).exp())
        for dtype, (destinations, sources) in self._averages.items():
            if self._first_ema:
                for destination, source in zip(destinations, sources, strict=True):
                    destination.copy_(source)
            elif dtype.is_floating_point:
                torch._foreach_mul_(destinations, decay.to(dtype))
                torch._foreach_add_(destinations, torch._foreach_mul(sources, (1 - decay).to(dtype)))
            else:
                for destination, source in zip(destinations, sources):
                    destination.copy_(destination * decay.float() + source * (1 - decay).float())
        for destination, source in self._copied_buffers:
            destination.copy_(source)
        count.add_(1)
        self._first_ema = False

    def _compute(self) -> dict[str, Tensor]:
        """Execute a single update from staged tensors and return detached, unweighted per-exit metrics."""
        self.optimizer.zero_grad(set_to_none=True)
        outputs = self._forward(self._images, self._mask)
        # Reject unsupported shapes before building assignment costs or tracing a ValueError through Dynamo.
        self._packed_loss._check_assignment_offsets(outputs, self._targets)
        losses = self._loss(outputs, self._targets)
        weights = self.criterion.weight_dict
        total = torch.stack([loss * weights[name] for name, loss in losses.items() if name in weights]).sum()
        with torch.autocast("cuda", enabled=False):
            if self.scaler is None:
                total.backward()  # type: ignore[no-untyped-call]
            else:
                self.scaler.scale(total).backward()
                self._found_inf.zero_()
                scale, growth = self.scaler._check_scale_growth_tracker("full-step capture")
                grads = [parameter.grad for parameter in self.params if parameter.grad is not None]
                torch._amp_foreach_non_finite_check_and_unscale_(
                    grads, self._found_inf, scale.double().reciprocal().float()
                )
                self.optimizer.found_inf = self._found_inf  # type: ignore[attr-defined]  # AMP optimizer protocol
            if self.clip_norm > 0:
                nn.utils.clip_grad_norm_(self.params, self.clip_norm)
            # Retain original groups for scheduler/checkpoint compatibility. Only this call uses device LRs.
            original_groups = self.optimizer.param_groups
            self.optimizer.param_groups = self._groups
            try:
                self.optimizer.step()
            finally:
                self.optimizer.param_groups = original_groups
                if self.scaler is not None:
                    del self.optimizer.found_inf  # type: ignore[attr-defined]
            if self.scaler is not None:
                torch._amp_update_scale_(
                    scale,
                    growth,
                    self._found_inf,
                    self.scaler.get_growth_factor(),
                    self.scaler.get_backoff_factor(),
                    self.scaler.get_growth_interval(),
                )
            self._update_ema()
        # AdamW allocates its state in the first update, so note the storage that this update used.
        self._optimizer_layout = self._layout(self.optimizer)
        return {name: loss.detach() for name, loss in losses.items()}

    def __call__(self, samples: NestedTensor, targets: list[dict[str, Tensor]]) -> dict[str, Tensor]:
        """Stage this batch, update the model exactly once, and return caller-owned loss metrics.

        Raises:
            ValueError: If the batch does not have exactly one target per image.
        """
        images, mask = samples.decompose()
        if len(targets) != len(images):
            # Copying a single target into buffers staged for several images would repeat it for each of them.
            raise ValueError(f"Received {len(targets)} targets for {len(images)} images. Expected one per image.")
        if mask is None:
            mask = torch.zeros_like(images[:, 0], dtype=torch.bool)
        needed = max(len(target["labels"]) for target in targets)
        capacity = max(self._capacity, 128, 1 << (max(1, needed) - 1).bit_length())
        packed = pack_targets(targets, capacity)
        signature = (tuple(images.shape), images.dtype, mask.dtype, packed.boxes.dtype, capacity)
        if signature != self._signature:
            self._graph = None
            self._metrics.clear()
            self.optimizer.zero_grad(set_to_none=True)
            self._capacity, self._signature = capacity, signature
            self._images = torch.empty_like(images)
            self._mask = torch.empty_like(mask)
            self._targets = type(packed)(*(torch.empty_like(tensor) for tensor in packed))
            self._warm = False
        self._images.copy_(images)
        self._mask.copy_(mask)
        for destination, source in zip(self._targets, packed):
            destination.copy_(source)
        rates = tuple(float(group["lr"]) for group in self.optimizer.param_groups)
        if rates != self._last_rates:
            self.rates.copy_(torch.tensor(rates))
            self._last_rates = rates
        if not self._warm:
            self._stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self._stream):
                metrics = self._compute()
            torch.cuda.current_stream(self.device).wait_stream(self._stream)
            self._warm = True
            return metrics
        if self._graph is None:
            graph = torch.cuda.CUDAGraph()
            # The data loader's threads keep calling CUDA while this thread records, for example to pin the next batch.
            # The default "global" mode lets such a call invalidate the recording; "thread_local" checks only this one.
            with torch.cuda.graph(graph, stream=self._stream, capture_error_mode="thread_local"):
                metrics = self._compute()
            # Keep the graph only once recording has finished, so a failed recording is never replayed.
            self._graph, self._metrics = graph, metrics
            logger.info(
                "Captured full detection training step for shape %s and %d target slots.", tuple(images.shape), capacity
            )
        self._graph.replay()
        return {name: loss.clone() for name, loss in self._metrics.items()}
