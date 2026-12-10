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
    ) -> None:
        """Create the runner after device placement and checkpoint restoration.

        Args:
            model: Detector on its training device. Its forward pass is compiled and recorded into the graph.
            criterion: Native IA-BCE detection criterion. Its matcher settings define the packed loss, and its
                ``weight_dict`` weights the summed loss.
            optimizer: AdamW whose parameter groups and state are updated in place. Each update runs it with
                ``fused=True``, ``capturable=True`` and the learning rates copied to the device; its ``step`` state is
                moved to the device here.
            clip_norm: Maximum global gradient norm. A value of 0 or less disables clipping.
            scaler: AMP gradient scaler for FP16 loss scaling, or ``None`` when no loss scaling is used.
            ema: Averaged copy of the model updated after every step, or ``None`` to disable the EMA. Its
                ``n_averaged`` counter is moved to the device here.
            ema_parameters: Live model parameters, in the order of ``ema.module.parameters()``.
            ema_buffers: Live model buffers, in the order of ``ema.module.buffers()``. They are averaged when
                ``ema.use_buffers`` is set and copied otherwise.
            ema_decay: Base EMA decay.
            ema_tau: Time constant of the decay warm-up ramp, in updates. A value of 0 or less uses ``ema_decay``
                directly.

        Raises:
            ValueError: If the criterion's matcher is not the built-in Hungarian matcher, IA-BCE is off, or its losses
                are not exactly labels, boxes and cardinality; or if, with an EMA, ``ema_parameters`` or
                ``ema_buffers`` do not pair one to one with ``ema.module``.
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
        self.rates = torch.empty(len(optimizer.param_groups), device=self.device)
        self._last_rates: tuple[float, ...] = ()
        self._groups = []
        for group, rate in zip(optimizer.param_groups, self.rates.unbind()):
            self._groups.append(dict(group, lr=rate, fused=True, foreach=None, capturable=True))
        for state in optimizer.state.values():
            if "step" in state:
                state["step"] = state["step"].to(self.device)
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
            for dst, src in pairs:
                destinations, sources = self._averages.setdefault(dst.dtype, ([], []))
                destinations.append(dst.detach())
                sources.append(src.detach())
        options: dict[str, Any] = {"triton.cudagraphs": False}

        # Capture the detector alone; compiling a method bound to this runner would keep its graph alive after fit.
        def detector_forward(images: Tensor, mask: Tensor) -> dict[str, Any]:
            return cast(dict[str, Any], model(NestedTensor(images, mask), None))

        self._forward = torch.compile(detector_forward, fullgraph=True, dynamic=False, options=options)
        self._loss = torch.compile(PackedDetectionLoss(criterion), fullgraph=True, dynamic=False, options=options)
        self._stream = torch.cuda.Stream(device=self.device)  # type: ignore[no-untyped-call]
        self._graph: torch.cuda.CUDAGraph | None = None
        self._signature: tuple[Any, ...] = ()
        self._capacity = 0
        self._warm = False
        self._found_inf = torch.zeros((), device=self.device)
        self._metrics: dict[str, Tensor] = {}

    @torch.no_grad()
    def _update_ema(self) -> None:
        """Advance the EMA by one update on the device, in place of the EMA callback for this step.

        Without an EMA this does nothing. The decay is ``ema_decay * (1 - exp(-(n + 1) / ema_tau))``, where ``n`` is
        ``ema.n_averaged`` before the update, when ``ema_tau`` is above 0, and ``ema_decay`` otherwise, as in
        :class:`~rfdetr.training.callbacks.ema.RFDETREMACallback`. The first update copies the model exactly when
        ``n_averaged`` was 0 when the runner was created, which is after checkpoint restoration. Later updates blend
        floating tensors as ``average * decay + live * (1 - decay)`` with foreach operations; non-floating tensors are
        blended in float32 and cast back on copy. Buffers are averaged when ``ema.use_buffers`` is set and copied on
        every update otherwise. ``n_averaged`` is incremented on the device, so the update never reads the host and
        can be recorded in the graph.
        """
        if self.ema is None:
            return
        count = self.ema.n_averaged
        decay = count.new_full((), self.ema_decay, dtype=torch.float64)
        # Match the EMA callback: a tau of 0 or less uses ema_decay directly, with no warm-up ramp.
        if self.ema_tau > 0:
            decay = decay * (1 - (-(count.double() + 1) / self.ema_tau).exp())
        for dtype, (destinations, sources) in self._averages.items():
            if self._first_ema:
                for dst, src in zip(destinations, sources, strict=True):
                    dst.copy_(src)
            elif dtype.is_floating_point:
                torch._foreach_mul_(destinations, decay.to(dtype))
                torch._foreach_add_(destinations, torch._foreach_mul(sources, (1 - decay).to(dtype)))
            else:
                for dst, src in zip(destinations, sources):
                    dst.copy_(dst * decay.float() + src * (1 - decay).float())
        for dst, src in self._copied_buffers:
            dst.copy_(src)
        count.add_(1)
        self._first_ema = False

    def _compute(self) -> dict[str, Tensor]:
        """Run one model update on the staged batch buffers, with no host synchronization.

        The update clears the gradients, runs the compiled forward pass and packed loss, and back-propagates the
        weighted loss sum. With a scaler, it scales the loss, unscales the gradients and records non-finite values in
        a device flag that the AdamW step reads. It then clips the global gradient norm when ``clip_norm`` is above
        0, steps AdamW with the device learning rates, updates the loss scale when a scaler is set, and advances the
        EMA. For each new batch signature it runs eagerly once as warm-up and once while the graph is recorded;
        replay repeats the recorded kernels.

        Returns:
            The detached loss and diagnostic tensors of the packed criterion, keyed as in the eager criterion.
        """
        self.optimizer.zero_grad(set_to_none=True)
        outputs = self._forward(self._images, self._mask)
        losses = self._loss(outputs, self._targets)
        weights = self.criterion.weight_dict
        total = torch.stack([value * weights[name] for name, value in losses.items() if name in weights]).sum()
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
        return {name: value.detach() for name, value in losses.items()}

    def __call__(self, samples: NestedTensor, targets: list[dict[str, Tensor]]) -> dict[str, Tensor]:
        """Stage this batch, update the model exactly once, and return caller-owned loss metrics."""
        images, mask = samples.decompose()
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
        for dst, src in zip(self._targets, packed):
            dst.copy_(src)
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
            with torch.cuda.graph(graph, stream=self._stream):
                metrics = self._compute()
            # Keep the graph only once recording has finished, so a failed recording is never replayed.
            self._graph, self._metrics = graph, metrics
            logger.info(
                "Captured full detection training step for shape %s and %d target slots.", tuple(images.shape), capacity
            )
        self._graph.replay()
        return {name: value.clone() for name, value in self._metrics.items()}
