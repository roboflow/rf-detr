# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Regression coverage for full-step graph routing and training state."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import wraps
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from weakref import ref as weakref_ref

import pytest
import torch
from pytest_mock import MockerFixture
from pytorch_lightning import Callback, Trainer
from pytorch_lightning.plugins.precision import MixedPrecision, Precision
from pytorch_lightning.strategies import SingleDeviceStrategy
from torch import Tensor, nn
from torch.optim.swa_utils import AveragedModel
from torch.torch_version import TorchVersion
from torch.utils.data import DataLoader

from rfdetr.config import RFDETRNanoConfig, TrainConfig
from rfdetr.models import _captured_detection as captured_detection
from rfdetr.models.lwdetr import build_criterion_from_config
from rfdetr.models.matcher import HungarianMatcher
from rfdetr.training.callbacks.drop_schedule import DropPathCallback
from rfdetr.training.callbacks.ema import RFDETREMACallback
from rfdetr.training.full_step_graph import FullStepGraph
from rfdetr.training.module_model import RFDETRModelModule
from rfdetr.utilities.imports import _IS_TRITON_INSTALLED
from rfdetr.utilities.tensors import NestedTensor
from tests._markers import _requires_cuda, _requires_linux, _requires_native_cuda_bf16
from tests.training.helpers import _base_train_config, _build_module, _make_batch

#: Capture needs an NVIDIA GPU of SM 7.0 or newer with Triton (Linux is ``_requires_linux``). Decided here without
#: ``FullStepGraph.backend_available``, which each capture test asserts instead, so a regression in that check fails
#: the capture tests rather than skipping them.
_requires_full_step_backend = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability()[0] < 7
    or not _IS_TRITON_INSTALLED,
    reason="full-step capture needs an NVIDIA GPU of SM 7.0 or newer and Triton",
)


class _Detector(nn.Module):
    """Small detector with trainable query and projection groups, and a per-forward counter.

    Examples:
        >>> detector = _Detector()
        >>> tuple(detector.queries.shape), int(detector.batches)
        ((12, 4), 0)
    """

    def __init__(self) -> None:
        """Initialize the queries, box/class projection and batch counter."""
        super().__init__()
        self.queries = nn.Parameter(torch.randn(12, 4))
        self.out = nn.Linear(4, 8)
        self.register_buffer("batches", torch.zeros((), dtype=torch.long))

    def forward(self, samples: NestedTensor, targets: object = None) -> dict[str, Tensor]:
        """Project pooled image features plus learned queries into normalized boxes and logits.

        Examples:
            >>> samples, _ = _make_batch(batch_size=1, channels=4)
            >>> predictions = _Detector()(samples)
            >>> tuple(predictions["pred_boxes"].shape), tuple(predictions["pred_logits"].shape)
            ((1, 12, 4), (1, 12, 4))
        """
        self.batches.add_(1)
        features = samples.tensors.mean(dim=(2, 3))[:, None] + self.queries
        predictions = self.out(features)
        return {"pred_boxes": predictions[..., :4].sigmoid(), "pred_logits": predictions[..., 4:]}


class _GradientCallback(Callback):
    """Reverse the detector's gradients before each optimizer step, which norm clipping cannot cancel.

    Examples:
        >>> detector = _Detector()
        >>> detector.queries.grad = torch.ones(12, 4)
        >>> _GradientCallback().on_after_backward(None, SimpleNamespace(model=detector))
        >>> detector.queries.grad.unique().tolist()
        [-1.0]
    """

    def on_after_backward(self, trainer: Trainer, pl_module: RFDETRModelModule) -> None:
        """Reverse every gradient the backward pass produced."""
        for parameter in pl_module.model.parameters():
            if parameter.grad is not None:
                parameter.grad.neg_()


def _two_group_adamw(detector: _Detector) -> torch.optim.AdamW:
    """Build schedulable AdamW groups for the queries and the output projection.

    Examples:
        >>> optimizer = _two_group_adamw(_Detector())
        >>> [len(group["params"]) for group in optimizer.param_groups]
        [1, 2]
    """
    return torch.optim.AdamW([{"params": [detector.queries]}, {"params": detector.out.parameters()}], fused=True)


def _batch_with_targets(count: int) -> tuple[NestedTensor, list[dict[str, Tensor]]]:
    """Return a one-image 8 by 8 batch whose target has ``count`` distinct boxes and labels.

    Examples:
        >>> samples, targets = _batch_with_targets(3)
        >>> tuple(samples.tensors.shape), targets[0]["labels"].tolist(), tuple(targets[0]["boxes"].shape)
        ((1, 3, 8, 8), [0, 1, 2], (3, 4))
    """
    samples = NestedTensor(torch.zeros(1, 3, 8, 8), torch.zeros(1, 8, 8, dtype=torch.bool))
    boxes = torch.linspace(0.1, 0.9, count)[:, None].expand(count, 4).contiguous()
    return samples, [{"labels": torch.arange(count), "boxes": boxes}]


def _assign_on_cpu(
    logits: Tensor, boxes: Tensor, targets: captured_detection.PackedTargets, groups: int, matcher: HungarianMatcher
) -> Tensor:
    """Give each query its target index, or -1, from the eager matcher in place of the CUDA-only solver.

    Examples:
        >>> target = {"boxes": torch.full((1, 4), 0.5), "labels": torch.tensor([1])}
        >>> packed = captured_detection.pack_targets([target], capacity=2)
        >>> boxes = torch.tensor([[[0.1] * 4, [0.5] * 4]])
        >>> _assign_on_cpu(torch.zeros(1, 2, 3), boxes, packed, 1, HungarianMatcher()).tolist()
        [[-1, 0]]
    """
    unpadded = [
        {"boxes": image_boxes[:count], "labels": image_labels[:count]}
        for image_boxes, image_labels, count in zip(targets.boxes, targets.labels, targets.counts.tolist(), strict=True)
    ]
    assigned = torch.full(logits.shape[:2], -1, dtype=torch.int64)
    matches = matcher({"pred_logits": logits, "pred_boxes": boxes}, unpadded, group_detr=groups)
    for row, (queries, matched_targets) in enumerate(matches):
        assigned[row, queries] = matched_targets
    return assigned


class _LateChange(Callback):
    """Change training at the third batch, once the first two were warmed up and captured.

    Attributes:
        progress: For each batch, whether the module held a runner and whether that runner held a recorded graph.

    Examples:
        >>> _LateChange("callback", "callback").progress
        []
    """

    def __init__(self, change: str, where: str) -> None:
        """Choose the change and whose batch-start hook makes it.

        Args:
            change: ``"callback"``, ``"group"``, ``"state"``, ``"hook"``, ``"freeze"`` or ``"accumulation"``.
            where: ``"callback"`` acts before the module's hook checks the batch. ``"module"`` replaces that hook and
                never calls it, and ``"strategy"`` acts after it.
        """
        self.change = change
        self.where = where
        self.progress: list[tuple[bool, bool]] = []

    def apply(self, trainer: Trainer, pl_module: RFDETRModelModule) -> None:
        """Make the change."""
        optimizer, class_weight = trainer.optimizers[0], pl_module.model.class_embed.weight
        if self.change == "callback":
            trainer.callbacks.append(_GradientCallback())
        elif self.change == "group":
            optimizer.add_param_group({"params": [class_weight.requires_grad_(True)], "lr": 1e-3})
            # PyTorch's schedule needs one entry per group.
            scheduler = trainer.lr_scheduler_configs[0].scheduler
            scheduler.base_lrs.append(1e-3)
            scheduler.lr_lambdas.append(lambda step: 1.0)
        elif self.change == "state":
            optimizer.load_state_dict(deepcopy(optimizer.state_dict()))
        elif self.change == "hook":
            pl_module.model.class_embed.register_forward_hook(lambda layer, inputs, logits: logits * 0.5)
        elif self.change == "freeze":
            class_weight.requires_grad_(False)
        else:
            trainer.accumulate_grad_batches = 2

    def on_train_batch_start(
        self, trainer: Trainer, pl_module: RFDETRModelModule, batch: object, batch_idx: int
    ) -> None:
        """Make the change at the third batch, or let the module's or strategy's hook make it there."""
        if batch_idx != 2:
            return
        if self.where == "callback":
            self.apply(trainer, pl_module)
            return
        owner = pl_module if self.where == "module" else trainer.strategy

        def late_hook(batch: object, batch_idx: int) -> None:
            """Make the change once."""
            if batch_idx == 2:
                self.apply(trainer, pl_module)

        owner.on_train_batch_start = late_hook

    def on_train_batch_end(
        self, trainer: Trainer, pl_module: RFDETRModelModule, outputs: object, batch: object, batch_idx: int
    ) -> None:
        """Note whether this batch's update was captured."""
        runner = pl_module._full_step_runner
        self.progress.append((runner is not None, runner is not None and runner._graph is not None))


def _fit_with_late_change(
    change: str, where: str, tmp_path: Path, accelerator: str, *, full_step: bool
) -> tuple[RFDETRModelModule, torch.optim.Optimizer, AveragedModel, list[tuple[bool, bool]]]:
    """Fit Nano for four batches in FP32 with EMA, changing the setup at the third.

    Returns:
        The trained module, its optimizer, the averaged model and the progress noted by :class:`_LateChange`.

    Examples:
        >>> _fit_with_late_change("callback", "callback", tmp_path, "cpu", full_step=False)  # doctest: +SKIP
        # Fits a model for several seconds; the tests below run it.
    """
    torch.manual_seed(183)
    model_config = RFDETRNanoConfig(
        full_step_cuda_graph=full_step,
        pretrain_weights=None,
        resolution=96,
        num_classes=3,
        num_queries=12,
        num_select=12,
        group_detr=1,
    )
    train_config = TrainConfig(
        dataset_dir=str(tmp_path),
        batch_size=1,
        devices=1,
        epochs=1,
        multi_scale=False,
        # Keeps AdamW from turning rounding in near-zero gradients into weight changes as large as real ones.
        optimizer_kwargs={"eps": 1e-6},
    )
    module = RFDETRModelModule(model_config, train_config, load_encoder_weights=False)
    # Left out of the optimizer until the late change adds it.
    module.model.class_embed.weight.requires_grad_(change != "group")
    ema, late_change = RFDETREMACallback(decay=0.9, tau=3), _LateChange(change, where)
    trainer = Trainer(
        accelerator=accelerator,
        devices=1,
        deterministic=False,
        plugins=[Precision()],
        max_epochs=1,
        callbacks=[ema, late_change],
        gradient_clip_val=0.1,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        default_root_dir=tmp_path,
    )
    trainer.fit(module, DataLoader([_make_batch(batch_size=1, h=96, w=96) for _ in range(4)], batch_size=None))
    return module, trainer.optimizers[0], ema._average_model, late_change.progress


@pytest.fixture
def cpu_capture(mocker: MockerFixture) -> None:
    """Let a CPU fit take the captured path with the real runner, trainer, detector, optimizer and EMA.

    The gate is told the module is on CUDA. Compilation is skipped, the eager matcher stands in for the Triton solver,
    and recording runs the update once while its first replay does nothing, which adds up to one update as on CUDA. A
    second replay would do nothing as well, so a test can use only one captured batch after the warm-up.

    Examples:
        >>> cpu_capture(mocker)  # doctest: +SKIP
        # Needs pytest's mocker fixture; cannot run standalone.
    """
    for name in ("Stream", "CUDAGraph", "graph", "stream", "current_stream"):
        mocker.patch(f"rfdetr.training.full_step_graph.torch.cuda.{name}")
    mocker.patch("rfdetr.training.full_step_graph.torch.compile", side_effect=lambda function, **options: function)
    mocker.patch.object(captured_detection, "_assign", _assign_on_cpu)
    mocker.patch.object(FullStepGraph, "backend_available", return_value=True)
    native_reason = RFDETRModelModule._full_step_unsupported_reason

    def reason_on_cuda(module: RFDETRModelModule, **options: bool) -> str | None:
        """Run the native check while the module reports a CUDA device."""
        with patch.object(module, "_device", torch.device("cuda", 0)):
            return native_reason(module, **options)

    mocker.patch.object(RFDETRModelModule, "_full_step_unsupported_reason", reason_on_cuda)


@pytest.fixture
def staging_runner(mocker: MockerFixture) -> FullStepGraph:
    """Return a two-group runner that stages batches on the CPU, with CUDA streams and graphs mocked.

    The update itself is a no-op, so a call only stages the batch, picks the target capacity and copies the rates.

    Examples:
        >>> staging_runner(mocker)  # doctest: +SKIP
        # Needs pytest's mocker fixture; cannot run standalone.
    """
    for name in ("CUDAGraph", "graph", "stream", "current_stream"):
        mocker.patch(f"rfdetr.training.full_step_graph.torch.cuda.{name}")
    runner = object.__new__(FullStepGraph)
    runner.device = torch.device("cpu")
    runner.optimizer = _two_group_adamw(_Detector())
    runner.rates, runner._last_rates = torch.empty(2), ()
    runner._stream = MagicMock()
    runner._graph, runner._signature, runner._capacity, runner._warm, runner._metrics = None, (), 0, False, {}
    mocker.patch.object(runner, "_compute", return_value={})
    return runner


@pytest.fixture
def eligible_module(monkeypatch: pytest.MonkeyPatch) -> RFDETRModelModule:
    """Attach a single-device trainer and the native criterion so each CPU test changes one eligibility condition.

    Examples:
        >>> module = eligible_module()  # doctest: +SKIP
        >>> module._full_step_unsupported_reason() is None  # doctest: +SKIP
        True

    Pytest provides and restores the mocked device and backend for each test.
    """
    config = RFDETRNanoConfig(pretrain_weights=None, device="cpu", full_step_cuda_graph=True)
    train_config = _base_train_config(None, multi_scale=False, devices=1)
    module, *_ = _build_module(model_config=config, train_config=train_config)
    module.criterion, _ = build_criterion_from_config(config, train_config)
    module._trainer = MagicMock(
        spec=Trainer,
        world_size=1,
        accumulate_grad_batches=1,
        strategy=SingleDeviceStrategy(device="cpu"),
        precision="32-true",
        precision_plugin=Precision(),
        callbacks=[],
        gradient_clip_algorithm="norm",
    )
    monkeypatch.setattr(type(module), "device", property(lambda self: torch.device("cuda")))
    monkeypatch.setattr(FullStepGraph, "backend_available", lambda device: True)
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    assert module._full_step_unsupported_reason() is None
    return module


@pytest.fixture
def captured_module(eligible_module: RFDETRModelModule, mocker: MockerFixture) -> RFDETRModelModule:
    """Return an eligible module holding the runner its capture gate built, before any update is recorded.

    The CUDA stream and the compiler are mocked. The runner, its two-group AdamW and the small detector are real and on
    the CPU.

    Examples:
        >>> module = captured_module(eligible_module, mocker)  # doctest: +SKIP
        # Needs pytest's fixtures; cannot run standalone.
    """
    mocker.patch("rfdetr.training.full_step_graph.torch.cuda.Stream")
    mocker.patch("rfdetr.training.full_step_graph.torch.compile")
    eligible_module.model = _Detector()
    eligible_module.trainer.gradient_clip_val = 0.1
    eligible_module.trainer.optimizers = [_two_group_adamw(eligible_module.model)]
    eligible_module._configure_full_step_runner()
    assert eligible_module._full_step_runner is not None
    return eligible_module


class TestFullStepGraph:
    """Full-step capture preserves ordinary optimizer, EMA, and Lightning behavior."""

    @pytest.mark.parametrize("tau", [-1, 0, 3])
    def test_ema_warmup_matches_callback(self, tau: int) -> None:
        """The first update copies weights and each later decay follows the native EMA callback."""
        source = nn.Linear(1, 1, bias=False)
        reference = AveragedModel(source, avg_fn=RFDETREMACallback(decay=0.9, tau=tau)._avg_fn)
        runner = object.__new__(FullStepGraph)
        runner.ema = AveragedModel(source)
        runner.ema_decay, runner.ema_tau = 0.9, tau
        runner._first_ema = True
        runner._averages = {torch.float32: ([runner.ema.module.weight.detach()], [source.weight.detach()])}
        runner._copied_buffers = []
        with torch.no_grad():
            for value in (1.0, 3.0, 5.0):
                source.weight.fill_(value)
                reference.update_parameters(source)
                runner._update_ema()
                torch.testing.assert_close(runner.ema.module.weight, reference.module.weight)

    def test_cropped_batch_falls_back_before_optimizer_closure(self) -> None:
        """A crop after the configured resize takes the ordinary optimizer path on its first non-native batch."""
        module, *_ = _build_module(train_config=_base_train_config(None, multi_scale=False))
        module._full_step_runner = MagicMock()
        samples = NestedTensor(torch.zeros(1, 3, 320, 320), torch.zeros(1, 320, 320, dtype=torch.bool))
        module.on_train_batch_start((samples, self._native_batch(module)[1]), 0)
        assert module._full_step_runner is None

    @staticmethod
    def _native_batch(module: RFDETRModelModule) -> tuple[NestedTensor, list[dict[str, Tensor]]]:
        """Return a one-image batch at the module's square resolution with an empty target.

        Examples:
            >>> module, *_ = _build_module()
            >>> samples, targets = TestFullStepGraph._native_batch(module)
            >>> tuple(samples.tensors.shape[-2:]) == (module.model_config.resolution,) * 2, len(targets)
            (True, 1)
        """
        side = module.model_config.resolution
        samples = NestedTensor(torch.zeros(1, 3, side, side), torch.zeros(1, side, side, dtype=torch.bool))
        return samples, [{"labels": torch.zeros(0, dtype=torch.int64), "boxes": torch.zeros(0, 4)}]

    @pytest.mark.parametrize(
        ("change", "reason"),
        [
            pytest.param(
                lambda module, optimizer, target: setattr(module.trainer, "accumulate_grad_batches", 2),
                "gradient accumulation changed to 2 batches",
                id="accumulation-raised",
            ),
            pytest.param(
                lambda module, optimizer, target: target.update(valid=torch.ones(0, dtype=torch.bool)),
                "'valid' padding mask",
                id="valid-mask",
            ),
            pytest.param(
                lambda module, optimizer, target: module.criterion.register_forward_hook(MagicMock()),
                "forward or backward hook",
                id="criterion-hook",
            ),
            pytest.param(
                lambda module, optimizer, target: module.criterion.register_full_backward_hook(MagicMock()),
                "forward or backward hook",
                id="criterion-backward-hook",
            ),
            pytest.param(
                lambda module, optimizer, target: module.criterion.matcher.register_full_backward_pre_hook(MagicMock()),
                "forward or backward hook",
                id="matcher-backward-pre-hook",
            ),
            pytest.param(
                lambda module, optimizer, target: module.model.register_forward_hook(MagicMock()),
                "forward or backward hook",
                id="detector-hook",
            ),
            pytest.param(
                lambda module, optimizer, target: module.model.out.register_forward_pre_hook(MagicMock()),
                "forward or backward hook",
                id="detector-submodule-pre-hook",
            ),
            pytest.param(
                lambda module, optimizer, target: module.model.out.register_full_backward_hook(MagicMock()),
                "forward or backward hook",
                id="detector-submodule-backward-hook",
            ),
            pytest.param(
                lambda module, optimizer, target: module.trainer.callbacks.append(_GradientCallback()),
                "a callback needs an intermediate gradient or optimizer hook",
                id="callback-added",
            ),
            pytest.param(
                lambda module, optimizer, target: setattr(module, "on_after_backward", MagicMock()),
                "the module overrides an intermediate gradient, clipping or optimizer hook",
                id="module-hook-replaced",
            ),
            pytest.param(
                lambda module, optimizer, target: optimizer.register_step_pre_hook(MagicMock()),
                "optimizer hooks",
                id="optimizer-hook",
            ),
            pytest.param(
                lambda module, optimizer, target: optimizer.param_groups[0]["params"][0].register_hook(MagicMock()),
                "parameter gradient hooks",
                id="gradient-hook",
            ),
            pytest.param(
                lambda module, optimizer, target: optimizer.param_groups[0]["params"][
                    0
                ].register_post_accumulate_grad_hook(MagicMock()),
                "parameter gradient hooks",
                id="post-accumulate-grad-hook",
            ),
            pytest.param(
                lambda module, optimizer, target: optimizer.add_param_group({"params": [nn.Parameter(torch.zeros(1))]}),
                "parameter groups changed",
                id="param-group-added",
            ),
            pytest.param(
                lambda module, optimizer, target: optimizer.param_groups[0]["params"].append(
                    nn.Parameter(torch.zeros(1))
                ),
                "parameter groups changed",
                id="parameter-added-to-group",
            ),
            pytest.param(
                lambda module, optimizer, target: optimizer.param_groups.pop(),
                "parameter groups changed",
                id="param-group-removed",
            ),
            pytest.param(
                lambda module, optimizer, target: optimizer.param_groups[1].update(weight_decay=0.5),
                "a group setting other than the learning rate changed",
                id="weight-decay-changed",
            ),
            pytest.param(
                lambda module, optimizer, target: optimizer.param_groups.__setitem__(
                    0, dict(optimizer.param_groups[0], betas=(0.5, 0.9), maximize=True)
                ),
                "a group setting other than the learning rate changed",
                id="param-group-replaced",
            ),
            pytest.param(
                lambda module, optimizer, target: module.model.out.weight.requires_grad_(False),
                "frozen or unfrozen",
                id="parameter-frozen",
            ),
            pytest.param(
                lambda module, optimizer, target: setattr(module.trainer, "optimizers", [deepcopy(optimizer)]),
                "the optimizer changed",
                id="optimizer-replaced",
            ),
            pytest.param(
                lambda module, optimizer, target: module.trainer.optimizers.append(deepcopy(optimizer)),
                "the optimizer changed",
                id="optimizer-added",
            ),
            pytest.param(
                lambda module, optimizer, target: setattr(module.trainer, "gradient_clip_val", 0.5),
                "the clipping norm changed",
                id="clipping-changed",
            ),
            pytest.param(
                lambda module, optimizer, target: setattr(module.trainer, "precision_plugin", Precision()),
                "the precision changed",
                id="precision-plugin-replaced",
            ),
            pytest.param(
                lambda module, optimizer, target: setattr(module.criterion, "matcher", HungarianMatcher(cost_class=1)),
                "the matcher changed",
                id="matcher-replaced",
            ),
            pytest.param(
                lambda module, optimizer, target: setattr(module, "criterion", deepcopy(module.criterion)),
                "the criterion changed",
                id="criterion-replaced",
            ),
            pytest.param(
                lambda module, optimizer, target: setattr(module, "model", deepcopy(module.model)),
                "the detector changed",
                id="detector-replaced",
            ),
            pytest.param(
                lambda module, optimizer, target: module.trainer.callbacks.append(RFDETREMACallback()),
                "the EMA changed",
                id="ema-added",
            ),
            pytest.param(
                lambda module, optimizer, target: module.trainer.callbacks.append(DropPathCallback(dropout=0.1)),
                "updates dropout or drop path",
                id="dropout-schedule-added",
            ),
            pytest.param(
                lambda module, optimizer, target: module.trainer.callbacks.append(DropPathCallback(drop_path=0.1)),
                "updates dropout or drop path",
                id="drop-path-schedule-added",
            ),
        ],
    )
    @patch("rfdetr.training.module_model.logger.warning")
    def test_change_after_start_falls_back_before_optimizer_closure(
        self, warning: MagicMock, captured_module: RFDETRModelModule, change: Callable[..., object], reason: str
    ) -> None:
        """A change made after the runner is built sends the batch, and the rest of the fit, to the ordinary path."""
        samples, targets = self._native_batch(captured_module)
        change(captured_module, captured_module.trainer.optimizers[0], targets[0])

        captured_module.on_train_batch_start((samples, targets), 0)

        assert captured_module._full_step_runner is None
        assert reason in warning.call_args.args[1]

    @patch("rfdetr.training.module_model.logger.warning")
    def test_replacing_active_scaler_falls_back(self, warning: MagicMock, captured_module: RFDETRModelModule) -> None:
        """Replacing the scaler on the same mixed-precision plugin disables the runner."""
        initial_scaler = torch.amp.GradScaler("cpu")
        precision_plugin = MixedPrecision("16-mixed", device="cpu", scaler=initial_scaler)
        captured_module.trainer.precision = "16-mixed"
        captured_module.trainer.precision_plugin = precision_plugin
        captured_module._configure_full_step_runner()
        assert captured_module._full_step_runner is not None
        assert captured_module._full_step_runner.scaler is initial_scaler
        precision_plugin.scaler = torch.amp.GradScaler("cpu")

        captured_module.on_train_batch_start(self._native_batch(captured_module), 0)

        assert captured_module._full_step_runner is None
        assert "the precision changed" in warning.call_args.args[1]

    def test_unchanged_training_keeps_runner(self, captured_module: RFDETRModelModule) -> None:
        """A native batch keeps the runner while hooks, callbacks and parameter groups stay as they were."""
        captured_module.on_train_batch_start(self._native_batch(captured_module), 0)

        assert captured_module._full_step_runner is not None

    def test_changed_learning_rate_keeps_runner(self, captured_module: RFDETRModelModule) -> None:
        """A schedule's rates and a key AdamW does not read leave capture on, because no recorded value depends on
        them."""
        captured_module.trainer.optimizers[0].param_groups[0].update(lr=0.5, initial_lr=0.5, name="queries")

        captured_module.on_train_batch_start(self._native_batch(captured_module), 0)

        assert captured_module._full_step_runner is not None

    def test_tensor_setting_changed_in_place_falls_back(self, captured_module: RFDETRModelModule) -> None:
        """A weight decay held in a tensor keeps capture on until its value is edited in place."""
        weight_decay = torch.tensor(0.01)
        captured_module.trainer.optimizers[0].param_groups[0]["weight_decay"] = weight_decay
        captured_module._configure_full_step_runner()
        captured_module.on_train_batch_start(self._native_batch(captured_module), 0)
        assert captured_module._full_step_runner is not None

        weight_decay.fill_(0.5)
        captured_module.on_train_batch_start(self._native_batch(captured_module), 1)

        assert captured_module._full_step_runner is None

    def test_equal_tensor_replacement_detaches_capture_settings(self, captured_module: RFDETRModelModule) -> None:
        """Mutating the old tensor after equal replacement cannot change the captured AdamW settings."""
        original_weight_decay = torch.tensor(0.01)
        group = captured_module.trainer.optimizers[0].param_groups[0]
        group["weight_decay"] = original_weight_decay
        captured_module._configure_full_step_runner()
        runner = captured_module._full_step_runner
        assert runner is not None

        group["weight_decay"] = original_weight_decay.clone()
        original_weight_decay.fill_(0.5)

        assert not runner.optimizer_changed()
        assert float(runner._groups[0]["weight_decay"]) == pytest.approx(0.01)

    def test_global_module_hook_falls_back(
        self, captured_module: RFDETRModelModule, request: pytest.FixtureRequest
    ) -> None:
        """A forward hook registered for every module after the start still runs for the detector's modules."""
        request.addfinalizer(nn.modules.module.register_module_forward_hook(MagicMock()).remove)

        captured_module.on_train_batch_start(self._native_batch(captured_module), 0)

        assert captured_module._full_step_runner is None

    @pytest.mark.parametrize("owner", ["detector", "criterion"])
    def test_module_backward_hook_at_start_declines_capture(
        self, captured_module: RFDETRModelModule, owner: str
    ) -> None:
        """A backward hook registered before training starts leaves the runner unbuilt."""
        hooked = captured_module.model.out if owner == "detector" else captured_module.criterion
        hooked.register_full_backward_hook(MagicMock())

        captured_module._configure_full_step_runner()

        assert captured_module._full_step_runner is None

    @pytest.mark.parametrize(
        ("grid", "eligible"),
        [
            pytest.param((24, 24), True, id="native-square-pair"),
            pytest.param((32, 32), False, id="other-square-pair"),
            pytest.param((24, 28), False, id="rectangular-pair"),
        ],
    )
    def test_positional_grid_pair_is_compared_by_side(
        self, eligible_module: RFDETRModelModule, grid: tuple[int, int], eligible: bool
    ) -> None:
        """A positional grid given as a pair allows capture exactly when both sides match the native input grid."""
        eligible_module.model_config.positional_encoding_size = grid

        reason = eligible_module._full_step_unsupported_reason()

        if eligible:
            assert reason is None
        else:
            assert reason == "full-step compilation requires a native-resolution positional embedding table"

    def test_overridden_training_step_declines_capture(self, eligible_module: RFDETRModelModule) -> None:
        """A subclass can add a loss to the returned one, which a replay's skipped backward would never apply."""

        class RegularizedModule(RFDETRModelModule):
            """Add a penalty on the detector's weights to the ordinary loss."""

            def training_step(self, batch: tuple[NestedTensor, list[dict[str, Tensor]]], batch_idx: int) -> Tensor:
                """Return the ordinary loss plus the penalty."""
                penalty = sum(parameter.square().sum() for parameter in self.model.parameters())
                return super().training_step(batch, batch_idx) + penalty

        eligible_module.__class__ = RegularizedModule

        assert "training_step" in eligible_module._full_step_unsupported_reason()

    @pytest.mark.parametrize(
        ("label_shape", "box_shapes", "message"),
        [
            pytest.param((1,), [], "0 targets for 1 images", id="no-target"),
            pytest.param((1,), [(1, 4), (1, 4)], "2 targets for 1 images", id="extra-target"),
            pytest.param((1,), [()], "Target 0 has boxes of shape", id="scalar-boxes"),
            pytest.param((4,), [(4,)], "Target 0 has boxes of shape", id="flat-box"),
            pytest.param((2,), [(2, 1)], "Target 0 has boxes of shape", id="one-coordinate-per-box"),
            pytest.param((), [(4,)], "Target 0 has boxes of shape", id="scalar-label"),
            pytest.param((1, 1), [(1, 1, 4)], "Target 0 has boxes of shape", id="nested-labels"),
        ],
    )
    @pytest.mark.parametrize("cropped", [False, True])
    def test_malformed_targets_raise_before_fallback(
        self,
        captured_module: RFDETRModelModule,
        label_shape: tuple[int, ...],
        box_shapes: list[tuple[int, ...]],
        message: str,
        cropped: bool,
    ) -> None:
        """A bad target raises the same error whether its image would replay or a crop would leave capture first."""
        side = captured_module.model_config.resolution // (2 if cropped else 1)
        samples = NestedTensor(torch.zeros(1, 3, side, side), torch.zeros(1, side, side, dtype=torch.bool))
        labels = torch.zeros(label_shape, dtype=torch.int64)
        targets = [{"labels": labels, "boxes": torch.zeros(shape)} for shape in box_shapes]

        with pytest.raises(ValueError, match=message):
            captured_module.on_train_batch_start((samples, targets), 0)

    @pytest.mark.parametrize(
        ("label_count", "box_count", "accumulation"),
        [
            pytest.param(2, 1, 1, id="two-labels-one-box"),
            pytest.param(3, 2, 1, id="extra-label-in-compact-matching"),
            pytest.param(3, 2, 2, id="before-accumulation-fallback"),
        ],
    )
    def test_mismatched_target_counts_raise_before_update(
        self, eligible_module: RFDETRModelModule, label_count: int, box_count: int, accumulation: int
    ) -> None:
        """A longer neighboring target must not hide an extra label during compact matching."""
        eligible_module._full_step_runner = MagicMock(spec=FullStepGraph)
        eligible_module.trainer.accumulate_grad_batches = accumulation
        side = eligible_module.model_config.resolution
        samples, targets = _make_batch(batch_size=2, h=side, w=side)
        targets[0].update(labels=torch.arange(label_count), boxes=targets[0]["boxes"].repeat(box_count, 1))
        targets[1].update(labels=torch.arange(3), boxes=targets[1]["boxes"].repeat(3, 1))

        with pytest.raises(
            ValueError, match=rf"boxes of shape \({box_count}, 4\) for labels of shape \({label_count},\)"
        ):
            eligible_module.on_train_batch_start((samples, targets), 0)

    @pytest.mark.parametrize("component", ["criterion", "matcher"])
    @pytest.mark.parametrize("pre_hook", [False, True])
    def test_hooked_criterion_uses_ordinary_forward(
        self, eligible_module: RFDETRModelModule, component: str, pre_hook: bool
    ) -> None:
        """Registered criterion and matcher hooks keep their host forward invocation on every update."""
        criterion = eligible_module.criterion
        target = criterion if component == "criterion" else criterion.matcher
        register = target.register_forward_pre_hook if pre_hook else target.register_forward_hook
        register(MagicMock())
        assert "forward hook" in eligible_module._full_step_unsupported_reason()

    @pytest.mark.parametrize("rate", ["dropout", "drop_path"])
    def test_active_drop_callback_uses_ordinary_forward(self, eligible_module: RFDETRModelModule, rate: str) -> None:
        """An external callback's rate schedule must still run after the configured cutoff epoch."""
        eligible_module.trainer.callbacks = [DropPathCallback(**{rate: 0.1}, cutoff_epoch=1, mode="early")]
        assert "updates dropout or drop path" in eligible_module._full_step_unsupported_reason()

    @pytest.mark.parametrize(
        ("torch_version", "deterministic", "eligible"),
        [("2.8.0+cu128", True, False), ("2.8.0+cu128", False, True), ("2.9.0+cu128", True, True)],
    )
    def test_deterministic_scatter_routing(
        self,
        eligible_module: RFDETRModelModule,
        monkeypatch: pytest.MonkeyPatch,
        torch_version: str,
        deterministic: bool,
        eligible: bool,
    ) -> None:
        """Respect deterministic mode on CUDA versions whose scatter backward synchronizes during capture."""
        monkeypatch.setattr(torch, "__version__", TorchVersion(torch_version))
        monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: deterministic)
        reason = eligible_module._full_step_unsupported_reason()
        if eligible:
            assert reason is None
        else:
            assert reason is not None and "deterministic CUDA scatter" in reason

    def test_bf16_precision_is_eligible(self, eligible_module: RFDETRModelModule) -> None:
        """An otherwise eligible run in BF16 mixed precision is captured instead of falling back."""
        eligible_module.trainer.precision = "bf16-mixed"
        eligible_module.trainer.precision_plugin = MixedPrecision("bf16-mixed", device="cpu")
        assert eligible_module._full_step_unsupported_reason() is None

    def test_cpu_fallback(self, eligible_module: RFDETRModelModule, monkeypatch: pytest.MonkeyPatch) -> None:
        """An otherwise eligible run on a CPU device keeps ordinary training because it needs one CUDA device."""
        monkeypatch.setattr(type(eligible_module), "device", property(lambda self: torch.device("cpu")))
        assert eligible_module._full_step_unsupported_reason() == (
            "one CUDA device and one batch per optimizer step are required"
        )

        eligible_module._configure_full_step_runner()

        assert eligible_module._full_step_runner is None

    @pytest.mark.parametrize(
        "hook",
        [
            "backward",
            "optimizer_step",
            "optimizer_zero_grad",
            "on_before_backward",
            "on_after_backward",
            "on_before_zero_grad",
            "on_before_optimizer_step",
            "configure_gradient_clipping",
        ],
    )
    def test_module_hook_override_uses_ordinary_path(self, eligible_module: RFDETRModelModule, hook: str) -> None:
        """A module subclass with its own gradient, clipping or optimizer hook is not captured, which would skip it."""
        eligible_module.__class__ = type("HookedModule", (RFDETRModelModule,), {hook: lambda self, *args: None})

        assert eligible_module._full_step_unsupported_reason() == (
            "the module overrides an intermediate gradient, clipping or optimizer hook"
        )

    @pytest.mark.parametrize("hook", ["training_step", "optimizer_step", "backward"])
    def test_strategy_override_declines_capture(
        self, captured_module: RFDETRModelModule, mocker: MockerFixture, hook: str
    ) -> None:
        """A single-device strategy with a custom update needs Lightning to run it from the first batch."""
        strategy = type("CustomStrategy", (SingleDeviceStrategy,), {hook: lambda self, *args, **kwargs: None})
        captured_module.trainer.strategy = strategy(device="cpu")
        warning = mocker.patch("rfdetr.training.module_model.logger.warning", autospec=True)

        captured_module._configure_full_step_runner()

        assert captured_module._full_step_runner is None
        assert f"strategy overrides {hook}" in warning.call_args.args[1]

    def test_inherited_strategy_hooks_allow_capture(self, eligible_module: RFDETRModelModule) -> None:
        """A single-device subclass that inherits Lightning's update methods remains eligible."""
        strategy = type("CustomStrategy", (SingleDeviceStrategy,), {})
        eligible_module.trainer.strategy = strategy(device="cpu")

        assert eligible_module._full_step_unsupported_reason() is None

    @pytest.mark.parametrize("owner", ["strategy", "precision_plugin"])
    @pytest.mark.parametrize("hook", ["optimizer_step", "backward"])
    def test_patched_update_hook_releases_runner(
        self, captured_module: RFDETRModelModule, mocker: MockerFixture, owner: str, hook: str
    ) -> None:
        """A method wrapped on the live instance after setup needs ordinary training before the next update."""
        mocker.spy(getattr(captured_module.trainer, owner), hook)
        warning = mocker.patch("rfdetr.training.module_model.logger.warning", autospec=True)

        captured_module.on_train_batch_start(self._native_batch(captured_module), 0)

        assert captured_module._full_step_runner is None
        assert f"{owner.replace('_', ' ')} overrides {hook}" in warning.call_args.args[1]

    def test_wrapped_callback_hook_declines_capture(self, eligible_module: RFDETRModelModule) -> None:
        """A callback wrapping Lightning's backward hook still needs to run on each update."""

        class WrappedCallback(Callback):
            """Record a backward pass while preserving the original hook's metadata."""

            @wraps(Callback.on_after_backward)
            def on_after_backward(self, trainer: Trainer, pl_module: RFDETRModelModule) -> None:
                self.called = True

        eligible_module.trainer.callbacks = [WrappedCallback()]

        assert eligible_module._full_step_unsupported_reason() == (
            "a callback needs an intermediate gradient or optimizer hook"
        )

    @pytest.mark.parametrize(
        ("platform", "capability", "triton", "available"),
        [
            ("linux", (7, 0), "with-range", True),
            ("linux", (6, 1), "with-range", False),
            ("linux", (8, 0), "without-range", False),
            ("linux", (8, 0), "missing", False),
            ("win32", (8, 0), "with-range", False),
        ],
    )
    @patch("rfdetr.training.full_step_graph.torch.version.hip", None)
    def test_backend_available_checks_host(
        self, mocker: MockerFixture, platform: str, capability: tuple[int, int], triton: str, available: bool
    ) -> None:
        """Capture is offered only on Linux with an SM 7.0+ GPU and a Triton that provides ``triton.language.range``."""
        mocker.patch("rfdetr.training.full_step_graph.sys", SimpleNamespace(platform=platform))
        mocker.patch("rfdetr.training.full_step_graph.torch.cuda.get_device_capability", return_value=capability)
        language = SimpleNamespace(range=range) if triton == "with-range" else SimpleNamespace()
        import_module = MagicMock(side_effect=ImportError if triton == "missing" else None, return_value=language)
        mocker.patch("rfdetr.training.full_step_graph.importlib", SimpleNamespace(import_module=import_module))

        assert FullStepGraph.backend_available(torch.device("cuda")) is available

    def test_lightning_calls_closure_once(self) -> None:
        """Each replay invokes Lightning’s closure once and owns its backward and optimizer operations."""
        module, *_ = _build_module()
        module._full_step_runner = MagicMock()
        opt = MagicMock()
        closure = MagicMock()
        module.optimizer_step(0, 0, opt, closure)
        module.backward(torch.zeros(()))
        module.optimizer_zero_grad(0, 0, opt)
        closure.assert_called_once_with()
        opt.step.assert_not_called()
        opt.zero_grad.assert_not_called()

    @pytest.mark.gpu
    @_requires_cuda
    @_requires_linux
    @_requires_full_step_backend
    @pytest.mark.parametrize(
        "dtype",
        [
            pytest.param(torch.float32, id="fp32"),
            pytest.param(torch.float16, id="fp16"),
            pytest.param(torch.bfloat16, marks=_requires_native_cuda_bf16, id="bf16"),
        ],
    )
    def test_gradients_scheduler_ema_and_shape_change(self, dtype: torch.dtype) -> None:
        """Warm-up, replay and a shape change must each consume exactly one optimizer/EMA update."""
        assert FullStepGraph.backend_available(torch.device("cuda"))
        mixed_precision = dtype != torch.float32
        use_scaler = dtype == torch.float16
        tau = 3 if dtype == torch.bfloat16 else -1
        torch.manual_seed(183)
        model = _Detector().cuda()
        control = deepcopy(model)
        mc = RFDETRNanoConfig(pretrain_weights=None, num_classes=3, group_detr=1)
        tc = TrainConfig(dataset_dir=".", multi_scale=False, use_ema=True)
        criterion, _ = build_criterion_from_config(mc, tc)
        criterion = criterion.cuda()
        ema = AveragedModel(model, use_buffers=True)
        ref_ema = AveragedModel(control, use_buffers=True, avg_fn=RFDETREMACallback(decay=0.9, tau=tau)._avg_fn)

        opt = _two_group_adamw(model)
        ref_opt = _two_group_adamw(control)
        scaler = torch.cuda.amp.GradScaler(init_scale=8, growth_interval=2) if use_scaler else None
        ref_scaler = deepcopy(scaler)

        runner: FullStepGraph | None = None
        for step, height in enumerate((16, 16, 16, 20, 20, 20, 20), start=1):
            if step == 6:
                save = BytesIO()
                torch.save(
                    (model.state_dict(), opt.state_dict(), ema.state_dict(), scaler.state_dict() if scaler else None),
                    save,
                )
                save.seek(0)
                weights, moments, average, amp = torch.load(save, weights_only=True)
                assert runner is not None
                old_runner = weakref_ref(runner)
                runner = None
                assert old_runner() is None
                model = _Detector().cuda()
                model.load_state_dict(weights)
                opt = _two_group_adamw(model)
                opt.load_state_dict(moments)
                ema = AveragedModel(model, use_buffers=True)
                ema.load_state_dict(average)
                if use_scaler:
                    scaler = torch.cuda.amp.GradScaler()
                    scaler.load_state_dict(amp)
                assert [group["lr"] for group in opt.param_groups] == [group["lr"] for group in ref_opt.param_groups]
            if runner is None:
                runner = FullStepGraph(
                    model,
                    criterion,
                    opt,
                    0.1,
                    scaler,
                    ema,
                    model.parameters(),
                    model.buffers(),
                    0.9,
                    tau,
                    autocast_dtype=dtype if mixed_precision else None,
                )
            for index, (group, ref_group) in enumerate(
                zip(opt.param_groups, ref_opt.param_groups, strict=True), start=1
            ):
                group["lr"] = ref_group["lr"] = 0.001 * index / step
            images = torch.randn(2, 4, height, 16, device="cuda")
            samples = NestedTensor(images, torch.zeros(2, height, 16, dtype=torch.bool, device="cuda"))
            targets = [
                {
                    "labels": torch.randint(3, (count,), device="cuda"),
                    "boxes": 0.1 + 0.6 * torch.rand(count, 4, device="cuda"),
                }
                for count in (0, 2 if step == 3 else 3)
            ]
            ref_opt.zero_grad(set_to_none=True)
            if use_scaler and step == 3:
                # Force a skipped AdamW update inside a replay, then restore a finite scale for the new shape.
                scaler.update(new_scale=2.0**48)
                ref_scaler.update(new_scale=2.0**48)
            if use_scaler and step == 4:
                scaler.update(new_scale=8.0)
                ref_scaler.update(new_scale=8.0)
            with torch.autocast("cuda", dtype=dtype, enabled=mixed_precision):
                losses = criterion(control(samples), targets)
                total = sum(
                    value * criterion.weight_dict[name]
                    for name, value in losses.items()
                    if name in criterion.weight_dict
                )
            if use_scaler:
                ref_scaler.scale(total).backward()
                ref_scaler.unscale_(ref_opt)
            else:
                total.backward()
            nn.utils.clip_grad_norm_(control.parameters(), 0.1)
            if use_scaler:
                ref_scaler.step(ref_opt)
                ref_scaler.update()
            else:
                ref_opt.step()
            ref_ema.update_parameters(control)
            before = [parameter.detach().clone() for parameter in model.parameters()]
            with torch.autocast("cuda", dtype=dtype, enabled=mixed_precision):
                actual = runner(samples, targets)
            if not (use_scaler and step == 3):
                # Parity tolerances exceed one AdamW step at these rates, so a replay with a zero rate would pass them.
                assert all(not torch.equal(parameter, old) for parameter, old in zip(model.parameters(), before))
            if use_scaler:
                assert scaler.state_dict() == ref_scaler.state_dict()
                if step == 3:
                    assert scaler.get_scale() == 2.0**47
            rtol, atol = {
                torch.float32: (1e-4, 1e-4),
                torch.float16: (5e-3, 2e-3),
                torch.bfloat16: (1.6e-2, 3e-3),
            }[dtype]
            assert actual.keys() == losses.keys()
            for name in losses:
                torch.testing.assert_close(
                    actual[name],
                    losses[name],
                    rtol=rtol,
                    atol=atol,
                    msg=lambda reason: f"{dtype} step {step}, {name}: {reason}",
                )
            for parameter, reference in zip(model.parameters(), control.parameters(), strict=True):
                torch.testing.assert_close(parameter, reference, rtol=rtol, atol=atol if mixed_precision else 3e-6)
                torch.testing.assert_close(parameter.grad, reference.grad, rtol=rtol, atol=atol, equal_nan=True)
                for name in ("step", "exp_avg", "exp_avg_sq"):
                    torch.testing.assert_close(
                        opt.state[parameter][name],
                        ref_opt.state[reference][name],
                        rtol=rtol,
                        atol=atol if mixed_precision else 2e-6,
                    )
            assert ema.n_averaged.item() == step
            assert ema.module.batches.item() == ref_ema.module.batches.item()
            assert model.batches.item() == step
            for parameter, reference in zip(ema.module.parameters(), ref_ema.module.parameters(), strict=True):
                torch.testing.assert_close(parameter, reference, rtol=rtol, atol=atol if mixed_precision else 3e-6)

    @pytest.mark.gpu
    @_requires_cuda
    @_requires_linux
    @_requires_full_step_backend
    @pytest.mark.parametrize(
        "dtype",
        [
            pytest.param(torch.float32, id="fp32"),
            pytest.param(torch.float16, id="fp16"),
            pytest.param(torch.bfloat16, marks=_requires_native_cuda_bf16, id="bf16"),
        ],
    )
    def test_cached_replay_applies_current_learning_rates(self, dtype: torch.dtype) -> None:
        """Replaying a graph after the rates change updates each group with its new rate, not the recorded one."""
        assert FullStepGraph.backend_available(torch.device("cuda"))
        model = _Detector().cuda()
        reference = deepcopy(model)
        model_config = RFDETRNanoConfig(pretrain_weights=None, num_classes=3, group_detr=1)
        criterion, _ = build_criterion_from_config(model_config, TrainConfig(dataset_dir=".", multi_scale=False))
        optimizer, reference_optimizer = _two_group_adamw(model), _two_group_adamw(reference)
        runner = FullStepGraph(
            model,
            criterion.cuda(),
            optimizer,
            0.1,
            torch.amp.GradScaler("cuda", init_scale=8) if dtype == torch.float16 else None,
            None,
            (),
            (),
            0.0,
            0,
            autocast_dtype=None if dtype == torch.float32 else dtype,
        )
        samples, targets = _make_batch(batch_size=2, channels=4)
        samples = samples.to(torch.device("cuda"))
        targets = [{name: value.cuda() for name, value in target.items()} for target in targets]
        graphs = []
        # The first call warms up, the second records its graph, and the last two only replay it.
        for rates in ((1e-3, 2e-3), (1e-3, 2e-3), (0.0, 1e-2), (1e-2, 0.0)):
            groups = zip(optimizer.param_groups, reference_optimizer.param_groups, rates, strict=True)
            for group, reference_group, rate in groups:
                group["lr"] = reference_group["lr"] = rate

            # Lightning calls the runner inside its precision context, so the compiled loss sees it too.
            with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
                runner(samples, targets)

            graphs.append(runner._graph)
            # Ordinary AdamW steps on the update's own gradients, so mixed-precision rounding cannot hide a wrong rate.
            for parameter, expected in zip(model.parameters(), reference.parameters(), strict=True):
                expected.grad = parameter.grad.clone()
            reference_optimizer.step()
            for parameter, expected in zip(model.parameters(), reference.parameters(), strict=True):
                torch.testing.assert_close(parameter, expected, rtol=0, atol=1e-6)
        assert graphs[0] is None and graphs[1] is not None
        assert graphs[2] is graphs[1] and graphs[3] is graphs[1]

    @pytest.mark.gpu
    @_requires_cuda
    @_requires_linux
    @_requires_full_step_backend
    def test_nano_trainer_fit_and_resume(self, tmp_path: Path, request: pytest.FixtureRequest) -> None:
        """Nano's public flag captures real Lightning updates, logs LR and validation, and resumes all counters."""
        assert FullStepGraph.backend_available(torch.device("cuda"))
        # Start in FP16 and resume in BF16 with the same FP32 detector inputs. A graph cache that
        # loses the autocast dtype can otherwise return FP16 detections in the BF16 run.
        fp16_then_bf16 = torch.cuda.get_device_capability()[0] >= 8
        previous_mode = torch.get_deterministic_debug_mode()
        request.addfinalizer(lambda: torch.set_deterministic_debug_mode(previous_mode))
        model_config = RFDETRNanoConfig(
            full_step_cuda_graph=True,
            pretrain_weights=None,
            resolution=96,
            num_classes=3,
            num_queries=12,
            num_select=12,
            group_detr=1,
        )
        train_config = TrainConfig(
            dataset_dir=str(tmp_path),
            batch_size=1,
            devices=1,
            epochs=2,
            multi_scale=False,
            lr_scheduler="cosine",
            compute_val_loss=True,
            use_ema=True,
        )
        batches = [_make_batch(batch_size=1, h=96, w=96) for _ in range(3)]
        train_loader = DataLoader(batches, batch_size=None)
        val_loader = DataLoader(batches[:1], batch_size=None)
        progress = []
        precisions = []
        logit_dtypes = []

        class RecordUpdates(Callback):
            """Snapshot training counters before Lightning tears down the graph after fit."""

            def on_train_batch_start(
                self, trainer: Trainer, pl_module: RFDETRModelModule, batch: object, batch_idx: int
            ) -> None:
                """Note the logits' dtype each time the fit runs its compiled detector: at warm-up and at recording."""
                if batch_idx != 0:
                    return
                runner = pl_module._full_step_runner
                assert runner is not None
                compiled_forward = runner._forward

                def recording_forward(images: Tensor, mask: Tensor) -> dict[str, Tensor]:
                    """Run the compiled detector and note its logits' dtype."""
                    outputs = compiled_forward(images, mask)
                    logit_dtypes.append(outputs["pred_logits"].dtype)
                    return outputs

                runner._forward = recording_forward

            def on_train_batch_end(
                self, trainer: Trainer, pl_module: RFDETRModelModule, outputs: object, batch: object, batch_idx: int
            ) -> None:
                """Require exactly one completed AdamW and EMA update for every Lightning step."""
                runner = pl_module._full_step_runner
                assert runner is not None and runner.ema is not None
                state = next(iter(runner.optimizer.state.values()))
                progress.append((trainer.global_step, runner._graph is not None))
                precisions.append((trainer.precision, runner.scaler is not None))
                assert state["step"].item() == runner.ema.n_averaged.item() == trainer.global_step
                assert {"train/lr", "train/lr_min", "train/lr_max"} <= trainer.callback_metrics.keys()

        checkpoint = tmp_path / "resume.ckpt"
        for epochs in (1, 2):
            module = RFDETRModelModule(model_config, train_config, load_encoder_weights=False)
            precision: Precision = Precision()
            if fp16_then_bf16:
                if epochs == 1:
                    precision = MixedPrecision(
                        "16-mixed", device="cuda", scaler=torch.cuda.amp.GradScaler(init_scale=8)
                    )
                else:
                    precision = MixedPrecision("bf16-mixed", device="cuda")
            trainer = Trainer(
                accelerator="gpu",
                devices=1,
                deterministic=False,
                plugins=[precision],
                max_epochs=epochs,
                callbacks=[RFDETREMACallback(decay=0.9, tau=3), RecordUpdates()],
                gradient_clip_val=0.1,
                logger=False,
                enable_checkpointing=False,
                enable_model_summary=False,
                enable_progress_bar=False,
                num_sanity_val_steps=0,
                default_root_dir=tmp_path,
            )
            trainer.fit(module, train_loader, val_loader, ckpt_path=checkpoint if epochs == 2 else None)
            assert trainer.global_step == trainer.lr_scheduler_configs[0].scheduler.last_epoch == 3 * epochs
            assert torch.isfinite(trainer.callback_metrics["val/loss"])
            if epochs == 1:
                trainer.save_checkpoint(checkpoint)
        assert progress == [(1, False), (2, True), (3, True), (4, False), (5, True), (6, True)]
        # Boxes are FP32 under both precisions, so only the logits show a detector reused from the FP16 fit.
        assert logit_dtypes == ([torch.float16] * 2 + [torch.bfloat16] * 2 if fp16_then_bf16 else [torch.float32] * 4)
        # The resumed fit must really run BF16 without the FP16 scaler, or the dtype check above proves nothing.
        expected = (
            [("16-mixed", True)] * 3 + [("bf16-mixed", False)] * 3 if fp16_then_bf16 else [("32-true", False)] * 6
        )
        assert precisions == expected


class TestLeavingCapture:
    """A change after warm-up and capture hands the same weights, moments and averages to ordinary training."""

    @pytest.mark.usefixtures("cpu_capture")
    @pytest.mark.parametrize(
        ("change", "where", "updates"),
        [
            ("callback", "callback", 4),
            ("group", "callback", 4),
            ("state", "callback", 4),
            ("hook", "module", 4),
            ("accumulation", "module", 3),
            ("freeze", "strategy", 4),
        ],
    )
    def test_ordinary_updates_match_eager_fit(self, tmp_path: Path, change: str, where: str, updates: int) -> None:
        """Leaving capture at the third batch ends with the state of a fit that never captured."""
        module, optimizer, ema, progress = _fit_with_late_change(change, where, tmp_path, "cpu", full_step=True)
        reference, reference_optimizer, reference_ema, ordinary = _fit_with_late_change(
            change, where, tmp_path, "cpu", full_step=False
        )

        assert progress == [(True, False), (True, True), (False, False), (False, False)]
        assert ordinary == [(False, False)] * 4
        assert ema.n_averaged.item() == reference_ema.n_averaged.item() == updates
        assert len(optimizer.state) == len(reference_optimizer.state) > 0
        for actual, expected in zip(module.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)
            assert (actual in optimizer.state) == (expected in reference_optimizer.state)
            for name, value in reference_optimizer.state.get(expected, {}).items():
                torch.testing.assert_close(optimizer.state[actual][name], value, rtol=1e-3, atol=1e-7)
        for actual, expected in zip(ema.module.parameters(), reference_ema.module.parameters(), strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)

    @pytest.mark.gpu
    @_requires_cuda
    @_requires_linux
    @_requires_full_step_backend
    @pytest.mark.parametrize(
        ("change", "where", "steps"),
        [
            pytest.param("callback", "callback", {4}, id="callback"),
            pytest.param("group", "callback", {2, 4}, id="group"),
            pytest.param("freeze", "strategy", {2, 4}, id="freeze"),
        ],
    )
    def test_real_capture_hands_over_its_counters(
        self, tmp_path: Path, change: str, where: str, steps: set[int]
    ) -> None:
        """On CUDA the updates after a recorded one are ordinary and advance AdamW and EMA exactly once each."""
        module, optimizer, ema, progress = _fit_with_late_change(change, where, tmp_path, "gpu", full_step=True)

        assert progress == [(True, False), (True, True), (False, False), (False, False)]
        assert ema.n_averaged.item() == 4
        assert {int(state["step"]) for state in optimizer.state.values()} == steps
        assert all(torch.isfinite(parameter).all() for parameter in module.parameters())


class TestFullStepStaging:
    """A batch is copied into buffers whose target capacity only grows, together with the current learning rates."""

    def test_capacity_grows_past_128_targets(self, staging_runner: FullStepGraph) -> None:
        """An image with 129 targets doubles the slots to 256, stages every row and records the update again."""
        staging_runner(*_batch_with_targets(3))
        staging_runner(*_batch_with_targets(3))
        assert staging_runner._capacity == 128 and staging_runner._graph is not None
        samples, targets = _batch_with_targets(129)

        staging_runner(samples, targets)

        assert staging_runner._capacity == 256 and staging_runner._graph is None
        assert tuple(staging_runner._targets.boxes.shape) == (1, 256, 4)
        assert staging_runner._targets.counts.tolist() == [129]
        assert staging_runner._targets.labels[0, :129].tolist() == list(range(129))
        torch.testing.assert_close(staging_runner._targets.boxes[0, :129], targets[0]["boxes"])

    def test_capacity_never_shrinks(self, staging_runner: FullStepGraph) -> None:
        """After a 129-target image, a 5-target image keeps the 256 slots and stages only its own rows as real."""
        staging_runner(*_batch_with_targets(129))

        staging_runner(*_batch_with_targets(5))

        assert staging_runner._capacity == 256 and staging_runner._signature[-1] == 256
        assert staging_runner._targets.counts.tolist() == [5]

    @pytest.mark.parametrize("staged", [False, True])
    @pytest.mark.parametrize("count", [0, 1, 3])
    def test_target_count_must_match_images(self, staging_runner: FullStepGraph, staged: bool, count: int) -> None:
        """Two images need two targets, on the first batch and once buffers for two images exist."""
        samples, targets = _make_batch(batch_size=2)
        if staged:
            staging_runner(samples, targets)

        with pytest.raises(ValueError, match=f"{count} targets for 2 images"):
            staging_runner(samples, (targets * 2)[:count])

    def test_rates_follow_group_learning_rates(self, staging_runner: FullStepGraph) -> None:
        """Every step stages the learning rate each group holds at that step, also once the update is recorded."""
        for step in (1, 2, 3):
            for index, group in enumerate(staging_runner.optimizer.param_groups, start=1):
                group["lr"] = 0.001 * index / step

            staging_runner(*_batch_with_targets(3))

            assert staging_runner.rates.tolist() == pytest.approx([0.001 / step, 0.002 / step])

    @patch("rfdetr.training.full_step_graph.torch.cuda.graph")
    def test_recording_checks_only_its_own_thread(self, graph: MagicMock, staging_runner: FullStepGraph) -> None:
        """The second batch records in "thread_local" mode, so CUDA calls of data-loader threads cannot break it."""
        staging_runner(*_batch_with_targets(3))
        graph.assert_not_called()

        staging_runner(*_batch_with_targets(3))

        assert graph.call_args.kwargs["capture_error_mode"] == "thread_local"

    @pytest.mark.gpu
    @_requires_cuda
    def test_recording_survives_cuda_calls_of_another_thread(self, mocker: MockerFixture) -> None:
        """A thread that allocates CUDA memory during the recording neither fails nor changes the replayed update."""
        device = torch.device("cuda", torch.cuda.current_device())
        weight = torch.zeros((), device=device)
        runner = object.__new__(FullStepGraph)
        runner.device = device
        runner.optimizer = _two_group_adamw(_Detector())
        runner.rates, runner._last_rates = torch.empty(2), ()
        runner._stream = torch.cuda.Stream(device)
        runner._graph, runner._signature, runner._capacity, runner._warm, runner._metrics = None, (), 0, False, {}

        def allocate() -> None:
            """Call cudaMalloc, which "global" capture mode forbids in every thread of the process."""
            torch.empty(64 << 20, dtype=torch.uint8, device=device)

        def update() -> dict[str, Tensor]:
            """Add one to the weight; while this is recorded, another thread allocates memory the cache cannot serve."""
            if torch.cuda.is_current_stream_capturing():
                with ThreadPoolExecutor(max_workers=1) as pool:
                    pool.submit(allocate).result()
            weight.add_(1)
            return {"weight": weight}

        mocker.patch.object(runner, "_compute", side_effect=update)
        torch.cuda.empty_cache()
        samples, targets = _batch_with_targets(3)
        samples = samples.to(device)
        targets = [{name: value.to(device) for name, value in target.items()} for target in targets]

        weights = [runner(samples, targets)["weight"].item() for _ in range(4)]

        assert runner._graph is not None
        assert weights == [1.0, 2.0, 3.0, 4.0]
