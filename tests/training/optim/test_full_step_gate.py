# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Full-step capture eligibility and its effect on the combined AdamW+EMA update, checked on a fake CUDA trainer."""

from __future__ import annotations

from functools import wraps
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
from pytest_mock import MockerFixture
from pytorch_lightning import Callback, Trainer
from pytorch_lightning.plugins.precision import MixedPrecision
from pytorch_lightning.strategies import SingleDeviceStrategy
from torch import nn
from torch.optim import optimizer as torch_optimizer_module

from rfdetr.config import MultiScale, RFDETRNanoConfig
from rfdetr.models._captured_detection import PackedDetectionLoss, PackedTargets
from rfdetr.models.lwdetr import build_criterion_from_config
from rfdetr.training import module_model
from rfdetr.training.callbacks.drop_schedule import DropPathCallback
from rfdetr.training.full_step_graph import FullStepGraph
from rfdetr.training.fused_adamw_ema import FusedAdamWEMA
from rfdetr.training.module_model import RFDETRModelModule
from rfdetr.utilities.tensors import NestedTensor
from tests._markers import _requires_bf16_compiled_loss
from tests.training.helpers import _base_train_config, _build_module


class _DynamicOptimizerCallback(Callback):
    """Supply an optimizer hook through the same lookup Lightning uses to invoke it."""

    def __getattribute__(self, name: str) -> object:
        """Return the custom bound method for the optimizer hook."""
        if name == "on_before_optimizer_step":
            return self.record_step
        return super().__getattribute__(name)

    def record_step(self, trainer: Trainer, pl_module: RFDETRModelModule, optimizer: torch.optim.Optimizer) -> None:
        """Record the call that the captured step would skip."""
        self.called = True


class _CustomBackwardModule(RFDETRModelModule):
    """Override backward while retaining the ordinary backward update."""

    def backward(self, loss: torch.Tensor, *args: Any, **kwargs: Any) -> None:
        """Delegate to Lightning's ordinary backward."""
        super().backward(loss, *args, **kwargs)


def _capture_eligible_module(tmp_path: Path | None) -> RFDETRModelModule:
    """Build a Nano detection module whose setup passes every full-step capture check on a fake CUDA trainer.

    The module reports an indexed CUDA device and carries the real IA-BCE criterion. Its trainer runs one device with
    BF16 mixed precision, Lightning's single-device strategy, no callbacks and one built-in AdamW. Compilation is
    marked active and EMA updates every step, so the combined AdamW+EMA update is also within reach once CUDA, BF16
    and its Triton kernel are reported available.

    Args:
        tmp_path: Output directory for the train config, or ``None``.

    Returns:
        The module, with its trainer attached.

    Examples:
        >>> module = _capture_eligible_module(None)
        >>> module.device, module.trainer.precision, type(module.criterion).__name__
        (device(type='cuda', index=0), 'bf16-mixed', 'SetCriterion')
    """
    model_config = RFDETRNanoConfig(pretrain_weights=None, device="cpu", num_classes=3, full_step_cuda_graph=True)
    train_config = _base_train_config(tmp_path, use_ema=True, ema_update_interval=1, devices=1, num_nodes=1)
    module, *_ = _build_module(model_config=model_config, train_config=train_config)
    module.criterion, _ = build_criterion_from_config(model_config, train_config)
    module._device = torch.device("cuda", 0)
    module._compile_active = True
    module._trainer = MagicMock(
        world_size=1,
        accumulate_grad_batches=1,
        precision="bf16-mixed",
        precision_plugin=object.__new__(MixedPrecision),
        strategy=object.__new__(SingleDeviceStrategy),
        callbacks=[],
        gradient_clip_val=0.1,
        gradient_clip_algorithm="norm",
        estimated_stepping_batches=100,
        optimizers=[torch.optim.AdamW([nn.Parameter(torch.zeros(2))])],
    )
    return module


def _param_dicts() -> list[dict[str, Any]]:
    """Return one parameter group, standing in for the mocked model's layer-wise groups.

    Examples:
        >>> [tuple(group["params"][0].shape) for group in _param_dicts()]
        [(4, 4)]
    """
    return [{"params": [nn.Parameter(torch.randn(4, 4))], "lr": 1e-4}]


def _square_batch(side: int) -> tuple[NestedTensor, list[dict[str, torch.Tensor]]]:
    """Return a one-image training batch of ``side`` by ``side`` pixels with no padding and no boxes.

    Args:
        side: Height and width of the image.

    Returns:
        The samples and their one, empty, target dictionary.

    Examples:
        >>> samples, targets = _square_batch(32)
        >>> tuple(samples.tensors.shape), len(targets)
        ((1, 3, 32, 32), 1)
    """
    samples = NestedTensor(torch.zeros(1, 3, side, side), torch.zeros(1, side, side, dtype=torch.bool))
    return samples, [{"labels": torch.zeros(0, dtype=torch.int64), "boxes": torch.zeros(0, 4)}]


@pytest.fixture
def capture_backend(mocker: MockerFixture) -> None:
    """Report the compiled CUDA matcher's backend as available and deterministic algorithms as off.

    That is a Linux NVIDIA host with Triton, in a fit run with ``deterministic=False``. The suite's autouse seeding
    turns deterministic algorithms on, which alone declines capture on PyTorch before 2.9, so without this every
    eligibility check here would fail, or pass for that reason instead of its own.

    Examples:
        >>> capture_backend(mocker)  # doctest: +SKIP
        # Needs pytest's mocker fixture; cannot run standalone.
    """
    mocker.patch.object(module_model.FullStepGraph, "backend_available", return_value=True)
    mocker.patch.object(torch, "are_deterministic_algorithms_enabled", return_value=False)


@pytest.fixture
def combined_update_runtime(mocker: MockerFixture) -> None:
    """Report CUDA with BF16 support and a Triton that provides the combined AdamW+EMA kernels.

    Examples:
        >>> combined_update_runtime(mocker)  # doctest: +SKIP
        # Needs pytest's mocker fixture; cannot run standalone.
    """
    mocker.patch("rfdetr.training.module_model.torch.cuda.is_available", return_value=True)
    mocker.patch("rfdetr.training.module_model.torch.cuda.is_bf16_supported", return_value=True)
    mocker.patch("rfdetr.training.module_model._has_fused_adamw_ema_kernel", return_value=True)


@_requires_bf16_compiled_loss
@pytest.mark.usefixtures("capture_backend", "combined_update_runtime")
class TestCombinedUpdateWithFullStepCapture:
    """Full-step capture and the combined AdamW+EMA update must respect Lightning's clipping hook."""

    def test_eligible_setup_has_no_unsupported_reason(self, tmp_path: Path) -> None:
        """The fake CUDA trainer and Nano configs pass every check made before the optimizer exists."""
        module = _capture_eligible_module(tmp_path)

        assert module._full_step_unsupported_reason() is None

    def test_rectangular_resolution_declines_capture(self, tmp_path: Path) -> None:
        """A rectangular resolution with a matching positional grid stays on the ordinary training path."""
        module = _capture_eligible_module(tmp_path)
        module.model_config.resolution = (320, 448)
        module.model_config.positional_encoding_size = (20, 28)

        assert module._full_step_unsupported_reason() == "full-step CUDA capture requires a square resolution"

    def test_capture_eligible_run_builds_plain_adamw(self, mocker: MockerFixture, tmp_path: Path) -> None:
        """A run that capture will take gets plain AdamW, which the captured step updates itself."""
        module = _capture_eligible_module(tmp_path)
        mocker.patch("rfdetr.training._module_optim.get_param_dict", return_value=_param_dicts())

        optimizer = module.configure_optimizers()["optimizer"]

        assert type(optimizer) is torch.optim.AdamW

    def test_declined_capture_keeps_combined_update(self, mocker: MockerFixture, tmp_path: Path) -> None:
        """Per-batch multi-scale rules capture out before the optimizer is built, so the combined update stays."""
        module = _capture_eligible_module(tmp_path)
        module.train_config.multi_scale = MultiScale.PER_BATCH
        mocker.patch("rfdetr.training._module_optim.get_param_dict", return_value=_param_dicts())

        optimizer = module.configure_optimizers()["optimizer"]

        assert isinstance(optimizer, FusedAdamWEMA)

    @pytest.mark.parametrize("wrapped", [False, True])
    def test_custom_clipping_disables_capture_and_combined_update(
        self, mocker: MockerFixture, tmp_path: Path, wrapped: bool
    ) -> None:
        """A subclass disabling clipping must keep control even when it preserves the parent hook's metadata."""
        module = _capture_eligible_module(tmp_path)
        mocker.patch("rfdetr.training._module_optim.get_param_dict", autospec=True, return_value=_param_dicts())

        def disable_clipping(self: RFDETRModelModule, *args: Any, **kwargs: Any) -> None:
            """Leave gradients untouched."""
            return None

        hook = wraps(RFDETRModelModule.configure_gradient_clipping)(disable_clipping) if wrapped else disable_clipping
        module.__class__ = type("UnclippedModule", (RFDETRModelModule,), {"configure_gradient_clipping": hook})

        assert module._full_step_unsupported_reason() == (
            "the module overrides an intermediate gradient, clipping or optimizer hook"
        )
        assert type(module.configure_optimizers()["optimizer"]) is torch.optim.AdamW

    def test_dynamically_resolved_callback_hook_declines_capture(self, tmp_path: Path) -> None:
        """A callback supplying an optimizer hook through live lookup keeps its host-side call."""
        module = _capture_eligible_module(tmp_path)
        module.trainer.callbacks = [_DynamicOptimizerCallback()]

        assert module._full_step_unsupported_reason() == ("a callback needs an intermediate gradient or optimizer hook")

    @pytest.mark.parametrize(
        ("module_class", "callback_class"),
        [
            pytest.param(_CustomBackwardModule, Callback, id="module-backward"),
            pytest.param(RFDETRModelModule, _DynamicOptimizerCallback, id="dynamic-callback"),
        ],
    )
    def test_custom_step_hook_fallback_calls_global_optimizer_hook_once(
        self,
        mocker: MockerFixture,
        tmp_path: Path,
        module_class: type[RFDETRModelModule],
        callback_class: type[Callback],
    ) -> None:
        """Declining capture for a Lightning hook keeps one global optimizer hook call per update."""
        module = _capture_eligible_module(tmp_path)
        module.__class__ = module_class
        module.trainer.callbacks = [callback_class()]
        param_dicts = _param_dicts()
        mocker.patch("rfdetr.training._module_optim.get_param_dict", autospec=True, return_value=param_dicts)
        hook = mocker.Mock(return_value=None)
        with torch_optimizer_module.register_optimizer_step_pre_hook(hook):
            optimizer = module.configure_optimizers()["optimizer"]
            parameter = param_dicts[0]["params"][0]
            parameter.grad = torch.ones_like(parameter)

            optimizer.step()

        hook.assert_called_once()
        assert type(optimizer) is torch.optim.AdamW

    def test_gate_builds_runner_around_the_plain_adamw(self, mocker: MockerFixture, tmp_path: Path) -> None:
        """The optimizer built for capture passes the gate at train start, which then builds the runner."""
        module = _capture_eligible_module(tmp_path)
        mocker.patch("rfdetr.training._module_optim.get_param_dict", return_value=_param_dicts())
        module.trainer.optimizers = [module.configure_optimizers()["optimizer"]]
        runner_class = mocker.patch.object(module_model, "FullStepGraph")
        runner_class.backend_available.return_value = True

        module._configure_full_step_runner()

        assert module._full_step_runner is runner_class.return_value

    @pytest.mark.parametrize("change", ["accumulation", "criterion-hook"])
    def test_plain_adamw_stays_clipped_after_eligibility_changes(
        self, mocker: MockerFixture, tmp_path: Path, change: str
    ) -> None:
        """Gradients stay clipped when capture is ruled out after plain AdamW was already built for it.

        A scheduler can raise ``accumulate_grad_batches`` mid-fit, and a hook can be registered later. Either rules
        capture out, so the combined update then looks applicable although the optimizer in use is the plain AdamW,
        which does not clip on its own.
        """
        module = _capture_eligible_module(tmp_path)
        mocker.patch("rfdetr.training._module_optim.get_param_dict", return_value=_param_dicts())
        optimizer = module.configure_optimizers()["optimizer"]
        parameter = optimizer.param_groups[0]["params"][0]
        parameter.grad = torch.full_like(parameter, 10.0)
        if change == "accumulation":
            module.trainer.accumulate_grad_batches = 4
        else:
            module.criterion.register_forward_hook(lambda *args: None)

        module.configure_gradient_clipping(optimizer, gradient_clip_val=0.1, gradient_clip_algorithm="norm")

        assert parameter.grad.norm().item() == pytest.approx(0.1, rel=1e-3)


@_requires_bf16_compiled_loss
@pytest.mark.usefixtures("capture_backend")
class TestLossModuleHooks:
    """The captured loss never calls the criterion or matcher modules, so their forward hooks decline capture."""

    @pytest.mark.parametrize("owner", ["criterion", "matcher"])
    @pytest.mark.parametrize("register", ["register_forward_pre_hook", "register_forward_hook"])
    def test_forward_hook_declines_capture(self, tmp_path: Path, owner: str, register: str) -> None:
        """A forward or pre-forward hook on the criterion or its matcher is the reason the gate gives."""
        module = _capture_eligible_module(tmp_path)
        hooked = module.criterion if owner == "criterion" else module.criterion.matcher
        getattr(hooked, register)(lambda *args: None)

        assert module._full_step_unsupported_reason() == "the criterion or matcher has a forward hook"


@_requires_bf16_compiled_loss
@pytest.mark.usefixtures("capture_backend")
class TestScheduledDropCallback:
    """Graph replay skips the Python that applies per-step drop rates, so a drop schedule declines capture."""

    def test_drop_path_callback_declines_capture(self, tmp_path: Path) -> None:
        """A dropout schedule added straight to the trainer, with ``drop_path`` left at zero, declines capture."""
        module = _capture_eligible_module(tmp_path)
        module.trainer.callbacks = [DropPathCallback(dropout=0.1, mode="early", cutoff_epoch=1)]

        assert module._full_step_unsupported_reason() == "the callback updates dropout or drop path between batches"


@_requires_bf16_compiled_loss
@pytest.mark.usefixtures("capture_backend")
class TestGlobalOptimizerHooks:
    """A step hook registered for every optimizer would run while recording but never on replay."""

    @pytest.mark.parametrize("register", ["register_optimizer_step_pre_hook", "register_optimizer_step_post_hook"])
    def test_global_optimizer_hook_declines_capture(
        self, mocker: MockerFixture, request: pytest.FixtureRequest, tmp_path: Path, register: str
    ) -> None:
        """A global step pre- or post-hook leaves the runner unbuilt and is named in the warning."""
        module = _capture_eligible_module(tmp_path)
        runner_class = mocker.patch.object(module_model, "FullStepGraph")
        runner_class.backend_available.return_value = True
        warning = mocker.patch.object(module_model.logger, "warning")
        handle = getattr(torch_optimizer_module, register)(lambda *args: None)
        request.addfinalizer(handle.remove)

        module._configure_full_step_runner()

        assert module._full_step_runner is None
        assert warning.call_args.args[1] == "global optimizer step hooks need to run on the host for every update"


@_requires_bf16_compiled_loss
@pytest.mark.usefixtures("capture_backend")
class TestGlobalModuleHooks:
    """A hook registered for every module would run while recording but never on replay."""

    @pytest.mark.parametrize(
        "register",
        [
            "register_module_forward_pre_hook",
            "register_module_forward_hook",
            "register_module_full_backward_pre_hook",
            "register_module_full_backward_hook",
        ],
    )
    def test_global_module_hook_declines_capture(
        self, mocker: MockerFixture, request: pytest.FixtureRequest, tmp_path: Path, register: str
    ) -> None:
        """A global forward or backward hook leaves the runner unbuilt and is named in the warning."""
        module = _capture_eligible_module(tmp_path)
        runner_class = mocker.patch.object(module_model, "FullStepGraph")
        runner_class.backend_available.return_value = True
        warning = mocker.patch.object(module_model.logger, "warning")
        handle = getattr(nn.modules.module, register)(lambda *args: None)
        request.addfinalizer(handle.remove)

        module._configure_full_step_runner()

        assert module._full_step_runner is None
        assert warning.call_args.args[1] == "the detector, criterion or matcher has a forward or backward hook"


@pytest.mark.usefixtures("capture_backend")
class TestOffGridFallback:
    """A training batch off the native input grid hands the rest of the fit to the ordinary training path."""

    def test_off_grid_batch_releases_runner_and_warns(self, mocker: MockerFixture, tmp_path: Path) -> None:
        """A batch one patch smaller than the model resolution drops the runner and names its shape in a warning."""
        module = _capture_eligible_module(tmp_path)
        module._full_step_runner = MagicMock()
        warning = mocker.patch.object(module_model.logger, "warning")
        side = module.model_config.resolution - module.model_config.patch_size

        module.on_train_batch_start(_square_batch(side), 0)

        assert module._full_step_runner is None
        assert str((1, 3, side, side)) in warning.call_args.args[1]

    @_requires_bf16_compiled_loss
    def test_native_batch_keeps_runner(self, tmp_path: Path) -> None:
        """A batch at the model resolution keeps replaying the captured step."""
        module = _capture_eligible_module(tmp_path)
        runner = MagicMock(optimizer=module.trainer.optimizers[0], bindings=module._full_step_bindings())
        runner.optimizer_changed.return_value = False
        module._full_step_runner = runner

        module.on_train_batch_start(_square_batch(module.model_config.resolution), 0)

        assert module._full_step_runner is runner

    @_requires_bf16_compiled_loss
    @pytest.mark.usefixtures("combined_update_runtime")
    def test_fallback_keeps_the_optimizer_choice(self, tmp_path: Path) -> None:
        """After the fallback the fixed setup still allows capture, so clipping agrees with the plain AdamW built."""
        module = _capture_eligible_module(tmp_path)
        module._full_step_runner = MagicMock()

        module.on_train_batch_start(_square_batch(module.model_config.resolution // 2), 0)

        assert module._use_fused_adamw_ema is False


class TestRunnerRelease:
    """A runner left behind by a fit that raised is released before the next fit copies the module."""

    def test_setup_releases_a_runner_left_by_a_failed_fit(self, tmp_path: Path) -> None:
        """Setting up a new stage drops a runner that ``on_fit_end`` never got to release."""
        module = _capture_eligible_module(tmp_path)
        module._full_step_runner = MagicMock()

        module.setup("fit")

        assert module._full_step_runner is None


class TestCapturedAssignmentShape:
    """Every supervised exit must fit the matcher before the compiled loss runs."""

    @pytest.mark.parametrize("exit_name", ["final", "auxiliary", "encoder"])
    def test_refuses_unsupported_exit_before_compiled_loss(self, mocker: MockerFixture, exit_name: str) -> None:
        """A shape outside the assignment index range raises an actionable host error."""
        criterion = _capture_eligible_module(None).criterion
        criterion.group_detr = 1
        runner = object.__new__(FullStepGraph)
        runner.optimizer = mocker.Mock(spec=torch.optim.Optimizer)
        runner._packed_loss = PackedDetectionLoss(criterion)
        runner._images = torch.empty(0)
        runner._mask = torch.empty(0, dtype=torch.bool)
        runner._targets = PackedTargets(
            torch.empty((2049, 1024, 4), device="meta"),
            torch.empty((2049, 1024), dtype=torch.long, device="meta"),
            torch.empty(2049, dtype=torch.long, device="meta"),
        )
        ordinary = {"pred_logits": torch.empty((2049, 16, 1), device="meta")}
        oversized = {"pred_logits": torch.empty((2049, 1024, 1), device="meta")}
        exits = {"final": oversized, "auxiliary": {"aux_outputs": [oversized]}, "encoder": {"enc_outputs": oversized}}
        runner._forward = mocker.Mock(return_value={**ordinary, **exits[exit_name]})
        runner._loss = mocker.Mock(side_effect=AssertionError("Unsupported shape reached the compiled loss"))

        with pytest.raises(ValueError, match="32-bit.*full_step_cuda_graph=False"):
            runner._compute()

        runner._loss.assert_not_called()


class TestFailedRecording:
    """A graph whose recording raised is incomplete, so the runner must not keep it for replay."""

    def test_failed_recording_leaves_no_graph(self, mocker: MockerFixture) -> None:
        """When the update raises while being recorded, the runner holds no graph afterwards."""
        for name in ("CUDAGraph", "graph", "stream", "current_stream"):
            mocker.patch(f"rfdetr.training.full_step_graph.torch.cuda.{name}")
        runner = object.__new__(FullStepGraph)
        runner.device = torch.device("cpu")
        runner.optimizer = MagicMock(param_groups=[{"lr": 1e-4}])
        runner.rates, runner._last_rates = torch.empty(1), ()
        runner._stream = MagicMock()
        runner._graph, runner._signature, runner._capacity, runner._warm, runner._metrics = None, (), 0, False, {}
        mocker.patch.object(runner, "_compute", side_effect=[{}, RuntimeError("recording failed")])
        samples, targets = _square_batch(32)
        runner(samples, targets)  # the warm-up update

        with pytest.raises(RuntimeError, match="recording failed"):
            runner(samples, targets)

        assert runner._graph is None


@_requires_bf16_compiled_loss
class TestLearningRateLogging:
    """Replay skips the precision-plugin step that logs rates eagerly, so the captured branch logs them itself."""

    def test_captured_step_logs_learning_rates(self, mocker: MockerFixture, tmp_path: Path) -> None:
        """A training step through the runner logs ``train/lr``, ``train/lr_min`` and ``train/lr_max``."""
        module = _capture_eligible_module(tmp_path)
        losses = {name: torch.tensor(1.0) for name in module.criterion.weight_dict}
        module._full_step_runner = MagicMock(return_value=losses, optimizer=module.trainer.optimizers[0])
        mocker.patch.object(module, "_full_step_batch_reason", return_value=None)
        log = mocker.patch.object(module, "log")
        mocker.patch.object(module, "log_dict")

        module.training_step(_square_batch(module.model_config.resolution), 0)

        logged = {call.args[0] for call in log.call_args_list}
        assert {"train/lr", "train/lr_min", "train/lr_max"} <= logged
