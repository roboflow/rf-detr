# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Full-step capture eligibility and its effect on the combined AdamW+EMA update, checked on a fake CUDA trainer."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
from pytest_mock import MockerFixture
from pytorch_lightning.plugins.precision import MixedPrecision
from pytorch_lightning.strategies import SingleDeviceStrategy
from torch import nn
from torch.optim import optimizer as torch_optimizer_module

from rfdetr.config import MultiScale, RFDETRNanoConfig
from rfdetr.datasets.transforms import GEOMETRIC_TRANSFORMS
from rfdetr.models.lwdetr import build_criterion_from_config
from rfdetr.training import module_model
from rfdetr.training.callbacks.drop_schedule import DropPathCallback
from rfdetr.training.fused_adamw_ema import FusedAdamWEMA
from rfdetr.training.module_model import RFDETRModelModule
from rfdetr.utilities.tensors import NestedTensor
from tests.training.helpers import _base_train_config, _build_module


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
    """Report the compiled CUDA matcher's backend as available, as on a Linux NVIDIA host with Triton.

    Examples:
        >>> capture_backend(mocker)  # doctest: +SKIP
        # Needs pytest's mocker fixture; cannot run standalone.
    """
    mocker.patch.object(module_model.FullStepGraph, "backend_available", return_value=True)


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


@pytest.mark.usefixtures("capture_backend", "combined_update_runtime")
class TestCombinedUpdateWithFullStepCapture:
    """The combined AdamW+EMA update is withheld only when full-step capture can actually run."""

    def test_eligible_setup_has_no_static_reason(self, tmp_path: Path) -> None:
        """The fake CUDA trainer and Nano configs pass every check made before the optimizer exists."""
        module = _capture_eligible_module(tmp_path)

        assert module._full_step_static_reason() is None

    def test_capture_eligible_run_builds_plain_adamw(self, mocker: MockerFixture, tmp_path: Path) -> None:
        """A run that capture will take gets plain AdamW, which the captured step updates itself."""
        module = _capture_eligible_module(tmp_path)
        mocker.patch("rfdetr.training.module_model.get_param_dict", return_value=_param_dicts())

        optimizer = module.configure_optimizers()["optimizer"]

        assert type(optimizer) is torch.optim.AdamW

    def test_statically_declined_capture_keeps_combined_update(self, mocker: MockerFixture, tmp_path: Path) -> None:
        """Per-batch multi-scale rules capture out before the optimizer is built, so the combined update stays."""
        module = _capture_eligible_module(tmp_path)
        module.train_config.multi_scale = MultiScale.PER_BATCH
        mocker.patch("rfdetr.training.module_model.get_param_dict", return_value=_param_dicts())

        optimizer = module.configure_optimizers()["optimizer"]

        assert isinstance(optimizer, FusedAdamWEMA)

    def test_gate_builds_runner_around_the_plain_adamw(self, mocker: MockerFixture, tmp_path: Path) -> None:
        """The optimizer built for capture passes the gate at train start, which then builds the runner."""
        module = _capture_eligible_module(tmp_path)
        mocker.patch("rfdetr.training.module_model.get_param_dict", return_value=_param_dicts())
        module.trainer.optimizers = [module.configure_optimizers()["optimizer"]]
        runner_class = mocker.patch.object(module_model, "FullStepGraph")

        module._configure_full_step_runner()

        assert module._full_step_runner is runner_class.return_value

    def test_optimizer_decline_says_combined_update_is_off(self, mocker: MockerFixture, tmp_path: Path) -> None:
        """An optimizer step hook found at train start declines capture and says the combined update stays off."""
        module = _capture_eligible_module(tmp_path)
        module.trainer.optimizers[0].register_step_pre_hook(lambda optimizer, args, kwargs: None)
        logger = mocker.patch.object(module_model, "logger")

        module._configure_full_step_runner()

        assert "AdamW+EMA" in logger.info.call_args.args[0]

    def test_plain_adamw_stays_clipped_after_accumulation_changes(self, mocker: MockerFixture, tmp_path: Path) -> None:
        """Gradients stay clipped when accumulation changes after plain AdamW was built for capture.

        A scheduler can raise ``accumulate_grad_batches`` mid-fit. That rules capture out, so the combined update then
        looks applicable although the optimizer in use is the plain AdamW, which does not clip on its own.
        """
        module = _capture_eligible_module(tmp_path)
        mocker.patch("rfdetr.training.module_model.get_param_dict", return_value=_param_dicts())
        optimizer = module.configure_optimizers()["optimizer"]
        parameter = optimizer.param_groups[0]["params"][0]
        parameter.grad = torch.full_like(parameter, 10.0)
        module.trainer.accumulate_grad_batches = 4

        module.configure_gradient_clipping(optimizer, gradient_clip_val=0.1, gradient_clip_algorithm="norm")

        assert parameter.grad.norm().item() == pytest.approx(0.1, rel=1e-3)


@pytest.mark.usefixtures("capture_backend")
class TestSizeChangingAugmentation:
    """An augmentation that can change the image size moves batches off the native grid, so capture declines."""

    @pytest.mark.parametrize(
        ("aug_config", "names"),
        [
            pytest.param({"CenterCrop": {"height": 320, "width": 320, "p": 1.0}}, "CenterCrop", id="crop"),
            pytest.param(
                {"HorizontalFlip": {"p": 0.5}, "OneOf": [{"RandomResizedCrop": {"size": [320, 320]}}, {"Blur": {}}]},
                "RandomResizedCrop",
                id="list-shorthand-container",
            ),
            pytest.param(
                {"Sequential": {"transforms": [{"OneOf": {"transforms": [{"PadIfNeeded": {}}]}}, {"Resize": {}}]}},
                "PadIfNeeded, Resize",
                id="nested-containers",
            ),
        ],
    )
    def test_size_changing_transform_declines_capture(
        self, tmp_path: Path, aug_config: dict[str, Any], names: str
    ) -> None:
        """A crop, resize or pad anywhere in ``aug_config``, containers included, is named in the decline reason."""
        module = _capture_eligible_module(tmp_path)
        module.train_config.aug_config = aug_config

        assert module._full_step_static_reason() == (
            f"aug_config transforms that can change the image size ({names}) would move batches off the native grid"
        )

    def test_size_preserving_augmentation_keeps_capture(self, tmp_path: Path) -> None:
        """Flips and photometric transforms keep every batch on the native grid, so capture stays eligible."""
        module = _capture_eligible_module(tmp_path)
        module.train_config.aug_config = {"HorizontalFlip": {"p": 0.5}, "RandomBrightnessContrast": {"p": 0.2}}

        assert module._full_step_static_reason() is None

    def test_size_changing_names_are_known_geometric_transforms(self) -> None:
        """Every name the gate looks for is a geometric transform the dataset pipeline knows, so none is misspelled."""
        assert module_model._SIZE_CHANGING_TRANSFORMS <= GEOMETRIC_TRANSFORMS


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

        assert (
            module._full_step_runtime_reason(module.trainer.optimizers)
            == "forward hooks on the criterion or matcher need the eager loss"
        )

    @pytest.mark.usefixtures("combined_update_runtime")
    def test_hook_registered_after_configure_keeps_the_optimizer_choice(
        self, mocker: MockerFixture, tmp_path: Path
    ) -> None:
        """A hook added after the plain AdamW was built for capture leaves the combined-update verdict unchanged."""
        module = _capture_eligible_module(tmp_path)
        mocker.patch("rfdetr.training.module_model.get_param_dict", return_value=_param_dicts())
        module.configure_optimizers()
        module.criterion.register_forward_hook(lambda *args: None)

        assert module._use_fused_adamw_ema is False


@pytest.mark.usefixtures("capture_backend")
class TestScheduledDropCallback:
    """Graph replay skips the Python that applies per-step drop rates, so a drop schedule declines capture."""

    def test_drop_path_callback_declines_capture(self, tmp_path: Path) -> None:
        """A dropout schedule added straight to the trainer, with ``drop_path`` left at zero, declines capture."""
        module = _capture_eligible_module(tmp_path)
        module.trainer.callbacks = [DropPathCallback(dropout=0.1, mode="early", cutoff_epoch=1)]

        assert (
            module._full_step_static_reason()
            == "a DropPathCallback schedule sets drop rates from Python, which graph replay skips"
        )


@pytest.mark.usefixtures("capture_backend")
class TestGlobalOptimizerHooks:
    """A step hook registered for every optimizer would run while recording but never on replay."""

    @pytest.mark.parametrize("register", ["register_optimizer_step_pre_hook", "register_optimizer_step_post_hook"])
    def test_global_optimizer_hook_declines_capture(
        self, request: pytest.FixtureRequest, tmp_path: Path, register: str
    ) -> None:
        """A global step pre- or post-hook is the reason the gate gives, and is removed again after the test."""
        module = _capture_eligible_module(tmp_path)
        handle = getattr(torch_optimizer_module, register)(lambda *args: None)
        request.addfinalizer(handle.remove)

        assert (
            module._full_step_runtime_reason(module.trainer.optimizers)
            == "global optimizer step hooks need to run on the host for every update"
        )


@pytest.mark.usefixtures("capture_backend")
class TestOffGridFallback:
    """A training batch off the native input grid hands the rest of the fit to the ordinary training path."""

    def test_off_grid_batch_releases_runner_and_warns(self, mocker: MockerFixture, tmp_path: Path) -> None:
        """A batch one patch smaller than the model resolution drops the runner and names its size in a warning."""
        module = _capture_eligible_module(tmp_path)
        module._full_step_runner = MagicMock()
        warning = mocker.patch.object(module_model.logger, "warning")
        side = module.model_config.resolution - module.model_config.patch_size

        module.on_train_batch_start(_square_batch(side), 0)

        assert module._full_step_runner is None
        assert (side, side) in warning.call_args.args

    def test_native_batch_keeps_runner(self, tmp_path: Path) -> None:
        """A batch at the model resolution keeps replaying the captured step."""
        module = _capture_eligible_module(tmp_path)
        runner = MagicMock()
        module._full_step_runner = runner

        module.on_train_batch_start(_square_batch(module.model_config.resolution), 0)

        assert module._full_step_runner is runner

    @pytest.mark.usefixtures("combined_update_runtime")
    def test_fallback_keeps_the_optimizer_choice(self, tmp_path: Path) -> None:
        """After the fallback the fixed setup still allows capture, so clipping agrees with the plain AdamW built."""
        module = _capture_eligible_module(tmp_path)
        module._full_step_runner = MagicMock()

        module.on_train_batch_start(_square_batch(module.model_config.resolution // 2), 0)

        assert module._use_fused_adamw_ema is False


class TestLearningRateLogging:
    """Replay skips the precision-plugin step that logs rates eagerly, so the captured branch logs them itself."""

    def test_captured_step_logs_learning_rates(self, mocker: MockerFixture, tmp_path: Path) -> None:
        """A training step through the runner logs ``train/lr``, ``train/lr_min`` and ``train/lr_max``."""
        module = _capture_eligible_module(tmp_path)
        losses = {name: torch.tensor(1.0) for name in module.criterion.weight_dict}
        module._full_step_runner = MagicMock(return_value=losses)
        log = mocker.patch.object(module, "log")
        mocker.patch.object(module, "log_dict")

        module.training_step(_square_batch(module.model_config.resolution), 0)

        logged = {call.args[0] for call in log.call_args_list}
        assert {"train/lr", "train/lr_min", "train/lr_max"} <= logged


class TestRunnerRelease:
    """A runner left behind by a fit that raised is released before the next fit copies the module."""

    def test_setup_releases_a_runner_left_by_a_failed_fit(self, tmp_path: Path) -> None:
        """Setting up a new stage drops a runner that ``on_fit_end`` never got to release."""
        module = _capture_eligible_module(tmp_path)
        module._full_step_runner = MagicMock()

        module.setup("fit")

        assert module._full_step_runner is None
