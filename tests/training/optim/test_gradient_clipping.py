# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Gradient clipping must act on the true gradient on both optimization paths.

Under fp16 mixed precision the backward pass produces gradients multiplied by the ``GradScaler`` scale, and
Lightning unscales them inside ``MixedPrecision.optimizer_step`` right before the optimizer step. Clipping has to
happen after that unscale; clipping the scaled gradients and unscaling afterwards hands the optimizer
``clip_max_norm / scale`` instead of ``clip_max_norm``. Detection/segmentation models clip through Lightning's
automatic optimization, keypoint models clip inside ``RFDETRModelModule`` under manual optimization, so both paths
are run through a real ``Trainer.fit()``.

Lightning rewrites ``precision="16-mixed"`` to bf16 on CPU, so the fp16 cases pass a ``MixedPrecision`` plugin with
an explicit CPU ``GradScaler``, which is the plugin Lightning builds for fp16 runs on CUDA and MPS.

``_TinyModel`` with ``_FakeCriterion`` gives ``loss = dummy.mean()``, so the true gradient on ``dummy`` is ``1.0``
(the mean over an accumulation window is also ``1.0``) and the gradient the optimizer must consume after clipping
is exactly ``clip_max_norm``.

Gradient-level contract of gradient accumulation on the automatic-optimization path.

Lightning normalises the loss returned by ``training_step`` by ``accumulate_grad_batches`` itself
(``ClosureResult.from_training_step_output``) before calling ``backward()``. ``RFDETRModelModule`` must therefore
return the loss unscaled; dividing it again scales every accumulated gradient by ``1/N**2``. Only a real
``Trainer.fit()`` exercises that closure, so this cannot be a stub-trainer unit test.

``_TinyModel`` with ``_FakeCriterion`` gives ``loss = dummy.mean()``, so every microbatch contributes
``d(loss)/d(dummy) = 1`` and the gradient handed to the optimizer after ``N`` accumulated microbatches is exactly
``1.0`` when the normalisation is applied once, and ``1/N`` when it is applied twice.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from itertools import islice
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
from pytest_mock import MockerFixture
from pytorch_lightning import Callback, Trainer
from pytorch_lightning.plugins.precision import MixedPrecision

from rfdetr.config import RFDETRBaseConfig, TrainConfig
from rfdetr.training.module_data import RFDETRDataModule
from rfdetr.training.module_model import RFDETRModelModule
from tests._markers import _requires_torch_xla
from tests.training.helpers import _fake_postprocess, _FakeCriterion, _FakeDataset, _make_param_dicts, _TinyModel

_CLIP_MAX_NORM = 0.1


_INIT_SCALE = 2.0**16


class _KeypointCriterion(_FakeCriterion):
    """``_FakeCriterion`` that accepts the ``num_boxes`` override the manual-optimization path requires."""

    supports_loss_normalizer_override = True


class _CaptureConsumedGradient(Callback):
    """Record ``_TinyModel.dummy.grad`` each time the optimizer's own ``step()`` completes.

    A step post-hook on the underlying optimizer runs after the closure (fp32 automatic optimization runs backward
    inside ``step()``), after Lightning's unscale and after clipping on every path, and before the next ``zero_grad()``,
    so it sees exactly the gradient the update consumed. Steps the ``GradScaler`` skips are not recorded.
    """

    def __init__(self) -> None:
        """Start with no recorded gradients."""
        self.grads: list[float] = []

    def on_train_start(self, trainer: Trainer, pl_module: RFDETRModelModule) -> None:
        """Register the step post-hook once the optimizers exist.

        Examples:
            A minimal stand-in trainer/module (no real ``Trainer.fit()`` needed) proves the hook fires and
            records the gradient exactly once per optimizer step.
            >>> from unittest.mock import MagicMock
            >>> optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.1)
            >>> stub_trainer = MagicMock(optimizers=[optimizer])
            >>> stub_module = MagicMock()
            >>> stub_module.model.dummy.grad.item.return_value = 1.0
            >>> callback = _CaptureConsumedGradient()
            >>> callback.on_train_start(stub_trainer, stub_module)
            >>> _ = optimizer.step()
            >>> callback.grads
            [1.0]
        """

        def _record(optimizer: torch.optim.Optimizer, args: Any, kwargs: Any) -> None:
            """Store the current gradient on ``dummy``."""
            self.grads.append(pl_module.model.dummy.grad.item())

        for optimizer in trainer.optimizers:
            optimizer.register_step_post_hook(_record)


def _configs(tmp_path: Path, keypoints: bool, **train_overrides: Any) -> tuple[RFDETRBaseConfig, TrainConfig]:
    """Build a CPU model config (keypoint or detection) and a one-epoch train config clipping at ``_CLIP_MAX_NORM``.

    Args:
        tmp_path: Directory the dataset and output paths point into.
        keypoints: Whether the model config enables GroupPose keypoints (manual optimization).
        **train_overrides: Train config fields to override.

    Returns:
        The model config and the train config.

    Examples:
        >>> mc, tc = _configs(Path("."), True, clip_max_norm=0)
        >>> mc.use_grouppose_keypoints, tc.clip_max_norm == 0
        (True, True)
    """
    keypoint_kwargs: dict[str, Any] = (
        {"use_grouppose_keypoints": True, "num_keypoints_per_class": [17]} if keypoints else {}
    )
    mc = RFDETRBaseConfig(pretrain_weights=None, device="cpu", num_classes=3, **keypoint_kwargs)
    train_kwargs: dict[str, Any] = {"clip_max_norm": _CLIP_MAX_NORM, **train_overrides}
    tc = TrainConfig(
        dataset_dir=str(tmp_path / "ds"),
        output_dir=str(tmp_path / "out"),
        epochs=1,
        batch_size=2,
        num_workers=0,
        tensorboard=False,
        use_ema=False,
        **train_kwargs,
    )
    return mc, tc


def _patch_tiny_training(mocker: MockerFixture, criterion: _FakeCriterion) -> None:
    """Swap the model, criterion, dataset and parameter groups for ``_TinyModel`` stand-ins around ``criterion``.

    Examples:
        Needs the ``mocker`` fixture, so it cannot run standalone.
        >>> _patch_tiny_training  # doctest: +SKIP
    """
    mocker.patch("rfdetr.training.module_model.build_model_from_config", return_value=_TinyModel())
    mocker.patch(
        "rfdetr.training.module_model.build_criterion_from_config",
        return_value=(criterion, MagicMock(side_effect=_fake_postprocess)),
    )
    mocker.patch("rfdetr.training.module_data.build_dataset", return_value=_FakeDataset(length=20))
    mocker.patch(
        "rfdetr.training._module_optim.get_param_dict", side_effect=lambda args, model: _make_param_dicts(model)
    )


def _fit(
    mc: RFDETRBaseConfig,
    tc: TrainConfig,
    fast_dev_run: int,
    callbacks: list[Callback],
    *,
    ckpt_path: str | None = None,
    **trainer_kwargs: Any,
) -> RFDETRModelModule:
    """Run a real CPU ``Trainer.fit()`` of the module on the patched tiny parts and return the module.

    Examples:
        Needs the training parts patched by ``_patch_tiny_training``.
        >>> _fit  # doctest: +SKIP
    """
    module = RFDETRModelModule(mc, tc)
    datamodule = RFDETRDataModule(mc, tc)
    trainer = Trainer(
        fast_dev_run=fast_dev_run,
        accelerator="cpu",
        enable_progress_bar=False,
        enable_model_summary=False,
        logger=False,
        callbacks=callbacks,
        **trainer_kwargs,
    )
    trainer.fit(module, datamodule, ckpt_path=ckpt_path)
    return module


class TestClipBeforeOptimizerStep:
    """The optimizer must consume the true gradient clipped to ``clip_max_norm``, whatever the precision plugin."""

    @pytest.mark.parametrize(
        "keypoints", [pytest.param(False, id="automatic-detection"), pytest.param(True, id="manual-keypoint")]
    )
    @pytest.mark.parametrize(
        "precision_mode",
        [
            "fp32",
            "fp16-mixed-gradscaler",
            "bf16-mixed",
        ],
    )
    @pytest.mark.parametrize("grad_accum_steps", [1, 2])
    def test_optimizer_consumes_clipped_true_gradient(
        self, tmp_path: Path, mocker: MockerFixture, keypoints: bool, precision_mode: str, grad_accum_steps: int
    ) -> None:
        """One optimizer step per accumulation window must see ``dummy.grad == clip_max_norm``.

        With the clip applied to scaled gradients the fp16 keypoint case sees ``clip_max_norm / 2**16`` instead.
        ``bf16-mixed`` takes the ``scaler=None`` branch Lightning's ``MixedPrecision`` uses for BF16, structurally
        distinct from the FP16 GradScaler-present inline path.
        """
        mc, tc = _configs(tmp_path, keypoints, grad_accum_steps=grad_accum_steps)
        # Mirror build_trainer(): Lightning owns accumulation and clipping on the automatic path only.
        trainer_kwargs: dict[str, Any] = (
            {} if keypoints else {"accumulate_grad_batches": grad_accum_steps, "gradient_clip_val": tc.clip_max_norm}
        )
        if precision_mode == "fp16-mixed-gradscaler":
            scaler = torch.amp.GradScaler("cpu", init_scale=_INIT_SCALE)
            trainer_kwargs["plugins"] = [MixedPrecision("16-mixed", "cpu", scaler=scaler)]
        elif precision_mode == "bf16-mixed":
            trainer_kwargs["plugins"] = [MixedPrecision("bf16-mixed", "cpu")]
        capture = _CaptureConsumedGradient()
        _patch_tiny_training(mocker, _KeypointCriterion() if keypoints else _FakeCriterion())

        _fit(mc, tc, grad_accum_steps, [capture], **trainer_kwargs)

        assert capture.grads == [pytest.approx(_CLIP_MAX_NORM, rel=1e-4)], (
            f"optimizer consumed {capture.grads}; expected one step on the true gradient 1.0 clipped to "
            f"{_CLIP_MAX_NORM}"
        )
        if precision_mode == "fp16-mixed-gradscaler":
            # Guard against the scaler silently disabling itself, which would turn the fp16 cases into fp32 ones.
            assert scaler.is_enabled(), "GradScaler was disabled, so the fp16 case no longer exercises scaling"
            assert scaler.get_scale() == _INIT_SCALE, (
                f"GradScaler scale changed to {scaler.get_scale()}; expected it to stay at {_INIT_SCALE} after one "
                "finite step"
            )


class _CaptureRawGradient(Callback):
    """Record ``_TinyModel.dummy.grad`` from ``on_before_optimizer_step``, before RF-DETR's own hook clips it.

    Lightning calls every registered callback's ``on_before_optimizer_step`` before the ``LightningModule``'s own hook
    of the same name, so a callback here sees the true, unclipped gradient — the opposite end of the gradient's
    lifecycle from :class:`_CaptureConsumedGradient`'s post-clip, post-step view.
    """

    def __init__(self) -> None:
        """Start with no recorded gradients."""
        self.grads: list[float] = []

    def on_before_optimizer_step(
        self, trainer: Trainer, pl_module: RFDETRModelModule, optimizer: torch.optim.Optimizer
    ) -> None:
        """Store the gradient as callbacks see it, ahead of the module's own clip.

        Examples:
            >>> callback = _CaptureRawGradient()
            >>> module = MagicMock()
            >>> module.model.dummy.grad.item.return_value = 1.0
            >>> callback.on_before_optimizer_step(MagicMock(), module, MagicMock())
            >>> callback.grads
            [1.0]
        """
        self.grads.append(pl_module.model.dummy.grad.item())


def test_callback_sees_unclipped_gradient_before_manual_clip(tmp_path: Path, mocker: MockerFixture) -> None:
    """A callback's ``on_before_optimizer_step`` observes the true gradient, not the value clipping produces.

    Lightning fires every callback's ``on_before_optimizer_step`` before the ``LightningModule``'s own hook of the same
    name, so on the manual-optimization (keypoint) path a callback must see ``dummy.grad == 1.0`` (the true gradient)
    even though the optimizer itself ultimately consumes the clipped ``clip_max_norm``.
    """
    mc, tc = _configs(tmp_path, True)
    raw_capture = _CaptureRawGradient()
    consumed_capture = _CaptureConsumedGradient()
    _patch_tiny_training(mocker, _KeypointCriterion())

    _fit(mc, tc, 1, [raw_capture, consumed_capture])

    assert raw_capture.grads == [pytest.approx(1.0, rel=1e-4)], (
        f"callback observed {raw_capture.grads}; expected the true unclipped gradient 1.0"
    )
    assert consumed_capture.grads == [pytest.approx(_CLIP_MAX_NORM, rel=1e-4)], (
        f"optimizer consumed {consumed_capture.grads}; expected the clipped gradient {_CLIP_MAX_NORM}"
    )


class _OverflowCriterion(_KeypointCriterion):
    """Criterion producing a non-finite loss, to exercise the ``GradScaler``'s skip-step path."""

    def __call__(
        self, outputs: dict[str, Any], targets: list[dict[str, Any]], num_boxes: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        """Return the base keypoint loss scaled to ``inf``."""
        return {key: value * float("inf") for key, value in super().__call__(outputs, targets, num_boxes).items()}


def test_overflowing_loss_skips_optimizer_step_and_backs_off_scale(tmp_path: Path, mocker: MockerFixture) -> None:
    """An overflowing (non-finite) loss makes the ``GradScaler`` skip the update, back off its scale, and keep
    parameters finite.

    Every other case in this suite uses a clean finite gradient, so none of them exercise the scaler's own overflow-
    detection path. A forced-inf loss must make ``GradScaler`` skip the optimizer's parameter update (the post-hook that
    records a consumed gradient must never fire), back off its scale, and leave the model's parameters finite.
    """
    mc, tc = _configs(tmp_path, True)
    scaler = torch.amp.GradScaler("cpu", init_scale=_INIT_SCALE)
    capture = _CaptureConsumedGradient()
    _patch_tiny_training(mocker, _OverflowCriterion())

    module = _fit(mc, tc, 1, [capture], plugins=[MixedPrecision("16-mixed", "cpu", scaler=scaler)])

    assert capture.grads == [], (
        f"optimizer consumed {capture.grads}; expected the overflowing step to be skipped entirely, never reaching "
        "the post-clip optimizer.step() hook"
    )
    assert scaler.get_scale() < _INIT_SCALE, (
        f"GradScaler scale stayed at {scaler.get_scale()}; expected it to back off after a non-finite gradient"
    )
    assert all(torch.isfinite(param).all() for param in module.model.parameters()), (
        "model parameters must stay finite after a skipped (non-finite) optimizer step"
    )


def test_zero_clip_max_norm_disables_clipping_on_manual_path(tmp_path: Path, mocker: MockerFixture) -> None:
    """``clip_max_norm=0`` on the manual-optimization (keypoint) path leaves the gradient unclipped.

    ``module_model.py``'s manual-clip helper only calls ``clip_grad_norm_`` when the resolved clip value is strictly
    positive, so the true gradient (``1.0``) must reach the optimizer unchanged when the configured value is exactly
    ``0`` — the disabling case the suite's other cases (``clip_max_norm=0.1``) never cover.
    """
    mc, tc = _configs(tmp_path, True, clip_max_norm=0)
    capture = _CaptureConsumedGradient()
    _patch_tiny_training(mocker, _KeypointCriterion())

    _fit(mc, tc, 1, [capture])

    assert capture.grads == [pytest.approx(1.0, rel=1e-4)], (
        f"optimizer consumed {capture.grads}; expected the unclipped true gradient 1.0 with clip_max_norm=0"
    )


@pytest.mark.xla
@_requires_torch_xla
def test_xla_reduces_gradients_before_manual_clipping(tmp_path: Path, mocker: MockerFixture) -> None:
    """The XLA precision closure must reduce a local gradient before RF-DETR clips it.

    CPU PJRT provides the ``torch_xla`` runtime used by the XLA CI lane but cannot launch Lightning's TPU trainer,
    so this drives the real ``XLAPrecision.optimizer_step`` closure composition directly. The mocked collective is the
    external boundary: it scales a local gradient of ``1.0`` to ``0.25``. Correct ordering clips that reduced gradient
    to ``0.1``; clipping first and then reducing would leave ``0.025``. This proves the Lightning-plugin-to-RF-DETR
    hook ordering, not the PJRT collective's numerical implementation.
    """
    import torch_xla.core.xla_model as xm
    from pytorch_lightning.plugins.precision import XLAPrecision

    mc, tc = _configs(tmp_path, True)
    _patch_tiny_training(mocker, _KeypointCriterion())
    module = RFDETRModelModule(mc, tc)

    precision = XLAPrecision()
    trainer = MagicMock(
        callbacks=[],
        gradient_clip_val=None,
        gradient_clip_algorithm=None,
        precision_plugin=precision,
    )
    trainer.lightning_module = module
    module._trainer = trainer
    module.log = MagicMock()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.01)
    reduce_gradients = MagicMock(
        side_effect=lambda received_optimizer: torch._foreach_mul_(
            [
                parameter.grad
                for group in received_optimizer.param_groups
                for parameter in group["params"]
                if parameter.grad is not None
            ],
            0.25,
        )
    )
    mocker.patch.object(xm, "reduce_gradients", reduce_gradients)
    mocker.patch.object(xm, "mark_step")

    precision.optimizer_step(
        optimizer,
        module,
        closure=lambda: setattr(module.model.dummy, "grad", torch.ones_like(module.model.dummy)),
    )

    reduce_gradients.assert_called_once_with(optimizer)
    torch.testing.assert_close(module.model.dummy.grad, torch.full_like(module.model.dummy, _CLIP_MAX_NORM))


class _CaptureGradient(Callback):
    """Record the gradient on ``_TinyModel.dummy`` at the first optimizer step, before the optimizer consumes it."""

    def __init__(self) -> None:
        self.grad: float | None = None

    def on_before_optimizer_step(self, trainer: Trainer, pl_module: RFDETRModelModule, optimizer: object) -> None:
        """Capture the accumulated gradient once."""
        if self.grad is None:
            self.grad = pl_module.model.dummy.grad.item()


class TestAutomaticOptimizationAccumulationScaling:
    """The accumulated gradient must be the mean of the microbatch gradients, not the mean divided by ``N`` again."""

    @pytest.mark.parametrize("accumulate_grad_batches", [1, 2, 4])
    def test_accumulated_gradient_is_mean_of_microbatch_gradients(
        self, tmp_path: Path, mocker: MockerFixture, accumulate_grad_batches: int
    ) -> None:
        """``N`` microbatches at ``accumulate_grad_batches=N`` must leave a gradient of ``1.0`` on ``dummy``."""
        mc = RFDETRBaseConfig(pretrain_weights=None, device="cpu", num_classes=3)
        tc = TrainConfig(
            dataset_dir=str(tmp_path / "ds"),
            output_dir=str(tmp_path / "out"),
            epochs=1,
            batch_size=2,
            num_workers=0,
            grad_accum_steps=accumulate_grad_batches,
            tensorboard=False,
        )
        capture = _CaptureGradient()

        mocker.patch("rfdetr.training.module_model.build_model_from_config", return_value=_TinyModel())
        mocker.patch(
            "rfdetr.training.module_model.build_criterion_from_config",
            return_value=(_FakeCriterion(), MagicMock(side_effect=_fake_postprocess)),
        )
        mocker.patch("rfdetr.training.module_data.build_dataset", return_value=_FakeDataset(length=20))
        mocker.patch(
            "rfdetr.training._module_optim.get_param_dict", side_effect=lambda args, model: _make_param_dicts(model)
        )
        module = RFDETRModelModule(mc, tc)
        datamodule = RFDETRDataModule(mc, tc)
        trainer = Trainer(
            fast_dev_run=accumulate_grad_batches,
            accelerator="cpu",
            enable_progress_bar=False,
            enable_model_summary=False,
            logger=False,
            accumulate_grad_batches=accumulate_grad_batches,
            gradient_clip_val=0.0,
            callbacks=[capture],
        )

        trainer.fit(module, datamodule)

        assert capture.grad == pytest.approx(1.0)


class _RecordLearningRates(Callback):
    """Record the learning rate every optimizer step uses."""

    def __init__(self) -> None:
        """Start with no recorded rates."""
        self.rates: list[float] = []

    def on_before_optimizer_step(
        self, trainer: Trainer, pl_module: RFDETRModelModule, optimizer: torch.optim.Optimizer
    ) -> None:
        """Store the rate of the first parameter group.

        Examples:
            >>> callback = _RecordLearningRates()
            >>> callback.on_before_optimizer_step(MagicMock(), MagicMock(), MagicMock(param_groups=[{"lr": 0.5}]))
            >>> callback.rates
            [0.5]
        """
        self.rates.append(optimizer.param_groups[0]["lr"])


@pytest.mark.parametrize(
    "keypoints", [pytest.param(False, id="automatic-detection"), pytest.param(True, id="manual-keypoint")]
)
@pytest.mark.parametrize(("max_steps", "expected_steps"), [(-1, 12), (7, 7)])
def test_cosine_schedule_spans_the_optimizer_steps_that_run(
    tmp_path: Path, mocker: MockerFixture, keypoints: bool, max_steps: int, expected_steps: int
) -> None:
    """The cosine reaches its floor after the last optimizer step, counting the partial window that ends each epoch.

    10 batches accumulated by 4 make 3 optimizer steps an epoch, so 4 epochs run 12 of them. Dividing the 40 batches of
    the whole run by 4 plans only 10, and the rate then climbs again from step 10 on. ``max_steps`` already counts
    optimizer steps.
    """
    mc, tc = _configs(tmp_path, keypoints, grad_accum_steps=4, warmup_epochs=0, lr_scheduler="cosine")
    tc.epochs = 4
    recorder = _RecordLearningRates()
    _patch_tiny_training(mocker, _KeypointCriterion() if keypoints else _FakeCriterion())
    trainer_kwargs: dict[str, Any] = {} if keypoints else {"accumulate_grad_batches": 4}

    _fit(
        mc,
        tc,
        False,
        [recorder],
        max_epochs=4,
        max_steps=max_steps,
        limit_train_batches=10,
        limit_val_batches=0,
        enable_checkpointing=False,
        **trainer_kwargs,
    )

    base_rate = 1e-4  # the rate of the parameter group the patched get_param_dict builds
    expected = [base_rate * 0.5 * (1 + math.cos(math.pi * step / expected_steps)) for step in range(expected_steps)]
    assert recorder.rates == pytest.approx(expected)


class _UnsizedLoader:
    """Iterate a loader anew every epoch without reporting its length, as a streaming dataset does."""

    def __init__(self, loader: torch.utils.data.DataLoader[Any]) -> None:
        """Store the loader to iterate."""
        self._loader = loader

    def __iter__(self) -> Iterator[Any]:
        """Return a new iterator over the loader's batches.

        Examples:
            >>> loader = _UnsizedLoader(torch.utils.data.DataLoader([1, 2], batch_size=1))
            >>> [batch.item() for batch in loader], hasattr(loader, "__len__")
            ([1, 2], False)
        """
        return iter(self._loader)


@pytest.mark.parametrize(
    ("max_epochs", "unsized_loader"),
    [pytest.param(-1, False, id="unlimited-epochs"), pytest.param(4, True, id="unsized-loader")],
)
def test_keypoint_cosine_spans_max_steps_when_the_epochs_cannot_be_counted(
    tmp_path: Path, mocker: MockerFixture, max_epochs: int, unsized_loader: bool
) -> None:
    """A fit only ``max_steps`` can bound decays over all of its optimizer steps, not over a quarter of them.

    Lightning then estimates the run at ``max_steps``, which already counts optimizer steps. Dividing 7 of them by the
    accumulation of 4 plans 2, and the rate climbs again from step 2 on.
    """
    mc, tc = _configs(tmp_path, True, grad_accum_steps=4, warmup_epochs=0, lr_scheduler="cosine")
    recorder = _RecordLearningRates()
    _patch_tiny_training(mocker, _KeypointCriterion())
    if unsized_loader:
        build_loader = RFDETRDataModule.train_dataloader
        mocker.patch.object(RFDETRDataModule, "train_dataloader", lambda self: _UnsizedLoader(build_loader(self)))

    _fit(mc, tc, False, [recorder], max_epochs=max_epochs, max_steps=7, limit_val_batches=0, enable_checkpointing=False)

    base_rate = 1e-4  # the rate of the parameter group the patched get_param_dict builds
    assert recorder.rates == pytest.approx([base_rate * 0.5 * (1 + math.cos(math.pi * step / 7)) for step in range(7)])


@pytest.mark.parametrize("max_epochs", [4, -1])
@pytest.mark.parametrize("keypoints", [False, True])
def test_step_drop_waits_for_the_epoch_when_max_steps_ends_the_fit(
    tmp_path: Path, mocker: MockerFixture, max_epochs: int, keypoints: bool
) -> None:
    """A fit that ends at ``max_steps`` still drops the rate at the ``lr_drop`` epoch.

    10 batches accumulated by 4 make 3 optimizer steps an epoch, so ``lr_drop=1`` falls after step 3 of the 7 that run.
    With ``max_epochs=-1`` Lightning estimates the run without loading the batches that set the length of an epoch.
    """
    mc, tc = _configs(
        tmp_path,
        keypoints,
        grad_accum_steps=4,
        warmup_epochs=0,
        lr_scheduler="step",
        lr_scheduler_kwargs={"lr_drop": 1},
    )
    tc.epochs = 4
    recorder = _RecordLearningRates()
    _patch_tiny_training(mocker, _KeypointCriterion() if keypoints else _FakeCriterion())

    _fit(
        mc,
        tc,
        False,
        [recorder],
        max_epochs=max_epochs,
        max_steps=7,
        accumulate_grad_batches=1 if keypoints else 4,
        limit_train_batches=10,
        limit_val_batches=0,
        enable_checkpointing=False,
    )

    base_rate = 1e-4  # the rate of the parameter group the patched get_param_dict builds
    assert recorder.rates == pytest.approx([base_rate] * 3 + [base_rate * 0.1] * 4)


@pytest.mark.parametrize("lr_scheduler", ["cosine", "step"])
@pytest.mark.parametrize(
    "keypoints", [pytest.param(False, id="automatic-detection"), pytest.param(True, id="manual-keypoint")]
)
def test_preset_schedule_needs_a_run_length(
    tmp_path: Path, mocker: MockerFixture, keypoints: bool, lr_scheduler: str
) -> None:
    """A preset cannot be placed when neither the loader nor ``max_steps`` gives a length, so the fit stops at once.

    Lightning then estimates the run at -1 steps. Planned over one step, the cosine swings between the base rate and its
    floor at every update, and the step preset counts ``lr_drop`` in updates instead of epochs.
    """
    mc, tc = _configs(tmp_path, keypoints, warmup_epochs=0, lr_scheduler=lr_scheduler)
    recorder = _RecordLearningRates()
    _patch_tiny_training(mocker, _KeypointCriterion() if keypoints else _FakeCriterion())
    build_loader = RFDETRDataModule.train_dataloader
    mocker.patch.object(RFDETRDataModule, "train_dataloader", lambda self: _UnsizedLoader(build_loader(self)))

    with pytest.raises(ValueError, match="max_steps"):
        _fit(mc, tc, False, [recorder], max_epochs=2, limit_val_batches=0, enable_checkpointing=False)

    assert recorder.rates == []


class _StatefulLoader(_UnsizedLoader):
    """Track a batch cursor in the state Lightning saves for mid-epoch resumes."""

    def __init__(self, loader: torch.utils.data.DataLoader[Any]) -> None:
        """Start the underlying loader at the first batch."""
        super().__init__(loader)
        self.cursor = 0
        self.seen: list[int] = []

    def __len__(self) -> int:
        """Keep the original epoch length after restoring a cursor."""
        return len(self._loader)

    def __iter__(self) -> Iterator[Any]:
        """Yield batches starting at the checkpoint cursor, if present."""
        for batch in islice(self._loader, self.cursor, None):
            self.seen.append(self.cursor)
            self.cursor += 1
            yield batch

    def state_dict(self) -> dict[str, int]:
        """Save the index of the next batch."""
        return {"cursor": self.cursor}

    def load_state_dict(self, state_dict: dict[str, int]) -> None:
        """Resume from the saved next batch index."""
        self.cursor = state_dict["cursor"]


@pytest.mark.parametrize("explicit_warmup", [False, True])
def test_unlimited_keypoint_fit_restores_loader_cursor(
    tmp_path: Path, mocker: MockerFixture, explicit_warmup: bool
) -> None:
    """An unlimited-epoch resume processes the next saved batch with a finite optimizer step cap."""
    schedule_options = (
        {
            "lr_scheduler": "torch.optim.lr_scheduler.StepLR",
            "lr_scheduler_kwargs": {"step_size": 100},
            "warmup_epochs": 1,
        }
        if explicit_warmup
        else {"warmup_epochs": 0}
    )
    model_config, train_config = _configs(tmp_path, True, grad_accum_steps=1, **schedule_options)
    _patch_tiny_training(mocker, _KeypointCriterion())
    loaders: list[_StatefulLoader] = []
    build_loader = RFDETRDataModule.train_dataloader

    def stateful_loader(datamodule: RFDETRDataModule) -> _StatefulLoader:
        """Wrap each fit's train loader so its consumed batch IDs can be compared."""
        loader = _StatefulLoader(build_loader(datamodule))
        loaders.append(loader)
        return loader

    mocker.patch.object(RFDETRDataModule, "train_dataloader", autospec=True, side_effect=stateful_loader)
    trainer_options = {"max_epochs": -1, "limit_val_batches": 0, "enable_checkpointing": False}
    original = _fit(model_config, train_config, False, [], max_steps=2, **trainer_options)
    checkpoint_path = str(tmp_path / "mid_epoch.ckpt")
    original.trainer.save_checkpoint(checkpoint_path)

    _fit(model_config, train_config, False, [], max_steps=3, ckpt_path=checkpoint_path, **trainer_options)

    assert [loader.seen for loader in loaders if loader.seen] == [[0, 1], [2]]


def test_skipped_training_does_not_need_loader_length(tmp_path: Path, mocker: MockerFixture) -> None:
    """A zero-batch fit skips without requiring a managed scheduler horizon."""
    model_config, train_config = _configs(tmp_path, False)
    _patch_tiny_training(mocker, _FakeCriterion())

    module = _fit(model_config, train_config, False, [], limit_train_batches=0, enable_checkpointing=False)

    assert module.trainer.global_step == 0


def test_unbounded_preset_reports_missing_horizon(tmp_path: Path, mocker: MockerFixture) -> None:
    """Lightning's infinite estimate receives the managed scheduler diagnostic."""
    model_config, train_config = _configs(tmp_path, False, warmup_epochs=0)
    _patch_tiny_training(mocker, _FakeCriterion())

    with pytest.raises(ValueError, match="max_steps"):
        _fit(model_config, train_config, False, [], max_epochs=-1, enable_checkpointing=False)


class _RecordSingleUpdate(_RecordLearningRates):
    """Stop an otherwise unlimited fit after observing its first optimizer update."""

    def on_train_batch_end(
        self, trainer: Trainer, pl_module: RFDETRModelModule, outputs: Any, batch: Any, batch_idx: int
    ) -> None:
        """Stop the fit via Lightning once the optimizer has run."""
        trainer.should_stop = True


def test_unbounded_explicit_scheduler_can_start_without_warmup(tmp_path: Path, mocker: MockerFixture) -> None:
    """An explicit scheduler that needs no horizon can run an optimizer update before an external stop."""
    model_config, train_config = _configs(
        tmp_path,
        False,
        warmup_epochs=0,
        lr_scheduler="torch.optim.lr_scheduler.StepLR",
        lr_scheduler_kwargs={"step_size": 1},
    )
    recorder = _RecordSingleUpdate()
    _patch_tiny_training(mocker, _FakeCriterion())

    _fit(model_config, train_config, False, [recorder], max_epochs=-1, limit_val_batches=0, enable_checkpointing=False)

    assert recorder.rates == pytest.approx([train_config.lr])


def test_unlimited_fit_resolves_fractional_warmup_before_first_update(tmp_path: Path, mocker: MockerFixture) -> None:
    """The first update uses warmup sized from the actual accumulation windows."""
    model_config, train_config = _configs(tmp_path, True, grad_accum_steps=4, warmup_epochs=0.5, lr_scheduler="step")
    train_config.epochs = 4
    recorder = _RecordLearningRates()
    _patch_tiny_training(mocker, _KeypointCriterion())

    _fit(
        model_config,
        train_config,
        False,
        [recorder],
        max_epochs=-1,
        max_steps=7,
        limit_train_batches=10,
        limit_val_batches=0,
        enable_checkpointing=False,
    )

    assert recorder.rates == pytest.approx([0.0] + [train_config.lr] * 6)


def test_unlimited_fit_uses_full_epoch_for_explicit_warmup(tmp_path: Path, mocker: MockerFixture) -> None:
    """An explicit step scheduler warms up over the real three-update epoch."""
    model_config, train_config = _configs(
        tmp_path,
        True,
        grad_accum_steps=4,
        warmup_epochs=1,
        lr_scheduler="torch.optim.lr_scheduler.StepLR",
        lr_scheduler_kwargs={"step_size": 100},
    )
    train_config.epochs = 4
    recorder = _RecordLearningRates()
    _patch_tiny_training(mocker, _KeypointCriterion())

    _fit(
        model_config,
        train_config,
        False,
        [recorder],
        max_epochs=-1,
        max_steps=7,
        limit_train_batches=10,
        limit_val_batches=0,
        enable_checkpointing=False,
    )

    assert recorder.rates == pytest.approx([train_config.lr * factor for factor in [1 / 3, 5 / 9, 7 / 9, 1, 1, 1, 1]])
