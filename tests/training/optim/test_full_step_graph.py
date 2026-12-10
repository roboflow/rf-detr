# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Regression coverage for full-step graph routing and training state."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock, PropertyMock
from weakref import ref as weakref_ref

import pytest
import torch
from pytest_mock import MockerFixture
from pytorch_lightning import Callback, LightningModule, Trainer
from pytorch_lightning.plugins.precision import Precision
from pytorch_lightning.strategies import SingleDeviceStrategy
from torch import Tensor, nn
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import DataLoader, Dataset

from rfdetr.config import RFDETRNanoConfig, TrainConfig
from rfdetr.models.lwdetr import build_criterion_from_config
from rfdetr.training.callbacks.ema import RFDETREMACallback
from rfdetr.training.full_step_graph import FullStepGraph
from rfdetr.training.module_model import RFDETRModelModule
from rfdetr.utilities.tensors import NestedTensor
from tests._markers import _requires_cuda_bf16, _requires_cuda_triton, _requires_device_grad_scaler
from tests.training.helpers import _base_model_config, _base_train_config, _build_module

#: Largest accepted ``norm(actual - expected) / norm(expected)``. A quantity that never moved off zero scores exactly 1,
#: as does an update applied twice, so the bound must stay below 1. It follows from that limit alone: it has not been
#: run or calibrated on a GPU.
_MAX_RELATIVE_ERROR = 0.5


def _assert_close_in_norm(actual: Tensor, expected: Tensor) -> None:
    """Fail when ``actual`` is further from ``expected`` than ``_MAX_RELATIVE_ERROR`` of the norm of ``expected``.

    The bound scales with the quantity compared, so it still bites on one step's parameter update (about the learning
    rate) and on AdamW's second moment (at most the squared clip norm), which a fixed absolute tolerance does not.

    Examples:
        >>> update = torch.tensor([2e-4, -2e-4])
        >>> _assert_close_in_norm(update * 1.01, update)
        >>> _assert_close_in_norm(torch.zeros(2), update)
        Traceback (most recent call last):
        ...
        AssertionError: relative error 1.000 exceeds 0.5
    """
    expected_norm = expected.detach().double().norm().item()
    if expected_norm == 0:
        raise AssertionError("expected is all zero, so a relative error is undefined")
    relative_error = (actual.detach().double() - expected.detach().double()).norm().item() / expected_norm
    # ``not <=`` also rejects NaN.
    if not relative_error <= _MAX_RELATIVE_ERROR:
        raise AssertionError(f"relative error {relative_error:.3f} exceeds {_MAX_RELATIVE_ERROR}")


class _Detector(nn.Module):
    """Toy detector with 12 queries, 4 box values and 4 class logits, plus an integer buffer that counts forwards."""

    def __init__(self) -> None:
        """Create the query embeddings, the shared output layer and the forward counter."""
        super().__init__()
        self.queries = nn.Parameter(torch.randn(12, 4))
        self.out = nn.Linear(4, 8)
        self.register_buffer("batches", torch.zeros((), dtype=torch.long))

    def forward(self, samples: NestedTensor, targets: object = None) -> dict[str, Tensor]:
        """Predict boxes and class logits from each image's channel means, and count the call.

        Args:
            samples: Batch of 4-channel images with their padding mask.
            targets: Unused; present to match the detector call signature.

        Returns:
            ``pred_boxes`` and ``pred_logits``, each shaped ``(batch, 12, 4)``.

        Examples:
            >>> samples = NestedTensor(torch.zeros(2, 4, 8, 8), torch.zeros(2, 8, 8, dtype=torch.bool))
            >>> _Detector()(samples)["pred_boxes"].shape
            torch.Size([2, 12, 4])
        """
        self.batches.add_(1)
        query_features = samples.tensors.mean(dim=(2, 3))[:, None] + self.queries
        predictions = self.out(query_features)
        return {"pred_boxes": predictions[..., :4].sigmoid(), "pred_logits": predictions[..., 4:]}


def _capturable_module() -> RFDETRModelModule:
    """Build a Nano module with a stand-in trainer that satisfies every configuration condition of full-step capture.

    The module is still on the CPU and the host may have no CUDA backend, so a caller has to fake both before the gate
    accepts it.

    Examples:
        >>> module = _capturable_module()
        >>> module.trainer.world_size, module.trainer.precision, module.model_config.full_step_cuda_graph
        (1, '32-true', True)
    """
    model_config = RFDETRNanoConfig(pretrain_weights=None, num_classes=3, device="cpu", full_step_cuda_graph=True)
    train_config = _base_train_config(aug_config={})
    module, *_ = _build_module(model_config=model_config, train_config=train_config)
    module.criterion = build_criterion_from_config(model_config, train_config)[0]
    trainer = MagicMock()
    trainer.world_size = 1
    trainer.accumulate_grad_batches = 1
    trainer.strategy = MagicMock(spec=SingleDeviceStrategy)
    trainer.precision = "32-true"
    trainer.precision_plugin = Precision()
    trainer.callbacks = []
    trainer.gradient_clip_algorithm = "norm"
    trainer.gradient_clip_val = 0.1
    trainer.optimizers = [torch.optim.AdamW([nn.Parameter(torch.zeros(1))])]
    module._trainer = trainer
    return module


class _GradientHookCallback(Callback):
    """Callback that reads gradients after backward, which a captured step cannot offer."""

    def on_after_backward(self, trainer: object, pl_module: object) -> None:
        """Do nothing; overriding the hook is what the gate looks for."""


@pytest.fixture
def capture_gate(mocker: MockerFixture) -> tuple[RFDETRModelModule, MagicMock, MagicMock]:
    """A module that passes the full-step gate on any host, with the mocked runner class and warning logger."""
    module = _capturable_module()
    mocker.patch.object(type(module), "device", new_callable=PropertyMock, return_value=torch.device("cuda"))
    runner_class = mocker.patch("rfdetr.training.module_model.FullStepGraph")
    runner_class.backend_available.return_value = True
    warning = mocker.patch("rfdetr.training.module_model.logger.warning")
    return module, runner_class, warning


class TestFullStepGate:
    """Full-step capture is accepted for the supported setup and declined, with a reason, for anything else."""

    def test_supported_setup_builds_the_runner(
        self, capture_gate: tuple[RFDETRModelModule, MagicMock, MagicMock]
    ) -> None:
        """The unmodified baseline enables capture, so each rejection below comes from its one change."""
        module, runner_class, warning = capture_gate
        module._configure_full_step_runner()
        assert warning.call_args_list == []
        runner_class.assert_called_once()
        assert module._full_step_runner is runner_class.return_value

    @pytest.mark.parametrize(
        ("break_setup", "reason"),
        [
            pytest.param(
                lambda module, runner_class: setattr(module.model_config, "gradient_checkpointing", True),
                "gradient checkpointing is not supported",
                id="gradient-checkpointing",
            ),
            pytest.param(
                lambda module, runner_class: setattr(module.trainer, "world_size", 2),
                "one CUDA device and one batch per optimizer step are required",
                id="two-processes",
            ),
            pytest.param(
                lambda module, runner_class: setattr(module.trainer, "accumulate_grad_batches", 2),
                "one CUDA device and one batch per optimizer step are required",
                id="gradient-accumulation",
            ),
            pytest.param(
                lambda module, runner_class: setattr(module.trainer, "strategy", MagicMock()),
                "only Lightning's single-device strategy supports full-step capture",
                id="other-strategy",
            ),
            pytest.param(
                lambda module, runner_class: setattr(runner_class.backend_available, "return_value", False),
                "the compiled CUDA matcher requires Linux, NVIDIA SM 7.0+, Triton, and torch._assert_async",
                id="no-backend",
            ),
            pytest.param(
                lambda module, runner_class: setattr(module.trainer, "precision", "64-true"),
                "only native FP16/BF16 mixed precision and FP32 are supported",
                id="fp64",
            ),
            pytest.param(
                lambda module, runner_class: setattr(module.train_config, "drop_path", 0.1),
                "use fixed resolution without model-only graphs, scheduled drop path, or target padding",
                id="drop-path",
            ),
            pytest.param(
                lambda module, runner_class: setattr(
                    module.model_config,
                    "positional_encoding_size",
                    module.model_config.positional_encoding_size + 1,
                ),
                "full-step compilation requires a native-resolution positional embedding table",
                id="resized-positional-table",
            ),
            pytest.param(
                lambda module, runner_class: setattr(module.train_config, "compute_train_metrics", True),
                "computing training-set AP requires live model outputs",
                id="train-metrics",
            ),
            pytest.param(
                lambda module, runner_class: setattr(
                    module.trainer, "optimizers", [torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=0.1)]
                ),
                "the built-in AdamW and an LR-only managed schedule are required",
                id="sgd",
            ),
            pytest.param(
                lambda module, runner_class: module.trainer.optimizers[0].register_step_pre_hook(lambda *args: None),
                "optimizer hooks need to run on the host for every update",
                id="optimizer-hook",
            ),
            pytest.param(
                lambda module, runner_class: setattr(module.trainer, "gradient_clip_algorithm", "value"),
                "the captured optimizer uses ordinary AdamW and global norm clipping",
                id="value-clipping",
            ),
            pytest.param(
                lambda module, runner_class: setattr(module.criterion, "ia_bce_loss", False),
                "the native IA-BCE detection criterion and Hungarian matcher are required",
                id="other-loss",
            ),
            pytest.param(
                lambda module, runner_class: setattr(
                    module.trainer, "callbacks", [RFDETREMACallback(update_interval_steps=2)]
                ),
                "the captured EMA requires the native callback with update interval one",
                id="ema-interval",
            ),
            pytest.param(
                lambda module, runner_class: setattr(module.trainer, "callbacks", [_GradientHookCallback()]),
                "a callback needs an intermediate gradient or optimizer hook",
                id="gradient-hook-callback",
            ),
        ],
    )
    def test_unsupported_setup_warns_with_the_reason(
        self,
        capture_gate: tuple[RFDETRModelModule, MagicMock, MagicMock],
        break_setup: Callable[[RFDETRModelModule, MagicMock], object],
        reason: str,
    ) -> None:
        """One unsupported setting keeps the ordinary training path and names that setting in the warning."""
        module, runner_class, warning = capture_gate
        break_setup(module, runner_class)
        module._configure_full_step_runner()
        assert module._full_step_runner is None
        runner_class.assert_not_called()
        assert warning.call_args.args[1] == reason


class TestFullStepGraph:
    """Full-step capture is routed correctly through Lightning and reproduces the eager training state."""

    @pytest.mark.parametrize("tau", [100, 0, -1])
    def test_captured_ema_follows_the_callback_decay(self, tau: int) -> None:
        """The runner's EMA must match the EMA callback for a ramped, a zero and a negative ``tau``.

        This calls the private ``_update_ema`` on a bare instance on purpose: the constructor needs a CUDA device.
        """
        torch.manual_seed(7)
        model = nn.Linear(3, 2)
        control = deepcopy(model)
        ema = AveragedModel(model, use_buffers=True)
        callback = RFDETREMACallback(decay=0.9, tau=tau)
        reference_ema = AveragedModel(control, use_buffers=True, multi_avg_fn=callback._multi_avg_fn)
        runner = object.__new__(FullStepGraph)
        runner.ema, runner.ema_decay, runner.ema_tau = ema, 0.9, tau
        runner._averages = {
            torch.float32: (
                [parameter.detach() for parameter in ema.module.parameters()],
                [parameter.detach() for parameter in model.parameters()],
            )
        }
        runner._copied_buffers = []
        runner._first_ema = True

        for _ in range(4):
            with torch.no_grad():
                for live, mirrored in zip(model.parameters(), control.parameters(), strict=True):
                    live.add_(1.0)
                    mirrored.add_(1.0)
            runner._update_ema()
            reference_ema.update_parameters(control)
            for averaged, reference in zip(ema.module.parameters(), reference_ema.module.parameters(), strict=True):
                torch.testing.assert_close(averaged, reference)

    @pytest.mark.gpu
    @_requires_cuda_triton
    def test_target_capacity_grows_once_and_never_shrinks(self) -> None:
        """A 129-box image grows the target slots from 128 to 256, later batches keep them, one update per call."""
        torch.manual_seed(7)
        model = _Detector().cuda()
        model_config = RFDETRNanoConfig(pretrain_weights=None, num_classes=3, group_detr=1)
        train_config = TrainConfig(dataset_dir=".", multi_scale=False, use_ema=True)
        criterion = build_criterion_from_config(model_config, train_config)[0].cuda()
        optimizer = torch.optim.AdamW(model.parameters(), fused=True)
        ema = AveragedModel(model, use_buffers=True)
        runner = FullStepGraph(model, criterion, optimizer, 0.1, None, ema, model.parameters(), model.buffers(), 0.9, 0)
        samples = NestedTensor(
            torch.randn(1, 4, 16, 16, device="cuda"), torch.zeros(1, 16, 16, dtype=torch.bool, device="cuda")
        )
        # Warm-up, capture and replay at 128 slots, then the same three phases again after the growth.
        batches = [(3, 128), (3, 128), (3, 128), (129, 256), (3, 256), (3, 256), (3, 256)]

        for update, (box_count, expected_capacity) in enumerate(batches, start=1):
            targets = [
                {
                    "labels": torch.randint(3, (box_count,), device="cuda"),
                    "boxes": 0.1 + 0.6 * torch.rand(box_count, 4, device="cuda"),
                }
            ]
            losses = runner(samples, targets)
            assert runner._capacity == expected_capacity
            assert ema.n_averaged.item() == update
            assert all(optimizer.state[parameter]["step"].item() == update for parameter in model.parameters())
            assert all(torch.isfinite(value).all() for value in losses.values())

    def test_cpu_fallback(self) -> None:
        """A CPU module with the flag on must keep the ordinary training path."""
        mc = _base_model_config(full_step_cuda_graph=True)
        tc = _base_train_config(None, multi_scale=False)
        module, *_ = _build_module(model_config=mc, train_config=tc)
        module._trainer = MagicMock()
        module._configure_full_step_runner()
        assert module._full_step_runner is None

    def test_lightning_calls_closure_once(self) -> None:
        """With a runner active, Lightning's closure runs once and its backward, step and zero-grad are skipped."""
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
    @_requires_cuda_triton
    @pytest.mark.parametrize(
        "precision",
        [
            "fp32",
            pytest.param("fp16", marks=_requires_device_grad_scaler),
            pytest.param("bf16", marks=_requires_cuda_bf16),
        ],
    )
    def test_gradients_scheduler_ema_and_shape_change(self, precision: str) -> None:
        """Warm-up, replay and a shape change must each consume exactly one optimizer/EMA update."""
        torch.manual_seed(183)
        autocast_dtype = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
        use_autocast = autocast_dtype is not None
        model = _Detector().cuda()
        control = deepcopy(model)
        mc = RFDETRNanoConfig(pretrain_weights=None, num_classes=3, group_detr=1)
        tc = TrainConfig(dataset_dir=".", multi_scale=False, use_ema=True)
        criterion, _ = build_criterion_from_config(mc, tc)
        criterion = criterion.cuda()
        ema = AveragedModel(model, use_buffers=True)
        # The reference average is the production callback's, with the same decay and no ramp as the runner below.
        ref_ema = AveragedModel(
            control, use_buffers=True, multi_avg_fn=RFDETREMACallback(decay=0.9, tau=0)._multi_avg_fn
        )

        def make_optimizer(detector: _Detector) -> torch.optim.AdamW:
            """Build fused AdamW with the queries and the output layer in separate groups."""
            return torch.optim.AdamW(
                [{"params": [detector.queries]}, {"params": detector.out.parameters()}], fused=True
            )

        opt = make_optimizer(model)
        ref_opt = make_optimizer(control)
        # Only FP16 needs loss scaling; BF16 autocasts with no scaler, like Lightning's "bf16-mixed".
        scaler = torch.amp.GradScaler("cuda", init_scale=8, growth_interval=2) if precision == "fp16" else None
        ref_scaler = deepcopy(scaler)

        def make_runner() -> FullStepGraph:
            """Build a runner over whatever model, optimizer, scaler and EMA are current."""
            return FullStepGraph(model, criterion, opt, 0.1, scaler, ema, model.parameters(), model.buffers(), 0.9, 0)

        runner = make_runner()
        for step, height in enumerate((16, 16, 16, 20, 20, 20, 20), start=1):
            if step == 6:
                save = BytesIO()
                torch.save(
                    (model.state_dict(), opt.state_dict(), ema.state_dict(), scaler.state_dict() if scaler else None),
                    save,
                )
                save.seek(0)
                weights, moments, average, amp = torch.load(save, weights_only=True)
                old_runner = weakref_ref(runner)
                del runner
                assert old_runner() is None
                model = _Detector().cuda()
                model.load_state_dict(weights)
                opt = make_optimizer(model)
                opt.load_state_dict(moments)
                ema = AveragedModel(model, use_buffers=True)
                ema.load_state_dict(average)
                if scaler is not None:
                    scaler = torch.amp.GradScaler("cuda")
                    scaler.load_state_dict(amp)
                assert [g["lr"] for g in opt.param_groups] == [g["lr"] for g in ref_opt.param_groups]
                runner = make_runner()
            for position, (group, ref_group) in enumerate(
                zip(opt.param_groups, ref_opt.param_groups, strict=True), start=1
            ):
                group["lr"] = ref_group["lr"] = 0.001 * position / step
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
            # Snapshots from before this step, so each side's update can be compared on its own.
            live_before = [parameter.detach().clone() for parameter in model.parameters()]
            control_before = [parameter.detach().clone() for parameter in control.parameters()]
            ema_before = [parameter.detach().clone() for parameter in ema.module.parameters()]
            ref_ema_before = [parameter.detach().clone() for parameter in ref_ema.module.parameters()]
            skips_update = scaler is not None and step == 3
            if skips_update:
                moments_before = [
                    {name: opt.state[parameter][name].clone() for name in ("step", "exp_avg", "exp_avg_sq")}
                    for parameter in model.parameters()
                ]
            if scaler is not None and step == 3:
                # Force a skipped AdamW update inside a replay, then restore a finite scale for the new shape.
                scaler.update(new_scale=2.0**48)
                ref_scaler.update(new_scale=2.0**48)
            if scaler is not None and step == 4:
                scaler.update(new_scale=8.0)
                ref_scaler.update(new_scale=8.0)
            with torch.autocast("cuda", dtype=autocast_dtype, enabled=use_autocast):
                losses = criterion(control(samples), targets)
                total = sum(v * criterion.weight_dict[k] for k, v in losses.items() if k in criterion.weight_dict)
            if ref_scaler is not None:
                ref_scaler.scale(total).backward()
                ref_scaler.unscale_(ref_opt)
            else:
                total.backward()
            nn.utils.clip_grad_norm_(control.parameters(), 0.1)
            if ref_scaler is not None:
                ref_scaler.step(ref_opt)
                ref_scaler.update()
            else:
                ref_opt.step()
            ref_ema.update_parameters(control)
            with torch.autocast("cuda", dtype=autocast_dtype, enabled=use_autocast):
                actual = runner(samples, targets)
            if scaler is not None:
                assert scaler.state_dict() == ref_scaler.state_dict()
                if step == 3:
                    assert scaler.get_scale() == 2.0**47
            # These absolute bounds only limit drift: under autocast they exceed one update, which the norm checks
            # below cover. BF16 reuses the FP16 bounds. Its case has not run on a GPU, so they are not calibrated
            # for it.
            rtol, atol = (5e-3, 2e-3) if use_autocast else (1e-4, 1e-4)
            assert actual.keys() == losses.keys()
            for loss_name in losses:
                torch.testing.assert_close(actual[loss_name], losses[loss_name], rtol=rtol, atol=atol)
            for parameter, reference in zip(model.parameters(), control.parameters(), strict=True):
                torch.testing.assert_close(parameter, reference, rtol=rtol, atol=atol if use_autocast else 3e-6)
                state, reference_state = opt.state[parameter], ref_opt.state[reference]
                torch.testing.assert_close(state["step"], reference_state["step"], rtol=0, atol=0)
                for moment in ("exp_avg", "exp_avg_sq"):
                    torch.testing.assert_close(
                        state[moment], reference_state[moment], rtol=rtol, atol=atol if use_autocast else 2e-6
                    )
                    _assert_close_in_norm(state[moment], reference_state[moment])
            if skips_update:
                for parameter, parameter_before, state_before in zip(
                    model.parameters(), live_before, moments_before, strict=True
                ):
                    torch.testing.assert_close(parameter, parameter_before, rtol=0, atol=0)
                    for name, value_before in state_before.items():
                        torch.testing.assert_close(opt.state[parameter][name], value_before, rtol=0, atol=0)
            else:
                for parameter, parameter_before, reference, reference_before in zip(
                    model.parameters(), live_before, control.parameters(), control_before, strict=True
                ):
                    _assert_close_in_norm(parameter - parameter_before, reference - reference_before)
            assert ema.n_averaged.item() == step
            assert ema.module.batches.item() == ref_ema.module.batches.item()
            assert model.batches.item() == step
            # The average keeps moving on the skipped step, so its update is compared on every step.
            for averaged, averaged_before, reference, reference_before in zip(
                ema.module.parameters(), ema_before, ref_ema.module.parameters(), ref_ema_before, strict=True
            ):
                torch.testing.assert_close(averaged, reference, rtol=rtol, atol=atol if use_autocast else 3e-6)
                _assert_close_in_norm(averaged - averaged_before, reference - reference_before)


class _SquareBatches(Dataset):
    """Fixed single-image detection batches, one square image per entry of ``sides``."""

    def __init__(self, sides: Sequence[int]) -> None:
        """Remember the side length of each batch's image."""
        self.sides = list(sides)

    def __len__(self) -> int:
        """Count the batches."""
        return len(self.sides)

    def __getitem__(self, index: int) -> tuple[NestedTensor, list[dict[str, Tensor]]]:
        """Build batch ``index``: one seeded random image with one box, and the fields validation needs.

        Examples:
            >>> samples, targets = _SquareBatches([64, 32])[1]
            >>> tuple(samples.tensors.shape), sorted(targets[0])
            ((1, 3, 32, 32), ['boxes', 'image_id', 'labels', 'orig_size'])
        """
        side = self.sides[index]
        generator = torch.Generator().manual_seed(index)
        samples = NestedTensor(
            torch.randn(1, 3, side, side, generator=generator), torch.zeros(1, side, side, dtype=torch.bool)
        )
        targets = [
            {
                "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]]),
                "labels": torch.tensor([1]),
                "image_id": torch.tensor(index),
                "orig_size": torch.tensor([side, side]),
            }
        ]
        return samples, targets


class _CaptureRecorder(Callback):
    """Note after each training batch whether capture is still active, and count validation batches.

    It overrides no gradient or optimizer hook, so it does not make the gate decline capture.
    """

    def __init__(self, warning: MagicMock | None = None) -> None:
        """Start empty; pass the patched ``logger.warning`` to also record its call count after each batch."""
        self.warning = warning
        self.captured: list[bool] = []
        self.warning_counts: list[int] = []
        self.validation_batches = 0

    def on_train_batch_end(
        self, trainer: Trainer, pl_module: LightningModule, outputs: object, batch: object, batch_idx: int
    ) -> None:
        """Record the runner state before ``on_fit_end`` clears it.

        Examples:
            >>> from types import SimpleNamespace
            >>> recorder = _CaptureRecorder()
            >>> recorder.on_train_batch_end(None, SimpleNamespace(_full_step_runner=None), None, None, 0)
            >>> recorder.captured
            [False]
        """
        self.captured.append(pl_module._full_step_runner is not None)
        if self.warning is not None:
            self.warning_counts.append(self.warning.call_count)

    def on_validation_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: object,
        batch: object,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Count one validation batch."""
        self.validation_batches += 1


def _full_step_train_config(output_root: Path) -> TrainConfig:
    """Build a single-GPU train config that satisfies the full-step gate, with EMA on every step.

    Examples:
        >>> model_config = RFDETRNanoConfig(pretrain_weights=None, full_step_cuda_graph=True)
        >>> train_config = _full_step_train_config(Path("."))
        >>> RFDETRModelModule._inductor_cudagraphs_unsupported_reason(model_config, train_config) is None
        True
    """
    return TrainConfig(
        dataset_dir=str(output_root),
        output_dir=str(output_root / "output"),
        batch_size=1,
        grad_accum_steps=1,
        devices=1,
        accelerator="gpu",
        multi_scale=False,
        expanded_scales=False,
        drop_path=0.0,
        aug_config={},
        use_ema=True,
        ema_update_interval=1,
    )


def _fit_full_step(
    output_root: Path,
    sides: Sequence[int],
    recorder: _CaptureRecorder,
    max_epochs: int = 1,
    resume_from: Path | None = None,
) -> tuple[Trainer, RFDETREMACallback]:
    """Fit Nano through a real ``Trainer`` with the public full-step flag, validating after every epoch.

    Args:
        output_root: Directory for the run's files.
        sides: Side length of each training batch; validation uses one batch at the model resolution.
        recorder: Callback that records whether capture stayed active.
        max_epochs: Epoch count to reach, counting epochs already in the checkpoint.
        resume_from: Checkpoint to resume, or ``None`` for a fresh fit.

    Returns:
        The fitted trainer and its EMA callback.

    Examples:
        A CUDA device is required, so this example is skipped.
        >>> _fit_full_step(Path("."), [384] * 4, _CaptureRecorder())  # doctest: +SKIP
    """
    model_config = RFDETRNanoConfig(num_classes=3, pretrain_weights=None, full_step_cuda_graph=True)
    ema = RFDETREMACallback()
    trainer = Trainer(
        accelerator="gpu",
        devices=1,
        precision="bf16-mixed",
        max_epochs=max_epochs,
        gradient_clip_val=0.1,
        callbacks=[ema, recorder],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        log_every_n_steps=1,
    )
    trainer.fit(
        RFDETRModelModule(model_config, _full_step_train_config(output_root)),
        train_dataloaders=DataLoader(_SquareBatches(sides), batch_size=None),
        val_dataloaders=DataLoader(_SquareBatches([model_config.resolution]), batch_size=None),
        ckpt_path=resume_from,
    )
    return trainer, ema


def _assert_one_update_per_batch(trainer: Trainer, ema: RFDETREMACallback, updates: int) -> None:
    """Fail unless the optimizer, the EMA and the LR scheduler each advanced exactly ``updates`` times.

    Examples:
        >>> from types import SimpleNamespace
        >>> trainer = SimpleNamespace(
        ...     global_step=2,
        ...     optimizers=[SimpleNamespace(state={"weight": {"step": torch.tensor(2.0)}})],
        ...     lr_scheduler_configs=[SimpleNamespace(scheduler=SimpleNamespace(last_epoch=2))],
        ... )
        >>> ema = SimpleNamespace(_average_model=SimpleNamespace(n_averaged=torch.tensor(2)))
        >>> _assert_one_update_per_batch(trainer, ema, 2)
    """
    assert trainer.global_step == updates
    assert {int(state["step"]) for state in trainer.optimizers[0].state.values()} == {updates}
    assert ema._average_model.n_averaged.item() == updates
    assert trainer.lr_scheduler_configs[0].scheduler.last_epoch == updates


@pytest.mark.gpu
@_requires_cuda_triton
@_requires_cuda_bf16
class TestFullStepTrainerFit:
    """The public flag trains Nano through a real Lightning ``Trainer``: warm-up, capture and replay."""

    def test_capture_updates_once_per_batch_logs_rates_and_validates(self, tmp_path: Path) -> None:
        """Two epochs stay captured across validation, each batch gives one update and the learning rate is logged."""
        recorder = _CaptureRecorder()
        resolution = RFDETRNanoConfig(pretrain_weights=None).resolution

        # The second epoch replays the graph after validation has switched the model to evaluation and back.
        trainer, ema = _fit_full_step(tmp_path, [resolution] * 4, recorder, max_epochs=2)

        assert recorder.captured == [True] * 8
        assert recorder.validation_batches == 2
        assert "train/lr" in trainer.callback_metrics
        _assert_one_update_per_batch(trainer, ema, 8)
        assert trainer.lightning_module._full_step_runner is None

    def test_resumed_fit_captures_again_and_continues_the_counters(self, tmp_path: Path) -> None:
        """A checkpoint saved after one captured epoch resumes captured, and every counter goes on from four."""
        resolution = RFDETRNanoConfig(pretrain_weights=None).resolution
        first_trainer, _ = _fit_full_step(tmp_path, [resolution] * 4, _CaptureRecorder())
        checkpoint = tmp_path / "epoch-one.ckpt"
        first_trainer.save_checkpoint(checkpoint)
        recorder = _CaptureRecorder()

        trainer, ema = _fit_full_step(tmp_path, [resolution] * 4, recorder, max_epochs=2, resume_from=checkpoint)

        assert recorder.captured == [True] * 4
        _assert_one_update_per_batch(trainer, ema, 8)

    def test_batch_off_the_native_grid_falls_back_for_the_rest_of_the_fit(
        self, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        """A smaller fourth batch warns and drops capture, and it and the next batch still train once each."""
        warning = mocker.patch("rfdetr.training.module_model.logger.warning")
        recorder = _CaptureRecorder(warning)
        model_config = RFDETRNanoConfig(pretrain_weights=None)
        native = model_config.resolution
        smaller = native - model_config.patch_size * model_config.num_windows

        trainer, ema = _fit_full_step(tmp_path, [native, native, native, smaller, native], recorder)

        assert recorder.captured == [True, True, True, False, False]
        assert recorder.warning_counts[3] > recorder.warning_counts[2]
        assert torch.isfinite(trainer.callback_metrics["train/loss"])
        _assert_one_update_per_batch(trainer, ema, 5)
