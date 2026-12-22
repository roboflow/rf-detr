# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Regression coverage for full-step graph routing and training state."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock
from weakref import ref as weakref_ref

import pytest
import torch
from pytorch_lightning import Callback, Trainer
from pytorch_lightning.plugins.precision import MixedPrecision, Precision
from pytorch_lightning.strategies import SingleDeviceStrategy
from torch import Tensor, nn
from torch.optim.swa_utils import AveragedModel
from torch.torch_version import TorchVersion
from torch.utils.data import DataLoader

from rfdetr.config import RFDETRNanoConfig, TrainConfig
from rfdetr.models.lwdetr import build_criterion_from_config
from rfdetr.training.callbacks.drop_schedule import DropPathCallback
from rfdetr.training.callbacks.ema import RFDETREMACallback
from rfdetr.training.full_step_graph import FullStepGraph
from rfdetr.training.module_model import RFDETRModelModule
from rfdetr.utilities.tensors import NestedTensor
from tests._markers import _requires_bf16_compiled_loss, _requires_cuda, _requires_linux, _requires_native_cuda_bf16
from tests.training.helpers import _base_model_config, _base_train_config, _build_module, _make_batch

#: Capture needs everything ``FullStepGraph.backend_available`` checks (SM 7.0+, Triton, ``torch._assert_async``);
#: without it training intentionally falls back to the ordinary path, so a capture test cannot run.
_requires_full_step_backend = pytest.mark.skipif(
    not torch.cuda.is_available() or not FullStepGraph.backend_available(torch.device("cuda")),
    reason="full-step capture backend unavailable",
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


def _two_group_adamw(detector: _Detector) -> torch.optim.AdamW:
    """Build schedulable AdamW groups for the queries and the output projection.

    Examples:
        >>> optimizer = _two_group_adamw(_Detector())
        >>> [len(group["params"]) for group in optimizer.param_groups]
        [1, 2]
    """
    return torch.optim.AdamW([{"params": [detector.queries]}, {"params": detector.out.parameters()}], fused=True)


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
        module.on_train_batch_start((samples, []), 0)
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
        "change",
        [
            pytest.param(
                lambda module, optimizer, target: setattr(module.trainer, "accumulate_grad_batches", 2),
                id="accumulation-raised",
            ),
            pytest.param(
                lambda module, optimizer, target: target.update(valid=torch.ones(0, dtype=torch.bool)),
                id="valid-mask",
            ),
            pytest.param(
                lambda module, optimizer, target: module.criterion.register_forward_hook(MagicMock()),
                id="criterion-hook",
            ),
            pytest.param(
                lambda module, optimizer, target: optimizer.register_step_pre_hook(MagicMock()),
                id="optimizer-hook",
            ),
        ],
    )
    def test_change_after_start_falls_back_before_optimizer_closure(
        self, eligible_module: RFDETRModelModule, change: Callable[..., object]
    ) -> None:
        """A change made after the runner is built sends the batch, and the rest of the fit, to the ordinary path."""
        optimizer = torch.optim.AdamW([nn.Parameter(torch.zeros(1))])
        eligible_module._full_step_runner = MagicMock(optimizer=optimizer)
        samples, targets = self._native_batch(eligible_module)
        change(eligible_module, optimizer, targets[0])

        eligible_module.on_train_batch_start((samples, targets), 0)

        assert eligible_module._full_step_runner is None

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

    @pytest.mark.parametrize(("version", "can_capture"), [("2.4.0", False), ("2.5.0", True)])
    def test_bf16_falls_back_without_eager_precision_casts(
        self, eligible_module: RFDETRModelModule, monkeypatch: pytest.MonkeyPatch, version: str, can_capture: bool
    ) -> None:
        """Only enable BF16 capture on compilers that preserve rounding when costs are near a tie."""
        monkeypatch.setattr(torch, "__version__", TorchVersion(version))
        eligible_module.trainer.precision = "bf16-mixed"
        eligible_module.trainer.precision_plugin = MixedPrecision("bf16-mixed", device="cpu")
        reason = eligible_module._full_step_unsupported_reason()
        if can_capture:
            assert reason is None
        else:
            assert reason is not None and "eager precision casts" in reason

    def test_cpu_fallback(self) -> None:
        """The public flag retains ordinary training on CPU."""
        mc = _base_model_config(full_step_cuda_graph=True)
        tc = _base_train_config(None, multi_scale=False)
        module, *_ = _build_module(model_config=mc, train_config=tc)
        module._trainer = MagicMock()
        module._configure_full_step_runner()
        assert module._full_step_runner is None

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
            pytest.param(torch.bfloat16, marks=[_requires_native_cuda_bf16, _requires_bf16_compiled_loss], id="bf16"),
        ],
    )
    def test_gradients_scheduler_ema_and_shape_change(self, dtype: torch.dtype) -> None:
        """Warm-up, replay and a shape change must each consume exactly one optimizer/EMA update."""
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
    def test_nano_trainer_fit_and_resume(self, tmp_path: Path, request: pytest.FixtureRequest) -> None:
        """Nano's public flag captures real Lightning updates, logs LR and validation, and resumes all counters."""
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

        class RecordUpdates(Callback):
            """Snapshot training counters before Lightning tears down the graph after fit."""

            def on_train_batch_end(
                self, trainer: Trainer, pl_module: RFDETRModelModule, outputs: object, batch: object, batch_idx: int
            ) -> None:
                """Require exactly one completed AdamW and EMA update for every Lightning step."""
                runner = pl_module._full_step_runner
                assert runner is not None and runner.ema is not None
                state = next(iter(runner.optimizer.state.values()))
                progress.append((trainer.global_step, runner._graph is not None))
                assert state["step"].item() == runner.ema.n_averaged.item() == trainer.global_step
                assert {"train/lr", "train/lr_min", "train/lr_max"} <= trainer.callback_metrics.keys()

        checkpoint = tmp_path / "resume.ckpt"
        for epochs in (1, 2):
            module = RFDETRModelModule(model_config, train_config, load_encoder_weights=False)
            precision: Precision = Precision()
            if torch.cuda.get_device_capability()[0] >= 8 and torch.__version__ >= "2.5":
                # Start in FP16 and resume in BF16 with the same FP32 detector inputs. A graph cache that
                # loses the autocast dtype can otherwise return FP16 detections in the BF16 run.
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
