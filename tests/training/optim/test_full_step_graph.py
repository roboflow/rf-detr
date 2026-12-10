# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Regression coverage for full-step graph routing and training state."""

from __future__ import annotations

from copy import deepcopy
from io import BytesIO
from unittest.mock import MagicMock
from weakref import ref as weakref_ref

import pytest
import torch
from torch import Tensor, nn
from torch.optim.swa_utils import AveragedModel

from rfdetr.config import RFDETRNanoConfig, TrainConfig
from rfdetr.models.lwdetr import build_criterion_from_config
from rfdetr.training.full_step_graph import FullStepGraph
from rfdetr.utilities.tensors import NestedTensor
from tests._markers import _requires_cuda
from tests.training.helpers import _base_model_config, _base_train_config, _build_module


class _Detector(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.queries = nn.Parameter(torch.randn(12, 4))
        self.out = nn.Linear(4, 8)
        self.register_buffer("batches", torch.zeros((), dtype=torch.long))

    def forward(self, samples: NestedTensor, targets: object = None) -> dict[str, Tensor]:
        self.batches.add_(1)
        x = samples.tensors.mean(dim=(2, 3))[:, None] + self.queries
        p = self.out(x)
        return {"pred_boxes": p[..., :4].sigmoid(), "pred_logits": p[..., 4:]}


class TestFullStepGraph:
    def test_cpu_fallback(self) -> None:
        mc = _base_model_config(full_step_cuda_graph=True)
        tc = _base_train_config(None, multi_scale=False)
        module, *_ = _build_module(model_config=mc, train_config=tc)
        module._trainer = MagicMock()
        module._configure_full_step_runner()
        assert module._full_step_runner is None

    def test_lightning_calls_closure_once(self) -> None:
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
    @pytest.mark.parametrize("use_amp", [False, True], ids=["fp32", "fp16"])
    def test_gradients_scheduler_ema_and_shape_change(self, use_amp: bool) -> None:
        """Warm-up, replay and a shape change must each consume exactly one optimizer/EMA update."""
        torch.manual_seed(183)
        model = _Detector().cuda()
        control = deepcopy(model)
        mc = RFDETRNanoConfig(pretrain_weights=None, num_classes=3, group_detr=1)
        tc = TrainConfig(dataset_dir=".", multi_scale=False, use_ema=True)
        criterion, _ = build_criterion_from_config(mc, tc)
        criterion = criterion.cuda()
        ema = AveragedModel(model, use_buffers=True)
        ref_ema = AveragedModel(control, use_buffers=True, avg_fn=lambda e, p, n: e * 0.9 + p * 0.1)

        def make_optimizer(detector: _Detector) -> torch.optim.AdamW:
            return torch.optim.AdamW(
                [{"params": [detector.queries]}, {"params": detector.out.parameters()}], fused=True
            )

        opt = make_optimizer(model)
        ref_opt = make_optimizer(control)
        scaler = torch.cuda.amp.GradScaler(init_scale=8, growth_interval=2) if use_amp else None
        ref_scaler = deepcopy(scaler)

        def make_runner() -> FullStepGraph:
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
                if use_amp:
                    scaler = torch.cuda.amp.GradScaler()
                    scaler.load_state_dict(amp)
                assert [g["lr"] for g in opt.param_groups] == [g["lr"] for g in ref_opt.param_groups]
                runner = make_runner()
            for i, (group, ref_group) in enumerate(zip(opt.param_groups, ref_opt.param_groups, strict=True), start=1):
                group["lr"] = ref_group["lr"] = 0.001 * i / step
            x = torch.randn(2, 4, height, 16, device="cuda")
            samples = NestedTensor(x, torch.zeros(2, height, 16, dtype=torch.bool, device="cuda"))
            targets = [
                {"labels": torch.randint(3, (n,), device="cuda"), "boxes": 0.1 + 0.6 * torch.rand(n, 4, device="cuda")}
                for n in (0, 2 if step == 3 else 3)
            ]
            ref_opt.zero_grad(set_to_none=True)
            if use_amp and step == 3:
                # Force a skipped AdamW update inside a replay, then restore a finite scale for the new shape.
                scaler.update(new_scale=2.0**48)
                ref_scaler.update(new_scale=2.0**48)
            if use_amp and step == 4:
                scaler.update(new_scale=8.0)
                ref_scaler.update(new_scale=8.0)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                losses = criterion(control(samples), targets)
                total = sum(v * criterion.weight_dict[k] for k, v in losses.items() if k in criterion.weight_dict)
            if use_amp:
                ref_scaler.scale(total).backward()
                ref_scaler.unscale_(ref_opt)
            else:
                total.backward()
            nn.utils.clip_grad_norm_(control.parameters(), 0.1)
            if use_amp:
                ref_scaler.step(ref_opt)
                ref_scaler.update()
            else:
                ref_opt.step()
            ref_ema.update_parameters(control)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                actual = runner(samples, targets)
            if use_amp:
                assert scaler.state_dict() == ref_scaler.state_dict()
                if step == 3:
                    assert scaler.get_scale() == 2.0**47
            rtol, atol = (5e-3, 2e-3) if use_amp else (1e-4, 1e-4)
            assert actual.keys() == losses.keys()
            for k in losses:
                torch.testing.assert_close(actual[k], losses[k], rtol=rtol, atol=atol)
            for p, ref in zip(model.parameters(), control.parameters(), strict=True):
                torch.testing.assert_close(p, ref, rtol=rtol, atol=atol if use_amp else 3e-6)
                for k in ("step", "exp_avg", "exp_avg_sq"):
                    torch.testing.assert_close(
                        opt.state[p][k], ref_opt.state[ref][k], rtol=rtol, atol=atol if use_amp else 2e-6
                    )
            assert ema.n_averaged.item() == step
            assert ema.module.batches.item() == ref_ema.module.batches.item()
            assert model.batches.item() == step
            for p, ref in zip(ema.module.parameters(), ref_ema.module.parameters(), strict=True):
                torch.testing.assert_close(p, ref, rtol=rtol, atol=atol if use_amp else 3e-6)
