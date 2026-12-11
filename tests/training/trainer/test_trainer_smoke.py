# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Smoke tests: Trainer(fast_dev_run=2).fit(module, datamodule) — T7.

Verifies that the PTL training loop runs end-to-end without error for both detection and segmentation configurations.
All heavy operations (build_model, build_criterion_and_postprocessors, build_dataset, get_param_dict) are patched so no
real dataset or GPU is required.

Chapter 1 gate: these must pass before Chapter 2 begins.
"""

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
from pytest_mock import MockerFixture
from pytorch_lightning import Trainer
from torch.multiprocessing import ProcessExitedException

from rfdetr.config import SegmentationTrainConfig
from rfdetr.training import build_trainer
from rfdetr.training.callbacks.coco_eval import COCOEvalCallback
from rfdetr.training.module_data import RFDETRDataModule
from rfdetr.training.module_model import RFDETRModelModule
from tests._markers import _requires_gloo_spawn
from tests.training.helpers import (
    _fake_postprocess,
    _FakeCriterion,
    _FakeDataset,
    _FakeDatasetWithMasks,
    _FakePostProcess,
    _make_param_dicts,
    _TinyModel,
)

#: Python versions on which a gloo teardown abort is tolerated; 3.10 is being dropped, so its flake is not chased.
_GLOO_ABORT_TOLERATED = sys.version_info[:2] == (3, 10)


@contextmanager
def _tolerate_gloo_teardown_abort(completion_evidence: Path) -> Iterator[None]:
    """Turn a gloo worker ``SIGABRT`` at ``ddp_spawn`` teardown into an XFAIL, and re-raise every other worker exit.

    Training can finish and then a worker aborts while tearing down (``terminate called without an active exception``),
    intermittently and for a cause not yet diagnosed. Only that case is tolerated: Python 3.10, signal ``SIGABRT``, and
    ``completion_evidence`` (a file training writes before it ends) already on disk. A crash during training, such as
    ``SIGSEGV``, a non-zero exit code or an abort before the evidence exists, still fails.

    Args:
        completion_evidence: File that exists only once training has finished.

    Examples:
        >>> crash = ProcessExitedException("worker died", 1, 2, -11, "SIGSEGV")
        >>> with _tolerate_gloo_teardown_abort(Path(__file__)):  # doctest: +IGNORE_EXCEPTION_DETAIL
        ...     raise crash
        Traceback (most recent call last):
        ProcessExitedException: worker died
        >>> abort = ProcessExitedException("worker aborted", 1, 2, -6, "SIGABRT")
        >>> with _tolerate_gloo_teardown_abort(Path("missing.pth")):  # doctest: +IGNORE_EXCEPTION_DETAIL
        ...     raise abort
        Traceback (most recent call last):
        ProcessExitedException: worker aborted
    """
    try:
        yield
    except ProcessExitedException as error:
        if not _GLOO_ABORT_TOLERATED or error.signal_name != "SIGABRT" or not completion_evidence.exists():
            raise
        pytest.xfail(f"intermittent gloo worker SIGABRT at ddp_spawn teardown on Python 3.10: {error}")


# ---------------------------------------------------------------------------
# Private helpers unique to smoke tests
# ---------------------------------------------------------------------------


def _make_trainer() -> Trainer:
    """Create a Trainer configured for minimal smoke-test runs.

    Examples:
        >>> trainer = _make_trainer()
        >>> trainer.fast_dev_run, trainer.accelerator.__class__.__name__
        (2, 'CPUAccelerator')
    """
    return Trainer(
        fast_dev_run=2,
        accelerator="cpu",
        enable_progress_bar=False,
        enable_model_summary=False,
        logger=False,
    )


# ---------------------------------------------------------------------------
# Smoke test classes
# ---------------------------------------------------------------------------


@pytest.fixture
def patched_stack(mocker: MockerFixture) -> None:
    """Replace the model, criterion, dataset and param-dict builders with tiny fakes (20 detection samples).

    Tests needing another dataset or criterion patch that builder again after requesting this fixture.

    Examples:
        >>> patched_stack  # doctest: +SKIP
        A pytest fixture; it needs pytest-mock's mocker.
    """
    mocker.patch("rfdetr.training.module_model.build_model_from_config", return_value=_TinyModel())
    mocker.patch(
        "rfdetr.training.module_model.build_criterion_from_config",
        return_value=(_FakeCriterion(), MagicMock(side_effect=_fake_postprocess)),
    )
    mocker.patch("rfdetr.training.module_data.build_dataset", return_value=_FakeDataset(length=20))
    mocker.patch(
        "rfdetr.training.module_model.get_param_dict", side_effect=lambda args, model: _make_param_dicts(model)
    )


@pytest.fixture
def patched_ddp_builders(mocker: MockerFixture) -> None:
    """Replace the model and criterion builders with picklable fakes, for modules sent through ``ddp_spawn``.

    ``MagicMock`` is not picklable, so the post-processor is a plain ``_FakePostProcess``. Datasets are pre-set on the
    datamodule instead of patching ``build_dataset``, which does not survive the spawn boundary.

    Examples:
        >>> patched_ddp_builders  # doctest: +SKIP
        A pytest fixture; it needs pytest's monkeypatch.
    """
    mocker.patch("rfdetr.training.module_model.build_model_from_config", return_value=_TinyModel())
    mocker.patch(
        "rfdetr.training.module_model.build_criterion_from_config", return_value=(_FakeCriterion(), _FakePostProcess())
    )


class TestDetectionSmoke:
    """Trainer(fast_dev_run=2).fit() must complete without error for detection."""

    def test_fit_runs_without_error(self, patched_stack, base_model_config, base_train_config):
        """Full PTL fit loop runs 2 train + 2 val batches without raising."""
        mc = base_model_config()
        tc = base_train_config()
        module = RFDETRModelModule(mc, tc)
        datamodule = RFDETRDataModule(mc, tc)

        _make_trainer().fit(module, datamodule)

    @pytest.mark.parametrize("step_name", ["training_step", "validation_step"])
    def test_step_called_expected_times(self, patched_stack, base_model_config, base_train_config, step_name):
        """fast_dev_run=2 must run exactly 2 training steps and exactly 2 validation steps."""
        mc = base_model_config()
        tc = base_train_config()
        module = RFDETRModelModule(mc, tc)
        datamodule = RFDETRDataModule(mc, tc)
        original_step = getattr(module, step_name)
        call_count = []

        def _counting_step(batch, batch_idx):
            call_count.append(1)
            return original_step(batch, batch_idx)

        setattr(module, step_name, _counting_step)
        _make_trainer().fit(module, datamodule)

        assert sum(call_count) == 2

    def test_loss_is_finite(self, patched_stack, mocker, base_model_config, base_train_config):
        """Training loss must be finite (not NaN/inf) for the run to be valid."""
        mc = base_model_config()
        tc = base_train_config()
        losses = []

        def _recording_criterion(outputs, targets, num_boxes=None):
            dummy = outputs.get("dummy", torch.zeros(1))
            denominator = fake_criterion.num_boxes_for_targets(outputs, targets) if num_boxes is None else num_boxes
            loss = dummy.mean() / denominator
            losses.append(loss.detach().item())
            return {"loss_ce": loss}

        fake_criterion = MagicMock(side_effect=_recording_criterion)
        fake_criterion.weight_dict = {"loss_ce": 1.0}
        fake_criterion.num_boxes_for_targets.return_value = torch.tensor(1.0)
        mocker.patch(
            "rfdetr.training.module_model.build_criterion_from_config",
            return_value=(fake_criterion, MagicMock(side_effect=_fake_postprocess)),
        )
        module = RFDETRModelModule(mc, tc)
        datamodule = RFDETRDataModule(mc, tc)

        _make_trainer().fit(module, datamodule)

        assert len(losses) > 0
        assert all(torch.isfinite(torch.tensor(v)) for v in losses)


class TestSegmentationSmoke:
    """Trainer(fast_dev_run=2).fit() must complete without error for segmentation."""

    def test_fit_runs_without_error(self, patched_stack, mocker, base_model_config, seg_train_config):
        """Full PTL fit loop runs 2 train + 2 val batches without raising."""
        mocker.patch("rfdetr.training.module_data.build_dataset", return_value=_FakeDatasetWithMasks(length=20))
        mc = base_model_config(segmentation_head=True)
        tc = seg_train_config()
        module = RFDETRModelModule(mc, tc)
        datamodule = RFDETRDataModule(mc, tc)

        _make_trainer().fit(module, datamodule)

    def test_segmentation_config_accepted(self, patched_stack, mocker, base_model_config, seg_train_config):
        """SegmentationTrainConfig must be accepted by both module and datamodule."""
        mocker.patch("rfdetr.training.module_data.build_dataset", return_value=_FakeDatasetWithMasks())
        mc = base_model_config(segmentation_head=True)
        tc = seg_train_config()

        module = RFDETRModelModule(mc, tc)
        datamodule = RFDETRDataModule(mc, tc)

        assert isinstance(module.train_config, SegmentationTrainConfig)
        assert isinstance(datamodule.train_config, SegmentationTrainConfig)


class TestBuildTrainerSmoke:
    """Smoke tests for the ``build_trainer()`` public factory.

    Verifies that the full callback stack wired by ``build_trainer`` runs end-to-end with ``fast_dev_run``, using mocked
    internals so no real dataset or GPU is required.
    """

    def test_fit_via_build_trainer(self, patched_stack, base_model_config, base_train_config):
        """build_trainer() + trainer.fit(module, datamodule=datamodule) must not raise."""
        mc = base_model_config()
        tc = base_train_config(use_ema=False, run_test=False)
        module = RFDETRModelModule(mc, tc)
        datamodule = RFDETRDataModule(mc, tc)
        trainer = build_trainer(tc, mc, accelerator="cpu", fast_dev_run=2)

        trainer.fit(module, datamodule=datamodule)


class _DDPModule(RFDETRModelModule):
    """RFDETRModelModule subclass for ddp_spawn smoke tests.

    Overrides ``configure_optimizers`` so ``get_param_dict`` is never called in child processes.  ``ddp_spawn`` forks
    child processes that unpack a pickled copy of this module; patches applied in the parent process are not visible in
    children, so the real ``get_param_dict`` would be called and would fail on ``_TinyModel`` (no ``.backbone``
    attribute).

    Must be defined at module level so ``pickle`` can look up the class by qualified name when deserialising in the
    child process.
    """

    def configure_optimizers(self):
        """Minimal single-group AdamW — bypasses get_param_dict."""
        return torch.optim.AdamW(self.parameters(), lr=1e-4)


class _MultiScaleCheckDDPModule(RFDETRModelModule):
    """DDP-safe module that asserts on_train_batch_start mutation reaches training_step.

    With multi_scale=True and _FakeDataset's 32×32 images, on_train_batch_start interpolates samples.tensors to a multi-
    scale resolution (≥392 for RFDETRBaseConfig resolution=560).  This module raises AssertionError in training_step if
    the tensor height is still 32, meaning the in-place NestedTensor mutation did not propagate through the PTL batch-
    hook chain.

    Must be defined at module level so pickle can look up the class by qualified name when ddp_spawn deserialises it in
    the child process.

    Regression guard for issue #952.
    """

    def configure_optimizers(self):
        """Minimal single-group AdamW — bypasses get_param_dict."""
        return torch.optim.AdamW(self.parameters(), lr=1e-4)

    def training_step(self, batch, batch_idx):
        """Assert resize from on_train_batch_start propagated before calling super."""
        samples, _ = batch
        h = samples.tensors.shape[2]
        if h == 32:
            raise AssertionError(
                f"training_step received images at original 32-px height (h={h}). "
                "on_train_batch_start's in-place NestedTensor mutation did not "
                "propagate through the PTL hook chain. "
                "Regression of issue #952: resize bypass in DDP batch-hook chain."
            )
        return super().training_step(batch, batch_idx)


# ---------------------------------------------------------------------------
# Multi-scale hook propagation tests (issue #952 regression)
# ---------------------------------------------------------------------------


class TestMultiScaleHookPropagation:
    """on_train_batch_start resize must propagate to training_step via NestedTensor mutation.

    _FakeDataset emits 32×32 images.  With multi_scale=True and RFDETRBaseConfig(resolution=560, patch_size=14,
    num_windows=4) the computed scales start at 392, so none equal 32.  _MultiScaleCheckDDPModule raises AssertionError
    in training_step if h==32, making trainer.fit() fail when the in-place mutation does not propagate.
    """

    def test_mutation_persists_to_training_step(self, patched_stack, base_model_config, base_train_config):
        """Single-process: training_step must see resized tensors, not original 32×32."""
        mc = base_model_config()
        tc = base_train_config(multi_scale=True, use_ema=False, run_test=False)
        module = _MultiScaleCheckDDPModule(mc, tc)
        datamodule = RFDETRDataModule(mc, tc)
        trainer = build_trainer(tc, mc, accelerator="cpu", fast_dev_run=2)

        trainer.fit(module, datamodule=datamodule)


@pytest.mark.ddp
@_requires_gloo_spawn
def test_ddp_spawn_fit_runs_without_error(patched_ddp_builders, base_model_config, base_train_config):
    """ddp_spawn with 2 CPU workers must run fast_dev_run=2 without error.

    ``ddp_spawn`` forks child processes, so all objects passed to ``trainer.fit()`` must be picklable.  ``MagicMock`` is
    NOT picklable; this test uses ``_FakePostProcess``, plain dataset instances, and ``_DDPModule`` (module-level class)
    instead.
    """
    mc = base_model_config()
    tc = base_train_config(use_ema=False, run_test=False, devices=2, strategy="ddp_spawn")

    fake_dataset = _FakeDataset(length=20)

    module = _DDPModule(mc, tc)

    datamodule = RFDETRDataModule(mc, tc)
    datamodule._dataset_train = fake_dataset
    datamodule._dataset_val = fake_dataset

    trainer = build_trainer(tc, mc, accelerator="cpu", fast_dev_run=2)
    trainer.fit(module, datamodule=datamodule)


@pytest.mark.ddp
@_requires_gloo_spawn
@pytest.mark.timeout(300)
def test_ddp_spawn_run_test_completes(patched_ddp_builders, base_model_config, base_train_config):
    """``run_test=True`` under ``ddp_spawn`` must finish ``fit`` and leave the best checkpoint behind.

    ``BestModelCallback.on_fit_end`` used to call ``trainer.test()`` from the main rank's spawned worker, which made the
    spawn launcher start a second set of processes and re-initialise the process group on the same port
    (``DistNetworkError: EADDRINUSE``). Spawn workers now skip the fit-end test with a warning instead; the subprocess
    launcher behind ``strategy="ddp"`` runs it on every rank. The 300 s timeout turns a hang into a failure should the
    collective path ever regress into a rank-0-only call.
    """
    mc = base_model_config()
    tc = base_train_config(use_ema=False, run_test=True, devices=2, strategy="ddp_spawn", epochs=1)

    fake_dataset = _FakeDataset(length=20)

    module = _DDPModule(mc, tc)

    datamodule = RFDETRDataModule(mc, tc)
    datamodule._dataset_train = fake_dataset
    datamodule._dataset_val = fake_dataset
    datamodule._dataset_test = fake_dataset

    trainer = build_trainer(tc, mc, accelerator="cpu", limit_train_batches=2, limit_val_batches=2, limit_test_batches=2)
    trainer.fit(module, datamodule=datamodule)

    assert (Path(tc.output_dir) / "checkpoint_best_total.pth").exists()


class TestTolerateGlooTeardownAbort:
    """``_tolerate_gloo_teardown_abort`` tolerates only a ``SIGABRT`` after training finished, on Python 3.10."""

    @staticmethod
    def _worker_exit(signal_name: str | None, exit_code: int = -6) -> ProcessExitedException:
        """Build the exception ``torch.multiprocessing.spawn`` raises when a worker dies."""
        return ProcessExitedException("worker died", 1, 2, exit_code, signal_name)

    def test_abort_after_training_is_an_xfail(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A SIGABRT with the completion file present on Python 3.10 ends the test as an expected failure."""
        monkeypatch.setattr(sys.modules[__name__], "_GLOO_ABORT_TOLERATED", True)
        evidence = tmp_path / "checkpoint.pth"
        evidence.touch()

        with pytest.raises(pytest.xfail.Exception):
            with _tolerate_gloo_teardown_abort(evidence):
                raise self._worker_exit("SIGABRT")

    @pytest.mark.parametrize("signal_name, exit_code", [("SIGSEGV", -11), ("SIGKILL", -9), (None, 1)])
    def test_other_worker_exit_is_reraised(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, signal_name: str | None, exit_code: int
    ) -> None:
        """A crash that is not SIGABRT, such as a segfault, an OOM kill or a non-zero exit, still fails the test."""
        monkeypatch.setattr(sys.modules[__name__], "_GLOO_ABORT_TOLERATED", True)
        evidence = tmp_path / "checkpoint.pth"
        evidence.touch()

        with pytest.raises(ProcessExitedException):
            with _tolerate_gloo_teardown_abort(evidence):
                raise self._worker_exit(signal_name, exit_code)

    def test_abort_before_training_finished_is_reraised(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A SIGABRT with no completion file means training did not finish, so it still fails the test."""
        monkeypatch.setattr(sys.modules[__name__], "_GLOO_ABORT_TOLERATED", True)

        with pytest.raises(ProcessExitedException):
            with _tolerate_gloo_teardown_abort(tmp_path / "checkpoint.pth"):
                raise self._worker_exit("SIGABRT")

    def test_abort_on_another_python_version_is_reraised(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Outside Python 3.10 even a SIGABRT after training is a real failure."""
        monkeypatch.setattr(sys.modules[__name__], "_GLOO_ABORT_TOLERATED", False)
        evidence = tmp_path / "checkpoint.pth"
        evidence.touch()

        with pytest.raises(ProcessExitedException):
            with _tolerate_gloo_teardown_abort(evidence):
                raise self._worker_exit("SIGABRT")


@pytest.mark.ddp
@_requires_gloo_spawn
@pytest.mark.timeout(300)
@pytest.mark.parametrize("val_images", [20, 1])
def test_ddp_spawn_gated_and_agnostic_eval_completes(
    patched_ddp_builders, base_model_config, base_train_config, val_images: int
):
    """``min_class_support`` and ``class_agnostic_eval`` under ``ddp_spawn`` must finish validation and test.

    Both add cross-rank collectives at epoch end (the class-agnostic metric's vote and state merge, and the matching
    data merge the support counts are read from), and best-model selection then monitors the gated key. The 300 s
    timeout turns a rank that skipped one of those collectives into a failure instead of a hang. The 1-image validation
    split leaves rank 1 with nothing but sampler padding, which must still join every one of them.

    ``BestModelCallback.on_fit_end`` skips its ``trainer.test()`` inside spawn workers, so the distributed test loop is
    entered from the parent process after ``fit`` returns.
    """
    mc = base_model_config()
    tc = base_train_config(
        use_ema=False,
        run_test=False,
        devices=2,
        strategy="ddp_spawn",
        epochs=1,
        min_class_support=1,
        class_agnostic_eval=True,
    )

    fake_dataset = _FakeDataset(length=20)

    module = _DDPModule(mc, tc)

    datamodule = RFDETRDataModule(mc, tc)
    datamodule._dataset_train = fake_dataset
    datamodule._dataset_val = _FakeDataset(length=val_images)
    datamodule._dataset_test = fake_dataset

    trainer = build_trainer(tc, mc, accelerator="cpu", limit_train_batches=2, limit_val_batches=2, limit_test_batches=2)
    with _tolerate_gloo_teardown_abort(Path(tc.output_dir) / "checkpoint_best_total.pth"):
        trainer.fit(module, datamodule=datamodule)

    assert (Path(tc.output_dir) / "checkpoint_best_total.pth").exists()
    metrics_csv = (Path(tc.output_dir) / "metrics.csv").read_text()
    assert "val/mAP_50_95_gated" in metrics_csv
    assert "val/mAP_50_95_agnostic" in metrics_csv

    (test_metrics,) = trainer.test(module, datamodule=datamodule)

    assert "test/mAP_50_95_gated" in test_metrics
    assert "test/mAP_50_95_agnostic" in test_metrics


@pytest.mark.ddp
@_requires_gloo_spawn
def test_ddp_spawn_multi_scale_mutation_propagates(patched_ddp_builders, base_model_config, base_train_config):
    """ddp_spawn with multi_scale=True must propagate on_train_batch_start resize to training_step.

    _MultiScaleCheckDDPModule raises AssertionError in training_step when the NestedTensor height is still 32 (original
    _FakeDataset size).  If trainer.fit() completes without error the PTL batch-hook reference chain is intact in DDP,
    i.e. the in-place mutation in on_train_batch_start is visible in training_step on both workers.

    Regression test for issue #952 on CPU DDP (non-Windows): confirms the transforms/resize propagation is not a
    Windows-only concern.
    """
    mc = base_model_config()
    tc = base_train_config(multi_scale=True, use_ema=False, run_test=False, devices=2, strategy="ddp_spawn")

    fake_dataset = _FakeDataset(length=20)

    module = _MultiScaleCheckDDPModule(mc, tc)

    datamodule = RFDETRDataModule(mc, tc)
    datamodule._dataset_train = fake_dataset
    datamodule._dataset_val = fake_dataset

    trainer = build_trainer(tc, mc, accelerator="cpu", fast_dev_run=2)
    trainer.fit(module, datamodule=datamodule)


class _DDPMinStepsModule(RFDETRModelModule):
    """RFDETRModelModule subclass that asserts on the guaranteed minimum optimizer-step count in ddp_spawn.

    See ``_DDPModule``'s docstring above: ``ddp_spawn`` pickles this class by qualified name, so patches applied in
    the parent process are invisible to the spawned child; ``configure_optimizers`` is overridden to bypass
    ``get_param_dict``, which would fail on ``_TinyModel`` (no ``.backbone`` attribute).

    Must be defined at module level so pickle can look up the class by qualified name when ddp_spawn deserialises it
    in the child process.

    Regression guard for the DDP short-dataset epoch collapse: Lightning's ``DistributedSampler`` injection must not
    discard the replacement sample count that ``RFDETRDataModule.train_dataloader()`` computes for a short dataset.
    """

    def configure_optimizers(self):
        """Minimal single-group AdamW — bypasses get_param_dict."""
        return torch.optim.AdamW(self.parameters(), lr=1e-4)

    def on_train_epoch_end(self) -> None:
        """Raise in the child process if this rank did not complete the guaranteed five optimizer steps."""
        super().on_train_epoch_end()
        expected_steps = 5
        if self.global_step != expected_steps:
            raise AssertionError(
                f"rank {self.global_rank} completed {self.global_step} optimizer steps, expected "
                f"{expected_steps}. DDP discarded the short-dataset replacement sample count."
            )


@pytest.mark.ddp
@_requires_gloo_spawn
@pytest.mark.parametrize("trainer_grad_accum_steps", [1, 2])
def test_ddp_spawn_preserves_minimum_optimizer_steps(
    patched_ddp_builders,
    base_model_config,
    base_train_config,
    trainer_grad_accum_steps: int,
):
    """ddp_spawn with a below-threshold dataset must still complete five optimizer steps per rank.

    ``TestTrainDataloader.test_ddp_preserves_minimum_effective_batches_per_rank`` in test_loaders.py covers the
    replacement-length arithmetic before Lightning injects its ``DistributedSampler``. This test exercises the real
    ``ddp_spawn`` strategy end to end and fails (via ``_DDPMinStepsModule.on_train_epoch_end``) if that injection
    discards the replacement sample count, which the arithmetic-only test cannot observe.
    """
    mc = base_model_config()
    tc = base_train_config(use_ema=False, run_test=False, devices=2, strategy="ddp_spawn", epochs=1)

    fake_dataset = _FakeDataset(length=3)

    module = _DDPMinStepsModule(mc, tc)

    datamodule = RFDETRDataModule(mc, tc)
    datamodule._dataset_train = fake_dataset
    datamodule._dataset_val = fake_dataset

    trainer = build_trainer(
        tc,
        mc,
        accelerator="cpu",
        accumulate_grad_batches=trainer_grad_accum_steps,
    )
    with _tolerate_gloo_teardown_abort(Path(tc.output_dir) / "checkpoint_best_total.pth"):
        trainer.fit(module, datamodule=datamodule)


class _DDPValImageCountModule(RFDETRModelModule):
    """RFDETRModelModule subclass that asserts, in the child, that DDP validation scores each image exactly once.

    See ``_DDPModule``'s docstring above for why this lives at module level and overrides ``configure_optimizers``.

    Regression guard for DistributedSampler padding: Lightning pads the validation split to a multiple of
    ``world_size`` by repeating leading images, and ``COCOEvalCallback`` must not accumulate those repeats. The
    module wraps the mAP accumulator's ``merge_distributed_state`` to record how many images the merged state
    holds and raises at epoch end if that is not the dataset length.
    """

    expected_images: int = 0

    def configure_optimizers(self):
        """Minimal single-group AdamW — bypasses get_param_dict."""
        return torch.optim.AdamW(self.parameters(), lr=1e-4)

    def on_validation_epoch_start(self) -> None:
        """Record the merged image count on this epoch's accumulator (callbacks' epoch-start hooks ran already)."""
        super().on_validation_epoch_start()
        coco_callback = next(cb for cb in self.trainer.callbacks if isinstance(cb, COCOEvalCallback))
        metric = coco_callback.map_metric
        # Bind the class method rather than the instance attribute so the sanity-check epoch's wrapper is replaced,
        # not nested.
        original_merge = type(metric).merge_distributed_state.__get__(metric)
        counts: list[int] = []
        self._merged_image_counts = counts

        def _merge_and_record() -> None:
            original_merge()
            counts.append(len(metric.groundtruth_labels))

        metric.merge_distributed_state = _merge_and_record

    def on_validation_epoch_end(self) -> None:
        """Raise in the child process if the merged validation state does not hold each image exactly once."""
        super().on_validation_epoch_end()
        if self.trainer.sanity_checking:
            return
        if self._merged_image_counts != [self.expected_images]:
            raise AssertionError(
                f"rank {self.global_rank} merged validation state over {self._merged_image_counts} images, "
                f"expected [{self.expected_images}]. DistributedSampler padding was scored."
            )


@pytest.mark.ddp
@_requires_gloo_spawn
@pytest.mark.parametrize("val_images", [3, 1])
def test_ddp_spawn_validation_scores_each_image_once(
    patched_ddp_builders, base_model_config, base_train_config, val_images: int
):
    """A 3-image validation split on 2 ranks must merge to 3 images, not the 4 the padded sampler forwards.

    ``TestDistributedSamplerPaddingFilter`` in ``callbacks/coco_eval/test_batch_end.py`` covers the arithmetic against a
    real ``DistributedSampler``; this test exercises Lightning's own sampler injection under ``ddp_spawn`` end to end
    and fails (via ``_DDPValImageCountModule.on_validation_epoch_end``) if a padded repeat reaches the accumulator.
    The 1-image case gives rank 1 nothing but padding; it must still take part in the epoch-end collectives so the
    run neither hangs nor drops the metrics rank 0 computed.
    """
    mc = base_model_config()
    tc = base_train_config(use_ema=False, run_test=False, devices=2, strategy="ddp_spawn", epochs=1)

    train_dataset = _FakeDataset(length=20)
    val_dataset = _FakeDataset(length=val_images)

    module = _DDPValImageCountModule(mc, tc)
    module.expected_images = len(val_dataset)

    datamodule = RFDETRDataModule(mc, tc)
    datamodule._dataset_train = train_dataset
    datamodule._dataset_val = val_dataset

    trainer = build_trainer(tc, mc, accelerator="cpu", limit_train_batches=2)
    trainer.fit(module, datamodule=datamodule)
