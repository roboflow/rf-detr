# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""A resumed run takes the live and the EMA weights of a checkpoint whether or not either run compiles the model.

``torch.compile`` wraps the model, which nests every one of its state-dict keys under ``_orig_mod.``. Strict loading is
off on the training module, so a checkpoint whose keys do not follow the live model loads nothing and says nothing: the
run continues from its initial weights with the resumed optimizer. RF-DETR compiles on CUDA only, so these tests wrap
the model themselves, with the ``eager`` backend, and run a real ``Trainer.fit()`` on the CPU.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from pytest_mock import MockerFixture
from pytorch_lightning import Callback, Trainer

from rfdetr.training.callbacks.best_model import BestModelCallback
from rfdetr.training.callbacks.ema import RFDETREMACallback
from rfdetr.training.module_data import RFDETRDataModule
from rfdetr.training.module_model import RFDETRModelModule
from tests.training.helpers import (
    _base_model_config,
    _base_train_config,
    _fake_postprocess,
    _FakeCriterion,
    _FakeDataset,
    _make_param_dicts,
    _TinyModel,
)

#: Weight the first run starts from; a fresh ``_TinyModel`` holds 0, so a load that matches no key cannot pass.
_INITIAL_WEIGHT = 5.0


class _RecordStartAndSaveEpochs(Callback):
    """Keep the weights a run starts training with and the one it ends with, and save a checkpoint every epoch."""

    def __init__(self, checkpoint_path: Path) -> None:
        """Start with no recorded weights."""
        self.live: float | None = None
        self.ema: float | None = None
        self.ema_updates: int | None = None
        self.final: float | None = None
        self._checkpoint_path = checkpoint_path

    def on_train_start(self, trainer: Trainer, pl_module: RFDETRModelModule) -> None:
        """Read both weights; the EMA callback runs first, because it is registered first.

        Examples:
            Needs a trainer holding an ``RFDETREMACallback`` inside ``fit()``, so it cannot run standalone.
            >>> _RecordStartAndSaveEpochs(Path("last.ckpt")).on_train_start  # doctest: +SKIP
        """
        self.live = pl_module.model.dummy.item()
        for callback in trainer.callbacks:
            if isinstance(callback, RFDETREMACallback):
                self.ema = callback.get_ema_model_state_dict().popitem()[1].item()
                self.ema_updates = callback.state_dict()["average_model_state_dict"]["n_averaged"].item()

    def on_train_epoch_end(self, trainer: Trainer, pl_module: RFDETRModelModule) -> None:
        """Save while the module still holds its live weights, which the EMA replaces when training ends.

        Examples:
            >>> from unittest.mock import MagicMock
            >>> trainer = MagicMock()
            >>> _RecordStartAndSaveEpochs(Path("last.ckpt")).on_train_epoch_end(trainer, MagicMock())
            >>> trainer.save_checkpoint.call_count
            1
        """
        trainer.save_checkpoint(self._checkpoint_path)

    def teardown(self, trainer: Trainer, pl_module: RFDETRModelModule, stage: str) -> None:
        """Read the weight ``on_fit_end`` left in the module, the one ``RFDETR.train()`` hands on.

        Examples:
            >>> from types import SimpleNamespace
            >>> recorder = _RecordStartAndSaveEpochs(Path("last.ckpt"))
            >>> recorder.teardown(None, SimpleNamespace(model=_TinyModel()), "fit")
            >>> recorder.final
            0.0
        """
        self.final = pl_module.model.dummy.item()


class _LogEmaScore(Callback):
    """Log a fixed EMA score per epoch, which decides whether the best EMA checkpoint is replaced."""

    def __init__(self, scores: tuple[float, ...]) -> None:
        """Store the score of every epoch, by epoch index."""
        self._scores = scores

    def on_validation_epoch_end(self, trainer: Trainer, pl_module: RFDETRModelModule) -> None:
        """Log the score of the epoch that is ending.

        Examples:
            >>> from unittest.mock import MagicMock
            >>> module = MagicMock()
            >>> _LogEmaScore((0.1, 0.5)).on_validation_epoch_end(MagicMock(current_epoch=1), module)
            >>> module.log.call_args.args
            ('val/ema_mAP_50_95', 0.5)
        """
        pl_module.log("val/ema_mAP_50_95", self._scores[trainer.current_epoch])


def _fit(
    tmp_path: Path,
    epochs: int,
    compiled: bool,
    ckpt_path: Path | None = None,
    ema_scores: tuple[float, ...] = (),
) -> _RecordStartAndSaveEpochs:
    """Train a one-weight module for real, saving ``last.ckpt`` in ``tmp_path`` after every epoch.

    Args:
        tmp_path: Directory the checkpoint is written to.
        epochs: Number of epochs the trainer runs in total, including those a resumed checkpoint completed.
        compiled: Whether the model is wrapped by ``torch.compile``.
        ckpt_path: Checkpoint to resume from, or ``None`` to start a run at ``_INITIAL_WEIGHT``.
        ema_scores: EMA score of every epoch. When given, the run validates and a ``BestModelCallback`` tracks the
            best EMA weights in ``tmp_path``.

    Returns:
        The weights the run started training with and the one it ended with.

    Examples:
        Needs the training parts patched by the ``tiny_training`` fixture.
        >>> _fit(Path("run"), 1, compiled=True)  # doctest: +SKIP
    """
    model_config = _base_model_config()
    train_config = _base_train_config(tmp_path, epochs=epochs, lr=0.1, lr_encoder=0.1, warmup_epochs=0, num_workers=0)
    module = RFDETRModelModule(model_config, train_config)
    if ckpt_path is None:
        torch.nn.init.constant_(module.model.dummy, _INITIAL_WEIGHT)
    if compiled:
        module.model = torch.compile(module.model, backend="eager")
    recorder = _RecordStartAndSaveEpochs(tmp_path / "last.ckpt")
    callbacks: list[Callback] = [RFDETREMACallback(decay=0.5, tau=0), recorder]
    if ema_scores:
        callbacks += [
            _LogEmaScore(ema_scores),
            BestModelCallback(
                str(tmp_path), monitor_ema="val/ema_mAP_50_95", evaluates_base_model=False, run_test=False
            ),
        ]
    trainer = Trainer(
        max_epochs=epochs,
        limit_train_batches=2,
        limit_val_batches=1 if ema_scores else 0,
        num_sanity_val_steps=0,
        accelerator="cpu",
        enable_progress_bar=False,
        enable_model_summary=False,
        logger=False,
        enable_checkpointing=bool(ema_scores),
        callbacks=callbacks,
    )
    trainer.fit(module, RFDETRDataModule(model_config, train_config), ckpt_path=ckpt_path)
    return recorder


def _saved_weights(checkpoint: dict[str, Any]) -> tuple[float, float]:
    """Read the live and the EMA weight a checkpoint holds, whatever its key layout.

    Examples:
        >>> ema_state = {"average_model_state_dict": {"module.model.dummy": torch.ones(1)}}
        >>> _saved_weights({"state_dict": {"model._orig_mod.dummy": torch.zeros(1)}, "callbacks": {"ema": ema_state}})
        (0.0, 1.0)
    """
    ema_state = next(
        state["average_model_state_dict"]
        for state in checkpoint["callbacks"].values()
        if "average_model_state_dict" in state
    )
    live, ema = (
        next(value.item() for key, value in state.items() if key.endswith("dummy"))
        for state in (checkpoint["state_dict"], ema_state)
    )
    return live, ema


@pytest.fixture
def tiny_training(mocker: MockerFixture) -> None:
    """Build every training module around a new ``_TinyModel`` with a criterion, dataset and optimizer to match.

    Examples:
        tiny_training(mocker)
        # A pytest fixture; it cannot run standalone.
    """
    mocker.patch("rfdetr.training.module_model.build_model_from_config", side_effect=lambda *_, **__: _TinyModel())
    mocker.patch(
        "rfdetr.training.module_model.build_criterion_from_config",
        return_value=(_FakeCriterion(), _fake_postprocess),
    )
    mocker.patch("rfdetr.training.module_data.build_dataset", return_value=_FakeDataset(length=20))
    mocker.patch(
        "rfdetr.training._module_optim.get_param_dict", side_effect=lambda args, model: _make_param_dicts(model)
    )


@pytest.mark.usefixtures("tiny_training")
class TestResumeAcrossCompile:
    """Resuming restores the checkpoint's live and EMA weights into a compiled and into a plain model."""

    @pytest.mark.parametrize("resumed_compiled", [False, True])
    @pytest.mark.parametrize("saved_compiled", [False, True])
    def test_live_and_ema_weights_are_restored(
        self, tmp_path: Path, saved_compiled: bool, resumed_compiled: bool
    ) -> None:
        """A run resumed with ``compile`` changed or unchanged starts from both weights ``last.ckpt`` holds."""
        _fit(tmp_path, 1, compiled=saved_compiled)
        saved_live, saved_ema = _saved_weights(torch.load(tmp_path / "last.ckpt", weights_only=False))
        assert len({0.0, saved_live, saved_ema}) == 3, "the live, EMA and freshly built weights must differ"

        resumed = _fit(tmp_path, 2, compiled=resumed_compiled, ckpt_path=tmp_path / "last.ckpt")

        assert (resumed.live, resumed.ema) == (saved_live, saved_ema)

    @pytest.mark.parametrize("resumed_compiled", [False, True])
    def test_unwrapped_live_keys_beside_compiled_ema_keys_are_restored(
        self, tmp_path: Path, resumed_compiled: bool
    ) -> None:
        """The best ``.pth`` files of a compiled run hold plain live keys and compiled EMA keys; both must load."""
        _fit(tmp_path, 1, compiled=True, ema_scores=(0.5,))
        best_path = tmp_path / "checkpoint_best_ema.pth"
        checkpoint = torch.load(best_path, weights_only=False)
        average_state = checkpoint["callbacks"][RFDETREMACallback().state_key]["average_model_state_dict"]
        assert "model.dummy" in checkpoint["state_dict"]
        assert "module.model._orig_mod.dummy" in average_state
        saved_updates = average_state["n_averaged"].item()
        assert saved_updates > 0

        resumed = _fit(tmp_path, 3, compiled=resumed_compiled, ckpt_path=best_path)

        assert (resumed.live, resumed.ema) == _saved_weights(checkpoint)
        assert resumed.ema_updates == saved_updates

    @pytest.mark.filterwarnings("error:Legacy EMA checkpoint loaded with non-exact key match")
    @pytest.mark.parametrize("resumed_compiled", [False, True])
    def test_converted_legacy_ema_weights_are_restored(self, tmp_path: Path, resumed_compiled: bool) -> None:
        """The EMA weights of a converted legacy checkpoint, stored under bare names, reach the averaged model."""
        _fit(tmp_path, 1, compiled=False)
        checkpoint = torch.load(tmp_path / "last.ckpt", weights_only=False)
        checkpoint["callbacks"] = {}
        checkpoint["legacy_ema_state_dict"] = {"dummy": torch.tensor([7.0])}
        torch.save(checkpoint, tmp_path / "converted.ckpt")

        resumed = _fit(tmp_path, 2, compiled=resumed_compiled, ckpt_path=tmp_path / "converted.ckpt")

        assert resumed.ema == 7.0


@pytest.mark.usefixtures("tiny_training")
class TestBestEmaCheckpointAcrossCompile:
    """The best EMA files hold plain model keys, and fit end loads them, whether or not the model is compiled."""

    @pytest.mark.parametrize("resumed_compiled", [False, True])
    def test_fit_end_loads_an_improved_best_ema(self, tmp_path: Path, resumed_compiled: bool) -> None:
        """A resumed run whose second epoch scores best ends with the EMA weights of that epoch, not of its last one."""
        _fit(tmp_path, 1, compiled=False, ema_scores=(0.1,))
        first_epoch = torch.load(tmp_path / "checkpoint_best_ema.pth", weights_only=False)["epoch"]

        resumed = _fit(
            tmp_path, 3, compiled=resumed_compiled, ckpt_path=tmp_path / "last.ckpt", ema_scores=(0.1, 0.5, 0.2)
        )

        best, last = (
            torch.load(tmp_path / name, weights_only=False)["model"]["dummy"].item()
            for name in ("checkpoint_best_total.pth", "last_ema.pth")
        )
        assert resumed.final == best != last
        assert torch.load(tmp_path / "checkpoint_best_ema.pth", weights_only=False)["epoch"] == first_epoch + 1

    @pytest.mark.parametrize("resumed_compiled", [False, True])
    def test_fit_end_loads_a_kept_best_ema_with_compiled_keys(self, tmp_path: Path, resumed_compiled: bool) -> None:
        """A best EMA file an earlier compiled run wrote under ``_orig_mod.`` is promoted when no epoch beats it."""
        _fit(tmp_path, 1, compiled=True, ema_scores=(0.5,))
        best_path = tmp_path / "checkpoint_best_ema.pth"
        checkpoint = torch.load(best_path, weights_only=False)
        checkpoint["model"] = {"_orig_mod.dummy": torch.tensor([7.0])}
        torch.save(checkpoint, best_path)

        resumed = _fit(tmp_path, 2, compiled=resumed_compiled, ckpt_path=tmp_path / "last.ckpt", ema_scores=(0.5, 0.1))

        total = torch.load(tmp_path / "checkpoint_best_total.pth", weights_only=False)
        assert (resumed.final, list(total["model"])) == (7.0, ["dummy"])

    def test_compiled_ema_weights_are_stored_once(self, tmp_path: Path) -> None:
        """The model weights and the averaged callback state of ``last_ema.pth`` share storage in a compiled run."""
        _fit(tmp_path, 1, compiled=True, ema_scores=(0.5,))

        checkpoint = torch.load(tmp_path / "last_ema.pth", weights_only=False)

        averaged = next(
            state["average_model_state_dict"]["module.model._orig_mod.dummy"]
            for state in checkpoint["callbacks"].values()
            if "average_model_state_dict" in state
        )
        assert checkpoint["model"]["dummy"].untyped_storage().data_ptr() == averaged.untyped_storage().data_ptr()
