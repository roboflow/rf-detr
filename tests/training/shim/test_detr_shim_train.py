# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for RFDETR.train(): PTL delegation, legacy kwarg absorption, resolution and class-count auto-detection."""

import builtins
import json
import os
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
from pytest_mock import MockerFixture

from rfdetr.config import (
    KeypointTrainConfig,
    RFDETRBaseConfig,
    RFDETRKeypointPreviewConfig,
    RFDETRSmallConfig,
    TrainConfig,
)
from rfdetr.datasets.webdataset.index import ShardIndex, index_name
from rfdetr.detr import RFDETR
from rfdetr.detr import _labels as dataset_labels
from rfdetr.detr._core import logger as detr_logger
from rfdetr.models.postprocess import PostProcess
from rfdetr.training.auto_batch import AutoBatchResult
from tests._markers import _requires_symlink_privilege
from tests.inference.helpers import _DummyRFDETR
from tests.training.shim.helpers import (
    _DATASET_READ_ERRORS,
    _make_rfdetr_self,
    _make_train_config,
    _read_training_config,
)

# ---------------------------------------------------------------------------
# 1. RFDETR.train() PTL delegation
# ---------------------------------------------------------------------------


class TestRFDETRTrainPTL:
    """RFDETR.train() delegates to PTL build_trainer().fit()."""

    def test_build_trainer_called_with_config_and_model_config(self, tmp_path, patch_lit):
        """build_trainer receives (train_config, model_config) in the right order."""
        mock_self = _make_rfdetr_self(tmp_path)
        _mcls, _dmcls, mock_bt = patch_lit
        RFDETR.train(mock_self)

        config = mock_self.get_train_config.return_value
        mock_bt.assert_called_once_with(config, mock_self.model_config, accelerator=None)

    def test_trainer_fit_called_with_module_and_datamodule(self, tmp_path, patch_lit):
        """trainer.fit() is called with (module_instance, datamodule_instance)."""
        mock_self = _make_rfdetr_self(tmp_path)
        mcls, dmcls, mock_bt = patch_lit
        RFDETR.train(mock_self)

        trainer = mock_bt.return_value
        fit_args = trainer.fit.call_args
        assert fit_args[0][0] is mcls.return_value  # module instance
        assert fit_args[0][1] is dmcls.return_value  # datamodule instance

    @pytest.mark.parametrize(
        ("train_overrides", "expected_ckpt_path"),
        [
            pytest.param({}, None, id="resume-unset"),
            pytest.param({"resume": ""}, None, id="resume-empty-string"),
            pytest.param({"resume": "/some/checkpoint.ckpt"}, "/some/checkpoint.ckpt", id="resume-path"),
        ],
    )
    def test_ckpt_path_follows_resume(self, tmp_path, patch_lit, train_overrides, expected_ckpt_path):
        """trainer.fit receives ckpt_path=config.resume, with an unset or empty resume coerced to None."""
        mock_self = _make_rfdetr_self(tmp_path, **train_overrides)
        mcls, dmcls, mock_bt = patch_lit

        RFDETR.train(mock_self)

        mock_bt.return_value.fit.assert_called_once_with(
            mcls.return_value, dmcls.return_value, ckpt_path=expected_ckpt_path
        )

    def test_model_model_synced_back_by_identity(self, tmp_path, patch_lit):
        """self.model.model is reassigned to module.model (identity, not copy)."""
        mock_self = _make_rfdetr_self(tmp_path)
        mcls, _dmcls, mock_bt = patch_lit
        sentinel_nn_module = object()
        mcls.return_value.model = sentinel_nn_module

        RFDETR.train(mock_self)

        assert mock_self.model.model is sentinel_nn_module

    @pytest.mark.usefixtures("patch_lit")
    def test_returns_none(self, tmp_path):
        """RFDETR.train() has no return value."""
        mock_self = _make_rfdetr_self(tmp_path)
        result = RFDETR.train(mock_self)
        assert result is None

    def test_missing_training_extra_raises_install_hint(self, tmp_path, monkeypatch):
        """Missing training dependencies should raise ImportError with extras install hint."""
        mock_self = _make_rfdetr_self(tmp_path)
        real_import = builtins.__import__

        def _mock_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "rfdetr.training":
                raise ModuleNotFoundError("No module named 'pytorch_lightning'", name="pytorch_lightning")
            return real_import(name, globals, locals, fromlist, level)

        monkeypatch.setattr(builtins, "__import__", _mock_import)

        with pytest.raises(ImportError) as exc_info:
            RFDETR.train(mock_self)
        assert "rfdetr[train,loggers]" in str(exc_info.value)
        assert exc_info.value.__cause__ is not None

    @pytest.mark.parametrize(
        "missing_name",
        ["rfdetr.training", "rfdetr.training.auto_batch"],
    )
    def test_internal_training_module_import_error_preserved(self, tmp_path, monkeypatch, missing_name):
        """Missing internal training modules should keep original ModuleNotFoundError."""
        mock_self = _make_rfdetr_self(tmp_path)
        real_import = builtins.__import__

        def _mock_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == missing_name:
                raise ModuleNotFoundError(f"No module named '{missing_name}'", name=missing_name)
            return real_import(name, globals, locals, fromlist, level)

        monkeypatch.setattr(builtins, "__import__", _mock_import)

        with pytest.raises(ModuleNotFoundError) as exc_info:
            RFDETR.train(mock_self)
        assert missing_name in str(exc_info.value)

    @pytest.mark.parametrize(
        ("model_class_names", "datamodule_class_names", "expected"),
        [
            pytest.param(["stale"], ["cat", "dog", "bird"], ["cat", "dog", "bird"], id="datamodule-names-overwrite"),
            pytest.param(["existing_class"], None, ["existing_class"], id="none-keeps-existing"),
            pytest.param(["stale_label"], [], [], id="empty-list-overwrites-stale"),
        ],
    )
    def test_class_names_synced_back_from_datamodule(
        self, tmp_path, patch_lit, model_class_names, datamodule_class_names, expected
    ):
        """self.model.class_names takes the datamodule's names after train(); None is skipped, [] is a real value.

        Regression test for #509: custom class names were not synced back from RFDETRDataModule after training, causing
        predict() to return COCO labels instead of the dataset's class labels. The sync-back guard must not clobber
        existing names when the datamodule has none (None), yet an explicit empty list is a valid value.
        """
        mock_self = _make_rfdetr_self(tmp_path)
        mock_self.model.class_names = model_class_names
        _, dmcls, _ = patch_lit
        dmcls.return_value.class_names = datamodule_class_names

        RFDETR.train(mock_self)

        assert mock_self.model.class_names == expected

    @pytest.mark.usefixtures("patch_lit")
    def test_model_args_synced_from_train_config_after_training(self, tmp_path):
        """self.model.args reflects effective training and model config after train().

        Regression test for #1199: model.model.__dict__['args'] retained the construction-time defaults (lr=0.0001,
        lr_encoder=0.00015) instead of the overrides passed to train(), because ``self.model.args`` was built once at
        model-construction time from a dummy config and never refreshed after ``train()`` completed.
        """
        mock_self = _make_rfdetr_self(tmp_path, lr=5e-5, lr_encoder=1e-4, batch_size=7)
        mock_self.model_config.num_classes = 7
        mock_self.model.args = SimpleNamespace(lr=0.0001, lr_encoder=0.00015, resolution=560)

        RFDETR.train(mock_self)

        assert mock_self.model.args.lr == 5e-5
        assert mock_self.model.args.lr_encoder == 1e-4
        assert mock_self.model.args.batch_size == 7
        assert mock_self.model.args.num_classes == 7
        assert mock_self.model.args.dataset_dir == str(tmp_path / "ds")
        assert mock_self.model.args.output_dir == str(tmp_path / "out")

    @pytest.mark.usefixtures("patch_lit")
    def test_postprocess_keypoint_schema_synced_after_training(self, tmp_path):
        """self.model.postprocess decodes with the keypoint schema the run trained with after train().

        train() aligns ``model_config.num_keypoints_per_class`` to the dataset, while the postprocessor was built at
        construction from the pretrained schema, so predict() raised on the slot count of the retrained head.
        """
        mock_self = _make_rfdetr_self(tmp_path)
        stale = PostProcess(num_keypoints_per_class=[0, 17])
        mock_self.model.postprocess = stale
        mock_self.model_config.num_keypoints_per_class = [3]

        RFDETR.train(mock_self)

        assert mock_self.model.postprocess.num_keypoints_per_class == [3]
        assert stale.num_keypoints_per_class == [0, 17]

    @pytest.mark.parametrize(
        "device",
        ["cpu", "cuda", pytest.param(torch.device("cuda:1"), id="torch-device-cuda-index")],
    )
    @pytest.mark.usefixtures("patch_lit")
    def test_device_kwarg_consumed_without_deprecation_warning(self, tmp_path, device: str | torch.device):
        """Device= (string or torch.device) is consumed without a DeprecationWarning or reaching get_train_config."""
        mock_self = _make_rfdetr_self(tmp_path)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            RFDETR.train(mock_self, device=device)
        assert not any(issubclass(x.category, DeprecationWarning) for x in w)
        mock_self.get_train_config.assert_called_once_with()

    @pytest.mark.parametrize(
        "train_kwargs",
        [
            pytest.param({"skip_best_epochs": 3}, id="skip-best-epochs"),
            pytest.param(
                {"optimizer": "torch.optim.AdamW", "optimizer_kwargs": {"weight_decouple": True}}, id="optimizer-config"
            ),
        ],
    )
    @pytest.mark.usefixtures("patch_lit")
    def test_non_absorbed_kwargs_forwarded_to_get_train_config(self, tmp_path, train_kwargs):
        """Training kwargs that train() does not absorb must reach get_train_config unchanged."""
        mock_self = _make_rfdetr_self(tmp_path)

        RFDETR.train(mock_self, **train_kwargs)

        mock_self.get_train_config.assert_called_once_with(**train_kwargs)

    def test_batch_size_auto_resolved_before_module_and_datamodule_build(self, tmp_path, patch_lit, mocker):
        """batch_size='auto' is resolved to ints before module/datamodule init."""
        mock_self = _make_rfdetr_self(tmp_path, batch_size="auto", grad_accum_steps=99)
        auto_result = AutoBatchResult(
            safe_micro_batch=3,
            recommended_grad_accum_steps=6,
            effective_batch_size=18,
            device_name="Fake GPU",
        )
        mcls, dmcls, _ = patch_lit
        mocker.patch("rfdetr.training.auto_batch._auto_batch_probe_device", return_value=torch.device("cuda", 0))
        mocker.patch("torch.cuda.device")
        mocker.patch("rfdetr.training.auto_batch.resolve_auto_batch_config", return_value=auto_result)
        RFDETR.train(mock_self)

        config = mock_self.get_train_config.return_value
        assert config.batch_size == 3
        assert config.grad_accum_steps == 6
        mcls.assert_called_once_with(mock_self.model_config, config)
        dmcls.assert_called_once_with(mock_self.model_config, config)

    @pytest.mark.parametrize(
        ("train_kwargs", "expected_devices", "expected_probe_index"),
        [
            pytest.param({}, None, 0, id="no-device"),
            pytest.param({"device": "cuda:1"}, [1], 1, id="cuda-1"),
        ],
    )
    @pytest.mark.usefixtures("patch_lit")
    @patch("torch.cuda.device")
    @patch("torch.cuda.device_count", return_value=2)
    @patch("torch.cuda.is_available", return_value=True)
    def test_batch_size_auto_calls_resolver_with_expected_context(
        self,
        _mock_is_available: MagicMock,
        _mock_device_count: MagicMock,
        _mock_device: MagicMock,
        tmp_path,
        mocker,
        monkeypatch,
        train_kwargs: dict[str, str],
        expected_devices: list[int] | None,
        expected_probe_index: int,
    ):
        """Auto-batch resolver receives model context, configs, the GPUs the run trains on and the GPU to probe."""
        monkeypatch.delenv("LOCAL_RANK", raising=False)
        monkeypatch.delenv("SLURM_LOCALID", raising=False)
        mock_self = _make_rfdetr_self(tmp_path, batch_size="auto")
        auto_result = AutoBatchResult(
            safe_micro_batch=2,
            recommended_grad_accum_steps=8,
            effective_batch_size=16,
            device_name="Fake GPU",
        )
        mock_resolve = mocker.patch("rfdetr.training.auto_batch.resolve_auto_batch_config", return_value=auto_result)
        RFDETR.train(mock_self, **train_kwargs)

        config = mock_self.get_train_config.return_value
        mock_resolve.assert_called_once_with(
            model_context=mock_self.model,
            model_config=mock_self.model_config,
            train_config=config,
            devices=expected_devices,
            probe_device=torch.device("cuda", expected_probe_index),
        )


# ---------------------------------------------------------------------------
# 2. RFDETR.train() legacy kwarg absorption
# ---------------------------------------------------------------------------


class TestRFDETRTrainPTLAbsorption:
    """RFDETR.train() absorbs legacy kwargs and routes through PTL build_trainer()."""

    @pytest.mark.parametrize(
        "device, expected_kwargs",
        [
            pytest.param("cpu", {"accelerator": "cpu"}, id="cpu"),
            pytest.param("cuda", {"accelerator": "gpu"}, id="cuda"),
            pytest.param("cuda:1", {"accelerator": "gpu", "devices": [1]}, id="cuda-index"),
            pytest.param(torch.device("cuda:2"), {"accelerator": "gpu", "devices": [2]}, id="torch-device-cuda-index"),
            pytest.param("xla", {"accelerator": "tpu"}, id="xla"),
            pytest.param(torch.device("xla:0"), {"accelerator": "tpu", "devices": [0]}, id="torch-device-xla-index"),
        ],
    )
    def test_device_absorbed_as_accelerator_and_devices_kwargs(
        self, tmp_path, patch_lit, device: str | torch.device, expected_kwargs: dict[str, object]
    ):
        """Device= is absorbed and forwarded to build_trainer as accelerator= (and devices= when indexed).

        Accepts a string or torch.device, with or without an index. No other kwargs may reach build_trainer, since
        assert_called_once_with is exact on kwargs.
        """
        mock_self = _make_rfdetr_self(tmp_path)
        _mcls, _dmcls, mock_bt = patch_lit
        RFDETR.train(mock_self, device=device)
        config = mock_self.get_train_config.return_value
        mock_bt.assert_called_once_with(config, mock_self.model_config, **expected_kwargs)

    @pytest.mark.usefixtures("patch_lit")
    def test_invalid_device_raises_value_error(self, tmp_path):
        """Invalid device strings raise a ValueError with the train() device hint."""
        mock_self = _make_rfdetr_self(tmp_path)
        with pytest.raises(ValueError) as exc_info:
            RFDETR.train(mock_self, device="notadevice")

        assert "Invalid device specifier for train(): 'notadevice'" in str(exc_info.value)

    def test_device_unmapped_valid_type_warns_and_falls_back_to_auto_detection(self, tmp_path, patch_lit):
        """Valid but unmapped torch device types warn and use PTL auto-detection."""
        mock_self = _make_rfdetr_self(tmp_path)
        _mcls, _dmcls, mock_bt = patch_lit
        with pytest.warns(UserWarning) as record:
            RFDETR.train(mock_self, device="meta")
        assert any("auto-detection" in str(warning.message) for warning in record)
        config = mock_self.get_train_config.return_value
        mock_bt.assert_called_once_with(config, mock_self.model_config, accelerator=None)
        assert "devices" not in mock_bt.call_args.kwargs

    @pytest.mark.usefixtures("patch_lit")
    def test_empty_callbacks_accepted(self, tmp_path):
        """Callbacks={} is accepted without error."""
        mock_self = _make_rfdetr_self(tmp_path)
        RFDETR.train(mock_self, callbacks={})  # must not raise

    def test_shifted_class_names_raise_before_fit(self, tmp_path: Path, patch_lit: tuple[Any, ...]) -> None:
        """A class_names read from every category of a Roboflow export stops the run before it leaves any trace.

        The datamodule's ``setup("fit")`` hook rejects the same list, but PTL's ``_call_setup_hook`` starts each
        configured logger's experiment before calling that hook, so waiting for it leaves an orphan crashed wandb/MLflow
        run behind — and the start-of-run ``training_config.json`` has already recorded the list.
        """
        annotations = tmp_path / "ds" / "train"
        annotations.mkdir(parents=True)
        (annotations / "_annotations.coco.json").write_text(
            json.dumps(
                {
                    "categories": [
                        {"id": 1, "name": "animals", "supercategory": "none"},
                        {"id": 2, "name": "cat", "supercategory": "animals"},
                        {"id": 3, "name": "dog", "supercategory": "animals"},
                    ],
                    "annotations": [{"category_id": 2}, {"category_id": 3}],
                }
            ),
            encoding="utf-8",
        )
        mock_self = _make_rfdetr_self(tmp_path, dataset_file="roboflow", class_names=["animals", "cat", "dog"])
        _mcls, _dmcls, mock_bt = patch_lit

        with pytest.raises(ValueError) as exc_info:
            RFDETR.train(mock_self)
        assert "'animals'" in str(exc_info.value)

        mock_bt.return_value.fit.assert_not_called()
        assert not (Path(mock_self.get_train_config().output_dir) / "training_config.json").exists()

    @pytest.fixture
    def mock_saver_cls(self, mocker) -> MagicMock:
        """Replace ``DatasetGridSaver`` with a mock class and return it."""
        return mocker.patch("rfdetr.datasets.save_grids.DatasetGridSaver", MagicMock(name="DatasetGridSaver"))

    def test_save_dataset_grids_true_calls_grid_saver(self, tmp_path, patch_lit, mock_saver_cls):
        """save_dataset_grids=True triggers DatasetGridSaver.save_grid() for train and val."""
        mock_self = _make_rfdetr_self(tmp_path, save_dataset_grids=True)
        _mcls, _dmcls, _mock_bt = patch_lit
        RFDETR.train(mock_self)

        # DatasetGridSaver must be constructed twice (train + val) and save_grid called on each
        assert mock_saver_cls.call_count == 2
        assert mock_saver_cls.return_value.save_grid.call_count == 2

        # setup("fit") must be called on the datamodule before training
        dm_instance = _dmcls.return_value
        dm_instance.setup.assert_called_with("fit")

    @pytest.mark.usefixtures("patch_lit")
    def test_save_dataset_grids_false_skips_grid_saver(self, tmp_path, mock_saver_cls):
        """save_dataset_grids=False (default) must not call DatasetGridSaver at all."""
        mock_self = _make_rfdetr_self(tmp_path)  # default save_dataset_grids=False
        RFDETR.train(mock_self)

        mock_saver_cls.assert_not_called()

    def test_save_dataset_grids_uses_output_dir_subdir(self, tmp_path, patch_lit, mock_saver_cls):
        """Grid images are saved to <output_dir>/dataset_grids."""
        mock_self = _make_rfdetr_self(tmp_path, save_dataset_grids=True)
        config = mock_self.get_train_config.return_value
        _mcls, _dmcls, _mock_bt = patch_lit
        RFDETR.train(mock_self)

        expected_output_dir = Path(config.output_dir) / "dataset_grids"
        called_dirs = [call.args[1] for call in mock_saver_cls.call_args_list]
        assert all(d == expected_output_dir for d in called_dirs)

    def test_save_dataset_grids_skipped_off_rank_zero(
        self, tmp_path: Path, patch_lit: tuple[Any, ...], mock_saver_cls: MagicMock, mocker: MockerFixture
    ) -> None:
        """The grid write shares the launcher guard, so a non-zero rank renders nothing."""
        mock_self = _make_rfdetr_self(tmp_path, save_dataset_grids=True)
        _mcls, _dmcls, _mock_bt = patch_lit
        mocker.patch("rfdetr.detr._core._is_launcher_main_process", return_value=False)

        RFDETR.train(mock_self)

        mock_saver_cls.assert_not_called()

    def test_dataset_setup_failure_aborts_instead_of_becoming_a_grid_warning(
        self, tmp_path: Path, patch_lit: tuple[Any, ...], mock_saver_cls: MagicMock
    ) -> None:
        """A ``setup("fit")`` failure propagates as itself rather than as a failed grid render.

        Building the datasets is fatal to ``trainer.fit()`` regardless, so catching it here used to report the real
        cause — an unusable dataset, or a rejected ``class_names`` — as "failed to save dataset grids", then let
        ``fit()`` raise the same thing again.
        """
        mock_self = _make_rfdetr_self(tmp_path, save_dataset_grids=True)
        _mcls, _dmcls, mock_bt = patch_lit
        _dmcls.return_value.setup.side_effect = ValueError("dataset is unusable")

        with pytest.raises(ValueError) as exc_info:
            RFDETR.train(mock_self)
        assert "dataset is unusable" in str(exc_info.value)

        mock_bt.return_value.fit.assert_not_called()

    def test_save_dataset_grids_failure_does_not_abort_training(self, tmp_path, patch_lit, mock_saver_cls):
        """A save_grid() failure must not abort training — trainer.fit() must still be called."""
        mock_self = _make_rfdetr_self(tmp_path, save_dataset_grids=True)
        _mcls, _dmcls, mock_bt = patch_lit
        mock_saver_cls.return_value.save_grid.side_effect = OSError("disk full")
        # Must not raise even though save_grid() fails
        RFDETR.train(mock_self)

        # Training must proceed regardless of the grid-save failure
        mock_bt.return_value.fit.assert_called_once()


# ---------------------------------------------------------------------------
# 2b. resolution= kwarg handling
# ---------------------------------------------------------------------------


class TestResolutionKwarg:
    """RFDETR.train(resolution=...) applies, validates, and syncs the resolution override."""

    @pytest.mark.usefixtures("patch_lit")
    def test_updates_model_config_resolution(self, tmp_path):
        """Resolution kwarg is applied to model_config.resolution before training."""
        mock_self = _make_rfdetr_self(tmp_path)
        block_size = mock_self.model_config.patch_size * mock_self.model_config.num_windows
        valid_resolution = block_size * 11  # guaranteed divisible and different from default
        RFDETR.train(mock_self, resolution=valid_resolution)
        assert mock_self.model_config.resolution == valid_resolution

    @pytest.mark.usefixtures("patch_lit")
    def test_does_not_implicitly_update_positional_encoding_size(self, tmp_path):
        """Pretrained-specific PE (RFDETRBase DINOv2=37) is preserved when resolution is overridden."""
        mock_self = _make_rfdetr_self(tmp_path)
        # RFDETRBaseConfig: PE=37 (DINOv2 native 518//14), resolution=560, patch_size=14.
        # PE != resolution // patch_size, so the smart PE guard leaves PE unchanged.
        original_pe = mock_self.model_config.positional_encoding_size
        block_size = mock_self.model_config.patch_size * mock_self.model_config.num_windows
        valid_override_resolution = block_size * 11  # different from default 560
        RFDETR.train(mock_self, resolution=valid_override_resolution)
        assert mock_self.model_config.positional_encoding_size == original_pe

    @pytest.mark.usefixtures("patch_lit")
    def test_updates_positional_encoding_size_for_formula_derived_config(self, tmp_path):
        """For configs where PE == resolution // patch_size, resolution override updates PE."""
        # RFDETRSmallConfig: patch_size=16, num_windows=2, resolution=512, PE=32=512//16.
        mock_self = _make_rfdetr_self(tmp_path)
        mock_self.model_config = RFDETRSmallConfig(pretrain_weights=None, num_classes=3, device="cpu")
        block_size = mock_self.model_config.patch_size * mock_self.model_config.num_windows
        new_resolution = block_size * 21  # 672 for Small — valid and different from default 512
        expected_pe = new_resolution // mock_self.model_config.patch_size
        RFDETR.train(mock_self, resolution=new_resolution)
        assert mock_self.model_config.positional_encoding_size == expected_pe

        next_resolution = new_resolution + block_size
        mock_self.model_config.resolution = next_resolution
        assert mock_self.model_config.positional_encoding_size == next_resolution // mock_self.model_config.patch_size

    @pytest.mark.usefixtures("patch_lit")
    def test_does_not_reach_get_train_config(self, tmp_path):
        """Resolution kwarg is popped before get_train_config is called."""
        mock_self = _make_rfdetr_self(tmp_path)
        block_size = mock_self.model_config.patch_size * mock_self.model_config.num_windows
        RFDETR.train(mock_self, resolution=block_size * 10)
        assert "resolution" not in mock_self.get_train_config.call_args.kwargs

    @pytest.mark.usefixtures("patch_lit")
    def test_indivisible_raises_value_error(self, tmp_path):
        """Resolution not divisible by patch_size * num_windows raises ValueError."""
        mock_self = _make_rfdetr_self(tmp_path)
        block_size = mock_self.model_config.patch_size * mock_self.model_config.num_windows
        indivisible = block_size * 10 + 1  # guaranteed not divisible by block_size
        with pytest.raises(ValueError) as exc_info:
            RFDETR.train(mock_self, resolution=indivisible)
        assert f"resolution={indivisible}" in str(exc_info.value)

    @pytest.mark.usefixtures("patch_lit")
    def test_none_leaves_model_config_unchanged(self, tmp_path):
        """Omitting resolution leaves model_config.resolution unchanged."""
        mock_self = _make_rfdetr_self(tmp_path)
        original_resolution = mock_self.model_config.resolution
        RFDETR.train(mock_self)
        assert mock_self.model_config.resolution == original_resolution

    @pytest.mark.parametrize(
        "bad_resolution",
        [0, -56, True, False, 1.5, 560.0, "560"],
    )
    @pytest.mark.usefixtures("patch_lit")
    def test_invalid_type_or_value_raises_value_error(self, tmp_path, bad_resolution):
        """Non-positive, bool, or non-integer resolution raises ValueError before divisibility check."""
        mock_self = _make_rfdetr_self(tmp_path)
        with pytest.raises(ValueError) as exc_info:
            RFDETR.train(mock_self, resolution=bad_resolution)
        assert "resolution must be a positive integer" in str(exc_info.value)

    @pytest.mark.usefixtures("patch_lit")
    def test_syncs_model_resolution_attribute(self, tmp_path):
        """Resolution kwarg sets model.resolution so predict()/export() see the new resolution.

        Regression test for #952 — keeps the cached inference/export context in sync after a resolution override in
        train().
        """
        mock_self = _make_rfdetr_self(tmp_path)
        block_size = mock_self.model_config.patch_size * mock_self.model_config.num_windows
        new_resolution = block_size * 11
        RFDETR.train(mock_self, resolution=new_resolution)
        assert mock_self.model.resolution == new_resolution

    @pytest.mark.usefixtures("patch_lit")
    def test_syncs_model_args_resolution_and_pe(self, tmp_path):
        """Resolution kwarg updates model.args.resolution and model.args.positional_encoding_size.

        For formula-derived configs (PE == resolution // patch_size), both fields in model.args must be kept consistent
        with model_config so export/deployment pipelines use the correct values.  Regression test for #952.
        """
        mock_self = _make_rfdetr_self(tmp_path)
        # RFDETRSmallConfig: formula-derived PE (512 // 16 == 32), so PE updates with resolution.
        mock_self.model_config = RFDETRSmallConfig(pretrain_weights=None, num_classes=3, device="cpu")
        block_size = mock_self.model_config.patch_size * mock_self.model_config.num_windows
        new_resolution = block_size * 21  # 672 for Small — valid, different from default 512
        expected_pe = new_resolution // mock_self.model_config.patch_size
        RFDETR.train(mock_self, resolution=new_resolution)
        assert mock_self.model.args.resolution == new_resolution
        assert mock_self.model.args.positional_encoding_size == expected_pe

    def test_restores_resolution_after_failed_fit(
        self, tmp_path: Path, patch_lit: tuple[MagicMock, MagicMock, MagicMock], mocker: MockerFixture
    ) -> None:
        """A failed fit restores the original resolution and positional encoding metadata."""
        mock_self = _make_rfdetr_self(tmp_path)
        # Use a formula-derived grid so the override changes the positional encoding size too.
        mock_self.model_config = RFDETRSmallConfig(pretrain_weights=None, num_classes=3, device="cpu")
        block_size = mock_self.model_config.patch_size * mock_self.model_config.num_windows
        valid_resolution = block_size * 11
        original_resolution = mock_self.model_config.resolution
        original_pe = mock_self.model_config.positional_encoding_size
        mock_self.model.resolution = original_resolution
        mock_self.model.args = SimpleNamespace(resolution=original_resolution, positional_encoding_size=original_pe)
        _, _, mock_bt = patch_lit
        error = RuntimeError("boom")
        mock_bt.return_value.fit = mocker.Mock(side_effect=error)

        with pytest.raises(RuntimeError, match="boom") as exc_info:
            RFDETR.train(mock_self, resolution=valid_resolution)

        assert exc_info.value is error
        assert mock_self.model_config.resolution == original_resolution
        assert mock_self.model_config.positional_encoding_size == original_pe
        assert mock_self.model.resolution == original_resolution
        assert mock_self.model.args.resolution == original_resolution
        assert mock_self.model.args.positional_encoding_size == original_pe

    def test_failed_fit_preserves_grid_provenance(
        self, tmp_path: Path, patch_lit: tuple[MagicMock, MagicMock, MagicMock], mocker: MockerFixture
    ) -> None:
        """A failed fit leaves a derived grid responsive to later resolution changes."""
        detector = _make_rfdetr_self(tmp_path)
        detector.model_config = RFDETRSmallConfig(pretrain_weights=None, num_classes=3, device="cpu", resolution=512)
        _, _, mock_trainer = patch_lit
        mock_trainer.return_value.fit = mocker.Mock(side_effect=RuntimeError("fit failed"))

        with pytest.raises(RuntimeError, match="fit failed"):
            RFDETR.train(detector, resolution=640)

        detector.model_config.resolution = 672
        assert detector.model_config.positional_encoding_size == 42

    @pytest.mark.usefixtures("patch_lit")
    def test_assigned_resolution_becomes_the_default_shape(self, tmp_path: Path) -> None:
        """Weights trained at a resolution assigned to ``model_config`` predict at it, as with ``resolution=``."""
        detector = _make_rfdetr_self(tmp_path)
        detector.model_config = RFDETRSmallConfig(pretrain_weights=None, num_classes=3, device="cpu")
        detector.model.resolution = 512
        detector.model_config.resolution = (512, 672)

        RFDETR.train(detector)

        assert detector.model.resolution == (512, 672)
        assert detector.model.args.resolution == (512, 672)
        assert detector.model.args.positional_encoding_size == (32, 42)

    def test_failed_fit_keeps_the_default_shape_of_the_live_weights(
        self, tmp_path: Path, patch_lit: tuple[MagicMock, MagicMock, MagicMock], mocker: MockerFixture
    ) -> None:
        """When a fit at an assigned resolution fails, the untouched live weights keep their own default shape."""
        detector = _make_rfdetr_self(tmp_path)
        detector.model_config = RFDETRSmallConfig(pretrain_weights=None, num_classes=3, device="cpu")
        detector.model.resolution = 512
        detector.model_config.resolution = (512, 672)
        _, _, mock_trainer = patch_lit
        mock_trainer.return_value.fit = mocker.Mock(side_effect=RuntimeError("fit failed"))

        with pytest.raises(RuntimeError, match="fit failed"):
            RFDETR.train(detector)

        assert detector.model.resolution == 512

    @pytest.mark.usefixtures("patch_lit")
    def test_keeps_new_resolution_when_failure_follows_weight_sync(self, tmp_path: Path, mocker: MockerFixture) -> None:
        """An error after the trained weights replace the live model leaves the metadata that matches those weights."""
        mock_self = _make_rfdetr_self(tmp_path)
        mock_self.model_config = RFDETRSmallConfig(pretrain_weights=None, num_classes=3, device="cpu")
        original_weights = mock_self.model.model
        mocker.patch("rfdetr.detr._core.PostProcess", side_effect=RuntimeError("after sync"))

        with pytest.raises(RuntimeError, match="after sync"):
            RFDETR.train(mock_self, resolution=(512, 672))

        assert mock_self.model.model is not original_weights
        assert mock_self.model_config.resolution == (512, 672)
        assert mock_self.model_config.positional_encoding_size == (32, 42)
        assert mock_self.model.resolution == (512, 672)

    @pytest.mark.parametrize(
        "bad_resolution",
        [
            pytest.param((560, 560, 3), id="three-values"),
            pytest.param((560,), id="one-value"),
            pytest.param((560, 0), id="zero-side"),
            pytest.param((560.0, 560), id="float-side"),
            pytest.param((True, 560), id="bool-side"),
            pytest.param([560, -56], id="list-negative-side"),
        ],
    )
    @pytest.mark.usefixtures("patch_lit")
    def test_invalid_pair_raises_value_error(self, tmp_path, bad_resolution):
        """A pair must hold exactly two positive integers."""
        mock_self = _make_rfdetr_self(tmp_path)
        with pytest.raises(ValueError, match="resolution must be a positive integer or a"):
            RFDETR.train(mock_self, resolution=bad_resolution)

    @pytest.mark.parametrize(
        "resolution", [pytest.param((512, 672), id="tuple-landscape"), pytest.param([672, 512], id="list-portrait")]
    )
    @pytest.mark.usefixtures("patch_lit")
    def test_pair_updates_resolution_and_positional_encoding_size(self, tmp_path, resolution):
        """A ``(height, width)`` override reaches the config, the model context and its args as pairs."""
        # RFDETRSmallConfig: patch_size=16, num_windows=2, formula-derived PE.
        mock_self = _make_rfdetr_self(tmp_path)
        mock_self.model_config = RFDETRSmallConfig(pretrain_weights=None, num_classes=3, device="cpu")
        height, width = resolution

        RFDETR.train(mock_self, resolution=resolution)

        assert mock_self.model_config.resolution == (height, width)
        assert mock_self.model_config.positional_encoding_size == (height // 16, width // 16)
        assert mock_self.model.resolution == (height, width)
        assert mock_self.model.args.resolution == (height, width)
        assert mock_self.model.args.positional_encoding_size == (height // 16, width // 16)

    @pytest.mark.usefixtures("patch_lit")
    def test_square_pair_keeps_int_resolution_and_positional_encoding_size(self, tmp_path: Path) -> None:
        """A pair with equal sides stores the resolution and grid as side lengths."""
        mock_self = _make_rfdetr_self(tmp_path)
        mock_self.model_config = RFDETRSmallConfig(pretrain_weights=None, num_classes=3, device="cpu")

        RFDETR.train(mock_self, resolution=(672, 672))

        assert mock_self.model_config.resolution == 672
        assert mock_self.model.resolution == 672
        assert mock_self.model.args.resolution == 672
        assert mock_self.model_config.positional_encoding_size == 42

    @pytest.mark.usefixtures("patch_lit")
    def test_pair_from_a_non_square_config_goes_back_to_square(self, tmp_path):
        """An ``int`` override of a non-square model gives a square grid again."""
        mock_self = _make_rfdetr_self(tmp_path)
        mock_self.model_config = RFDETRSmallConfig(
            pretrain_weights=None, num_classes=3, device="cpu", resolution=(512, 672)
        )

        RFDETR.train(mock_self, resolution=640)

        assert mock_self.model_config.resolution == 640
        assert mock_self.model_config.positional_encoding_size == 40

    @pytest.mark.parametrize(
        "resolution",
        [pytest.param((512, 680), id="width-indivisible"), pytest.param((520, 672), id="height-indivisible")],
    )
    @pytest.mark.usefixtures("patch_lit")
    def test_pair_indivisible_on_either_side_raises_value_error(self, tmp_path, resolution):
        """Each side of a pair must be divisible by patch_size * num_windows."""
        mock_self = _make_rfdetr_self(tmp_path)
        mock_self.model_config = RFDETRSmallConfig(pretrain_weights=None, num_classes=3, device="cpu")
        with pytest.raises(ValueError, match="is not divisible by"):
            RFDETR.train(mock_self, resolution=resolution)


# ---------------------------------------------------------------------------
# TestRFDETRTrainNumClassesAutoDetect
# ---------------------------------------------------------------------------


class TestRFDETRTrainNumClassesAutoDetect:
    """RFDETR.train() auto-detects num_classes from the training dataset.

    When the user did not explicitly override ``num_classes`` (or passed the class-config default), the model's
    ``num_classes`` is automatically aligned to the dataset's class count before ``RFDETRModelModule`` is constructed.

    When the user *did* explicitly set a non-default ``num_classes`` that differs from the dataset, the configured value
    is preserved and a warning is logged.

    Dataset detection is best-effort: if ``_load_classes`` raises any of the expected exceptions (``FileNotFoundError``,
    ``ValueError``, ``KeyError``, ``OSError``), training proceeds unaffected without raising.
    """

    _FOUR_CLASS_NAMES = ["ball", "goalkeeper", "referee", "player"]

    @pytest.fixture
    def mock_self(self, tmp_path):
        """Return a RFDETR-like mock for num_classes auto-detect tests."""
        mock = MagicMock()
        mock.model_config = RFDETRBaseConfig(pretrain_weights=None, device="cpu")
        mock.model = MagicMock()
        mock.get_train_config.return_value = _make_train_config(tmp_path)
        # Bind the real instance method so train()'s self._align_num_classes_from_dataset
        # call exercises actual logic rather than a no-op MagicMock.
        mock._align_num_classes_from_dataset = lambda *args: RFDETR._align_num_classes_from_dataset(mock, *args)
        return mock

    def _write_coco_categories(
        self, dataset_dir: Path, categories: list[dict[str, Any]], annotated_ids: list[int] | None = None
    ) -> None:
        """Write a minimal COCO annotation file with provided categories and one annotation per annotated id."""
        (dataset_dir / "train").mkdir(parents=True, exist_ok=True)
        annotations = [
            {"id": index, "image_id": 1, "category_id": category_id, "bbox": [0, 0, 4, 4], "area": 16, "iscrowd": 0}
            for index, category_id in enumerate(annotated_ids or [])
        ]
        # Annotations reference image_id 1, so a matching "images" entry keeps the fixture COCO-consistent whenever
        # any annotation is written.
        images = [{"id": 1, "file_name": "0.jpg", "width": 10, "height": 10}] if annotated_ids else []
        with (dataset_dir / "train" / "_annotations.coco.json").open("w", encoding="utf-8") as f:
            json.dump({"images": images, "annotations": annotations, "categories": categories}, f)

    def _write_roboflow_keypoint_categories(self, dataset_dir: Path, keypoint_count: int) -> None:
        """Write a minimal Roboflow COCO keypoint annotation file."""
        keypoint_names = [f"kp_{idx}" for idx in range(keypoint_count)]
        self._write_coco_categories(
            dataset_dir,
            categories=[
                {
                    "id": 0,
                    "name": "person",
                    "supercategory": "none",
                    "keypoints": keypoint_names,
                    "skeleton": [],
                }
            ],
        )

    @pytest.mark.usefixtures("patch_lit")
    def test_auto_adjusts_num_classes_when_not_overridden(self, mock_self, mocker: MockerFixture):
        """When user did not set num_classes, auto-adjust to the dataset class count.

        Scenario: model built without explicit num_classes → default=90.
        Dataset has 4 classes.  Expected: model_config.num_classes becomes 4.
        """
        assert "num_classes" not in mock_self.model_config.model_fields_set

        mocker.patch.object(RFDETR, "_load_classes", return_value=self._FOUR_CLASS_NAMES)
        RFDETR.train(mock_self)

        assert mock_self.model_config.num_classes == 4

    @pytest.mark.usefixtures("patch_lit")
    def test_coco_auto_detect_skips_unannotated_grouping_category(self, mock_self, mocker: MockerFixture):
        """COCO class-count detection must follow the same category basis as ``cat2label``.

        Roboflow COCO exports prepend a grouping category that owns no annotations; it consumes no label index, so it
        must not inflate the detected class count either.
        """
        dataset_dir = Path(mock_self.get_train_config.return_value.dataset_dir)
        self._write_coco_categories(
            dataset_dir,
            categories=[
                {"id": 1, "name": "animal", "supercategory": "none"},
                {"id": 2, "name": "dog", "supercategory": "animal"},
                {"id": 3, "name": "cat", "supercategory": "animal"},
            ],
            annotated_ids=[2, 3],
        )

        mocker.patch.object(RFDETR, "_load_classes", return_value=["dog", "cat"])
        RFDETR.train(mock_self)

        assert mock_self.model_config.num_classes == 2

    @pytest.mark.usefixtures("patch_lit")
    def test_coco_auto_detect_counts_annotated_parent_category(self, mock_self, mocker: MockerFixture):
        """A parent category that owns annotations keeps its label index, so it is counted."""
        dataset_dir = Path(mock_self.get_train_config.return_value.dataset_dir)
        self._write_coco_categories(
            dataset_dir,
            categories=[
                {"id": 1, "name": "animal", "supercategory": "none"},
                {"id": 2, "name": "dog", "supercategory": "animal"},
                {"id": 3, "name": "cat", "supercategory": "animal"},
            ],
            annotated_ids=[1, 2, 3],
        )

        mocker.patch.object(RFDETR, "_load_classes", return_value=["animal", "dog", "cat"])
        RFDETR.train(mock_self)

        assert mock_self.model_config.num_classes == 3

    @pytest.mark.usefixtures("patch_lit")
    def test_keypoint_coco_auto_detect_uses_active_first_schema_slots(self, mock_self):
        """Keypoint COCO class-count detection should count active-first RF-DETR schema slots."""
        mock_self.model_config = RFDETRKeypointPreviewConfig(pretrain_weights=None, device="cpu")
        dataset_dir = Path(mock_self.get_train_config.return_value.dataset_dir)
        self._write_coco_categories(
            dataset_dir,
            categories=[
                {
                    "id": 0,
                    "name": "person",
                    "keypoints": ["nose", "left_eye"],
                    "skeleton": [],
                },
            ],
        )

        RFDETR.train(mock_self)

        assert mock_self.model_config.num_classes == 1
        assert mock_self.model.args.num_classes == 1

    @pytest.mark.usefixtures("patch_lit")
    def test_preserves_explicit_default_num_classes_when_dataset_differs(
        self, caplog, mock_self, monkeypatch, mocker: MockerFixture
    ):
        """An explicitly-passed num_classes is preserved even when it equals the default.

        Scenario: user passes num_classes=90 (the ModelConfig default) explicitly.  Dataset has
        4 classes.  Expected: model_config.num_classes stays at 90 and a warning is logged —
        identical to the non-default case below, so an explicit setting always wins regardless of
        whether it happens to equal the class default.
        """
        default_nc = RFDETRBaseConfig.model_fields["num_classes"].default
        mc = RFDETRBaseConfig(pretrain_weights=None, device="cpu", num_classes=default_nc)
        mock_self.model_config = mc
        # num_classes equals the class default but was set explicitly.
        assert "num_classes" in mock_self.model_config.model_fields_set
        dataset_dir = mock_self.get_train_config.return_value.dataset_dir

        mocker.patch.object(RFDETR, "_load_classes", return_value=self._FOUR_CLASS_NAMES)
        monkeypatch.setattr(detr_logger, "propagate", True)
        with caplog.at_level("WARNING", logger="rf-detr"):
            RFDETR.train(mock_self)

        assert mock_self.model_config.num_classes == default_nc
        expected_fragment = (
            f"Dataset '{dataset_dir}' has 4 classes but model was initialized with num_classes={default_nc}"
        )
        assert any(record.levelname == "WARNING" and expected_fragment in record.message for record in caplog.records)

    @pytest.mark.usefixtures("patch_lit")
    def test_preserves_explicit_non_default_num_classes_when_dataset_differs(
        self, tmp_path, caplog, mock_self, monkeypatch, mocker: MockerFixture
    ):
        """When user explicitly set a non-default num_classes, it is preserved.

        Scenario: user passes num_classes=10 (non-default).  Dataset has 4 classes.
        Expected: model_config.num_classes stays at 10.
        """
        mc = RFDETRBaseConfig(pretrain_weights=None, device="cpu", num_classes=10)
        mock_self.model_config = mc
        dataset_dir = mock_self.get_train_config.return_value.dataset_dir

        mocker.patch.object(RFDETR, "_load_classes", return_value=self._FOUR_CLASS_NAMES)
        monkeypatch.setattr(detr_logger, "propagate", True)
        with caplog.at_level("WARNING", logger="rf-detr"):
            RFDETR.train(mock_self)

        assert mock_self.model_config.num_classes == 10
        expected_fragment = f"Dataset '{dataset_dir}' has 4 classes but model was initialized with num_classes=10"
        assert any(record.levelname == "WARNING" and expected_fragment in record.message for record in caplog.records)

    @pytest.mark.usefixtures("patch_lit")
    def test_auto_adjust_syncs_model_args_num_classes(self, mock_self, mocker: MockerFixture):
        """When auto-adjusting, keep ModelContext args.num_classes in sync."""
        mock_self.model.args = SimpleNamespace(num_classes=90)

        mocker.patch.object(RFDETR, "_load_classes", return_value=self._FOUR_CLASS_NAMES)
        RFDETR.train(mock_self)

        assert mock_self.model_config.num_classes == 4
        assert mock_self.model.args.num_classes == 4

    @pytest.mark.usefixtures("patch_lit")
    def test_keypoint_schema_inferred_when_not_explicitly_overridden(self, mock_self):
        """Roboflow keypoint metadata should populate model_config.num_keypoints_per_class."""
        mock_self.model_config = RFDETRKeypointPreviewConfig(pretrain_weights=None, device="cpu")
        mock_self.model.args = SimpleNamespace(num_classes=90, num_keypoints_per_class=[17])
        mock_self._align_keypoint_schema_from_dataset = lambda config: RFDETR._align_keypoint_schema_from_dataset(
            mock_self, config
        )
        dataset_dir = Path(mock_self.get_train_config.return_value.dataset_dir)
        self._write_roboflow_keypoint_categories(dataset_dir, keypoint_count=25)

        RFDETR.train(mock_self)

        assert mock_self.model_config.num_keypoints_per_class == [25]
        assert mock_self.model.args.num_keypoints_per_class == [25]
        assert mock_self.model_config.num_classes == 1

    @pytest.mark.usefixtures("patch_lit")
    def test_keypoint_schema_replaced_in_place_is_read_again(self, mock_self: MagicMock) -> None:
        """A second train() on a path whose pose export was replaced takes the keypoint count of the new one."""
        mock_self.model_config = RFDETRKeypointPreviewConfig(pretrain_weights=None, device="cpu")
        mock_self.model.args = SimpleNamespace(num_classes=90, num_keypoints_per_class=[17])
        mock_self._align_keypoint_schema_from_dataset = lambda config: RFDETR._align_keypoint_schema_from_dataset(
            mock_self, config
        )
        mock_self._keypoint_schema_cache = {}
        dataset_dir = Path(mock_self.get_train_config.return_value.dataset_dir)
        for keypoint_count in (25, 12):
            self._write_roboflow_keypoint_categories(dataset_dir, keypoint_count=keypoint_count)
            RFDETR.train(mock_self)

        assert mock_self.model_config.num_keypoints_per_class == [12]

    @pytest.mark.usefixtures("patch_lit")
    @pytest.mark.parametrize(
        ("update", "expected"),
        [
            pytest.param({}, ([17], 1), id="inferred-schema-follows-dataset"),
            pytest.param({"num_keypoints_per_class": [0, 17]}, ([0, 17], 2), id="copied-in-schema-is-kept"),
        ],
    )
    def test_repeat_keypoint_fit_updates_inferred_class_slots(
        self, mock_self: MagicMock, update: dict[str, list[int]], expected: tuple[list[int], int]
    ) -> None:
        """A new pose export drops an inferred inactive class, but not one given to ``model_copy``."""
        mock_self.model_config = RFDETRKeypointPreviewConfig(pretrain_weights=None, device="cpu")
        mock_self.model.args = SimpleNamespace(num_classes=90, num_keypoints_per_class=[17])
        mock_self._align_keypoint_schema_from_dataset = lambda config: RFDETR._align_keypoint_schema_from_dataset(
            mock_self, config
        )
        dataset_dir = Path(mock_self.get_train_config.return_value.dataset_dir)
        self._write_roboflow_keypoint_categories(dataset_dir, keypoint_count=17)
        annotation_path = dataset_dir / "train" / "_annotations.coco.json"
        person_only = json.loads(annotation_path.read_text(encoding="utf-8"))
        person_only["categories"][0]["id"] = 1
        with_inactive = {**person_only, "categories": [{"id": 0, "name": "equipment"}, *person_only["categories"]]}
        annotation_path.write_text(json.dumps(with_inactive), encoding="utf-8")
        RFDETR.train(mock_self)
        assert mock_self.model_config.num_keypoints_per_class == [0, 17]
        mock_self.model_config = mock_self.model_config.model_copy(update=update)

        annotation_path.write_text(json.dumps(person_only), encoding="utf-8")
        RFDETR.train(mock_self)

        assert (mock_self.model_config.num_keypoints_per_class, mock_self.model_config.num_classes) == expected

    @pytest.mark.usefixtures("patch_lit")
    def test_keypoint_flip_pairs_inferred_from_roboflow_coco_metadata(self, mock_self):
        """Roboflow COCO keypoint names should populate train_config.keypoint_flip_pairs."""
        mock_self.model_config = RFDETRKeypointPreviewConfig(pretrain_weights=None, device="cpu")
        mock_self.model.args = SimpleNamespace(num_classes=90, num_keypoints_per_class=[17])
        mock_self._align_keypoint_schema_from_dataset = lambda config: RFDETR._align_keypoint_schema_from_dataset(
            mock_self, config
        )
        dataset_dir = Path(mock_self.get_train_config.return_value.dataset_dir)
        self._write_coco_categories(
            dataset_dir,
            categories=[
                {
                    "id": 0,
                    "name": "person",
                    "supercategory": "none",
                    "keypoints": ["nose", "left_eye", "right_eye"],
                    "skeleton": [],
                }
            ],
        )

        RFDETR.train(mock_self)

        assert mock_self.get_train_config.return_value.keypoint_flip_pairs == [1, 2]

    @pytest.mark.parametrize(
        ("annotation_file", "dataset_file", "category_id", "config_overrides", "expected_flip_pairs"),
        [
            pytest.param(
                "annotations/person_keypoints_train2017.json", "coco", 1, {}, [1, 2], id="native-coco-infers-pairs"
            ),
            pytest.param(
                "train/_annotations.coco.json",
                "roboflow",
                0,
                {"keypoint_flip_pairs": [2, 0]},
                [2, 0],
                id="explicit-pairs-preserved",
            ),
        ],
    )
    def test_keypoint_schema_and_flip_pairs_from_dataset_metadata(
        self,
        tmp_path: Path,
        annotation_file: str,
        dataset_file: str,
        category_id: int,
        config_overrides: dict[str, Any],
        expected_flip_pairs: list[int],
    ) -> None:
        """Dataset keypoint metadata sets the schema; its symmetry pairs apply only when the user gave none.

        Native COCO person-keypoint annotations use the same symmetry inference as Roboflow COCO, and dataset-inferred
        pairs must not override an explicit user mapping.
        """
        annotation_path = tmp_path / annotation_file
        annotation_path.parent.mkdir(parents=True)
        annotation_path.write_text(
            json.dumps(
                {
                    "images": [],
                    "annotations": [],
                    "categories": [
                        {
                            "id": category_id,
                            "name": "person",
                            "supercategory": "person",
                            "keypoints": ["nose", "left_eye", "right_eye"],
                            "skeleton": [],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        model = object.__new__(RFDETR)
        model.model_config = RFDETRKeypointPreviewConfig(pretrain_weights=None, device="cpu")
        model.model = SimpleNamespace(args=SimpleNamespace(num_classes=90, num_keypoints_per_class=[17]))
        train_config = KeypointTrainConfig(
            dataset_dir=str(tmp_path), dataset_file=dataset_file, tensorboard=False, **config_overrides
        )

        model._align_keypoint_schema_from_dataset(train_config)

        assert model.model_config.num_keypoints_per_class == [3]
        assert model.model.args.num_keypoints_per_class == [3]
        assert train_config.keypoint_flip_pairs == expected_flip_pairs

    @pytest.mark.usefixtures("patch_lit")
    def test_explicit_keypoint_schema_mismatch_warns_and_uses_dataset(self, mock_self, caplog, monkeypatch):
        """Explicit num_keypoints_per_class mismatches should warn and use dataset metadata."""
        mock_self.model_config = RFDETRKeypointPreviewConfig(
            pretrain_weights=None,
            device="cpu",
            num_keypoints_per_class=[17],
        )
        mock_self.model.args = SimpleNamespace(num_classes=90, num_keypoints_per_class=[17])
        mock_self._align_keypoint_schema_from_dataset = lambda config: RFDETR._align_keypoint_schema_from_dataset(
            mock_self, config
        )
        dataset_dir = Path(mock_self.get_train_config.return_value.dataset_dir)
        self._write_roboflow_keypoint_categories(dataset_dir, keypoint_count=25)

        monkeypatch.setattr(detr_logger, "propagate", True)
        with caplog.at_level("WARNING", logger="rf-detr"):
            RFDETR.train(mock_self)

        assert mock_self.model_config.num_keypoints_per_class == [25]
        assert mock_self.model.args.num_keypoints_per_class == [25]
        assert any(
            record.levelname == "WARNING"
            and "Configured num_keypoints_per_class=[17]" in record.message
            and "dataset keypoint metadata [25]" in record.message
            for record in caplog.records
        )

    @pytest.mark.usefixtures("patch_lit")
    def test_no_adjustment_when_num_classes_already_matches_dataset(self, mock_self, mocker: MockerFixture):
        """No adjustment when the model's num_classes already equals the dataset count.

        Scenario: user passes num_classes=4 and dataset has 4 classes.
        Expected: model_config.num_classes remains 4 (no log noise, no error).
        """
        mc = RFDETRBaseConfig(pretrain_weights=None, device="cpu", num_classes=4)
        mock_self.model_config = mc

        mocker.patch.object(RFDETR, "_load_classes", return_value=self._FOUR_CLASS_NAMES)
        RFDETR.train(mock_self)

        assert mock_self.model_config.num_classes == 4

    @pytest.mark.parametrize("exc", _DATASET_READ_ERRORS)
    @pytest.mark.usefixtures("patch_lit")
    def test_dataset_detection_error_does_not_block_training(self, exc, mock_self, mocker: MockerFixture):
        """Training proceeds even if _load_classes raises a known exception.

        Dataset detection is best-effort; errors must not block training.
        """
        mocker.patch.object(RFDETR, "_load_classes", side_effect=exc)
        RFDETR.train(mock_self)  # must not raise

    @pytest.mark.usefixtures("patch_lit")
    def test_none_dataset_dir_does_not_block_training(self, mock_self):
        """Training proceeds when config.dataset_dir resolves to None.

        Guards against AttributeError if getattr returns None.
        """
        # Override dataset_dir to None on the train config mock.
        object.__setattr__(mock_self.get_train_config.return_value, "dataset_dir", None)

        RFDETR.train(mock_self)  # must not raise

    @pytest.mark.usefixtures("patch_lit")
    def test_keypoint_schema_padded_when_num_classes_bumped_for_custom_dataset(self, mock_self, mocker: MockerFixture):
        """num_keypoints_per_class is zero-padded when auto-adjust bumps num_classes beyond schema length.

        Regression test for the warning "Keypoint class-logit boost has N classes but detection head has M" on custom
        (non-Roboflow) datasets.  Root cause: _align_num_classes_from_dataset bumped num_classes but did not pad the
        keypoint schema.  After the fix the schema length equals num_classes and _aggregate_keypoint_class_logits no
        longer fires the mismatch warning.
        """
        mock_self.model_config = RFDETRKeypointPreviewConfig(
            pretrain_weights=None,
            device="cpu",
            num_keypoints_per_class=[17, 0],
        )
        mock_self.model.args = SimpleNamespace(num_classes=2, num_keypoints_per_class=[17, 0])

        # Dataset has 3 classes; schema covers 2 → triggers the padding path.
        mocker.patch.object(RFDETR, "_load_classes", return_value=["player", "ball", "referee"])
        RFDETR.train(mock_self)

        assert mock_self.model_config.num_classes == 3
        assert mock_self.model_config.num_keypoints_per_class == [17, 0, 0]
        assert mock_self.model.args.num_keypoints_per_class == [17, 0, 0]

    @pytest.mark.usefixtures("patch_lit")
    def test_keypoint_schema_not_padded_when_already_covers_all_classes(self, mock_self, mocker: MockerFixture):
        """Schema is left untouched when it already spans all detection classes.

        Scenario: schema [17, 0, 14] (len=3), dataset has 2 classes.  The schema expansion at
        max(2, len(schema))=3 sets dataset_num_classes=3, auto-adjust fires (90→3), then the
        padding guard len(3)<3 evaluates False and the schema is preserved unchanged.
        Using a 2-class dataset (not 3) ensures the guard is actually reached and evaluated
        rather than being vacuously bypassed by an early return.
        """
        mock_self.model_config = RFDETRKeypointPreviewConfig(
            pretrain_weights=None,
            device="cpu",
            num_keypoints_per_class=[17, 0, 14],
        )
        mock_self.model.args = SimpleNamespace(num_classes=3, num_keypoints_per_class=[17, 0, 14])

        # 2-class dataset so max(2, 3)=3; auto-adjust fires (90→3); guard 3<3=False (no padding).
        mocker.patch.object(RFDETR, "_load_classes", return_value=["player", "ball"])
        RFDETR.train(mock_self)

        assert mock_self.model_config.num_classes == 3
        assert mock_self.model_config.num_keypoints_per_class == [17, 0, 14]
        assert mock_self.model.args.num_keypoints_per_class == [17, 0, 14]

    @pytest.mark.usefixtures("patch_lit")
    def test_keypoint_schema_padded_when_model_args_absent(self, mock_self, mocker: MockerFixture):
        """model_config schema is padded even when model.args is absent (model_args=None path).

        Scenario: schema [17, 0], 3-class dataset, model has no args attribute.
        Expected: model_config.num_keypoints_per_class padded to [17, 0, 0]; no AttributeError.
        """
        mock_self.model_config = RFDETRKeypointPreviewConfig(
            pretrain_weights=None,
            device="cpu",
            num_keypoints_per_class=[17, 0],
        )
        mock_self.model = MagicMock(spec=[])  # no 'args' attr → getattr(model, "args", None) = None

        mocker.patch.object(RFDETR, "_load_classes", return_value=["player", "ball", "referee"])
        RFDETR.train(mock_self)

        assert mock_self.model_config.num_classes == 3
        assert mock_self.model_config.num_keypoints_per_class == [17, 0, 0]

    @pytest.mark.usefixtures("patch_lit")
    def test_keypoint_schema_not_padded_when_schema_empty(self, mock_self, mocker: MockerFixture):
        """Padding is skipped when num_keypoints_per_class is an empty list.

        Scenario: use_grouppose_keypoints=True but schema is [], 3-class dataset.
        Expected: auto-adjust fires (90→3) but schema stays [] — the truthiness guard
        ``if keypoint_schema and ...`` short-circuits before evaluating the length check.
        """
        mock_self.model_config = RFDETRKeypointPreviewConfig(
            pretrain_weights=None,
            device="cpu",
        )
        mock_self.model_config.num_keypoints_per_class = []  # override default [17]
        mock_self.model.args = SimpleNamespace(num_classes=90, num_keypoints_per_class=[])

        mocker.patch.object(RFDETR, "_load_classes", return_value=["player", "ball", "referee"])
        RFDETR.train(mock_self)

        assert mock_self.model_config.num_classes == 3  # auto-adjust still fires
        assert mock_self.model_config.num_keypoints_per_class == []  # empty schema not padded


class TestResumedHeadSize:
    """``train(resume=...)`` on a native COCO or Objects365 layout keeps a head size that can load the checkpoint.

    ``trainer.fit()`` cannot load a head of another size, and 1.14.0 and earlier saved a 90-class head for datasets
    whose highest category ID is now used as the class count.
    """

    _write_coco_categories = TestRFDETRTrainNumClassesAutoDetect._write_coco_categories

    _ANNOTATION_FILES = {
        "coco": "annotations/instances_train2017.json",
        "o365": "zhiyuan_objv2_train_val_wo_5k.json",
    }

    @staticmethod
    def _detector(
        tmp_path: Path, dataset_file: str, resume: str | None, highest_id: int = 3, **model_overrides: Any
    ) -> tuple[MagicMock, TrainConfig]:
        """Build a detector mock that trains on a sparse native layout.

        Args:
            tmp_path: Directory the dataset and the output are written to.
            dataset_file: ``"coco"`` or ``"o365"``.
            resume: Value of ``TrainConfig.resume``.
            highest_id: Highest category ID in the annotation file.
            **model_overrides: Model config fields set explicitly by the user.

        Returns:
            The mock detector and the train config it trains with.

        Examples:
            >>> import tempfile
            >>> with tempfile.TemporaryDirectory() as directory:
            ...     detector, config = TestResumedHeadSize._detector(Path(directory), "coco", None)
            >>> detector.model_config.num_classes, config.dataset_file
            (90, 'coco')
        """
        annotation_path = tmp_path / "ds" / TestResumedHeadSize._ANNOTATION_FILES[dataset_file]
        annotation_path.parent.mkdir(parents=True, exist_ok=True)
        annotation_path.write_text(
            json.dumps(
                {"categories": [{"id": 1, "name": "cat"}, {"id": highest_id, "name": "dog"}], "annotations": []}
            ),
            encoding="utf-8",
        )
        detector = _make_rfdetr_self(tmp_path, dataset_file=dataset_file, resume=resume)
        detector.model_config = RFDETRBaseConfig(pretrain_weights=None, device="cpu", **model_overrides)
        detector._align_num_classes_from_dataset = lambda *args: RFDETR._align_num_classes_from_dataset(detector, *args)
        return detector, detector.get_train_config.return_value

    @staticmethod
    def _save_checkpoint(path: Path, head_rows: int, key: str = "model.class_embed.weight") -> str:
        """Write a checkpoint holding only a detection head.

        Args:
            path: File to write.
            head_rows: Output width of the head, one more than its class count.
            key: State-dict key of the head weight.

        Returns:
            The path as a string.

        Examples:
            >>> import tempfile
            >>> with tempfile.TemporaryDirectory() as directory:
            ...     saved = TestResumedHeadSize._save_checkpoint(Path(directory) / "last.ckpt", head_rows=4)
            ...     torch.load(saved)["state_dict"]["model.class_embed.weight"].shape[0]
            4
        """
        torch.save({"state_dict": {key: torch.zeros(head_rows, 2)}}, path)
        return str(path)

    @pytest.mark.usefixtures("patch_lit")
    @pytest.mark.parametrize(
        ("dataset_file", "key", "head_rows", "num_classes"),
        [
            pytest.param("coco", "model.class_embed.weight", 91, 90, id="checkpoint-from-1.14.0"),
            pytest.param("o365", "model.class_embed.weight", 91, 90, id="objects365"),
            pytest.param("coco", "model._orig_mod.class_embed.weight", 91, 90, id="compiled-checkpoint"),
            pytest.param("coco", "model.class_embed.weight", 4, 3, id="checkpoint-sized-by-category-id"),
            pytest.param("coco", "model.class_embed.weight", 3, 3, id="head-too-small-for-dataset"),
        ],
    )
    def test_head_size_follows_the_resumed_checkpoint(
        self, tmp_path: Path, dataset_file: str, key: str, head_rows: int, num_classes: int
    ) -> None:
        """A checkpoint head that covers the dataset keeps its size, and a smaller one does not shrink the dataset's."""
        resume = self._save_checkpoint(tmp_path / "last.ckpt", head_rows, key)
        detector, _ = self._detector(tmp_path, dataset_file, resume)

        RFDETR.train(detector)

        assert detector.model_config.num_classes == num_classes

    @pytest.mark.usefixtures("patch_lit")
    def test_explicit_num_classes_wins_over_the_resumed_checkpoint(self, tmp_path: Path) -> None:
        """A ``num_classes`` the user set is kept, whatever head the checkpoint holds."""
        resume = self._save_checkpoint(tmp_path / "last.ckpt", head_rows=91)
        detector, _ = self._detector(tmp_path, "coco", resume, num_classes=5)

        RFDETR.train(detector)

        assert detector.model_config.num_classes == 5

    @pytest.mark.usefixtures("patch_lit")
    def test_last_without_a_checkpoint_uses_the_dataset_count(self, tmp_path: Path) -> None:
        """``resume="last"`` with an empty output directory loads nothing, so the dataset sizes the head."""
        detector, _ = self._detector(tmp_path, "coco", "last")

        RFDETR.train(detector)

        assert detector.model_config.num_classes == 3

    @pytest.mark.parametrize(
        ("newer_name", "selected_name", "num_classes"),
        [
            pytest.param("last-v1.ckpt", "last-v1.ckpt", 90, id="newer-lightning-checkpoint"),
            pytest.param("last_ema.pth", "last.ckpt", 3, id="newer-ema-weights"),
        ],
    )
    def test_last_sizes_and_restores_the_same_checkpoint(
        self,
        tmp_path: Path,
        patch_lit: tuple[MagicMock, MagicMock, MagicMock],
        newer_name: str,
        selected_name: str,
        num_classes: int,
    ) -> None:
        """Sizing and fit use the newest eligible Lightning checkpoint even when EMA weights are newer."""
        detector, config = self._detector(tmp_path, "coco", "last")
        output_dir = Path(config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        os.utime(self._save_checkpoint(output_dir / "last.ckpt", 4), (1_000, 1_000))
        os.utime(self._save_checkpoint(output_dir / newer_name, 91), (2_000, 2_000))

        RFDETR.train(detector)

        assert detector.model_config.num_classes == num_classes
        _, _, build_trainer = patch_lit
        assert build_trainer.return_value.fit.call_args.kwargs["ckpt_path"] == str(output_dir / selected_name)

    @_requires_symlink_privilege
    @pytest.mark.usefixtures("patch_lit")
    def test_last_ignores_a_dangling_checkpoint(self, tmp_path: Path) -> None:
        """A missing symlink target does not prevent sizing from the remaining full checkpoint."""
        detector, config = self._detector(tmp_path, "coco", "last")
        output_dir = Path(config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        self._save_checkpoint(output_dir / "last.ckpt", 91)
        (output_dir / "last-v1.ckpt").symlink_to(output_dir / "missing.ckpt")

        RFDETR.train(detector)

        assert detector.model_config.num_classes == 90

    @pytest.mark.usefixtures("patch_lit")
    @pytest.mark.parametrize("torch_25", [False, True])
    def test_non_zip_checkpoint_sizes_the_head_on_supported_torch(
        self, tmp_path: Path, mocker: MockerFixture, torch_25: bool
    ) -> None:
        """The non-ZIP loader supplies the head width on Torch 2.6 to 2.15 only.

        Torch 2.16 refuses a non-ZIP file under ``weights_only=True``, on Lightning's own resume load too.
        """
        expected_num_classes = 90 if "2.6.0" <= torch.__version__ < "2.16.0" else 3
        if torch_25:
            mocker.patch.object(torch, "__version__", "2.5.1")
            expected_num_classes = 3
        checkpoint = tmp_path / "last.ckpt"
        torch.save(
            {"state_dict": {"model.class_embed.weight": torch.zeros(91, 2)}},
            checkpoint,
            _use_new_zipfile_serialization=False,
        )
        detector, _ = self._detector(tmp_path, "coco", str(checkpoint))

        RFDETR.train(detector)

        assert detector.model_config.num_classes == expected_num_classes

    @pytest.mark.usefixtures("patch_lit")
    def test_matching_checkpoint_head_is_marked_as_dataset_derived(self, tmp_path: Path) -> None:
        """An unchanged count is still marked, so smaller ``pretrain_weights`` cannot shrink the head."""
        resume = self._save_checkpoint(tmp_path / "last.ckpt", head_rows=91)
        detector, _ = self._detector(tmp_path, "coco", resume, highest_id=90)

        RFDETR.train(detector)

        assert detector.model_config._num_classes_from_dataset

    @pytest.mark.usefixtures("patch_lit")
    def test_roboflow_layout_ignores_the_checkpoint_head(self, tmp_path: Path) -> None:
        """Only native layouts keep the checkpoint head; a Roboflow export is sized by its categories."""
        resume = self._save_checkpoint(tmp_path / "last.ckpt", head_rows=91)
        self._write_coco_categories(
            tmp_path / "ds", categories=[{"id": 1, "name": "cat"}, {"id": 2, "name": "dog"}], annotated_ids=[1, 2]
        )
        detector, _ = self._detector(tmp_path, "coco", resume)
        detector.get_train_config.return_value.dataset_file = "roboflow"

        RFDETR.train(detector)

        assert detector.model_config.num_classes == 2

    @pytest.mark.usefixtures("patch_lit")
    def test_next_fit_without_resume_sizes_the_head_from_the_dataset_again(self, tmp_path: Path) -> None:
        """The size taken from a checkpoint is not mistaken for a ``num_classes`` the user set."""
        resume = self._save_checkpoint(tmp_path / "last.ckpt", head_rows=91)
        detector, config = self._detector(tmp_path, "coco", resume)
        RFDETR.train(detector)
        config.resume = None

        RFDETR.train(detector)

        assert detector.model_config.num_classes == 3


class TestNativeCocoKeypointHeadSize:
    """``train()`` on native COCO keypoint annotations sizes the detection head from their categories."""

    @staticmethod
    def _write_annotations(dataset_dir: Path, class_count: int) -> str:
        """Write native COCO train annotations with three keypoints in each of ``class_count`` categories.

        Args:
            dataset_dir: Dataset root to create.
            class_count: Number of categories.

        Returns:
            The dataset root as a string.

        Examples:
            >>> import tempfile
            >>> with tempfile.TemporaryDirectory() as directory:
            ...     root = TestNativeCocoKeypointHeadSize._write_annotations(Path(directory) / "ds", 2)
            ...     annotations = json.loads((Path(root) / "annotations/person_keypoints_train2017.json").read_text())
            >>> [category["id"] for category in annotations["categories"]]
            [1, 2]
        """
        annotation_path = dataset_dir / "annotations" / "person_keypoints_train2017.json"
        annotation_path.parent.mkdir(parents=True)
        categories = [
            {"id": index, "name": f"class-{index}", "keypoints": ["nose", "left_eye", "right_eye"]}
            for index in range(1, class_count + 1)
        ]
        annotation_path.write_text(
            json.dumps({"images": [], "annotations": [], "categories": categories}), encoding="utf-8"
        )
        return str(dataset_dir)

    @staticmethod
    def _detector(tmp_path: Path, dataset_dir: str, resume: str | None = None) -> MagicMock:
        """Build a detector mock that trains on *dataset_dir* with the one-class head of the published checkpoint.

        Args:
            tmp_path: Directory the output is written to.
            dataset_dir: Native COCO dataset root.
            resume: Value of ``TrainConfig.resume``.

        Returns:
            The mock detector.

        Examples:
            >>> detector = TestNativeCocoKeypointHeadSize._detector(Path("run"), "ds")
            >>> detector.model_config.num_classes, "num_classes" in detector.model_config.model_fields_set
            (1, False)
        """
        detector = _make_rfdetr_self(tmp_path, dataset_file="coco", dataset_dir=dataset_dir, resume=resume)
        config = RFDETRKeypointPreviewConfig(pretrain_weights=None, device="cpu", num_classes=1)
        # Loading a checkpoint does not count as the user setting num_classes.
        config.model_fields_set.discard("num_classes")
        detector.model_config = config
        detector._align_keypoint_schema_from_dataset = lambda train_config: RFDETR._align_keypoint_schema_from_dataset(
            detector, train_config
        )
        detector._align_num_classes_from_dataset = lambda *args: RFDETR._align_num_classes_from_dataset(detector, *args)
        return detector

    @pytest.mark.usefixtures("patch_lit")
    def test_first_dataset_sets_class_count(self, tmp_path: Path, mocker: MockerFixture) -> None:
        """A new model gets a class for each category, so the head has a logit for every keypoint slot."""
        schema_reader = mocker.spy(dataset_labels, "infer_coco_keypoint_schema")
        detector = self._detector(tmp_path, self._write_annotations(tmp_path / "ds", class_count=3))

        RFDETR.train(detector)

        assert detector.model_config.num_keypoints_per_class == [3, 3, 3]
        assert detector.model_config.num_classes == 3
        schema_reader.assert_called_once()

    @pytest.mark.usefixtures("patch_lit")
    def test_next_dataset_replaces_class_count(self, tmp_path: Path) -> None:
        """The count taken from one dataset does not stay when the same detector trains on another."""
        detector = self._detector(tmp_path, self._write_annotations(tmp_path / "first", class_count=4))
        RFDETR.train(detector)
        detector.get_train_config.return_value.dataset_dir = self._write_annotations(tmp_path / "second", class_count=3)

        RFDETR.train(detector)

        assert detector.model_config.num_classes == 3

    @pytest.mark.usefixtures("patch_lit")
    def test_resumed_head_with_logit_per_class_is_kept(self, tmp_path: Path) -> None:
        """Earlier releases trained two classes with the two logits of a one-class head, and such a run resumes."""
        resume = TestResumedHeadSize._save_checkpoint(tmp_path / "last.ckpt", head_rows=2)
        detector = self._detector(tmp_path, self._write_annotations(tmp_path / "ds", class_count=2), resume)
        detector.model_config._set_num_classes_from_dataset(4)

        RFDETR.train(detector)

        assert detector.model_config.num_classes == 1

    @pytest.mark.usefixtures("patch_lit")
    def test_explicit_class_count_leaves_schema_unpadded(self, tmp_path: Path) -> None:
        """A wider head the user asked for keeps the dataset's keypoint slots, as checkpoints of earlier runs store."""
        detector = self._detector(tmp_path, self._write_annotations(tmp_path / "ds", class_count=1))
        detector.model_config.num_classes = 5

        RFDETR.train(detector)

        assert detector.model_config.num_classes == 5
        assert detector.model_config.num_keypoints_per_class == [3]


class TestCustomCocoPathsHeadSize:
    """``train()`` sizes the head and the keypoint schema from the annotation files set in the config."""

    @staticmethod
    def _write_categories(annotation_path: Path, class_count: int) -> None:
        """Write an annotation file whose categories have IDs from 1 up and three keypoints each.

        Args:
            annotation_path: File to write.
            class_count: Number of categories, which is also the highest category ID.

        Examples:
            >>> import tempfile
            >>> path = Path(tempfile.mkdtemp()) / "labels" / "train.json"
            >>> TestCustomCocoPathsHeadSize._write_categories(path, 2)
            >>> [category["id"] for category in json.loads(path.read_text())["categories"]]
            [1, 2]
        """
        annotation_path.parent.mkdir(parents=True, exist_ok=True)
        categories = [
            {"id": index, "name": f"class-{index}", "keypoints": ["nose", "left_eye", "right_eye"]}
            for index in range(1, class_count + 1)
        ]
        annotation_path.write_text(
            json.dumps({"images": [], "annotations": [], "categories": categories}), encoding="utf-8"
        )

    @pytest.mark.usefixtures("patch_lit")
    def test_class_count_comes_from_the_own_files(self, tmp_path: Path) -> None:
        """A dataset with ordinary names gets a head for the four classes of its files, not the default ninety."""
        self._write_categories(tmp_path / "ds" / "labels" / "train.json", 3)
        self._write_categories(tmp_path / "ds" / "labels" / "val.json", 4)
        detector = _make_rfdetr_self(
            tmp_path, dataset_file="coco", train_annotations="labels/train.json", val_annotations="labels/val.json"
        )
        detector.model_config = RFDETRBaseConfig(pretrain_weights=None, device="cpu")
        detector._align_num_classes_from_dataset = lambda *args: RFDETR._align_num_classes_from_dataset(detector, *args)

        RFDETR.train(detector)

        assert detector.model_config.num_classes == 4

    @pytest.mark.usefixtures("patch_lit")
    def test_keypoint_file_is_read_once(self, tmp_path: Path, mocker: MockerFixture) -> None:
        """The keypoint file set in the config gives the schema and the class count from one read."""
        schema_reader = mocker.spy(dataset_labels, "infer_coco_keypoint_schema")
        self._write_categories(tmp_path / "ds" / "labels" / "pose.json", 3)
        detector = TestNativeCocoKeypointHeadSize._detector(tmp_path, str(tmp_path / "ds"))
        detector.get_train_config.return_value.train_annotations = "labels/pose.json"

        RFDETR.train(detector)

        assert detector.model_config.num_keypoints_per_class == [3, 3, 3]
        assert detector.model_config.num_classes == 3
        schema_reader.assert_called_once()

    @pytest.fixture
    def aligned_on_two_classes(self, tmp_path: Path) -> tuple[RFDETR, KeypointTrainConfig]:
        """Return a keypoint detector whose cache holds a two-class file, and a config for a three-class file.

        Both files are in one dataset folder.
        """
        for class_count in (2, 3):
            self._write_categories(tmp_path / f"{class_count}.json", class_count)
        detector = object.__new__(RFDETR)
        detector.model_config = RFDETRKeypointPreviewConfig(pretrain_weights=None, device="cpu")
        detector.model = SimpleNamespace(args=None)
        first, second = (
            KeypointTrainConfig(
                dataset_dir=str(tmp_path),
                dataset_file="coco",
                train_annotations=f"{class_count}.json",
                tensorboard=False,
            )
            for class_count in (2, 3)
        )
        detector._align_keypoint_schema_from_dataset(first)
        assert detector.model_config.num_keypoints_per_class == [3, 3]
        return detector, second

    def test_schema_is_not_reused_for_another_file(
        self, aligned_on_two_classes: tuple[RFDETR, KeypointTrainConfig]
    ) -> None:
        """A second annotation file in the same folder gets its own keypoint schema."""
        detector, config = aligned_on_two_classes

        detector._align_keypoint_schema_from_dataset(config)

        assert detector.model_config.num_keypoints_per_class == [3, 3, 3]

    def test_class_count_is_not_reused_for_another_file(
        self, aligned_on_two_classes: tuple[RFDETR, KeypointTrainConfig]
    ) -> None:
        """The class count does not take the schema cached for the other annotation file."""
        detector, config = aligned_on_two_classes

        detector._align_num_classes_from_dataset(config.dataset_dir, "coco", None, config.train_annotations)

        assert detector.model_config.num_classes == 3


class TestMixedLayoutDirectory:
    """A directory may hold packed shards, loose COCO annotations and YOLO labels; ``dataset_file`` says which train."""

    _write_coco_categories = TestRFDETRTrainNumClassesAutoDetect._write_coco_categories

    _LOOSE_NAMES = ["cat", "dog"]
    _PACKED_NAMES = ["cat", "dog", "horse", "sheep"]
    _YOLO_NAMES = ["animals", "cat", "dog"]

    def _train(
        self, tmp_path: Path, patch_lit: tuple[Any, ...], loose_coco: bool = True, **train_overrides: Any
    ) -> tuple[MagicMock, dict[str, Any] | None]:
        """Run train() on a directory with a 4-class packed train split, a 3-class YOLO one and a 2-class COCO one.

        Args:
            tmp_path: Directory the dataset and the output are written to.
            patch_lit: Mocks of the training entry points.
            loose_coco: Whether the COCO annotation file is written.
            **train_overrides: Train config fields to override.

        Returns:
            The mock detector and the ``training_config.json`` written before ``fit()``.

        Examples:
            Needs the ``tmp_path`` and ``patch_lit`` fixtures, so it cannot run standalone:

            >>> TestMixedLayoutDirectory()._train(tmp_path, patch_lit)  # doctest: +SKIP
        """
        loose, packed = (
            [{"id": index, "name": name, "supercategory": "none"} for index, name in enumerate(names, start=1)]
            for names in (self._LOOSE_NAMES, self._PACKED_NAMES)
        )
        for split_dir in ("train/images", "train/labels", "valid/images", "valid/labels"):
            (tmp_path / "ds" / split_dir).mkdir(parents=True)
        (tmp_path / "ds" / "data.yaml").write_text(json.dumps({"names": self._YOLO_NAMES}), encoding="utf-8")
        if loose_coco:
            self._write_coco_categories(tmp_path / "ds", categories=loose, annotated_ids=[1, 2])
        index = ShardIndex("train", ("train-000000.tar",), 1, tuple(packed), (1, 2, 3, 4), "remap", (1,))
        (tmp_path / "ds" / index_name("train")).write_text(json.dumps(index.to_json()), encoding="utf-8")
        mock_self = _make_rfdetr_self(tmp_path, **train_overrides)
        mock_self.model_config = RFDETRBaseConfig(pretrain_weights=None, device="cpu")
        mock_self._align_num_classes_from_dataset = lambda *args: RFDETR._align_num_classes_from_dataset(
            mock_self, *args
        )
        mock_self._coco_categories_cache = {}
        pre_fit: dict[str, Any] = {}
        config_path = os.path.join(mock_self.get_train_config.return_value.output_dir, "training_config.json")
        patch_lit[2].return_value.fit.side_effect = lambda *args, **kwargs: pre_fit.update(
            _read_training_config(config_path) or {}
        )
        RFDETR.train(mock_self)
        return mock_self, pre_fit

    @pytest.mark.parametrize("dataset_file", ["webdataset", "roboflow", "yolo"])
    def test_head_and_recorded_names_follow_dataset_file(
        self, tmp_path: Path, patch_lit: tuple[Any, ...], dataset_file: str
    ) -> None:
        """The head is as wide as the classes of the split that trains, and the saved config lists those classes."""
        expected = {
            "webdataset": self._PACKED_NAMES,
            "roboflow": self._LOOSE_NAMES,
            "yolo": self._YOLO_NAMES,
        }[dataset_file]

        mock_self, pre_fit = self._train(tmp_path, patch_lit, dataset_file=dataset_file)

        assert (mock_self.model_config.num_classes, pre_fit["class_names"]) == (len(expected), expected)

    def test_roboflow_reads_yolo_labels_without_a_coco_file(self, tmp_path: Path, patch_lit: tuple[Any, ...]) -> None:
        """``dataset_file="roboflow"`` trains on COCO or YOLO files, never on the shards beside them."""
        mock_self, pre_fit = self._train(tmp_path, patch_lit, loose_coco=False, dataset_file="roboflow")

        assert (mock_self.model_config.num_classes, pre_fit["class_names"]) == (3, self._YOLO_NAMES)

    @pytest.mark.parametrize("loose_coco", [True, False])
    @pytest.mark.parametrize("dataset_file", ["coco", "o365"])
    def test_native_coco_layout_takes_no_count_from_other_layouts(
        self, tmp_path: Path, patch_lit: tuple[Any, ...], dataset_file: str, loose_coco: bool
    ) -> None:
        """The native COCO and Objects365 builders read none of the three layouts, so the head keeps its size."""
        mock_self, pre_fit = self._train(tmp_path, patch_lit, loose_coco=loose_coco, dataset_file=dataset_file)

        assert (mock_self.model_config.num_classes, pre_fit["class_names"]) == (90, None)

    @pytest.mark.parametrize(
        ("dataset_file", "train_annotation", "val_annotation"),
        [
            pytest.param(
                "coco", "annotations/instances_train2017.json", "annotations/instances_val2017.json", id="native-coco"
            ),
            pytest.param(
                "o365", "zhiyuan_objv2_train_val_wo_5k.json", "zhiyuan_objv2_minival5k.json", id="native-objects365"
            ),
        ],
    )
    def test_repeat_fit_reads_selected_native_label_space(
        self, tmp_path: Path, patch_lit: tuple[Any, ...], dataset_file: str, train_annotation: str, val_annotation: str
    ) -> None:
        """Sparse native IDs are supported after the same detector fits a remapped custom export."""
        detector, _ = self._train(tmp_path, patch_lit, dataset_file="roboflow")
        assert detector.model_config.num_classes == 2
        train_path = tmp_path / "ds" / train_annotation
        train_path.parent.mkdir(parents=True, exist_ok=True)
        train_path.write_text(
            json.dumps({"categories": [{"id": 7, "name": "cat"}], "annotations": [{"category_id": 7}]}),
            encoding="utf-8",
        )
        (tmp_path / "ds" / val_annotation).write_text(
            json.dumps({"categories": [{"id": 9, "name": "dog"}], "annotations": [{"category_id": 9}]}),
            encoding="utf-8",
        )
        detector.get_train_config.return_value.dataset_file = dataset_file

        RFDETR.train(detector)

        assert detector.model_config.num_classes == 9

    @pytest.mark.parametrize(
        "names",
        [
            pytest.param(_YOLO_NAMES, id="yolo-names"),
            pytest.param(["animals", *_PACKED_NAMES], id="one-above-shard-names"),
        ],
    )
    def test_yolo_class_names_are_not_checked_against_the_shards(
        self, tmp_path: Path, patch_lit: tuple[Any, ...], names: list[str]
    ) -> None:
        """A YOLO run trains with its own class names, and with names one entry off from the shards' ones."""
        _, pre_fit = self._train(tmp_path, patch_lit, loose_coco=False, dataset_file="yolo", class_names=names)

        assert pre_fit["class_names"] == names

    def test_class_names_are_checked_against_the_shards(self, tmp_path: Path, patch_lit: tuple[Any, ...]) -> None:
        """Class names with an entry the shards lack stop the run, though the loose files would not catch it."""
        with pytest.raises(ValueError, match="'animals'"):
            self._train(tmp_path, patch_lit, dataset_file="webdataset", class_names=["animals", *self._PACKED_NAMES])


class TestSharedCocoCategoryParse:
    """num_classes alignment and the start-of-run config write read ``train/_annotations.coco.json`` once.

    ``_write_coco_categories`` is shared with ``TestRFDETRTrainNumClassesAutoDetect``; it never touches ``self``, so it
    is aliased rather than inherited (see ``TestPreFitClassNamesResolution``).
    """

    _write_coco_categories = TestRFDETRTrainNumClassesAutoDetect._write_coco_categories

    _CATEGORIES = [
        {"id": 1, "name": "animal", "supercategory": "none"},
        {"id": 2, "name": "dog", "supercategory": "animal"},
        {"id": 3, "name": "cat", "supercategory": "animal"},
    ]

    @staticmethod
    def _train_on_coco_dataset(tmp_path: Path, patch_lit: tuple[Any, ...]) -> tuple[MagicMock, dict[str, Any] | None]:
        """Run train() with the real num_classes alignment bound and a real memo dict on the mock self.

        ``_make_rfdetr_self`` leaves ``_align_num_classes_from_dataset`` as a MagicMock, which would make the pre-fit
        write the only reader and a call count of one trivially true. Returns ``(mock_self, pre_fit_payload)``.

        Examples:
            Needs the ``tmp_path`` and ``patch_lit`` fixtures, so it cannot run standalone:

            >>> TestSharedCocoCategoryParse._train_on_coco_dataset(tmp_path, patch_lit)  # doctest: +SKIP
        """
        mock_self = MagicMock()
        mock_self.model_config = RFDETRBaseConfig(pretrain_weights=None, device="cpu")
        mock_self.model = MagicMock()
        mock_self.get_train_config.return_value = _make_train_config(tmp_path)
        mock_self._align_num_classes_from_dataset = lambda *args: RFDETR._align_num_classes_from_dataset(
            mock_self, *args
        )
        mock_self._coco_categories_cache = {}
        config_path = os.path.join(mock_self.get_train_config.return_value.output_dir, "training_config.json")
        captured: dict[str, Any] = {}
        _, _, mock_bt = patch_lit

        def _capture(*args: Any, **kwargs: Any) -> None:
            captured["pre_fit"] = _read_training_config(config_path)

        mock_bt.return_value.fit.side_effect = _capture
        RFDETR.train(mock_self)
        return mock_self, captured.get("pre_fit")

    def test_annotation_file_is_parsed_once_across_alignment_and_pre_fit(
        self, tmp_path: Path, patch_lit: tuple[Any, ...], mocker: MockerFixture
    ) -> None:
        """Both readers go through one _filtered_coco_categories call instead of two back-to-back json.loads."""
        self._write_coco_categories(tmp_path / "ds", categories=self._CATEGORIES, annotated_ids=[2, 3])
        parse_mock = mocker.patch.object(
            RFDETR, "_filtered_coco_categories", side_effect=RFDETR._filtered_coco_categories
        )
        self._train_on_coco_dataset(tmp_path, patch_lit)
        assert parse_mock.call_count == 1

    def test_shared_parse_feeds_both_num_classes_and_pre_fit_class_names(
        self, tmp_path: Path, patch_lit: tuple[Any, ...]
    ) -> None:
        """The single parse still lands in both places: the aligned count and the recorded label space agree."""
        self._write_coco_categories(tmp_path / "ds", categories=self._CATEGORIES, annotated_ids=[2, 3])
        mock_self, pre_fit = self._train_on_coco_dataset(tmp_path, patch_lit)
        assert (mock_self.model_config.num_classes, pre_fit["class_names"]) == (2, ["dog", "cat"])

    def test_dataset_replaced_in_place_is_read_again(self, tmp_path: Path, patch_lit: tuple[Any, ...]) -> None:
        """A second train() on a path whose export was replaced sizes the head and records the names of the new one."""
        self._write_coco_categories(tmp_path / "ds", categories=self._CATEGORIES, annotated_ids=[2, 3])
        mock_self, _ = self._train_on_coco_dataset(tmp_path, patch_lit)
        names = ["dog", "cat", "horse", "sheep"]
        categories = [{"id": index, "name": name, "supercategory": "none"} for index, name in enumerate(names)]
        self._write_coco_categories(tmp_path / "ds", categories=categories, annotated_ids=[0, 1, 2, 3])
        config_path = os.path.join(mock_self.get_train_config.return_value.output_dir, "training_config.json")
        pre_fit: dict[str, Any] = {}
        patch_lit[2].return_value.fit.side_effect = lambda *args, **kwargs: pre_fit.update(
            _read_training_config(config_path) or {}
        )

        RFDETR.train(mock_self)

        assert (mock_self.model_config.num_classes, pre_fit["class_names"]) == (4, names)

    def test_memo_replaces_its_entry_for_a_different_dataset_dir(self, tmp_path: Path) -> None:
        """One directory at a time: pointing at a second dataset evicts the first instead of accumulating."""
        first, second = tmp_path / "first", tmp_path / "second"
        self._write_coco_categories(first, categories=self._CATEGORIES, annotated_ids=[2, 3])
        self._write_coco_categories(second, categories=self._CATEGORIES[:2], annotated_ids=[2])
        cache: dict[str, list[dict[str, Any]]] = {}
        RFDETR._memoized_coco_categories(cache, str(first))
        RFDETR._memoized_coco_categories(cache, str(second))
        assert list(cache) == [str(second.resolve())]

    def test_memo_returns_the_cached_entry_without_reparsing(self, tmp_path: Path, mocker: MockerFixture) -> None:
        """A second lookup of the same directory is served from the memo."""
        dataset_dir = tmp_path / "ds"
        self._write_coco_categories(dataset_dir, categories=self._CATEGORIES, annotated_ids=[2, 3])
        cache: dict[str, list[dict[str, Any]]] = {}
        first = RFDETR._memoized_coco_categories(cache, str(dataset_dir))
        mocker.patch.object(RFDETR, "_filtered_coco_categories", side_effect=AssertionError("re-parsed"))

        second = RFDETR._memoized_coco_categories(cache, str(dataset_dir))
        assert second is first


class TestTrainAlreadyTrainedWarning:
    """Calling ``train()`` on an already-trained/loaded model emits a loud warning."""

    def test_second_train_warns(self, monkeypatch) -> None:
        """A model flagged as trained warns that training restarts from pretrain_weights."""
        model = _DummyRFDETR()
        model._has_been_trained = True

        class _StopTrainError(Exception):
            pass

        def _stub_get_train_config(self, **kwargs: object) -> None:
            raise _StopTrainError

        # Short-circuit train() right after the warning so no real training runs.
        monkeypatch.setattr(RFDETR, "get_train_config", _stub_get_train_config, raising=False)
        with pytest.warns(UserWarning) as record:
            with pytest.raises(_StopTrainError):
                model.train()
        assert any("already been trained" in str(warning.message) for warning in record)
