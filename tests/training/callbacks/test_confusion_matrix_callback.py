# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Unit tests for ConfusionMatrixCallback lifecycle, DDP reduction, and outputs."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image
from pytest_mock import MockerFixture
from supervision.metrics.core import MetricTarget
from torch.utils.data import DistributedSampler

from rfdetr.datasets.coco import CocoDetection
from rfdetr.training.callbacks.confusion_matrix import ConfusionMatrixCallback
from rfdetr.utilities.box_ops import box_xyxy_to_cxcywh
from tests._markers import _requires_matplotlib


def _make_coco_datamodule(*, remapped: bool = True) -> SimpleNamespace:
    """Return a minimal DataModule stand-in carrying COCO metadata."""
    cats = {10: {"name": "bolt"}, 20: {"name": "crack"}}
    coco = SimpleNamespace(cats=cats)
    if remapped:
        coco.label2cat = {0: 10, 1: 20}
    dataset = SimpleNamespace(coco=coco)
    return SimpleNamespace(_dataset_test=dataset, _dataset_val=dataset, class_names=["bolt", "crack"])


def _make_trainer(*, datamodule: Any = None, is_global_zero: bool = True, dataloaders: Any = None) -> SimpleNamespace:
    """Return a minimal PTL Trainer stand-in."""
    return SimpleNamespace(
        datamodule=datamodule,
        is_global_zero=is_global_zero,
        test_dataloaders=dataloaders,
        val_dataloaders=dataloaders,
        callbacks=[],
    )


class TestConfusionMatrixCallback:
    """End-to-end callback accumulation, DDP sync, and artifact persistence."""

    @_requires_matplotlib
    @pytest.mark.parametrize("stage_hook", ["test", "val"])
    def test_accumulates_batches_and_writes_artifacts(self, tmp_path: Path, stage_hook: str) -> None:
        """Both test and validate hooks accumulate batches, store ConfusionMatrix, and save JSON and both PNGs."""
        callback = ConfusionMatrixCallback(
            output_dir=tmp_path,
            conf_threshold=0.5,
            iou_threshold=0.5,
            print_table=False,
        )
        trainer = _make_trainer(datamodule=_make_coco_datamodule(remapped=True))
        pl_module = SimpleNamespace(model_config=SimpleNamespace(use_grouppose_keypoints=False, num_classes=2))

        callback.setup(trainer, pl_module, stage="test" if stage_hook == "test" else "validate")
        if stage_hook == "test":
            callback.on_test_start(trainer, pl_module)
            callback.on_test_epoch_start(trainer, pl_module)
        else:
            callback.on_validation_start(trainer, pl_module)
            callback.on_validation_epoch_start(trainer, pl_module)

        outputs = {
            "results": [
                {
                    "boxes": torch.tensor([[0.0, 0.0, 20.0, 20.0]]),
                    "scores": torch.tensor([0.9]),
                    "labels": torch.tensor([0]),
                }
            ],
            "targets": [
                {
                    "boxes": torch.tensor([[0.10, 0.10, 0.20, 0.20]]),
                    "labels": torch.tensor([0]),
                    "orig_size": torch.tensor([100, 100]),
                }
            ],
        }
        if stage_hook == "test":
            callback.on_test_batch_end(trainer, pl_module, outputs, batch=None, batch_idx=0)
            callback.on_test_epoch_end(trainer, pl_module)
        else:
            callback.on_validation_batch_end(trainer, pl_module, outputs, batch=None, batch_idx=0)
            callback.on_validation_epoch_end(trainer, pl_module)

        assert callback.confusion_matrix is not None
        assert callback.confusion_matrix.classes == ["bolt", "crack"]
        assert callback.confusion_matrix.metric_target == MetricTarget.BOXES
        np.testing.assert_array_equal(
            callback.confusion_matrix.matrix,
            np.array([[1, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=np.int32),
        )
        assert not (tmp_path / f"confusion_matrix_{stage_hook}.csv").exists()
        assert (tmp_path / f"confusion_matrix_{stage_hook}.json").exists()
        assert (tmp_path / f"confusion_matrix_{stage_hook}.png").exists()
        assert (tmp_path / f"confusion_matrix_{stage_hook}.png").stat().st_size > 0
        assert (tmp_path / f"confusion_matrix_{stage_hook}_normalized.png").exists()
        assert (tmp_path / f"confusion_matrix_{stage_hook}_normalized.png").stat().st_size > 0
        payload = json.loads((tmp_path / f"confusion_matrix_{stage_hook}.json").read_text(encoding="utf-8"))
        assert payload["split"] == stage_hook
        assert "normalize" not in payload
        assert payload["matrix"] == [[1, 0, 0], [0, 0, 0], [0, 0, 0]]
        assert payload["normalized_matrix"][0] == pytest.approx([1.0, 0.0, 0.0])

    def test_raw_coco_category_ids_resolve_without_label2cat(self, tmp_path: Path) -> None:
        """Datasets without label2cat map sparse COCO category IDs to class names cleanly."""
        callback = ConfusionMatrixCallback(output_dir=tmp_path, save_outputs=False, print_table=False)
        trainer = _make_trainer(datamodule=_make_coco_datamodule(remapped=False))
        pl_module = SimpleNamespace(model_config=SimpleNamespace(use_grouppose_keypoints=False, num_classes=90))

        callback.setup(trainer, pl_module, stage="test")
        callback.on_test_start(trainer, pl_module)
        callback.on_test_epoch_start(trainer, pl_module)
        outputs = {
            "results": [
                {
                    "boxes": torch.tensor([[0.0, 0.0, 20.0, 20.0]]),
                    "scores": torch.tensor([0.95]),
                    "labels": torch.tensor([20]),
                }
            ],
            "targets": [
                {
                    "boxes": torch.tensor([[0.10, 0.10, 0.20, 0.20]]),
                    "labels": torch.tensor([20]),
                    "orig_size": torch.tensor([100, 100]),
                }
            ],
        }
        callback.on_test_batch_end(trainer, pl_module, outputs, batch=None, batch_idx=0)
        callback.on_test_epoch_end(trainer, pl_module)

        assert callback.confusion_matrix is not None
        assert callback.confusion_matrix.classes == ["bolt", "crack"]
        np.testing.assert_array_equal(
            callback.confusion_matrix.matrix,
            np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=np.int32),
        )

    def test_skips_distributed_sampler_padding_duplicates(self, tmp_path: Path) -> None:
        """Padded duplicate indices injected by DistributedSampler are skipped during accumulation."""
        dataset = list(range(3))
        sampler = DistributedSampler(dataset, num_replicas=2, rank=1, shuffle=False, drop_last=False)
        loader = SimpleNamespace(sampler=sampler)

        callback = ConfusionMatrixCallback(
            output_dir=tmp_path,
            save_outputs=False,
            print_table=False,
            fallback_class_names=["obj"],
        )
        trainer = _make_trainer(dataloaders=loader)
        pl_module = SimpleNamespace(model_config=SimpleNamespace(use_grouppose_keypoints=False, num_classes=1))

        callback.setup(trainer, pl_module, stage="test")
        callback.on_test_start(trainer, pl_module)
        callback.on_test_epoch_start(trainer, pl_module)

        # Rank 1 with dataset_len=3, num_replicas=2 sees global positions [1, 3] -> second sample is padding.
        outputs = {
            "results": [
                {
                    "boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]]),
                    "scores": torch.tensor([0.9]),
                    "labels": torch.tensor([0]),
                },
                {
                    "boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]]),
                    "scores": torch.tensor([0.9]),
                    "labels": torch.tensor([0]),
                },
            ],
            "targets": [
                {
                    "boxes": torch.tensor([[0.05, 0.05, 0.1, 0.1]]),
                    "labels": torch.tensor([0]),
                    "orig_size": torch.tensor([100, 100]),
                },
                {
                    "boxes": torch.tensor([[0.05, 0.05, 0.1, 0.1]]),
                    "labels": torch.tensor([0]),
                    "orig_size": torch.tensor([100, 100]),
                },
            ],
        }
        callback.on_test_batch_end(trainer, pl_module, outputs, batch=None, batch_idx=0)
        callback.on_test_epoch_end(trainer, pl_module)

        assert callback.confusion_matrix is not None
        assert int(callback.confusion_matrix.matrix[0, 0]) == 1

    def test_ddp_reduces_matrix_and_skips_file_writes_off_rank_zero(
        self, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        """Under distributed mode, counts are all-reduced across ranks while non-zero ranks write no files."""
        mocker.patch("rfdetr.training.callbacks.confusion_matrix.is_dist_avail_and_initialized", return_value=True)

        def _fake_all_reduce(tensor: torch.Tensor, op: Any = None) -> None:
            tensor.mul_(2)

        all_reduce_spy = mocker.patch(
            "rfdetr.training.callbacks.confusion_matrix.dist.all_reduce", side_effect=_fake_all_reduce
        )

        callback = ConfusionMatrixCallback(
            output_dir=tmp_path,
            save_outputs=True,
            print_table=False,
            fallback_class_names=["obj"],
        )
        trainer = _make_trainer(is_global_zero=False)
        pl_module = SimpleNamespace(
            device=torch.device("cpu"),
            model_config=SimpleNamespace(use_grouppose_keypoints=False, num_classes=1),
        )
        callback.setup(trainer, pl_module, stage="test")
        callback.on_test_start(trainer, pl_module)
        callback.on_test_epoch_start(trainer, pl_module)
        outputs = {
            "results": [
                {
                    "boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]]),
                    "scores": torch.tensor([0.9]),
                    "labels": torch.tensor([0]),
                }
            ],
            "targets": [
                {
                    "boxes": torch.tensor([[0.05, 0.05, 0.1, 0.1]]),
                    "labels": torch.tensor([0]),
                    "orig_size": torch.tensor([100, 100]),
                }
            ],
        }
        callback.on_test_batch_end(trainer, pl_module, outputs, batch=None, batch_idx=0)
        callback.on_test_epoch_end(trainer, pl_module)

        all_reduce_spy.assert_called_once()
        assert callback.confusion_matrix is not None
        assert int(callback.confusion_matrix.matrix[0, 0]) == 2
        assert not (tmp_path / "confusion_matrix_test.csv").exists()
        assert not (tmp_path / "confusion_matrix_test.json").exists()
        assert not (tmp_path / "confusion_matrix_test.png").exists()
        assert not (tmp_path / "confusion_matrix_test_normalized.png").exists()

    def test_missing_matplotlib_skips_both_plots_with_single_warning(
        self, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        """When plot saving returns None, the callback skips the normalized plot without repeating calls."""
        plot_spy = mocker.patch(
            "rfdetr.training.callbacks.confusion_matrix.save_confusion_matrix_plot",
            return_value=None,
        )
        callback = ConfusionMatrixCallback(
            output_dir=tmp_path,
            save_outputs=True,
            print_table=False,
            fallback_class_names=["obj"],
        )
        trainer = _make_trainer(is_global_zero=True)
        pl_module = SimpleNamespace(model_config=SimpleNamespace(use_grouppose_keypoints=False, num_classes=1))

        callback.setup(trainer, pl_module, stage="test")
        callback.on_test_start(trainer, pl_module)
        callback.on_test_epoch_start(trainer, pl_module)
        outputs = {
            "results": [
                {
                    "boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]]),
                    "scores": torch.tensor([0.9]),
                    "labels": torch.tensor([0]),
                }
            ],
            "targets": [
                {
                    "boxes": torch.tensor([[0.05, 0.05, 0.1, 0.1]]),
                    "labels": torch.tensor([0]),
                    "orig_size": torch.tensor([100, 100]),
                }
            ],
        }
        callback.on_test_batch_end(trainer, pl_module, outputs, batch=None, batch_idx=0)
        callback.on_test_epoch_end(trainer, pl_module)

        plot_spy.assert_called_once()
        assert not (tmp_path / "confusion_matrix_test.csv").exists()
        assert (tmp_path / "confusion_matrix_test.json").exists()

    @_requires_matplotlib
    def test_val_and_test_in_same_output_dir_preserve_both_splits(self, tmp_path: Path) -> None:
        """Running val then test with the same output_dir writes separate JSON and PNG files without overwriting."""
        callback = ConfusionMatrixCallback(
            output_dir=tmp_path,
            save_outputs=True,
            print_table=False,
            fallback_class_names=["obj"],
        )
        trainer = _make_trainer(is_global_zero=True)
        pl_module = SimpleNamespace(model_config=SimpleNamespace(use_grouppose_keypoints=False, num_classes=1))
        val_outputs = {
            "results": [
                {
                    "boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]]),
                    "scores": torch.tensor([0.9]),
                    "labels": torch.tensor([0]),
                }
            ],
            "targets": [
                {
                    "boxes": torch.tensor([[0.05, 0.05, 0.1, 0.1]]),
                    "labels": torch.tensor([0]),
                    "orig_size": torch.tensor([100, 100]),
                }
            ],
        }
        test_outputs = {
            "results": [
                {
                    "boxes": torch.zeros((0, 4)),
                    "scores": torch.zeros((0,)),
                    "labels": torch.zeros((0,), dtype=torch.int64),
                }
            ],
            "targets": val_outputs["targets"],
        }

        callback.setup(trainer, pl_module, stage="validate")
        callback.on_validation_start(trainer, pl_module)
        callback.on_validation_epoch_start(trainer, pl_module)
        callback.on_validation_batch_end(trainer, pl_module, val_outputs, batch=None, batch_idx=0)
        callback.on_validation_epoch_end(trainer, pl_module)

        callback.setup(trainer, pl_module, stage="test")
        callback.on_test_start(trainer, pl_module)
        callback.on_test_epoch_start(trainer, pl_module)
        callback.on_test_batch_end(trainer, pl_module, test_outputs, batch=None, batch_idx=0)
        callback.on_test_epoch_end(trainer, pl_module)

        val_payload = json.loads((tmp_path / "confusion_matrix_val.json").read_text(encoding="utf-8"))
        test_payload = json.loads((tmp_path / "confusion_matrix_test.json").read_text(encoding="utf-8"))
        assert val_payload["split"] == "val"
        assert val_payload["matrix"] == [[1, 0], [0, 0]]
        assert test_payload["split"] == "test"
        assert test_payload["matrix"] == [[0, 1], [0, 0]]
        assert (tmp_path / "confusion_matrix_val.png").exists()
        assert (tmp_path / "confusion_matrix_val_normalized.png").exists()
        assert (tmp_path / "confusion_matrix_test.png").exists()
        assert (tmp_path / "confusion_matrix_test_normalized.png").exists()
        assert not (tmp_path / "confusion_matrix_val.csv").exists()
        assert not (tmp_path / "confusion_matrix_test.csv").exists()

    def test_coco_dataset_crowd_regions_ignore_in_crowd_predictions(self, tmp_path: Path) -> None:
        """Predictions inside COCO iscrowd=1 regions are ignored even after ConvertCoco strips crowd targets."""
        img_dir = tmp_path / "images"
        img_dir.mkdir()
        Image.new("RGB", (256, 128)).save(img_dir / "1.png")
        ann_file = tmp_path / "annotations.json"
        ann_file.write_text(
            json.dumps(
                {
                    "images": [{"id": 1, "file_name": "1.png", "width": 256, "height": 128}],
                    "categories": [{"id": 1, "name": "person", "supercategory": "person"}],
                    "annotations": [
                        {
                            "id": 1,
                            "image_id": 1,
                            "category_id": 1,
                            "bbox": [16, 16, 32, 32],
                            "area": 1024,
                            "iscrowd": 0,
                        },
                        {
                            "id": 2,
                            "image_id": 1,
                            "category_id": 1,
                            "bbox": [128, 16, 96, 96],
                            "area": 9216,
                            "iscrowd": 1,
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        with contextlib.redirect_stdout(io.StringIO()):
            dataset = CocoDetection(img_dir, ann_file, transforms=None, remap_category_ids=True)

        _, target = dataset[0]
        height, width = target["orig_size"].tolist()
        scale = torch.tensor([width, height, width, height], dtype=torch.float32)
        target["boxes"] = box_xyxy_to_cxcywh(target["boxes"]) / scale

        callback = ConfusionMatrixCallback(output_dir=tmp_path, save_outputs=False, print_table=False)
        datamodule = SimpleNamespace(_dataset_test=dataset, _dataset_val=dataset, class_names=["person"])
        trainer = _make_trainer(datamodule=datamodule, is_global_zero=True)
        pl_module = SimpleNamespace(model_config=SimpleNamespace(use_grouppose_keypoints=False, num_classes=1))

        callback.setup(trainer, pl_module, stage="test")
        callback.on_test_start(trainer, pl_module)
        callback.on_test_epoch_start(trainer, pl_module)
        outputs = {
            "results": [
                {
                    "boxes": torch.tensor([[16.0, 16.0, 48.0, 48.0], [144.0, 32.0, 176.0, 64.0]]),
                    "scores": torch.tensor([0.9, 0.85]),
                    "labels": torch.tensor([0, 0]),
                }
            ],
            "targets": [target],
        }
        callback.on_test_batch_end(trainer, pl_module, outputs, batch=None, batch_idx=0)
        callback.on_test_epoch_end(trainer, pl_module)

        assert callback.confusion_matrix is not None
        np.testing.assert_array_equal(
            callback.confusion_matrix.matrix,
            np.array([[1, 0], [0, 0]], dtype=np.int32),
        )
