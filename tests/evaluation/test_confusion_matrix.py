# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Unit tests for confusion matrix computation, formatting, plotting, and persistence."""

from __future__ import annotations

import csv
import io
import json
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from pytest_mock import MockerFixture
from supervision import ConfusionMatrix
from supervision.metrics.core import MetricTarget

from rfdetr.datasets.coco import CrowdRegion
from rfdetr.evaluation.confusion_matrix import (
    compute_batch_confusion_matrix,
    normalize_confusion_matrix,
    print_confusion_matrix_table,
    render_confusion_matrix_text,
    resolve_confusion_matrix_classes,
    save_confusion_matrix_csv,
    save_confusion_matrix_json,
    save_confusion_matrix_plot,
    validate_confusion_matrix_thresholds,
)
from tests._markers import _requires_matplotlib


class TestValidateConfusionMatrixThresholds:
    """Validation of confidence and IoU thresholds for confusion matrix generation."""

    @pytest.mark.parametrize(
        ("conf", "iou", "expected"),
        [
            (0.0, 0.0, (0.0, 0.0)),
            (0.5, 0.5, (0.5, 0.5)),
            (1, 1.0, (1.0, 1.0)),
        ],
    )
    def test_valid_thresholds_are_returned_as_floats(
        self, conf: float, iou: float, expected: tuple[float, float]
    ) -> None:
        """Valid real numbers in [0.0, 1.0] are accepted and converted to float."""
        assert validate_confusion_matrix_thresholds(conf, iou) == expected

    @pytest.mark.parametrize(
        ("conf", "iou"),
        [
            pytest.param(-0.1, 0.5, id="conf-negative"),
            pytest.param(1.1, 0.5, id="conf-above-one"),
            pytest.param(0.5, -0.01, id="iou-negative"),
            pytest.param(0.5, 1.2, id="iou-above-one"),
            pytest.param(float("nan"), 0.5, id="conf-nan"),
            pytest.param(0.5, float("inf"), id="iou-inf"),
            pytest.param(True, 0.5, id="conf-bool"),
            pytest.param(0.5, False, id="iou-bool"),
            pytest.param("0.5", 0.5, id="conf-str"),
        ],
    )
    def test_invalid_thresholds_raise_value_error(self, conf: Any, iou: Any) -> None:
        """Booleans, non-numeric values, non-finite values, and out-of-range thresholds raise ValueError."""
        with pytest.raises(ValueError):
            validate_confusion_matrix_thresholds(conf, iou)


class TestResolveConfusionMatrixClasses:
    """Resolution of ordered class names and dense matrix indices."""

    def test_sparse_category_ids_are_sorted_and_mapped_densely(self) -> None:
        """Sparse COCO category IDs map to contiguous 0..N-1 matrix indices in sorted order."""
        classes, id_to_index = resolve_confusion_matrix_classes({18: "dog", 1: "person", 3: "car"})
        assert classes == ["person", "car", "dog"]
        assert id_to_index == {1: 0, 3: 1, 18: 2}

    def test_empty_mapping_falls_back_to_num_classes(self) -> None:
        """When no category mapping exists, numeric string labels are generated from num_classes."""
        classes, id_to_index = resolve_confusion_matrix_classes({}, num_classes=3)
        assert classes == ["0", "1", "2"]
        assert id_to_index == {0: 0, 1: 1, 2: 2}

    def test_empty_mapping_without_num_classes_returns_empty(self) -> None:
        """When neither category mapping nor num_classes is provided, empty structures are returned."""
        assert resolve_confusion_matrix_classes({}, num_classes=None) == ([], {})


class TestComputeBatchConfusionMatrix:
    """Batch confusion matrix calculation for boxes, masks, crowds, and mismatched heads."""

    def test_counts_tp_confusion_fp_and_fn_accurately(self) -> None:
        """Matched TP, cross-class confusion, unmatched FP, and missed FN land in their exact matrix cells."""
        # Image size 100x100:
        # GT 0: class 0 at [0, 0, 20, 20] -> matched by pred 0 (class 0, score 0.9) => TP[0, 0] += 1
        # GT 1: class 1 at [50, 50, 70, 70] -> matched by pred 1 (class 0, score 0.8) => confused[1, 0] += 1
        # GT 2: class 1 at [80, 80, 90, 90] -> unmatched (pred 2 below conf_threshold) => FN[1, 2] += 1
        # Pred 3: class 1 at [25, 25, 35, 35] (score 0.7) -> unmatched => FP[2, 1] += 1
        pred = {
            "boxes": torch.tensor(
                [
                    [0.0, 0.0, 20.0, 20.0],
                    [50.0, 50.0, 70.0, 70.0],
                    [80.0, 80.0, 90.0, 90.0],
                    [25.0, 25.0, 35.0, 35.0],
                ]
            ),
            "scores": torch.tensor([0.9, 0.8, 0.2, 0.7]),
            "labels": torch.tensor([0, 0, 1, 1]),
        }
        target = {
            "boxes": torch.tensor(
                [
                    [0.10, 0.10, 0.20, 0.20],
                    [0.60, 0.60, 0.20, 0.20],
                    [0.85, 0.85, 0.10, 0.10],
                ]
            ),
            "labels": torch.tensor([0, 1, 1]),
            "orig_size": torch.tensor([100, 100]),
        }
        matrix = compute_batch_confusion_matrix(
            [pred],
            [target],
            classes=["cat", "dog"],
            id_to_index={0: 0, 1: 1},
            conf_threshold=0.5,
            iou_threshold=0.5,
        )
        expected = np.array(
            [
                [1, 0, 0],  # true cat: 1 pred cat
                [1, 0, 1],  # true dog: 1 pred cat (confused), 1 FN
                [0, 1, 0],  # FP: 1 pred dog
            ],
            dtype=np.int32,
        )
        np.testing.assert_array_equal(matrix, expected)

    def test_iscrowd_targets_are_ignored(self) -> None:
        """Ground-truth boxes marked with iscrowd=1 do not produce false negatives."""
        pred = {
            "boxes": torch.zeros((0, 4)),
            "scores": torch.zeros((0,)),
            "labels": torch.zeros((0,), dtype=torch.int64),
        }
        target = {
            "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]]),
            "labels": torch.tensor([0]),
            "iscrowd": torch.tensor([1]),
            "orig_size": torch.tensor([100, 100]),
        }
        matrix = compute_batch_confusion_matrix(
            [pred],
            [target],
            classes=["cat"],
            id_to_index={0: 0},
        )
        np.testing.assert_array_equal(matrix, np.zeros((2, 2), dtype=np.int32))

    def test_iscrowd_prediction_of_same_class_is_ignored_not_fp(self) -> None:
        """Predictions inside a same-class iscrowd=1 box are ignored instead of inflating FP."""
        # 100x100 image: one non-crowd person at [0, 0, 20, 20], one large person crowd at [40, 40, 100, 100].
        # Pred 0 matches non-crowd person (TP); Pred 1 is inside the crowd (ignored); Pred 2 is background (FP).
        pred = {
            "boxes": torch.tensor(
                [
                    [0.0, 0.0, 20.0, 20.0],
                    [50.0, 50.0, 70.0, 70.0],
                    [0.0, 80.0, 15.0, 95.0],
                ]
            ),
            "scores": torch.tensor([0.9, 0.85, 0.8]),
            "labels": torch.tensor([0, 0, 0]),
        }
        target = {
            "boxes": torch.tensor([[0.10, 0.10, 0.20, 0.20], [0.70, 0.70, 0.60, 0.60]]),
            "labels": torch.tensor([0, 0]),
            "iscrowd": torch.tensor([0, 1]),
            "orig_size": torch.tensor([100, 100]),
        }
        matrix = compute_batch_confusion_matrix(
            [pred],
            [target],
            classes=["person"],
            id_to_index={0: 0},
        )
        np.testing.assert_array_equal(matrix, np.array([[1, 0], [1, 0]], dtype=np.int32))

    def test_iscrowd_prediction_of_different_class_counts_as_fp(self) -> None:
        """Predictions inside a crowd region of another class still count as false positives."""
        pred = {
            "boxes": torch.tensor([[50.0, 50.0, 70.0, 70.0]]),
            "scores": torch.tensor([0.9]),
            "labels": torch.tensor([1]),
        }
        target = {
            "boxes": torch.tensor([[0.70, 0.70, 0.60, 0.60]]),
            "labels": torch.tensor([0]),
            "iscrowd": torch.tensor([1]),
            "orig_size": torch.tensor([100, 100]),
        }
        matrix = compute_batch_confusion_matrix(
            [pred],
            [target],
            classes=["person", "car"],
            id_to_index={0: 0, 1: 1},
        )
        expected = np.array(
            [
                [0, 0, 0],
                [0, 0, 0],
                [0, 1, 0],
            ],
            dtype=np.int32,
        )
        np.testing.assert_array_equal(matrix, expected)

    def test_non_crowd_gt_takes_priority_over_crowd_region(self) -> None:
        """A prediction matching a non-crowd GT still counts as TP even if it also overlaps a crowd box."""
        pred = {
            "boxes": torch.tensor([[40.0, 40.0, 60.0, 60.0]]),
            "scores": torch.tensor([0.95]),
            "labels": torch.tensor([0]),
        }
        target = {
            "boxes": torch.tensor([[0.50, 0.50, 0.20, 0.20], [0.60, 0.60, 0.60, 0.60]]),
            "labels": torch.tensor([0, 0]),
            "iscrowd": torch.tensor([0, 1]),
            "orig_size": torch.tensor([100, 100]),
        }
        matrix = compute_batch_confusion_matrix(
            [pred],
            [target],
            classes=["person"],
            id_to_index={0: 0},
        )
        np.testing.assert_array_equal(matrix, np.array([[1, 0], [0, 0]], dtype=np.int32))

    def test_crowd_regions_param_ignores_in_crowd_predictions(self) -> None:
        """External CrowdRegion annotations ignore overlapping unmatched same-class predictions."""
        pred = {
            "boxes": torch.tensor([[144.0, 32.0, 176.0, 64.0]]),
            "scores": torch.tensor([0.9]),
            "labels": torch.tensor([1]),
        }
        target = {
            "boxes": torch.zeros((0, 4)),
            "labels": torch.zeros((0,), dtype=torch.int64),
            "orig_size": torch.tensor([128, 256]),
        }
        crowd = CrowdRegion(label=1, box=(128.0, 16.0, 224.0, 112.0), segmentation=None)
        matrix = compute_batch_confusion_matrix(
            [pred],
            [target],
            classes=["person"],
            id_to_index={1: 0},
            crowd_regions=[[crowd]],
        )
        np.testing.assert_array_equal(matrix, np.zeros((2, 2), dtype=np.int32))

    def test_iscrowd_mask_ignores_overlapping_same_class_mask_prediction(self) -> None:
        """With use_masks=True, a predicted mask inside an iscrowd=1 mask is ignored instead of FP."""
        crowd_mask = torch.zeros((1, 10, 10), dtype=torch.bool)
        crowd_mask[0, 2:10, 2:10] = True
        pred_mask = torch.zeros((1, 1, 10, 10), dtype=torch.bool)
        pred_mask[0, 0, 4:7, 4:7] = True

        pred = {
            "boxes": torch.tensor([[4.0, 4.0, 7.0, 7.0]]),
            "scores": torch.tensor([0.9]),
            "labels": torch.tensor([0]),
            "masks": pred_mask,
        }
        target = {
            "boxes": torch.tensor([[0.6, 0.6, 0.8, 0.8]]),
            "labels": torch.tensor([0]),
            "iscrowd": torch.tensor([1]),
            "masks": crowd_mask,
            "orig_size": torch.tensor([10, 10]),
        }
        matrix = compute_batch_confusion_matrix(
            [pred],
            [target],
            classes=["person"],
            id_to_index={0: 0},
            use_masks=True,
        )
        np.testing.assert_array_equal(matrix, np.zeros((2, 2), dtype=np.int32))

    def test_unmapped_prediction_class_ids_are_filtered_safely(self) -> None:
        """Predictions whose class ID is absent from id_to_index are ignored instead of raising."""
        pred = {
            "boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]]),
            "scores": torch.tensor([0.9, 0.9]),
            "labels": torch.tensor([0, 99]),
        }
        target = {
            "boxes": torch.tensor([[0.05, 0.05, 0.1, 0.1]]),
            "labels": torch.tensor([0]),
            "orig_size": torch.tensor([100, 100]),
        }
        matrix = compute_batch_confusion_matrix(
            [pred],
            [target],
            classes=["cat"],
            id_to_index={0: 0},
        )
        np.testing.assert_array_equal(matrix, np.array([[1, 0], [0, 0]], dtype=np.int32))

    def test_mask_matching_distinguishes_non_overlapping_masks_sharing_a_box(self) -> None:
        """With use_masks=True, masks sharing a bounding box but occupying disjoint pixels do not match."""
        gt_mask = torch.zeros((1, 10, 10), dtype=torch.bool)
        gt_mask[0, :, :5] = True
        pred_mask = torch.zeros((1, 1, 10, 10), dtype=torch.bool)
        pred_mask[0, 0, :, 5:] = True

        pred = {
            "boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]]),
            "scores": torch.tensor([0.9]),
            "labels": torch.tensor([0]),
            "masks": pred_mask,
        }
        target = {
            "boxes": torch.tensor([[0.5, 0.5, 1.0, 1.0]]),
            "labels": torch.tensor([0]),
            "masks": gt_mask,
            "orig_size": torch.tensor([10, 10]),
        }
        matrix = compute_batch_confusion_matrix(
            [pred],
            [target],
            classes=["cell"],
            id_to_index={0: 0},
            use_masks=True,
        )
        expected = np.array([[0, 1], [1, 0]], dtype=np.int32)
        np.testing.assert_array_equal(matrix, expected)

    def test_mismatched_batch_lengths_raise_value_error(self) -> None:
        """Passing different numbers of predictions and targets raises ValueError."""
        with pytest.raises(ValueError, match="same length"):
            compute_batch_confusion_matrix([], [{}], classes=["cat"], id_to_index={0: 0})


class TestConfusionMatrixOutputs:
    """Saving CSV, JSON, PNG plot, and printing terminal confusion matrix tables."""

    @staticmethod
    def _sample_cm() -> ConfusionMatrix:
        """Return a small populated ConfusionMatrix fixture."""
        return ConfusionMatrix(
            matrix=np.array([[3, 1, 0], [0, 2, 2], [1, 0, 0]], dtype=np.int32),
            classes=["cat", "dog"],
            conf_threshold=0.5,
            iou_threshold=0.5,
            metric_target=MetricTarget.BOXES,
        )

    def test_normalize_confusion_matrix_divides_non_empty_rows(self) -> None:
        """Row normalization divides populated rows by their row sum and leaves empty rows zero."""
        raw = np.array([[3, 1, 0], [0, 2, 2], [0, 0, 0]], dtype=np.int32)
        normalized = normalize_confusion_matrix(raw)
        np.testing.assert_allclose(normalized, [[0.75, 0.25, 0.0], [0.0, 0.5, 0.5], [0.0, 0.0, 0.0]])

    def test_save_confusion_matrix_csv_writes_labeled_counts(self, tmp_path: Path) -> None:
        """CSV export contains header labels and exact integer counts for every row."""
        cm = self._sample_cm()
        csv_path = save_confusion_matrix_csv(cm, tmp_path / "confusion_matrix.csv")

        assert csv_path.exists()
        with csv_path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.reader(handle))
        assert rows == [
            ["true\\pred", "cat", "dog", "FN"],
            ["cat", "3", "1", "0"],
            ["dog", "0", "2", "2"],
            ["FP", "1", "0", "0"],
        ]

    def test_save_confusion_matrix_json_writes_metadata_and_matrices(self, tmp_path: Path) -> None:
        """JSON export writes classes, thresholds, raw matrix, and normalized matrix."""
        cm = self._sample_cm()
        json_path = save_confusion_matrix_json(cm, tmp_path / "confusion_matrix.json")

        payload = json.loads(json_path.read_text(encoding="utf-8"))
        assert payload["classes"] == ["cat", "dog"]
        assert payload["x_labels"] == ["cat", "dog", "FN"]
        assert payload["y_labels"] == ["cat", "dog", "FP"]
        assert payload["conf_threshold"] == 0.5
        assert payload["iou_threshold"] == 0.5
        assert "normalize" not in payload
        assert "split" not in payload
        assert payload["metric_target"] == "boxes"
        assert payload["matrix"] == [[3, 1, 0], [0, 2, 2], [1, 0, 0]]
        assert payload["normalized_matrix"][0] == pytest.approx([0.75, 0.25, 0.0])

    def test_save_confusion_matrix_json_records_split_when_provided(self, tmp_path: Path) -> None:
        """Passing split to save_confusion_matrix_json records it in the JSON metadata."""
        cm = self._sample_cm()
        json_path = save_confusion_matrix_json(cm, tmp_path / "confusion_matrix_val.json", split="val")

        payload = json.loads(json_path.read_text(encoding="utf-8"))
        assert payload["split"] == "val"

    @_requires_matplotlib
    @pytest.mark.parametrize("normalize", [False, True])
    def test_save_confusion_matrix_plot_creates_png(self, tmp_path: Path, normalize: bool) -> None:
        """Plot export writes a non-empty PNG file for both raw counts and normalized proportions."""
        cm = self._sample_cm()
        plot_path = save_confusion_matrix_plot(
            cm,
            tmp_path / f"cm_{normalize}.png",
            normalize=normalize,
            title="Test CM",
        )
        assert plot_path is not None
        assert plot_path.exists()
        assert plot_path.stat().st_size > 0

    @_requires_matplotlib
    def test_save_confusion_matrix_plot_handles_all_zero_matrix_without_warning(self, tmp_path: Path) -> None:
        """An all-zero confusion matrix plots cleanly without RuntimeWarning from np.nanmax."""
        empty_cm = ConfusionMatrix(
            matrix=np.zeros((3, 3), dtype=np.int32),
            classes=["cat", "dog"],
            conf_threshold=0.5,
            iou_threshold=0.5,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            plot_path = save_confusion_matrix_plot(empty_cm, tmp_path / "empty_cm.png")

        assert plot_path is not None and plot_path.exists()
        assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]

    def test_save_confusion_matrix_plot_warns_when_matplotlib_missing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
    ) -> None:
        """Missing matplotlib logs a warning with install hint and returns None without raising."""
        monkeypatch.setitem(sys.modules, "matplotlib", None)
        warn_spy = mocker.patch("rfdetr.evaluation.confusion_matrix.logger.warning")

        result = save_confusion_matrix_plot(self._sample_cm(), tmp_path / "cm.png")

        assert result is None
        warn_spy.assert_called_once()
        assert "matplotlib" in warn_spy.call_args.args[0]

    def test_print_confusion_matrix_table_handles_hostile_rich_markup_names(self, mocker: MockerFixture) -> None:
        """Class names containing Rich markup characters render verbatim without MarkupError."""
        from rich.console import Console

        console = Console(file=io.StringIO(), width=160, color_system=None)
        mocker.patch("rfdetr.evaluation.confusion_matrix._get_rich_console", return_value=console)
        cm = ConfusionMatrix(
            matrix=np.array([[2, 0, 0], [1, 1, 0], [0, 0, 0]], dtype=np.int32),
            classes=["sign[/]", "helmet[red]"],
            conf_threshold=0.5,
            iou_threshold=0.5,
        )
        trainer = SimpleNamespace(is_global_zero=True)

        print_confusion_matrix_table(cm, trainer=trainer, normalize=False, split="val")

        output = console.file.getvalue()
        assert "sign[/]" in output
        assert "helmet[red]" in output

    def test_print_confusion_matrix_table_skips_non_zero_ranks(self, mocker: MockerFixture) -> None:
        """Non-global-zero ranks do not print duplicate confusion matrix tables."""
        get_console = mocker.patch("rfdetr.evaluation.confusion_matrix._get_rich_console")
        trainer = SimpleNamespace(is_global_zero=False)

        print_confusion_matrix_table(self._sample_cm(), trainer=trainer)

        get_console.assert_not_called()

    def test_render_confusion_matrix_text_switches_to_summary_for_many_classes(self) -> None:
        """Datasets exceeding max_full_classes render a per-class TP/FP/FN summary instead of an NxN grid."""
        num_classes = 25
        classes = [f"cls_{idx}" for idx in range(num_classes)]
        matrix = np.zeros((num_classes + 1, num_classes + 1), dtype=np.int32)
        matrix[0, 0] = 4
        matrix[0, 1] = 2
        cm = ConfusionMatrix(matrix=matrix, classes=classes, conf_threshold=0.5, iou_threshold=0.5)

        rendered = render_confusion_matrix_text(cm, split="test", max_full_classes=20)

        assert "Top Confused" in rendered
        assert "cls_1 (2)" in rendered

    def test_print_confusion_matrix_table_falls_back_when_rich_missing(self, mocker: MockerFixture) -> None:
        """When Rich is unavailable, the plain-text confusion matrix is logged instead."""
        mocker.patch("rfdetr.evaluation.confusion_matrix._IS_RICH_AVAILABLE", False)
        info_spy = mocker.patch("rfdetr.evaluation.confusion_matrix.logger.info")

        print_confusion_matrix_table(self._sample_cm(), trainer=SimpleNamespace(is_global_zero=True), split="val")

        info_spy.assert_called_once()
        assert "Val Confusion Matrix" in info_spy.call_args.args[1]
