# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Regression tests for the local COCO evaluator wrapper."""

import json
from pathlib import Path

import faster_coco_eval.core.mask as fce_mask
import numpy as np
import pycocotools.coco as pycoco
import pytest
import torch
from faster_coco_eval import COCO

from rfdetr.evaluation import coco_eval as coco_eval_module
from rfdetr.evaluation.coco_eval import CocoEvaluator


def _write_person_keypoint_coco(path: Path, *, include_num_keypoints: bool = True, keypoint_count: int = 17) -> None:
    """Write a minimal COCO keypoint annotation file.

    Examples:
        >>> import json, tempfile
        >>> from pathlib import Path
        >>> with tempfile.TemporaryDirectory() as d:
        ...     p = Path(d) / "ann.json"
        ...     _write_person_keypoint_coco(p, keypoint_count=3)
        ...     data = json.loads(p.read_text())
        ...     len(data["categories"][0]["keypoints"])
        3
    """
    if keypoint_count == 17:
        keypoints = [
            "nose",
            "left_eye",
            "right_eye",
            "left_ear",
            "right_ear",
            "left_shoulder",
            "right_shoulder",
            "left_elbow",
            "right_elbow",
            "left_wrist",
            "right_wrist",
            "left_hip",
            "right_hip",
            "left_knee",
            "right_knee",
            "left_ankle",
            "right_ankle",
        ]
    else:
        keypoints = [f"point_{idx}" for idx in range(keypoint_count)]
    coords = []
    for idx in range(len(keypoints)):
        coords.extend([20.0 + idx, 30.0 + idx, 2.0])
    annotation = {
        "id": 1,
        "image_id": 1,
        "category_id": 1,
        "bbox": [10.0, 20.0, 50.0, 60.0],
        "area": 3000.0,
        "iscrowd": 0,
        "keypoints": coords,
    }
    if include_num_keypoints:
        annotation["num_keypoints"] = len(keypoints)
    payload = {
        "images": [{"id": 1, "width": 100, "height": 100, "file_name": "image.jpg"}],
        "annotations": [annotation],
        "categories": [
            {
                "id": 1,
                "name": "person",
                "supercategory": "person",
                "keypoints": keypoints,
                "skeleton": [],
            }
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_mixed_keypoint_coco(path: Path) -> None:
    """Write a COCO keypoint file with two categories using different keypoint counts.

    Examples:
        >>> import json, tempfile
        >>> from pathlib import Path
        >>> with tempfile.TemporaryDirectory() as d:
        ...     p = Path(d) / "ann.json"
        ...     _write_mixed_keypoint_coco(p)
        ...     data = json.loads(p.read_text())
        ...     [len(cat["keypoints"]) for cat in data["categories"]]
        [4, 21]
    """
    categories = [
        {
            "id": 1,
            "name": "dart",
            "supercategory": "object",
            "keypoints": [f"dart_{idx}" for idx in range(4)],
            "skeleton": [],
        },
        {
            "id": 2,
            "name": "person",
            "supercategory": "person",
            "keypoints": [f"person_{idx}" for idx in range(21)],
            "skeleton": [],
        },
    ]
    annotations = []
    for annotation_id, (category_id, keypoint_count, x0, y0) in enumerate(
        [(1, 4, 10.0, 20.0), (2, 21, 50.0, 60.0)],
        start=1,
    ):
        keypoints = []
        for idx in range(keypoint_count):
            keypoints.extend([x0 + idx, y0 + idx, 2.0])
        annotations.append(
            {
                "id": annotation_id,
                "image_id": 1,
                "category_id": category_id,
                "bbox": [x0, y0, 20.0, 20.0],
                "area": 400.0,
                "iscrowd": 0,
                "keypoints": keypoints,
                "num_keypoints": keypoint_count,
            }
        )

    payload = {
        "images": [{"id": 1, "width": 100, "height": 100, "file_name": "image.jpg"}],
        "annotations": annotations,
        "categories": categories,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _gt_keypoint_prediction(coco_gt: COCO, num_keypoints: int = 17) -> dict:
    """Return a single-detection prediction for image 1 that reproduces the ground-truth keypoints.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as d:
        ...     p = Path(d) / "ann.json"
        ...     _write_person_keypoint_coco(p, keypoint_count=3)
        ...     _gt_keypoint_prediction(COCO(str(p)), 3)[1]["keypoints"].shape
        torch.Size([1, 3, 3])
    """
    keypoints = np.asarray(coco_gt.anns[1]["keypoints"], dtype=np.float32).reshape(1, num_keypoints, 3)
    return {
        1: {
            "boxes": torch.tensor([[10.0, 20.0, 60.0, 80.0]], dtype=torch.float32),
            "scores": torch.tensor([0.99], dtype=torch.float32),
            "labels": torch.tensor([0], dtype=torch.int64),
            "keypoints": torch.as_tensor(keypoints, dtype=torch.float32),
        }
    }


@pytest.mark.parametrize(
    ("coco_cls", "keypoint_count"),
    [
        pytest.param(COCO, 17, id="faster-coco-eval-coco17"),
        pytest.param(pycoco.COCO, 17, id="pycocotools-coco17"),
        pytest.param(COCO, 25, id="custom-25-keypoints"),
    ],
)
def test_coco_evaluator_keypoints_stats_are_finite(tmp_path: Path, coco_cls: type, keypoint_count: int) -> None:
    """Keypoint evaluation yields finite AP for faster-coco-eval and pycocotools COCO APIs and custom keypoint counts.

    The evaluator must not call faster-coco-eval's deprecated ``evaluateImg`` shim, accept the COCO API returned by
    torchvision datasets, and must not use COCO's fixed 17-keypoint OKS sigmas for custom-count datasets.
    """
    annotation_path = tmp_path / "keypoints_val.json"
    _write_person_keypoint_coco(annotation_path, keypoint_count=keypoint_count)
    coco_gt = coco_cls(str(annotation_path))
    coco_gt.label2cat = {0: 1}
    evaluator = CocoEvaluator(coco_gt, ["keypoints"])

    evaluator.update(_gt_keypoint_prediction(coco_gt, keypoint_count))
    evaluator.synchronize_between_processes()
    evaluator.accumulate()

    assert np.isfinite(evaluator.coco_eval["keypoints"].stats[0])


def test_coco_evaluator_keypoints_log_summary_false_suppresses_summary_rows(tmp_path: Path, mocker) -> None:
    """Keypoint accumulation should compute stats without AP/AR logger spam when summaries are disabled."""
    annotation_path = tmp_path / "person_keypoints_val2017.json"
    _write_person_keypoint_coco(annotation_path)
    coco_gt = COCO(str(annotation_path))
    coco_gt.label2cat = {0: 1}
    evaluator = CocoEvaluator(coco_gt, ["keypoints"], log_summary=False)
    evaluator.update(_gt_keypoint_prediction(coco_gt))
    info = mocker.patch.object(coco_eval_module.logger, "info")

    evaluator.synchronize_between_processes()
    evaluator.accumulate()

    info.assert_not_called()
    assert np.isfinite(evaluator.coco_eval["keypoints"].stats[0])


def test_coco_evaluator_warns_once_per_custom_keypoint_count(tmp_path: Path, mocker) -> None:
    """Repeated evaluator construction should not spam the same custom OKS fallback warning."""
    annotation_path = tmp_path / "custom_keypoints_val.json"
    _write_person_keypoint_coco(annotation_path, keypoint_count=25)
    coco_gt = COCO(str(annotation_path))

    coco_eval_module._WARNED_CUSTOM_KEYPOINT_OKS_COUNTS.clear()
    warning = mocker.patch.object(coco_eval_module.logger, "warning")
    try:
        CocoEvaluator(coco_gt, ["keypoints"])
        CocoEvaluator(coco_gt, ["keypoints"])
    finally:
        coco_eval_module._WARNED_CUSTOM_KEYPOINT_OKS_COUNTS.clear()

    warning.assert_called_once()


def test_coco_evaluator_rejects_mismatched_custom_oks_sigmas(tmp_path: Path) -> None:
    """Explicit OKS sigmas must match the dataset keypoint count."""
    annotation_path = tmp_path / "custom_keypoints_val.json"
    _write_person_keypoint_coco(annotation_path, keypoint_count=25)
    coco_gt = COCO(str(annotation_path))

    with pytest.raises(ValueError, match="keypoint_oks_sigmas length 17 does not match dataset keypoint count 25"):
        CocoEvaluator(coco_gt, ["keypoints"], keypoint_oks_sigmas=[0.05] * 17)


def test_coco_evaluator_keypoints_handles_mixed_counts_and_multi_instance_image(tmp_path: Path) -> None:
    """Mixed keypoint-count categories should evaluate by group instead of being skipped."""
    annotation_path = tmp_path / "mixed_keypoints_val.json"
    _write_mixed_keypoint_coco(annotation_path)
    coco_gt = COCO(str(annotation_path))
    coco_gt.label2cat = {0: 1, 1: 2}
    evaluator = CocoEvaluator(coco_gt, ["keypoints"], keypoint_oks_sigmas=[0.05] * 21)

    padded_keypoints = np.zeros((2, 21, 3), dtype=np.float32)
    for detection_idx, annotation in enumerate(coco_gt.dataset["annotations"]):
        keypoints = np.asarray(annotation["keypoints"], dtype=np.float32).reshape(-1, 3)
        padded_keypoints[detection_idx, : keypoints.shape[0]] = keypoints

    evaluator.update(
        {
            1: {
                "boxes": torch.tensor([[10.0, 20.0, 30.0, 40.0], [50.0, 60.0, 70.0, 80.0]], dtype=torch.float32),
                "scores": torch.tensor([0.99, 0.98], dtype=torch.float32),
                "labels": torch.tensor([0, 1], dtype=torch.int64),
                "keypoints": torch.as_tensor(padded_keypoints, dtype=torch.float32),
            }
        }
    )

    results = evaluator.coco_results["keypoints"]
    assert len(results) == 2
    assert len(results[0]["keypoints"]) == 4 * 3
    assert len(results[1]["keypoints"]) == 21 * 3

    evaluator.synchronize_between_processes()
    evaluator.accumulate()

    grouped_eval = evaluator.coco_eval["keypoints"]
    assert len(grouped_eval.evals) == 2
    stats = grouped_eval.stats
    assert stats.shape == (10,)
    assert np.isfinite(stats[0])


def test_coco_evaluator_backfills_missing_num_keypoints(tmp_path: Path) -> None:
    """Keypoint GT without `num_keypoints` should not be ignored during OKS evaluation."""
    annotation_path = tmp_path / "person_keypoints_val2017.json"
    _write_person_keypoint_coco(annotation_path, include_num_keypoints=False)
    coco_gt = COCO(str(annotation_path))
    assert "num_keypoints" not in coco_gt.anns[1]

    evaluator = CocoEvaluator(coco_gt, ["keypoints"])

    assert evaluator.coco_gt.anns[1]["num_keypoints"] == 17


def test_coco_evaluator_handles_empty_keypoint_predictions(tmp_path: Path) -> None:
    """Keypoint evaluation should handle images with no detections."""
    annotation_path = tmp_path / "person_keypoints_val2017.json"
    _write_person_keypoint_coco(annotation_path)
    coco_gt = COCO(str(annotation_path))
    evaluator = CocoEvaluator(coco_gt, ["keypoints"])

    evaluator.update(
        {
            1: {
                "boxes": torch.zeros((0, 4), dtype=torch.float32),
                "scores": torch.zeros((0,), dtype=torch.float32),
                "labels": torch.zeros((0,), dtype=torch.int64),
                "keypoints": torch.zeros((0, 17, 3), dtype=torch.float32),
            }
        }
    )
    evaluator.synchronize_between_processes()
    evaluator.accumulate()

    stats = evaluator.coco_eval["keypoints"].stats
    assert stats.shape == (10,)


class TestSynchronizeBetweenProcesses:
    """synchronize_between_processes() deduplicates DT when DDP padding repeats image_ids."""

    def _make_evaluator(self, tmp_path: Path) -> CocoEvaluator:
        """Return a single-annotation evaluator with label2cat identity mapping."""
        annotation_path = tmp_path / "kp.json"
        _write_person_keypoint_coco(annotation_path)
        coco_gt = COCO(str(annotation_path))
        coco_gt.label2cat = {0: 1}
        return CocoEvaluator(coco_gt, ["keypoints"])

    def _pred(self, image_id: int, score: float = 0.99) -> dict:
        """Single detection prediction dict for image_id."""
        kp = np.zeros((1, 17, 3), dtype=np.float32)
        return {
            image_id: {
                "boxes": torch.tensor([[10.0, 20.0, 60.0, 80.0]]),
                "scores": torch.tensor([score]),
                "labels": torch.tensor([0], dtype=torch.long),
                "keypoints": torch.as_tensor(kp),
            }
        }

    def test_single_gpu_no_dedup_needed(self, tmp_path: Path, mocker) -> None:
        """Single-GPU path (world_size=1): all_gather returns one-element list; all results preserved."""
        ev = self._make_evaluator(tmp_path)
        ev.update(self._pred(1))
        mocker.patch("rfdetr.evaluation.coco_eval.all_gather", side_effect=lambda x: [x])

        ev.synchronize_between_processes()

        assert ev.img_ids == [1]
        assert len(ev.coco_results["keypoints"]) == 1

    def test_no_overlap_across_ranks_all_results_kept(self, tmp_path: Path, mocker) -> None:
        """When image_ids are disjoint across ranks, all predictions are preserved."""
        ev = self._make_evaluator(tmp_path)
        rank0_results = [{"image_id": 1, "category_id": 1, "keypoints": [], "score": 0.9}]
        rank1_results = [{"image_id": 2, "category_id": 1, "keypoints": [], "score": 0.8}]
        ev.img_ids = [1]
        ev.coco_results["keypoints"] = rank0_results
        # all_gather is called twice: first for image ids, then for results (rank 0 list + rank 1 list, no overlap)
        mocker.patch("rfdetr.evaluation.coco_eval.all_gather", side_effect=[[[1], [2]], [rank0_results, rank1_results]])

        ev.synchronize_between_processes()

        assert sorted(ev.img_ids) == [1, 2]
        assert sorted(r["image_id"] for r in ev.coco_results["keypoints"]) == [1, 2]

    def test_ddp_padding_duplicate_image_id_deduped(self, tmp_path: Path, mocker) -> None:
        """DDP DistributedSampler padding: same image_id on two ranks → only rank-0 results kept."""
        ev = self._make_evaluator(tmp_path)
        # image_id=1 on BOTH ranks (padding), image_id=2 only on rank-1
        rank0_results = [{"image_id": 1, "category_id": 1, "keypoints": [0.9], "score": 0.9}]
        rank1_results = [
            {"image_id": 1, "category_id": 1, "keypoints": [0.9], "score": 0.9},  # duplicate
            {"image_id": 2, "category_id": 1, "keypoints": [0.5], "score": 0.8},
        ]
        mocker.patch(
            "rfdetr.evaluation.coco_eval.all_gather", side_effect=[[[1], [1, 2]], [rank0_results, rank1_results]]
        )

        ev.synchronize_between_processes()

        assert sorted(ev.img_ids) == [1, 2]
        image_ids_in_results = [r["image_id"] for r in ev.coco_results["keypoints"]]
        # image_id=1 from rank-0 only (not duplicated), image_id=2 from rank-1
        assert image_ids_in_results.count(1) == 1, "image_id=1 must appear exactly once (no DDP duplicate)"
        assert image_ids_in_results.count(2) == 1

    def test_ddp_padding_rank0_predictions_chosen_over_rank1(self, tmp_path: Path, mocker) -> None:
        """When image_id appears on rank-0 and rank-1, rank-0's prediction is kept (first-wins)."""
        ev = self._make_evaluator(tmp_path)
        rank0_results = [{"image_id": 1, "category_id": 1, "keypoints": [], "score": 0.9}]
        rank1_results = [{"image_id": 1, "category_id": 1, "keypoints": [], "score": 0.5}]
        mocker.patch("rfdetr.evaluation.coco_eval.all_gather", side_effect=[[[1], [1]], [rank0_results, rank1_results]])

        ev.synchronize_between_processes()

        assert len(ev.coco_results["keypoints"]) == 1
        assert ev.coco_results["keypoints"][0]["score"] == pytest.approx(0.9), "rank-0 prediction must win"

    def test_multiple_detections_same_image_all_kept(self, tmp_path: Path, mocker) -> None:
        """Multiple DT per image (multi-instance) on the owning rank are all preserved."""
        ev = self._make_evaluator(tmp_path)
        # rank-0 has 3 detections for image_id=1 (3 distinct instances)
        rank0_results = [
            {"image_id": 1, "category_id": 1, "keypoints": [], "score": score} for score in (0.9, 0.8, 0.7)
        ]
        mocker.patch("rfdetr.evaluation.coco_eval.all_gather", side_effect=[[[1]], [rank0_results]])

        ev.synchronize_between_processes()

        assert len(ev.coco_results["keypoints"]) == 3, "all 3 per-image detections must be kept"


class TestPrepareForCocoSegmentation:
    """Segmentation results carry the COCO RLE of each thresholded mask."""

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bool])
    def test_rle_matches_per_mask_encoding(self, tmp_path: Path, dtype: torch.dtype) -> None:
        """Each result's RLE equals encoding its own mask, thresholded at 0.5, on its own.

        Masks arrive as probabilities or booleans in ``(N, 1, H, W)``; the stack includes an empty and a full mask, the
        two edge cases of COCO run-length encoding, so encoding the whole stack at once must not shift any run.
        """
        annotation_path = tmp_path / "kp.json"
        _write_person_keypoint_coco(annotation_path)
        coco_gt = COCO(str(annotation_path))
        coco_gt.label2cat = {0: 1}
        evaluator = CocoEvaluator(coco_gt, ["segm"])
        probabilities = torch.rand((4, 1, 23, 17), generator=torch.Generator().manual_seed(0))
        probabilities[1] = 0.0
        probabilities[2] = 1.0
        masks = probabilities.to(dtype) if dtype == torch.bool else probabilities
        expected = [
            fce_mask.encode(np.array(mask[0, :, :, None], dtype=np.uint8, order="F"))[0]["counts"]
            for mask in (masks > 0.5).numpy()
        ]

        results = evaluator.prepare_for_coco_segmentation(
            {1: {"scores": torch.full((4,), 0.9), "labels": torch.zeros(4, dtype=torch.int64), "masks": masks}}
        )

        assert [result["segmentation"]["counts"] for result in results] == [counts.decode() for counts in expected]


def test_coco_evaluator_skips_unmapped_labels_when_label2cat_is_present(tmp_path: Path) -> None:
    """A non-identity label2cat map should not fall back to raw category IDs for unmapped labels."""
    annotation_path = tmp_path / "person_keypoints_val2017.json"
    _write_person_keypoint_coco(annotation_path)
    coco_gt = COCO(str(annotation_path))
    coco_gt.label2cat = {1: 1}
    evaluator = CocoEvaluator(coco_gt, ["keypoints"])
    keypoints = np.asarray(coco_gt.anns[1]["keypoints"], dtype=np.float32).reshape(1, 17, 3)

    evaluator.update(
        {
            1: {
                "boxes": torch.tensor(
                    [[10.0, 20.0, 60.0, 80.0], [10.0, 20.0, 60.0, 80.0]],
                    dtype=torch.float32,
                ),
                "scores": torch.tensor([0.99, 0.98], dtype=torch.float32),
                "labels": torch.tensor([0, 1], dtype=torch.int64),
                "keypoints": torch.as_tensor(np.concatenate([keypoints, keypoints], axis=0), dtype=torch.float32),
            }
        }
    )

    results = evaluator.coco_results["keypoints"]
    assert len(results) == 1
    assert results[0]["category_id"] == 1


def test_patched_pycocotools_summarize_raises_on_unknown_iou_type(mocker) -> None:
    """patched_pycocotools_summarize raises ValueError for an unrecognised iouType."""
    mock_eval = mocker.MagicMock()
    mock_eval.eval = {"precision": np.zeros((1, 1, 1, 1, 1)), "recall": np.zeros((1, 1, 1, 1))}
    mock_eval.params.iouType = "custom"

    with pytest.raises(ValueError, match="Unknown iou type custom"):
        coco_eval_module.patched_pycocotools_summarize(mock_eval)


def _make_bbox_gt(annotation_ids: list, coco_cls: type = COCO) -> COCO:
    """Build an in-memory ground truth with one 40x40 box per image, numbering images from 1.

    Args:
        annotation_ids: Annotation id of each box, in image order.
        coco_cls: COCO API class that indexes the ground truth.

    Returns:
        Indexed ground truth with ``len(annotation_ids)`` images and annotations.

    Examples:
        >>> coco_gt = _make_bbox_gt([0, 5])
        >>> sorted(coco_gt.anns)
        [0, 5]
    """
    coco_gt = coco_cls()
    coco_gt.dataset = {
        "images": [{"id": index + 1, "width": 100, "height": 100} for index in range(len(annotation_ids))],
        "categories": [{"id": 1, "name": "object"}],
        "annotations": [
            {
                "id": annotation_id,
                "image_id": index + 1,
                "category_id": 1,
                "bbox": [10.0, 10.0, 40.0, 40.0],
                "area": 1600.0,
                "iscrowd": 0,
            }
            for index, annotation_id in enumerate(annotation_ids)
        ],
    }
    coco_gt.createIndex()
    return coco_gt


def _perfect_bbox_predictions(num_images: int) -> dict:
    """Return one perfect detection per image for a ground truth made by ``_make_bbox_gt``.

    Args:
        num_images: Number of images, numbered from 1.

    Returns:
        Evaluator predictions keyed by image id.

    Examples:
        >>> sorted(_perfect_bbox_predictions(2))
        [1, 2]
    """
    return {
        image_id: {
            "boxes": torch.tensor([[10.0, 10.0, 50.0, 50.0]]),
            "scores": torch.tensor([0.99]),
            "labels": torch.tensor([1]),
        }
        for image_id in range(1, num_images + 1)
    }


class TestZeroAnnotationId:
    """Ground-truth annotation id 0 is scored by every iou type instead of counting as a false positive."""

    @pytest.mark.parametrize("coco_cls", [COCO, pycoco.COCO], ids=["faster-coco-eval", "pycocotools"])
    def test_bbox_perfect_prediction_for_annotation_id_zero_scores_full_ap(self, coco_cls: type) -> None:
        """A perfect box for annotation 0 scores AP 1.0, as for a YOLO-built pycocotools ground truth."""
        coco_gt = _make_bbox_gt([0, 1, 2, 3], coco_cls)
        evaluator = CocoEvaluator(coco_gt, ["bbox"], log_summary=False)

        evaluator.update(_perfect_bbox_predictions(4))
        evaluator.synchronize_between_processes()
        evaluator.accumulate()

        assert evaluator.coco_eval["bbox"].stats[0] == pytest.approx(1.0, abs=1e-3)

    def test_ids_without_zero_stay_unchanged(self) -> None:
        """A ground truth with no id 0 reaches the evaluator with its ids untouched."""
        coco_gt = _make_bbox_gt([1, 2, 3])

        evaluator = CocoEvaluator(coco_gt, ["bbox"], log_summary=False)

        assert sorted(evaluator.coco_gt.anns) == [1, 2, 3]

    def test_id_zero_gets_one_above_the_largest_id(self) -> None:
        """With gaps in the numbering the fresh id is the largest id plus one, and no other id moves."""
        coco_gt = _make_bbox_gt([0, 5, 9])

        evaluator = CocoEvaluator(coco_gt, ["bbox"], log_summary=False)

        assert sorted(evaluator.coco_gt.anns) == [5, 9, 10]

    def test_numpy_integer_ids_are_renumbered_like_python_integers(self) -> None:
        """NumPy ids count both as zero and as the largest id, so no annotation collapses into another."""
        coco_gt = _make_bbox_gt([0, 1])
        coco_gt.dataset["annotations"][0]["id"] = np.int64(0)
        coco_gt.dataset["annotations"][1]["id"] = np.int64(1)

        evaluator = CocoEvaluator(coco_gt, ["bbox"], log_summary=False)

        assert sorted(evaluator.coco_gt.anns) == [1, 2]

    def test_callers_ground_truth_keeps_id_zero(self) -> None:
        """Renumbering touches the evaluator's own copy; the caller's ground truth keeps id 0."""
        coco_gt = _make_bbox_gt([0, 1])

        CocoEvaluator(coco_gt, ["bbox"], log_summary=False)

        assert sorted(coco_gt.anns) == [0, 1]


def test_coco_evaluator_copies_pycocotools_dataset_once(mocker) -> None:
    """Converting a pycocotools COCO ground truth must not deepcopy its dataset twice."""
    coco_gt = _make_bbox_gt([0, 1], pycoco.COCO)
    deepcopy_spy = mocker.spy(coco_eval_module.copy, "deepcopy")

    evaluator = CocoEvaluator(coco_gt, ["bbox"], log_summary=False)

    assert sorted(coco_gt.anns) == [0, 1]
    assert sorted(evaluator.coco_gt.anns) == [1, 2]
    assert deepcopy_spy.call_count == 1


def test_filter_coco_by_category_ids_skips_dropped_annotations_during_deepcopy(tmp_path: Path, mocker) -> None:
    """Filtering by category must drop excluded annotations before deepcopying the dataset."""
    annotation_path = tmp_path / "mixed_keypoints_val.json"
    _write_mixed_keypoint_coco(annotation_path)
    coco_gt = COCO(str(annotation_path))
    deepcopy_spy = mocker.spy(coco_eval_module.copy, "deepcopy")

    filtered = coco_eval_module._filter_coco_by_category_ids(coco_gt, [1])

    assert deepcopy_spy.call_count == 1
    copied_input = deepcopy_spy.call_args.args[0]
    assert [cat["id"] for cat in copied_input["categories"]] == [1]
    assert [ann["category_id"] for ann in copied_input["annotations"]] == [1]
    assert [cat["id"] for cat in filtered.dataset["categories"]] == [1]
    assert [ann["category_id"] for ann in filtered.dataset["annotations"]] == [1]
    # Caller's ground truth stays isolated from mutations to the filtered copy.
    filtered.dataset["annotations"][0]["area"] = -1.0
    assert coco_gt.dataset["annotations"][0]["area"] != -1.0
