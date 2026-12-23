# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Per-image false-positive and false-negative matching utilities."""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torchvision.ops import box_iou

from rfdetr.evaluation.matching import _compute_mask_iou

_EMPTY_BOXES = np.zeros((0, 4), dtype=np.float32)
_EMPTY_LABELS = np.zeros((0,), dtype=np.int64)
_EMPTY_SCORES = np.zeros((0,), dtype=np.float32)


@dataclass(frozen=True)
class ImageFPFNResult:
    """Per-image detection matching split into TP, FP, matched GT, and FN arrays.

    All box arrays have shape ``(N, 4)`` in absolute ``xyxy`` pixel coordinates. Crowd ground-truth
    annotations (``iscrowd=1``) are excluded from both matched GT and FN arrays; unmatched
    predictions overlapping a same-class crowd region at or above ``iou_threshold`` are ignored
    rather than counted as false positives.
    """

    tp_boxes: NDArray[np.float32]
    tp_labels: NDArray[np.int64]
    tp_scores: NDArray[np.float32]
    fp_boxes: NDArray[np.float32]
    fp_labels: NDArray[np.int64]
    fp_scores: NDArray[np.float32]
    matched_gt_boxes: NDArray[np.float32]
    matched_gt_labels: NDArray[np.int64]
    fn_boxes: NDArray[np.float32]
    fn_labels: NDArray[np.int64]

    @property
    def has_fp(self) -> bool:
        """Whether the image contains at least one false positive."""
        return len(self.fp_boxes) > 0

    @property
    def has_fn(self) -> bool:
        """Whether the image contains at least one false negative."""
        return len(self.fn_boxes) > 0


def validate_fp_fn_thresholds(conf_threshold: float, iou_threshold: float) -> tuple[float, float]:
    """Validate and normalize confidence and IoU thresholds to floats in ``[0.0, 1.0]``.

    Args:
        conf_threshold: Minimum prediction confidence score.
        iou_threshold: Minimum IoU overlap required to match a prediction to a ground-truth object.

    Returns:
        Normalized ``(conf_threshold, iou_threshold)`` pair as Python ``float`` values.

    Raises:
        TypeError: If either threshold is a boolean or not a real number.
        ValueError: If either threshold is non-finite or outside ``[0.0, 1.0]``.
    """
    validated: list[float] = []
    for name, raw_value in (("conf_threshold", conf_threshold), ("iou_threshold", iou_threshold)):
        if isinstance(raw_value, bool) or not isinstance(raw_value, numbers.Real):
            raise TypeError(f"{name} must be a real number in [0.0, 1.0], got {type(raw_value).__name__}.")
        value = float(raw_value)
        if not math.isfinite(value) or not (0.0 <= value <= 1.0):
            raise ValueError(f"{name} must be finite and within [0.0, 1.0], got {raw_value!r}.")
        validated.append(value)
    return validated[0], validated[1]


def _to_numpy_boxes(tensor: Tensor) -> NDArray[np.float32]:
    """Convert a box tensor to a contiguous ``(N, 4)`` float32 NumPy array."""
    if tensor.numel() == 0:
        return _EMPTY_BOXES.copy()
    return np.ascontiguousarray(tensor.detach().cpu().to(torch.float32).numpy().reshape(-1, 4))


def _to_numpy_labels(tensor: Tensor) -> NDArray[np.int64]:
    """Convert a label tensor to a contiguous 1-D int64 NumPy array."""
    if tensor.numel() == 0:
        return _EMPTY_LABELS.copy()
    return np.ascontiguousarray(tensor.detach().cpu().to(torch.int64).numpy().reshape(-1))


def _to_numpy_scores(tensor: Tensor) -> NDArray[np.float32]:
    """Convert a score tensor to a contiguous 1-D float32 NumPy array."""
    if tensor.numel() == 0:
        return _EMPTY_SCORES.copy()
    return np.ascontiguousarray(tensor.detach().cpu().to(torch.float32).numpy().reshape(-1))


def match_image_fp_fn(
    pred: Mapping[str, Tensor],
    target: Mapping[str, Tensor],
    *,
    conf_threshold: float = 0.5,
    iou_threshold: float = 0.5,
    use_masks: bool = False,
) -> ImageFPFNResult:
    """Match predictions against ground truth for a single image using COCO greedy per-class matching.

    Predictions with score strictly below ``conf_threshold`` are discarded before matching. Within
    each class, kept predictions are sorted by descending confidence score; each prediction first
    attempts to claim the highest-IoU unmatched non-crowd ground truth (IoU >= ``iou_threshold``).
    If no non-crowd ground truth matches, overlapping a same-class crowd region (``iscrowd=1``) at
    or above ``iou_threshold`` ignores the prediction instead of flagging it as a false positive.

    Args:
        pred: Prediction dict with ``boxes`` ``(N, 4)`` xyxy, ``scores`` ``(N,)``, ``labels``
            ``(N,)``, and optional ``masks`` ``(N, H, W)``.
        target: Ground-truth dict with ``boxes`` ``(M, 4)`` xyxy, ``labels`` ``(M,)``, and
            optional ``iscrowd`` ``(M,)`` and ``masks`` ``(M, H, W)``.
        conf_threshold: Minimum prediction score to consider.
        iou_threshold: Minimum IoU overlap for a true positive or crowd ignore.
        use_masks: When ``True`` and both ``pred`` and ``target`` contain ``masks``, compute
            pairwise IoU from boolean masks instead of bounding boxes.

    Returns:
        :class:`ImageFPFNResult` containing separated TP, FP, matched GT, and FN arrays.

    Raises:
        ValueError: If thresholds are invalid or ``iscrowd`` is not a 1-D tensor matching
            ``target["labels"]`` length.
    """
    conf_limit, iou_limit = validate_fp_fn_thresholds(conf_threshold, iou_threshold)

    pred_boxes_all = pred["boxes"].detach().cpu().to(torch.float32).reshape(-1, 4)
    pred_scores_all = pred["scores"].detach().cpu().to(torch.float32).reshape(-1)
    pred_labels_all = pred["labels"].detach().cpu().to(torch.int64).reshape(-1)

    gt_boxes_all = target["boxes"].detach().cpu().to(torch.float32).reshape(-1, 4)
    gt_labels_all = target["labels"].detach().cpu().to(torch.int64).reshape(-1)

    num_gt = int(gt_labels_all.shape[0])
    if "iscrowd" in target:
        raw_iscrowd = target["iscrowd"].detach().cpu()
        if raw_iscrowd.ndim != 1 or int(raw_iscrowd.shape[0]) != num_gt:
            raise ValueError(
                f"target['iscrowd'] must be a 1-D tensor of length {num_gt}, got shape {tuple(raw_iscrowd.shape)}."
            )
        gt_is_crowd = raw_iscrowd.bool().numpy()
    else:
        gt_is_crowd = np.zeros((num_gt,), dtype=np.bool_)

    keep_mask = pred_scores_all >= conf_limit
    pred_boxes = pred_boxes_all[keep_mask]
    pred_scores = pred_scores_all[keep_mask]
    pred_labels = pred_labels_all[keep_mask]

    has_masks = use_masks and "masks" in pred and "masks" in target
    pred_masks = pred["masks"].detach().cpu()[keep_mask] if has_masks else None
    gt_masks = target["masks"].detach().cpu() if has_masks else None

    num_pred = int(pred_labels.shape[0])
    pred_boxes_np = _to_numpy_boxes(pred_boxes)
    pred_scores_np = _to_numpy_scores(pred_scores)
    pred_labels_np = _to_numpy_labels(pred_labels)

    gt_boxes_np = _to_numpy_boxes(gt_boxes_all)
    gt_labels_np = _to_numpy_labels(gt_labels_all)

    pred_is_tp = np.zeros((num_pred,), dtype=np.bool_)
    pred_is_ignored = np.zeros((num_pred,), dtype=np.bool_)
    gt_is_matched = np.zeros((num_gt,), dtype=np.bool_)

    if num_pred > 0 and num_gt > 0:
        if has_masks and pred_masks is not None and gt_masks is not None:
            iou_matrix_np: NDArray[np.float32] = _compute_mask_iou(pred_masks, gt_masks).numpy().astype(np.float32)
        else:
            iou_matrix_np = box_iou(pred_boxes, gt_boxes_all).numpy().astype(np.float32)

        shared_classes = np.intersect1d(pred_labels_np, gt_labels_np)
        for class_id in shared_classes.tolist():
            class_pred_indices = np.flatnonzero(pred_labels_np == class_id)
            score_order = np.argsort(-pred_scores_np[class_pred_indices], kind="mergesort")
            ordered_pred_indices = class_pred_indices[score_order]

            class_gt_indices = np.flatnonzero(gt_labels_np == class_id)
            non_crowd_gt_indices = class_gt_indices[~gt_is_crowd[class_gt_indices]]
            crowd_gt_indices = class_gt_indices[gt_is_crowd[class_gt_indices]]

            for pred_idx in ordered_pred_indices.tolist():
                best_non_crowd_gt: int | None = None
                best_non_crowd_iou = -1.0
                for gt_idx in non_crowd_gt_indices.tolist():
                    if gt_is_matched[gt_idx]:
                        continue
                    overlap = float(iou_matrix_np[pred_idx, gt_idx])
                    if overlap >= iou_limit and overlap > best_non_crowd_iou:
                        best_non_crowd_iou = overlap
                        best_non_crowd_gt = gt_idx

                if best_non_crowd_gt is not None:
                    pred_is_tp[pred_idx] = True
                    gt_is_matched[best_non_crowd_gt] = True
                    continue

                if crowd_gt_indices.size > 0:
                    best_crowd_iou = float(iou_matrix_np[pred_idx, crowd_gt_indices].max())
                    if best_crowd_iou >= iou_limit:
                        pred_is_ignored[pred_idx] = True

    fp_mask = (~pred_is_tp) & (~pred_is_ignored)
    non_crowd_mask = ~gt_is_crowd
    matched_gt_mask = non_crowd_mask & gt_is_matched
    fn_mask = non_crowd_mask & (~gt_is_matched)

    return ImageFPFNResult(
        tp_boxes=pred_boxes_np[pred_is_tp],
        tp_labels=pred_labels_np[pred_is_tp],
        tp_scores=pred_scores_np[pred_is_tp],
        fp_boxes=pred_boxes_np[fp_mask],
        fp_labels=pred_labels_np[fp_mask],
        fp_scores=pred_scores_np[fp_mask],
        matched_gt_boxes=gt_boxes_np[matched_gt_mask],
        matched_gt_labels=gt_labels_np[matched_gt_mask],
        fn_boxes=gt_boxes_np[fn_mask],
        fn_labels=gt_labels_np[fn_mask],
    )


__all__: list[str] = [
    "ImageFPFNResult",
    "match_image_fp_fn",
    "validate_fp_fn_thresholds",
]
