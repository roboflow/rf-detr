# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Confidence-threshold sweep for precision/recall/F1 computation."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
from numpy.typing import NDArray


def _per_class_counts(
    per_class_data: list[dict[str, Any]], conf_thresholds_arr: NDArray[np.float64]
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """Tabulate per-class TP/FP counts at every threshold in a single O(N log N) pass per class.

    Sorts each class's detections by score once, then reads off TP/FP counts for every threshold
    via a `np.searchsorted` binary search into precomputed suffix sums, instead of rescanning all
    of a class's detections at every threshold.

    Args:
        per_class_data: Per-class matching data list indexed by class id. Each entry is a dict with
            keys ``"scores"``, ``"matches"``, ``"ignore"``, and ``"total_gt"``.
        conf_thresholds_arr: Confidence thresholds to evaluate, as a float64 array.

    Returns:
        Tuple of ``(per_class_tp, per_class_fp, total_gt_per_class)``, where ``per_class_tp`` and
        ``per_class_fp`` are ``(num_classes, num_thresholds)`` int64 arrays and
        ``total_gt_per_class`` is a ``(num_classes,)`` int64 array.

    Examples:
        >>> data = [{"scores": np.array([0.9, 0.4]), "matches": np.array([1, 0]),
        ...          "ignore": np.array([False, False]), "total_gt": 1}]
        >>> tp, fp, total_gt = _per_class_counts(data, np.array([0.0, 0.5]))
        >>> tp.tolist(), fp.tolist(), total_gt.tolist()
        ([[1, 1]], [[1, 0]], [1])
    """
    num_classes = len(per_class_data)
    num_thresholds = len(conf_thresholds_arr)

    per_class_tp = np.empty((num_classes, num_thresholds), dtype=np.int64)
    per_class_fp = np.empty((num_classes, num_thresholds), dtype=np.int64)
    total_gt_per_class = np.empty(num_classes, dtype=np.int64)

    for k in range(num_classes):
        data = per_class_data[k]
        scores = data["scores"]
        matches = data["matches"]
        ignore = data["ignore"]
        total_gt_per_class[k] = data["total_gt"]

        # Ascending sort: `np.searchsorted(..., side="left")` then gives, for a threshold, the index
        # of the first detection with score >= threshold -- everything from that index to the end is
        # the "above_thresh" set a per-threshold boolean mask would pick out. NumPy sorts NaN scores
        # to the end of an ascending sort, which would put them in the "above every threshold" suffix
        # -- but a NaN score must never compare as "above" a real threshold, so it is masked out here
        # the same way `ignore` is.
        order = np.argsort(scores, kind="stable")
        sorted_scores = scores[order]
        valid = ~ignore[order] & ~np.isnan(sorted_scores)
        is_tp = valid & (matches[order] != 0)
        is_fp = valid & (matches[order] == 0)

        # Suffix sums: `suffix_tp[i]` = count of TPs among detections with score >= sorted_scores[i].
        # `np.cumsum(...)` is a prefix sum; reversing the input and output turns it into a suffix sum
        # without a second full pass.
        suffix_tp = np.concatenate((np.cumsum(is_tp[::-1])[::-1], [0]))
        suffix_fp = np.concatenate((np.cumsum(is_fp[::-1])[::-1], [0]))

        insertion_idx = np.searchsorted(sorted_scores, conf_thresholds_arr, side="left")
        per_class_tp[k] = suffix_tp[insertion_idx]
        per_class_fp[k] = suffix_fp[insertion_idx]

    return per_class_tp, per_class_fp, total_gt_per_class


def _per_class_metrics(
    per_class_tp: NDArray[np.int64],
    per_class_fp: NDArray[np.int64],
    total_gt_per_class: NDArray[np.int64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute ``(num_classes, num_thresholds)`` precision, recall, and F1 matrices from TP/FP counts."""
    tp = per_class_tp.astype(np.float64)
    fp = per_class_fp.astype(np.float64)
    denom_prec = tp + fp
    denom_rec = total_gt_per_class[:, np.newaxis].astype(np.float64)

    prec = np.zeros_like(tp, dtype=np.float64)
    np.divide(tp, denom_prec, out=prec, where=denom_prec > 0)

    rec = np.zeros_like(tp, dtype=np.float64)
    np.divide(tp, denom_rec, out=rec, where=denom_rec > 0)

    denom_f1 = prec + rec
    f1 = np.zeros_like(tp, dtype=np.float64)
    np.divide(2.0 * prec * rec, denom_f1, out=f1, where=denom_f1 > 0)

    return prec, rec, f1


def sweep_confidence_thresholds(
    per_class_data: list[dict[str, Any]], conf_thresholds: Iterable[float], classes_with_gt: list[int]
) -> list[dict[str, Any]]:
    """Sweep confidence thresholds and compute precision/recall/F1 at each.

    Each class's detections are sorted by score once and reduced to suffix TP/FP sums; every
    threshold's counts are then a single ``np.searchsorted`` binary search away, giving
    O(N log N + T log N) per class instead of rescanning every detection at every threshold.

    Args:
        per_class_data: Per-class matching data list indexed by class id. Each entry is a dict with
            keys ``"scores"`` and ``"matches"`` (equal-length ndarrays), ``"ignore"`` (a boolean
            ndarray of the same length), and ``"total_gt"`` (an integer -- a float value silently
            truncates via an int64 cast rather than raising). Mismatched ``"scores"``/``"ignore"``
            lengths raise ``IndexError``.
        conf_thresholds: Iterable of float confidence thresholds to evaluate. Comparisons against
            detection scores always happen in float64, regardless of the dtype of
            ``per_class_data`` scores or of the threshold values themselves. This is deliberate,
            version-stable semantics and intentionally differs from the legacy
            ``scores >= conf_thresh`` comparison this function replaced, whose effective dtype
            depended on NumPy's (pre-2.0) value-based casting rules.
        classes_with_gt: List of class indices that have at least one GT instance — used for macro-averaging.

    Returns:
        List of result dicts, one per threshold, each containing:
            - ``"confidence_threshold"``: float
            - ``"macro_f1"``: float
            - ``"macro_precision"``: float
            - ``"macro_recall"``: float
            - ``"per_class_prec"``: float ndarray
            - ``"per_class_rec"``: float ndarray
            - ``"per_class_f1"``: float ndarray

    Examples:
        >>> data = [{"scores": np.array([0.9, 0.4]), "matches": np.array([1, 0]),
        ...          "ignore": np.array([False, False]), "total_gt": 1}]
        >>> results = sweep_confidence_thresholds(data, [0.5], classes_with_gt=[0])
        >>> round(results[0]["macro_precision"], 3), round(results[0]["macro_recall"], 3)
        (1.0, 1.0)
    """
    # Materialized exactly once: `conf_thresholds` is documented as any iterable, which a generator
    # would satisfy, and every use below (the length, the per-class searchsorted, and the per-threshold
    # results loop) needs its own full pass -- consuming a generator more than once would silently
    # return wrong-length or empty results from the second pass onward.
    conf_thresholds_arr = np.asarray(list(conf_thresholds), dtype=np.float64)

    # Per-class TP/FP counts at every threshold, tabulated once per class via sort + suffix sums +
    # searchsorted -- see `_per_class_counts` for the O(N log N + T log N) derivation.
    per_class_tp, per_class_fp, total_gt_per_class = _per_class_counts(per_class_data, conf_thresholds_arr)
    prec, rec, f1 = _per_class_metrics(per_class_tp, per_class_fp, total_gt_per_class)

    results: list[dict[str, Any]] = []

    for t, conf_thresh in enumerate(conf_thresholds_arr):
        per_class_precisions = prec[:, t]
        per_class_recalls = rec[:, t]
        per_class_f1s = f1[:, t]

        if len(classes_with_gt) > 0:
            macro_precision = float(np.mean(per_class_precisions[classes_with_gt]))
            macro_recall = float(np.mean(per_class_recalls[classes_with_gt]))
            macro_f1 = float(np.mean(per_class_f1s[classes_with_gt]))
        else:
            macro_precision = 0.0
            macro_recall = 0.0
            macro_f1 = 0.0

        results.append(
            {
                "confidence_threshold": conf_thresh,
                "macro_f1": macro_f1,
                "macro_precision": macro_precision,
                "macro_recall": macro_recall,
                "per_class_prec": per_class_precisions.copy(),
                "per_class_rec": per_class_recalls.copy(),
                "per_class_f1": per_class_f1s.copy(),
            }
        )

    return results


def sweep_per_class_confidence_thresholds(
    per_class_data: list[dict[str, Any]], conf_thresholds: Iterable[float], classes_with_gt: list[int]
) -> dict[str, Any]:
    """Select each class's own F1-maximising confidence threshold in a single sweep.

    Reuses :func:`_per_class_counts` to tabulate the ``(num_classes, num_thresholds)`` TP/FP
    matrices once, then picks ``argmax_t F1[k, t]`` independently for each class ``k`` (breaking ties
    by the earliest threshold in ``conf_thresholds``, matching ``max`` over
    :func:`sweep_confidence_thresholds`).

    Args:
        per_class_data: Per-class matching data list indexed by class id, in the same format
            expected by :func:`sweep_confidence_thresholds`.
        conf_thresholds: Iterable of float confidence thresholds to evaluate (materialized once,
            comparisons always performed in float64).
        classes_with_gt: List of class indices included in the macro-averaged F1, precision, and
            recall.

    Returns:
        Result dict containing:
            - ``"macro_f1"``: float — mean of ``per_class_f1`` over ``classes_with_gt``
            - ``"macro_precision"``: float — mean of ``per_class_prec`` over ``classes_with_gt``
            - ``"macro_recall"``: float — mean of ``per_class_rec`` over ``classes_with_gt``
            - ``"per_class_prec"``: float64 ndarray of shape ``(num_classes,)``
            - ``"per_class_rec"``: float64 ndarray of shape ``(num_classes,)``
            - ``"per_class_f1"``: float64 ndarray of shape ``(num_classes,)``
            - ``"per_class_thresholds"``: float64 ndarray of shape ``(num_classes,)`` (``NaN`` when
              ``conf_thresholds`` is empty)

    Examples:
        >>> data = [
        ...     {"scores": np.array([0.9, 0.7]), "matches": np.array([1, 0]),
        ...      "ignore": np.array([False, False]), "total_gt": 1},
        ...     {"scores": np.array([0.3, 0.1]), "matches": np.array([1, 0]),
        ...      "ignore": np.array([False, False]), "total_gt": 1},
        ... ]
        >>> res = sweep_per_class_confidence_thresholds(data, [0.2, 0.8], classes_with_gt=[0, 1])
        >>> res["per_class_thresholds"].tolist(), round(res["macro_f1"], 3)
        ([0.8, 0.2], 1.0)
    """
    conf_thresholds_arr = np.asarray(list(conf_thresholds), dtype=np.float64)
    num_classes = len(per_class_data)
    num_thresholds = len(conf_thresholds_arr)

    if num_classes == 0 or num_thresholds == 0:
        return {
            "macro_f1": 0.0,
            "macro_precision": 0.0,
            "macro_recall": 0.0,
            "per_class_prec": np.zeros(num_classes, dtype=np.float64),
            "per_class_rec": np.zeros(num_classes, dtype=np.float64),
            "per_class_f1": np.zeros(num_classes, dtype=np.float64),
            "per_class_thresholds": np.full(num_classes, np.nan, dtype=np.float64),
        }

    per_class_tp, per_class_fp, total_gt_per_class = _per_class_counts(per_class_data, conf_thresholds_arr)
    prec, rec, f1 = _per_class_metrics(per_class_tp, per_class_fp, total_gt_per_class)

    best_t = np.argmax(f1, axis=1)
    class_idx = np.arange(num_classes)
    per_class_prec = prec[class_idx, best_t]
    per_class_rec = rec[class_idx, best_t]
    per_class_f1 = f1[class_idx, best_t]
    per_class_thresholds = conf_thresholds_arr[best_t]

    if len(classes_with_gt) > 0:
        macro_precision = float(np.mean(per_class_prec[classes_with_gt]))
        macro_recall = float(np.mean(per_class_rec[classes_with_gt]))
        macro_f1 = float(np.mean(per_class_f1[classes_with_gt]))
    else:
        macro_precision = 0.0
        macro_recall = 0.0
        macro_f1 = 0.0

    return {
        "macro_f1": macro_f1,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "per_class_prec": per_class_prec,
        "per_class_rec": per_class_rec,
        "per_class_f1": per_class_f1,
        "per_class_thresholds": per_class_thresholds,
    }
