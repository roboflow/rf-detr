# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Experimental CPU evaluation kernels.

Enable before importing RF-DETR.
"""

import os
from importlib import import_module
from typing import Any

import numpy as np

native: Any = None
if os.environ.get("RFDETR_NYTRO") == "1":
    native = import_module("_nytro_eval")


def try_match(
    a: np.ndarray[Any, Any], crowd: np.ndarray[Any, Any], threshold: float
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], int] | None:
    """Preserve NumPy semantics outside the tested float32, half-IoU path."""
    n, m = a.shape
    if not (
        0 < n <= 65536
        and 0 < m <= 65536
        and a.dtype == np.float32
        and a.flags.c_contiguous
        and a.flags.aligned
        and crowd.dtype == np.bool_
        and crowd.shape == (m,)
        and threshold == 0.5
        # Scalar extrema propagate NaNs and catch either infinity without a matrix-sized mask.
        and np.isfinite(a.min())
        and np.isfinite(a.max())
    ):
        return None
    state = crowd.astype(np.uint8)
    hit = np.zeros(n, dtype=np.int64)
    ignored = np.zeros(n, dtype=np.uint8)
    count = native.match(a.reshape(-1), state, hit, ignored, threshold)
    return hit, ignored.view(np.bool_), count


def rates(
    tp: np.ndarray[Any, Any], fp: np.ndarray[Any, Any], gt: np.ndarray[Any, Any]
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Calculate the per-class rates with threshold-major contiguous output."""
    a = np.ascontiguousarray(tp.T, dtype=np.float64)
    b = np.ascontiguousarray(fp.T, dtype=np.float64)
    g = np.broadcast_to(gt, a.shape).astype(np.float64, order="C")
    out = tuple(np.empty_like(a) for _ in range(3))
    native.metrics(a.ravel(), b.ravel(), g.ravel(), *(x.ravel() for x in out))
    return out[0], out[1], out[2]


def sweep_results(
    tp: np.ndarray[Any, Any],
    fp: np.ndarray[Any, Any],
    gt: np.ndarray[Any, Any],
    thresholds: np.ndarray[Any, Any],
    classes: list[int],
) -> list[dict[str, Any]]:
    """Average contiguous rows to preserve the reference summation order."""
    # Bound the six float64 work arrays. Returned rows own their data so retaining
    # a single threshold never pins a complete block.
    block_size = max(1, 16384 // len(gt))
    results: list[dict[str, Any]] = []
    for start in range(0, len(thresholds), block_size):
        block = slice(start, start + block_size)
        results.extend(_block_results(tp[:, block], fp[:, block], gt, thresholds[block], classes))
    return results


def _block_results(
    tp: np.ndarray[Any, Any],
    fp: np.ndarray[Any, Any],
    gt: np.ndarray[Any, Any],
    thresholds: np.ndarray[Any, Any],
    classes: list[int],
) -> list[dict[str, Any]]:
    """Compute one bounded block of thresholds."""
    p, r, f = rates(tp, fp, gt)

    def macro(values: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        if not len(classes):
            return np.zeros(len(thresholds))
        means: np.ndarray[Any, np.dtype[np.float64]] = np.ascontiguousarray(values[:, classes]).mean(axis=1)
        return means

    mp, mr, mf = macro(p), macro(r), macro(f)
    return [
        {
            "confidence_threshold": threshold,
            "macro_f1": float(mf[t]),
            "macro_precision": float(mp[t]),
            "macro_recall": float(mr[t]),
            "per_class_prec": p[t].copy(),
            "per_class_rec": r[t].copy(),
            "per_class_f1": f[t].copy(),
        }
        for t, threshold in enumerate(thresholds)
    ]
