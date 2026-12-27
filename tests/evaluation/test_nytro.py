# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Differential checks for the opt-in C11 build in scripts/nytro."""

import numpy as np
import pytest
import torch

from rfdetr.evaluation import _nytro, f1_sweep, matching

requires_native = pytest.mark.skipif(_nytro.native is None, reason="Requires RFDETR_NYTRO=1 and the native extension")


@requires_native
@pytest.mark.parametrize("crowd", [[False, False], [True, True], [True, False]])
def test_greedy_claims(crowd: list[bool]) -> None:
    """Check threshold ties, first-column priority, repeated crowd and input ownership."""
    a = np.array([[0.5, 0.5], [0.75, 0.1], [0.9, 0.6], [0.1, 0.1]], dtype=np.float32)
    flags = np.asarray(crowd)
    expected = matching._match_rows_with_crowd(a, flags, 0.5)
    before = a.copy()
    a.flags.writeable = False
    actual = _nytro.try_match(a, flags, 0.5)
    assert actual is not None
    for got, ref in zip(actual, expected):
        np.testing.assert_array_equal(got, ref, strict=True)
    np.testing.assert_array_equal(a, before)
    np.testing.assert_array_equal(flags, crowd)


def test_unsupported_inputs() -> None:
    """Retain NumPy for atypical thresholds, shape, layout and nonfinite values."""
    a = np.ones((4, 2), dtype=np.float32)
    flags = np.zeros(2, dtype=bool)
    assert _nytro.try_match(a, flags, 0.5000000001) is None
    assert _nytro.try_match(a[::-1], flags, 0.5) is None
    assert _nytro.try_match(a.astype(float), flags, 0.5) is None
    assert _nytro.try_match(a[:0], flags, 0.5) is None
    a[0, 0] = np.inf
    assert _nytro.try_match(a, flags, 0.5) is None
    a[0, 0] = -np.inf
    assert _nytro.try_match(a, flags, 0.5) is None
    a[0, 0] = np.nan
    assert _nytro.try_match(a, flags, 0.5) is None


@requires_native
def test_metrics_equivalence(monkeypatch: pytest.MonkeyPatch) -> None:
    """Preserve all per-class and macro results with a noncontiguous class selection."""
    rows = [
        dict(scores=np.array([0.5, 0.9]), matches=np.array([1, 0]), ignore=np.array([False, i % 2 == 0]), total_gt=i)
        for i in range(1, 171)
    ]
    args = (rows, np.linspace(0, 1, 101), [4, 1, 14, 9])
    actual = f1_sweep.sweep_confidence_thresholds(*args)
    monkeypatch.setattr(_nytro, "native", None)
    expected = f1_sweep.sweep_confidence_thresholds(*args)
    for got, ref in zip(actual, expected, strict=True):
        for key in ref:
            np.testing.assert_array_equal(got[key], ref[key], strict=True)


def test_block_accumulation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Preserve image order and counts for classes missing from individual blocks."""
    box = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
    preds = [{"boxes": box, "labels": torch.tensor([i // 128]), "scores": torch.tensor([i / 300])} for i in range(257)]
    targets = [{"boxes": box, "labels": torch.tensor([0])}] * len(preds)
    monkeypatch.setattr(_nytro, "native", None)
    expected = matching.build_matching_data(preds, targets)
    # Exercise chunking even on CI without a compiler. Delegate row matching to the reference.
    monkeypatch.setattr(_nytro, "native", object())
    monkeypatch.setattr(_nytro, "try_match", lambda *args: None)
    actual = matching.build_matching_data(preds, targets)
    assert list(actual) == list(expected)
    for label, entry in expected.items():
        for key, value in entry.items():
            np.testing.assert_array_equal(actual[label][key], value, strict=True)
