# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from collections.abc import Iterable
from typing import Any

import numpy as np
import pytest

from rfdetr.evaluation.f1_sweep import (
    sweep_confidence_thresholds,
    sweep_per_class_confidence_thresholds,
)


def _reference_sweep(
    per_class_data: list[dict[str, Any]], conf_thresholds: Iterable[float], classes_with_gt: list[int]
) -> list[dict[str, Any]]:
    """O(T*N) reference implementation: the exact algorithm sweep_confidence_thresholds used before
    this PR -- rescans every detection at every threshold instead of sorting once per class. Kept
    standalone here (not the module under test) as the ground truth for the equivalence tests below,
    so a bug shared between the two implementations can't hide a real divergence.

    Examples:
        >>> data = [{"scores": np.array([0.9, 0.4]), "matches": np.array([1, 0]),
        ...          "ignore": np.array([False, False]), "total_gt": 1}]
        >>> results = _reference_sweep(data, [0.5], [0])
        >>> round(results[0]["macro_precision"], 3), round(results[0]["macro_recall"], 3)
        (1.0, 1.0)
    """
    num_classes = len(per_class_data)
    results: list[dict[str, Any]] = []

    for conf_thresh in conf_thresholds:
        per_class_precisions: list[float] = []
        per_class_recalls: list[float] = []
        per_class_f1s: list[float] = []

        for k in range(num_classes):
            data = per_class_data[k]
            scores = data["scores"]
            matches = data["matches"]
            ignore = data["ignore"]
            total_gt = data["total_gt"]

            above_thresh = scores >= conf_thresh
            valid = above_thresh & ~ignore
            valid_matches = matches[valid]

            tp = np.sum(valid_matches != 0)
            fp = np.sum(valid_matches == 0)
            fn = total_gt - tp

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

            per_class_precisions.append(precision)
            per_class_recalls.append(recall)
            per_class_f1s.append(f1)

        if len(classes_with_gt) > 0:
            macro_precision = float(np.mean([per_class_precisions[k] for k in classes_with_gt]))
            macro_recall = float(np.mean([per_class_recalls[k] for k in classes_with_gt]))
            macro_f1 = float(np.mean([per_class_f1s[k] for k in classes_with_gt]))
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
                "per_class_prec": np.array(per_class_precisions),
                "per_class_rec": np.array(per_class_recalls),
                "per_class_f1": np.array(per_class_f1s),
            }
        )

    return results


def _random_per_class_data(seed: int, num_classes: int, max_detections: int) -> list[dict[str, Any]]:
    """Build random per-class matching data with tied scores and a mix of TP/FP/ignored detections,
    for equivalence-testing sweep_confidence_thresholds against _reference_sweep.

    ``matches`` and ``total_gt`` are drawn independently, so ``sum(matches) > total_gt`` is possible
    here even though it can't happen in real matching output -- both implementations under test treat
    ``tp``/``fp``/``total_gt`` as opaque counts and never compare them against each other, so this
    doesn't weaken the equivalence check, only broaden the input space it covers. It also doesn't
    exercise the real detector -> matching -> sweep integration; that lives in
    ``tests/benchmarks/test_inference_coco.py`` (``coco17``-marked, downloads COCO val2017).

    Examples:
        >>> data = _random_per_class_data(seed=0, num_classes=1, max_detections=3)
        >>> sorted(data[0].keys())
        ['ignore', 'matches', 'scores', 'total_gt']
    """
    rng = np.random.default_rng(seed)
    per_class_data = []
    for _ in range(num_classes):
        n = int(rng.integers(0, max_detections + 1))
        # Round scores to encourage exact ties, which is where searchsorted's "side" behavior most
        # needs to match the original inclusive `scores >= conf_thresh` semantics.
        scores = np.round(rng.uniform(0.0, 1.0, size=n), 1)
        matches = rng.integers(0, 2, size=n)  # 0 == unmatched (FP candidate), 1 == matched (TP candidate)
        ignore = rng.random(size=n) < 0.2
        total_gt = int(rng.integers(0, max_detections + 1))
        per_class_data.append({"scores": scores, "matches": matches, "ignore": ignore, "total_gt": total_gt})
    return per_class_data


def _assert_results_equal(actual: list[dict[str, Any]], expected: list[dict[str, Any]]) -> None:
    """Assert two sweep_confidence_thresholds-shaped result lists are numerically identical.

    Examples:
        >>> r = [{"confidence_threshold": 0.5, "macro_f1": 1.0, "macro_precision": 1.0,
        ...       "macro_recall": 1.0, "per_class_prec": np.array([1.0]),
        ...       "per_class_rec": np.array([1.0]), "per_class_f1": np.array([1.0])}]
        >>> _assert_results_equal(r, r)
    """
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected):
        assert a["confidence_threshold"] == pytest.approx(e["confidence_threshold"])
        assert a["macro_f1"] == pytest.approx(e["macro_f1"])
        assert a["macro_precision"] == pytest.approx(e["macro_precision"])
        assert a["macro_recall"] == pytest.approx(e["macro_recall"])
        np.testing.assert_allclose(a["per_class_prec"], e["per_class_prec"])
        np.testing.assert_allclose(a["per_class_rec"], e["per_class_rec"])
        np.testing.assert_allclose(a["per_class_f1"], e["per_class_f1"])


def _class_data(
    scores: list[float], matches: list[int], total_gt: int, ignore: list[bool] | None = None, dtype: Any = None
) -> dict[str, Any]:
    """Build one class's matching data for sweep_confidence_thresholds; ``ignore`` defaults to all-False.

    Examples:
        >>> data = _class_data([0.9, 0.4], [1, 0], total_gt=1)
        >>> data["ignore"].tolist(), data["total_gt"]
        ([False, False], 1)
    """
    return {
        "scores": np.array(scores, dtype=dtype),
        "matches": np.array(matches),
        "ignore": np.array(ignore if ignore is not None else [False] * len(scores), dtype=bool),
        "total_gt": total_gt,
    }


class TestSweepConfidenceThresholdsMatchesReference:
    """sweep_confidence_thresholds must return numerically identical results to the O(T*N) reference it replaced, across
    random data, empty classes, all-ignored classes, and threshold/score ties."""

    @pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
    def test_random_data(self, seed: int) -> None:
        """Random multi-class data with tied scores and ignored detections matches the reference at 101 thresholds."""
        per_class_data = _random_per_class_data(seed=seed, num_classes=5, max_detections=40)
        classes_with_gt = [k for k, d in enumerate(per_class_data) if d["total_gt"] > 0]
        conf_thresholds = np.linspace(0, 1, 101)

        actual = sweep_confidence_thresholds(per_class_data, conf_thresholds, classes_with_gt)
        expected = _reference_sweep(per_class_data, conf_thresholds, classes_with_gt)

        _assert_results_equal(actual, expected)

    @pytest.mark.parametrize(
        ("per_class_data", "conf_thresholds", "classes_with_gt"),
        [
            pytest.param(
                [_class_data([], [], 0) for _ in range(3)], [0.0, 0.5, 1.0], [], id="no-detections-in-any-class"
            ),
            pytest.param(
                [_class_data([0.3, 0.3, 0.7, 0.7, 1.0], [1, 0, 1, 1, 0], 3)],
                [0.0, 0.3, 0.7, 1.0],
                [0],
                id="scores-exactly-on-thresholds",
            ),
            pytest.param(
                [_class_data([0.9, np.nan, 0.4, np.nan, 0.6], [1, 1, 0, 0, 1], 2)],
                np.linspace(0, 1, 11),
                [0],
                id="mixed-nan-and-real-scores",
            ),
            pytest.param(
                [_class_data([np.inf, -np.inf, 0.5], [1, 0, 1], 2)], [-1.0, 0.0, 0.5, 1.0], [0], id="infinite-scores"
            ),
        ],
    )
    def test_edge_case_data(
        self, per_class_data: list[dict[str, Any]], conf_thresholds: Iterable[float], classes_with_gt: list[int]
    ) -> None:
        """Edge-case score distributions give the same sweep as the reference.

        Covers: no detections, scores equal to a threshold (inclusive ``>=``), NaN mixed with real scores (stresses
        searchsorted against argsort's NaN placement), and +/-inf scores, which must follow the finite-score path.
        """
        actual = sweep_confidence_thresholds(per_class_data, conf_thresholds, classes_with_gt)
        expected = _reference_sweep(per_class_data, conf_thresholds, classes_with_gt)

        _assert_results_equal(actual, expected)

    def test_empty_per_class_data(self) -> None:
        """Zero classes -- degrades to an empty result list, one entry per threshold, with no per-class loop body ever
        executing."""
        per_class_data: list[dict[str, Any]] = []
        conf_thresholds = [0.0, 0.5, 1.0]

        actual = sweep_confidence_thresholds(per_class_data, conf_thresholds, classes_with_gt=[])
        expected = _reference_sweep(per_class_data, conf_thresholds, classes_with_gt=[])

        _assert_results_equal(actual, expected)
        assert [r["per_class_prec"].tolist() for r in actual] == [[], [], []]

    def test_empty_conf_thresholds(self) -> None:
        """Zero thresholds -- degrades to an empty result list regardless of how much detection data is present."""
        per_class_data = [_class_data([0.9], [1], 1)]
        conf_thresholds: list[float] = []

        actual = sweep_confidence_thresholds(per_class_data, conf_thresholds, classes_with_gt=[0])
        expected = _reference_sweep(per_class_data, conf_thresholds, classes_with_gt=[0])

        _assert_results_equal(actual, expected)
        assert actual == []

    def test_every_detection_ignored(self) -> None:
        """A class whose detections are all ignored matches the reference and yields zero precision."""
        per_class_data = [_class_data([0.9, 0.6, 0.3], [1, 0, 1], 2, ignore=[True, True, True])]
        conf_thresholds = np.linspace(0, 1, 11)

        actual = sweep_confidence_thresholds(per_class_data, conf_thresholds, classes_with_gt=[0])
        expected = _reference_sweep(per_class_data, conf_thresholds, classes_with_gt=[0])

        _assert_results_equal(actual, expected)
        assert actual[0]["macro_precision"] == 0.0  # tp+fp==0 when everything is ignored

    def test_nan_scores(self) -> None:
        """A NaN score fails `scores >= conf_thresh` for every threshold, so the O(T*N) reference always excludes it.

        `np.argsort` sorts NaN to the end of ascending order, which would put it in the "above every threshold" suffix
        if not masked out the same way `ignore` is -- this regresses `macro_f1` from 0.0 to 1.0 for the exact case below
        if the mask is dropped.
        """
        per_class_data = [_class_data([np.nan], [1], 1)]
        conf_thresholds = [0.5]

        actual = sweep_confidence_thresholds(per_class_data, conf_thresholds, classes_with_gt=[0])
        expected = _reference_sweep(per_class_data, conf_thresholds, classes_with_gt=[0])

        _assert_results_equal(actual, expected)
        assert actual[0]["macro_f1"] == 0.0

    def test_generator_conf_thresholds(self) -> None:
        """conf_thresholds is documented as any iterable, including a one-shot generator -- pins that
        sweep_confidence_thresholds materializes it exactly once instead of consuming it partway through (e.g. once to
        measure its length, again to iterate results), which would silently return fewer thresholds than requested for a
        genuinely single-pass iterable."""
        per_class_data = [_class_data([0.9, 0.4], [1, 0], 1)]
        thresholds_list = [0.0, 0.5, 1.0]

        actual = sweep_confidence_thresholds(per_class_data, (t for t in thresholds_list), classes_with_gt=[0])

        assert len(actual) == len(thresholds_list)
        assert [r["confidence_threshold"] for r in actual] == pytest.approx(thresholds_list)

    def test_unsorted_conf_thresholds(self) -> None:
        """Each threshold's searchsorted lookup is independent of the others -- pins that an unsorted, descending
        conf_thresholds input is handled correctly and that output order follows input order."""
        per_class_data = [_class_data([0.9, 0.4, 0.2], [1, 0, 1], 2)]
        conf_thresholds = [0.3, 1.2, -0.1, 0.31]

        actual = sweep_confidence_thresholds(per_class_data, conf_thresholds, classes_with_gt=[0])
        expected = _reference_sweep(per_class_data, conf_thresholds, classes_with_gt=[0])

        _assert_results_equal(actual, expected)
        assert [r["confidence_threshold"] for r in actual] == pytest.approx(conf_thresholds)


class TestSweepConfidenceThresholdsHandComputed:
    """A few hand-computed cases pin the actual precision/recall/F1 values, independent of the reference-equivalence
    tests above (which would pass even if both implementations shared the same bug)."""

    @pytest.mark.parametrize(
        ("scores", "matches", "total_gt", "expected"),
        [
            pytest.param([0.9, 0.8], [1, 1], 2, 1.0, id="all-correct"),
            pytest.param([0.9], [0], 1, 0.0, id="all-false-positives"),
        ],
    )
    def test_uniform_outcome_gives_same_precision_recall_and_f1(
        self, scores: list[float], matches: list[int], total_gt: int, expected: float
    ) -> None:
        """All detections correct gives 1.0 for precision, recall and F1; all false positives gives 0.0.

        The three zero-denominator guards are textually identical between sweep_confidence_thresholds and
        _reference_sweep, so the equivalence tests above are structurally blind to a bug shared by both -- the tp=0,
        fp>0 case pins the actual, hand-computed expected value.
        """
        per_class_data = [_class_data(scores, matches, total_gt)]

        result = sweep_confidence_thresholds(per_class_data, [0.5], classes_with_gt=[0])[0]

        assert result["macro_precision"] == pytest.approx(expected)
        assert result["macro_recall"] == pytest.approx(expected)
        assert result["macro_f1"] == pytest.approx(expected)

    def test_raising_threshold_above_a_false_positives_score_removes_it(self) -> None:
        """Raising the threshold past a FP's score lifts precision from 0.5 to 1.0 while recall stays 1.0."""
        per_class_data = [_class_data([0.9, 0.4], [1, 0], 1)]  # 0.9 is a TP, 0.4 is a FP

        low_thresh = sweep_confidence_thresholds(per_class_data, [0.0], classes_with_gt=[0])[0]
        high_thresh = sweep_confidence_thresholds(per_class_data, [0.5], classes_with_gt=[0])[0]

        assert low_thresh["macro_precision"] == pytest.approx(0.5)  # 1 TP, 1 FP
        assert high_thresh["macro_precision"] == pytest.approx(1.0)  # FP dropped below threshold
        assert high_thresh["macro_recall"] == pytest.approx(1.0)  # the TP is still above threshold

    def test_float32_scores_compare_in_float64_at_threshold_boundary(self) -> None:
        """Threshold comparison always happens in float64 regardless of score dtype (deliberate, documented semantics --
        see the ``conf_thresholds`` docstring).

        This deliberately diverges from ``_reference_sweep``'s ``scores >= conf_thresh`` comparison for a float32 score
        of ``0.7`` against a plain-float threshold of ``0.7``: ``np.float32(0.7)`` rounds down to ``0.699999988...``,
        which is below ``float64(0.7)`` once promoted, so the detection is excluded here even though the legacy value-
        based comparison would have included it.
        """
        per_class_data = [_class_data([0.7], [1], 1, dtype=np.float32)]

        result = sweep_confidence_thresholds(per_class_data, [0.7], classes_with_gt=[0])[0]

        assert result["macro_precision"] == pytest.approx(0.0)  # tp+fp == 0: nothing above threshold
        assert result["macro_recall"] == pytest.approx(0.0)  # the TP is excluded by the float64 comparison


class TestSweepPerClassConfidenceThresholds:
    """Tests for ``sweep_per_class_confidence_thresholds`` covering equivalence, invariants, and edge cases."""

    @pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
    def test_matches_per_class_argmax_over_reference_sweep(self, seed: int) -> None:
        """Per-class optimal thresholds and metrics match taking ``argmax`` per class on ``_reference_sweep``."""
        per_class_data = _random_per_class_data(seed=seed, num_classes=5, max_detections=40)
        classes_with_gt = [k for k, d in enumerate(per_class_data) if d["total_gt"] > 0]
        conf_thresholds = np.linspace(0, 1, 101)

        actual = sweep_per_class_confidence_thresholds(per_class_data, conf_thresholds, classes_with_gt)
        ref_rows = _reference_sweep(per_class_data, conf_thresholds, classes_with_gt)

        num_classes = len(per_class_data)
        expected_thresh = np.empty(num_classes, dtype=np.float64)
        expected_prec = np.empty(num_classes, dtype=np.float64)
        expected_rec = np.empty(num_classes, dtype=np.float64)
        expected_f1 = np.empty(num_classes, dtype=np.float64)
        for k in range(num_classes):
            best_t = int(np.argmax([row["per_class_f1"][k] for row in ref_rows]))
            expected_thresh[k] = ref_rows[best_t]["confidence_threshold"]
            expected_prec[k] = ref_rows[best_t]["per_class_prec"][k]
            expected_rec[k] = ref_rows[best_t]["per_class_rec"][k]
            expected_f1[k] = ref_rows[best_t]["per_class_f1"][k]

        np.testing.assert_allclose(actual["per_class_thresholds"], expected_thresh)
        np.testing.assert_allclose(actual["per_class_prec"], expected_prec)
        np.testing.assert_allclose(actual["per_class_rec"], expected_rec)
        np.testing.assert_allclose(actual["per_class_f1"], expected_f1)
        expected_macro_f1 = float(np.mean(expected_f1[classes_with_gt])) if classes_with_gt else 0.0
        expected_macro_prec = float(np.mean(expected_prec[classes_with_gt])) if classes_with_gt else 0.0
        expected_macro_rec = float(np.mean(expected_rec[classes_with_gt])) if classes_with_gt else 0.0
        assert actual["macro_f1"] == pytest.approx(expected_macro_f1)
        assert actual["macro_precision"] == pytest.approx(expected_macro_prec)
        assert actual["macro_recall"] == pytest.approx(expected_macro_rec)

        # Mathematical invariant: per-class optimal macro-F1 is always >= best shared-threshold macro-F1.
        shared_best = max(ref_rows, key=lambda r: r["macro_f1"])
        assert actual["macro_f1"] >= shared_best["macro_f1"] - 1e-12

    def test_single_class_matches_shared_threshold_best(self) -> None:
        """With one class, per-class optimal sweep must equal ``max`` over ``sweep_confidence_thresholds``."""
        per_class_data = [_class_data([0.9, 0.75, 0.5, 0.2], [1, 0, 1, 0], total_gt=2)]
        conf_thresholds = np.linspace(0, 1, 101)

        per_class = sweep_per_class_confidence_thresholds(per_class_data, conf_thresholds, [0])
        shared_best = max(
            sweep_confidence_thresholds(per_class_data, conf_thresholds, [0]),
            key=lambda r: r["macro_f1"],
        )

        assert per_class["macro_f1"] == pytest.approx(shared_best["macro_f1"])
        assert per_class["macro_precision"] == pytest.approx(shared_best["macro_precision"])
        assert per_class["macro_recall"] == pytest.approx(shared_best["macro_recall"])
        assert per_class["per_class_thresholds"][0] == pytest.approx(shared_best["confidence_threshold"])

    def test_diverging_classes_select_distinct_optimal_thresholds(self) -> None:
        """Two classes with opposite confidence scales pick distinct thresholds and beat any single shared one."""
        per_class_data = [
            _class_data([0.9, 0.7], [1, 0], total_gt=1),  # needs high threshold (>=0.8) to drop FP at 0.7
            _class_data([0.3, 0.1], [1, 0], total_gt=1),  # needs low threshold (0.2..0.3) to keep TP at 0.3
        ]
        conf_thresholds = [0.2, 0.5, 0.8]

        per_class = sweep_per_class_confidence_thresholds(per_class_data, conf_thresholds, [0, 1])
        shared_best = max(
            sweep_confidence_thresholds(per_class_data, conf_thresholds, [0, 1]),
            key=lambda r: r["macro_f1"],
        )

        np.testing.assert_allclose(per_class["per_class_thresholds"], [0.8, 0.2])
        np.testing.assert_allclose(per_class["per_class_f1"], [1.0, 1.0])
        assert per_class["macro_f1"] == pytest.approx(1.0)
        assert per_class["macro_precision"] == pytest.approx(1.0)
        assert per_class["macro_recall"] == pytest.approx(1.0)
        assert per_class["macro_f1"] > shared_best["macro_f1"]

    def test_tie_breaking_picks_first_threshold_in_input_order(self) -> None:
        """When multiple thresholds achieve the same peak F1, the earliest threshold in ``conf_thresholds`` wins."""
        per_class_data = [_class_data([0.9], [1], total_gt=1)]
        result = sweep_per_class_confidence_thresholds(per_class_data, [0.3, 0.5, 0.8], [0])
        assert result["per_class_thresholds"][0] == pytest.approx(0.3)
        assert result["per_class_f1"][0] == pytest.approx(1.0)

    def test_support_subset_gates_macro_average_only(self) -> None:
        """``classes_with_gt`` controls the macro average while every class still receives its own threshold."""
        per_class_data = [
            _class_data([0.9, 0.7], [1, 0], total_gt=10),
            _class_data([0.3], [1], total_gt=1),
        ]
        result = sweep_per_class_confidence_thresholds(per_class_data, [0.2, 0.8], classes_with_gt=[0])

        assert result["per_class_thresholds"].tolist() == pytest.approx([0.8, 0.2])
        assert result["per_class_f1"][1] == pytest.approx(1.0)
        assert result["macro_f1"] == pytest.approx(float(result["per_class_f1"][0]))

    def test_empty_per_class_data(self) -> None:
        """Zero classes returns empty float64 arrays and zero macro metrics."""
        result = sweep_per_class_confidence_thresholds([], [0.0, 0.5, 1.0], [])
        assert result["macro_f1"] == 0.0
        assert result["macro_precision"] == 0.0
        assert result["macro_recall"] == 0.0
        assert result["per_class_thresholds"].tolist() == []
        assert result["per_class_f1"].tolist() == []

    def test_empty_conf_thresholds(self) -> None:
        """Zero thresholds returns zero metrics and NaN per-class thresholds."""
        per_class_data = [_class_data([0.9], [1], total_gt=1)]
        result = sweep_per_class_confidence_thresholds(per_class_data, [], [0])
        assert result["macro_f1"] == 0.0
        assert result["per_class_f1"].tolist() == [0.0]
        assert np.isnan(result["per_class_thresholds"][0])

    def test_no_classes_with_gt_returns_zero_macro(self) -> None:
        """Empty ``classes_with_gt`` produces zero macro metrics while keeping per-class arrays shaped correctly."""
        per_class_data = [_class_data([], [], total_gt=0), _class_data([0.8], [0], total_gt=0)]
        result = sweep_per_class_confidence_thresholds(per_class_data, [0.2, 0.5], [])
        assert result["macro_f1"] == 0.0
        assert result["per_class_f1"].tolist() == [0.0, 0.0]
        assert result["per_class_thresholds"].tolist() == pytest.approx([0.2, 0.2])

    def test_generator_and_nan_scores(self) -> None:
        """One-shot generator thresholds and NaN scores match ``sweep_confidence_thresholds`` semantics."""
        per_class_data = [_class_data([np.nan, 0.8, 0.4], [1, 1, 0], total_gt=1)]
        thresholds = [0.2, 0.6, 0.9]
        result = sweep_per_class_confidence_thresholds(per_class_data, (t for t in thresholds), [0])
        assert result["per_class_thresholds"][0] == pytest.approx(0.6)
        assert result["macro_f1"] == pytest.approx(1.0)
